use std::sync::Arc;

use milp_core::space::validity;
use milp_core::{clock, domain, exec, problem};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{conflict, metrics, model, structure, trail};
use milp_model::kernel::{cut, cut_proof};
use milp_model::policy;

use super::gating;
use crate::branch::{self, reduced_costs, state, store, worker};
use crate::{barrier, commit, epoch};

mod clause_sync;

fn sync_worker_pool_cuts(
    slot: &mut super::WorkerSlot,
    view: &super::EpochSharedView,
) -> Result<(), crate::SearchError> {
    super::cut_sync::sync_worker_pool_cuts_for_node(slot, view, None)
}

fn new_worker_slot(
    worker_id: clock::WorkerId,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    epoch_gen: u32,
) -> Result<super::WorkerSlot, crate::SearchError> {
    let lowered = Arc::new(milp_model::lp_bridge::direct::lower_kernel_model(
        &ctx.problems.kernel_model,
    )?);
    super::WorkerSlot::new_with_lowered(worker_id, ctx, lowered, None, mip_policy, epoch_gen)
}

// Lazily built node boxes equal the eager build across a column ladder, and capturing them
// costs the tightenings copied, not the column count.
#[test]
fn lazy_node_boxes_match_the_eager_build_and_capture_flat_in_columns() {
    let mut capture_work = Vec::new();
    for n in [8_usize, 256, 4096] {
        let mut b = problem::builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_integer(0, 9).expect("x")).collect();
        let km = Arc::new(model::Model::from_problem(&b.build().expect("p")).expect("km"));
        let mut tr = trail::Trail::from_model(&km);
        let pick = |k: usize| *cols.get((k * 37 + 11) % n).expect("col");
        for k in 0..6 {
            let lit = if k % 2 == 0 {
                trail::Literal::upper(pick(k), 7 - i64::try_from(k).expect("k"))
            } else {
                trail::Literal::lower(pick(k), 1)
            };
            let _ = tr.push_decision(lit);
        }
        let global = structure::global_validity();
        let fixings = Arc::new(vec![
            reduced_costs::GlobalFixing::new(pick(7), domain::Side::Upper, 4, global),
            reduced_costs::GlobalFixing::new(pick(0), domain::Side::Upper, 3, global),
        ]);
        let deltas = [
            branch::trail::PendingBoundDelta::new(
                pick(8),
                domain::Side::Lower,
                2,
                branch::trail::BoxOrigin::Exact,
            ),
            branch::trail::PendingBoundDelta::new(
                pick(1),
                domain::Side::Upper,
                5,
                branch::trail::BoxOrigin::Exact,
            ),
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let t0 = clk.spent_sub_ticks();
        let lazy = super::LazyNodeBoxes::from_parts(&km, &tr, &fixings, &deltas, &mut clk);
        capture_work.push(clk.spent_sub_ticks() - t0);
        // Stale contents of the reused buffer must not survive a refill.
        let mut eager = trail::Trail::from_model(&km).boxes().repeat(2);
        super::tree_heur_ctx::fill_dense_node_boxes(&tr, &fixings, &deltas, &mut eager);
        assert_ne!(
            eager.as_slice(),
            trail::Trail::from_model(&km).boxes(),
            "n={n}"
        );
        assert_eq!(lazy.build(&mut clk), eager, "n={n}");
    }
    assert!(
        capture_work.windows(2).all(|w| w.first() == w.last()),
        "{capture_work:?}"
    );
}

#[test]
fn worker_cut_sync_detects_pool_eviction_and_generation_reuse_cleanly() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let mut shared_pool = pool::CutPool::with_capacity(16);
    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(prob.validity(), false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    let c1 = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 1), (x1, 1)],
        1,
        proof.clone(),
    )
    .expect("c1");
    let s1 = shared_pool.insert(c1).expect("insert1");

    let mk_view = |pool_arc: Arc<pool::CutPool>, rev: u64| super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(pool_arc),
                rev,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    let view1 = mk_view(Arc::new(shared_pool.clone()), 1);
    sync_worker_pool_cuts(&mut slot, &view1).expect("sync1");
    assert_eq!(slot.worker_cuts.len(), 1);
    assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);

    // Evict s1 and insert replacement cut reusing slot 0 with bumped generation.
    let _removed = shared_pool.remove(s1.row_ref);
    let c2 = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 2), (x1, 1)], 2, proof).expect("c2");
    let s2 = shared_pool.insert(c2).expect("insert2");
    assert_eq!(s2.row_ref, s1.row_ref);
    assert!(s2.generation > s1.generation);

    let view2 = mk_view(Arc::new(shared_pool), 2);
    sync_worker_pool_cuts(&mut slot, &view2).expect("sync2");
    assert_eq!(slot.worker_cuts.len(), 1);
    assert_eq!(slot.worker_cuts.first().map(|r| r.stamped), Some(s2));
    // Rebuilt LP session must contain strictly the new cut (count = 1), never stale row!
    assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 1);
}

#[test]
fn tree_heur_budget_proportions_lns_to_node_lp_on_low_lp_blocks() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let wu = clock::DetClock::work_units_to_sub_ticks;

    let mut metrics = metrics::Metrics::new();
    metrics.record_phase(metrics::Phase::RootLp, wu(400_000));
    metrics.record_phase(metrics::Phase::NodeLp, wu(512));

    let view = super::EpochSharedView {
        ctx,
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: Some(milp_exact::number::Rational::from(10_i64)),
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 1,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 1,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 1,
            metrics,
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    // Without samples or sufficient NodeLp, one useful call (~800k WU) exceeds the initial open
    // allowance (2 * 262,144 = 524,288 WU), so the unified gate pauses RINS until LP work grows.
    let rins = super::heur::RuleFamily::Rins;
    let need = super::tree_heur::tree_lns_need(&view, rins);
    assert!(need >= wu(800_000) && need < wu(801_000), "{need}");
    assert_eq!(
        super::tree_heur::compute_tree_heur_budget(&view, rins, need, None),
        None
    );
    let round_budget = super::tree_heur::compute_tree_heur_budget(
        &view,
        super::heur::RuleFamily::Rounding,
        0,
        None,
    )
    .expect("funded tree budget");
    assert!(
        round_budget < wu(8_192),
        "low NodeLp must keep standard tree heur budget proportional ({round_budget})"
    );

    let mut high_metrics = metrics::Metrics::new();
    high_metrics.merge_delta(&metrics::MetricsDelta {
        nodes_processed: 600,
        ..Default::default()
    });
    high_metrics.record_phase(metrics::Phase::RootLp, wu(2_000_000));
    high_metrics.record_phase(metrics::Phase::NodeLp, wu(6_000_000));
    let high_view = super::EpochSharedView {
        clock_ctx: super::snapshot::EpochClockContext {
            metrics: high_metrics,
            ..view.clock_ctx
        },
        ..view
    };
    let rins_high = super::tree_heur::compute_tree_heur_budget(&high_view, rins, need, None)
        .expect("funded tree LNS budget at high NodeLp");
    let rins_allowance = high_view.runtime.heur_scheduler.tree_rule_allowance(
        rins,
        wu(6_000_000),
        wu(2_000_000),
        600,
        &high_view.runtime.search_regime,
        need,
        &high_view.mip_policy.heur.submip,
    );
    let expected_rins_slice = (rins_allowance.remaining_sub_ticks / 10)
        .min(wu(8_000_000) / 10)
        .max(need.min(rins_allowance.remaining_sub_ticks));
    assert_eq!(
        rins_high, expected_rins_slice,
        "LNS call slice damps by min(remaining / 10, cum_lp / 10) and floors at min_useful.min(remaining)"
    );
    let clamped_budget =
        super::tree_heur::compute_tree_heur_budget(&high_view, rins, need, Some(wu(2_048)))
            .expect("funded tree budget");
    assert_eq!(
        clamped_budget,
        wu(2_048),
        "phase remaining cap must hard-clamp tree LNS budget"
    );
    let dive_budget = super::tree_heur::compute_tree_heur_budget(
        &high_view,
        super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
        0,
        None,
    )
    .expect("funded tree budget");
    let std_allowance = high_view.runtime.heur_scheduler.tree_rule_allowance(
        super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
        wu(6_000_000),
        wu(2_000_000),
        600,
        &high_view.runtime.search_regime,
        1,
        &high_view.mip_policy.heur.submip,
    );
    let expected_std_slice = (std_allowance.remaining_sub_ticks / 10).min(wu(8_000_000) / 10);
    assert_eq!(
        dive_budget, expected_std_slice,
        "Standard call slice is damped by min(remaining / 10, cum_lp / 10)"
    );
    let pump_budget = super::tree_heur::compute_tree_heur_budget(
        &high_view,
        super::heur::RuleFamily::FeasibilityPump,
        0,
        None,
    )
    .expect("funded tree budget");
    assert_eq!(pump_budget, dive_budget);
    let lp_free_budget = super::tree_heur::compute_tree_heur_budget(
        &high_view,
        super::heur::RuleFamily::Rounding,
        0,
        None,
    )
    .expect("funded tree budget");
    assert_eq!(
        lp_free_budget, expected_std_slice,
        "LP-free Standard call shares damped allowance slice"
    );

    // A phase cap below the smallest useful call skips the rule.
    let dive_rule = super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional);
    let (dive_floor, _) = super::tree_heur::standard_rule_bounds(&high_view, dive_rule);
    assert!(dive_floor > wu(10_000).saturating_mul(4));
    assert_eq!(
        super::tree_heur::compute_tree_heur_budget(&high_view, dive_rule, 0, Some(dive_floor - 1)),
        None
    );
    assert_eq!(
        super::tree_heur::compute_tree_heur_budget(&high_view, dive_rule, 0, Some(dive_floor)),
        Some(dive_floor)
    );
}

#[test]
fn single_worker_execute_preserves_plunge_child_order() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(3),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 2), (x1, 3), (x2, 5)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
    let mut queue = super::store::FrontierQueue::new(mip.branch.node_selection);
    queue.push(root_node);
    let popped = queue.pop_next().expect("root popped");

    let view = super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    let assignment = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::NodeBatch,
        node: Some(popped),
        tree_heur: None,
        tree_heur_cap_sub_ticks: None,
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };
    let res = super::execute::execute_worker_assignment(&mut slot, &assignment, &view, None)
        .expect("worker step");

    assert_eq!(
        res.tree.spawned.len(),
        2,
        "root LP relaxation is fractional and must branch"
    );
    let expected_plunge_delta = res
        .tree
        .spawned
        .first()
        .and_then(|n| n.payload.deltas.last())
        .map(|d| (d.column, d.side, d.value));
    for child in res.tree.spawned {
        queue.push(child);
    }
    let plunged = queue.pop_next().expect("plunged child");
    let actual_delta = plunged
        .payload
        .deltas
        .last()
        .map(|d| (d.column, d.side, d.value));
    assert_eq!(
        actual_delta, expected_plunge_delta,
        "SingleWorker must plunge into spawned[0] first"
    );
}

#[test]
fn worker_cut_sync_retains_root_cuts_in_generation_order_before_tree_cuts() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..4).map(|_| b.add_binary().expect("x")).collect();
    for i in 0..4 {
        let x_a = vars.get(i).copied().expect("xa");
        let x_b = vars.get((i + 1) % 4).copied().expect("xb");
        b.add_linear_domain(
            vec![(x_a, 1), (x_b, 1)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(
                u32::try_from(i).unwrap_or(0),
            )),
        )
        .expect("row");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    // Base cap = base_rows.div_ceil(2).max(32) = 32; 32 active root cuts remain retained.
    let mut shared_pool = pool::CutPool::with_capacity(128);
    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(prob.validity(), false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );

    // Insert 32 root cuts (activated in primary LP, activations >= 2), freeing slot 0 first so a
    // later cut reuses slot 0 with a higher generation.
    let mut root_refs = Vec::new();
    let x0 = vars.first().copied().expect("x0");
    let x1 = vars.get(1).copied().expect("x1");
    let sacrificial = cut::Cut::new(
        cut::SeparatorSlot::Mir,
        vec![(x0, 99), (x1, 1)],
        99,
        proof.clone(),
    )
    .expect("sac");
    let sac_ref = shared_pool.insert(sacrificial).expect("sac_ins");
    for k in 0..32_i64 {
        let c = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, k + 1), (x1, 1)],
            k + 2,
            proof.clone(),
        )
        .expect("root_cut");
        let sref = shared_pool.insert(c).expect("root_ins");
        shared_pool.mark_active(sref.row_ref);
        root_refs.push(sref);
    }
    let _ = shared_pool.remove(sac_ref.row_ref);
    // Reusing freed slot 0 for a later tree cut (activations == 1, age == 0, higher generation).
    let tree_reused = cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 77), (x1, 2)], 78, proof)
        .expect("tree_cut");
    let tree_sref = shared_pool.insert(tree_reused).expect("tree_ins");
    assert_eq!(tree_sref.row_ref, sac_ref.row_ref);

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let view = super::EpochSharedView {
        ctx,
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(shared_pool)),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    sync_worker_pool_cuts(&mut slot, &view).expect("sync");
    assert_eq!(slot.worker_cuts.len(), 32);
    let retained: Vec<_> = slot.worker_cuts.iter().map(|r| r.stamped).collect();
    assert!(
        !retained.contains(&tree_sref),
        "later unactivated tree cut reusing slot 0 must not displace root cuts"
    );
    assert_eq!(
        retained, root_refs,
        "root cuts must be retained in chronological generation order matching primary_lp"
    );
    assert!(
        slot.state
            .pending
            .metrics
            .phase_sub_ticks
            .get(metrics::Phase::RestartLexHandoff.index())
            .copied()
            .unwrap_or(0)
            > 0,
        "cut pool scan and insertion must be charged honestly to DetClock"
    );
}

#[test]
fn worker_cut_sync_scales_past_256_active_root_cuts_without_thrashing() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 2)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut shared_pool = pool::CutPool::with_capacity(512);
    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(prob.validity(), false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    for k in 0..300_i64 {
        let c = cut::Cut::new(
            cut::SeparatorSlot::Mir,
            vec![(x0, k + 1), (x1, 1)],
            k + 2,
            proof.clone(),
        )
        .expect("cut");
        let sref = shared_pool.insert(c).expect("ins");
        shared_pool.mark_active(sref.row_ref);
    }

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let view = super::EpochSharedView {
        ctx,
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(shared_pool)),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    sync_worker_pool_cuts(&mut slot, &view).expect("sync");
    assert_eq!(slot.worker_cuts.len(), 300);
    assert_eq!(slot.state.relaxation.lp.dynamic_cut_count(), 300);
}

#[test]
fn tree_lns_cap_reaches_submip_work_cap_and_deferred_root_fires_once() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear_domain(
        vec![(x0, 2), (x1, 2), (x2, 2)],
        domain::Range::AtLeast(3),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 2), (x1, 3), (x2, 5)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mut mip = policy::MipPolicy::default();
    mip.heur.submip.submip_work_cap = policy::DetBudget::from_ticks(2_048);
    let wu = clock::DetClock::work_units_to_sub_ticks;

    let mut high_metrics = metrics::Metrics::new();
    high_metrics.record_phase(metrics::Phase::RootLp, wu(6_000_000));
    high_metrics.record_phase(metrics::Phase::NodeLp, wu(6_000_000));

    let view = super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 16,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 2,
            metrics: high_metrics,
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    // 12M lp_ref damped to remaining / 10 under the unified allowance formula, clamped by phase rem cap.
    let rins_allowance = view.runtime.heur_scheduler.tree_rule_allowance(
        super::heur::RuleFamily::Rins,
        view.clock_ctx
            .metrics
            .phase_sub_ticks(metrics::Phase::NodeLp),
        view.clock_ctx
            .metrics
            .phase_sub_ticks(metrics::Phase::RootLp),
        view.clock_ctx.metrics.nodes_processed(),
        &view.runtime.search_regime,
        0,
        &view.mip_policy.heur.submip,
    );
    let unclipped =
        super::tree_heur::compute_tree_heur_budget(&view, super::heur::RuleFamily::Rins, 0, None)
            .expect("funded tree budget");
    assert_eq!(unclipped, rins_allowance.remaining_sub_ticks / 10);
    let bounded = super::tree_heur::compute_tree_heur_budget(
        &view,
        super::heur::RuleFamily::Rins,
        0,
        Some(wu(300_000)),
    )
    .expect("funded tree budget");
    assert_eq!(bounded, wu(300_000));

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let assign = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::HeuristicRule(super::heur::RuleFamily::FeasibilityPump),
        node: None,
        tree_heur: Some(super::heur::RuleFamily::FeasibilityPump),
        tree_heur_cap_sub_ticks: Some(wu(524_288)),
        heur_mode: epoch::TreeHeurMode::DeferredRoot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };
    let res1 =
        super::execute::execute_worker_assignment(&mut slot, &assign, &view, None).expect("run1");
    assert!(slot.heur_runtime.deferred_root_fired);
    assert!(res1.primal.heur_delta.deferred_root_fired);
    assert!(!res1.primal.heur_delta.events.is_empty());
    assert!(!res1.primal.candidates.is_empty());

    let res2 =
        super::execute::execute_worker_assignment(&mut slot, &assign, &view, None).expect("run2");
    assert!(res2.primal.heur_delta.events.is_empty());

    // Even after a cheap early rejection lowers 2 * w / n below lns_need, dispatch refuses to
    // launch LNS when the assigned cap is below lns_need.
    let mut cheap_miss_sched = scheduler::HeurScheduler::default();
    cheap_miss_sched.record_rule_outcome(
        heur::ExecutionStage::Tree,
        Some(heur::RuleFamily::Rins),
        scheduler::IncumbentOutcome::NoImprovement,
        0.0,
        wu(100),
        wu(100_000),
    );
    let rins_view = super::EpochSharedView {
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(cheap_miss_sched),
            ..view.runtime
        },
        ..view
    };
    let lns_need = super::tree_heur::tree_lns_need(&rins_view, heur::RuleFamily::Rins);
    assert!(lns_need > wu(200));
    let undersized = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::HeuristicRule(heur::RuleFamily::Rins),
        node: None,
        tree_heur: Some(heur::RuleFamily::Rins),
        tree_heur_cap_sub_ticks: Some(lns_need - 1),
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };
    let skipped = super::tree_heur::dispatch_worker_tree_heur(
        &mut slot,
        &rins_view,
        &undersized,
        super::tree_heur_ctx::TreeNodeHeurContext {
            local_boxes: None,
            node_primals: None,
            node_lower_bound: None,
            live_lp: super::tree_heur_ctx::LiveLpAccess::Detached,
            stop_sub_ticks: None,
        },
        None,
    )
    .expect("undersized LNS skips cleanly");
    assert!(skipped.heur_delta.events.is_empty());
    assert!(skipped.candidates.is_empty());
}

#[test]
fn eval_relaxed_obj_uses_active_lex_level_slot() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 10), (x1, 1)],
        1_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("lvl0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 2), (x1, 7)],
        3_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("lvl1");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = state::LevelContext::new(bundle, 1, None).unwrap();
    let primals = [1.0_f64, 0.5_f64];

    let val = super::live_dive::eval_relaxed_obj_f64(
        &ctx.problems.kernel_model,
        ctx.objective.active_slot,
        &primals,
    );
    assert!((val - 8.5).abs() < 1e-12);
}

#[test]
fn node_batch_executes_credit_gated_live_node_dive_without_tree_heur_slot() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
    for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        b.add_linear_domain(
            vec![
                (vars.get(a).copied().expect("a"), 1),
                (vars.get(b_idx).copied().expect("b"), 1),
            ],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    let view = super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 4,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 1,
            metrics: m,
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    let assign = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::NodeBatch,
        node: Some(root_node),
        tree_heur: None,
        tree_heur_cap_sub_ticks: None,
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };

    let res = super::execute::execute_worker_assignment(&mut slot, &assign, &view, None)
        .expect("node batch with live dive ok");
    assert!(
        !res.primal.candidates.is_empty(),
        "live-node warm-basis dive must discover an incumbent even when assignment.tree_heur is None"
    );
    let mut merged = scheduler::HeurScheduler::default();
    merged.merge_delta(&res.primal.heur_delta);
    assert!(!res.primal.heur_delta.events.is_empty());
    assert!(
        res.primal
            .heur_delta
            .events
            .iter()
            .any(|ev| ev.outcome == scheduler::IncumbentOutcome::FoundIncumbent)
    );
    assert!(slot.heur_runtime.live_dive_spent_sub_ticks > 0);
    for arm in milp_model::kernel::dive::DiveArm::ALL {
        let dive_rule = super::heur::RuleFamily::Dive(arm);
        assert_eq!(
            merged.tree_family_average_work_sub_ticks(dive_rule),
            0,
            "live-node dive must not contaminate periodic offline Dive average work"
        );
        assert_eq!(
            merged.account(dive_rule).calls,
            0,
            "live-node dive must not mutate periodic Dive(arm) calls"
        );
        assert_eq!(
            merged.account(dive_rule).consecutive_misses,
            0,
            "live-node dive must not mutate periodic Dive(arm) consecutive_misses"
        );
    }
    assert_eq!(
        merged.tree_heur_work_sub_ticks(),
        0,
        "live-node dive must not route work through periodic tree work"
    );
    assert!(
        merged.live_dive_work_sub_ticks() > 0,
        "live-node dive must track work in isolated live_dive_work_sub_ticks"
    );
    assert!(
        res.epoch_delta
            .metrics
            .phase_sub_ticks
            .get(metrics::Phase::TreeHeuristics.index())
            .copied()
            .unwrap_or(0)
            > 0
    );
}

#[test]
fn live_node_dive_not_suppressed_by_tie_bound_on_earlier_lex_level() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
    for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        b.add_linear_domain(
            vec![
                (vars.get(a).copied().expect("a"), 1),
                (vars.get(b_idx).copied().expect("b"), 1),
            ],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
    }
    // Level 0 and Level 1: tie on Level 0 does not close lexicographic search!
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("l0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, -1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("l1");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    // Simulate a worker having previously seen a higher local lower bound equal to incumbent.
    let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
    let inc_bound = milp_exact::number::Rational::from(4_i128);
    slot.heur_runtime.last_dual_bound_f64 = Some(4.0);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    let view = super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: Some(inc_bound),
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 4,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: Some(Arc::new(super::FractionalNodeSnapshot {
                depth: 0,
                primals: vec![0.5; 6],
                lower_bound: Some(milp_exact::number::Rational::from(4_i128)),
                local_boxes: super::LazyNodeBoxes::from_parts(
                    &ctx.problems.kernel_model,
                    slot.state.relaxation.trail.kernel(),
                    &Arc::new(Vec::new()),
                    &[],
                    &mut slot.state.runtime.clock,
                ),
            })),
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 1,
            metrics: m,
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    let assign = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::NodeBatch,
        node: Some(root_node),
        tree_heur: None,
        tree_heur_cap_sub_ticks: None,
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };

    let res = super::execute::execute_worker_assignment(&mut slot, &assign, &view, None)
        .expect("earlier lex tie node batch ok");
    assert!(
        !res.primal.heur_delta.events.is_empty(),
        "local/tie dual bound on Earlier lex level must not suppress live-node diving"
    );
}

#[test]
fn worker_tree_heur_candidate_sets_found_candidate_and_skips_redundant_live_dive() {
    let mut b = problem::builder::Builder::new();
    let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("x")).collect();
    for &(a, b_idx) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
        b.add_linear_domain(
            vec![
                (vars.get(a).copied().expect("a"), 1),
                (vars.get(b_idx).copied().expect("b"), 1),
            ],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
    }
    b.add_level(
        problem::objective::Sense::Minimize,
        vars.iter().map(|&v| (v, 1_i64)),
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let root_node = super::store::StoredNode::root(super::space::node::NodeId::new(0, 1), 0);
    let wu = clock::DetClock::work_units_to_sub_ticks;
    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(64_000));

    let view = super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 4,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 1,
            metrics: m,
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::Parallel,
            num_workers: 2,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    let assign = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: super::search::EpochTaskKind::NodeBatch,
        node: Some(root_node),
        tree_heur: Some(super::heur::RuleFamily::Rounding),
        tree_heur_cap_sub_ticks: Some(wu(16_384)),
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        apply_tree_cuts: false,
        work_cap_sub_ticks: mip.search.epoch.epoch_work_budget.sub_ticks(),
    };

    let res = super::execute::execute_worker_assignment(&mut slot, &assign, &view, None)
        .expect("node batch with periodic heur ok");
    assert!(
        !res.primal.candidates.is_empty(),
        "periodic Rounding should find an incumbent"
    );
    assert_eq!(
        slot.heur_runtime.live_dive_spent_sub_ticks, 0,
        "finding an incumbent in tree_heur::dispatch_worker_tree_heur must skip redundant live diving"
    );
    assert_eq!(
        res.primal.heur_delta.live_dive_work_sub_ticks, 0,
        "no live dive should run after tree heuristic finds a candidate"
    );
}

#[test]
fn live_dive_does_not_refill_after_restart_slot_rebuild_and_scales_across_workers() {
    let mut b = milp_core::problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        milp_core::domain::Range::AtLeast(1),
        milp_core::problem::constraint::Origin::Model(milp_core::problem::constraint::Tag::new(0)),
    )
    .expect("c0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let wu = clock::DetClock::work_units_to_sub_ticks;

    let mut m = metrics::Metrics::new();
    m.record_phase(metrics::Phase::NodeLp, wu(500_000));
    let mut global_sched = scheduler::HeurScheduler::default();
    // Simulated pre-restart spend exceeding live_cap (~72_204 WU at 500k NodeLp).
    let mut live_delta = scheduler::SchedulerDelta::new();
    live_delta.record_live_dive_work(wu(75_000));
    global_sched.merge_delta(&live_delta);

    let mip_one = policy::MipPolicy::default();
    // Fresh WorkerSlot built after RestartRoot has live_dive_spent_sub_ticks == 0.
    let rebuilt_slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip_one, 1).expect("slot");
    assert_eq!(rebuilt_slot.heur_runtime.live_dive_spent_sub_ticks, 0);

    let mk_view = |workers_u16: u16, hs: scheduler::HeurScheduler| {
        let mut mp = mip_one;
        mp.execution.workers = policy::WorkerCount::const_clamped(workers_u16);
        let topo = if workers_u16 > 1 {
            worker::ExecutionTopology::Parallel
        } else {
            worker::ExecutionTopology::SingleWorker
        };
        super::EpochSharedView {
            ctx: Arc::clone(&ctx),
            mip_policy: mp,
            tables: super::snapshot::EpochSharedTables {
                pool: super::snapshot::SharedTableSnapshot {
                    table: Some(Arc::new(pool::CutPool::with_capacity(8))),
                    rev: 1,
                    last_writer: None,
                },
                clauses: super::snapshot::SharedTableSnapshot {
                    table: Some(Arc::new(conflict::ConflictStore::from_policy(&mp.kernel))),
                    rev: 1,
                    last_writer: None,
                },
                clause_log: crate::commit::clause_log::ClauseLog::default(),
                pseudocosts: super::snapshot::SharedTableSnapshot {
                    table: Some(Arc::new(super::branch::PseudocostTable::new())),
                    rev: 1,
                    last_writer: None,
                },
            },
            bounds: super::snapshot::EpochBoundsSnapshot {
                global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
                best_dual_bound: None,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: Arc::new(Vec::new()),
                nodes_explored: 50,
            },
            primals: super::snapshot::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(Vec::new()),
                incumbent_rev: 0,
                root_primals: None,
                frac_snapshot: None,
            },
            clock_ctx: super::snapshot::EpochClockContext {
                remaining_work_sub_ticks: None,
                epoch_index: 5,
                metrics: m.clone(),
                level_sub_ticks_at_epoch_start: 0,
                cumulative_sub_ticks_at_epoch_start: 0,
            },
            runtime: super::snapshot::EpochRuntimeMeta {
                heur_scheduler: Arc::new(hs),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                topology: topo,
                num_workers: usize::from(workers_u16),
            },
            #[cfg(feature = "vipr")]
            vipr: super::snapshot::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            },
        }
    };

    let view_after_restart = mk_view(1, global_sched);
    let mut post_restart_sched =
        super::live_dive::build_worker_live_scheduler(&rebuilt_slot, &view_after_restart);
    assert_eq!(
        post_restart_sched.live_dive_credit_sub_ticks(),
        0,
        "exhausted global live-dive spend must persist across RestartRoot slot rebuild"
    );
    assert!(
        post_restart_sched
            .grant_live_dive_credit(
                wu(500_000),
                &view_after_restart.runtime.search_regime,
                &mip_one.heur
            )
            .is_none(),
        "post-restart worker must not refill pre-restart NodeLp live-dive budget"
    );

    // Parallel W = 8 workers share global live-dive budget rather than multiplying by 8.
    let s1_zero = super::live_dive::build_worker_live_scheduler(
        &rebuilt_slot,
        &mk_view(1, scheduler::HeurScheduler::default()),
    )
    .live_dive_credit_sub_ticks();
    let s8_zero = super::live_dive::build_worker_live_scheduler(
        &rebuilt_slot,
        &mk_view(8, scheduler::HeurScheduler::default()),
    )
    .live_dive_credit_sub_ticks();
    assert!(s8_zero > 0);
    assert!(
        s8_zero.saturating_mul(8) <= s1_zero,
        "8 parallel workers aggregate initial credit ({} * 8) must not exceed 1-worker global cap ({s1_zero})",
        s8_zero
    );

    let mut partial_sched = scheduler::HeurScheduler::default();
    let mut p_delta = scheduler::SchedulerDelta::new();
    p_delta.record_live_dive_work(wu(40_000));
    partial_sched.merge_delta(&p_delta);
    let s8_spent =
        super::live_dive::build_worker_live_scheduler(&rebuilt_slot, &mk_view(8, partial_sched))
            .live_dive_credit_sub_ticks();
    assert!(
        s8_spent.saturating_mul(8) <= s1_zero.saturating_sub(wu(40_000)),
        "8 workers must subtract global spend across all workers (rem={}*8 vs cap={})",
        s8_spent,
        s1_zero.saturating_sub(wu(40_000))
    );
}

#[test]
fn tree_lns_assignments_do_not_inherit_local_boxes_while_standard_and_deferred_do() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let view = super::EpochSharedView {
        ctx,
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(&mip.kernel))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    let mk_assign = |heur_mode, tree_heur| epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: crate::EpochTaskKind::NodeBatch,
        node: None,
        work_cap_sub_ticks: 1_000,
        heur_mode,
        tree_heur,
        tree_heur_cap_sub_ticks: tree_heur.map(|_| 1_000),
        apply_tree_cuts: false,
    };

    for global_lns in [
        super::heur::RuleFamily::Rens,
        super::heur::RuleFamily::Crossover,
        super::heur::RuleFamily::Rins,
        super::heur::RuleFamily::Dins,
    ] {
        let assign = mk_assign(epoch::TreeHeurMode::SingleSlot, Some(global_lns));
        assert!(
            !gating::assignment_needs_local_boxes(&view, &assign),
            "global LNS rule {global_lns:?} must ignore local node branching boxes"
        );
    }

    for local_rule in [
        super::heur::RuleFamily::LocalBranching,
        super::heur::RuleFamily::Proximity,
        super::heur::RuleFamily::Rounding,
        super::heur::RuleFamily::Dive(milp_model::kernel::dive::DiveArm::Fractional),
        super::heur::RuleFamily::Shift,
    ] {
        let assign = mk_assign(epoch::TreeHeurMode::SingleSlot, Some(local_rule));
        assert!(
            gating::assignment_needs_local_boxes(&view, &assign),
            "local rule {local_rule:?} must retain local node boxes"
        );
    }

    let deferred = mk_assign(epoch::TreeHeurMode::DeferredRoot, None);
    assert!(gating::assignment_needs_local_boxes(&view, &deferred));
}

#[test]
fn worker_assignment_prunes_dead_below_clauses_and_preserves_global_clauses() {
    use milp_core::space::{self, validity};
    use milp_exact::number;

    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    let x2 = b.add_binary().expect("x2");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtMost(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row0");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1), (x2, 1)],
        0_i64,
        problem::objective::HoldRule::Exact,
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();

    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let level0 = problem::objective::LevelId::new(0);
    let global = structure::global_validity();
    let stale_node = space::node::NodeId::new(0, 99);
    let stale_lin = space::node::Lineage::root(stale_node);
    let root_id = space::node::NodeId::new(0, 0);
    let node_id = space::node::NodeId::new(0, 1);
    let node_lin = space::node::Lineage::root(root_id).child(node_id);

    let g_id = slot
        .local_clauses
        .insert_with_lbd(
            &[trail::Literal::upper(x1, 0), trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(global, false),
            2,
            level0,
            None,
            &mut clk,
        )
        .expect("global");
    let stale_id = slot
        .local_clauses
        .insert_with_lbd(
            &[trail::Literal::lower(x2, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(stale_node), false),
            1,
            level0,
            Some(&stale_lin),
            &mut clk,
        )
        .expect("stale");
    let node_local_id = slot
        .local_clauses
        .insert_with_lbd(
            &[trail::Literal::upper(x0, 0), trail::Literal::lower(x1, 1)],
            validity::ValidityGuard::from_authorized(validity::Validity::below(node_id), false),
            2,
            level0,
            Some(&node_lin),
            &mut clk,
        )
        .expect("node_local");
    slot.cursors.clauses_rev = 1;
    assert_eq!(slot.local_clauses.local_unit_count(), 1);
    assert_eq!(slot.local_clauses.local_multi_count(), 1);

    let node = super::store::StoredNode::new(
        node_id,
        super::store::NodeTreeMeta {
            depth: 1,
            generation: 0,
            lineage: node_lin,
            parent: Some(root_id),
            last_branch_col: Some(x0),
        },
        super::store::NodeBoundMeta {
            lower: None,
            estimate: number::Rational::zero(),
            parent_lp_obj: None,
        },
        vec![branch::trail::PendingBoundDelta::new(
            x0,
            domain::Side::Lower,
            1,
            branch::trail::BoxOrigin::Exact,
        )],
    );
    let view = super::EpochSharedView {
        ctx,
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: None,
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: None,
                rev: 1,
                last_writer: Some((clock::WorkerId::MAIN, 1)),
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: None,
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };
    let assign = epoch::WorkerEpochAssignment {
        worker_id: clock::WorkerId::MAIN,
        kind: crate::EpochTaskKind::NodeBatch,
        node: Some(node),
        work_cap_sub_ticks: 100_000,
        heur_mode: epoch::TreeHeurMode::SingleSlot,
        tree_heur: None,
        tree_heur_cap_sub_ticks: None,
        apply_tree_cuts: false,
    };

    let res = super::execute::execute_worker_assignment(&mut slot, &assign, &view, None)
        .expect("worker assignment");
    assert!(res.tree.spawned.is_empty());
    assert!(!slot.local_clauses.has_local_clauses());
    assert!(slot.local_clauses.clause_validity(stale_id).is_none());
    assert!(slot.local_clauses.clause_validity(node_local_id).is_none());
    assert_eq!(slot.local_clauses.clause_validity(g_id), Some(global));
}

#[test]
fn cut_sync_skips_diverged_local_pool_when_table_is_none_and_syncs_coord_pool() {
    let mut b = problem::builder::Builder::new();
    let x0 = b.add_binary().expect("x0");
    let x1 = b.add_binary().expect("x1");
    b.add_linear_domain(
        vec![(x0, 1), (x1, 1)],
        domain::Range::AtLeast(1),
        problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
    )
    .expect("row");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x0, 1), (x1, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 1).expect("slot");

    let proof = cut_proof::CutProof::combined(
        validity::ValidityGuard::from_authorized(ctx.objective.base_validity, false),
        cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
    );
    let local_cut =
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1)], 1, proof.clone()).expect("local cut");
    let coord_cut =
        cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x1, 1)], 1, proof).expect("coord cut");
    let _local_ref = slot.local_pool.insert(local_cut).expect("ins local");
    let mut coord_pool = pool::CutPool::with_capacity(16);
    let coord_ref = coord_pool.insert(coord_cut).expect("ins coord");

    let make_view = |table: Option<Arc<pool::CutPool>>| super::EpochSharedView {
        ctx: Arc::clone(&ctx),
        mip_policy: mip,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table,
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: None,
                rev: 0,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: None,
                rev: 0,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 0,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    };

    // With `table: None`, cut_sync must NOT read `slot.local_pool` or advance `cuts_rev`.
    sync_worker_pool_cuts(&mut slot, &make_view(None)).expect("skip none");
    assert!(slot.worker_cuts.is_empty());
    assert_eq!(slot.cursors.cuts_rev, 0);

    // With authoritative coordinator pool, cut_sync adopts coord_pool's StampedPoolRef.
    sync_worker_pool_cuts(&mut slot, &make_view(Some(Arc::new(coord_pool)))).expect("sync coord");
    assert_eq!(slot.cursors.cuts_rev, 1);
    assert_eq!(slot.worker_cuts.len(), 1);
    assert_eq!(slot.worker_cuts.first().map(|r| r.stamped), Some(coord_ref));
}

#[test]
fn compute_epoch_gen_rejects_overflow_instead_of_saturating() {
    assert_eq!(super::execute::compute_epoch_gen(0, 0).unwrap(), 1);
    assert_eq!(super::execute::compute_epoch_gen(0, 3).unwrap(), 4);
    assert_eq!(super::execute::compute_epoch_gen(2, 5).unwrap(), 2_054);

    // Largest epoch_index whose worker 0 still fits in u32::MAX: (u32::MAX - 1) / 1024.
    let max_epoch_w0 = (u64::from(u32::MAX) - 1) / 1_024;
    assert_eq!(
        super::execute::compute_epoch_gen(max_epoch_w0, 0).unwrap(),
        max_epoch_w0 as u32 * 1_024 + 1
    );
    // Next epoch overflows u32 and must return a loud SearchError::Invariant.
    let err_u32 = super::execute::compute_epoch_gen(max_epoch_w0 + 1, 0).unwrap_err();
    assert!(matches!(
        err_u32,
        crate::SearchError::Invariant { detail }
            if detail.at() == "node_tasks::execute::epoch_gen_overflow"
    ));
    // u64 multiplication overflow must also return a loud SearchError::Invariant.
    let err_u64 = super::execute::compute_epoch_gen(u64::MAX, 0).unwrap_err();
    assert!(matches!(
        err_u64,
        crate::SearchError::Invariant { detail }
            if detail.at() == "node_tasks::execute::epoch_gen_overflow"
    ));
}

/// Each shared incumbent reaches a worker's pool exactly as if the whole shared pool were offered
/// again, although new entries are inserted by objective, ahead of or between those already offered.
#[test]
fn shared_incumbents_are_offered_once_wherever_they_are_inserted() {
    let mut b = problem::builder::Builder::new();
    let x = b.add_integer(0, 1_000).expect("x");
    b.add_level(
        problem::objective::Sense::Minimize,
        vec![(x, 1)],
        0_i64,
        problem::objective::HoldRule::exact(),
    )
    .expect("obj");
    let prob = Arc::new(b.build().expect("prob"));
    let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).expect("ctx"));
    let mip = policy::MipPolicy::default();
    let workers = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("two"));
    let km = &ctx.problems.kernel_model;
    let lowered = Arc::new(milp_model::lp_bridge::direct::lower_kernel_model(km).expect("lp"));
    let runner = barrier::BarrierRunner::new_with_lowered(
        workers,
        exec::SolveId::new(1),
        &ctx,
        lowered,
        None,
        &mip,
        0,
    )
    .expect("runner");
    let mut coord = commit::CoordinatorState::new(commit::CoordinatorInit {
        mip_policy: mip,
        frontier: store::FrontierQueue::new(mip.branch.node_selection),
        cut_pool: pool::CutPool::with_capacity(4),
        fixings: reduced_costs::GlobalFixingTable::new(),
        incumbent: None,
        incumbent_kernel_pool: Vec::new(),
        best_dual_bound: None,
        held_limits: Vec::new(),
        root_primals: None,
    });
    let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("slot");
    let mut full = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).expect("full");
    let values = |slot: &super::WorkerSlot| -> Vec<_> {
        let entries = slot.heur_suite.pool.entries();
        entries.iter().map(|e| e.candidate.values.clone()).collect()
    };

    let plan = epoch::EpochPlan {
        assignments: vec![epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::MAIN,
            kind: crate::EpochTaskKind::NodeBatch,
            node: None,
            work_cap_sub_ticks: 0,
            heur_mode: epoch::TreeHeurMode::SingleSlot,
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            apply_tree_cuts: false,
        }],
    };

    for step in 0..40_i64 {
        let objective = number::Rational::from((step * 377 + 500) % 1_000);
        let added = commit::push_incumbent_kernel_pool(
            &mut coord.primal_dual.incumbent_kernel_pool,
            heur::PrimalCandidate {
                values: vec![objective.clone()],
                objective,
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
        );
        assert!(added);
        coord.primal_dual.incumbent_rev += 1;
        if step % 3 == 1 {
            continue;
        }
        let view = runner
            .build_epoch_view(barrier::EpochViewInput {
                coord: &coord,
                ctx: &ctx,
                mip_policy: &mip,
                metrics: &metrics::Metrics::new(),
                heur_scheduler: &scheduler::HeurScheduler::default(),
                search_regime: milp_model::kernel::regime::SearchRegime::default(),
                global_clock: &clock::GlobalClock::new(mip.execution.family_weights()),
                plan: &plan,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
            })
            .expect("view");
        super::live_dive::sync_worker_epoch_state(&mut slot, &view).expect("sync");
        full.offered_incumbents = Arc::default();
        super::live_dive::sync_worker_epoch_state(&mut full, &view).expect("sync");
        assert_eq!(values(&slot), values(&full), "step={step}");
        assert_eq!(
            slot.heur_suite.pool.best().map(|e| &e.candidate.values),
            coord
                .primal_dual
                .incumbent_kernel_pool
                .first()
                .map(|c| &c.values)
        );
    }
}

// The tree verifies under the slot's remaining work like every other stage: a verdict reached at
// the stop is dropped.
#[test]
fn a_tree_candidate_verified_at_the_stop_is_dropped() {
    let problem = milp_testkit::test_model! {
        vars: { x: bin, y: bin },
        rows: [[(x, 1), (y, 1)] >= 1],
        obj: min [(x, 1), (y, 1)],
    };
    let bundle = state::ProblemBundle::unreduced(Arc::new(problem)).unwrap();
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let view = bare_view(&ctx, mip);
    // Every run starts from the same work already on the slot's clock.
    let verified = |stop: Option<u64>| {
        let mut slot = new_worker_slot(clock::WorkerId::MAIN, &ctx, &mip, 0).unwrap();
        slot.state.runtime.clock.charge_sub_ticks(1_000);
        let before = slot.state.runtime.clock.spent_sub_ticks();
        let point = heur::PrimalCandidate {
            values: [1, 0].map(number::Rational::from).to_vec(),
            objective: number::Rational::from(1),
            source: heur::CandidateSource::Rounding,
            rule: None,
        };
        let accepted = super::tree_heur_ctx::evaluate_tree_candidates(
            &mut slot,
            &view,
            vec![point],
            stop.map(|stop| before + stop),
            None,
        );
        let spent = slot.state.runtime.clock.spent_sub_ticks() - before;
        (accepted.len(), spent)
    };

    let (accepted, cost) = verified(None);
    assert_eq!(accepted, 1);
    assert!(cost > 0);
    assert_eq!(verified(Some(cost)), (0, cost));
    assert_eq!(verified(Some(cost + 1)), (1, cost));
    assert_eq!(verified(Some(0)), (0, 0));
}

// A view with empty tables, no incumbent and no work limit.
fn bare_view(
    ctx: &Arc<state::LevelContext>,
    mip_policy: policy::MipPolicy,
) -> super::EpochSharedView {
    super::EpochSharedView {
        ctx: Arc::clone(ctx),
        mip_policy,
        tables: super::snapshot::EpochSharedTables {
            pool: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(pool::CutPool::with_capacity(4))),
                rev: 1,
                last_writer: None,
            },
            clauses: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(conflict::ConflictStore::from_policy(
                    &mip_policy.kernel,
                ))),
                rev: 1,
                last_writer: None,
            },
            clause_log: crate::commit::clause_log::ClauseLog::default(),
            pseudocosts: super::snapshot::SharedTableSnapshot {
                table: Some(Arc::new(super::branch::PseudocostTable::new())),
                rev: 1,
                last_writer: None,
            },
        },
        bounds: super::snapshot::EpochBoundsSnapshot {
            global_fixings: Arc::new(Vec::<reduced_costs::GlobalFixing>::new()),
            best_dual_bound: None,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: Arc::new(Vec::new()),
            nodes_explored: 0,
        },
        primals: super::snapshot::EpochPrimalSnapshots {
            incumbent_kernel_pool: Arc::new(Vec::new()),
            incumbent_rev: 0,
            root_primals: None,
            frac_snapshot: None,
        },
        clock_ctx: super::snapshot::EpochClockContext {
            remaining_work_sub_ticks: None,
            epoch_index: 1,
            metrics: metrics::Metrics::new(),
            level_sub_ticks_at_epoch_start: 0,
            cumulative_sub_ticks_at_epoch_start: 0,
        },
        runtime: super::snapshot::EpochRuntimeMeta {
            heur_scheduler: Arc::new(scheduler::HeurScheduler::default()),
            search_regime: milp_model::kernel::regime::SearchRegime::default(),
            topology: worker::ExecutionTopology::SingleWorker,
            num_workers: 1,
        },
        #[cfg(feature = "vipr")]
        vipr: super::snapshot::EpochViprContext {
            snapshot: None,
            leaf_model: None,
        },
    }
}

// A plan naming a worker the runner has no slot for breaks an invariant; the model is fine.
#[test]
fn an_epoch_without_the_workers_slot_is_an_invariant_error() {
    let problem = milp_testkit::test_model! {
        vars: { x: bin },
        rows: [],
        obj: min [(x, 1)],
    };
    let bundle = state::ProblemBundle::unreduced(Arc::new(problem)).unwrap();
    let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
    let mip = policy::MipPolicy::default();
    let lowered = Arc::new(
        milp_model::lp_bridge::direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap(),
    );
    let runner = barrier::BarrierRunner::new_with_lowered(
        exec::Execution::Inline,
        exec::SolveId::new(0),
        &ctx,
        lowered,
        None,
        &mip,
        0,
    )
    .unwrap();
    let plan = epoch::EpochPlan {
        assignments: vec![epoch::WorkerEpochAssignment {
            worker_id: clock::WorkerId::new(5),
            kind: super::search::EpochTaskKind::NodeBatch,
            node: None,
            tree_heur: None,
            tree_heur_cap_sub_ticks: None,
            heur_mode: epoch::TreeHeurMode::SingleSlot,
            apply_tree_cuts: false,
            work_cap_sub_ticks: 1,
        }],
    };
    let err = runner
        .run_epoch(&plan, &Arc::new(bare_view(&ctx, mip)), None, None)
        .map(|_| ())
        .unwrap_err();
    assert!(matches!(
        err,
        crate::SearchError::Invariant { detail } if detail.at() == "barrier::missing_worker_slot"
    ));
}
