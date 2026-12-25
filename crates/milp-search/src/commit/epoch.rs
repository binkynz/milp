//! Barrier epoch commit consolidating worker deltas, bounds, cuts, clauses, and proofs.

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::clock;
use milp_core::problem;
use milp_cuts::pool;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{estimate, metrics};
use milp_model::policy;

use super::records;
use crate::branch::{self, learn, state};
#[cfg(feature = "vipr")]
use crate::vipr_bridge;
use crate::{self as search, node_tasks};

/// Summary returned by [`commit_barrier_epoch`].
pub(crate) struct CommitSummary {
    pub(crate) incumbent_improved: bool,
    pub(crate) dual_bound_improved: bool,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_budget_capped: bool,
}

/// Shared mutable targets updated atomically inside [`commit_barrier_epoch`].
pub(crate) struct CommitTargets<'a> {
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) global_metrics: &'a mut metrics::Metrics,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_rec: Option<&'a mut cert::ViprRecorder>,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Commits all worker deltas from a completed barrier epoch strictly in canonical `WorkerId` order,
/// conserving `GlobalLowerBound`, advancing `GlobalClock`, syncing learned clauses/cuts, and
/// stitching VIPR proof fragments (`#[cfg(feature = "vipr")]`).
pub(crate) fn commit_barrier_epoch(
    coord: &mut super::CoordinatorState,
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    mut results: Vec<node_tasks::WorkerTaskResult>,
    targets: CommitTargets<'_>,
) -> Result<CommitSummary, search::SearchError> {
    results.sort_by_key(|r| r.worker_id);

    let prev_inc_obj = coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let prev_lb = coord.primal_dual.best_dual_bound.clone();

    let single_worker_id = if results.len() == 1 {
        results.first().map(|r| r.worker_id)
    } else {
        None
    };
    let mut clk_deltas = Vec::with_capacity(results.len());
    let mut learned_clauses_batch = Vec::new();
    let mut separated_cuts_batch = Vec::new();
    let mut ps_updated = false;
    let mut epoch_heur_delta = scheduler::SchedulerDelta::new();
    let mut rens_ran_in_epoch = false;
    let mut best_epoch_snap: Option<node_tasks::FractionalNodeSnapshot> = None;
    let mut max_cooldown_steps = 0_u32;
    let mut epoch_sb_improved = 0_usize;
    let mut epoch_sb_zero_gain = 0_usize;
    #[cfg(feature = "vipr")]
    let mut fragments = Vec::new();

    // Workers count as run one after another, so an incumbent's stamp is the work spent ahead of
    // its worker plus the worker's own up to it, whatever the rest of the epoch spent.
    let mut worker_start_sub_ticks = targets.global_clock.cumulative_sub_ticks();
    coord.tree.tree_estimate.begin_barrier(
        coord.restart.generation,
        targets.global_clock.cumulative_sub_ticks(),
        estimate::bound_value(prev_lb.as_ref()),
    );
    #[cfg(debug_assertions)]
    let unattributed_before = targets
        .global_clock
        .cumulative_sub_ticks()
        .checked_sub(targets.global_metrics.total_phase_sub_ticks());
    for res in results {
        let start_sub_ticks = worker_start_sub_ticks;
        worker_start_sub_ticks = start_sub_ticks.saturating_add(res.clock_delta.sub_ticks());
        records::record_node_overhead(targets.global_metrics, &res);
        coord
            .tree
            .tree_estimate
            .merge_barrier_delta(res.tree.tree_delta);
        coord.tree.open.record_leaf_closure(res.leaf_closure_proof);
        clk_deltas.push(res.clock_delta);
        targets.global_metrics.merge_delta(&res.epoch_delta.metrics);
        coord.tree.closes.merge(&res.epoch_delta.closes);
        let rens_ran = res.primal.heur_delta.events.iter().any(|ev| {
            matches!(
                ev.lane,
                scheduler::RuleLane::Rule {
                    rule: Some(heur::RuleFamily::Rens),
                    ..
                }
            )
        });
        if rens_ran {
            rens_ran_in_epoch = true;
        }
        if !res.primal.heur_delta.is_empty() {
            targets.heur_scheduler.merge_delta(&res.primal.heur_delta);
            epoch_heur_delta.merge(&res.primal.heur_delta);
        }

        if let Some(primals) = res.primal.last_primals {
            coord.snapshots.last_primals = Some(Arc::new(primals));
        }
        if let Some(snap) = res.primal.frac_snapshot
            && node_tasks::snapshot::is_better_frac_snapshot(&snap, best_epoch_snap.as_ref())
        {
            best_epoch_snap = Some(snap);
        }

        // Merge verified incumbent candidates deterministically.
        for found in res.primal.candidates {
            let cand = found.record;
            if let Some(crushed) = super::crush_incumbent_for_pool(ctx, &cand)
                && super::push_incumbent_kernel_pool(
                    &mut coord.primal_dual.incumbent_kernel_pool,
                    crushed,
                )
            {
                coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);
            }
            let better = coord.primal_dual.incumbent.as_ref().is_none_or(|old| {
                cand.point.objective < old.point.objective
                    || (ctx.objective.position == problem::objective::Position::Earlier
                        && cand.point.objective == old.point.objective
                        && cand.rank_objectives < old.rank_objectives)
            });
            if better {
                coord.primal_dual.solutions_found =
                    coord.primal_dual.solutions_found.saturating_add(1);
                targets
                    .observer
                    .on_event(&search::SearchEvent::IncumbentAccepted {
                        level: ctx.objective.active_level,
                        objective: cand.point.objective.clone(),
                        source: cand.point.source,
                        cumulative_sub_ticks: start_sub_ticks.saturating_add(found.found_sub_ticks),
                    });
                coord.primal_dual.incumbent_rev = coord.primal_dual.incumbent_rev.saturating_add(1);
                search::adopt_incumbent(&mut coord.primal_dual.incumbent, cand);
                coord.tree.open.set_incumbent_present(policy::Switch::On);
            }
        }

        for mut child in res.tree.spawned {
            if child.id.sequence() == 0 && child.id.epoch() == 0 {
                child.id = coord.tree.node_allocator.next_id();
            }
            coord.tree.open.push_spawned(child);
        }

        if let Some(paused) = res.tree.paused_task {
            coord.tree.open.push_paused(paused);
        }

        if !res.epoch_delta.learned_clauses.is_empty() {
            learned_clauses_batch.extend(res.epoch_delta.learned_clauses);
        }
        if !res.epoch_delta.global_fixings.is_empty()
            && coord
                .fixings
                .table
                .merge_fixings(&res.epoch_delta.global_fixings)
                > 0
        {
            coord.fixings.rev = coord.fixings.rev.saturating_add(1);
        }
        let mut ps_delta = res.epoch_delta.pseudocosts;
        if !ps_delta.observations.is_empty()
            || !ps_delta.sb_rounds.is_empty()
            || ps_delta.cooldown_steps > 0
        {
            ps_updated = true;
        }
        max_cooldown_steps = max_cooldown_steps.max(ps_delta.cooldown_steps);
        ps_delta.cooldown_steps = 0;
        for round in ps_delta.sb_rounds.drain(..) {
            match round {
                branch::SbRoundOutcome::ImprovedBoundOrCutoff => {
                    epoch_sb_improved = epoch_sb_improved.saturating_add(1);
                }
                branch::SbRoundOutcome::ZeroGain => {
                    epoch_sb_zero_gain = epoch_sb_zero_gain.saturating_add(1);
                }
            }
        }
        coord.tables.pending_pseudocosts.merge_from(ps_delta);

        if !res.separated_cuts.is_empty() {
            separated_cuts_batch.extend(res.separated_cuts);
        }

        #[cfg(feature = "vipr")]
        if let Some(f) = res.vipr_fragment {
            fragments.push(f);
        }
    }

    if rens_ran_in_epoch {
        coord.snapshots.last_rens_frac_snapshot_rev = coord.snapshots.last_frac_snapshot_rev;
    }
    if let Some(snap) = best_epoch_snap {
        coord.snapshots.last_frac_snapshot = Some(Arc::new(snap));
        coord.snapshots.last_frac_snapshot_rev =
            coord.snapshots.last_frac_snapshot_rev.saturating_add(1);
    }
    coord.tables.pending_pseudocosts.cooldown_steps = coord
        .tables
        .pending_pseudocosts
        .cooldown_steps
        .max(max_cooldown_steps);
    if epoch_sb_improved > 0 || epoch_sb_zero_gain > 0 {
        if epoch_sb_improved >= epoch_sb_zero_gain {
            coord
                .tables
                .pending_pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ImprovedBoundOrCutoff);
        } else {
            coord
                .tables
                .pending_pseudocosts
                .sb_rounds
                .push(branch::SbRoundOutcome::ZeroGain);
        }
    }
    if !coord.tables.pending_pseudocosts.observations.is_empty()
        || !coord.tables.pending_pseudocosts.sb_rounds.is_empty()
        || coord.tables.pending_pseudocosts.cooldown_steps > 0
    {
        coord.tables.pending_pseudocosts.flush_into(
            Arc::make_mut(&mut coord.tables.pseudocosts.table),
            mip_policy.branch.scoring,
            mip_policy.branch.sb_backoff,
        );
    } else {
        coord.tables.pending_pseudocosts.conflict_bumps.clear();
        coord.tables.pending_pseudocosts.inference_bumps.clear();
    }
    if ps_updated {
        let prev_rev = coord.tables.pseudocosts.rev;
        coord.tables.pseudocosts.rev = coord.tables.pseudocosts.rev.saturating_add(1);
        coord.tables.pseudocosts.last_writer = single_worker_id.map(|w| (w, prev_rev));
    }

    targets.global_clock.merge_deltas(clk_deltas);

    if !learned_clauses_batch.is_empty() {
        let mut dummy_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        learn::ConflictAnalyzer::apply_epoch_clauses(
            Arc::make_mut(&mut coord.tables.clauses.table),
            &learned_clauses_batch,
            ctx.objective.active_level,
            None,
            &mut dummy_clk,
        );
        let prev_rev = coord.tables.clauses.rev;
        coord.tables.clauses.rev = coord.tables.clauses.rev.saturating_add(1);
        coord.tables.clauses.last_writer = single_worker_id.map(|w| (w, prev_rev));
        let d = dummy_clk.take_delta();
        targets
            .global_metrics
            .record_phase(metrics::Phase::NodeOverhead, d.sub_ticks());
        targets.global_clock.merge_deltas([d]);
    }
    // Every barrier charges its clock work to some phase, so the unattributed remainder (work
    // merged before the tree) never grows.
    #[cfg(debug_assertions)]
    debug_assert_eq!(
        targets
            .global_clock
            .cumulative_sub_ticks()
            .checked_sub(targets.global_metrics.total_phase_sub_ticks()),
        unattributed_before
    );

    if !separated_cuts_batch.is_empty() {
        let pool_mut = Arc::make_mut(&mut coord.tables.cuts.table);
        let mut touched = false;
        let mut created = false;
        for c in separated_cuts_batch {
            if !crate::root_tasks::accept_nonbin_cut(
                &ctx.problems.problem,
                &c,
                &mip_policy.search.par_root,
            ) {
                continue;
            }
            if let Some(inserted) = pool_mut.insert_tracked(c) {
                touched = true;
                created |= matches!(inserted, pool::Inserted::New(_));
            }
        }
        // A barrier that only re-submits pooled cuts adds nothing for them to compete with.
        if created {
            let max_age = mip_policy
                .cuts
                .tail_off
                .stagnation_rounds
                .get()
                .saturating_mul(4);
            let _purged = pool_mut.age_and_purge(max_age, |_| true);
            let excess = pool_mut
                .len()
                .saturating_sub(mip_policy.cuts.pool_capacity.as_usize());
            let _trimmed = pool_mut.purge_oldest(excess);
        }
        if touched {
            coord.tables.cuts.rev = coord.tables.cuts.rev.saturating_add(1);
            // Do not elide CutPool broadcasts via last_writer: single-worker local_pool
            // diverges with node-local and dormant cuts, so StampedPoolRef identities must
            // always be synchronized from the coordinator pool.
            coord.tables.cuts.last_writer = None;
        }
    }

    let strict_eq_cutoff = ctx.objective.position == milp_core::problem::objective::Position::Last
        && ctx.problems.problem.tie().entries().is_empty();
    if let Some(ref inc) = coord.primal_dual.incumbent {
        let pruned = coord
            .tree
            .open
            .prune_dominated(&inc.point.objective, strict_eq_cutoff);
        let mut fathomed = estimate::TreeDelta::default();
        fathomed.record_pruned(pruned.weight, pruned.count);
        coord.tree.tree_estimate.merge_barrier_delta(fathomed);
    }
    let frontier = coord.open_frontier();
    let progress = coord
        .tree
        .tree_estimate
        .end_barrier(targets.global_clock.cumulative_sub_ticks(), &frontier);
    targets.global_metrics.record_tree_progress(progress);

    let mut candidate_lb = coord.tree.open.min_dual_bound();
    if coord.tree.open.is_exhausted()
        && let Some(ref inc) = coord.primal_dual.incumbent
    {
        candidate_lb = Some(inc.point.objective.clone());
    }
    if let Some(next_lb) = candidate_lb
        && coord
            .primal_dual
            .best_dual_bound
            .as_ref()
            .is_none_or(|old| next_lb > *old)
    {
        coord.primal_dual.best_dual_bound = Some(next_lb);
    }

    #[cfg(feature = "vipr")]
    let vipr_budget_capped = vipr_bridge::stitch_epoch_fragments(targets.vipr_rec, fragments)?;

    coord.epoch_index = coord.epoch_index.saturating_add(1);

    targets
        .observer
        .on_event(&search::SearchEvent::EpochCommitted {
            level: ctx.objective.active_level,
            epoch: coord.epoch_index,
            nodes_explored: targets.global_metrics.nodes_processed(),
            best_dual_bound: coord.primal_dual.best_dual_bound.clone(),
            cumulative_sub_ticks: targets.global_clock.cumulative_sub_ticks(),
            tree_progress: progress,
        });

    let new_inc_obj = coord
        .primal_dual
        .incumbent
        .as_ref()
        .map(|inc| inc.point.objective.clone());
    let incumbent_improved = new_inc_obj != prev_inc_obj;
    let dual_bound_improved = coord.primal_dual.best_dual_bound != prev_lb;

    Ok(CommitSummary {
        incumbent_improved,
        dual_bound_improved,
        heur_delta: epoch_heur_delta,
        #[cfg(feature = "vipr")]
        vipr_budget_capped,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{self, builder, objective};
    use milp_core::{clock, domain, space};
    use milp_cuts::pool;
    use milp_exact::number;
    use milp_heur::scheduler;
    use milp_model::kernel::{cut, cut_proof, estimate, metrics};
    use milp_model::policy;

    use crate as search;
    use crate::branch::{eval, reduced_costs, state, store, worker};
    use crate::commit;
    use crate::epoch;
    use crate::node_tasks::{self, snapshot};

    struct NoopObserver;

    impl search::SearchObserver for NoopObserver {
        fn on_event(&mut self, _event: &search::SearchEvent) {}
    }

    fn make_worker_result(
        worker_id: clock::WorkerId,
        cuts: Vec<cut::Cut>,
    ) -> node_tasks::WorkerTaskResult {
        let mut clk = clock::DetClock::new(worker_id, clock::FamilyWeights::uniform());
        node_tasks::WorkerTaskResult {
            worker_id,
            epoch_delta: worker::WorkerEpochDelta::default(),
            tree: snapshot::WorkerTreeOutput {
                spawned: Vec::new(),
                paused_task: None,
                tree_delta: milp_model::kernel::estimate::TreeDelta::default(),
            },
            primal: snapshot::WorkerPrimalOutput {
                candidates: Vec::new(),
                heur_delta: scheduler::SchedulerDelta::new(),
                last_primals: None,
                frac_snapshot: None,
            },
            separated_cuts: cuts,
            leaf_closure_proof: eval::LeafClosureProof::Proven,
            clock_delta: clk.take_delta(),
            #[cfg(feature = "vipr")]
            vipr_fragment: None,
        }
    }

    fn run_epoch_with_cuts(
        ctx: &state::LevelContext,
        mip: &policy::MipPolicy,
        results: Vec<node_tasks::WorkerTaskResult>,
    ) -> usize {
        let mut coord = coordinator(mip);
        commit_results(&mut coord, ctx, mip, results);

        coord.tables.cuts.table.len()
    }

    fn coordinator(mip: &policy::MipPolicy) -> commit::CoordinatorState {
        commit::CoordinatorState::new(commit::CoordinatorInit {
            mip_policy: *mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(64),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: None,
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: None,
            held_limits: Vec::new(),
            root_primals: None,
        })
    }

    fn commit_results(
        coord: &mut commit::CoordinatorState,
        ctx: &state::LevelContext,
        mip: &policy::MipPolicy,
        results: Vec<node_tasks::WorkerTaskResult>,
    ) {
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut gmetrics = metrics::Metrics::new();
        let mut gheur = scheduler::HeurScheduler::from_heur_policy(&mip.heur);
        let mut obs = NoopObserver;
        let _ = super::commit_barrier_epoch(
            coord,
            ctx,
            mip,
            results,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut gmetrics,
                heur_scheduler: &mut gheur,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .unwrap();
    }

    /// Cuts `x <= upper` age only when a barrier adds one, and a resubmitted cut never ages out.
    #[test]
    fn only_new_cuts_age_the_shared_pool() {
        let mut mb = builder::Builder::new();
        let x = mb.add_integer(0, 100).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mip = policy::MipPolicy::default();
        let proof = cut_proof::CutProof::combined(
            ctx.objective.base_validity,
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        let make = |upper| {
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x, 1)], upper, proof.clone()).unwrap()
        };
        let mut coord = coordinator(&mip);
        let submit = |coord: &mut commit::CoordinatorState, uppers: &[i64]| {
            let cuts = uppers.iter().map(|&u| make(u)).collect();
            let result = make_worker_result(clock::WorkerId::MAIN, cuts);
            commit_results(coord, &ctx, &mip, vec![result]);
        };
        let age_of = |coord: &commit::CoordinatorState, upper| {
            let entries = &coord.tables.cuts.table;
            entries
                .iter()
                .find(|e| e.cut().upper() == upper)
                .map(pool::PoolEntry::age)
        };

        submit(&mut coord, &[1, 2]);
        let start = age_of(&coord, 2);
        for _ in 0..50 {
            submit(&mut coord, &[1]);
        }
        assert_eq!(coord.tables.cuts.table.len(), 2);
        assert_eq!(age_of(&coord, 2), start, "a duplicate leaves other ages");
        assert_eq!(age_of(&coord, 1), Some(0), "a duplicate resets its own age");

        for upper in 10..60 {
            submit(&mut coord, &[1, upper]);
        }
        assert!(age_of(&coord, 1).is_some(), "resubmitted at every barrier");
        assert_eq!(age_of(&coord, 2), None, "unused past the age limit");
    }

    #[test]
    fn commit_barrier_epoch_applies_nonbin_guard_uniformly_and_exempts_exact_lazy_cuts() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 100).unwrap();
        let x1 = mb.add_integer(0, 100).unwrap();
        let _ = mb
            .add_level(
                objective::Sense::Minimize,
                vec![(x0, 1), (x1, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut mip = policy::MipPolicy::default();
        mip.search.par_root.nonbin_cut_guard = policy::Switch::On;
        mip.search.par_root.nonbin_cut_max_shift = policy::ShiftCap::new(4).unwrap();

        // High-dynamism non-binary heuristic cut (ratio 1000 > 2^4 = 16).
        let heur_proof = cut_proof::CutProof::combined(
            ctx.objective.base_validity,
            cut_proof::CombinedProof::new(
                Vec::new(),
                Vec::new(),
                1,
                cut_proof::RoundMode::IntegerRounded,
            ),
        );
        let high_dyn_heur = cut::Cut::new(
            cut::SeparatorSlot::Gomory,
            vec![(x0, 1), (x1, 1_000)],
            5_000,
            heur_proof,
        )
        .unwrap();

        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![make_worker_result(
                    clock::WorkerId::MAIN,
                    vec![high_dyn_heur.clone()],
                )],
            ),
            0,
            "single-worker epoch must apply nonbin_cut_guard just like multi-worker epochs"
        );
        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![
                    make_worker_result(clock::WorkerId::MAIN, vec![high_dyn_heur]),
                    make_worker_result(clock::WorkerId::new(1), Vec::new()),
                ],
            ),
            0
        );

        // High-dynamism non-binary exact lazy cut must be accepted for BOTH 1-worker and 2-worker epochs.
        let lazy_row = milp_core::problem::constraint::LinearConstraint::new(
            vec![(x0, 1), (x1, 1_000)],
            domain::Range::AtMost(5_000),
        );
        let high_dyn_lazy = crate::branch::candidate_lazy::lazy_rows_to_cuts(
            &[(milp_core::space::lazy::Id::new(0), lazy_row)],
            &ctx.problems.postsolve,
            ctx.objective.base_validity,
        )
        .cuts
        .pop()
        .unwrap();
        assert!(crate::branch::candidate_lazy::is_exact_lazy_cut(
            &high_dyn_lazy
        ));

        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![make_worker_result(
                    clock::WorkerId::MAIN,
                    vec![high_dyn_lazy.clone()],
                )],
            ),
            1
        );
        assert_eq!(
            run_epoch_with_cuts(
                &ctx,
                &mip,
                vec![
                    make_worker_result(clock::WorkerId::MAIN, vec![high_dyn_lazy]),
                    make_worker_result(clock::WorkerId::new(1), Vec::new()),
                ],
            ),
            1
        );
    }

    #[test]
    fn commit_dual_bound_includes_paused_tasks() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        b.add_linear_domain(
            vec![(x0, 1)],
            domain::Range::AtLeast(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("row");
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

        let make_node = |id: u64, lb: Option<i64>| {
            let mut node = store::StoredNode::root(space::node::NodeId::new(0, id), 0);
            node.bound.lower = lb.map(number::Rational::from);
            node
        };
        let make_paused = |id: u64, lb: Option<i64>| {
            let node = make_node(id, lb);
            epoch::PausedNodeRecord::from_node(
                clock::WorkerId::new(0),
                node,
                store::PausedTaskKind::NodeLp,
            )
        };
        let run_commit = |frontier_lbs: &[Option<i64>],
                          paused_lbs: &[Option<i64>],
                          prev_lb: Option<i64>,
                          leaf_proof: eval::LeafClosureProof| {
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            for (i, lb) in frontier_lbs.iter().enumerate() {
                frontier.push(make_node(u64::try_from(i + 1).expect("id"), *lb));
            }
            let mut coord = super::super::CoordinatorState::new(super::super::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: prev_lb.map(number::Rational::from),
                held_limits: Vec::new(),
                root_primals: None,
            });
            for (i, lb) in paused_lbs.iter().enumerate() {
                coord
                    .tree
                    .open
                    .push_paused(make_paused(u64::try_from(100 + i).expect("id"), *lb));
            }
            let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
            let mut metrics = metrics::Metrics::new();
            let mut heur_scheduler = scheduler::HeurScheduler::default();
            let mut obs = NoopObserver;
            let worker = node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(0),
                epoch_delta: crate::branch::worker::WorkerEpochDelta::default(),
                tree: node_tasks::snapshot::WorkerTreeOutput {
                    spawned: Vec::new(),
                    paused_task: None,
                    tree_delta: estimate::TreeDelta::default(),
                },
                primal: node_tasks::snapshot::WorkerPrimalOutput {
                    candidates: Vec::new(),
                    heur_delta: scheduler::SchedulerDelta::new(),
                    last_primals: None,
                    frac_snapshot: None,
                },
                separated_cuts: Vec::new(),
                leaf_closure_proof: leaf_proof,
                clock_delta: clock::ClockDelta::zero(clock::WorkerId::new(0)),
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            };
            super::commit_barrier_epoch(
                &mut coord,
                &ctx,
                &mip,
                vec![worker],
                super::CommitTargets {
                    global_clock: &mut gclk,
                    global_metrics: &mut metrics,
                    heur_scheduler: &mut heur_scheduler,
                    #[cfg(feature = "vipr")]
                    vipr_rec: None,
                    observer: &mut obs,
                },
            )
            .expect("commit");
            coord.primal_dual.best_dual_bound
        };

        // 1. Paused task below all frontier nodes prevents raising dual bound past the paused task.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[Some(10)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 2. Paused task above previous bound but below frontier min raises only to the paused bound.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[Some(25)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(25_i64))
        );
        // 3. Unbounded paused task prevents raising dual bound to frontier min.
        assert_eq!(
            run_commit(
                &[Some(50), Some(60)],
                &[None],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 4. Empty frontier with bounded paused task raises to paused task min.
        assert_eq!(
            run_commit(
                &[],
                &[Some(30), Some(40)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(30_i64))
        );
        // 5. Empty frontier with unbounded paused task leaves dual bound unchanged.
        assert_eq!(
            run_commit(
                &[],
                &[Some(30), None],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 6. Unbounded frontier node prevents raising dual bound to paused task min.
        assert_eq!(
            run_commit(
                &[None, Some(50)],
                &[Some(25)],
                Some(10),
                eval::LeafClosureProof::Proven
            ),
            Some(number::Rational::from(10_i64))
        );
        // 7. Unproved leaf closure freezes dual bound even with bounded paused task and empty frontier.
        assert_eq!(
            run_commit(&[], &[Some(30)], Some(10), eval::LeafClosureProof::Unproved),
            Some(number::Rational::from(10_i64))
        );
        // 8. Unproved leaf closure freezes dual bound even with bounded frontier and no paused tasks.
        assert_eq!(
            run_commit(&[Some(50)], &[], Some(10), eval::LeafClosureProof::Unproved),
            Some(number::Rational::from(10_i64))
        );
    }
}
