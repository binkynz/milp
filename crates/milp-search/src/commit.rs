//! Deterministic barrier commit conserving `GlobalLowerBound`, merging `DetClock` deltas,
//! clauses, cuts, pseudocosts, incumbents, pruning, and VIPR stitching.

use std::sync::{Arc, Mutex};

use milp_core::{clock, problem};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, verify as heur_verify};
use milp_model::kernel::{conflict, estimate};
use milp_model::policy;

mod cache;
mod epoch;
mod polish;
mod records;
mod verify;

use self::cache::ActiveGlobalFixingsCache;
pub(crate) use self::epoch::{CommitSummary, CommitTargets, commit_barrier_epoch};
pub(crate) use self::polish::{PolishCallContext, maybe_run_polish};
pub(crate) use self::records::{
    GlobalFixingsState, PrimalDualState, RestartBaseline, SearchTreeState, SharedTables,
    SnapshotLedger, VersionedTable, push_distinct_incumbent_entry,
};
pub(crate) use self::verify::{
    StartOffers, apply_incumbent_reduced_cost_fixings, build_opt_witness,
    verify_carried_or_warm_incumbent,
};
use crate as search;
use crate::branch::{self, eval, pseudocost, reduced_costs, state, store};

/// Mutable coordinator-owned shared search state conserved across barrier commits.
pub(crate) struct CoordinatorState {
    pub(crate) epoch_index: u64,
    pub(crate) tables: SharedTables,
    pub(crate) fixings: GlobalFixingsState,
    pub(crate) tree: SearchTreeState,
    pub(crate) primal_dual: PrimalDualState,
    pub(crate) restart: RestartBaseline,
    pub(crate) snapshots: SnapshotLedger,
}

impl CoordinatorState {
    /// Initializes coordinator search tables from policy and opening Node 0 results.
    pub(crate) fn new(init: CoordinatorInit) -> Self {
        let conflict_store = conflict::ConflictStore::from_policy(&init.mip_policy.kernel);
        let mut allocator = store::NodeAllocator::new(0, 1);
        allocator.reset_epoch(0, 1);
        let mut pool = Vec::new();
        for cand in init.incumbent_kernel_pool {
            let _ = push_incumbent_kernel_pool(&mut pool, cand);
        }
        let inc_rev = u64::from(init.incumbent.is_some() || !pool.is_empty());

        Self {
            epoch_index: 0,
            tables: SharedTables {
                cuts: VersionedTable::new(init.cut_pool),
                clauses: VersionedTable::new(conflict_store),
                pseudocosts: VersionedTable::new(branch::PseudocostTable::new(
                    0x9e37_79b9_7f4a_7c15,
                )),
                pending_pseudocosts: pseudocost::PendingPseudocostUpdates::new(),
            },
            fixings: GlobalFixingsState {
                table: init.fixings,
                rev: 0,
                active_cache: Mutex::new(None),
                orig_fixings: Vec::new(),
            },
            tree: SearchTreeState {
                frontier: init.frontier,
                node_allocator: allocator,
                paused_tasks: Vec::new(),
                tree_estimate: estimate::TreeEstimator::default(),
                leaf_closure_proof: eval::LeafClosureProof::Proven,
            },
            primal_dual: PrimalDualState {
                incumbent: init.incumbent,
                incumbent_rev: inc_rev,
                incumbent_kernel_pool: pool,
                best_dual_bound: init.best_dual_bound,
                held_limits: init.held_limits,
                held_level_ids: Vec::new(),
                solutions_found: 0,
                candidate_ray: None,
            },
            restart: RestartBaseline::default(),
            snapshots: SnapshotLedger {
                last_primals: init.root_primals.map(Arc::new),
                last_frac_snapshot: None,
                last_frac_snapshot_rev: 0,
                last_rens_frac_snapshot_rev: 0,
            },
        }
    }

    /// Returns `true` if any closed integral leaf lacked a confirmed dual bound.
    #[must_use]
    pub(crate) const fn has_unproved_leaf_closure(&self) -> bool {
        matches!(
            self.tree.leaf_closure_proof,
            eval::LeafClosureProof::Unproved
        )
    }

    /// Returns the cached active global fixings slice for `active_level`, recomputing only
    /// when `global_fixings` or search generation/pool state changed.
    pub(crate) fn active_global_fixings_slice(
        &self,
        active_level: problem::objective::LevelId,
    ) -> Arc<Vec<reduced_costs::GlobalFixing>> {
        let len = self.fixings.table.len();
        let mut guard = self
            .fixings
            .active_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.as_ref()
            && cached.level == active_level
            && cached.rev == self.fixings.rev
            && cached.generation == self.restart.generation
            && cached.pool_rev == self.tables.cuts.rev
            && cached.len == len
        {
            return Arc::clone(&cached.slice);
        }

        let slice = Arc::new(self.fixings.table.active_slice(active_level, None));
        *guard = Some(ActiveGlobalFixingsCache {
            level: active_level,
            rev: self.fixings.rev,
            generation: self.restart.generation,
            pool_rev: self.tables.cuts.rev,
            len,
            slice: Arc::clone(&slice),
        });

        slice
    }

    /// Tree still open, frontier nodes plus paused worker tasks, as the estimator sees it.
    pub(crate) fn open_frontier(&self) -> estimate::FrontierView {
        let mut frontier = estimate::FrontierView {
            weight: self.tree.frontier.open_weight(),
            bounds: self.tree.frontier.open_bounds(),
            incumbent: self
                .primal_dual
                .incumbent
                .as_ref()
                .map(|inc| inc.point.objective.to_f64_lossy()),
        };
        for p in &self.tree.paused_tasks {
            frontier.insert(
                p.node.tree.depth,
                estimate::bound_value(p.node.bound.lower.as_ref()),
            );
        }

        frontier
    }

    /// Closes the tree at a proof (optimality or infeasibility) at `cumulative_sub_ticks`: the
    /// proof prunes every node still open by bound, so all open weight counts as closed.
    pub(crate) fn close_tree_by_proof(
        &mut self,
        cumulative_sub_ticks: u64,
    ) -> estimate::TreeProgress {
        let frontier = self.open_frontier();
        self.tree.tree_estimate.close_by_proof(
            self.restart.generation,
            cumulative_sub_ticks,
            &frontier,
        )
    }
}

/// Inserts a distinct kernel-space primal candidate into the canonically sorted coordinator pool.
pub(crate) fn push_incumbent_kernel_pool(
    pool: &mut Vec<Arc<heur::PrimalCandidate>>,
    cand: heur::PrimalCandidate,
) -> bool {
    push_distinct_incumbent_entry(
        pool,
        Arc::new(cand),
        |existing, item| existing.values == item.values,
        |a, b| {
            a.objective.cmp(&b.objective).then_with(|| {
                a.rule
                    .map(heur::RuleFamily::index)
                    .cmp(&b.rule.map(heur::RuleFamily::index))
            })
        },
    )
}

/// Initialization arguments constructing [`CoordinatorState`] cleanly.
pub(crate) struct CoordinatorInit {
    pub(crate) mip_policy: policy::MipPolicy,
    pub(crate) frontier: store::FrontierQueue,
    pub(crate) cut_pool: pool::CutPool,
    pub(crate) fixings: reduced_costs::GlobalFixingTable,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_kernel_pool: Vec<heur::PrimalCandidate>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) root_primals: Option<Vec<f64>>,
}

pub(crate) fn crush_incumbent_for_pool(
    ctx: &state::LevelContext,
    inc: &search::IncumbentRecord,
) -> Option<heur::PrimalCandidate> {
    let values = ctx
        .problems
        .postsolve
        .crush_rational(&inc.point.values)
        .ok()?;
    let objective = heur_verify::evaluate_level_objective_exact(
        &ctx.problems.kernel_model,
        ctx.objective.active_slot,
        &values,
    );

    Some(heur::PrimalCandidate {
        values,
        objective,
        source: inc.point.source,
        rule: inc.point.rule,
    })
}

/// Enforces the strict anytime invariant: NEVER report `FeasibleStopped` without an incumbent.
pub(crate) fn strict_anytime_stop_status(
    incumbent: Option<&search::IncumbentRecord>,
    reason: clock::StopReason,
) -> search::SolveStatus {
    if incumbent.is_some() {
        search::SolveStatus::FeasibleStopped { reason }
    } else {
        search::SolveStatus::UnsettledStopped { reason }
    }
}

/// Announces `inc` as the newly accepted incumbent of `level` at `cumulative_sub_ticks`.
pub(crate) fn announce_incumbent(
    observer: &mut dyn search::SearchObserver,
    level: problem::objective::LevelId,
    inc: &search::IncumbentRecord,
    cumulative_sub_ticks: u64,
) {
    observer.on_event(&search::SearchEvent::IncumbentAccepted {
        level,
        objective: inc.point.objective.clone(),
        source: inc.point.source,
        cumulative_sub_ticks,
    });
}

/// Merges two optional incumbents, retaining the strictly smaller active objective.
pub(crate) fn merge_inc(
    a: Option<search::IncumbentRecord>,
    b: Option<search::IncumbentRecord>,
) -> Option<search::IncumbentRecord> {
    match (a, b) {
        (None, None) => None,
        (Some(x), None) | (None, Some(x)) => Some(x),
        (Some(x), Some(y)) => {
            if y.point.objective < x.point.objective {
                Some(y.succeeding(Some(&x)))
            } else {
                Some(x.succeeding(Some(&y)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::{clock, domain, problem, space};
    use milp_cuts::pool;
    use milp_exact::{number, value};
    use milp_heur::{self as heur, scheduler};
    use milp_model::lp_bridge::verify;
    use milp_model::policy;

    use crate as search;
    use crate::branch::{reduced_costs, state, store};
    use crate::node_tasks;

    #[test]
    fn incumbent_improvement_triggers_exact_global_reduced_cost_fixings() {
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
            vec![(x0, 2), (x1, 10)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = Arc::new(b.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip = policy::MipPolicy::default();

        // Root LP bound = 2, nonbasic x1 at lower bound 0 has exact |rc| = 8.
        let raw_rc = verify::RawReducedCostBundle {
            lp_bound: value::Value::from_i128(2),
            entries: vec![verify::RawReducedCost {
                column: x1,
                anchor_side: domain::Side::Lower,
                session_lower: 0,
                session_upper: 1,
                abs_rc: verify::ReducedCostMagnitude::from_rational(number::Rational::from(8_i64)),
            }],
        };
        let rc_table = reduced_costs::SafeReducedCostTable::from_root_outcome(
            ctx.objective.active_level,
            prob.validity(),
            0,
            &ctx.problems.problem,
            &raw_rc,
            &[],
        )
        .expect("rc table");

        // Loose incumbent (obj = 12, gap = 10 >= 8) cannot fix x1 yet.
        let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
            mip_policy: mip,
            frontier: store::FrontierQueue::new(mip.branch.node_selection),
            cut_pool: pool::CutPool::with_capacity(4),
            fixings: reduced_costs::GlobalFixingTable::new(),
            incumbent: Some(crate::test_support::incumbent(
                heur::PrimalCandidate {
                    values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                    objective: number::Rational::from(12_i64),
                    source: heur::CandidateSource::Rounding,
                    rule: None,
                },
                vec![number::Rational::from(12_i64)],
            )),
            incumbent_kernel_pool: Vec::new(),
            best_dual_bound: Some(number::Rational::from(2_i64)),
            held_limits: Vec::new(),
            root_primals: None,
        });
        assert_eq!(
            super::apply_incumbent_reduced_cost_fixings(&mut coord, &ctx, &mip, Some(&rc_table)),
            0
        );

        // Improved incumbent (obj = 9, gap = 7 < 8) fixes x1 <= 0 globally.
        coord.primal_dual.incumbent = Some(crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(0_i64)],
                objective: number::Rational::from(9_i64),
                source: heur::CandidateSource::Rins,
                rule: None,
            },
            vec![number::Rational::from(9_i64)],
        ));
        let added =
            super::apply_incumbent_reduced_cost_fixings(&mut coord, &ctx, &mip, Some(&rc_table));
        assert_eq!(added, 1);
        assert!(
            coord
                .fixings
                .table
                .active_slice(ctx.objective.active_level, None)
                .iter()
                .any(|f| {
                    f.column == x1
                        && f.side == domain::Side::Upper
                        && f.value == 0
                        && f.validity.reach()
                            == milp_core::space::validity::Reach::Level(ctx.objective.active_level)
                })
        );
    }

    #[test]
    fn crush_incumbent_for_pool_evaluates_reduced_space_objective_without_original_offset() {
        let mut orig_b = problem::builder::Builder::new();
        let ox0 = orig_b.add_binary().expect("ox0");
        let ox1 = orig_b.add_binary().expect("ox1");
        orig_b
            .add_linear_domain(
                vec![(ox1, 1)],
                domain::Range::Equal(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("fix_ox1");
        orig_b
            .add_linear_domain(
                vec![(ox0, 1), (ox1, 1)],
                domain::Range::AtLeast(1),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("row");
        orig_b
            .add_level(
                problem::objective::Sense::Minimize,
                vec![(ox0, 5), (ox1, 100)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");
        let orig_prob = Arc::new(orig_b.build().expect("orig"));
        let mip = policy::MipPolicy::default();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let (pre_out, _) = crate::restart::run_bounded_presolve(
            &orig_prob,
            mip.presolve,
            space::Acceptance::Every,
            &mip,
            &milp_model::ablation::AblationOverrides::default(),
            (&mut gclk, &mut clk),
            None,
        )
        .expect("presolve ok");
        let ctx = match pre_out {
            milp_presolve::record::Outcome::Reduced(red) => crate::restart::build_level_ctx(
                Arc::new(red.problem),
                orig_prob,
                red.postsolve,
                red.structure,
                0,
            )
            .expect("ctx"),
            other => panic!("expected Reduced presolve outcome, got {other:?}"),
        };
        let inc = crate::test_support::incumbent(
            heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64), number::Rational::from(1_i64)],
                objective: number::Rational::from(105_i64),
                source: heur::CandidateSource::Rounding,
                rule: None,
            },
            vec![number::Rational::from(105_i64)],
        );
        let crushed = super::crush_incumbent_for_pool(&ctx, &inc).expect("crushed");
        let expected_reduced = milp_heur::verify::evaluate_level_objective_exact(
            &ctx.problems.kernel_model,
            0,
            &crushed.values,
        );
        assert_eq!(crushed.objective, expected_reduced);
        assert_ne!(
            crushed.objective, inc.point.objective,
            "reduced-space objective must reflect presolve offset/scaling rather than copying original objective"
        );
    }

    #[test]
    fn commit_merges_sb_cooldown_with_max_and_majority_and_tracks_tree_rens() {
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
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip = policy::MipPolicy::default();
        mip.branch.sb_backoff.enabled = policy::Switch::On;
        mip.branch.sb_backoff.zero_gain_trigger_rounds = policy::PositiveCount::const_new(2);
        mip.branch.sb_backoff.base_cooldown_nodes = policy::PositiveCount::const_new(4);

        let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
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
        let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
        let mut metrics = milp_model::kernel::metrics::Metrics::new();
        let mut heur_scheduler = scheduler::HeurScheduler::default();
        let mut obs = search::NullObserver;

        let make_worker = |wid: u16,
                           sb_round: Option<crate::branch::SbRoundOutcome>,
                           cooldown_steps: u32,
                           rens_run: bool| {
            let mut ep_delta = crate::branch::worker::WorkerEpochDelta::default();
            if let Some(round) = sb_round {
                ep_delta.pseudocosts.sb_rounds.push(round);
            }
            ep_delta.pseudocosts.cooldown_steps = cooldown_steps;
            let mut wd = scheduler::SchedulerDelta::new();
            if rens_run {
                wd.record_rule_outcome(
                    heur::ExecutionStage::Tree,
                    Some(heur::RuleFamily::Rens),
                    scheduler::IncumbentOutcome::NoImprovement,
                    0.0,
                    1_024,
                    0,
                );
            }
            node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(wid),
                epoch_delta: ep_delta,
                tree: node_tasks::WorkerTreeOutput {
                    spawned: Vec::new(),
                    paused_task: None,
                    tree_delta: super::estimate::TreeDelta::default(),
                },
                primal: node_tasks::WorkerPrimalOutput {
                    candidates: Vec::new(),
                    heur_delta: wd,
                    last_primals: None,
                    frac_snapshot: None,
                },
                separated_cuts: Vec::new(),
                leaf_closure_proof: super::super::branch::eval::LeafClosureProof::Proven,
                clock_delta: clock::ClockDelta::zero(clock::WorkerId::new(wid)),
                #[cfg(feature = "vipr")]
                vipr_fragment: None,
            }
        };

        // Epoch 1: 3 workers report ZeroGain and 1 worker reports ImprovedBoundOrCutoff -> ZeroGain wins.
        let r1 = vec![
            make_worker(0, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(1, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(
                3,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                true,
            ),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r1,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit1");
        assert_eq!(heur_scheduler.account(heur::RuleFamily::Rens).calls, 1);
        assert_eq!(
            coord.snapshots.last_rens_frac_snapshot_rev,
            coord.snapshots.last_frac_snapshot_rev
        );
        assert!(!coord.tables.pseudocosts.table.in_cooldown());

        // Epoch 2: 3 ZeroGain + 1 ImprovedBoundOrCutoff reaches trigger=2 -> enters cooldown (4 nodes).
        let r2 = vec![
            make_worker(0, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(1, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(
                3,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r2,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit2");
        assert!(coord.tables.pseudocosts.table.in_cooldown());

        // Epoch 3: 4 workers each step 1 node during cooldown -> cooldown steps by max (1), not sum (4).
        let r3 = vec![
            make_worker(0, None, 1, false),
            make_worker(1, None, 1, false),
            make_worker(2, None, 1, false),
            make_worker(3, None, 1, false),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r3,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit3");
        assert!(
            coord.tables.pseudocosts.table.in_cooldown(),
            "cooldown of 4 must remain active after 1 parallel epoch (max=1, not sum=4)"
        );

        // Epoch 4: 2 ImprovedBoundOrCutoff vs 2 ZeroGain -> improved >= zero_gain resets cooldown.
        let r4 = vec![
            make_worker(
                0,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
            make_worker(
                1,
                Some(crate::branch::SbRoundOutcome::ImprovedBoundOrCutoff),
                0,
                false,
            ),
            make_worker(2, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
            make_worker(3, Some(crate::branch::SbRoundOutcome::ZeroGain), 0, false),
        ];
        super::commit_barrier_epoch(
            &mut coord,
            &ctx,
            &mip,
            r4,
            super::CommitTargets {
                global_clock: &mut gclk,
                global_metrics: &mut metrics,
                heur_scheduler: &mut heur_scheduler,
                #[cfg(feature = "vipr")]
                vipr_rec: None,
                observer: &mut obs,
            },
        )
        .expect("commit4");
        assert!(
            !coord.tables.pseudocosts.table.in_cooldown(),
            "improved >= zero_gain must clear SB cooldown"
        );
    }

    #[test]
    fn a_proof_closes_open_frontier_weight_across_frontier_sizes() {
        use milp_model::kernel::estimate;

        for n in [1_u64, 4, 32] {
            let mip = policy::MipPolicy::default();
            let mut frontier = store::FrontierQueue::new(mip.branch.node_selection);
            // Open nodes at depths 1..=n: half the tree's weight and less stay open.
            for i in 0..n {
                let mut node = store::StoredNode::root(space::node::NodeId::new(0, i + 1), 0);
                node.tree.depth = u32::try_from(i + 1).unwrap_or(u32::MAX);
                node.bound.lower = Some(number::Rational::from(5_i64));
                frontier.push(node);
            }
            let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
                mip_policy: mip,
                frontier,
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: None,
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(5_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            // One barrier settled the rest of the root's weight.
            let open = coord.open_frontier();
            coord.tree.tree_estimate.begin_barrier(0, 0, Some(5.0));
            let mut settled = estimate::TreeDelta::default();
            settled.record_pruned(estimate::node_weight(0) - open.weight, 1);
            coord.tree.tree_estimate.merge_barrier_delta(settled);
            let before = coord.tree.tree_estimate.end_barrier(10, &open);
            assert!(before.ppm() < 1_000_000, "n={n}");

            let proven = coord.close_tree_by_proof(20);
            assert_eq!(proven.ppm(), 1_000_000, "n={n}");
            assert_eq!(proven.remaining_work_sub_ticks(), Some(0), "n={n}");
        }
    }

    #[test]
    fn commit_prunes_dominated_paused_tasks_and_conserves_weight() {
        use milp_model::kernel::estimate;

        use crate::{epoch, node_tasks};

        for paused_count in [1_usize, 3, 6] {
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
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
            let mip = policy::MipPolicy::default();

            let mut coord = super::CoordinatorState::new(super::CoordinatorInit {
                mip_policy: mip,
                frontier: store::FrontierQueue::new(mip.branch.node_selection),
                cut_pool: pool::CutPool::with_capacity(4),
                fixings: reduced_costs::GlobalFixingTable::new(),
                incumbent: Some(crate::test_support::incumbent(
                    heur::PrimalCandidate {
                        values: vec![number::Rational::from(1_i64)],
                        objective: number::Rational::from(10_i64),
                        source: heur::CandidateSource::Rounding,
                        rule: None,
                    },
                    vec![number::Rational::from(10_i64)],
                )),
                incumbent_kernel_pool: Vec::new(),
                best_dual_bound: Some(number::Rational::from(2_i64)),
                held_limits: Vec::new(),
                root_primals: None,
            });
            for i in 0..paused_count {
                let mut node = store::StoredNode::root(
                    space::node::NodeId::new(0, u64::try_from(i + 1).unwrap_or(1)),
                    0,
                );
                node.tree.depth = 2;
                // Half have lower bound >= incumbent (dominated), half < incumbent (open).
                let lb = if i % 2 == 0 { 12_i64 } else { 4_i64 };
                node.bound.lower = Some(number::Rational::from(lb));
                coord.tree.paused_tasks.push(epoch::PausedNodeRecord {
                    task: store::PausedTask::new(
                        clock::WorkerId::new(0),
                        node.id,
                        node.bound.lower.clone(),
                        node.tree.depth,
                        0,
                        store::PausedTaskKind::NodeLp,
                    ),
                    node,
                });
            }

            let mut gclk = clock::GlobalClock::new(mip.execution.family_weights());
            let mut metrics = milp_model::kernel::metrics::Metrics::new();
            let mut heur_scheduler = scheduler::HeurScheduler::default();
            let mut obs = search::NullObserver;
            let worker = node_tasks::WorkerTaskResult {
                worker_id: clock::WorkerId::new(0),
                epoch_delta: crate::branch::worker::WorkerEpochDelta::default(),
                tree: node_tasks::WorkerTreeOutput {
                    spawned: Vec::new(),
                    paused_task: None,
                    tree_delta: estimate::TreeDelta::default(),
                },
                primal: node_tasks::WorkerPrimalOutput {
                    candidates: Vec::new(),
                    heur_delta: scheduler::SchedulerDelta::new(),
                    last_primals: None,
                    frac_snapshot: None,
                },
                separated_cuts: Vec::new(),
                leaf_closure_proof: super::super::branch::eval::LeafClosureProof::Proven,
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

            assert!(
                coord.tree.paused_tasks.iter().all(|p| {
                    p.node
                        .bound
                        .lower
                        .as_ref()
                        .is_none_or(|lb| *lb < number::Rational::from(10_i64))
                }),
                "paused_count={paused_count}"
            );
            assert_eq!(coord.tree.paused_tasks.len(), paused_count / 2);
        }
    }
}
