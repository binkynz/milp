//! Parallel barrier dispatch (`Execution::execute_epoch`) and canonical `WorkerId` collection.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

#[cfg(feature = "vipr")]
use milp_cert as cert;
use milp_core::{clock, exec, invariant, util};
use milp_cuts::pool;
use milp_heur::{scheduler, verify};
use milp_model::kernel::regime;
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;
use milp_sym::propagate as sym_prop;

use crate as search;
use crate::branch::{pseudocost, state, worker};
use crate::commit::{self, clause_log};
use crate::{epoch, node_tasks};

mod settle;

/// Inputs bundling coordinator state to construct an [`node_tasks::EpochSharedView`].
pub(crate) struct EpochViewInput<'a> {
    pub(crate) coord: &'a commit::CoordinatorState,
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) metrics: &'a milp_model::kernel::metrics::Metrics,
    pub(crate) heur_scheduler: &'a scheduler::HeurScheduler,
    pub(crate) search_regime: regime::SearchRegime,
    pub(crate) global_clock: &'a clock::GlobalClock,
    pub(crate) plan: &'a epoch::EpochPlan,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_rec: Option<&'a cert::ViprRecorder>,
}

/// Solved root-stage state that seeds worker slots after a root restart.
pub(crate) struct RootSeed {
    pub(crate) lowered: Arc<direct::LoweredModel>,
    pub(crate) root_basis: Option<basis::BasisState>,
    pub(crate) worker0_lp: Option<(Box<session::LpSession>, Vec<pool::WorkerCutRecord>)>,
    pub(crate) completion: verify::CompletionAccount,
    pub(crate) zero_root_flags: bool,
}

/// Canonical identifier of the worker slot at `index`.
fn worker_id_of(index: usize) -> Result<clock::WorkerId, search::SearchError> {
    u16::try_from(index)
        .map(clock::WorkerId::new)
        .map_err(|_| search::SearchError::Invariant {
            detail: invariant::Error::new(&"barrier::worker_id_overflow"),
        })
}

fn missing_worker_slot() -> search::SearchError {
    invariant::Error::new(&"barrier::missing_worker_slot").into()
}

/// Persistent worker pool and slot owner coordinating barrier epochs deterministically.
pub(crate) struct BarrierRunner {
    execution: exec::Execution,
    solve_id: exec::SolveId,
    pub(crate) slots: Arc<[Arc<Mutex<node_tasks::WorkerSlot>>]>,
    steering_rev: AtomicU64,
}

impl BarrierRunner {
    /// Constructs worker slots sharing one pre-lowered LP model and optional warm root basis.
    pub(crate) fn new_with_lowered(
        execution: exec::Execution,
        solve_id: exec::SolveId,
        ctx: &Arc<state::LevelContext>,
        lowered: Arc<direct::LoweredModel>,
        warm_basis: Option<&basis::BasisState>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<Self, search::SearchError> {
        let num_workers = usize::from(execution.workers().get()).max(1);
        let mut slots = Vec::with_capacity(num_workers);
        for w in 0..num_workers {
            let wid = worker_id_of(w)?;
            let slot = node_tasks::WorkerSlot::new_with_lowered(
                wid,
                ctx,
                Arc::clone(&lowered),
                warm_basis,
                mip_policy,
                epoch_gen,
            )?;
            slots.push(Arc::new(Mutex::new(slot)));
        }

        Ok(Self {
            execution,
            solve_id,
            slots: slots.into(),
            steering_rev: AtomicU64::new(1),
        })
    }

    /// Replaces Worker 0's initial LP session and cut records so Worker 0 inherits
    /// `primary_lp`'s live LU factorization directly on Node 0.
    #[must_use]
    pub(crate) fn with_initial_worker0_lp(
        self,
        lp: Box<session::LpSession>,
        cuts: Vec<pool::WorkerCutRecord>,
    ) -> Self {
        self.install_worker0_lp(lp, cuts);
        self
    }

    fn install_worker0_lp(&self, lp: Box<session::LpSession>, cuts: Vec<pool::WorkerCutRecord>) {
        if let Some(slot_arc) = self.slots.first() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.state.relaxation.lp = *lp;
            slot.state.on_lp_rebuilt();
            slot.worker_cuts = cuts;
        }
    }

    /// Hands the root heuristics' completion account (measured cost and parked attempt) to
    /// Worker 0, the slot that inherits the root LP.
    pub(crate) fn with_root_completion(self, account: verify::CompletionAccount) -> Self {
        self.install_root_completion(account);
        self
    }

    fn install_root_completion(&self, account: verify::CompletionAccount) {
        if let Some(slot_arc) = self.slots.first() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.heur_suite.adopt_completion_account(account);
        }
    }

    /// Re-initializes worker slots on a fresh formulation after a root restart.
    pub(crate) fn rebuild_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<(), search::SearchError> {
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model)?);
        self.reseed_slots(ctx, lowered, None, mip_policy, epoch_gen)
    }

    /// Re-initializes worker slots from a restarted formulation's solved root stage, so Worker 0
    /// inherits the root LP and its cuts as on first entry to the tree.
    pub(crate) fn reseed_from_root(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        seed: RootSeed,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<(), search::SearchError> {
        self.reseed_slots(
            ctx,
            seed.lowered,
            seed.root_basis.as_ref(),
            mip_policy,
            epoch_gen,
        )?;
        if let Some((lp, cuts)) = seed.worker0_lp {
            self.install_worker0_lp(lp, cuts);
        }
        self.install_root_completion(seed.completion);
        if seed.zero_root_flags {
            self.reset_root_cut_flags(mip_policy.cuts.strategy);
        }

        Ok(())
    }

    fn reseed_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        lowered: Arc<direct::LoweredModel>,
        warm_basis: Option<&basis::BasisState>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<(), search::SearchError> {
        let num_workers = self.slots.len().max(1);
        let mut fresh = Vec::with_capacity(num_workers);
        for w in 0..num_workers {
            let wid = worker_id_of(w)?;
            let slot = node_tasks::WorkerSlot::new_with_lowered(
                wid,
                ctx,
                Arc::clone(&lowered),
                warm_basis,
                mip_policy,
                epoch_gen,
            )?;
            fresh.push(Arc::new(Mutex::new(slot)));
        }
        self.slots = fresh.into();
        self.steering_rev.store(1, Ordering::Relaxed);

        Ok(())
    }

    /// Relaxation the worker slots solve.
    pub(crate) fn lowered(&self) -> Option<Arc<direct::LoweredModel>> {
        let slot = self.slots.first()?;
        Some(Arc::clone(&util::lock_unpoisoned(slot).lowered))
    }

    /// The execution context the worker slots run on.
    pub(crate) const fn execution(&self) -> &exec::Execution {
        &self.execution
    }

    /// Synchronizes worker node allocators for a `CleanFrontier` restart while preserving
    /// worker LP sessions, warm bases, learned clauses, cuts, and heuristic state.
    pub(crate) fn clean_frontier_epoch_sync(&self, epoch_gen: u32) {
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.state.runtime.node_allocator.reset_epoch(epoch_gen, 1);
        }
    }

    /// Returns active worker count (`>= 1`).
    pub(crate) fn num_workers(&self) -> usize {
        self.slots.len().max(1)
    }

    /// Notifies every worker heuristic scheduler that the global dual bound improved strictly.
    pub(crate) fn notify_dual_bound_improved(&self, submip: &policy::SubMipPolicy) {
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.heur_suite.scheduler.notify_dual_bound_improved(submip);
        }
    }

    /// Resets root cutting-plane scheduler tail-off flags on entry to branch-and-cut.
    pub(crate) fn reset_root_cut_flags(&self, strategy: policy::CutStrategy) {
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.state.policies.cut_scheduler =
                milp_cuts::control::CutSchedulerState::new(strategy);
        }
    }

    /// Synchronizes a newly detected [`sym_prop::SymmetryPropagator`] into every worker slot.
    pub(crate) fn sync_symmetry(&self, sym: Option<&Arc<sym_prop::SymmetryPropagator>>) {
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.state.sync_symmetry(sym);
        }
    }

    /// Deterministically collects worker-local steering deltas in canonical `WorkerId` order,
    /// merges them into `steering`, and broadcasts the normalized table back to worker slots
    /// only when another worker contributed or a slot has not synced yet.
    pub(crate) fn sync_steering(&self, steering: &mut pseudocost::SteeringTable) {
        if let Some(sole_arc) = self.slots.first().filter(|_| self.slots.len() == 1) {
            let mut slot = util::lock_unpoisoned(sole_arc);
            let delta = slot.state.take_steering_delta();
            let changed = !delta.is_empty();
            if changed {
                steering.merge_delta(&delta);
            }
            let rev = if changed {
                self.steering_rev
                    .fetch_add(1, Ordering::Relaxed)
                    .saturating_add(1)
            } else {
                self.steering_rev.load(Ordering::Relaxed)
            };
            if slot.cursors.steering_rev == 0 {
                slot.state.sync_steering(steering);
            }
            slot.cursors.steering_rev = rev;
            return;
        }

        let mut any_changed = false;
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            let delta = slot.state.take_steering_delta();
            if !delta.is_empty() {
                steering.merge_delta(&delta);
                any_changed = true;
            }
        }
        let target_rev = if any_changed {
            self.steering_rev
                .fetch_add(1, Ordering::Relaxed)
                .saturating_add(1)
        } else {
            self.steering_rev.load(Ordering::Relaxed)
        };
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            if slot.cursors.steering_rev != target_rev {
                slot.state.sync_steering(steering);
                slot.cursors.steering_rev = target_rev;
            }
        }
    }

    /// Aggregates the persistent per-family tree-cut feedback tracker across all worker slots in
    /// canonical `WorkerId` order.
    #[must_use]
    pub(crate) fn tree_family_tracker(&self) -> milp_cuts::control::tree_policy::TreeFamilyTracker {
        let mut merged = milp_cuts::control::tree_policy::TreeFamilyTracker::new();
        for slot_arc in self.slots.iter() {
            let slot = util::lock_unpoisoned(slot_arc);
            merged.merge_from(slot.state.tree_family_tracker());
        }
        merged
    }

    /// Synchronizes coordinator [`regime::SearchRegime`] snapshot across every worker slot.
    pub(crate) fn sync_regime(&self, search_regime: regime::SearchRegime) {
        for slot_arc in self.slots.iter() {
            let mut slot = util::lock_unpoisoned(slot_arc);
            slot.state.sync_regime(search_regime);
        }
    }

    /// Returns `true` when an assigned worker cannot reach the shared clause revision from the
    /// batch log alone.
    ///
    /// Workers left out of `plan` do not count: they catch up at their next assignment, and a
    /// table shared on their behalf would only pin it.
    fn needs_clause_snapshot(
        &self,
        plan: &epoch::EpochPlan,
        tables: &commit::records::SharedTables,
    ) -> bool {
        plan.assignments
            .iter()
            .filter_map(|assign| self.slots.get(assign.worker_id.index()))
            .any(|slot_arc| {
                let slot = util::lock_unpoisoned(slot_arc);
                matches!(
                    tables.clause_log.catch_up(
                        slot.worker_id,
                        &slot.cursors,
                        tables.clauses.rev,
                        tables.clauses.last_writer,
                    ),
                    clause_log::CatchUp::Snapshot
                )
            })
    }

    /// Constructs the shared immutable [`node_tasks::EpochSharedView`] for one planned epoch.
    pub(crate) fn build_epoch_view(
        &self,
        input: EpochViewInput<'_>,
    ) -> Result<Arc<node_tasks::EpochSharedView>, search::SearchError> {
        let topology = if self.num_workers() <= 1 {
            worker::ExecutionTopology::SingleWorker
        } else {
            worker::ExecutionTopology::Parallel
        };
        #[cfg(feature = "vipr")]
        let vipr = if let Some(rec) = input.vipr_rec {
            let ids: Vec<_> = input
                .plan
                .assignments
                .iter()
                .map(|a| (a.worker_id, a.node.as_ref().map(|n| n.id)))
                .collect();
            let snapshot = Arc::new(rec.snapshot_for_nodes(&ids)?);
            let leaf_model = Arc::new(
                milp_cert::leaf::CachedLeafModel::from_problem(&input.ctx.problems.problem)
                    .map_err(search::SearchError::from)?,
            );
            node_tasks::snapshot::EpochViprContext {
                snapshot: Some(snapshot),
                leaf_model: Some(leaf_model),
            }
        } else {
            node_tasks::snapshot::EpochViprContext {
                snapshot: None,
                leaf_model: None,
            }
        };

        let shared_clauses = self
            .needs_clause_snapshot(input.plan, &input.coord.tables)
            .then(|| Arc::clone(&input.coord.tables.clauses.table));
        let (shared_pool, shared_pseudocosts) =
            if let Some(sole_arc) = self.slots.first().filter(|_| self.slots.len() == 1) {
                let (sole_id, synced_pool_rev, synced_cuts_rev, synced_ps_rev) = {
                    let slot = util::lock_unpoisoned(sole_arc);
                    (
                        slot.worker_id,
                        slot.cursors.local_pool_rev,
                        slot.cursors.cuts_rev,
                        slot.cursors.pseudocost_rev,
                    )
                };
                let pool_caught_up = synced_pool_rev == input.coord.tables.cuts.rev
                    && synced_cuts_rev == input.coord.tables.cuts.rev;
                let ps_caught_up = synced_ps_rev == input.coord.tables.pseudocosts.rev
                    || input.coord.tables.pseudocosts.last_writer == Some((sole_id, synced_ps_rev));

                (
                    (!pool_caught_up).then(|| Arc::clone(&input.coord.tables.cuts.table)),
                    (!ps_caught_up).then(|| Arc::clone(&input.coord.tables.pseudocosts.table)),
                )
            } else {
                (
                    Some(Arc::clone(&input.coord.tables.cuts.table)),
                    Some(Arc::clone(&input.coord.tables.pseudocosts.table)),
                )
            };

        Ok(Arc::new(node_tasks::EpochSharedView {
            ctx: Arc::clone(input.ctx),
            mip_policy: *input.mip_policy,
            tables: node_tasks::snapshot::EpochSharedTables {
                pool: node_tasks::snapshot::SharedTableSnapshot {
                    table: shared_pool,
                    rev: input.coord.tables.cuts.rev,
                    last_writer: input.coord.tables.cuts.last_writer,
                },
                clauses: node_tasks::snapshot::SharedTableSnapshot {
                    table: shared_clauses,
                    rev: input.coord.tables.clauses.rev,
                    last_writer: input.coord.tables.clauses.last_writer,
                },
                clause_log: input.coord.tables.clause_log.clone(),
                pseudocosts: node_tasks::snapshot::SharedTableSnapshot {
                    table: shared_pseudocosts,
                    rev: input.coord.tables.pseudocosts.rev,
                    last_writer: input.coord.tables.pseudocosts.last_writer,
                },
            },
            bounds: node_tasks::snapshot::EpochBoundsSnapshot {
                global_fixings: input
                    .coord
                    .active_global_fixings_slice(input.ctx.objective.active_level),
                best_dual_bound: input.coord.primal_dual.best_dual_bound.clone(),
                incumbent_bound: input
                    .coord
                    .primal_dual
                    .incumbent
                    .as_ref()
                    .map(|i| i.point.objective.clone()),
                incumbent_rank: None,
                held_limits: Arc::new(input.coord.primal_dual.held_limits.clone()),
                nodes_explored: input.metrics.nodes_processed(),
            },
            primals: node_tasks::snapshot::EpochPrimalSnapshots {
                incumbent_kernel_pool: Arc::new(
                    input.coord.primal_dual.incumbent_kernel_pool.clone(),
                ),
                incumbent_rev: input.coord.primal_dual.incumbent_rev,
                root_primals: input.coord.snapshots.last_primals.clone(),
                frac_snapshot: input.coord.snapshots.last_frac_snapshot.clone(),
            },
            clock_ctx: node_tasks::snapshot::EpochClockContext {
                remaining_work_sub_ticks: search::remaining_work_sub_ticks(
                    input.mip_policy,
                    input.global_clock,
                ),
                epoch_index: input.coord.epoch_index,
                metrics: input.metrics.clone(),
                level_sub_ticks_at_epoch_start: input.global_clock.level_sub_ticks(),
                cumulative_sub_ticks_at_epoch_start: input.global_clock.cumulative_sub_ticks(),
            },
            runtime: node_tasks::snapshot::EpochRuntimeMeta {
                heur_scheduler: Arc::new(input.heur_scheduler.clone()),
                search_regime: input.search_regime,
                topology,
                num_workers: self.num_workers(),
            },
            #[cfg(feature = "vipr")]
            vipr,
        }))
    }

    /// Places a copy of each assignment of `plan` at its worker's slot index.
    fn assignments_by_slot(
        &self,
        plan: &epoch::EpochPlan,
    ) -> Result<Arc<[Option<epoch::WorkerEpochAssignment>]>, search::SearchError> {
        let mut by_slot = vec![None; self.slots.len()];
        for assign in &plan.assignments {
            let cell = by_slot
                .get_mut(assign.worker_id.index())
                .filter(|cell| cell.is_none())
                .ok_or_else(|| search::SearchError::Invariant {
                    detail: invariant::Error::new(&"barrier::assignment_without_free_slot"),
                })?;
            *cell = Some(assign.clone());
        }

        Ok(by_slot.into())
    }

    /// Executes one barrier epoch across `plan.assignments`, running inline when `workers == 1`
    /// and sorted strictly by canonical `WorkerId` before returning.
    ///
    /// `limit_remaining` is the work left before the solve's own limit: a parallel epoch that
    /// spent more is cut there.
    pub(crate) fn run_epoch(
        &self,
        plan: &epoch::EpochPlan,
        view: &Arc<node_tasks::EpochSharedView>,
        limit_remaining: Option<u64>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Vec<node_tasks::WorkerTaskResult>, search::SearchError> {
        if plan.assignments.is_empty() {
            return Ok(Vec::new());
        }

        if self.num_workers() == 1 || plan.assignments.len() == 1 {
            let Some(assign) = plan.assignments.first() else {
                return Ok(Vec::new());
            };
            let Some(slot_arc) = self.slots.get(assign.worker_id.index()) else {
                return Err(missing_worker_slot());
            };
            let mut slot = util::lock_unpoisoned(slot_arc);
            let res =
                node_tasks::execute::execute_worker_assignment(&mut slot, assign, view, cancel)?;

            return Ok(vec![res]);
        }

        let assignments = self.assignments_by_slot(plan)?;
        let slots_arc = Arc::clone(&self.slots);
        let view_arc = Arc::clone(view);
        let cancel_owned = cancel.cloned();

        let raw_results = self
            .execution
            .execute_epoch(self.solve_id, cancel, move |wid| {
                let Some(Some(assign)) = assignments.get(wid.index()) else {
                    return Ok(None);
                };
                let Some(slot_arc) = slots_arc.get(wid.index()) else {
                    return Err(missing_worker_slot());
                };
                let mut slot = util::lock_unpoisoned(slot_arc);
                let res = node_tasks::execute::execute_worker_assignment(
                    &mut slot,
                    assign,
                    &view_arc,
                    cancel_owned.as_ref(),
                )?;

                Ok(Some(res))
            });

        let collected: Vec<node_tasks::WorkerTaskResult> = match raw_results {
            Ok(list) => {
                let mut out = Vec::with_capacity(list.len());
                for item in list {
                    if let Some(res) = item? {
                        out.push(res);
                    }
                }
                out
            }
            Err(exec::ExecError::Cancelled { .. }) => Vec::new(),
            Err(source) => return Err(search::SearchError::Exec { source }),
        };

        let mut sorted = collected;
        sorted.sort_by_key(|r| r.worker_id);
        settle::settle_within_limit(&mut sorted, plan, limit_remaining);

        Ok(sorted)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::validity;
    use milp_core::{clock, domain, exec, util};
    use milp_model::lp_bridge::direct;
    use milp_model::policy;
    use milp_sym as symmetry;

    use crate::barrier;
    use crate::branch::state;

    #[test]
    fn barrier_runner_syncs_symmetry_into_existing_workers() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
        let mip = policy::MipPolicy::default();
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap());
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap());

        let runner = barrier::BarrierRunner::new_with_lowered(
            execution,
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .unwrap();
        for slot_arc in runner.slots.iter() {
            let slot = util::lock_unpoisoned(slot_arc);
            assert!(slot.state.relaxation.sym_prop.is_none());
        }

        let mut sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let sym_det = symmetry::detect_symmetries(
            &prob,
            mip.symmetry,
            symmetry::DetectionContext::default(),
            None,
            &mut sym_clk,
        )
        .unwrap();
        assert!(!sym_det.propagator.is_empty());
        let sym_arc = Arc::new(sym_det.propagator);
        runner.sync_symmetry(Some(&sym_arc));

        for slot_arc in runner.slots.iter() {
            let slot = util::lock_unpoisoned(slot_arc);
            assert!(slot.state.relaxation.sym_prop.is_some());
        }
    }

    #[test]
    fn a_plan_that_would_lose_an_assignment_is_an_error() {
        use crate::{self as search, epoch};

        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let bundle = state::ProblemBundle::unreduced(Arc::new(mb.build().unwrap())).unwrap();
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
        let runner = barrier::BarrierRunner::new_with_lowered(
            exec::Execution::Dedicated(exec::WorkerCount::new(3).unwrap()),
            exec::SolveId::new(1),
            &ctx,
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap()),
            None,
            &policy::MipPolicy::default(),
            0,
        )
        .unwrap();
        let place = |workers: &[u16]| {
            let assignments = workers.iter().map(|&w| epoch::WorkerEpochAssignment {
                worker_id: clock::WorkerId::new(w),
                kind: search::EpochTaskKind::NodeBatch,
                node: None,
                tree_heur: None,
                tree_heur_cap_sub_ticks: None,
                heur_mode: epoch::TreeHeurMode::SingleSlot,
                apply_tree_cuts: false,
                work_cap_sub_ticks: 1,
            });
            let plan = epoch::EpochPlan {
                assignments: assignments.collect(),
            };
            runner.assignments_by_slot(&plan).map(|by_slot| {
                let ids = by_slot
                    .iter()
                    .map(|a| a.as_ref().map(|a| a.worker_id.get()));
                ids.collect::<Vec<_>>()
            })
        };
        assert_eq!(place(&[2, 0]).unwrap(), [Some(0), None, Some(2)]);
        for lost in [[1, 1], [0, 3]] {
            assert!(matches!(
                place(&lost).unwrap_err(),
                search::SearchError::Invariant { detail }
                    if detail.at() == "barrier::assignment_without_free_slot"
            ));
        }
    }

    #[test]
    fn with_initial_worker0_lp_preserves_live_factorization_and_cut_records() {
        use milp_cuts::pool;
        use milp_model::kernel::{cut, cut_proof};
        use milp_model::lp_bridge::session;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
        let mip = policy::MipPolicy::default();
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).unwrap());

        let mut primary_lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip.lp_bridge);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut cpool = pool::CutPool::with_capacity(16);
        let proof = cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            cut_proof::CombinedProof::new(Vec::new(), Vec::new(), 1, cut_proof::RoundMode::Exact),
        );
        let root_cut =
            cut::Cut::new(cut::SeparatorSlot::Mir, vec![(x0, 1), (x1, 1)], 2, proof).unwrap();
        let sref = cpool.insert(root_cut.clone()).unwrap();
        let _ = primary_lp
            .append_global_integer_row(root_cut.terms(), domain::Range::AtMost(root_cut.upper()))
            .unwrap();
        let _ = primary_lp
            .solve(
                session::LpRequest::from_policy(&mip.lp_bridge),
                None,
                &mut clk,
            )
            .unwrap();
        assert!(primary_lp.tableau(&prob).is_some());

        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).unwrap());
        let runner = barrier::BarrierRunner::new_with_lowered(
            execution,
            exec::SolveId::new(1),
            &ctx,
            lowered,
            None,
            &mip,
            0,
        )
        .unwrap()
        .with_initial_worker0_lp(
            Box::new(primary_lp),
            vec![pool::WorkerCutRecord::active(sref)],
        );

        let mut slot0 = util::lock_unpoisoned(runner.slots.first().unwrap());
        assert!(slot0.state.relaxation.lp.tableau(&prob).is_some());
        assert_eq!(slot0.worker_cuts, vec![pool::WorkerCutRecord::active(sref)]);
        assert_eq!(slot0.state.relaxation.lp.dynamic_cut_count(), 1);
    }

    impl barrier::BarrierRunner {
        pub(crate) fn worker_slot_num_cols(&self, idx: usize) -> Option<usize> {
            let slot_arc = self.slots.get(idx)?;
            let slot = util::lock_unpoisoned(slot_arc);
            Some(slot.lowered.col_map.len())
        }
    }

    #[test]
    fn root_completion_account_goes_to_worker_zero_only_across_worker_counts() {
        use milp_heur::verify;
        use milp_model::kernel::metrics;

        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        mb.add_linear_domain(
            vec![(x, 2), (y, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 3), (y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).unwrap();
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None).unwrap());
        let mip = policy::MipPolicy::default();
        let km = &ctx.problems.kernel_model;
        let none = metrics::Metrics::new();
        for workers in [1_u16, 2, 3] {
            let lowered = Arc::new(direct::lower_kernel_model(km).unwrap());
            let seed = milp_heur::adapter::sibling_completion_cap_for_policy(
                km,
                &none,
                &mip.lp_bridge,
                None,
            );
            let measured = seed.saturating_mul(7);
            let mut account = verify::CompletionAccount::default();
            account.record(0, measured, verify::AttemptEnd::Settled);
            let runner = barrier::BarrierRunner::new_with_lowered(
                exec::Execution::Dedicated(exec::WorkerCount::new(workers).unwrap()),
                exec::SolveId::new(1),
                &ctx,
                lowered,
                None,
                &mip,
                0,
            )
            .unwrap()
            .with_root_completion(account);
            for (idx, slot_arc) in runner.slots.iter().enumerate() {
                let slot = util::lock_unpoisoned(slot_arc);
                let grant = slot.heur_suite.completion_attempt_cap_sub(km, &none);
                let want = if idx == 0 { measured } else { seed };
                assert_eq!(grant, want, "workers={workers} slot={idx}");
            }
        }
    }
}
