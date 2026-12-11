//! Parallel barrier dispatch (`Execution::execute_epoch`) and canonical `WorkerId` collection.

use std::sync::{Arc, Mutex};

use milp_core::{clock, exec};

use crate::branch::{state, worker};
#[cfg(feature = "vipr")]
use crate::cert;
use crate::heur;
use crate::lp_bridge::{basis, direct};
use crate::policy;
use crate::search;
use crate::search::{commit, epoch, node_tasks};

/// Inputs bundling coordinator state to construct an [`node_tasks::EpochSharedView`].
pub(crate) struct EpochViewInput<'a> {
    pub(crate) coord: &'a commit::CoordinatorState,
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) metrics: &'a crate::kernel::metrics::Metrics,
    pub(crate) heur_ledger: &'a heur::HeuristicLedger,
    pub(crate) global_clock: &'a clock::GlobalClock,
    #[cfg(feature = "vipr")]
    pub(crate) plan: &'a epoch::EpochPlan,
    #[cfg(feature = "vipr")]
    pub(crate) vipr_rec: Option<&'a cert::ViprRecorder>,
}

/// Persistent worker pool and slot owner coordinating barrier epochs deterministically.
pub(crate) struct BarrierRunner {
    execution: exec::Execution,
    solve_id: exec::SolveId,
    slots: Vec<Arc<Mutex<node_tasks::WorkerSlot>>>,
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
            let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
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
            slots,
        })
    }

    /// Re-initializes worker slots on a fresh formulation after a root restart.
    pub(crate) fn rebuild_slots(
        &mut self,
        ctx: &Arc<state::LevelContext>,
        mip_policy: &policy::MipPolicy,
        epoch_gen: u32,
    ) -> Result<(), search::SearchError> {
        let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model)?);
        let num_workers = self.slots.len().max(1);
        let mut fresh = Vec::with_capacity(num_workers);
        for w in 0..num_workers {
            let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
            let slot = node_tasks::WorkerSlot::new_with_lowered(
                wid,
                ctx,
                Arc::clone(&lowered),
                None,
                mip_policy,
                epoch_gen,
            )?;
            fresh.push(Arc::new(Mutex::new(slot)));
        }
        self.slots = fresh;

        Ok(())
    }

    /// Returns active worker count (`>= 1`).
    pub(crate) fn num_workers(&self) -> usize {
        self.slots.len().max(1)
    }

    /// Notifies every worker heuristic ledger that the global dual bound improved strictly.
    pub(crate) fn notify_dual_bound_improved(&self) {
        for slot_arc in &self.slots {
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.heur_suite.notify_dual_bound_improved();
        }
    }

    /// Resets root cutting-plane scheduler tail-off flags on entry to branch-and-cut.
    pub(crate) fn reset_root_cut_flags(&self, strategy: policy::CutStrategy) {
        for slot_arc in &self.slots {
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            slot.state.policies.cut_scheduler =
                crate::cuts::scheduler::CutSchedulerState::new(strategy);
        }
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
        let vipr_snapshot = if let Some(rec) = input.vipr_rec {
            let ids: Vec<_> = input
                .plan
                .assignments
                .iter()
                .map(|a| (a.worker_id, a.node.as_ref().map(|n| n.id)))
                .collect();
            Some(Arc::new(rec.snapshot_for_nodes(&ids)?))
        } else {
            None
        };

        Ok(Arc::new(node_tasks::EpochSharedView {
            ctx: Arc::clone(input.ctx),
            mip_policy: *input.mip_policy,
            shared_pool: Arc::clone(&input.coord.cut_pool),
            pool_rev: input.coord.pool_rev,
            shared_clauses: Arc::clone(&input.coord.conflict_store),
            clauses_rev: input.coord.clauses_rev,
            shared_pseudocosts: Arc::clone(&input.coord.pseudocost_table),
            pseudocost_rev: input.coord.pseudocost_rev,
            global_fixings: Arc::new(
                input
                    .coord
                    .global_fixings
                    .active_slice(input.ctx.objective.active_level, None),
            ),
            incumbent_bound: input
                .coord
                .incumbent
                .as_ref()
                .map(|i| i.point.objective.clone()),
            incumbent_kernel_cand: input.coord.incumbent_kernel_cand.clone(),
            incumbent_rev: input.coord.incumbent_rev,
            incumbent_rank: None,
            held_limits: Arc::new(input.coord.held_limits.clone()),
            heur_ledger: Arc::new(*input.heur_ledger),
            heur_ledger_rev: input.coord.heur_ledger_rev,
            topology,
            root_primals: input
                .coord
                .last_primals
                .as_ref()
                .map(|v| Arc::new(v.clone())),
            nodes_explored: input.metrics.nodes_processed(),
            epoch_index: input.coord.epoch_index,
            metrics: input.metrics.clone(),
            level_sub_ticks_at_epoch_start: input.global_clock.level_sub_ticks(),
            #[cfg(feature = "vipr")]
            vipr_snapshot,
        }))
    }

    /// Executes one barrier epoch across `plan.assignments`, running inline when `workers == 1`
    /// and sorted strictly by canonical `WorkerId` before returning.
    pub(crate) fn run_epoch(
        &self,
        plan: &epoch::EpochPlan,
        view: &Arc<node_tasks::EpochSharedView>,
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
                return Err(search::SearchError::Model {
                    detail: "missing worker slot".to_owned(),
                });
            };
            let mut slot = slot_arc
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let res = node_tasks::execute_worker_assignment(&mut slot, assign, view, cancel)?;

            return Ok(vec![res]);
        }

        let assignments_arc = Arc::new(plan.assignments.clone());
        let slots_arc = Arc::new(self.slots.clone());
        let view_arc = Arc::clone(view);
        let cancel_owned = cancel.cloned();

        let raw_results = self
            .execution
            .execute_epoch(self.solve_id, cancel, move |wid| {
                let maybe_assign = assignments_arc.iter().find(|a| a.worker_id == wid).cloned();
                let Some(assign) = maybe_assign else {
                    return Ok(None);
                };
                let Some(slot_arc) = slots_arc.get(wid.index()) else {
                    return Err(search::SearchError::Model {
                        detail: "missing worker slot in barrier".to_owned(),
                    });
                };
                let mut slot = slot_arc
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let res = node_tasks::execute_worker_assignment(
                    &mut slot,
                    &assign,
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

        Ok(sorted)
    }
}
