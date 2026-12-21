//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::sync::Arc;

use milp_core::problem::column;
use milp_core::{clock, row_origin};
use milp_cuts::control as scheduler;
use milp_model::kernel::{cut, metrics, propagation};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;
use milp_sym::propagate as sym_prop;

use crate::branch::{self, eval, learn, pseudocost, reduced_costs, select, state, store, trail};

mod learning;
mod live_dive;
mod live_dive_ops;
mod optimal;
mod path_cache;
mod step;
mod sync;

#[cfg(test)]
mod tests;

pub use self::live_dive::{LiveNodeDiveRequest, LiveNodeDiveResult};
use self::path_cache::ActivePathCache;
pub use self::step::{NodeRunSpec, NodeStepKind, NodeStepTables, run_node_step};

/// Worker count topology governing slice budgeting and cut aggressiveness during node execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExecutionTopology {
    /// Dedicated single-worker run with full local cut and pivot budgets.
    SingleWorker,
    /// Multi-worker epoch-barrier execution sharing deltas deterministically at barriers.
    Parallel,
}

/// Deterministic work runtime handles owned exclusively by one search worker.
#[non_exhaustive]
pub struct WorkerRuntime {
    /// Unique worker slot identifier.
    pub worker_id: clock::WorkerId,
    /// Worker-local deterministic work clock.
    pub clock: clock::DetClock,
    /// Deterministic node identifier allocator.
    pub node_allocator: store::NodeAllocator,
}

/// Mutable relaxation state (domain trail, simplex bridge session, propagation cache) owned by one worker.
#[non_exhaustive]
pub struct WorkerRelaxation {
    /// Reversible exact/steered domain trail.
    pub trail: trail::BranchTrail,
    /// Stateful dual simplex session routed cleanly through [`session::LpSession`].
    pub lp: session::LpSession,
    /// Incremental activity/indicator/cardinality propagation engine.
    pub propagator: propagation::Propagation,
    /// Worker-local symmetry propagator retaining orbital backoff state across nodes.
    pub sym_prop: Option<sym_prop::SymmetryPropagator>,
}

/// Worker-local steering tables and policies owned by one worker across nodes within an epoch.
#[non_exhaustive]
pub struct WorkerPolicies {
    /// Active solver policy bundle.
    pub mip: policy::MipPolicy,
    /// Cutting-plane ROI scheduler state.
    pub cut_scheduler: scheduler::CutSchedulerState,
    /// Reliability / strong-branching candidate selector.
    pub branch_selector: select::ReliabilitySelector,
    /// Worker-local slot-indexed conflict activity scores updated from resolved 1-UIP bumps.
    pub conflict_scores: Vec<f64>,
    /// Maximum finite positive entry in `conflict_scores` maintained in `O(1)`.
    pub conflict_max: f64,
    /// Worker-local slot-indexed propagation/implication inference counts per column.
    pub inference_scores: Vec<u64>,
    /// Maximum entry in `inference_scores` maintained in `O(1)`.
    pub inference_max: u64,
}

/// Buffered worker-local discoveries queued for epoch-barrier synchronization (`learned_clauses`,
/// global fixings, pseudocost samples, emitted cuts, and work metrics).
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct PendingWorkerOutput {
    /// Cumulative deterministic work and counter deltas spent by this worker during the epoch.
    pub metrics: metrics::MetricsDelta,
    /// Buffered pseudocost gain observations and SB backoff outcomes.
    pub pseudocosts: pseudocost::PendingPseudocostUpdates,
    /// Newly resolved 1-UIP and dual-infeasibility conflict clauses awaiting delta sync.
    pub learned_clauses: Vec<learn::LearnedClauseRecord>,
    /// Newly deduced global reduced-cost fixings awaiting barrier merge.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
    /// Newly minted globally valid cutting planes awaiting cut-pool admission.
    pub emitted_cuts: Vec<cut::Cut>,
    /// Pool row references activated locally during this epoch.
    pub applied_cut_refs: Vec<row_origin::RowRef>,
    /// Cursor of `pseudocosts.conflict_bumps` already folded into worker-local conflict scores.
    pub conflict_bumps_synced: usize,
}

/// Immutable delta snapshot drained from a worker at an epoch barrier via [`WorkerState::flush_epoch_output`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct WorkerEpochDelta {
    /// Metrics accumulated since last flush.
    pub metrics: metrics::MetricsDelta,
    /// Pseudocost observations and SB rounds accumulated since last flush.
    pub pseudocosts: pseudocost::PendingPseudocostUpdates,
    /// Learned conflict clauses exported into global delta sync.
    pub learned_clauses: Vec<learn::LearnedClauseRecord>,
    /// Global domain fixings deduced during this epoch.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
    /// Globally valid cuts minted during this epoch.
    #[expect(dead_code, reason = "retained epoch-delta cut field")]
    pub emitted_cuts: Vec<cut::Cut>,
}

/// Complete worker execution state organized cleanly into four cohesive lifecycle groups.
#[non_exhaustive]
pub struct WorkerState {
    /// Deterministic worker identity, clock, and node ID allocator.
    pub runtime: WorkerRuntime,
    /// Reversible trail, relaxation session, and propagator cache.
    pub relaxation: WorkerRelaxation,
    /// Policies, cut scheduler, and branching selector.
    pub policies: WorkerPolicies,
    /// Epoch-scoped outputs queued for delta synchronization (`pending.learned_clauses`, etc.).
    pub pending: PendingWorkerOutput,
    active_path: ActivePathCache,
    tree_cuts: eval::TreeCutController,
}

impl WorkerState {
    /// Initializes a [`WorkerState`] for `ctx` and `mip` bound to `worker_id`.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "test compatibility entry point")
    )]
    pub fn from_context(
        ctx: &state::LevelContext,
        mip: policy::MipPolicy,
        worker_id: clock::WorkerId,
        seed: u64,
        epoch: u32,
    ) -> Result<Self, branch::BranchError> {
        let lowered = Arc::new(
            direct::lower_kernel_model(&ctx.problems.kernel_model).map_err(|err| {
                branch::BranchError::Session(session::SessionError::Direct { error: err })
            })?,
        );

        Self::from_context_with_lowered(ctx, lowered, mip, worker_id, seed, epoch)
    }

    /// Initializes a [`WorkerState`] reusing a shared pre-lowered [`direct::LoweredModel`].
    pub fn from_context_with_lowered(
        ctx: &state::LevelContext,
        lowered: Arc<direct::LoweredModel>,
        mip: policy::MipPolicy,
        worker_id: clock::WorkerId,
        seed: u64,
        epoch: u32,
    ) -> Result<Self, branch::BranchError> {
        let total_integer_cols = lowered
            .col_integrality
            .iter()
            .filter(|&&k| k == column::Integrality::Integer)
            .count();
        let mut lp = session::LpSession::from_lowered(lowered, mip.lp_bridge);
        lp.activate_objective(ctx.objective.active_slot)
            .map_err(branch::BranchError::Session)?;
        let mut branch_selector = select::ReliabilitySelector::new(seed);
        branch_selector.set_total_integer_cols(total_integer_cols);

        let trail =
            trail::BranchTrail::from_model(&ctx.problems.kernel_model, ctx.objective.base_validity);
        let root_trail_mark = trail.mark();
        let root_lp_mark = lp.mark();
        let num_cols = ctx.problems.problem.columns().len();
        let mut clock = clock::DetClock::new(worker_id, mip.execution.family_weights());
        let mut propagator =
            propagation::Propagation::new_idle(Arc::clone(&ctx.problems.kernel_model));
        clock.record(clock::CounterFamily::Scan, propagator.setup_ops());
        propagator.sync_root_boxes_idle(trail.kernel());
        propagator.record_pending_work(&mut clock);

        Ok(Self {
            runtime: WorkerRuntime {
                worker_id,
                clock,
                node_allocator: store::NodeAllocator::new(epoch, 1),
            },
            relaxation: WorkerRelaxation {
                trail,
                lp,
                propagator,
                sym_prop: ctx.symmetry.as_deref().cloned(),
            },
            policies: WorkerPolicies {
                mip,
                cut_scheduler: scheduler::CutSchedulerState::new(mip.cuts.strategy),
                branch_selector,
                conflict_scores: vec![0.0_f64; num_cols],
                conflict_max: 0.0,
                inference_scores: vec![0_u64; num_cols],
                inference_max: 0,
            },
            pending: PendingWorkerOutput::default(),
            active_path: ActivePathCache::new(
                Arc::clone(&ctx.problems.kernel_model),
                root_trail_mark,
                root_lp_mark,
            ),
            tree_cuts: eval::TreeCutController::default(),
        })
    }

    /// Synchronizes worker-local symmetry propagator from the shared level context.
    pub fn sync_symmetry(&mut self, sym: Option<&Arc<sym_prop::SymmetryPropagator>>) {
        self.relaxation.sym_prop = sym.map(|s| (**s).clone());
    }

    /// Resets incremental LP-mark plunging state after the worker LP session is rebuilt.
    pub(crate) fn on_lp_rebuilt(&mut self) {
        self.active_path.on_lp_rebuilt(&mut self.relaxation);
        self.relaxation
            .propagator
            .record_pending_work(&mut self.runtime.clock);
    }

    fn sync_pending_conflicts_to_steering(&mut self) {
        let new_bumps = self
            .pending
            .pseudocosts
            .conflict_bumps
            .get(self.pending.conflict_bumps_synced..)
            .unwrap_or(&[]);
        if !new_bumps.is_empty() {
            // Each bump touches four structures: the steering lookup, the steering update, the
            // barrier delta push, and the dense worker score.
            self.runtime.clock.record(
                clock::CounterFamily::Node,
                u64::try_from(new_bumps.len())
                    .unwrap_or(u64::MAX)
                    .saturating_mul(4),
            );
            self.policies
                .branch_selector
                .record_conflict_bumps(new_bumps);
            for &(col, bump) in new_bumps {
                if let Some(slot) = self.policies.conflict_scores.get_mut(col.slot()) {
                    let next = *slot + bump;
                    *slot = next;
                    if next.is_finite() && next > self.policies.conflict_max {
                        self.policies.conflict_max = next;
                    }
                }
            }
            self.pending.conflict_bumps_synced = self.pending.pseudocosts.conflict_bumps.len();
        }
    }

    /// Drains all epoch-buffered deltas (including `pending.learned_clauses`) cleanly for barrier
    /// synchronization while resetting internal accumulators.
    #[must_use]
    pub fn flush_epoch_output(&mut self) -> WorkerEpochDelta {
        self.sync_pending_conflicts_to_steering();
        let ps_sel = self.policies.branch_selector.take_pending();
        let mut ps_out = std::mem::take(&mut self.pending.pseudocosts);
        ps_out.merge_from(ps_sel);
        self.pending.applied_cut_refs.clear();
        self.pending.conflict_bumps_synced = 0;

        WorkerEpochDelta {
            metrics: std::mem::take(&mut self.pending.metrics),
            pseudocosts: ps_out,
            learned_clauses: std::mem::take(&mut self.pending.learned_clauses),
            global_fixings: std::mem::take(&mut self.pending.global_fixings),
            emitted_cuts: std::mem::take(&mut self.pending.emitted_cuts),
        }
    }
}
