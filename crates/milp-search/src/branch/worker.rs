//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::sync::Arc;

use milp_core::problem::column;
use milp_core::{clock, domain, util};
use milp_cuts::control as scheduler;
use milp_model::kernel::{metrics, propagation};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;
use milp_sym::propagate as sym_prop;

use crate::branch::{
    self, close_reason, eval, learn, pseudocost, reduced_costs, select, state, store, trail,
    tree_cuts,
};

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
    /// Why nodes and probe arms closed since the last flush.
    pub closes: close_reason::CloseCounts,
    /// Newly deduced global reduced-cost fixings awaiting barrier merge.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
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
    /// Why nodes and probe arms closed since the last flush.
    pub closes: close_reason::CloseCounts,
    /// Global domain fixings deduced during this epoch.
    pub global_fixings: Vec<reduced_costs::GlobalFixing>,
}

/// Reusable per-worker scratch buffers eliminating per-node heap allocations across hot paths.
#[derive(Debug, Default)]
struct WorkerScratch {
    cut_round: tree_cuts::round::NodeCutScratch,
    integral: eval::integral::IntegralScratch,
    incoming_global: Vec<(column::Id, domain::Side, i64)>,
    rc_fixings: Vec<reduced_costs::GlobalFixing>,
    candidates: Vec<branch::BranchCandidate>,
    struct_links: Vec<usize>,
    live_dive_choices: Vec<live_dive::LiveDiveChoice>,
    live_dive_decisions: Vec<(column::Id, domain::Side, i64)>,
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
    active_path: path_cache::ActivePathCache,
    tree_cuts: tree_cuts::TreeCutController,
    scratch: WorkerScratch,
}

impl WorkerState {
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

        let trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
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
            active_path: path_cache::ActivePathCache::new(
                Arc::clone(&ctx.problems.kernel_model),
                root_trail_mark,
                root_lp_mark,
            ),
            tree_cuts: tree_cuts::TreeCutController::default(),
            scratch: WorkerScratch::default(),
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
                util::sat_u64(new_bumps.len()).saturating_mul(4),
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
        self.pending.conflict_bumps_synced = 0;

        WorkerEpochDelta {
            metrics: std::mem::take(&mut self.pending.metrics),
            pseudocosts: ps_out,
            learned_clauses: std::mem::take(&mut self.pending.learned_clauses),
            closes: std::mem::take(&mut self.pending.closes),
            global_fixings: std::mem::take(&mut self.pending.global_fixings),
        }
    }
}
