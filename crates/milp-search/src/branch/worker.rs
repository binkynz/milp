//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{column, objective};
use milp_core::space::{self, lazy, node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::cuts::{pool, scheduler};
use milp_exact::number;
use milp_model::kernel::{
    conflict, cut, dive, metrics, model, propagation, pseudocost as kernel_pc, regime, structure,
    trail as kernel_trail,
};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;
use milp_simplex::session as simplex_session;
use milp_sym::symmetry::propagate as sym_prop;

use crate::branch::{
    self, candidate, eval, explain, learn, probe, pseudocost, reduced_costs, select, spawn, state,
    store, trail,
};

const INFER_DYNAMIC_CAP_PPM: u64 = 500_000;
const INFER_STRUCT_CAP_PPM: u64 = 500_000;
const INFER_TOTAL_CAP_PPM: u64 = 1_000_000;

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

#[derive(Clone, Copy, Debug)]
struct ActivePathFrame {
    deltas_len: usize,
    node_id: space_node::NodeId,
    trail_mark: trail::BranchTrailMark,
    prop_mark: propagation::Checkpoint,
    lp_mark: simplex_session::trail::Mark,
    lp_trail_synced_len: usize,
}

#[derive(Clone, Copy, Debug)]
struct PathCheckpoint {
    deltas_len: usize,
    trail_mark: trail::BranchTrailMark,
    prop_mark: propagation::Checkpoint,
    lp_mark: simplex_session::trail::Mark,
    lp_trail_synced_len: usize,
}

#[derive(Clone, Debug)]
struct ActivePathCache {
    model: Arc<model::Model>,
    root_trail_mark: trail::BranchTrailMark,
    root_lp_mark: simplex_session::trail::Mark,
    active_level: Option<objective::LevelId>,
    global_fixings: Vec<(column::Id, domain::Side, i64)>,
    deltas: Vec<(column::Id, domain::Side, i64, trail::BoxOrigin)>,
    frames: Vec<ActivePathFrame>,
    lp_trail_synced_len: usize,
}

impl ActivePathCache {
    fn new(
        model: Arc<model::Model>,
        root_trail_mark: trail::BranchTrailMark,
        root_lp_mark: simplex_session::trail::Mark,
    ) -> Self {
        Self {
            model,
            root_trail_mark,
            root_lp_mark,
            active_level: None,
            global_fixings: Vec::new(),
            deltas: Vec::new(),
            frames: Vec::new(),
            lp_trail_synced_len: 0,
        }
    }

    fn rewind_to_lca(
        &mut self,
        relax: &mut WorkerRelaxation,
        spec: &NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
    ) -> Result<(), branch::BranchError> {
        let active_level = spec.ctx.objective.active_level;
        let same_context = Arc::ptr_eq(&self.model, &spec.ctx.problems.kernel_model)
            && self.active_level == Some(active_level)
            && self.global_fixings == incoming_global;

        let keep_len = if same_context {
            let mut matched = 0_usize;
            for idx in (0..self.frames.len()).rev() {
                let Some(frame) = self.frames.get(idx).copied() else {
                    continue;
                };
                if node.payload.deltas.len() >= frame.deltas_len
                    && node.tree.lineage.holds(frame.node_id)
                    && deltas_match_prefix(&self.deltas, &node.payload.deltas, frame.deltas_len)
                {
                    matched = idx.saturating_add(1);
                    break;
                }
            }
            matched
        } else {
            0
        };

        if keep_len == 0 {
            if !self.frames.is_empty() {
                relax.trail.rollback_to(self.root_trail_mark);
                relax
                    .propagator
                    .rollback_to(propagation::Checkpoint::ORIGIN);
                relax.lp.undo(self.root_lp_mark)?;
                self.frames.clear();
            }
            self.deltas.clear();
            self.global_fixings.clear();
            self.active_level = None;
            self.lp_trail_synced_len = 0;
            self.model = Arc::clone(&spec.ctx.problems.kernel_model);
        } else if keep_len < self.frames.len()
            && let Some(lca) = self.frames.get(keep_len.saturating_sub(1)).copied()
        {
            relax.trail.rollback_to(lca.trail_mark);
            relax.propagator.rollback_to(lca.prop_mark);
            relax.lp.undo(lca.lp_mark)?;
            self.frames.truncate(keep_len);
            self.deltas.truncate(lca.deltas_len);
            self.lp_trail_synced_len = lca.lp_trail_synced_len;
        }

        Ok(())
    }

    fn restore_active_tip(
        &mut self,
        relax: &mut WorkerRelaxation,
    ) -> Result<(), branch::BranchError> {
        match self.frames.last().copied() {
            Some(top) => {
                relax.trail.rollback_to(top.trail_mark);
                relax.propagator.rollback_to(top.prop_mark);
                relax.lp.undo(top.lp_mark)?;
                self.lp_trail_synced_len = top.lp_trail_synced_len;
            }
            None => {
                relax.trail.rollback_to(self.root_trail_mark);
                relax
                    .propagator
                    .rollback_to(propagation::Checkpoint::ORIGIN);
                relax.lp.undo(self.root_lp_mark)?;
                self.lp_trail_synced_len = 0;
            }
        }

        Ok(())
    }

    fn on_lp_rebuilt(&mut self, relax: &mut WorkerRelaxation) {
        relax.trail.rollback_to(self.root_trail_mark);
        relax
            .propagator
            .rollback_to(propagation::Checkpoint::ORIGIN);
        self.root_lp_mark = relax.lp.mark();
        self.frames.clear();
        self.deltas.clear();
        self.global_fixings.clear();
        self.active_level = None;
        self.lp_trail_synced_len = 0;
    }

    fn push_frame(
        &mut self,
        spec: &NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
        checkpoint: PathCheckpoint,
    ) {
        if self
            .frames
            .last()
            .is_some_and(|top| top.node_id == node.id && top.deltas_len == checkpoint.deltas_len)
        {
            return;
        }
        if self.frames.is_empty() {
            self.model = Arc::clone(&spec.ctx.problems.kernel_model);
            self.active_level = Some(spec.ctx.objective.active_level);
            self.global_fixings.clear();
            self.global_fixings.extend_from_slice(incoming_global);
            self.deltas.clear();
        }
        if let Some(suffix) = node
            .payload
            .deltas
            .get(self.deltas.len()..checkpoint.deltas_len)
        {
            for d in suffix {
                self.deltas.push((d.column, d.side, d.value, d.origin));
            }
        }
        self.frames.push(ActivePathFrame {
            deltas_len: checkpoint.deltas_len,
            node_id: node.id,
            trail_mark: checkpoint.trail_mark,
            prop_mark: checkpoint.prop_mark,
            lp_mark: checkpoint.lp_mark,
            lp_trail_synced_len: checkpoint.lp_trail_synced_len,
        });
    }
}

fn deltas_match_prefix(
    cached: &[(column::Id, domain::Side, i64, trail::BoxOrigin)],
    incoming: &[trail::PendingBoundDelta],
    len: usize,
) -> bool {
    let (Some(c_slice), Some(i_slice)) = (cached.get(..len), incoming.get(..len)) else {
        return false;
    };
    c_slice
        .iter()
        .zip(i_slice.iter())
        .all(|(&(cc, cs, cv, co), d)| {
            cc == d.column && cs == d.side && cv == d.value && co == d.origin
        })
}

fn collect_valid_global_fixings(spec: &NodeRunSpec<'_>) -> Vec<(column::Id, domain::Side, i64)> {
    spec.global_fixings
        .iter()
        .filter(|fixing| {
            fixing
                .validity
                .reach()
                .holds_at(spec.ctx.objective.active_level)
                && fixing.validity.region() == validity::Region::Global
        })
        .map(|fixing| (fixing.column, fixing.side, fixing.value))
        .collect()
}

/// Inputs configuring a credit-gated live-node warm-basis dive on [`WorkerState`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct LiveNodeDiveRequest<'a> {
    /// Active node execution context and exact bounds/holds.
    pub spec: &'a NodeRunSpec<'a>,
    /// Fractional node just branched upon.
    pub node: &'a store::StoredNode,
    /// Optimal LP relaxation vector solved at `node`.
    pub initial_primals: &'a [f64],
    /// Optional root LP primal vector orienting [`dive::DiveArm::Linesearch`] before incumbent discovery.
    pub root_point: Option<&'a [f64]>,
    /// Optional best-known incumbent coordinate vector in kernel column order.
    pub incumbent_f64: Option<&'a [f64]>,
    /// Selected diving arm guiding fixing order and direction.
    pub arm: dive::DiveArm,
    /// Deterministic `DetClock` sub-tick budget granted by the heuristic scheduler.
    pub budget_sub_ticks: u64,
    /// Optional remaining global work budget stop cap (`DetClock::push_bounded_frame_sub_ticks`).
    pub stop_sub_ticks: Option<u64>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Outcome returned by [`super::dive_runner::NodeDiveRunner::run_live_node_dive`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LiveNodeDiveResult {
    /// Verified incumbent candidate discovered by the live-node dive, if any.
    pub candidate: Option<state::IncumbentState>,
    /// Honest deterministic sub-ticks spent by the dive (including rollback/restore).
    pub spent_sub_ticks: u64,
    /// Sub-ticks attributed to simplex LP solves/updates during the dive.
    pub lp_sub_ticks: u64,
}

#[derive(Clone, Copy, Debug)]
struct LiveDiveChoice {
    score: f64,
    col: usize,
    primary_side: domain::Side,
    primary_val: i64,
    alt_side: domain::Side,
    alt_val: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NodeReplayMode {
    InPlaceTip,
    ReplayFromRoot,
}

struct LiveDiveChoiceContext<'a> {
    spec: &'a NodeRunSpec<'a>,
    branch_trail: &'a trail::BranchTrail,
    primal: &'a [f64],
    obj_coeffs: &'a [f64],
    root_point: Option<&'a [f64]>,
    incumbent_f64: Option<&'a [f64]>,
    pc_table: &'a branch::PseudocostTable,
    arm: dive::DiveArm,
}

impl WorkerState {
    /// Initializes a [`WorkerState`] for `ctx` and `mip` bound to `worker_id`.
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

    /// Synchronizes coordinator best global dual bound into worker-local tree cut controller.
    pub(crate) fn set_tree_cut_global_dual_bound(&mut self, bound: Option<&number::Rational>) {
        self.tree_cuts.set_global_dual_bound(bound);
    }

    /// Synchronizes coordinator [`regime::SearchRegime`] snapshot into worker-local
    /// branching and tree-cut controllers.
    pub(crate) fn sync_regime(&mut self, search_regime: regime::SearchRegime) {
        self.tree_cuts.set_regime(search_regime);
        self.policies.branch_selector.sync_regime(search_regime);
    }

    /// Synchronizes worker-local normalized steering table from coordinator barrier state.
    pub(crate) fn sync_steering(&mut self, steering: &pseudocost::SteeringTable) {
        self.policies.branch_selector.sync_steering(steering);
    }

    /// Drains epoch-local steering updates accumulated since the last barrier sync.
    pub(crate) fn take_steering_delta(&mut self) -> pseudocost::SteeringDelta {
        self.sync_pending_conflicts_to_steering();

        self.policies.branch_selector.take_steering_delta()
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

    /// Executes a short `DetClock`-bounded guided dive directly on the worker's already-factored
    /// warm [`session::LpSession`] and [`trail::BranchTrail`], restoring both trail and hot basis
    /// cleanly before returning.
    pub(super) fn run_live_node_dive_core(
        &mut self,
        req: LiveNodeDiveRequest<'_>,
    ) -> Result<LiveNodeDiveResult, branch::BranchError> {
        let km = &req.spec.ctx.problems.kernel_model;
        let ncols = km.num_cols();
        if req.budget_sub_ticks == 0
            || ncols == 0
            || req.initial_primals.len() != ncols
            || clock::CancelToken::flag_cancelled(req.cancel)
        {
            return Ok(LiveNodeDiveResult {
                candidate: None,
                spent_sub_ticks: 0,
                lp_sub_ticks: 0,
            });
        }

        let start_sub = self.runtime.clock.spent_sub_ticks();
        let start_stats = self.runtime.clock.stats();
        let replay_mode = if self
            .active_path
            .frames
            .last()
            .is_some_and(|f| f.node_id == req.node.id)
        {
            NodeReplayMode::InPlaceTip
        } else {
            NodeReplayMode::ReplayFromRoot
        };

        if replay_mode == NodeReplayMode::ReplayFromRoot {
            let scan_ops = req
                .spec
                .global_fixings
                .len()
                .saturating_add(req.node.payload.deltas.len());
            if scan_ops > 0 {
                self.runtime.clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(scan_ops).unwrap_or(u64::MAX),
                );
            }
            let incoming_global = collect_valid_global_fixings(req.spec);
            self.active_path.rewind_to_lca(
                &mut self.relaxation,
                req.spec,
                &incoming_global,
                req.node,
            )?;
            self.relaxation
                .propagator
                .record_pending_work(&mut self.runtime.clock);
        }

        let prev_synced = self.active_path.lp_trail_synced_len;
        let lp_hold = self.relaxation.lp.hold();
        let t_mark = self.relaxation.trail.mark();
        let p_mark = self.relaxation.propagator.mark();
        let lp_mark = self.relaxation.lp.mark();

        let dive_res = self.run_live_node_dive_inner(&req, replay_mode);

        self.relaxation.trail.rollback_to(t_mark);
        self.relaxation.propagator.rollback_to(p_mark);
        self.relaxation.lp.undo(lp_mark)?;
        self.relaxation.lp.resume(&lp_hold)?;
        self.relaxation.lp.settle_owed(&mut self.runtime.clock);
        self.active_path.lp_trail_synced_len = prev_synced;
        self.active_path.restore_active_tip(&mut self.relaxation)?;
        self.relaxation
            .propagator
            .record_pending_work(&mut self.runtime.clock);

        let candidate = dive_res?;
        let spent_sub_ticks = self
            .runtime
            .clock
            .spent_sub_ticks()
            .saturating_sub(start_sub);
        let diff = self.runtime.clock.stats().diff(&start_stats);
        let mut lp_counts = [0_u64; clock::CounterFamily::COUNT];
        for fam in [
            clock::CounterFamily::Engine,
            clock::CounterFamily::Factorisation,
            clock::CounterFamily::Update,
        ] {
            if let Some(dst) = lp_counts.get_mut(fam.index()) {
                *dst = diff.get(fam);
            }
        }
        let lp_sub_ticks = self
            .runtime
            .clock
            .weights()
            .price(&lp_counts)
            .min(spent_sub_ticks);

        Ok(LiveNodeDiveResult {
            candidate,
            spent_sub_ticks,
            lp_sub_ticks,
        })
    }

    fn run_live_node_dive_inner(
        &mut self,
        req: &LiveNodeDiveRequest<'_>,
        replay_mode: NodeReplayMode,
    ) -> Result<Option<state::IncumbentState>, branch::BranchError> {
        let km = &req.spec.ctx.problems.kernel_model;
        let st = &req.spec.ctx.problems.structure;
        let level_id = req.spec.ctx.objective.active_level;
        let active_slot = req.spec.ctx.objective.active_slot;
        let ncols = km.num_cols();

        let mut frame = self
            .runtime
            .clock
            .push_bounded_frame_sub_ticks(req.budget_sub_ticks, req.stop_sub_ticks);
        let mut local_synced_len = self.active_path.lp_trail_synced_len;
        if replay_mode == NodeReplayMode::ReplayFromRoot {
            let start_delta = self
                .active_path
                .deltas
                .len()
                .min(req.node.payload.deltas.len());
            let mut replay_pending = PendingWorkerOutput::default();
            let prop_ok =
                if start_delta == 0 {
                    let mut prop_st = build_propagate_state(
                        req.spec,
                        req.node,
                        &mut self.relaxation,
                        self.policies.mip,
                        &mut replay_pending,
                        None,
                    );
                    explain::tighten_and_propagate_node(&mut prop_st, frame.clock_mut())?
                } else {
                    let node_depth = req.node.tree.depth;
                    let mut prev_depth = 0_u32;
                    let mut delta_ok = true;
                    for (idx, &delta) in req.node.payload.deltas.iter().enumerate() {
                        let target_depth = delta.resolved_depth(idx, prev_depth, node_depth);
                        prev_depth = target_depth;
                        if idx < start_delta {
                            continue;
                        }
                        if target_depth > self.relaxation.trail.depth() {
                            let lit =
                                kernel_trail::Literal::new(delta.column, delta.side, delta.value);
                            let out = self
                                .relaxation
                                .trail
                                .push_decision(lit, delta.origin)
                                .map_err(|_| branch::BranchError::InvalidDomainBound {
                                    col: delta.column,
                                    lower: delta.value,
                                    upper: delta.value,
                                })?;
                            if out == kernel_trail::TightenOutcome::Conflict {
                                delta_ok = false;
                                break;
                            }
                            if out == kernel_trail::TightenOutcome::Tightened {
                                if self.relaxation.lp.column_bounds(delta.column).is_some_and(
                                    |cur| match delta.side {
                                        domain::Side::Lower => delta.value > cur.upper(),
                                        domain::Side::Upper => delta.value < cur.lower(),
                                    },
                                ) {
                                    delta_ok = false;
                                    break;
                                }
                                let _ = self
                                    .relaxation
                                    .lp
                                    .tighten_column(delta.column, delta.side, delta.value)
                                    .map_err(branch::BranchError::Session)?;
                            }
                        } else if !trail::tighten_trail_and_lp(
                            &mut self.relaxation.trail,
                            &mut self.relaxation.lp,
                            &mut replay_pending.metrics.tightenings,
                            (delta.column, delta.side, delta.value),
                            kernel_trail::TrailReason::Decision,
                            delta.origin,
                        )? {
                            delta_ok = false;
                            break;
                        }
                    }
                    if !delta_ok {
                        false
                    } else {
                        let mut prop_st = build_propagate_state(
                            req.spec,
                            req.node,
                            &mut self.relaxation,
                            self.policies.mip,
                            &mut replay_pending,
                            None,
                        );
                        explain::propagate_remaining_fixpoints(&mut prop_st, frame.clock_mut())?
                    }
                };
            if !prop_ok {
                let _ = frame.finish();
                return Ok(None);
            }
            local_synced_len = self.relaxation.trail.kernel().len();
        }

        let obj_coeffs = dive::objective_coeffs_f64_at(km, active_slot);
        frame.record(
            clock::CounterFamily::Scan,
            dive::objective_coeffs_ops(km, active_slot)
                .saturating_add(u64::try_from(ncols.saturating_mul(2)).unwrap_or(u64::MAX)),
        );
        let mut cur_primal = req.initial_primals.to_vec();
        let mut open_int_cols: Vec<usize> = km
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, col_spec)| {
                col_spec.integrality == column::Integrality::Integer
                    && self
                        .relaxation
                        .trail
                        .bounds(col_spec.id)
                        .is_some_and(|b| b.lower() < b.upper())
            })
            .map(|(idx, _)| idx)
            .collect();

        let reserve_sub = if km.has_continuous_columns() {
            (req.budget_sub_ticks / 6).max(1)
        } else {
            0
        };
        let search_cap_sub = req.budget_sub_ticks.saturating_sub(reserve_sub).max(1);
        let lp_cutoff = req.spec.incumbent_bound.and_then(|inc| {
            req.spec
                .ctx
                .objective
                .safe_lp_cutoff(&req.spec.ctx.problems.problem, inc)
        });
        let dive_pivots = u32::try_from(ncols).unwrap_or(u32::MAX).clamp(256, 2_048);
        let lp_policy = &self.policies.mip.lp_bridge;
        let base_lp_req = session::LpRequest::from_policy(lp_policy)
            .with_bound_mode(policy::BoundEvalMode::SteeringOnly)
            .with_cutoff(lp_cutoff);

        let mut backtracks_left = 2_usize;
        let mut found_candidate: Option<state::IncumbentState> = None;

        for _depth in 0_usize.. {
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
                break;
            }

            let choices = {
                let choice_ctx = LiveDiveChoiceContext {
                    spec: req.spec,
                    branch_trail: &self.relaxation.trail,
                    primal: &cur_primal,
                    obj_coeffs: &obj_coeffs,
                    root_point: req.root_point,
                    incumbent_f64: req.incumbent_f64,
                    pc_table: self.policies.branch_selector.table(),
                    arm: req.arm,
                };
                collect_live_dive_choices(&choice_ctx, &mut open_int_cols, frame.clock_mut())
            };

            if choices.is_empty() {
                found_candidate = verify_live_dive_integral(
                    req.spec,
                    &self.policies.mip.lp_bridge,
                    &self.relaxation.trail,
                    &cur_primal,
                    req.cancel,
                    frame.clock_mut(),
                );
                break;
            }

            if frame.is_expired() || frame.elapsed_sub_ticks() >= search_cap_sub {
                break;
            }

            let mut batch_size = if choices.len() <= 1 {
                1
            } else {
                (choices.len() / 8).clamp(1, 8).min(choices.len())
            };
            let mut step_ok = false;

            loop {
                if frame.is_expired()
                    || frame.elapsed_sub_ticks() >= search_cap_sub
                    || clock::CancelToken::flag_cancelled(req.cancel)
                {
                    break;
                }

                let step_t_mark = self.relaxation.trail.mark();
                let step_p_mark = self.relaxation.propagator.mark();
                let step_lp_mark = self.relaxation.lp.mark();
                let step_synced = local_synced_len;

                let mut push_ok = true;
                for choice in choices.iter().take(batch_size) {
                    let Some(col_spec) = km.columns().get(choice.col) else {
                        push_ok = false;
                        break;
                    };
                    let lit = kernel_trail::Literal::new(
                        col_spec.id,
                        choice.primary_side,
                        choice.primary_val,
                    );
                    if self
                        .relaxation
                        .trail
                        .push_decision(lit, trail::BoxOrigin::Exact)
                        == Ok(kernel_trail::TightenOutcome::Conflict)
                    {
                        push_ok = false;
                        break;
                    }
                }

                let rem_search = search_cap_sub.saturating_sub(frame.elapsed_sub_ticks());
                let prop_ok = push_ok
                    && propagate_live_dive_step(
                        &mut self.relaxation,
                        st,
                        level_id,
                        rem_search,
                        frame.clock_mut(),
                    );
                let mut synced_tight = 0_u64;
                let sync_ok = prop_ok
                    && trail::sync_trail_entries_to_lp(
                        &self.relaxation.trail,
                        local_synced_len,
                        &mut self.relaxation.lp,
                        &mut synced_tight,
                    )?;
                if sync_ok {
                    local_synced_len = self.relaxation.trail.kernel().len();
                    let rem_lp = search_cap_sub
                        .saturating_sub(frame.elapsed_sub_ticks())
                        .max(1);
                    let step_req = base_lp_req.with_budget(
                        policy::PositiveCount::new(dive_pivots, "live_dive_pivots")
                            .unwrap_or(lp_policy.max_node_pivots),
                        policy::DetBudget::from_sub_ticks(rem_lp).min(lp_policy.node_work_cap),
                    );
                    if let session::LpOutcome::Optimal { primal, .. } =
                        self.relaxation
                            .lp
                            .solve(step_req, req.cancel, frame.clock_mut())?
                    {
                        cur_primal = primal;
                        step_ok = true;
                        break;
                    }
                }

                self.relaxation.trail.rollback_to(step_t_mark);
                self.relaxation.propagator.rollback_to(step_p_mark);
                self.relaxation.lp.undo(step_lp_mark)?;
                local_synced_len = step_synced;

                if batch_size > 1 {
                    batch_size = (batch_size / 2).max(1);
                    continue;
                }
                if backtracks_left == 0 || frame.elapsed_sub_ticks() >= search_cap_sub {
                    break;
                }
                let Some(top) = choices.first().copied() else {
                    break;
                };
                if top.alt_side == top.primary_side && top.alt_val == top.primary_val {
                    break;
                }
                let Some(col_spec) = km.columns().get(top.col) else {
                    break;
                };
                backtracks_left = backtracks_left.saturating_sub(1);

                let alt_t_mark = self.relaxation.trail.mark();
                let alt_p_mark = self.relaxation.propagator.mark();
                let alt_lp_mark = self.relaxation.lp.mark();
                let alt_synced = local_synced_len;
                let alt_lit = kernel_trail::Literal::new(col_spec.id, top.alt_side, top.alt_val);
                let alt_push = self
                    .relaxation
                    .trail
                    .push_decision(alt_lit, trail::BoxOrigin::Exact)
                    != Ok(kernel_trail::TightenOutcome::Conflict);
                let alt_rem = search_cap_sub.saturating_sub(frame.elapsed_sub_ticks());
                let alt_prop = alt_push
                    && propagate_live_dive_step(
                        &mut self.relaxation,
                        st,
                        level_id,
                        alt_rem,
                        frame.clock_mut(),
                    );
                let mut alt_tight = 0_u64;
                if alt_prop
                    && trail::sync_trail_entries_to_lp(
                        &self.relaxation.trail,
                        local_synced_len,
                        &mut self.relaxation.lp,
                        &mut alt_tight,
                    )?
                {
                    local_synced_len = self.relaxation.trail.kernel().len();
                    let rem_lp = search_cap_sub
                        .saturating_sub(frame.elapsed_sub_ticks())
                        .max(1);
                    let step_req = base_lp_req.with_budget(
                        policy::PositiveCount::new(dive_pivots, "live_dive_pivots")
                            .unwrap_or(lp_policy.max_node_pivots),
                        policy::DetBudget::from_sub_ticks(rem_lp).min(lp_policy.node_work_cap),
                    );
                    if let session::LpOutcome::Optimal { primal, .. } =
                        self.relaxation
                            .lp
                            .solve(step_req, req.cancel, frame.clock_mut())?
                    {
                        cur_primal = primal;
                        step_ok = true;
                        break;
                    }
                }

                self.relaxation.trail.rollback_to(alt_t_mark);
                self.relaxation.propagator.rollback_to(alt_p_mark);
                self.relaxation.lp.undo(alt_lp_mark)?;
                local_synced_len = alt_synced;
                break;
            }

            if !step_ok {
                break;
            }
        }

        let _ = frame.finish();
        Ok(found_candidate)
    }
}

fn propagate_live_dive_step(
    relax: &mut WorkerRelaxation,
    st: &structure::Structure,
    level_id: objective::LevelId,
    rem_sub_ticks: u64,
    clock: &mut clock::DetClock,
) -> bool {
    let prop_cap = (rem_sub_ticks / 8)
        .min(clock::DetClock::work_units_to_sub_ticks(2_048))
        .max(1);
    let trail_before = relax.trail.kernel().len();
    let prop_out = {
        let mut pframe = clock.push_frame_sub_ticks(prop_cap);
        let out = relax.propagator.propagate(
            relax.trail.kernel_mut(),
            st,
            level_id,
            None,
            pframe.clock_mut(),
        );
        let _ = pframe.finish();
        out
    };
    relax
        .trail
        .sync_propagated_entries_from(trail_before, trail::BoxOrigin::Exact);

    match prop_out {
        propagation::PropagateOutcome::Consistent { .. } => true,
        propagation::PropagateOutcome::BudgetExpired { .. } => {
            relax.propagator.sync_from_trail(relax.trail.kernel());
            true
        }
        propagation::PropagateOutcome::Conflict { .. } => false,
    }
}

fn collect_live_dive_choices(
    ctx: &LiveDiveChoiceContext<'_>,
    open_int_cols: &mut Vec<usize>,
    clock: &mut clock::DetClock,
) -> Vec<LiveDiveChoice> {
    let km = &ctx.spec.ctx.problems.kernel_model;
    let st = &ctx.spec.ctx.problems.structure;
    let branch_trail = ctx.branch_trail;
    let columns = km.columns();
    let inspected = open_int_cols.len();
    open_int_cols.retain(|&c| {
        columns.get(c).is_some_and(|spec| {
            branch_trail
                .bounds(spec.id)
                .is_some_and(|b| b.lower() < b.upper())
        })
    });

    let mut choices = Vec::new();
    for &c in open_int_cols.iter() {
        let Some(spec) = columns.get(c) else {
            continue;
        };
        let Some(cbox) = branch_trail.box_of(spec.id) else {
            continue;
        };
        let x = ctx.primal.get(c).copied().unwrap_or(0.0);
        if !x.is_finite() {
            continue;
        }
        let nearest = dive::round_f64_in_box(cbox.lower, cbox.upper, x);
        let frac = (x - (nearest as f64)).abs();
        if frac <= 1e-6 {
            continue;
        }
        let (lo, hi) = dive::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let (fl, ce) = kernel_pc::split_bounds_around_lp(x, lo, hi);
        let down_frac = (x - (fl as f64)).clamp(1e-6, 1.0);
        let up_frac = ((ce as f64) - x).clamp(1e-6, 1.0);
        let closer_up = x - (fl as f64) > 0.5;
        let locks = st.locks.get(spec.id);
        let obj_c = ctx.obj_coeffs.get(c).copied().unwrap_or(0.0);

        let (up_pc, down_pc) = ctx.pc_table.entry(spec.id).map_or((1.0, 1.0), |e| {
            let u = if e.up_obs > 0 {
                (e.up_ema_ppm as f64) / 1_000_000.0
            } else {
                1.0
            };
            let d = if e.down_obs > 0 {
                (e.down_ema_ppm as f64) / 1_000_000.0
            } else {
                1.0
            };
            (u, d)
        });

        let (score, prefer_up) = match ctx.arm {
            dive::DiveArm::Fractional => (frac, closer_up),
            dive::DiveArm::Coefficient => {
                let lock_w = f64::from(locks.down.min(locks.up)) + 1.0;
                (
                    (obj_c.abs() + 1.0) * lock_w * frac,
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            dive::DiveArm::Guided => {
                if let Some(inc_x) = ctx.incumbent_f64.and_then(|inc| inc.get(c).copied()) {
                    ((x - inc_x).abs(), inc_x >= x)
                } else {
                    let du = up_pc * up_frac;
                    let dd = down_pc * down_frac;
                    (du.min(dd), du < dd)
                }
            }
            dive::DiveArm::Pseudocost => {
                let du = up_pc * up_frac;
                let dd = down_pc * down_frac;
                (du.min(dd), du < dd)
            }
            dive::DiveArm::VectorLength => {
                let deg = km.col_linear_entries(spec.id).len().max(1) as f64;
                (deg * (obj_c.abs() + 1.0) * frac, locks.up < locks.down)
            }
            dive::DiveArm::BasisRoom => {
                let span = (hi - lo).max(1) as f64;
                let margin = (x - (lo as f64)).min((hi as f64) - x) / span;
                let lock_pen = f64::from(locks.down.min(locks.up)) + 1.0;
                (
                    lock_pen * (1.0 - margin) * (1.0 + obj_c.abs() * 0.01),
                    locks.up < locks.down || (locks.up == locks.down && obj_c < 0.0),
                )
            }
            dive::DiveArm::Conflict => {
                let conf_deg = st.cliques.cliques_of(spec.id).len()
                    + st.implications.edges_of(spec.id).len()
                    + km.col_cardinality_slots(spec.id).len();
                (frac / ((conf_deg as f64) + 1.0), closer_up)
            }
            dive::DiveArm::Linesearch => {
                if let Some(r_val) = ctx.root_point.and_then(|rp| rp.get(c).copied()) {
                    let diff = x - r_val;
                    if diff > 1e-6 {
                        (up_frac / diff, true)
                    } else if diff < -1e-6 {
                        (down_frac / (-diff), false)
                    } else {
                        (1e9 + frac, closer_up)
                    }
                } else if let Some(inc_x) = ctx.incumbent_f64.and_then(|inc| inc.get(c).copied())
                    && (x - inc_x).abs() > 1e-6
                {
                    let ray = (x - inc_x).abs();
                    (frac / ray.max(0.05), inc_x >= x)
                } else {
                    (frac, closer_up)
                }
            }
        };

        let (primary_side, primary_val, alt_side, alt_val) = if prefer_up {
            (domain::Side::Lower, ce, domain::Side::Upper, fl)
        } else {
            (domain::Side::Upper, fl, domain::Side::Lower, ce)
        };
        choices.push(LiveDiveChoice {
            score,
            col: c,
            primary_side,
            primary_val,
            alt_side,
            alt_val,
        });
    }

    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(inspected.saturating_add(choices.len()).max(1)).unwrap_or(u64::MAX),
    );
    choices.sort_by(|a, b| a.score.total_cmp(&b.score).then_with(|| a.col.cmp(&b.col)));

    choices
}

fn verify_live_dive_integral(
    spec: &NodeRunSpec<'_>,
    lp_policy: &policy::LpBridgePolicy,
    branch_trail: &trail::BranchTrail,
    primal: &[f64],
    cancel: Option<&AtomicBool>,
    clock: &mut clock::DetClock,
) -> Option<state::IncumbentState> {
    let km = &spec.ctx.problems.kernel_model;
    let ncols = km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.max(1)).unwrap_or(u64::MAX),
    );

    let mut int_vals = Vec::with_capacity(ncols);
    for (idx, col_spec) in km.columns().iter().enumerate() {
        let val = if col_spec.integrality == column::Integrality::Integer {
            let x = primal.get(idx).copied().unwrap_or(0.0);
            if let Some(cbox) = branch_trail.box_of(col_spec.id) {
                dive::round_f64_in_box(cbox.lower, cbox.upper, x)
            } else {
                0
            }
        } else {
            0
        };
        int_vals.push(val);
    }

    let cutoff_rule = if spec.ctx.objective.position == objective::Position::Earlier
        || spec.ctx.objective.active_slot.saturating_add(1)
            < spec.ctx.problems.problem.objectives().levels().count()
    {
        candidate::CutoffRule::AtMost
    } else {
        candidate::CutoffRule::StrictlyLess
    };

    let eval_req = candidate::EvalRequest {
        ctx: spec.ctx,
        lp_policy,
        incumbent_bound: spec.incumbent_bound,
        incumbent_rank: spec.incumbent_rank,
        held_limits: spec.held_limits,
        cutoff_rule,
        source: lazy::Source::Heuristic,
    };
    let res = candidate::CandidateEvaluator::evaluate(
        eval_req,
        candidate::CandidatePoint::ReducedIntegral(space::Point::new(int_vals)),
        cancel,
        clock,
    );

    res.incumbent
}

/// Immutable per-invocation node execution configuration passed into [`run_node_step`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct NodeRunSpec<'a> {
    /// Active level context and coordinate maps.
    pub ctx: &'a state::LevelContext,
    /// Shared active global domain fixings valid across workers.
    pub global_fixings: &'a [reduced_costs::GlobalFixing],
    /// Active verified incumbent objective bound at the active level.
    pub incumbent_bound: Option<&'a number::Rational>,
    /// Active verified full lexicographic rank when available.
    pub incumbent_rank: Option<&'a space::Rank>,
    /// Held exact upper limits from prior lexicographic levels.
    pub held_limits: &'a [number::Rational],
    /// Worker execution topology.
    pub topology: ExecutionTopology,
    /// Whether in-tree cut rounds should execute on optimal fractional relaxations.
    pub tree_cuts_enabled: policy::Switch,
    /// Cumulative search metrics snapshot informing strong-branching reliability decisions.
    pub metrics: Option<&'a metrics::Metrics>,
}

/// Mutable shared tables borrowed during a single [`run_node_step`] call.
#[non_exhaustive]
pub struct NodeStepTables<'a> {
    /// Local or epoch-synchronized conflict clause store.
    pub clauses: Option<&'a mut conflict::ConflictStore>,
    /// Local or synchronized cut pool.
    pub cut_pool: Option<&'a mut pool::CutPool>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a AtomicBool>,
}

/// Terminal or continuing state transition returned by [`run_node_step`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum NodeStepKind {
    /// Node domain crossed or infeasibility was proved prior to LP solve (`depth == 0`).
    DomainCrossed,
    /// Node subtree domain tightened to emptiness during propagation (`depth >= 1`).
    Narrowed,
    /// Dual relaxation or lazy crush proved exact subproblem infeasibility.
    ClosedInfeasible,
    /// Verified dual lower bound strictly exceeded active cutoff.
    ClosedCutoff,
    /// Verified dual lower bound was dominated by active incumbent.
    ClosedDominated,
    /// Relaxation point produced a verified integral candidate (and optional tie-breaking children).
    IntegralAccepted {
        /// Verified accepted incumbent state.
        incumbent: state::IncumbentState,
        /// Optional tie-order branching children when ties are non-empty.
        children: Vec<store::StoredNode>,
        /// Whether closing this leaf without children carries a dual proof.
        closure_proof: eval::LeafClosureProof,
    },
    /// Integral node failed verification, held-level, or lazy checks with no viable re-enqueue cuts.
    IntegralRejected {
        /// Whether closing this leaf carries a dual proof (cutoff on a stand-in corner is unproved).
        closure_proof: eval::LeafClosureProof,
    },
    /// Lazy separation produced feasible reduced cuts requiring child node re-solve.
    LazyReenqueue {
        /// Child node inheriting parent basis and newly appended lazy cuts.
        child: store::StoredNode,
    },
    /// Fractional LP relaxation selected a branching variable and spawned open children.
    Branched {
        /// Selected branching step summary.
        step: Box<branch::BranchStep>,
        /// Child nodes ordered by preferred plunge direction.
        children: Vec<store::StoredNode>,
    },
    /// Relaxation hit work/pivot budget or cooperative cancellation before closing.
    Paused {
        /// Checkpointed task descriptor.
        task: store::PausedTask,
        /// Updated node carrying tighter partial lower bound and warm basis.
        updated_node: store::StoredNode,
    },
}

/// Complete return value of [`run_node_step`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NodeStepResult {
    /// Outcome classification and spawned children / incumbent.
    pub kind: NodeStepKind,
    /// Newly generated globally valid cuts from this step.
    pub emitted_cuts: Vec<cut::Cut>,
    /// Pool row references activated during this step.
    pub applied_cut_refs: Vec<row_origin::RowRef>,
    /// Optimal LP primal iterate from this node when branching continued.
    pub last_primals: Option<Vec<f64>>,
}

#[derive(Default)]
struct StepArtifacts {
    emitted_cuts: Vec<cut::Cut>,
    applied_cut_refs: Vec<row_origin::RowRef>,
    last_primals: Option<Vec<f64>>,
    pre_cut_basis: Option<basis::BasisState>,
}

enum OptimalDisposition {
    Finished(Box<NodeStepKind>),
    ResolveAgain,
}

/// Executes the unified search-node pipeline (`fixings` -> `deltas` -> `kernel propagation` ->
/// `symmetry propagation` -> `conflict clauses + 1-UIP export` -> `lp_bridge solve` -> `cuts` ->
/// `fathom` / `evaluate` / `branch`) while strictly preserving LP marks and maintaining
/// incremental LCA propagation/trail checkpoints across plunging transitions.
pub fn run_node_step(
    spec: &NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
    let incoming_global = collect_valid_global_fixings(spec);
    worker
        .active_path
        .rewind_to_lca(&mut worker.relaxation, spec, &incoming_global, node)?;
    worker
        .relaxation
        .propagator
        .record_pending_work(&mut worker.runtime.clock);
    let dyn_mark = worker.relaxation.lp.dynamic_cut_mark();
    let res = run_node_step_inner(spec, &incoming_global, dyn_mark, node, worker, tables);

    worker
        .active_path
        .restore_active_tip(&mut worker.relaxation)?;
    worker
        .relaxation
        .propagator
        .record_pending_work(&mut worker.runtime.clock);
    let cuts_before_deactivate = worker.relaxation.lp.dynamic_cut_mark();
    if cuts_before_deactivate > dyn_mark {
        if let Err(err) = worker.relaxation.lp.deactivate_dynamic_cuts_since(dyn_mark) {
            return Err(branch::BranchError::Session(err));
        }
        if worker.relaxation.lp.dynamic_cut_mark() < cuts_before_deactivate {
            worker.on_lp_rebuilt();
        }
    }

    res
}

fn run_node_step_inner(
    spec: &NodeRunSpec<'_>,
    incoming_global: &[(column::Id, domain::Side, i64)],
    dyn_mark: usize,
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
    let trail_len = worker.relaxation.trail.kernel().len();
    if trail_len > worker.active_path.lp_trail_synced_len {
        let mut replayed_tightenings = 0_u64;
        if !trail::sync_trail_entries_to_lp(
            &worker.relaxation.trail,
            worker.active_path.lp_trail_synced_len,
            &mut worker.relaxation.lp,
            &mut replayed_tightenings,
        )? {
            worker.pending.metrics.nodes_processed =
                worker.pending.metrics.nodes_processed.saturating_add(1);
            if let Some(clauses) = tables.clauses.as_deref_mut() {
                clauses.prune_closed_node(node.id);
            }
            let kind = if node.tree.depth == 0 {
                NodeStepKind::DomainCrossed
            } else {
                NodeStepKind::Narrowed
            };
            return Ok(NodeStepResult {
                kind,
                emitted_cuts: Vec::new(),
                applied_cut_refs: Vec::new(),
                last_primals: None,
            });
        }
        worker.active_path.lp_trail_synced_len = trail_len;
    }

    let trail_len_before_prop = worker.relaxation.trail.kernel().len();
    let propagated_ok = {
        let mut prop_st = build_propagate_state(
            spec,
            node,
            &mut worker.relaxation,
            worker.policies.mip,
            &mut worker.pending,
            tables.clauses.as_deref_mut(),
        );
        explain::tighten_and_propagate_node(&mut prop_st, &mut worker.runtime.clock)?
    };
    if !propagated_ok {
        worker.pending.metrics.nodes_processed =
            worker.pending.metrics.nodes_processed.saturating_add(1);
        if let Some(clauses) = tables.clauses.as_deref_mut() {
            clauses.prune_closed_node(node.id);
        }
        let kind = if node.tree.depth == 0 {
            NodeStepKind::DomainCrossed
        } else {
            NodeStepKind::Narrowed
        };
        return Ok(NodeStepResult {
            kind,
            emitted_cuts: Vec::new(),
            applied_cut_refs: Vec::new(),
            last_primals: None,
        });
    }
    let inferred = record_trail_inference_bumps(
        &worker.relaxation.trail,
        trail_len_before_prop,
        &mut worker.policies.inference_scores,
        &mut worker.policies.inference_max,
        &mut worker.pending.pseudocosts,
        &mut worker.policies.branch_selector,
    );
    record_branch_inferences(node, worker, inferred);
    worker.active_path.lp_trail_synced_len = worker.relaxation.trail.kernel().len();

    // `prop_mark` checkpoints consistent boxes, activities, undo log, and synced history;
    // `restore_active_tip`/`rewind_to_lca` clears undrained queues deterministically via `rollback_to`.
    let mut cached_checkpoint =
        (worker.relaxation.lp.dynamic_cut_mark() == dyn_mark).then(|| PathCheckpoint {
            deltas_len: node.payload.deltas.len(),
            trail_mark: worker.relaxation.trail.mark(),
            prop_mark: worker.relaxation.propagator.mark(),
            lp_mark: worker.relaxation.lp.mark(),
            lp_trail_synced_len: worker.relaxation.trail.kernel().len(),
        });

    if let Some(snap) = &node.payload.basis {
        let _ = worker.relaxation.lp.load_basis_or_adapt(snap);
    }

    let lp_cutoff = spec.incumbent_bound.and_then(|inc| {
        spec.ctx
            .objective
            .safe_lp_cutoff(&spec.ctx.problems.problem, inc)
    });
    let mut artifacts = StepArtifacts::default();
    let resolve_start_sub = worker.runtime.clock.spent_sub_ticks();
    let mut resolve_budget_sub = 0_u64;
    let mut pass = 0_usize;

    let kind = loop {
        let (mut lp_outcome, cut_basis) = eval::solve_relaxation_with_tree_cuts_and_basis(
            eval::RelaxSolveRequest {
                ctx: spec.ctx,
                node,
                mip: worker.policies.mip,
                tree_cuts_enabled: spec.tree_cuts_enabled,
                incumbent_bound: spec.incumbent_bound,
                lp_cutoff,
                cancel: tables.cancel,
            },
            &worker.relaxation.trail,
            &mut worker.relaxation.lp,
            eval::RelaxSolveTargets {
                cut_pool: tables.cut_pool.as_deref_mut(),
                metrics: &mut worker.pending.metrics,
                emitted_cuts: &mut artifacts.emitted_cuts,
                applied_cut_refs: &mut artifacts.applied_cut_refs,
            },
            (&mut worker.tree_cuts, &mut worker.policies.cut_scheduler),
            &mut worker.runtime.clock,
        )?;
        if pass == 0 {
            let pass0_cost = worker
                .runtime
                .clock
                .spent_sub_ticks()
                .saturating_sub(resolve_start_sub);
            resolve_budget_sub = pass0_cost
                .saturating_mul(4)
                .max(clock::DetClock::work_units_to_sub_ticks(4_096));
        }
        if artifacts.pre_cut_basis.is_none() && cut_basis.is_some() {
            artifacts.pre_cut_basis = cut_basis;
        }
        let _ = &mut lp_outcome;

        match lp_outcome {
            session::LpOutcome::Infeasible { verified: true, .. } => {
                if let Some(clauses) = tables.clauses.as_deref_mut() {
                    learn::ConflictAnalyzer::record_farkas_infeasible(
                        (spec.ctx, node, worker.policies.mip),
                        worker.relaxation.lp.last_farkas_ray(),
                        &worker.relaxation.trail,
                        clauses,
                        learn::ConflictRecordingTargets {
                            metrics: &mut worker.pending.metrics,
                            pseudocosts: &mut worker.pending.pseudocosts,
                            learned_clauses: &mut worker.pending.learned_clauses,
                        },
                        &mut worker.runtime.clock,
                    );
                }
                break NodeStepKind::ClosedInfeasible;
            }
            session::LpOutcome::Infeasible {
                verified: false, ..
            } => {
                break match spawn::resolve_unsolved_continuation(
                    spawn::UnsolvedRequest {
                        ctx: spec.ctx,
                        node,
                        incumbent_bound: spec.incumbent_bound,
                        worker_id: worker.runtime.worker_id,
                    },
                    &worker.relaxation.trail,
                    &mut worker.relaxation.lp,
                    &mut worker.runtime.node_allocator,
                    &mut worker.runtime.clock,
                ) {
                    spawn::UnsolvedContinuation::ClosedDominated => NodeStepKind::ClosedDominated,
                    spawn::UnsolvedContinuation::Branched { step, children } => {
                        NodeStepKind::Branched { step, children }
                    }
                    spawn::UnsolvedContinuation::Paused { task, updated_node } => {
                        NodeStepKind::Paused {
                            task,
                            updated_node: *updated_node,
                        }
                    }
                };
            }
            session::LpOutcome::Cutoff { .. } => {
                break NodeStepKind::ClosedCutoff;
            }
            ref unsolved @ session::LpOutcome::Unsolved { .. } => {
                node.bound.lower =
                    state::merge_unsolved_lower(spec.ctx, node.bound.lower.as_ref(), unsolved);
                break match spawn::resolve_unsolved_continuation(
                    spawn::UnsolvedRequest {
                        ctx: spec.ctx,
                        node,
                        incumbent_bound: spec.incumbent_bound,
                        worker_id: worker.runtime.worker_id,
                    },
                    &worker.relaxation.trail,
                    &mut worker.relaxation.lp,
                    &mut worker.runtime.node_allocator,
                    &mut worker.runtime.clock,
                ) {
                    spawn::UnsolvedContinuation::ClosedDominated => NodeStepKind::ClosedDominated,
                    spawn::UnsolvedContinuation::Branched { step, children } => {
                        NodeStepKind::Branched { step, children }
                    }
                    spawn::UnsolvedContinuation::Paused { task, updated_node } => {
                        NodeStepKind::Paused {
                            task,
                            updated_node: *updated_node,
                        }
                    }
                };
            }
            session::LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal,
                ..
            } => {
                if pass == 0 {
                    record_child_lp_pseudocost(node, objective_approx, worker);
                }
                let mut own_lb =
                    safe_bound.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
                let mut node_lb = own_lb.clone().max(node.bound.lower.clone());
                let polish_out = eval::polish_optimal_dual_bound(
                    &mut worker.relaxation.lp,
                    eval::DualPolishRequest {
                        ctx: spec.ctx,
                        certified: worker.policies.mip.cert.mode,
                        incumbent: spec.incumbent_bound,
                        raw_lp_bound: None,
                        current_lb: node_lb.as_ref(),
                        cancel: tables.cancel,
                    },
                    &mut worker.runtime.clock,
                );
                if polish_out.spent_sub_ticks > 0 {
                    worker
                        .pending
                        .metrics
                        .add_phase_sub_ticks(metrics::Phase::NodeLp, polish_out.spent_sub_ticks);
                    worker.pending.metrics.node_lp_sub_ticks = worker
                        .pending
                        .metrics
                        .node_lp_sub_ticks
                        .saturating_add(polish_out.spent_sub_ticks);
                }
                polish_out.apply_monotone(&mut node_lb);
                if let Some(ref polished) = polish_out.polished_lb {
                    own_lb = own_lb.max(Some(polished.clone()));
                }
                if eval::is_bound_dominated(
                    &spec.ctx.problems.problem,
                    spec.ctx.objective.position,
                    node_lb.as_ref(),
                    spec.incumbent_bound,
                ) {
                    break NodeStepKind::ClosedDominated;
                }
                if let Some(inc) = spec.incumbent_bound
                    && !matches!(worker.policies.mip.cert.mode, policy::CertifiedMode::Vipr)
                    && let Some(raw_rc) = worker.relaxation.lp.take_reduced_costs()
                {
                    let rc_lb = number::Rational::from_value(raw_rc.lp_bound)
                        + number::Rational::from(spec.ctx.objective.offset);
                    let rc_cutoff = spec
                        .ctx
                        .objective
                        .strict_rc_cutoff(&spec.ctx.problems.problem, inc);
                    let fixings = reduced_costs::ReducedCostFixer::deduce_fixings_from_raw(
                        &spec.ctx.problems.problem,
                        &worker.relaxation.trail,
                        &raw_rc,
                        &rc_lb,
                        &rc_cutoff,
                        spec.ctx.objective.cutoff_validity(),
                        &mut worker.runtime.clock,
                    );
                    let tight_before = worker.pending.metrics.tightenings;
                    let mut rc_infeasible = false;
                    for f in fixings {
                        node.payload.deltas.push(
                            trail::PendingBoundDelta::new(
                                f.column,
                                f.side,
                                f.value,
                                trail::BoxOrigin::Exact,
                            )
                            .with_depth(node.tree.depth),
                        );
                        if node.tree.depth == 0
                            && worker.relaxation.trail.depth() == 0
                            && f.validity.region() == validity::Region::Global
                        {
                            worker.pending.global_fixings.push(f);
                        }
                        if !trail::tighten_trail_and_lp(
                            &mut worker.relaxation.trail,
                            &mut worker.relaxation.lp,
                            &mut worker.pending.metrics.tightenings,
                            (f.column, f.side, f.value),
                            kernel_trail::TrailReason::ObjectiveCutoff {
                                level: spec.ctx.objective.active_level,
                            },
                            trail::BoxOrigin::Exact,
                        )? {
                            rc_infeasible = true;
                            break;
                        }
                    }
                    if rc_infeasible {
                        break NodeStepKind::ClosedCutoff;
                    }
                    let resolve_elapsed = worker
                        .runtime
                        .clock
                        .spent_sub_ticks()
                        .saturating_sub(resolve_start_sub);
                    let can_resolve_more = !worker.runtime.clock.is_frame_expired()
                        && !clock::CancelToken::flag_cancelled(tables.cancel)
                        && resolve_elapsed < resolve_budget_sub;
                    if worker.pending.metrics.tightenings > tight_before && can_resolve_more {
                        let trail_len_before = worker.relaxation.trail.kernel().len();
                        let mut prop_st = build_propagate_state(
                            spec,
                            node,
                            &mut worker.relaxation,
                            worker.policies.mip,
                            &mut worker.pending,
                            tables.clauses.as_deref_mut(),
                        );
                        if !explain::propagate_remaining_fixpoints(
                            &mut prop_st,
                            &mut worker.runtime.clock,
                        )? {
                            break NodeStepKind::ClosedCutoff;
                        }
                        let _ = record_trail_inference_bumps(
                            &worker.relaxation.trail,
                            trail_len_before,
                            &mut worker.policies.inference_scores,
                            &mut worker.policies.inference_max,
                            &mut worker.pending.pseudocosts,
                            &mut worker.policies.branch_selector,
                        );
                        worker.active_path.lp_trail_synced_len =
                            worker.relaxation.trail.kernel().len();
                        if worker.relaxation.lp.dynamic_cut_mark() == dyn_mark {
                            cached_checkpoint = Some(PathCheckpoint {
                                deltas_len: node.payload.deltas.len(),
                                trail_mark: worker.relaxation.trail.mark(),
                                prop_mark: worker.relaxation.propagator.mark(),
                                lp_mark: worker.relaxation.lp.mark(),
                                lp_trail_synced_len: worker.relaxation.trail.kernel().len(),
                            });
                        }
                        pass = pass.saturating_add(1);
                        continue;
                    }
                }
                let own_lower_proven = if own_lb.is_some() {
                    eval::LeafClosureProof::Proven
                } else {
                    eval::LeafClosureProof::Unproved
                };
                match handle_optimal_node(
                    spec,
                    node,
                    worker,
                    tables,
                    (
                        objective_approx,
                        node_lb,
                        own_lower_proven,
                        &primal,
                        lp_cutoff,
                    ),
                    pass,
                    &mut artifacts,
                )? {
                    OptimalDisposition::Finished(finished) => {
                        if matches!(finished.as_ref(), NodeStepKind::Branched { .. }) {
                            artifacts.last_primals = Some(primal);
                        }
                        break *finished;
                    }
                    OptimalDisposition::ResolveAgain => {
                        let trail_len_before = worker.relaxation.trail.kernel().len();
                        let mut prop_st = build_propagate_state(
                            spec,
                            node,
                            &mut worker.relaxation,
                            worker.policies.mip,
                            &mut worker.pending,
                            tables.clauses.as_deref_mut(),
                        );
                        if !explain::propagate_remaining_fixpoints(
                            &mut prop_st,
                            &mut worker.runtime.clock,
                        )? {
                            break NodeStepKind::ClosedInfeasible;
                        }
                        let _ = record_trail_inference_bumps(
                            &worker.relaxation.trail,
                            trail_len_before,
                            &mut worker.policies.inference_scores,
                            &mut worker.policies.inference_max,
                            &mut worker.pending.pseudocosts,
                            &mut worker.policies.branch_selector,
                        );
                        worker.active_path.lp_trail_synced_len =
                            worker.relaxation.trail.kernel().len();
                        if worker.relaxation.lp.dynamic_cut_mark() == dyn_mark {
                            cached_checkpoint = Some(PathCheckpoint {
                                deltas_len: node.payload.deltas.len(),
                                trail_mark: worker.relaxation.trail.mark(),
                                prop_mark: worker.relaxation.propagator.mark(),
                                lp_mark: worker.relaxation.lp.mark(),
                                lp_trail_synced_len: worker.relaxation.trail.kernel().len(),
                            });
                        }
                        pass = pass.saturating_add(1);
                    }
                }
            }
        }
    };

    let spawns_children = matches!(
        kind,
        NodeStepKind::Branched { .. } | NodeStepKind::LazyReenqueue { .. }
    ) || matches!(
        kind,
        NodeStepKind::IntegralAccepted { ref children, .. } if !children.is_empty()
    );
    if spawns_children && let Some(checkpoint) = cached_checkpoint {
        worker
            .active_path
            .push_frame(spec, incoming_global, node, checkpoint);
    }
    if !spawns_children
        && !matches!(kind, NodeStepKind::Paused { .. })
        && let Some(clauses) = tables.clauses.as_deref_mut()
    {
        clauses.prune_closed_node(node.id);
    }

    worker.pending.metrics.nodes_processed =
        worker.pending.metrics.nodes_processed.saturating_add(1);
    worker
        .pending
        .emitted_cuts
        .extend(artifacts.emitted_cuts.clone());
    worker
        .pending
        .applied_cut_refs
        .extend(artifacts.applied_cut_refs.iter().copied());

    Ok(NodeStepResult {
        kind,
        emitted_cuts: artifacts.emitted_cuts,
        applied_cut_refs: artifacts.applied_cut_refs,
        last_primals: artifacts.last_primals,
    })
}

fn build_propagate_state<'a>(
    spec: &'a NodeRunSpec<'a>,
    node: &'a store::StoredNode,
    relaxation: &'a mut WorkerRelaxation,
    mip: policy::MipPolicy,
    pending: &'a mut PendingWorkerOutput,
    clauses: Option<&'a mut conflict::ConflictStore>,
) -> explain::PropagateNodeState<'a> {
    let nodes_explored = spec
        .metrics
        .map_or(0, metrics::Metrics::nodes_processed)
        .saturating_add(pending.metrics.nodes_processed);

    explain::PropagateNodeState {
        ctx: spec.ctx,
        node,
        global_fixings: spec.global_fixings,
        incumbent_bound: spec.incumbent_bound,
        mip,
        trail: &mut relaxation.trail,
        lp: &mut relaxation.lp,
        propagator: &mut relaxation.propagator,
        sym_prop: relaxation.sym_prop.as_mut(),
        clauses,
        metrics: &mut pending.metrics,
        pseudocosts: &mut pending.pseudocosts,
        learned_clauses: &mut pending.learned_clauses,
        nodes_explored,
    }
}

fn collect_optimal_candidates(
    spec: &NodeRunSpec<'_>,
    worker: &mut WorkerState,
    primals: &[f64],
) -> Vec<branch::BranchCandidate> {
    // Candidate collection needs only the <= m basic columns when rows < cols because nonbasics
    // at an optimal simplex vertex sit at exact integer bounds.
    let num_rows = worker.relaxation.lp.basic_row_count();
    let num_cols = spec.ctx.problems.problem.columns().len();
    let mut cands = if worker.relaxation.lp.has_settled_basis() && num_rows < num_cols {
        let out = eval::collect_fractional_candidates_basic_dense(
            &spec.ctx.problems.problem,
            &worker.relaxation.trail,
            primals,
            eval::DenseCandidateScores {
                conflict_scores: &worker.policies.conflict_scores,
                conflict_max: worker.policies.conflict_max,
                inference_gains: &[],
            },
            worker.relaxation.lp.basic_mip_columns(),
        );
        worker.runtime.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_rows.saturating_add(out.len())).unwrap_or(u64::MAX),
        );
        #[cfg(debug_assertions)]
        if num_cols <= 4_096 {
            debug_assert_eq!(
                out,
                eval::collect_fractional_candidates_dense(
                    &spec.ctx.problems.problem,
                    &worker.relaxation.trail,
                    primals,
                    &worker.policies.conflict_scores,
                    worker.policies.conflict_max,
                    &[],
                )
            );
        }
        out
    } else {
        worker.runtime.clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_cols).unwrap_or(u64::MAX),
        );
        eval::collect_fractional_candidates_dense(
            &spec.ctx.problems.problem,
            &worker.relaxation.trail,
            primals,
            &worker.policies.conflict_scores,
            worker.policies.conflict_max,
            &[],
        )
    };
    populate_inference_gains(
        &mut cands,
        &spec.ctx.problems.kernel_model,
        &spec.ctx.problems.structure,
        &worker.policies.inference_scores,
        worker.policies.inference_max,
        &mut worker.runtime.clock,
    );

    cands
}

fn handle_optimal_node(
    spec: &NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
    view: (
        f64,
        Option<number::Rational>,
        eval::LeafClosureProof,
        &[f64],
        Option<i64>,
    ),
    resolve_pass: usize,
    artifacts: &mut StepArtifacts,
) -> Result<OptimalDisposition, branch::BranchError> {
    let (mut objective_approx, mut node_lb, own_lower_proven, orig_primals, lp_cutoff) = view;
    let strict_primal_storage: Option<Vec<f64>>;
    let mut active_primals: &[f64] = orig_primals;
    worker.sync_pending_conflicts_to_steering();
    let mut cands = collect_optimal_candidates(spec, worker, active_primals);

    if cands.is_empty() {
        let lp_policy = worker.policies.mip.lp_bridge;
        let disp = {
            let int_req = eval::IntegralNodeRequest {
                ctx: spec.ctx,
                node,
                lp_policy,
                incumbent_bound: spec.incumbent_bound,
                incumbent_rank: spec.incumbent_rank,
                held_limits: spec.held_limits,
                node_lower: node_lb.as_ref(),
                own_lower_proven,
                objective_approx,
                cancel: tables.cancel,
            };
            eval::evaluate_integral_node(
                int_req,
                active_primals,
                &worker.relaxation.trail,
                &mut worker.relaxation.lp,
                tables.cut_pool.as_deref_mut(),
                &mut worker.runtime.node_allocator,
                &mut worker.runtime.clock,
            )?
        };
        match disp {
            eval::IntegralNodeDisposition::Accepted {
                incumbent,
                children,
                closure_proof,
            } => {
                return Ok(OptimalDisposition::Finished(Box::new(
                    NodeStepKind::IntegralAccepted {
                        incumbent,
                        children,
                        closure_proof,
                    },
                )));
            }
            eval::IntegralNodeDisposition::LazyReenqueue {
                child,
                applied_cut_refs,
                emitted_cuts,
            } => {
                artifacts.applied_cut_refs.extend(applied_cut_refs);
                artifacts.emitted_cuts.extend(emitted_cuts);
                return Ok(OptimalDisposition::Finished(Box::new(
                    NodeStepKind::LazyReenqueue { child: *child },
                )));
            }
            eval::IntegralNodeDisposition::Paused {
                cancelled,
                resume_basis,
            } => {
                // A completion with a resume basis makes progress on the next visit, so it
                // pauses. An undecided completion without one is split by fallback branching
                // when an integer column is still unfixed; otherwise it pauses rather than
                // closing a subtree that was never proven empty.
                let split = if cancelled || resume_basis.is_some() {
                    None
                } else {
                    let fb_req = eval::IntegralNodeRequest {
                        ctx: spec.ctx,
                        node,
                        lp_policy,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        held_limits: spec.held_limits,
                        node_lower: node_lb.as_ref(),
                        own_lower_proven,
                        objective_approx,
                        cancel: tables.cancel,
                    };
                    eval::fallback_branch_rejected_integral(
                        fb_req,
                        active_primals,
                        &worker.relaxation.trail,
                        &mut worker.relaxation.lp,
                        &mut worker.runtime.node_allocator,
                        &mut worker.runtime.clock,
                    )
                };
                let kind = match split {
                    Some((step, children)) => NodeStepKind::Branched { step, children },
                    None => build_paused_step_kind(node, worker, node_lb.as_ref(), resume_basis),
                };
                return Ok(OptimalDisposition::Finished(Box::new(kind)));
            }
            eval::IntegralNodeDisposition::CutoffRejected { closure_proof } => {
                return Ok(OptimalDisposition::Finished(Box::new(
                    NodeStepKind::IntegralRejected { closure_proof },
                )));
            }
            eval::IntegralNodeDisposition::Rejected => {
                if resolve_pass == 0
                    && spec.ctx.problems.kernel_model.indicators().is_empty()
                    && !clock::CancelToken::flag_cancelled(tables.cancel)
                    && !worker.runtime.clock.is_frame_expired()
                {
                    let strict_t0 = worker.runtime.clock.spent_sub_ticks();
                    let strict_req =
                        session::LpRequest::from_policy(&worker.policies.mip.lp_bridge)
                            .with_cutoff(lp_cutoff);
                    let strict_out = worker.relaxation.lp.solve_warm_strict(
                        strict_req,
                        tables.cancel,
                        &mut worker.runtime.clock,
                    )?;
                    let strict_delta = worker
                        .runtime
                        .clock
                        .spent_sub_ticks()
                        .saturating_sub(strict_t0);
                    worker.pending.metrics.lp_solves =
                        worker.pending.metrics.lp_solves.saturating_add(1);
                    worker.pending.metrics.simplex_pivots = worker
                        .pending
                        .metrics
                        .simplex_pivots
                        .saturating_add(worker.relaxation.lp.last_solve_pivots());
                    worker
                        .pending
                        .metrics
                        .add_phase_sub_ticks(metrics::Phase::NodeLp, strict_delta);
                    worker.pending.metrics.node_lp_sub_ticks = worker
                        .pending
                        .metrics
                        .node_lp_sub_ticks
                        .saturating_add(strict_delta);
                    match strict_out {
                        session::LpOutcome::Infeasible { verified: true, .. } => {
                            return Ok(OptimalDisposition::Finished(Box::new(
                                NodeStepKind::ClosedInfeasible,
                            )));
                        }
                        session::LpOutcome::Cutoff { .. } => {
                            return Ok(OptimalDisposition::Finished(Box::new(
                                NodeStepKind::ClosedCutoff,
                            )));
                        }
                        session::LpOutcome::Optimal {
                            objective_approx: strict_obj,
                            safe_bound: strict_sb,
                            primal: strict_primal,
                            ..
                        } => {
                            let strict_own_lb =
                                strict_sb.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
                            node_lb = node_lb.max(strict_own_lb);
                            if eval::is_bound_dominated(
                                &spec.ctx.problems.problem,
                                spec.ctx.objective.position,
                                node_lb.as_ref(),
                                spec.incumbent_bound,
                            ) {
                                return Ok(OptimalDisposition::Finished(Box::new(
                                    NodeStepKind::ClosedDominated,
                                )));
                            }
                            objective_approx = strict_obj;
                            strict_primal_storage = Some(strict_primal);
                            if let Some(sp) = strict_primal_storage.as_deref() {
                                active_primals = sp;
                            }
                            cands = collect_optimal_candidates(spec, worker, active_primals);
                        }
                        _ => {}
                    }
                }
                if cands.is_empty() {
                    let fb_req = eval::IntegralNodeRequest {
                        ctx: spec.ctx,
                        node,
                        lp_policy,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        held_limits: spec.held_limits,
                        node_lower: node_lb.as_ref(),
                        own_lower_proven,
                        objective_approx,
                        cancel: tables.cancel,
                    };
                    let kind = if let Some((step, children)) =
                        eval::fallback_branch_rejected_integral(
                            fb_req,
                            active_primals,
                            &worker.relaxation.trail,
                            &mut worker.relaxation.lp,
                            &mut worker.runtime.node_allocator,
                            &mut worker.runtime.clock,
                        ) {
                        NodeStepKind::Branched { step, children }
                    } else {
                        NodeStepKind::IntegralRejected {
                            closure_proof: eval::LeafClosureProof::Unproved,
                        }
                    };
                    return Ok(OptimalDisposition::Finished(Box::new(kind)));
                }
            }
        }
    }

    let br_before = worker.runtime.clock.spent_sub_ticks();
    let combined_metrics = branch_metrics(spec.metrics, &worker.pending.metrics);
    let dominance = match (worker.policies.mip.cert.mode, spec.incumbent_bound) {
        (policy::CertifiedMode::Vipr, _) | (_, None) => None,
        (_, Some(incumbent)) => {
            let tie_pruning = if spec.ctx.objective.position == objective::Position::Last
                && spec.ctx.problems.problem.tie().entries().is_empty()
            {
                select::TiePruning::Allowed
            } else {
                select::TiePruning::Forbidden
            };
            Some(select::DominanceTarget {
                incumbent,
                tie_pruning,
            })
        }
    };
    let mut select_rt = select::LpSelectRuntime {
        lp: &mut worker.relaxation.lp,
        trail: &mut worker.relaxation.trail,
        learn_ctx: tables
            .clauses
            .as_deref_mut()
            .map(|clauses| probe::ProbeLearnContext {
                spec: (spec.ctx, &*node, worker.policies.mip),
                clauses,
                metrics: &mut worker.pending.metrics,
                pseudocosts: &mut worker.pending.pseudocosts,
                learned_clauses: &mut worker.pending.learned_clauses,
            }),
        dominance,
        proof_bounds: select::StrongBranchProofBounds::default(),
    };
    let active_workers = match spec.topology {
        ExecutionTopology::SingleWorker => 1,
        ExecutionTopology::Parallel => usize::from(worker.policies.mip.execution.workers.get()),
    };
    worker
        .policies
        .branch_selector
        .set_active_workers(active_workers);
    let sel_res = worker
        .policies
        .branch_selector
        .select_with_lp_with_learning(
            branch::BranchInput {
                node_id: node.id,
                depth: node.tree.depth,
                policy: &worker.policies.mip.branch,
                candidates: &cands,
                metrics: &combined_metrics,
            },
            select::LpSelectContext::new(objective_approx, lp_cutoff, spec.ctx.objective.offset)
                .with_objective(spec.ctx.objective)
                .with_resolve_pass(resolve_pass),
            &mut select_rt,
            tables.cancel,
            &mut worker.runtime.clock,
        );
    let mut proof_bounds = select_rt.proof_bounds;
    if worker.policies.mip.cert.mode == policy::CertifiedMode::Vipr {
        proof_bounds = select::StrongBranchProofBounds::default();
    }
    let sel_out = match sel_res {
        Ok(outcome) => outcome,
        Err(branch::BranchError::Stopped { .. }) => {
            worker.pending.metrics.record_phase_elapsed(
                metrics::Phase::StrongBranching,
                br_before,
                &worker.runtime.clock,
            );
            let paused_lb = node_lb.max(proof_bounds.lifted_node_lb);
            return Ok(OptimalDisposition::Finished(Box::new(
                build_paused_step_kind(node, worker, paused_lb.as_ref(), None),
            )));
        }
        Err(err) => return Err(err),
    };
    worker.pending.metrics.record_phase_elapsed(
        metrics::Phase::StrongBranching,
        br_before,
        &worker.runtime.clock,
    );

    match sel_out {
        select::LpSelectOutcome::PruneNode { reason } => {
            Ok(OptimalDisposition::Finished(Box::new(match reason {
                branch::PruneReason::ObjectiveCutoff => NodeStepKind::ClosedCutoff,
                _ => NodeStepKind::ClosedInfeasible,
            })))
        }
        select::LpSelectOutcome::TightenedResolve(fixings) => {
            node.bound.lower = node
                .bound
                .lower
                .clone()
                .max(node_lb)
                .max(proof_bounds.lifted_node_lb);
            for f in &fixings {
                node.payload.deltas.push(
                    trail::PendingBoundDelta::new(f.col, f.side, f.bound, trail::BoxOrigin::Exact)
                        .with_depth(node.tree.depth),
                );
                bump_dense_inference(
                    &mut worker.policies.inference_scores,
                    &mut worker.policies.inference_max,
                    f.col,
                );
                worker.pending.pseudocosts.inference_bumps.push((f.col, 1));
                worker
                    .policies
                    .branch_selector
                    .record_inference_bump(f.col, 1.0);
            }
            worker.pending.metrics.tightenings = worker
                .pending
                .metrics
                .tightenings
                .saturating_add(u64::try_from(fixings.len()).unwrap_or(0));
            Ok(OptimalDisposition::ResolveAgain)
        }
        select::LpSelectOutcome::Branch(step) => {
            let parent_basis = match artifacts.pre_cut_basis.take() {
                Some(pre_cut) => pre_cut,
                None => worker
                    .relaxation
                    .lp
                    .capture_basis(basis::CaptureWeights::Include),
            };
            let cand_ref = cands.iter().find(|c| c.col == step.selected_col);
            let branch_lp_value = cand_ref
                .map(|c| c.lp_value)
                .or_else(|| active_primals.get(step.selected_col.slot()).copied())
                .filter(|v| v.is_finite());
            let plunge_dir = plunge_direction(
                &worker.policies.branch_selector,
                cand_ref,
                step.selected_col,
                spec.incumbent_bound,
            );
            let lifted_parent_lb = node_lb.max(proof_bounds.lifted_node_lb);
            let [mut first, mut second] = spawn::spawn_branch_children(
                node,
                &step,
                spawn::SpawnContext {
                    candidate: cand_ref,
                    parent_lower: lifted_parent_lb.as_ref(),
                    parent_lp_obj: Some(objective_approx),
                    pseudocosts: Some(worker.policies.branch_selector.table()),
                    steering: Some(worker.policies.branch_selector.steering()),
                    plunge_dir,
                    down_proved_lower: proof_bounds.down_proved_lb.as_ref(),
                    up_proved_lower: proof_bounds.up_proved_lb.as_ref(),
                },
                Some(&parent_basis),
                &mut worker.runtime.node_allocator,
                &mut worker.runtime.clock,
            );
            first = first.with_branch_lp_value(branch_lp_value);
            second = second.with_branch_lp_value(branch_lp_value);
            Ok(OptimalDisposition::Finished(Box::new(
                NodeStepKind::Branched {
                    step,
                    children: vec![first, second],
                },
            )))
        }
    }
}

/// Pauses `node` with the current LP basis; `completion_basis`, when present, is the basis of an
/// interrupted fixed-integer completion LP that the next visit resumes.
fn build_paused_step_kind(
    node: &store::StoredNode,
    worker: &mut WorkerState,
    node_lb: Option<&number::Rational>,
    completion_basis: Option<basis::BasisState>,
) -> NodeStepKind {
    let pause_basis = worker
        .relaxation
        .lp
        .capture_basis(basis::CaptureWeights::Include);
    let mut updated = node.clone().with_basis(Some(pause_basis));
    if completion_basis.is_some() {
        updated = updated.with_completion_basis(completion_basis);
    }
    if let Some(lb) = node_lb
        && updated.bound.lower.as_ref().is_none_or(|old| lb > old)
    {
        updated.bound.lower = Some(lb.clone());
    }

    NodeStepKind::Paused {
        task: store::PausedTask::new(
            worker.runtime.worker_id,
            node.id,
            updated.bound.lower.clone(),
            node.tree.depth,
            node.tree.generation,
            store::PausedTaskKind::NodeLp,
        ),
        updated_node: updated,
    }
}

fn record_child_lp_pseudocost(node: &store::StoredNode, child_obj: f64, worker: &mut WorkerState) {
    if node.tree.depth == 0 {
        return;
    }
    let Some(branch_col) = node.tree.last_branch_col else {
        return;
    };
    let Some(parent_obj) = node.bound.parent_lp_obj else {
        return;
    };
    let Some(last_delta) = node.payload.deltas.last() else {
        return;
    };
    if last_delta.column != branch_col || last_delta.depth.is_some_and(|d| d != node.tree.depth) {
        return;
    }
    let dir = match last_delta.side {
        domain::Side::Upper => branch::BranchDirection::Down,
        domain::Side::Lower => branch::BranchDirection::Up,
    };
    let lp_value = node
        .payload
        .branch_lp_value
        .filter(|v| v.is_finite())
        .unwrap_or(0.5);
    let per_unit = pseudocost::compute_unit_gain_f64(lp_value, parent_obj, child_obj, dir);
    let unit_gain_ppm = pseudocost::float_to_clamped_ppm(per_unit);
    let scoring = worker.policies.mip.branch.scoring;
    worker
        .policies
        .branch_selector
        .table_mut()
        .record_observation(branch_col, dir, unit_gain_ppm, 0, scoring);
    worker
        .policies
        .branch_selector
        .record_observation_f64(branch_col, dir, per_unit);
    worker
        .pending
        .pseudocosts
        .observations
        .push(pseudocost::PseudocostObservation {
            col: branch_col,
            dir,
            unit_gain_ppm,
            probe_work_sub_ticks: 0,
        });
}

/// Synced metrics plus this worker's live intra-epoch delta, so the SB budget sees its own spend.
fn branch_metrics(
    synced: Option<&metrics::Metrics>,
    pending: &metrics::MetricsDelta,
) -> metrics::Metrics {
    let mut combined = synced.cloned().unwrap_or_default();
    combined.merge_delta(pending);
    combined
}

fn bump_dense_inference(scores: &mut [u64], max_score: &mut u64, col: column::Id) {
    if let Some(slot) = scores.get_mut(col.slot()) {
        let next = slot.saturating_add(1);
        *slot = next;
        *max_score = (*max_score).max(next);
    }
}

fn record_trail_inference_bumps(
    branch_trail: &trail::BranchTrail,
    start_entry_idx: usize,
    inference_scores: &mut [u64],
    inference_max: &mut u64,
    pending: &mut pseudocost::PendingPseudocostUpdates,
    branch_selector: &mut select::ReliabilitySelector,
) -> u64 {
    let Some(entries) = branch_trail.kernel().entries().get(start_entry_idx..) else {
        return 0;
    };
    let mut inferred = 0_u64;
    for entry in entries {
        match entry.reason {
            kernel_trail::TrailReason::Implication { trigger } => {
                inferred = inferred.saturating_add(1);
                bump_dense_inference(inference_scores, inference_max, trigger);
                pending.inference_bumps.push((trigger, 1));
                branch_selector.record_inference_bump(trigger, 1.0);
                bump_dense_inference(inference_scores, inference_max, entry.column);
                pending.inference_bumps.push((entry.column, 1));
                branch_selector.record_inference_bump(entry.column, 1.0);
            }
            kernel_trail::TrailReason::Constraint { .. }
            | kernel_trail::TrailReason::Clause { .. }
            | kernel_trail::TrailReason::Clique { .. } => {
                inferred = inferred.saturating_add(1);
                bump_dense_inference(inference_scores, inference_max, entry.column);
                pending.inference_bumps.push((entry.column, 1));
                branch_selector.record_inference_bump(entry.column, 1.0);
            }
            kernel_trail::TrailReason::Root
            | kernel_trail::TrailReason::Decision
            | kernel_trail::TrailReason::ObjectiveCutoff { .. } => {}
        }
    }
    inferred
}

/// Side a plunge descends into after branching `col`. With an incumbent it is the side whose
/// branchings propagate more fixings, as that reaches integral leaves sooner; before one (and on
/// ties) it is the pseudocost side, since more fixings need not lead to a feasible leaf.
fn plunge_direction(
    selector: &select::ReliabilitySelector,
    cand: Option<&branch::BranchCandidate>,
    col: column::Id,
    incumbent_bound: Option<&number::Rational>,
) -> branch::BranchDirection {
    incumbent_bound
        .and_then(|_| selector.steering().inference_preferred_direction(col))
        .unwrap_or_else(|| {
            spawn::choose_plunge_direction_with_steering(
                cand,
                selector.table(),
                Some(selector.steering()),
            )
        })
}

/// Attributes `inferred` propagated fixings to `node`'s branching decision when it is the only
/// decision replayed on top of the cached parent path (a plunge step), so the count is exact.
fn record_branch_inferences(node: &store::StoredNode, worker: &mut WorkerState, inferred: u64) {
    let fresh = node
        .payload
        .deltas
        .len()
        .saturating_sub(worker.active_path.deltas.len());
    if fresh != 1 || worker.active_path.frames.is_empty() {
        return;
    }
    let Some(last) = node.payload.deltas.last() else {
        return;
    };
    let dir = match last.side {
        domain::Side::Lower => branch::BranchDirection::Up,
        domain::Side::Upper => branch::BranchDirection::Down,
    };
    let count = f64::from(u32::try_from(inferred).unwrap_or(u32::MAX));
    worker
        .policies
        .branch_selector
        .record_branch_inferences(last.column, dir, count);
}

fn populate_inference_gains(
    cands: &mut [branch::BranchCandidate],
    km: &model::Model,
    st: &structure::Structure,
    inference_scores: &[u64],
    dyn_max: u64,
    clock: &mut clock::DetClock,
) {
    if cands.is_empty() {
        return;
    }
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(cands.len()).unwrap_or(u64::MAX),
    );
    let mut struct_max = 0_usize;
    for cand in cands.iter() {
        let links = st
            .implications
            .edges_of(cand.col)
            .len()
            .saturating_add(st.cliques.cliques_of(cand.col).len())
            .saturating_add(km.literal_indicator_slots(cand.col).len());
        struct_max = struct_max.max(links);
    }
    for cand in cands {
        let col_id = cand.col;
        let dyn_ppm = if dyn_max > 0 {
            let dyn_count = inference_scores.get(col_id.slot()).copied().unwrap_or(0);
            let scaled =
                (u128::from(dyn_count) * u128::from(INFER_DYNAMIC_CAP_PPM)) / u128::from(dyn_max);

            u64::try_from(scaled).unwrap_or(INFER_DYNAMIC_CAP_PPM)
        } else {
            0
        };
        let struct_ppm = if struct_max > 0 {
            let struct_links = st
                .implications
                .edges_of(col_id)
                .len()
                .saturating_add(st.cliques.cliques_of(col_id).len())
                .saturating_add(km.literal_indicator_slots(col_id).len());
            let scaled = (u128::from(u64::try_from(struct_links).unwrap_or(u64::MAX))
                * u128::from(INFER_STRUCT_CAP_PPM))
                / u128::from(u64::try_from(struct_max).unwrap_or(1));

            u64::try_from(scaled).unwrap_or(INFER_STRUCT_CAP_PPM)
        } else {
            0
        };
        cand.inference_gain_ppm = dyn_ppm.saturating_add(struct_ppm).min(INFER_TOTAL_CAP_PPM);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::space::node as space_node;
    use milp_core::{clock, domain};
    use milp_cuts::cuts::pool;
    use milp_exact::number;
    use milp_model::kernel::conflict;
    use milp_model::policy;

    use crate::branch::dive_runner::NodeDiveRunner;
    use crate::branch::{state, store, worker};

    #[test]
    fn plunge_side_follows_inference_only_after_an_incumbent_across_ladder() {
        use milp_core::problem::{column, metadata};

        use crate::branch::{self, select};

        let inc = number::Rational::from(1_i128);
        for n in [1_u32, 4, 16, 64] {
            let mut sel = select::ReliabilitySelector::new(u64::from(n));
            // Up branchings propagate fixings and down ones none, so the global history prefers
            // up for a column without history of its own.
            for i in 0..n {
                sel.record_branch_inferences(
                    column::Id::new(i),
                    branch::BranchDirection::Up,
                    f64::from(n) * 2.0,
                );
                sel.record_branch_inferences(
                    column::Id::new(i),
                    branch::BranchDirection::Down,
                    0.0,
                );
            }
            let col = column::Id::new(n);
            let cand = branch::BranchCandidate {
                col,
                lp_value: 0.25,
                current_bounds: domain::Bounds::new(0, 1).unwrap(),
                conflict_score_ppm: 0,
                inference_gain_ppm: 0,
                priority_class: metadata::PriorityClass::new(0),
            };
            assert_eq!(
                super::plunge_direction(&sel, Some(&cand), col, None),
                branch::BranchDirection::Down,
                "n={n}: the pseudocost side rules before an incumbent"
            );
            assert_eq!(
                super::plunge_direction(&sel, Some(&cand), col, Some(&inc)),
                branch::BranchDirection::Up,
                "n={n}: the inference side rules after one"
            );
        }
    }

    #[test]
    fn worker_resolves_sb_forced_fixings_to_close_root_optimum() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        // 2 x0 + 2 x1 >= 3, min x0 + 2 x1: forcing x1>=1 and x0>=1 proves root integer optimum (1, 1) = 3.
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
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let root_id = space_node::NodeId::new(0, 0);
        let mut root = store::StoredNode::root(root_id, 0);
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let res = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let expected_obj = number::Rational::from(3_i128);
        assert!(matches!(
            res.kind,
            worker::NodeStepKind::IntegralAccepted { ref incumbent, .. }
                if incumbent.candidate.active_value == expected_obj
        ));
    }

    #[test]
    fn worker_pauses_cleanly_when_cancelled_during_strong_branching() {
        use std::sync::atomic::AtomicBool;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        // Fractional LP relaxation (0.5, 0.5, ...) without triggering LP pruning so SB runs.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2), (x3, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let root_id = space_node::NodeId::new(0, 0);
        let mut root = store::StoredNode::root(root_id, 0);
        let cancelled = AtomicBool::new(true);
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: Some(&cancelled),
        };
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let mut artifacts = super::StepArtifacts::default();
        let disp = super::handle_optimal_node(
            &spec,
            &mut root,
            &mut w,
            &mut tables,
            (
                1.5,
                Some(number::Rational::from(1_i128)),
                super::eval::LeafClosureProof::Proven,
                &[0.5, 0.5, 0.5, 0.0],
                None,
            ),
            0,
            &mut artifacts,
        )
        .expect("cancelled strong branching pauses cleanly instead of erroring");
        assert!(matches!(
            disp,
            super::OptimalDisposition::Finished(kind)
                if matches!(*kind, worker::NodeStepKind::Paused { .. })
        ));
    }

    #[test]
    fn incremental_lca_plunging_matches_fresh_depth_zero_boxes_and_avoids_replay() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let x4 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        // Chain of constraints forcing propagations down a plunge:
        // x0 + x1 <= 1, x1 + x2 == 1, 2 x0 + 2 x3 + 2 x4 >= 3
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x3, 2), (x4, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3), (x3, 4), (x4, 5)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut inc_w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
        let mut inc_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut inc_pool = pool::CutPool::with_capacity(64);

        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };

        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let root_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut inc_clauses),
                cut_pool: Some(&mut inc_pool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut root, &mut inc_w, &mut tables).unwrap()
        };
        let worker::NodeStepKind::Branched {
            children: root_children,
            ..
        } = root_res.kind
        else {
            panic!("expected root branch");
        };
        assert_eq!(root_children.len(), 2);

        // Plunge down child 0, then jump to sibling child 1, verifying exact agreement on
        // propagated boxes and NodeStepKind against a fresh depth-0 worker at every step.
        let mut plunge_node = root_children.first().cloned().unwrap();
        let sibling_node = root_children.get(1).cloned().unwrap();

        let prop_before_child0 = inc_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        let child0_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut inc_clauses),
                cut_pool: Some(&mut inc_pool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut plunge_node, &mut inc_w, &mut tables).unwrap()
        };
        let prop_after_child0 = inc_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        let inc_child0_prop_ticks = prop_after_child0.saturating_sub(prop_before_child0);
        let inc_child0_boxes = inc_w.relaxation.trail.all_finite_bounds();

        let mut fresh_w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
        let mut fresh_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut fresh_pool = pool::CutPool::with_capacity(64);
        let mut fresh_tables = worker::NodeStepTables {
            clauses: Some(&mut fresh_clauses),
            cut_pool: Some(&mut fresh_pool),
            cancel: None,
        };
        let mut fresh_child0 = root_children.first().cloned().unwrap();
        let fresh_child0_res =
            worker::run_node_step(&spec, &mut fresh_child0, &mut fresh_w, &mut fresh_tables)
                .unwrap();
        assert_eq!(
            std::mem::discriminant(&child0_res.kind),
            std::mem::discriminant(&fresh_child0_res.kind)
        );
        if matches!(child0_res.kind, worker::NodeStepKind::Branched { .. }) {
            assert_eq!(
                inc_child0_boxes,
                fresh_w.relaxation.trail.all_finite_bounds()
            );
        }
        let fresh_child0_prop_ticks = fresh_w
            .pending
            .metrics
            .phase_sub_ticks
            .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
            .copied()
            .unwrap_or(0);
        assert!(
            inc_child0_prop_ticks <= fresh_child0_prop_ticks,
            "incremental prop ({inc_child0_prop_ticks}) exceeded fresh ({fresh_child0_prop_ticks})"
        );

        // If child 0 branched, plunge one level deeper and compare against fresh depth-0 worker.
        if let worker::NodeStepKind::Branched {
            children: grand_children,
            ..
        } = child0_res.kind
        {
            let mut gc0 = grand_children.first().cloned().unwrap();
            let prop_before_gc0 = inc_w
                .pending
                .metrics
                .phase_sub_ticks
                .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
                .copied()
                .unwrap_or(0);
            let gc0_res = {
                let mut tables = worker::NodeStepTables {
                    clauses: Some(&mut inc_clauses),
                    cut_pool: Some(&mut inc_pool),
                    cancel: None,
                };
                worker::run_node_step(&spec, &mut gc0, &mut inc_w, &mut tables).unwrap()
            };
            let prop_after_gc0 = inc_w
                .pending
                .metrics
                .phase_sub_ticks
                .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
                .copied()
                .unwrap_or(0);
            let inc_gc0_prop = prop_after_gc0.saturating_sub(prop_before_gc0);

            let mut fresh_gc_w =
                worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
            let mut fgc_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
            let mut fgc_pool = pool::CutPool::with_capacity(64);
            let mut fgc_tables = worker::NodeStepTables {
                clauses: Some(&mut fgc_clauses),
                cut_pool: Some(&mut fgc_pool),
                cancel: None,
            };
            let mut fresh_gc0 = grand_children.first().cloned().unwrap();
            let fresh_gc0_res =
                worker::run_node_step(&spec, &mut fresh_gc0, &mut fresh_gc_w, &mut fgc_tables)
                    .unwrap();
            assert_eq!(
                std::mem::discriminant(&gc0_res.kind),
                std::mem::discriminant(&fresh_gc0_res.kind)
            );
            if matches!(gc0_res.kind, worker::NodeStepKind::Branched { .. }) {
                assert_eq!(
                    inc_w.relaxation.trail.all_finite_bounds(),
                    fresh_gc_w.relaxation.trail.all_finite_bounds()
                );
            }
            let fresh_gc0_prop = fresh_gc_w
                .pending
                .metrics
                .phase_sub_ticks
                .get(milp_model::kernel::metrics::Phase::PropagationConflict.index())
                .copied()
                .unwrap_or(0);
            assert!(inc_gc0_prop <= fresh_gc0_prop);
        }

        // Now jump back to sibling_node (child 1 of root) on inc_w and compare against fresh!
        let mut sib = sibling_node.clone();
        let sib_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut inc_clauses),
                cut_pool: Some(&mut inc_pool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut sib, &mut inc_w, &mut tables).unwrap()
        };
        let mut fresh_sib_w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
        let mut fsib_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut fsib_pool = pool::CutPool::with_capacity(64);
        let mut fsib_tables = worker::NodeStepTables {
            clauses: Some(&mut fsib_clauses),
            cut_pool: Some(&mut fsib_pool),
            cancel: None,
        };
        let mut fresh_sib = sibling_node;
        let fresh_sib_res =
            worker::run_node_step(&spec, &mut fresh_sib, &mut fresh_sib_w, &mut fsib_tables)
                .unwrap();
        assert_eq!(
            std::mem::discriminant(&sib_res.kind),
            std::mem::discriminant(&fresh_sib_res.kind)
        );
        if matches!(sib_res.kind, worker::NodeStepKind::Branched { .. }) {
            assert_eq!(
                inc_w.relaxation.trail.all_finite_bounds(),
                fresh_sib_w.relaxation.trail.all_finite_bounds()
            );
        }
    }

    #[test]
    fn worker_combines_live_pending_metrics_for_sb_budget() {
        // Live intra-epoch SB work must reach the SB budget whether or not synced metrics exist.
        for synced_sb_wu in [None, Some(0_u64), Some(1_000), Some(64_000)] {
            let synced = synced_sb_wu.map(|wu| {
                let mut m = milp_model::kernel::metrics::Metrics::new();
                m.record_phase(
                    milp_model::kernel::metrics::Phase::StrongBranching,
                    clock::DetClock::work_units_to_sub_ticks(wu),
                );
                m
            });
            let mut pending = milp_model::kernel::metrics::MetricsDelta::default();
            pending.add_phase_sub_ticks(
                milp_model::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(16_384),
            );
            let combined = super::branch_metrics(synced.as_ref(), &pending);
            assert_eq!(
                combined.phase_sub_ticks(milp_model::kernel::metrics::Phase::StrongBranching),
                clock::DetClock::work_units_to_sub_ticks(
                    synced_sb_wu.unwrap_or(0).saturating_add(16_384)
                )
            );
        }
    }

    #[test]
    fn worker_records_child_lp_pseudocost_observation_and_inference_gains() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        // 2 x0 + 2 x1 + 2 x2 >= 3 and x0 + x1 <= 1 -> root LP has fractionality; branching on x0
        // gives child LP objective increase recorded via parent_lp_obj.
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (x1, 4), (x2, 6)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mut mip = policy::MipPolicy::default();
        mip.branch.probe.max_pivots = policy::PositiveCount::const_new(4);
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 7, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };

        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let root_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut clauses),
                cut_pool: Some(&mut cpool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap()
        };
        let worker::NodeStepKind::Branched { step, children } = root_res.kind else {
            panic!("expected root to branch");
        };
        let branch_col = step.selected_col;
        let _ = w.flush_epoch_output();

        // Execute child node with known parent_lp_obj; settling Optimal must push a real
        // PseudocostObservation for branch_col into pending.pseudocosts.observations.
        let mut child = children.into_iter().next().expect("child");
        assert!(child.bound.parent_lp_obj.is_some());
        assert!(child.payload.branch_lp_value.is_some());
        child.bound.parent_lp_obj = Some(0.0);
        let _child_res = {
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut clauses),
                cut_pool: Some(&mut cpool),
                cancel: None,
            };
            worker::run_node_step(&spec, &mut child, &mut w, &mut tables).unwrap()
        };
        let delta = w.flush_epoch_output();
        assert!(
            delta
                .pseudocosts
                .observations
                .iter()
                .any(|o| o.col == branch_col && o.probe_work_sub_ticks == 0 && o.unit_gain_ppm > 0),
            "expected child LP pseudocost observation for {branch_col:?}, got {:?}",
            delta.pseudocosts.observations
        );

        // Inference gains must populate from clique/implication structure + dynamic trail bumps
        // in O(|cands|) while recording Scan clock ticks.
        if let Some(slot) = w.policies.inference_scores.get_mut(x0.slot()) {
            *slot = 2;
        }
        w.policies.inference_max = w.policies.inference_max.max(2);
        let mut cands = crate::branch::eval::collect_fractional_candidates_dense(
            &ctx.problems.problem,
            &w.relaxation.trail,
            &[0.5, 0.5, 0.5],
            &[],
            0.0,
            &[],
        );
        let scan_before = w.runtime.clock.family_count(clock::CounterFamily::Scan);
        super::populate_inference_gains(
            &mut cands,
            &ctx.problems.kernel_model,
            &ctx.problems.structure,
            &w.policies.inference_scores,
            w.policies.inference_max,
            &mut w.runtime.clock,
        );
        let scan_after = w.runtime.clock.family_count(clock::CounterFamily::Scan);
        assert_eq!(
            scan_after.saturating_sub(scan_before),
            u64::try_from(cands.len()).unwrap()
        );
        let cand_x0 = cands.iter().find(|c| c.col == x0).expect("x0 candidate");
        assert!(cand_x0.inference_gain_ppm >= 50_000);
    }

    #[test]
    fn worker_objective_cutoff_tightens_vub_chain_and_prunes_dominated_node() {
        let mut mb = builder::Builder::new();
        let y_open = mb.add_binary().unwrap();
        let flow = mb.add_integer(0, 10).unwrap();
        let z_slack = mb.add_binary().unwrap();
        // VUB: flow <= 5 * y_open; demand: flow + z_slack >= 2 -> if y_open == 0, z_slack <= 1
        // cannot satisfy 0 + z_slack >= 2!
        mb.add_linear_domain(
            vec![(flow, 1), (y_open, -5)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(flow, 1), (z_slack, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // Minimize 10*y_open + z_slack.
        mb.add_level(
            objective::Sense::Minimize,
            vec![(y_open, 10), (z_slack, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let nid = space_node::NodeId::new(0, 1);
        let mut node = store::StoredNode::root(nid, 0);
        node.tree.depth = 1;
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        let inc = number::Rational::from(10_i128);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: Some(&inc),
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let res = worker::run_node_step(&spec, &mut node, &mut w, &mut tables).unwrap();
        assert!(
            matches!(res.kind, worker::NodeStepKind::Narrowed),
            "expected objective cutoff + VUB chain to prune node before LP, got {:?}",
            res.kind
        );
        assert_eq!(w.pending.metrics.lp_solves, 0);
    }

    #[test]
    fn worker_sync_symmetry_installs_propagator_after_none_init() {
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
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        assert!(w.relaxation.sym_prop.is_none());

        let mut sym_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let sym_det = milp_sym::symmetry::detect_symmetries(
            &prob,
            mip.symmetry,
            milp_sym::symmetry::graph::DetectionContext::default(),
            None,
            &mut sym_clk,
        )
        .unwrap();
        assert!(!sym_det.propagator.is_empty());

        let sym_arc = Arc::new(sym_det.propagator);
        w.sync_symmetry(Some(&sym_arc));
        assert!(w.relaxation.sym_prop.is_some());
    }

    #[test]
    fn strict_rc_cutoff_subtracts_grid_only_for_last_untied_integer_level() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let obj_id = mb.objective(vec![(x0, 3), (x1, 6)]).unwrap();
        mb.level(objective::Level::new(
            obj_id,
            0_i128,
            Some(3_i128),
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = mb.build().unwrap();
        let obj_last = state::ObjectiveState::from_problem(&prob, 0);
        let inc = number::Rational::from(9_i128);

        // Last level, empty ties, grid = 3 -> strict improvement cutoff is 9 - 3 = 6.
        assert_eq!(
            obj_last.strict_rc_cutoff(&prob, &inc),
            number::Rational::from(6_i128)
        );

        // Earlier level must preserve ties -> keeps 9.
        let mut obj_earlier = obj_last;
        obj_earlier.position = objective::Position::Earlier;
        assert_eq!(obj_earlier.strict_rc_cutoff(&prob, &inc), inc);

        // Non-integer objective keeps inc unchanged.
        let mut obj_cont = obj_last;
        obj_cont.all_integer_objective = false;
        assert_eq!(obj_cont.strict_rc_cutoff(&prob, &inc), inc);
    }

    #[test]
    fn live_node_dive_finds_incumbent_and_restores_trail_and_warm_lp() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
        for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            mb.add_linear_domain(
                vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                ],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 11, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(32);
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: Some(&mut cpool),
            cancel: None,
        };
        let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let worker::NodeStepKind::Branched { .. } = step.kind else {
            panic!("expected fractional root to branch");
        };
        let primals = step.last_primals.expect("branching primals");
        let bounds_before = w.relaxation.trail.all_finite_bounds();
        let trail_len_before = w.relaxation.trail.kernel().len();
        let lp_bounds_before: Vec<_> = ctx
            .problems
            .kernel_model
            .columns()
            .iter()
            .map(|c| w.relaxation.lp.column_bounds(c.id))
            .collect();

        let dive_res = w
            .run_live_node_dive(worker::LiveNodeDiveRequest {
                spec: &spec,
                node: &root,
                initial_primals: &primals,
                root_point: None,
                incumbent_f64: None,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
                stop_sub_ticks: None,
                cancel: None,
            })
            .expect("live dive ok");

        assert!(dive_res.spent_sub_ticks > 0);
        assert!(
            dive_res.candidate.is_some(),
            "warm-basis live-node dive must find a verified incumbent"
        );
        assert_eq!(w.relaxation.trail.all_finite_bounds(), bounds_before);
        assert_eq!(w.relaxation.trail.kernel().len(), trail_len_before);
        let lp_bounds_after: Vec<_> = ctx
            .problems
            .kernel_model
            .columns()
            .iter()
            .map(|c| w.relaxation.lp.column_bounds(c.id))
            .collect();
        assert_eq!(lp_bounds_after, lp_bounds_before);
    }

    #[test]
    fn live_node_dive_verifies_mixed_integer_completion_with_reserve() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..3).map(|_| mb.add_binary().unwrap()).collect();
        let y = mb.add_continuous(0_i64, 10_i64).unwrap();
        for &(a, b) in &[(0, 1), (1, 2), (2, 0)] {
            mb.add_linear_domain(
                vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                ],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        }
        // 2*y - x0 - x1 - x2 >= 1 forces fractional continuous completion y = 3/2 at optimum.
        mb.add_linear_domain(
            vec![
                (y, 2),
                (vars.first().copied().unwrap(), -1),
                (vars.get(1).copied().unwrap(), -1),
                (vars.get(2).copied().unwrap(), -1),
            ],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter()
                .map(|&v| (v, 1_i64))
                .chain(std::iter::once((y, 1_i64))),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 13, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: None,
            cancel: None,
        };
        let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
        let worker::NodeStepKind::Branched { .. } = step.kind else {
            panic!("expected fractional root on mixed-integer model");
        };
        let primals = step.last_primals.expect("branching primals");
        let dive_res = w
            .run_live_node_dive(worker::LiveNodeDiveRequest {
                spec: &spec,
                node: &root,
                initial_primals: &primals,
                root_point: None,
                incumbent_f64: None,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
                stop_sub_ticks: None,
                cancel: None,
            })
            .expect("mixed-integer live dive ok");
        let cand = dive_res
            .candidate
            .expect("mixed-integer completion reserve must verify continuous completion");
        assert!(
            cand.candidate.active_value >= number::Rational::new(7_i128, 2_i128).unwrap(),
            "verified incumbent objective {} must satisfy exact MILP constraints",
            cand.candidate.active_value
        );
    }

    #[test]
    fn live_node_dive_replays_global_fixings_and_deltas_cleanly_after_lp_rebuild() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
        for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
            mb.add_linear_domain(
                vec![
                    (vars.get(a).copied().unwrap(), 1),
                    (vars.get(b).copied().unwrap(), 1),
                ],
                domain::Range::AtLeast(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&v| (v, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 17, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let root_spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: None,
            cancel: None,
        };
        let step = worker::run_node_step(&root_spec, &mut root, &mut w, &mut tables).unwrap();
        let worker::NodeStepKind::Branched { children, .. } = step.kind else {
            panic!("expected root branch");
        };
        let child = children.into_iter().next().expect("child node");
        let primals = step.last_primals.expect("root primals");

        // Simulate cut compaction clearing active_path.frames while a valid global fixing exists.
        w.on_lp_rebuilt();
        assert!(w.active_path.frames.is_empty());

        let fixed_col = vars.get(5).copied().expect("v5");
        let global_fixings = [crate::branch::reduced_costs::GlobalFixing {
            column: fixed_col,
            side: domain::Side::Upper,
            value: 0,
            validity: ctx.objective.base_validity,
        }];
        let replay_spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &global_fixings,
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let trail_len_before = w.relaxation.trail.kernel().len();

        let dive_res = w
            .run_live_node_dive(worker::LiveNodeDiveRequest {
                spec: &replay_spec,
                node: &child,
                initial_primals: &primals,
                root_point: None,
                incumbent_f64: None,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
                stop_sub_ticks: None,
                cancel: None,
            })
            .expect("replay live dive ok");

        let cand = dive_res
            .candidate
            .expect("replay live dive must find valid incumbent");
        let v5_val = cand
            .candidate
            .rational_values
            .get(fixed_col.slot())
            .cloned()
            .expect("v5");
        assert_eq!(
            v5_val,
            number::Rational::zero(),
            "replay live dive must honor valid spec.global_fixings"
        );
        // Active path must not be mutated or left with stale frames/deltas.
        assert!(w.active_path.frames.is_empty());
        assert_eq!(w.relaxation.trail.kernel().len(), trail_len_before);
    }

    #[test]
    fn live_node_dive_prefix_determinism_under_l_and_2l_budgets() {
        let build = || {
            let mut mb = builder::Builder::new();
            let vars: Vec<_> = (0..6).map(|_| mb.add_binary().unwrap()).collect();
            for &(a, b) in &[(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)] {
                mb.add_linear_domain(
                    vec![
                        (vars.get(a).copied().unwrap(), 1),
                        (vars.get(b).copied().unwrap(), 1),
                    ],
                    domain::Range::AtLeast(1),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .unwrap();
            }
            mb.add_level(
                objective::Sense::Minimize,
                vars.iter().map(|&v| (v, 1_i64)),
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = Arc::new(mb.build().unwrap());
            let bundle = state::ProblemBundle::unreduced(prob).unwrap();
            state::LevelContext::new(bundle, 0, None)
        };
        let mip = policy::MipPolicy::default();
        let wu = clock::DetClock::work_units_to_sub_ticks;

        let run_with_budget = |budget_wu: u64| {
            let ctx = build();
            let mut w =
                worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 19, 0).unwrap();
            let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
            let mut root = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
            let spec = worker::NodeRunSpec {
                ctx: &ctx,
                global_fixings: &[],
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                topology: worker::ExecutionTopology::SingleWorker,
                tree_cuts_enabled: policy::Switch::Off,
                metrics: None,
            };
            let mut tables = worker::NodeStepTables {
                clauses: Some(&mut clauses),
                cut_pool: None,
                cancel: None,
            };
            let step = worker::run_node_step(&spec, &mut root, &mut w, &mut tables).unwrap();
            let primals = step.last_primals.expect("primals");
            w.run_live_node_dive(worker::LiveNodeDiveRequest {
                spec: &spec,
                node: &root,
                initial_primals: &primals,
                root_point: None,
                incumbent_f64: None,
                arm: milp_model::kernel::dive::DiveArm::Fractional,
                budget_sub_ticks: wu(budget_wu),
                stop_sub_ticks: None,
                cancel: None,
            })
            .expect("dive ok")
        };

        let r_l = run_with_budget(65_536);
        let r_2l = run_with_budget(131_072);
        assert_eq!(
            r_l.candidate.as_ref().map(|c| &c.candidate.rational_values),
            r_2l.candidate
                .as_ref()
                .map(|c| &c.candidate.rational_values)
        );
        assert_eq!(r_l.spent_sub_ticks, r_2l.spent_sub_ticks);
    }

    #[test]
    fn live_node_dive_linesearch_uses_root_point_when_incumbent_missing() {
        use milp_core::problem::scalar;

        use crate::branch::{self, trail};

        let mut mb = builder::Builder::new();
        let tag = constraint::Tag::new(0);
        let x0 = mb.add_integer(0, 10).unwrap();
        let x1 = mb.add_integer(0, 10).unwrap();
        // Fractional relaxation leaves both integers fractional and wide open.
        mb.add_linear(
            vec![(x0, 2), (x1, 2)],
            scalar::LinearRange::ge(5),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1)],
            0,
            objective::HoldRule::Exact,
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let root_trail =
            trail::BranchTrail::from_model(&ctx.problems.kernel_model, ctx.objective.base_validity);
        let pc_table = branch::PseudocostTable::new(0);
        let obj_coeffs = [1.0, 1.0];
        let open = vec![0, 1];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let primal = [1.5_f64, 1.5_f64];

        // With `incumbent_f64: None` and `root_point = [0.0, 4.0]`:
        // x1 moved down from root (diff = -2.5 < 0) -> smaller score than x0 (diff = +1.5),
        // with primary_side = Upper.
        let rp_a = [0.0_f64, 4.0_f64];
        let choices_a = super::collect_live_dive_choices(
            &super::LiveDiveChoiceContext {
                spec: &spec,
                branch_trail: &root_trail,
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                primal: &primal,
                root_point: Some(&rp_a),
                incumbent_f64: None,
                pc_table: &pc_table,
                obj_coeffs: &obj_coeffs,
            },
            &mut open.clone(),
            &mut clk,
        );
        let first_a = choices_a.first().copied().expect("choices_a non-empty");
        assert_eq!(first_a.col, 1);
        assert_eq!(first_a.primary_side, domain::Side::Upper);

        // Reversing the root_point rays flips which column is top-ranked.
        let rp_b = [4.0_f64, 0.0_f64];
        let choices_b = super::collect_live_dive_choices(
            &super::LiveDiveChoiceContext {
                spec: &spec,
                branch_trail: &root_trail,
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                primal: &primal,
                root_point: Some(&rp_b),
                incumbent_f64: None,
                pc_table: &pc_table,
                obj_coeffs: &obj_coeffs,
            },
            &mut open.clone(),
            &mut clk,
        );
        let first_b = choices_b.first().copied().expect("choices_b non-empty");
        assert_eq!(first_b.col, 0);
        assert_eq!(first_b.primary_side, domain::Side::Upper);

        // Also verify `run_live_node_dive` threads `root_point` into Linesearch cleanly end-to-end.
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let node = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let out = w
            .run_live_node_dive(worker::LiveNodeDiveRequest {
                spec: &spec,
                node: &node,
                initial_primals: &primal,
                root_point: Some(&rp_a),
                incumbent_f64: None,
                arm: milp_model::kernel::dive::DiveArm::Linesearch,
                budget_sub_ticks: clock::DetClock::work_units_to_sub_ticks(65_536),
                stop_sub_ticks: None,
                cancel: None,
            })
            .expect("live Linesearch dive with root_point ok");
        assert!(out.candidate.is_some());
    }

    #[test]
    fn active_path_caches_frames_and_bounds_rollback_work_across_budget_expired_plunge_ladder() {
        let mut mb = builder::Builder::new();
        let nvars = 120_usize;
        let nrows = 50_usize;
        let vars: Vec<_> = (0..nvars).map(|_| mb.add_integer(0, 10).unwrap()).collect();
        let tag = constraint::Tag::new(0);
        // Each row touches all 120 integer columns with even base weights plus a fractional RHS so
        // depth >= 1 propagation (`prop_wu <= 1075`) expires mid-queue (`has_pending_work == true`)
        // while keeping LP relaxations fractional across a multi-step plunge.
        for r in 0..nrows {
            let mut terms: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(j, &col)| {
                    let c = if j == r { 3 } else { 2 };
                    (col, c)
                })
                .collect();
            terms.shrink_to_fit();
            mb.add_linear_domain(
                terms,
                domain::Range::AtLeast(15),
                constraint::Origin::Model(tag),
            )
            .unwrap();
        }
        mb.add_level(
            objective::Sense::Minimize,
            vars.iter().map(|&c| (c, 1_i64)),
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();

        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: None,
            cancel: None,
        };
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };

        let mut current = store::StoredNode::root(space_node::NodeId::new(0, 0), 0);
        let mut sibling_at_depth2: Option<store::StoredNode> = None;

        for depth in 0_usize..=5 {
            let res = worker::run_node_step(&spec, &mut current, &mut w, &mut tables).unwrap();
            assert!(
                !w.relaxation.propagator.has_pending_work(),
                "restore_active_tip must clear any undrained queues after depth {depth}"
            );
            assert!(
                w.active_path.frames.len() > depth,
                "active_path must cache plunged frame at depth {depth}, got {} frames",
                w.active_path.frames.len()
            );
            let worker::NodeStepKind::Branched { mut children, .. } = res.kind else {
                panic!("expected branch at depth {depth}");
            };
            assert!(
                children.len() >= 2,
                "expected binary split at depth {depth}"
            );
            let mut it = children.drain(..);
            let first = it.next().unwrap();
            let second = it.next().unwrap();
            if depth == 1 {
                sibling_at_depth2 = Some(second);
            }
            current = first;
        }

        // Backtrack from depth-5 plunge tip to the saved depth-2 sibling and verify exact parity
        // with a fresh worker solving that sibling from scratch.
        let mut sib_node = sibling_at_depth2.unwrap();
        let mut sib_copy = sib_node.clone();
        let sib_res = worker::run_node_step(&spec, &mut sib_node, &mut w, &mut tables).unwrap();
        assert!(!w.relaxation.propagator.has_pending_work());

        let mut fresh_w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut fresh_clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut fresh_tables = worker::NodeStepTables {
            clauses: Some(&mut fresh_clauses),
            cut_pool: None,
            cancel: None,
        };
        let fresh_res =
            worker::run_node_step(&spec, &mut sib_copy, &mut fresh_w, &mut fresh_tables).unwrap();
        assert_eq!(
            std::mem::discriminant(&sib_res.kind),
            std::mem::discriminant(&fresh_res.kind)
        );
        assert_eq!(
            w.relaxation.trail.all_finite_bounds(),
            fresh_w.relaxation.trail.all_finite_bounds()
        );
    }

    #[test]
    fn closed_node_immediately_prunes_below_clauses_and_keeps_global_clauses() {
        use milp_core::space::validity;
        use milp_model::kernel::{structure, trail as kernel_trail};

        use crate::branch::trail;

        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let bundle = state::ProblemBundle::unreduced(prob).unwrap();
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mip = policy::MipPolicy::default();
        let mut w =
            worker::WorkerState::from_context(&ctx, mip, clock::WorkerId::MAIN, 1, 0).unwrap();
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let level0 = objective::LevelId::new(0);
        let global = structure::global_validity();
        let root_id = space_node::NodeId::new(0, 0);
        let nid = space_node::NodeId::new(0, 5);
        let lin = space_node::Lineage::root(root_id).child(nid);

        let g_id = clauses
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(x2, 0),
                    kernel_trail::Literal::lower(x3, 1),
                ],
                global,
                2,
                level0,
                None,
                &mut w.runtime.clock,
            )
            .unwrap();
        let _local_id = clauses
            .insert_with_lbd(
                &[
                    kernel_trail::Literal::upper(x0, 0),
                    kernel_trail::Literal::lower(x1, 1),
                ],
                validity::Validity::below(nid),
                2,
                level0,
                Some(&lin),
                &mut w.runtime.clock,
            )
            .unwrap();
        assert_eq!(clauses.local_multi_count(), 1);

        let mut node = store::StoredNode::new(
            nid,
            store::NodeTreeMeta {
                depth: 1,
                generation: 0,
                lineage: lin,
                parent: Some(root_id),
                last_branch_col: Some(x0),
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: number::Rational::zero(),
                parent_lp_obj: None,
            },
            vec![trail::PendingBoundDelta::new(
                x0,
                domain::Side::Lower,
                1,
                trail::BoxOrigin::Exact,
            )],
        );
        let spec = worker::NodeRunSpec {
            ctx: &ctx,
            global_fixings: &[],
            incumbent_bound: None,
            incumbent_rank: None,
            held_limits: &[],
            topology: worker::ExecutionTopology::SingleWorker,
            tree_cuts_enabled: policy::Switch::Off,
            metrics: None,
        };
        let mut tables = worker::NodeStepTables {
            clauses: Some(&mut clauses),
            cut_pool: None,
            cancel: None,
        };
        let res = worker::run_node_step(&spec, &mut node, &mut w, &mut tables).unwrap();
        assert!(matches!(res.kind, worker::NodeStepKind::Narrowed));
        assert_eq!(clauses.local_unit_count(), 0);
        assert_eq!(clauses.local_multi_count(), 0);
        assert!(!clauses.has_local_clauses());
        assert_eq!(clauses.clause_validity(g_id), Some(global));
    }
}
