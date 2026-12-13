//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{column, objective};
use milp_core::space::{self, node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::number;
use milp_simplex::session as simplex_session;

use crate::branch::{
    self, eval, explain, learn, probe, pseudocost, reduced_costs, select, spawn, state, store,
    trail,
};
use crate::cuts::{cut, pool, scheduler};
use crate::kernel::{conflict, metrics, model, propagation, structure, trail as kernel_trail};
use crate::lp_bridge::{basis, direct, session};
use crate::policy;
use crate::symmetry::propagate as sym_prop;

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

    let mut cached_checkpoint = (!worker.relaxation.propagator.has_pending_work()
        && worker.relaxation.lp.dynamic_cut_mark() == dyn_mark)
        .then(|| PathCheckpoint {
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
                        if !worker.relaxation.propagator.has_pending_work()
                            && worker.relaxation.lp.dynamic_cut_mark() == dyn_mark
                        {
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
                        if !worker.relaxation.propagator.has_pending_work()
                            && worker.relaxation.lp.dynamic_cut_mark() == dyn_mark
                        {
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
    let (objective_approx, node_lb, own_lower_proven, primals, lp_cutoff) = view;
    worker.sync_pending_conflicts_to_steering();
    // Candidate collection sweeps every problem column (integrality, trail bounds, LP value).
    worker.runtime.clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(spec.ctx.problems.problem.columns().len()).unwrap_or(u64::MAX),
    );
    let mut cands = eval::collect_fractional_candidates_dense(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        primals,
        &worker.policies.conflict_scores,
        worker.policies.conflict_max,
        &[],
    );
    populate_inference_gains(
        &mut cands,
        &spec.ctx.problems.kernel_model,
        &spec.ctx.problems.structure,
        &worker.policies.inference_scores,
        worker.policies.inference_max,
        &mut worker.runtime.clock,
    );

    if cands.is_empty() {
        let int_req = eval::IntegralNodeRequest {
            ctx: spec.ctx,
            node,
            lp_policy: worker.policies.mip.lp_bridge,
            incumbent_bound: spec.incumbent_bound,
            incumbent_rank: spec.incumbent_rank,
            held_limits: spec.held_limits,
            node_lower: node_lb.as_ref(),
            own_lower_proven,
            objective_approx,
            cancel: tables.cancel,
        };
        let disp = eval::evaluate_integral_node(
            int_req,
            primals,
            &worker.relaxation.trail,
            &mut worker.relaxation.lp,
            tables.cut_pool.as_deref_mut(),
            &mut worker.runtime.node_allocator,
            &mut worker.runtime.clock,
        )?;
        let step_kind = match disp {
            eval::IntegralNodeDisposition::Accepted {
                incumbent,
                children,
                closure_proof,
            } => NodeStepKind::IntegralAccepted {
                incumbent,
                children,
                closure_proof,
            },
            eval::IntegralNodeDisposition::LazyReenqueue {
                child,
                applied_cut_refs,
                emitted_cuts,
            } => {
                artifacts.applied_cut_refs.extend(applied_cut_refs);
                artifacts.emitted_cuts.extend(emitted_cuts);
                NodeStepKind::LazyReenqueue { child: *child }
            }
            eval::IntegralNodeDisposition::Rejected => {
                if let Some((step, children)) = eval::fallback_branch_rejected_integral(
                    int_req,
                    primals,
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
                }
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
                    eval::fallback_branch_rejected_integral(
                        int_req,
                        primals,
                        &worker.relaxation.trail,
                        &mut worker.relaxation.lp,
                        &mut worker.runtime.node_allocator,
                        &mut worker.runtime.clock,
                    )
                };
                match split {
                    Some((step, children)) => NodeStepKind::Branched { step, children },
                    None => build_paused_step_kind(node, worker, node_lb.as_ref(), resume_basis),
                }
            }
            eval::IntegralNodeDisposition::CutoffRejected { closure_proof } => {
                NodeStepKind::IntegralRejected { closure_proof }
            }
        };

        return Ok(OptimalDisposition::Finished(Box::new(step_kind)));
    }

    let br_before = worker.runtime.clock.spent_sub_ticks();
    let combined_metrics = branch_metrics(spec.metrics, &worker.pending.metrics);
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
    };
    let active_workers = match spec.topology {
        ExecutionTopology::SingleWorker => 1,
        ExecutionTopology::Parallel => usize::from(worker.policies.mip.execution.workers.get()),
    };
    worker
        .policies
        .branch_selector
        .set_active_workers(active_workers);
    let sel_out = match worker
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
        ) {
        Ok(outcome) => outcome,
        Err(branch::BranchError::Stopped { .. }) => {
            worker.pending.metrics.record_phase_elapsed(
                metrics::Phase::StrongBranching,
                br_before,
                &worker.runtime.clock,
            );
            return Ok(OptimalDisposition::Finished(Box::new(
                build_paused_step_kind(node, worker, node_lb.as_ref(), None),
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
                None => worker.relaxation.lp.capture_basis(policy::Switch::On),
            };
            let cand_ref = cands.iter().find(|c| c.col == step.selected_col);
            let branch_lp_value = cand_ref
                .map(|c| c.lp_value)
                .or_else(|| primals.get(step.selected_col.slot()).copied())
                .filter(|v| v.is_finite());
            let plunge_dir = plunge_direction(
                &worker.policies.branch_selector,
                cand_ref,
                step.selected_col,
                spec.incumbent_bound,
            );
            let [mut first, mut second] = spawn::spawn_branch_children(
                node,
                &step,
                spawn::SpawnContext {
                    candidate: cand_ref,
                    parent_lower: node_lb.as_ref(),
                    parent_lp_obj: Some(objective_approx),
                    pseudocosts: Some(worker.policies.branch_selector.table()),
                    steering: Some(worker.policies.branch_selector.steering()),
                    plunge_dir,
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
    let pause_basis = worker.relaxation.lp.capture_basis(policy::Switch::On);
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
            | kernel_trail::TrailReason::Clause { .. } => {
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
    use milp_exact::number;

    use crate::branch::{state, store, worker};
    use crate::cuts::pool;
    use crate::kernel::conflict;
    use crate::policy;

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
            .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
            .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
            .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
                .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
                .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
                .get(crate::kernel::metrics::Phase::PropagationConflict.index())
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
                let mut m = crate::kernel::metrics::Metrics::new();
                m.record_phase(
                    crate::kernel::metrics::Phase::StrongBranching,
                    clock::DetClock::work_units_to_sub_ticks(wu),
                );
                m
            });
            let mut pending = crate::kernel::metrics::MetricsDelta::default();
            pending.add_phase_sub_ticks(
                crate::kernel::metrics::Phase::StrongBranching,
                clock::DetClock::work_units_to_sub_ticks(16_384),
            );
            let combined = super::branch_metrics(synced.as_ref(), &pending);
            assert_eq!(
                combined.phase_sub_ticks(crate::kernel::metrics::Phase::StrongBranching),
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
        let sym_det = crate::symmetry::detect_symmetries(
            &prob,
            mip.symmetry,
            crate::symmetry::graph::DetectionContext::default(),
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
}
