//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::problem::{column, objective};
use milp_core::space::{self, node as space_node, validity};
use milp_core::{clock, domain, row_origin};
use milp_exact::number;

use crate::branch::{
    self, eval, explain, learn, pseudocost, reduced_costs, select, spawn, state, store, trail,
};
use crate::cuts::{cut, pool, scheduler};
use crate::kernel::{conflict, metrics, model, propagation, structure, trail as kernel_trail};
use crate::lp_bridge::{direct, session};
use crate::policy;
use crate::symmetry::propagate as sym_prop;

const MAX_FORCED_RESOLVE_PASSES: usize = 4;
const MAX_SPAWNED_LP_CACHE: usize = 16_384;
const INFER_DYNAMIC_BUMP_PPM: u64 = 25_000;
const INFER_STRUCT_LINK_PPM: u64 = 10_000;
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
    /// Worker-local conflict activity scores updated from resolved 1-UIP bumps.
    pub conflict_scores: BTreeMap<milp_core::problem::column::Id, f64>,
    /// Worker-local propagation/implication inference counts per column.
    pub inference_scores: BTreeMap<milp_core::problem::column::Id, u64>,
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
    spawned_lp_values: SpawnedLpCache,
}

#[derive(Clone, Debug, Default)]
struct SpawnedLpCache {
    entries: BTreeMap<space_node::NodeId, (column::Id, f64)>,
    order: VecDeque<space_node::NodeId>,
}

impl SpawnedLpCache {
    fn record(&mut self, node_id: space_node::NodeId, col: column::Id, lp_value: f64) {
        if let Some(slot) = self.entries.get_mut(&node_id) {
            *slot = (col, lp_value);
            return;
        }
        while self.entries.len() >= MAX_SPAWNED_LP_CACHE {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            self.entries.remove(&oldest);
        }
        self.entries.insert(node_id, (col, lp_value));
        self.order.push_back(node_id);
    }

    fn take(&mut self, node_id: space_node::NodeId, expected_col: column::Id) -> Option<f64> {
        let (col, val) = self.entries.remove(&node_id)?;

        (col == expected_col && val.is_finite()).then_some(val)
    }
}

#[derive(Clone, Copy, Debug)]
struct ActivePathFrame {
    deltas_len: usize,
    node_id: space_node::NodeId,
    trail_mark: trail::BranchTrailMark,
    prop_mark: usize,
    prop_synced_len: usize,
}

#[derive(Clone, Debug)]
struct ActivePathCache {
    model: Arc<model::Model>,
    root_trail_mark: trail::BranchTrailMark,
    active_level: Option<objective::LevelId>,
    global_fixings: Vec<(column::Id, domain::Side, i64)>,
    deltas: Vec<(column::Id, domain::Side, i64, trail::BoxOrigin)>,
    frames: Vec<ActivePathFrame>,
}

impl ActivePathCache {
    fn new(model: Arc<model::Model>, root_trail_mark: trail::BranchTrailMark) -> Self {
        Self {
            model,
            root_trail_mark,
            active_level: None,
            global_fixings: Vec::new(),
            deltas: Vec::new(),
            frames: Vec::new(),
        }
    }

    fn rewind_to_lca(
        &mut self,
        trail: &mut trail::BranchTrail,
        propagator: &mut propagation::Propagation,
        spec: &NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
    ) {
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
                trail.rollback_to(self.root_trail_mark);
                propagator.rollback_to_checkpoint(0, 0);
                self.frames.clear();
            }
            self.deltas.clear();
            self.global_fixings.clear();
            self.active_level = None;
            self.model = Arc::clone(&spec.ctx.problems.kernel_model);
        } else if keep_len < self.frames.len()
            && let Some(lca) = self.frames.get(keep_len.saturating_sub(1)).copied()
        {
            trail.rollback_to(lca.trail_mark);
            propagator.rollback_to_checkpoint(lca.prop_mark, lca.prop_synced_len);
            self.frames.truncate(keep_len);
            self.deltas.truncate(lca.deltas_len);
        }
    }

    fn restore_active_tip(
        &self,
        trail: &mut trail::BranchTrail,
        propagator: &mut propagation::Propagation,
    ) {
        match self.frames.last().copied() {
            Some(top) => {
                trail.rollback_to(top.trail_mark);
                propagator.rollback_to_checkpoint(top.prop_mark, top.prop_synced_len);
            }
            None => {
                trail.rollback_to(self.root_trail_mark);
                propagator.rollback_to_checkpoint(0, 0);
            }
        }
    }

    fn push_frame(
        &mut self,
        spec: &NodeRunSpec<'_>,
        incoming_global: &[(column::Id, domain::Side, i64)],
        node: &store::StoredNode,
        checkpoint: (usize, trail::BranchTrailMark, usize, usize),
    ) {
        let (deltas_len, trail_mark, prop_mark, prop_synced_len) = checkpoint;
        if self
            .frames
            .last()
            .is_some_and(|top| top.node_id == node.id && top.deltas_len == deltas_len)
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
        if let Some(suffix) = node.payload.deltas.get(self.deltas.len()..deltas_len) {
            for d in suffix {
                self.deltas.push((d.column, d.side, d.value, d.origin));
            }
        }
        self.frames.push(ActivePathFrame {
            deltas_len,
            node_id: node.id,
            trail_mark,
            prop_mark,
            prop_synced_len,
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
        let mut lp = session::LpSession::from_lowered(lowered, mip.lp_bridge);
        lp.activate_objective(ctx.objective.active_slot)
            .map_err(branch::BranchError::Session)?;

        let trail =
            trail::BranchTrail::from_model(&ctx.problems.kernel_model, ctx.objective.base_validity);
        let root_trail_mark = trail.mark();
        let mut propagator =
            propagation::Propagation::new_idle(Arc::clone(&ctx.problems.kernel_model));
        propagator.sync_root_boxes_idle(trail.kernel());

        Ok(Self {
            runtime: WorkerRuntime {
                worker_id,
                clock: clock::DetClock::new(worker_id, mip.execution.family_weights()),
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
                branch_selector: select::ReliabilitySelector::new(seed),
                conflict_scores: BTreeMap::new(),
                inference_scores: BTreeMap::new(),
            },
            pending: PendingWorkerOutput::default(),
            active_path: ActivePathCache::new(
                Arc::clone(&ctx.problems.kernel_model),
                root_trail_mark,
            ),
            spawned_lp_values: SpawnedLpCache::default(),
        })
    }

    /// Drains all epoch-buffered deltas (including `pending.learned_clauses`) cleanly for barrier
    /// synchronization while resetting internal accumulators.
    #[must_use]
    pub fn flush_epoch_output(&mut self) -> WorkerEpochDelta {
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
    },
    /// Integral node failed verification, held-level, or lazy checks with no viable re-enqueue cuts.
    IntegralRejected,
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
    worker.active_path.rewind_to_lca(
        &mut worker.relaxation.trail,
        &mut worker.relaxation.propagator,
        spec,
        &incoming_global,
        node,
    );
    let lp_mark = worker.relaxation.lp.mark();
    let dyn_mark = worker.relaxation.lp.dynamic_cut_mark();
    let res = run_node_step_inner(spec, &incoming_global, node, worker, tables);

    worker.active_path.restore_active_tip(
        &mut worker.relaxation.trail,
        &mut worker.relaxation.propagator,
    );
    if let Err(err) = worker.relaxation.lp.undo(lp_mark) {
        return Err(branch::BranchError::Session(err));
    }
    if let Err(err) = worker.relaxation.lp.deactivate_dynamic_cuts_since(dyn_mark) {
        return Err(branch::BranchError::Session(err));
    }

    res
}

fn run_node_step_inner(
    spec: &NodeRunSpec<'_>,
    incoming_global: &[(column::Id, domain::Side, i64)],
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
    if !worker.relaxation.trail.kernel().is_empty() {
        let mut replayed_tightenings = 0_u64;
        if !trail::sync_trail_entries_to_lp(
            &worker.relaxation.trail,
            0,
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
    record_trail_inference_bumps(
        &worker.relaxation.trail,
        trail_len_before_prop,
        &mut worker.policies.inference_scores,
        &mut worker.pending.pseudocosts,
    );

    let mut cached_checkpoint = (!worker.relaxation.propagator.has_pending_work()).then(|| {
        (
            node.payload.deltas.len(),
            worker.relaxation.trail.mark(),
            worker.relaxation.propagator.mark(),
            worker.relaxation.propagator.synced_trail_len(),
        )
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
    let mut kind = NodeStepKind::ClosedInfeasible;

    for pass in 0..MAX_FORCED_RESOLVE_PASSES {
        let mut lp_outcome = eval::solve_relaxation_with_optional_cuts(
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
            &mut worker.runtime.clock,
        )?;
        let _ = &mut lp_outcome;

        match lp_outcome {
            session::LpOutcome::Infeasible { .. } => {
                if let Some(clauses) = tables.clauses.as_deref_mut() {
                    learn::ConflictAnalyzer::record_infeasible_trail(
                        (spec.ctx, node, worker.policies.mip),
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
                kind = NodeStepKind::ClosedInfeasible;
                break;
            }
            session::LpOutcome::Cutoff { .. } => {
                kind = NodeStepKind::ClosedCutoff;
                break;
            }
            ref unsolved @ session::LpOutcome::Unsolved { .. } => {
                node.bound.lower =
                    state::merge_unsolved_lower(spec.ctx, node.bound.lower.as_ref(), unsolved);
                kind = match spawn::resolve_unsolved_continuation(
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
                break;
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
                let node_lb = safe_bound
                    .map(|sb| spec.ctx.objective.bound_from_safe(sb.value()))
                    .max(node.bound.lower.clone());
                if eval::is_bound_dominated(
                    &spec.ctx.problems.problem,
                    spec.ctx.objective.position,
                    node_lb.as_ref(),
                    spec.incumbent_bound,
                ) {
                    kind = NodeStepKind::ClosedDominated;
                    break;
                }
                match handle_optimal_node(
                    spec,
                    node,
                    worker,
                    tables,
                    (objective_approx, node_lb, &primal, lp_cutoff),
                    pass,
                    &mut artifacts,
                )? {
                    OptimalDisposition::Finished(finished) => {
                        if matches!(finished.as_ref(), NodeStepKind::Branched { .. }) {
                            artifacts.last_primals = Some(primal);
                        }
                        kind = *finished;
                        break;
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
                            kind = NodeStepKind::ClosedInfeasible;
                            break;
                        }
                        record_trail_inference_bumps(
                            &worker.relaxation.trail,
                            trail_len_before,
                            &mut worker.policies.inference_scores,
                            &mut worker.pending.pseudocosts,
                        );
                        cached_checkpoint = (!worker.relaxation.propagator.has_pending_work())
                            .then(|| {
                                (
                                    node.payload.deltas.len(),
                                    worker.relaxation.trail.mark(),
                                    worker.relaxation.propagator.mark(),
                                    worker.relaxation.propagator.synced_trail_len(),
                                )
                            });
                    }
                }
            }
        }
    }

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
    explain::PropagateNodeState {
        ctx: spec.ctx,
        node,
        global_fixings: spec.global_fixings,
        mip,
        trail: &mut relaxation.trail,
        lp: &mut relaxation.lp,
        propagator: &mut relaxation.propagator,
        sym_prop: relaxation.sym_prop.as_mut(),
        clauses,
        metrics: &mut pending.metrics,
        pseudocosts: &mut pending.pseudocosts,
        learned_clauses: &mut pending.learned_clauses,
    }
}

fn handle_optimal_node(
    spec: &NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
    view: (f64, Option<number::Rational>, &[f64], Option<i64>),
    resolve_pass: usize,
    artifacts: &mut StepArtifacts,
) -> Result<OptimalDisposition, branch::BranchError> {
    let (objective_approx, node_lb, primals, lp_cutoff) = view;
    let new_bumps = worker
        .pending
        .pseudocosts
        .conflict_bumps
        .get(worker.pending.conflict_bumps_synced..)
        .unwrap_or(&[]);
    for &(col, bump) in new_bumps {
        *worker.policies.conflict_scores.entry(col).or_insert(0.0) += bump;
    }
    worker.pending.conflict_bumps_synced = worker.pending.pseudocosts.conflict_bumps.len();
    let inference_gains = build_inference_gains(
        &spec.ctx.problems.problem,
        &spec.ctx.problems.kernel_model,
        &spec.ctx.problems.structure,
        &worker.relaxation.trail,
        primals,
        &worker.policies.inference_scores,
    );
    let cands = eval::collect_fractional_candidates(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        primals,
        &worker.policies.conflict_scores,
        &inference_gains,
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
            } => NodeStepKind::IntegralAccepted {
                incumbent,
                children,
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
                    NodeStepKind::IntegralRejected
                }
            }
            eval::IntegralNodeDisposition::Paused { cancelled } => {
                if !cancelled
                    && let Some((step, children)) = eval::fallback_branch_rejected_integral(
                        int_req,
                        primals,
                        &worker.relaxation.trail,
                        &mut worker.relaxation.lp,
                        &mut worker.runtime.node_allocator,
                        &mut worker.runtime.clock,
                    )
                {
                    NodeStepKind::Branched { step, children }
                } else {
                    build_paused_step_kind(node, worker, node_lb.as_ref())
                }
            }
            eval::IntegralNodeDisposition::CutoffRejected => NodeStepKind::IntegralRejected,
        };

        return Ok(OptimalDisposition::Finished(Box::new(step_kind)));
    }

    let br_before = worker.runtime.clock.spent_sub_ticks();
    let mut combined_metrics = spec.metrics.cloned().unwrap_or_default();
    combined_metrics.merge_delta(&worker.pending.metrics);
    let sel_out = match worker.policies.branch_selector.select_with_lp(
        branch::BranchInput {
            node_id: node.id,
            depth: node.tree.depth,
            policy: &worker.policies.mip.branch,
            candidates: &cands,
            metrics: &combined_metrics,
        },
        select::LpSelectContext::new(objective_approx, lp_cutoff, spec.ctx.objective.offset)
            .with_resolve_pass(resolve_pass),
        &mut worker.relaxation.lp,
        &mut worker.relaxation.trail,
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
                build_paused_step_kind(node, worker, node_lb.as_ref()),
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
                let score = worker.policies.inference_scores.entry(f.col).or_insert(0);
                *score = score.saturating_add(1);
                worker.pending.pseudocosts.inference_bumps.push((f.col, 1));
            }
            worker.pending.metrics.tightenings = worker
                .pending
                .metrics
                .tightenings
                .saturating_add(u64::try_from(fixings.len()).unwrap_or(0));
            Ok(OptimalDisposition::ResolveAgain)
        }
        select::LpSelectOutcome::Branch(step) => {
            let parent_basis = worker.relaxation.lp.capture_basis(policy::Switch::On);
            let cand_ref = cands.iter().find(|c| c.col == step.selected_col);
            let branch_lp_value = cand_ref.map_or(0.5, |c| c.lp_value);
            let plunge_dir =
                spawn::choose_plunge_direction(cand_ref, worker.policies.branch_selector.table());
            let [first, second] = spawn::spawn_branch_children(
                node,
                &step,
                spawn::SpawnContext {
                    candidate: cand_ref,
                    parent_lower: node_lb.as_ref(),
                    parent_lp_obj: Some(objective_approx),
                    plunge_dir,
                },
                Some(&parent_basis),
                &mut worker.runtime.node_allocator,
                &mut worker.runtime.clock,
            );
            worker
                .spawned_lp_values
                .record(first.id, step.selected_col, branch_lp_value);
            worker
                .spawned_lp_values
                .record(second.id, step.selected_col, branch_lp_value);
            Ok(OptimalDisposition::Finished(Box::new(
                NodeStepKind::Branched {
                    step,
                    children: vec![first, second],
                },
            )))
        }
    }
}

fn build_paused_step_kind(
    node: &store::StoredNode,
    worker: &WorkerState,
    node_lb: Option<&number::Rational>,
) -> NodeStepKind {
    let pause_basis = worker.relaxation.lp.capture_basis(policy::Switch::On);
    let mut updated = node.clone().with_basis(Some(pause_basis));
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
    let lp_value = worker
        .spawned_lp_values
        .take(node.id, branch_col)
        .unwrap_or(0.5);
    let unit_gain_ppm = pseudocost::compute_unit_gain_ppm(lp_value, parent_obj, child_obj, dir);
    let scoring = worker.policies.mip.branch.scoring;
    worker
        .policies
        .branch_selector
        .table_mut()
        .record_observation(branch_col, dir, unit_gain_ppm, 0, scoring);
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

fn record_trail_inference_bumps(
    branch_trail: &trail::BranchTrail,
    start_entry_idx: usize,
    inference_scores: &mut BTreeMap<column::Id, u64>,
    pending: &mut pseudocost::PendingPseudocostUpdates,
) {
    let Some(entries) = branch_trail.kernel().entries().get(start_entry_idx..) else {
        return;
    };
    for entry in entries {
        match entry.reason {
            kernel_trail::TrailReason::Implication { trigger } => {
                let trig_score = inference_scores.entry(trigger).or_insert(0);
                *trig_score = trig_score.saturating_add(1);
                pending.inference_bumps.push((trigger, 1));
                let col_score = inference_scores.entry(entry.column).or_insert(0);
                *col_score = col_score.saturating_add(1);
                pending.inference_bumps.push((entry.column, 1));
            }
            kernel_trail::TrailReason::Constraint { .. }
            | kernel_trail::TrailReason::Clause { .. } => {
                let col_score = inference_scores.entry(entry.column).or_insert(0);
                *col_score = col_score.saturating_add(1);
                pending.inference_bumps.push((entry.column, 1));
            }
            kernel_trail::TrailReason::Root
            | kernel_trail::TrailReason::Decision
            | kernel_trail::TrailReason::ObjectiveCutoff { .. } => {}
        }
    }
}

fn build_inference_gains(
    prob: &milp_core::problem::Problem,
    km: &model::Model,
    st: &structure::Structure,
    branch_trail: &trail::BranchTrail,
    primals: &[f64],
    inference_scores: &BTreeMap<column::Id, u64>,
) -> BTreeMap<column::Id, u64> {
    let mut gains = BTreeMap::new();
    for (col_id, col_def) in prob.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(bounds) = branch_trail.bounds(col_id) else {
            continue;
        };
        if bounds.is_fixed() {
            continue;
        }
        let Some(&lp_val) = primals.get(col_id.slot()) else {
            continue;
        };
        if !lp_val.is_finite() {
            continue;
        }
        let frac = (lp_val - lp_val.round()).abs();
        if frac <= branch::INTEGRALITY_EPS {
            continue;
        }
        let dyn_count = inference_scores.get(&col_id).copied().unwrap_or(0);
        let dyn_ppm = dyn_count
            .saturating_mul(INFER_DYNAMIC_BUMP_PPM)
            .min(INFER_DYNAMIC_CAP_PPM);
        let struct_links = st
            .implications
            .edges_of(col_id)
            .len()
            .saturating_add(st.cliques.cliques_of(col_id).len())
            .saturating_add(km.literal_indicator_slots(col_id).len());
        let struct_ppm = u64::try_from(struct_links)
            .unwrap_or(u64::MAX)
            .saturating_mul(INFER_STRUCT_LINK_PPM)
            .min(INFER_STRUCT_CAP_PPM);
        let total = dyn_ppm.saturating_add(struct_ppm).min(INFER_TOTAL_CAP_PPM);
        if total > 0 {
            gains.insert(col_id, total);
        }
    }

    gains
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
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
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
        // Saturate intra-epoch StrongBranching work inside worker.pending.metrics while spec.metrics
        // is None: at depth >= 2, live pending SB must throttle strong branching to 0 probes.
        w.pending.metrics.add_phase_sub_ticks(
            crate::kernel::metrics::Phase::StrongBranching,
            clock::DetClock::work_units_to_sub_ticks(16_384),
        );
        let mut clauses = conflict::ConflictStore::from_policy(&mip.kernel);
        let mut cpool = pool::CutPool::with_capacity(64);
        let nid = space_node::NodeId::new(0, 5);
        let mut node = store::StoredNode::new(
            nid,
            store::NodeTreeMeta {
                depth: 2,
                generation: 0,
                lineage: space_node::Lineage::root(nid),
                parent: None,
                last_branch_col: None,
            },
            store::NodeBoundMeta {
                lower: None,
                estimate: number::Rational::zero(),
                parent_lp_obj: None,
            },
            Vec::new(),
        );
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
        let mut artifacts = super::StepArtifacts::default();
        let sb_before = w
            .pending
            .metrics
            .phase_sub_ticks
            .get(crate::kernel::metrics::Phase::StrongBranching.index())
            .copied()
            .unwrap_or(0);
        let disp = super::handle_optimal_node(
            &spec,
            &mut node,
            &mut w,
            &mut tables,
            (
                1.5,
                Some(number::Rational::from(1_i128)),
                &[0.5, 0.5, 0.5, 0.0],
                None,
            ),
            0,
            &mut artifacts,
        )
        .unwrap();
        assert!(matches!(disp, super::OptimalDisposition::Finished(_)));
        let sb_after = w
            .pending
            .metrics
            .phase_sub_ticks
            .get(crate::kernel::metrics::Phase::StrongBranching.index())
            .copied()
            .unwrap_or(0);
        // Zero probes executed (only negligible pseudocost scoring ticks).
        assert!(
            sb_after.saturating_sub(sb_before) < clock::DetClock::work_units_to_sub_ticks(64),
            "expected SB throttled by pending metrics, spent {}",
            sb_after.saturating_sub(sb_before)
        );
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

        // Inference gains must populate from clique/implication structure + dynamic trail bumps.
        w.policies.inference_scores.insert(x0, 2);
        let gains = super::build_inference_gains(
            &ctx.problems.problem,
            &ctx.problems.kernel_model,
            &ctx.problems.structure,
            &w.relaxation.trail,
            &[0.5, 0.5, 0.5],
            &w.policies.inference_scores,
        );
        assert!(gains.get(&x0).copied().unwrap_or(0) >= 50_000);
    }
}
