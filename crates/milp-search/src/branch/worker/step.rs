//! Single branch-and-bound node step execution, propagation, LP solve, and outcome types.

use milp_core::problem::column;
use milp_core::{clock, domain, row_origin, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{conflict, cut, metrics};
use milp_model::lp_bridge::basis;
use milp_model::policy;

use super::{learning, path_cache};
use crate::branch::{self, close_reason, eval, reduced_costs, state, store, trail};

mod resolve;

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
    pub topology: super::ExecutionTopology,
    /// Whether in-tree cut rounds should execute on optimal fractional relaxations.
    pub tree_cuts_enabled: policy::Switch,
    /// Cumulative search metrics snapshot informing strong-branching reliability decisions.
    pub metrics: Option<&'a metrics::Metrics>,
    /// Optional hard outer stop ceiling derived from remaining global work (invisible to
    /// algorithmic planning budgets so strict prefix determinism holds).
    pub stop_sub_ticks: Option<u64>,
}

/// Mutable shared tables borrowed during a single [`run_node_step`] call.
#[non_exhaustive]
pub struct NodeStepTables<'a> {
    /// Local or epoch-synchronized conflict clause store.
    pub clauses: Option<&'a mut conflict::ConflictStore>,
    /// Local or synchronized cut pool.
    pub cut_pool: Option<&'a mut pool::CutPool>,
    /// Cooperative cancellation flag.
    pub cancel: Option<&'a clock::CancelToken>,
}

/// Checks whether `node_lb` is dominated by `spec.incumbent_bound`, preserving equal-bound
/// nodes whenever `spec.incumbent_rank` is present (so downstream rank components can improve).
pub(super) fn is_node_bound_dominated(
    spec: &NodeRunSpec<'_>,
    node_lb: Option<&number::Rational>,
) -> bool {
    learning::is_node_bound_dominated(spec, node_lb)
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

impl NodeStepKind {
    /// Why the node closed, or `None` while work on it remains; `lp_close` is what its latest
    /// relaxation proved by itself.
    fn close_reason(
        &self,
        lp_close: Option<close_reason::CloseReason>,
    ) -> Option<close_reason::CloseReason> {
        match self {
            Self::DomainCrossed | Self::Narrowed => Some(close_reason::CloseReason::Propagated),
            Self::ClosedInfeasible | Self::ClosedCutoff | Self::ClosedDominated => {
                Some(lp_close.unwrap_or(close_reason::CloseReason::Deduced))
            }
            Self::IntegralAccepted { children, .. } => children
                .is_empty()
                .then_some(close_reason::CloseReason::Integral),
            Self::IntegralRejected { .. } => Some(close_reason::CloseReason::Integral),
            Self::LazyReenqueue { .. } | Self::Branched { .. } | Self::Paused { .. } => None,
        }
    }
}

/// Complete return value of [`run_node_step`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NodeStepResult {
    /// Outcome classification and spawned children / incumbent.
    pub kind: NodeStepKind,
    /// Newly generated globally valid cuts from this step.
    pub emitted_cuts: Vec<cut::Cut>,
    /// Optimal LP primal iterate from this node when branching continued.
    pub last_primals: Option<Vec<f64>>,
}

#[derive(Default)]
pub(super) struct StepArtifacts {
    pub(super) emitted_cuts: Vec<cut::Cut>,
    pub(super) applied_cut_refs: Vec<row_origin::RowRef>,
    pub(super) last_primals: Option<Vec<f64>>,
    pub(super) pre_cut_basis: Option<basis::BasisState>,
    /// How the latest relaxation of the node closed it by itself, if it did.
    pub(super) lp_close: Option<close_reason::CloseReason>,
}

pub(super) enum OptimalDisposition {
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
    worker: &mut super::WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
    let mut incoming_global = std::mem::take(&mut worker.scratch.incoming_global);
    path_cache::fill_valid_global_fixings(spec, &mut incoming_global);
    let rewind_res =
        worker
            .active_path
            .rewind_to_lca(&mut worker.relaxation, spec, &incoming_global, node);
    if let Err(err) = rewind_res {
        worker.scratch.incoming_global = incoming_global;
        worker
            .policies
            .branch_selector
            .evict_node_probe_cache(node.tree.generation, node.id);
        return Err(err);
    }
    worker
        .relaxation
        .propagator
        .record_pending_work(&mut worker.runtime.clock);
    let dyn_mark = worker.relaxation.lp.dynamic_cut_mark();
    let res = run_node_step_inner(spec, &incoming_global, dyn_mark, node, worker, tables);
    worker.scratch.incoming_global = incoming_global;
    worker
        .policies
        .branch_selector
        .evict_node_probe_cache(node.tree.generation, node.id);

    finish_node_step_cleanup(worker, dyn_mark, res)
}

pub(super) fn finish_node_step_cleanup(
    worker: &mut super::WorkerState,
    dyn_mark: usize,
    res: Result<NodeStepResult, branch::BranchError>,
) -> Result<NodeStepResult, branch::BranchError> {
    let mut cleanup_err: Option<branch::BranchError> = None;
    if let Err(err) = worker
        .active_path
        .restore_active_tip(&mut worker.relaxation)
    {
        cleanup_err = Some(err);
    }
    worker
        .relaxation
        .propagator
        .record_pending_work(&mut worker.runtime.clock);
    let cuts_before_deactivate = worker.relaxation.lp.dynamic_cut_mark();
    if cuts_before_deactivate > dyn_mark {
        if let Err(err) = worker.relaxation.lp.deactivate_dynamic_cuts_since(dyn_mark)
            && cleanup_err.is_none()
        {
            cleanup_err = Some(branch::BranchError::Session(err));
        }
        if worker.relaxation.lp.dynamic_cut_mark() < cuts_before_deactivate {
            worker.on_lp_rebuilt();
        }
    }

    let step_res = res?;
    if let Some(err) = cleanup_err {
        return Err(err);
    }

    Ok(step_res)
}

pub(super) fn run_node_step_inner(
    spec: &NodeRunSpec<'_>,
    incoming_global: &[(column::Id, domain::Side, i64)],
    dyn_mark: usize,
    node: &mut store::StoredNode,
    worker: &mut super::WorkerState,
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
            worker
                .pending
                .closes
                .nodes
                .record(close_reason::CloseReason::Propagated);
            let kind = if node.tree.depth == 0 {
                NodeStepKind::DomainCrossed
            } else {
                NodeStepKind::Narrowed
            };
            return Ok(NodeStepResult {
                kind,
                emitted_cuts: Vec::new(),
                last_primals: None,
            });
        }
        worker.active_path.lp_trail_synced_len = trail_len;
    }

    let step_start_sub = worker.runtime.clock.spent_sub_ticks();
    let trail_len_before_prop = worker.relaxation.trail.kernel().len();
    let prop_stop =
        learning::node_stop_remaining(step_start_sub, spec.stop_sub_ticks, &worker.runtime.clock);
    if prop_stop == Some(0) {
        return Ok(NodeStepResult {
            kind: learning::build_paused_step_kind(node, worker, node.bound.lower.as_ref(), None),
            emitted_cuts: Vec::new(),
            last_primals: None,
        });
    }
    let propagated_ok = learning::propagate_node_with_stop(
        spec,
        node,
        worker,
        tables.clauses.as_deref_mut(),
        prop_stop,
    )?;
    if !propagated_ok {
        worker.pending.metrics.nodes_processed =
            worker.pending.metrics.nodes_processed.saturating_add(1);
        if let Some(clauses) = tables.clauses.as_deref_mut() {
            clauses.prune_closed_node(node.id);
        }
        worker
            .pending
            .closes
            .nodes
            .record(close_reason::CloseReason::Propagated);
        let kind = if node.tree.depth == 0 {
            NodeStepKind::DomainCrossed
        } else {
            NodeStepKind::Narrowed
        };
        return Ok(NodeStepResult {
            kind,
            emitted_cuts: Vec::new(),
            last_primals: None,
        });
    }
    let inferred = learning::record_trail_inference_bumps(
        &worker.relaxation.trail,
        trail_len_before_prop,
        &mut worker.policies.inference_scores,
        &mut worker.policies.inference_max,
        &mut worker.pending.pseudocosts,
        &mut worker.policies.branch_selector,
    );
    learning::record_branch_inferences(node, worker, inferred);
    worker.active_path.lp_trail_synced_len = worker.relaxation.trail.kernel().len();

    // `prop_mark` checkpoints consistent boxes, activities, undo log, and synced history;
    // `restore_active_tip`/`rewind_to_lca` clears undrained queues deterministically via `rollback_to`.
    let mut cached_checkpoint =
        (worker.relaxation.lp.dynamic_cut_mark() == dyn_mark).then(|| path_cache::PathCheckpoint {
            deltas_len: node.payload.deltas.len(),
            trail_mark: worker.relaxation.trail.mark(),
            prop_mark: worker.relaxation.propagator.mark(),
            lp_mark: worker.relaxation.lp.mark(),
            lp_trail_synced_len: worker.relaxation.trail.kernel().len(),
        });

    if let Some(snap) = &node.payload.basis {
        let _ = crate::load_basis_or_cold(&mut worker.relaxation.lp, snap)?;
    }

    let lp_cutoff = spec.incumbent_bound.and_then(|inc| {
        if spec.incumbent_rank.is_none() {
            spec.ctx
                .objective
                .safe_lp_cutoff(&spec.ctx.problems.problem, inc)
        } else {
            spec.ctx.objective.safe_lp_cutoff_without_ties(inc)
        }
    });
    let mut artifacts = StepArtifacts::default();
    let kind = resolve::run_resolve_loop(
        spec,
        node,
        worker,
        tables,
        resolve::ResolveLoopCtx {
            dyn_mark,
            step_start_sub,
            lp_cutoff,
        },
        &mut cached_checkpoint,
        &mut artifacts,
    )?;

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
    if let Some(reason) = kind.close_reason(artifacts.lp_close) {
        worker.pending.closes.nodes.record(reason);
    }

    Ok(NodeStepResult {
        kind,
        emitted_cuts: artifacts.emitted_cuts,
        last_primals: artifacts.last_primals,
    })
}
