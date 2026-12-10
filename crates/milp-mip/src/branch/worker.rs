//! Per-worker node execution state and the unified [`run_node_step`] pipeline combining
//! domain tightening, activity/symmetry/clause propagation, 1-UIP learning into
//! [`PendingWorkerOutput::learned_clauses`], LP relaxation, separation, candidate evaluation,
//! and child node branching.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::space;
use milp_core::{clock, row_origin};
use milp_exact::number;

use crate::branch::{
    self, eval, explain, learn, pseudocost, reduced_costs, select, spawn, state, store, trail,
};
use crate::cuts::{cut, pool, scheduler};
use crate::kernel::{conflict, metrics, propagation};
use crate::lp_bridge::session;
use crate::policy;
use crate::symmetry::propagate as sym_prop;

const MAX_FORCED_RESOLVE_PASSES: usize = 4;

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
        let mut lp =
            session::LpSession::from_kernel_model(&ctx.problems.kernel_model, mip.lp_bridge)
                .map_err(branch::BranchError::Session)?;
        lp.activate_objective(ctx.objective.active_slot)
            .map_err(branch::BranchError::Session)?;

        let trail =
            trail::BranchTrail::from_model(&ctx.problems.kernel_model, ctx.objective.base_validity);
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
            },
            pending: PendingWorkerOutput::default(),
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
/// `fathom` / `evaluate` / `branch`) while strictly preserving trail and LP marks on every exit.
pub fn run_node_step(
    spec: &NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
    let tr_mark = worker.relaxation.trail.mark();
    let prop_mark = worker.relaxation.propagator.mark();
    let lp_mark = worker.relaxation.lp.mark();
    let dyn_mark = worker.relaxation.lp.dynamic_cut_mark();
    let res = run_node_step_inner(spec, node, worker, tables);

    worker.relaxation.trail.rollback_to(tr_mark);
    worker
        .relaxation
        .propagator
        .rollback_to(prop_mark, worker.relaxation.trail.kernel());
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
    node: &mut store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
) -> Result<NodeStepResult, branch::BranchError> {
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

    if let Some(snap) = &node.payload.basis {
        let _ = worker.relaxation.lp.load_basis(snap);
    }

    let lp_cutoff = spec.incumbent_bound.and_then(|inc| {
        spec.ctx
            .objective
            .safe_lp_cutoff(&spec.ctx.problems.problem, inc)
    });
    let mut artifacts = StepArtifacts::default();
    let mut kind = NodeStepKind::ClosedInfeasible;

    for _pass in 0..MAX_FORCED_RESOLVE_PASSES {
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
                    }
                }
            }
        }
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
    node: &store::StoredNode,
    worker: &mut WorkerState,
    tables: &mut NodeStepTables<'_>,
    view: (f64, Option<number::Rational>, &[f64], Option<i64>),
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
    let inference_gains = BTreeMap::new();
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
    let default_metrics;
    let metrics_snapshot = match spec.metrics {
        Some(m) => m,
        None => {
            default_metrics = metrics::Metrics::new();
            &default_metrics
        }
    };
    let sel_out = match worker.policies.branch_selector.select_with_lp(
        branch::BranchInput {
            node_id: node.id,
            depth: node.tree.depth,
            policy: &worker.policies.mip.branch,
            candidates: &cands,
            metrics: metrics_snapshot,
        },
        select::LpSelectContext {
            parent_obj: objective_approx,
            cutoff: lp_cutoff,
            obj_offset: spec.ctx.objective.offset,
        },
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
        let root = store::StoredNode::root(root_id, 0);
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
            &root,
            &mut w,
            &mut tables,
            (
                1.5,
                Some(number::Rational::from(1_i128)),
                &[0.5, 0.5, 0.5, 0.0],
                None,
            ),
            &mut artifacts,
        )
        .expect("cancelled strong branching pauses cleanly instead of erroring");
        assert!(matches!(
            disp,
            super::OptimalDisposition::Finished(kind)
                if matches!(*kind, worker::NodeStepKind::Paused { .. })
        ));
    }
}
