//! Single branch-and-bound node step execution, propagation, LP solve, and outcome types.

use milp_core::problem::column;
use milp_core::space::{self, validity};
use milp_core::{clock, domain, row_origin};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{cert_policy, conflict, cut, metrics, trail as kernel_trail};
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::{learning, optimal, path_cache, sync};
use crate::branch::{self, eval, explain, learn, reduced_costs, spawn, state, store, trail};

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
    let incoming_global = path_cache::collect_valid_global_fixings(spec);
    worker
        .active_path
        .rewind_to_lca(&mut worker.relaxation, spec, &incoming_global, node)?;
    worker
        .relaxation
        .propagator
        .record_pending_work(&mut worker.runtime.clock);
    let dyn_mark = worker.relaxation.lp.dynamic_cut_mark();
    let res = run_node_step_inner(spec, &incoming_global, dyn_mark, node, worker, tables);
    if let Ok(ref step_res) = res
        && matches!(step_res.kind, NodeStepKind::Paused { .. })
    {
        worker
            .policies
            .branch_selector
            .evict_node_probe_cache(node.tree.generation, node.id);
    }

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
    let resolve_start_sub = worker.runtime.clock.spent_sub_ticks();
    let mut resolve_budget_sub = 0_u64;
    let mut pass = 0_usize;

    let kind = loop {
        let lp_stop = learning::node_stop_remaining(
            step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        );
        if lp_stop == Some(0) {
            break learning::build_paused_step_kind(node, worker, node.bound.lower.as_ref(), None);
        }
        let relax_req = eval::RelaxSolveRequest {
            ctx: spec.ctx,
            node,
            mip: worker.policies.mip,
            tree_cuts_enabled: spec.tree_cuts_enabled,
            incumbent_bound: spec.incumbent_bound,
            lp_cutoff,
            cancel: tables.cancel,
        };
        let (mut lp_outcome, cut_basis) = learning::solve_relax_with_stop(
            relax_req,
            worker,
            tables.cut_pool.as_deref_mut(),
            &mut artifacts,
            lp_stop,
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
                if learning::node_stop_remaining(
                    step_start_sub,
                    spec.stop_sub_ticks,
                    &worker.runtime.clock,
                ) == Some(0)
                {
                    break learning::paused_or_dominated(spec, node, worker);
                }
                break match spawn::resolve_unsolved_continuation(
                    spawn::UnsolvedRequest {
                        ctx: spec.ctx,
                        node,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        worker_id: worker.runtime.worker_id,
                    },
                    &worker.relaxation.trail,
                    &mut worker.relaxation.lp,
                    &mut worker.runtime.node_allocator,
                    &mut worker.runtime.clock,
                ) {
                    spawn::UnsolvedContinuation::ClosedDominated => NodeStepKind::ClosedDominated,
                    spawn::UnsolvedContinuation::Branched { children } => {
                        NodeStepKind::Branched { children }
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
                if learning::node_stop_remaining(
                    step_start_sub,
                    spec.stop_sub_ticks,
                    &worker.runtime.clock,
                ) == Some(0)
                {
                    break learning::paused_or_dominated(spec, node, worker);
                }
                break match spawn::resolve_unsolved_continuation(
                    spawn::UnsolvedRequest {
                        ctx: spec.ctx,
                        node,
                        incumbent_bound: spec.incumbent_bound,
                        incumbent_rank: spec.incumbent_rank,
                        worker_id: worker.runtime.worker_id,
                    },
                    &worker.relaxation.trail,
                    &mut worker.relaxation.lp,
                    &mut worker.runtime.node_allocator,
                    &mut worker.runtime.clock,
                ) {
                    spawn::UnsolvedContinuation::ClosedDominated => NodeStepKind::ClosedDominated,
                    spawn::UnsolvedContinuation::Branched { children } => {
                        NodeStepKind::Branched { children }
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
                    learning::record_child_lp_pseudocost(node, objective_approx, worker);
                }
                let mut own_lb =
                    safe_bound.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
                let mut node_lb = own_lb.clone().max(node.bound.lower.clone());
                let polish_out = eval::polish::polish_optimal_dual_bound(
                    &mut worker.relaxation.lp,
                    eval::polish::DualPolishRequest {
                        ctx: spec.ctx,
                        certified: worker.policies.mip.cert.mode,
                        incumbent: spec.incumbent_bound,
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
                if is_node_bound_dominated(spec, node_lb.as_ref()) {
                    break NodeStepKind::ClosedDominated;
                }
                if learning::node_stop_remaining(
                    step_start_sub,
                    spec.stop_sub_ticks,
                    &worker.runtime.clock,
                ) == Some(0)
                {
                    break learning::build_paused_step_kind(node, worker, node_lb.as_ref(), None);
                }
                if let Some(inc) = spec.incumbent_bound
                    && !cert_policy::CertificationPolicy::from_policy(worker.policies.mip.cert)
                        .emit_vipr_certificate
                    && let Some(raw_rc) = worker.relaxation.lp.take_reduced_costs()
                {
                    let rc_lb = number::Rational::from_value(raw_rc.lp_bound)
                        + number::Rational::from(spec.ctx.objective.offset);
                    let rc_cutoff = if spec.incumbent_rank.is_none() {
                        spec.ctx
                            .objective
                            .strict_rc_cutoff(&spec.ctx.problems.problem, inc)
                    } else {
                        inc.clone()
                    };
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
                        && learning::node_stop_remaining(
                            step_start_sub,
                            spec.stop_sub_ticks,
                            &worker.runtime.clock,
                        ) != Some(0)
                        && !clock::CancelToken::any_cancelled(tables.cancel)
                        && resolve_elapsed < resolve_budget_sub;
                    if worker.pending.metrics.tightenings > tight_before && can_resolve_more {
                        let trail_len_before = worker.relaxation.trail.kernel().len();
                        let mut prop_st = sync::build_propagate_state(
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
                        let _ = learning::record_trail_inference_bumps(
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
                            cached_checkpoint = Some(path_cache::PathCheckpoint {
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
                match optimal::handle_optimal_node(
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
                    (pass, step_start_sub),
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
                        let mut prop_st = sync::build_propagate_state(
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
                        let _ = learning::record_trail_inference_bumps(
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
                            cached_checkpoint = Some(path_cache::PathCheckpoint {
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

    Ok(NodeStepResult {
        kind,
        emitted_cuts: artifacts.emitted_cuts,
        last_primals: artifacts.last_primals,
    })
}
