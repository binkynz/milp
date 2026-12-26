//! Node LP resolve loop, dual polishing, reduced-cost fixing, and optimal-node dispatch.

use milp_core::clock;
use milp_core::space::validity;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics, trail as kernel_trail};
use milp_model::lp_bridge::session;
use milp_simplex::bound;

use super::super::{learning, optimal, path_cache, sync};
use crate::branch::{
    self, close_reason, eval, explain, learn, reduced_costs, spawn, state, store, trail,
};

/// Per-node loop bounds and marks passed from `run_node_step_inner` into [`run_resolve_loop`].
pub(super) struct ResolveLoopCtx {
    pub(super) dyn_mark: usize,
    pub(super) step_start_sub: u64,
    pub(super) lp_cutoff: Option<i64>,
}

enum RcStep {
    Proceed,
    ClosedCutoff,
    ResolveAgain,
}

/// Progress of the resolve loop across its passes.
struct ResolveLoop<'a> {
    ctx: ResolveLoopCtx,
    start_sub: u64,
    budget_sub: u64,
    pass: usize,
    checkpoint: &'a mut Option<path_cache::PathCheckpoint>,
    artifacts: &'a mut super::StepArtifacts,
}

/// Claims of an optimal relaxation: approximate objective, safe dual bound, and primal point.
type OptimalLp = (f64, Option<bound::Safe>, Vec<f64>);

/// Runs the iterative LP solve / polish / reduced-cost fixing / optimal-node dispatch loop
/// until the node finishes, pauses, or closes.
pub(super) fn run_resolve_loop(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    loop_ctx: ResolveLoopCtx,
    cached_checkpoint: &mut Option<path_cache::PathCheckpoint>,
    artifacts: &mut super::StepArtifacts,
) -> Result<super::NodeStepKind, branch::BranchError> {
    let mut state = ResolveLoop {
        ctx: loop_ctx,
        start_sub: worker.runtime.clock.spent_sub_ticks(),
        budget_sub: 0,
        pass: 0,
        checkpoint: cached_checkpoint,
        artifacts,
    };

    loop {
        let lp_stop = learning::node_stop_remaining(
            state.ctx.step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        );
        if lp_stop == Some(0) {
            return Ok(learning::build_paused_step_kind(
                node,
                worker,
                node.bound.lower.as_ref(),
                None,
            ));
        }

        match solve_pass(spec, node, worker, tables, &mut state, lp_stop)? {
            session::LpOutcome::Infeasible { verified: true, .. } => {
                state.artifacts.lp_close = Some(close_reason::CloseReason::Infeasible);
                learn_infeasible(spec, node, worker, tables);
                return Ok(super::NodeStepKind::ClosedInfeasible);
            }
            session::LpOutcome::Infeasible {
                verified: false, ..
            } => {
                return Ok(finish_unsolved(
                    spec,
                    node,
                    worker,
                    state.ctx.step_start_sub,
                ));
            }
            session::LpOutcome::Cutoff { .. } => {
                state.artifacts.lp_close = Some(close_reason::CloseReason::Cutoff);
                return Ok(super::NodeStepKind::ClosedCutoff);
            }
            ref unsolved @ session::LpOutcome::Unsolved { .. } => {
                node.bound.lower =
                    state::merge_unsolved_lower(spec.ctx, node.bound.lower.as_ref(), unsolved);
                return Ok(finish_unsolved(
                    spec,
                    node,
                    worker,
                    state.ctx.step_start_sub,
                ));
            }
            session::LpOutcome::Optimal {
                objective_approx,
                safe_bound,
                primal,
                ..
            } => {
                let optimal_lp = (objective_approx, safe_bound, primal);
                match finish_optimal(spec, node, worker, tables, &mut state, optimal_lp)? {
                    super::OptimalDisposition::Finished(finished) => return Ok(*finished),
                    super::OptimalDisposition::ResolveAgain => {
                        state.pass = state.pass.saturating_add(1);
                    }
                }
            }
        }
    }
}

/// Solves the node relaxation once. The first pass also sizes the budget for later ones.
fn solve_pass(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    state: &mut ResolveLoop<'_>,
    lp_stop: Option<u64>,
) -> Result<session::LpOutcome, branch::BranchError> {
    let relax_req = eval::RelaxSolveRequest {
        ctx: spec.ctx,
        node,
        mip: worker.policies.mip,
        tree_cuts_enabled: spec.tree_cuts_enabled,
        incumbent_bound: spec.incumbent_bound,
        lp_cutoff: state.ctx.lp_cutoff,
        cancel: tables.cancel,
    };
    let (lp_outcome, cut_basis) = learning::solve_relax_with_stop(
        relax_req,
        worker,
        tables.cut_pool.as_deref_mut(),
        state.artifacts,
        lp_stop,
    )?;
    if state.pass == 0 {
        let pass0_cost = worker
            .runtime
            .clock
            .spent_sub_ticks()
            .saturating_sub(state.start_sub);
        state.budget_sub = pass0_cost
            .saturating_mul(4)
            .max(clock::DetClock::work_units_to_sub_ticks(4_096));
    }
    if state.artifacts.pre_cut_basis.is_none() && cut_basis.is_some() {
        state.artifacts.pre_cut_basis = cut_basis;
    }
    state.artifacts.lp_close = None;

    Ok(lp_outcome)
}

/// Learns a conflict clause from the Farkas ray of a verified infeasible relaxation.
fn learn_infeasible(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
) {
    let Some(clauses) = tables.clauses.as_deref_mut() else {
        return;
    };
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

/// Polishes, fixes by reduced cost, and dispatches one optimal relaxation.
fn finish_optimal(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    state: &mut ResolveLoop<'_>,
    (objective_approx, safe_bound, primal): OptimalLp,
) -> Result<super::OptimalDisposition, branch::BranchError> {
    let finished = |kind| Ok(super::OptimalDisposition::Finished(Box::new(kind)));
    if state.pass == 0 {
        learning::record_child_lp_pseudocost(node, objective_approx, worker);
    }
    let own_lb = safe_bound.map(|sb| spec.ctx.objective.bound_from_safe(sb.value()));
    let (own_lb, node_lb) = polish_bounds(spec, node, worker, tables.cancel, own_lb);
    if super::is_node_bound_dominated(spec, node_lb.as_ref()) {
        state.artifacts.lp_close = Some(close_reason::CloseReason::OptimalDominated);
        return finished(super::NodeStepKind::ClosedDominated);
    }
    if learning::node_stop_remaining(
        state.ctx.step_start_sub,
        spec.stop_sub_ticks,
        &worker.runtime.clock,
    ) == Some(0)
    {
        return finished(learning::build_paused_step_kind(
            node,
            worker,
            node_lb.as_ref(),
            None,
        ));
    }
    match apply_reduced_cost_fixings(spec, node, worker, tables, state)? {
        RcStep::Proceed => {}
        RcStep::ClosedCutoff => return finished(super::NodeStepKind::ClosedCutoff),
        RcStep::ResolveAgain => return Ok(super::OptimalDisposition::ResolveAgain),
    }

    let own_lower_proven = if own_lb.is_some() {
        eval::LeafClosureProof::Proven
    } else {
        eval::LeafClosureProof::Unproved
    };
    let disposition = optimal::handle_optimal_node(
        spec,
        node,
        worker,
        tables,
        (
            objective_approx,
            node_lb,
            own_lower_proven,
            &primal,
            state.ctx.lp_cutoff,
        ),
        (state.pass, state.ctx.step_start_sub),
        state.artifacts,
    )?;
    match &disposition {
        super::OptimalDisposition::Finished(kind) => {
            if matches!(kind.as_ref(), super::NodeStepKind::Branched { .. }) {
                state.artifacts.last_primals = Some(primal);
            }
        }
        super::OptimalDisposition::ResolveAgain => {
            if !refresh_after_resolve_tightening(spec, node, worker, tables, state)? {
                return finished(super::NodeStepKind::ClosedInfeasible);
            }
        }
    }

    Ok(disposition)
}

/// Polishes the relaxation's own dual bound, returning it with the node bound it lifts.
fn polish_bounds(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::super::WorkerState,
    cancel: Option<&clock::CancelToken>,
    mut own_lb: Option<number::Rational>,
) -> (Option<number::Rational>, Option<number::Rational>) {
    let mut node_lb = match (&own_lb, &node.bound.lower) {
        (Some(o), Some(n)) => Some(if o >= n { o.clone() } else { n.clone() }),
        (Some(o), None) => Some(o.clone()),
        (None, Some(n)) => Some(n.clone()),
        (None, None) => None,
    };
    let polish_out = eval::polish::polish_optimal_dual_bound(
        &mut worker.relaxation.lp,
        eval::polish::DualPolishRequest {
            ctx: spec.ctx,
            certified: worker.policies.mip.cert.mode,
            incumbent: spec.incumbent_bound,
            current_lb: node_lb.as_ref(),
            cancel,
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
    if let Some(ref polished) = polish_out.polished_lb
        && own_lb.as_ref().is_none_or(|cur| polished > cur)
    {
        own_lb = Some(polished.clone());
    }

    (own_lb, node_lb)
}

fn finish_unsolved(
    spec: &super::NodeRunSpec<'_>,
    node: &store::StoredNode,
    worker: &mut super::super::WorkerState,
    step_start_sub: u64,
) -> super::NodeStepKind {
    if learning::node_stop_remaining(step_start_sub, spec.stop_sub_ticks, &worker.runtime.clock)
        == Some(0)
    {
        return learning::paused_or_dominated(spec, node, worker);
    }
    match spawn::resolve_unsolved_continuation(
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
        spawn::UnsolvedContinuation::ClosedDominated => super::NodeStepKind::ClosedDominated,
        spawn::UnsolvedContinuation::Branched { children } => {
            super::NodeStepKind::Branched { children }
        }
        spawn::UnsolvedContinuation::Paused { task, updated_node } => super::NodeStepKind::Paused {
            task,
            updated_node: *updated_node,
        },
    }
}

fn apply_reduced_cost_fixings(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    state: &mut ResolveLoop<'_>,
) -> Result<RcStep, branch::BranchError> {
    let Some(inc) = spec.incumbent_bound else {
        return Ok(RcStep::Proceed);
    };
    if cert_policy::CertificationPolicy::from_policy(worker.policies.mip.cert).emit_vipr_certificate
    {
        return Ok(RcStep::Proceed);
    }
    let Some(raw_rc) = worker.relaxation.lp.take_reduced_costs() else {
        return Ok(RcStep::Proceed);
    };
    let rc_lb = number::Rational::from_value(raw_rc.lp_bound)
        + number::Rational::from(spec.ctx.objective.offset);
    let rc_cutoff = if spec.incumbent_rank.is_none() {
        std::borrow::Cow::Owned(
            spec.ctx
                .objective
                .strict_rc_cutoff(&spec.ctx.problems.problem, inc),
        )
    } else {
        std::borrow::Cow::Borrowed(inc)
    };
    let mut fixings = std::mem::take(&mut worker.scratch.rc_fixings);
    reduced_costs::ReducedCostFixer::deduce_fixings_from_raw_into(
        &spec.ctx.problems.problem,
        &worker.relaxation.trail,
        &raw_rc,
        &rc_lb,
        rc_cutoff.as_ref(),
        spec.ctx.objective.cutoff_validity(),
        &mut worker.runtime.clock,
        &mut fixings,
    );
    let tight_before = worker.pending.metrics.tightenings;
    let applied = apply_node_fixings(spec, node, worker, &fixings);
    fixings.clear();
    worker.scratch.rc_fixings = fixings;
    if !applied? {
        return Ok(RcStep::ClosedCutoff);
    }
    let resolve_elapsed = worker
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(state.start_sub);
    let can_resolve_more = !worker.runtime.clock.is_frame_expired()
        && learning::node_stop_remaining(
            state.ctx.step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        ) != Some(0)
        && !clock::CancelToken::any_cancelled(tables.cancel)
        && resolve_elapsed < state.budget_sub;
    if worker.pending.metrics.tightenings > tight_before && can_resolve_more {
        if !refresh_after_resolve_tightening(spec, node, worker, tables, state)? {
            return Ok(RcStep::ClosedCutoff);
        }
        return Ok(RcStep::ResolveAgain);
    }

    Ok(RcStep::Proceed)
}

/// Pushes `fixings` onto the node, its trail, and the LP; returns `false` when one empties a
/// column box. Fixings proved at the root also queue for the global merge.
fn apply_node_fixings(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    fixings: &[reduced_costs::GlobalFixing],
) -> Result<bool, branch::BranchError> {
    for &f in fixings {
        node.payload.deltas.push(
            trail::PendingBoundDelta::new(f.column, f.side, f.value, trail::BoxOrigin::Exact)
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
            return Ok(false);
        }
    }

    Ok(true)
}

fn refresh_after_resolve_tightening(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    state: &mut ResolveLoop<'_>,
) -> Result<bool, branch::BranchError> {
    let trail_len_before = worker.relaxation.trail.kernel().len();
    let mut prop_st = sync::build_propagate_state(
        spec,
        node,
        &mut worker.relaxation,
        worker.policies.mip,
        &mut worker.pending,
        tables.clauses.as_deref_mut(),
    );
    if !explain::propagate_remaining_fixpoints(&mut prop_st, &mut worker.runtime.clock)? {
        return Ok(false);
    }
    let _ = learning::record_trail_inference_bumps(
        &worker.relaxation.trail,
        trail_len_before,
        &mut worker.policies.inference_scores,
        &mut worker.policies.inference_max,
        &mut worker.pending.pseudocosts,
        &mut worker.policies.branch_selector,
    );
    worker.active_path.lp_trail_synced_len = worker.relaxation.trail.kernel().len();
    if worker.relaxation.lp.dynamic_cut_mark() == state.ctx.dyn_mark {
        *state.checkpoint = Some(path_cache::PathCheckpoint {
            deltas_len: node.payload.deltas.len(),
            mark: worker.relaxation.mark_all(),
        });
    }

    Ok(true)
}
