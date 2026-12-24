//! Node LP resolve loop, dual polishing, reduced-cost fixing, and optimal-node dispatch.

use milp_core::clock;
use milp_core::space::validity;
use milp_exact::number;
use milp_model::kernel::{cert_policy, metrics, trail as kernel_trail};
use milp_model::lp_bridge::session;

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
    let resolve_start_sub = worker.runtime.clock.spent_sub_ticks();
    let mut resolve_budget_sub = 0_u64;
    let mut pass = 0_usize;

    loop {
        let lp_stop = learning::node_stop_remaining(
            loop_ctx.step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        );
        if lp_stop == Some(0) {
            break Ok(learning::build_paused_step_kind(
                node,
                worker,
                node.bound.lower.as_ref(),
                None,
            ));
        }
        let relax_req = eval::RelaxSolveRequest {
            ctx: spec.ctx,
            node,
            mip: worker.policies.mip,
            tree_cuts_enabled: spec.tree_cuts_enabled,
            incumbent_bound: spec.incumbent_bound,
            lp_cutoff: loop_ctx.lp_cutoff,
            cancel: tables.cancel,
        };
        let (mut lp_outcome, cut_basis) = learning::solve_relax_with_stop(
            relax_req,
            worker,
            tables.cut_pool.as_deref_mut(),
            artifacts,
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
        artifacts.lp_close = None;

        match lp_outcome {
            session::LpOutcome::Infeasible { verified: true, .. } => {
                artifacts.lp_close = Some(close_reason::CloseReason::Infeasible);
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
                break Ok(super::NodeStepKind::ClosedInfeasible);
            }
            session::LpOutcome::Infeasible {
                verified: false, ..
            } => {
                break Ok(finish_unsolved(spec, node, worker, loop_ctx.step_start_sub));
            }
            session::LpOutcome::Cutoff { .. } => {
                artifacts.lp_close = Some(close_reason::CloseReason::Cutoff);
                break Ok(super::NodeStepKind::ClosedCutoff);
            }
            ref unsolved @ session::LpOutcome::Unsolved { .. } => {
                node.bound.lower =
                    state::merge_unsolved_lower(spec.ctx, node.bound.lower.as_ref(), unsolved);
                break Ok(finish_unsolved(spec, node, worker, loop_ctx.step_start_sub));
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
                if let Some(ref polished) = polish_out.polished_lb
                    && own_lb.as_ref().is_none_or(|cur| polished > cur)
                {
                    own_lb = Some(polished.clone());
                }
                if super::is_node_bound_dominated(spec, node_lb.as_ref()) {
                    artifacts.lp_close = Some(close_reason::CloseReason::OptimalDominated);
                    break Ok(super::NodeStepKind::ClosedDominated);
                }
                if learning::node_stop_remaining(
                    loop_ctx.step_start_sub,
                    spec.stop_sub_ticks,
                    &worker.runtime.clock,
                ) == Some(0)
                {
                    break Ok(learning::build_paused_step_kind(
                        node,
                        worker,
                        node_lb.as_ref(),
                        None,
                    ));
                }
                match apply_reduced_cost_fixings(
                    spec,
                    node,
                    worker,
                    tables,
                    (&loop_ctx, resolve_start_sub, resolve_budget_sub),
                    cached_checkpoint,
                )? {
                    RcStep::Proceed => {}
                    RcStep::ClosedCutoff => break Ok(super::NodeStepKind::ClosedCutoff),
                    RcStep::ResolveAgain => {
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
                        loop_ctx.lp_cutoff,
                    ),
                    (pass, loop_ctx.step_start_sub),
                    artifacts,
                )? {
                    super::OptimalDisposition::Finished(finished) => {
                        if matches!(finished.as_ref(), super::NodeStepKind::Branched { .. }) {
                            artifacts.last_primals = Some(primal);
                        }
                        break Ok(*finished);
                    }
                    super::OptimalDisposition::ResolveAgain => {
                        if !refresh_after_resolve_tightening(
                            spec,
                            node,
                            worker,
                            tables,
                            loop_ctx.dyn_mark,
                            cached_checkpoint,
                        )? {
                            break Ok(super::NodeStepKind::ClosedInfeasible);
                        }
                        pass = pass.saturating_add(1);
                    }
                }
            }
        }
    }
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
    (loop_ctx, resolve_start_sub, resolve_budget_sub): (&ResolveLoopCtx, u64, u64),
    cached_checkpoint: &mut Option<path_cache::PathCheckpoint>,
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
    let mut closed_cutoff = false;
    let mut apply_err: Option<branch::BranchError> = None;
    for &f in &fixings {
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
        match trail::tighten_trail_and_lp(
            &mut worker.relaxation.trail,
            &mut worker.relaxation.lp,
            &mut worker.pending.metrics.tightenings,
            (f.column, f.side, f.value),
            kernel_trail::TrailReason::ObjectiveCutoff {
                level: spec.ctx.objective.active_level,
            },
            trail::BoxOrigin::Exact,
        ) {
            Ok(true) => {}
            Ok(false) => {
                closed_cutoff = true;
                break;
            }
            Err(err) => {
                apply_err = Some(err);
                break;
            }
        }
    }
    fixings.clear();
    worker.scratch.rc_fixings = fixings;
    if let Some(err) = apply_err {
        return Err(err);
    }
    if closed_cutoff {
        return Ok(RcStep::ClosedCutoff);
    }
    let resolve_elapsed = worker
        .runtime
        .clock
        .spent_sub_ticks()
        .saturating_sub(resolve_start_sub);
    let can_resolve_more = !worker.runtime.clock.is_frame_expired()
        && learning::node_stop_remaining(
            loop_ctx.step_start_sub,
            spec.stop_sub_ticks,
            &worker.runtime.clock,
        ) != Some(0)
        && !clock::CancelToken::any_cancelled(tables.cancel)
        && resolve_elapsed < resolve_budget_sub;
    if worker.pending.metrics.tightenings > tight_before && can_resolve_more {
        if !refresh_after_resolve_tightening(
            spec,
            node,
            worker,
            tables,
            loop_ctx.dyn_mark,
            cached_checkpoint,
        )? {
            return Ok(RcStep::ClosedCutoff);
        }
        return Ok(RcStep::ResolveAgain);
    }

    Ok(RcStep::Proceed)
}

fn refresh_after_resolve_tightening(
    spec: &super::NodeRunSpec<'_>,
    node: &mut store::StoredNode,
    worker: &mut super::super::WorkerState,
    tables: &mut super::NodeStepTables<'_>,
    dyn_mark: usize,
    cached_checkpoint: &mut Option<path_cache::PathCheckpoint>,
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
    if worker.relaxation.lp.dynamic_cut_mark() == dyn_mark {
        *cached_checkpoint = Some(path_cache::PathCheckpoint {
            deltas_len: node.payload.deltas.len(),
            trail_mark: worker.relaxation.trail.mark(),
            prop_mark: worker.relaxation.propagator.mark(),
            lp_mark: worker.relaxation.lp.mark(),
            lp_trail_synced_len: worker.relaxation.trail.kernel().len(),
        });
    }

    Ok(true)
}
