//! Exact verification and result mapping for pure-LP simplex outcomes.

use std::sync::Arc;

use milp_core::clock;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, completion, session, verify};
use milp_simplex::{bound, solve as simplex_solve};

use super::feasibility;
use super::helpers;
use crate as search;
use crate::branch::{candidate, reduced_costs, state};

/// What an optimal LP solve left to verify.
struct OptimalLp {
    safe_bound: Option<bound::Safe>,
    primal: Vec<f64>,
    basis: Option<basis::BasisState>,
    reduced_costs: Option<verify::RawReducedCostBundle>,
}

/// Verifies `lp_outcome` exactly and maps it onto a level result; an engine or verification
/// failure is a [`clock::StopReason::Fault`] stop.
pub(super) fn settle(
    dispatch: &super::Dispatch<'_>,
    lp: &mut session::LpSession,
    lp_outcome: session::LpOutcome,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let mip_policy = dispatch.mip_policy;
    let mut work_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let saved_basis = Some(lp.capture_basis(basis::CaptureWeights::from(
        mip_policy.search.lex_hold.carry_warm_basis,
    )));
    let raw_rc = lp.take_reduced_costs();

    match lp_outcome {
        session::LpOutcome::Optimal {
            safe_bound, primal, ..
        } => {
            let optimal = OptimalLp {
                safe_bound,
                primal,
                basis: saved_basis,
                reduced_costs: raw_rc,
            };
            settle_optimal(dispatch, lp, optimal, &mut work_clock, global_clock)
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => settle_unverified_infeasible(dispatch, saved_basis, &mut work_clock, global_clock),
        session::LpOutcome::Infeasible { verified: true, .. } => {
            let status = search::SolveStatus::Infeasible;
            Ok(dispatch.closed(status, None, saved_basis, global_clock))
        }
        session::LpOutcome::Cutoff { safe_bound } => {
            let dual = safe_dual(dispatch, Some(safe_bound))?;
            let reason = clock::StopReason::WorkLimit;
            Ok(dispatch.stopped(reason, dual, saved_basis, global_clock))
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            let dual = safe_dual(dispatch, bound)?;
            let reason = match cause {
                simplex_solve::Cause::Cancelled => clock::StopReason::Cancelled,
                simplex_solve::Cause::Budget => clock::StopReason::WorkLimit,
                _ => clock::StopReason::Fault,
            };
            Ok(dispatch.stopped(reason, dual, saved_basis, global_clock))
        }
    }
}

/// The verified safe bound of the LP as a dual bound of the dispatched level.
fn safe_dual(
    dispatch: &super::Dispatch<'_>,
    safe_bound: Option<bound::Safe>,
) -> Result<Option<number::Rational>, search::SearchError> {
    let dual = safe_bound
        .map(|b| helpers::exact_bound_to_rational(dispatch.problem, dispatch.active_level, b))
        .transpose()?;

    Ok(dual)
}

/// Settles an optimal LP: stops first, then unboundedness behind a steering side, then the exact
/// vertex of the optimal basis.
fn settle_optimal(
    dispatch: &super::Dispatch<'_>,
    lp: &mut session::LpSession,
    optimal: OptimalLp,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let safe_bound = optimal.safe_bound;
    let stop = if clock::CancelToken::any_cancelled(dispatch.cancel) {
        Some(clock::StopReason::Cancelled)
    } else {
        dispatch.stop_reason(global_clock)
    };
    if let Some(reason) = stop {
        let dual = safe_dual(dispatch, safe_bound)?;
        return Ok(dispatch.stopped(reason, dual, optimal.basis, global_clock));
    }

    // Detect primal unboundedness when an unboxed LP landed against a steering side without
    // a valid finite safe dual bound. Never declare `Unbounded` without certifying exact
    // primal feasibility (either directly at the current vertex, via zero-objective LP, or
    // via ray-shifted feasibility).
    if safe_bound.is_none()
        && !dispatch.problem.boxed()
        && let Some(res) = helpers::try_settle_unbounded_ray(
            dispatch,
            lp,
            &optimal.basis,
            work_clock,
            global_clock,
        )?
    {
        return Ok(res);
    }

    if lp.last_vertex_confirmation() != simplex_solve::solution::VertexConfirmation::Confirmed {
        let dual = safe_dual(dispatch, safe_bound)?;
        let stop = unverified_stop(dispatch, global_clock);
        return Ok(dispatch.stopped(stop, dual, optimal.basis, global_clock));
    }

    settle_vertex(dispatch, lp, optimal, work_clock, global_clock)
}

/// Verifies the vertex of a confirmed optimal basis and bounds the level by its exact duals.
fn settle_vertex(
    dispatch: &super::Dispatch<'_>,
    lp: &mut session::LpSession,
    optimal: OptimalLp,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let safe_bound = optimal.safe_bound;
    // The floating-point iterate is rarely exactly feasible, so verify the exact vertex of
    // the optimal basis first and fall back to the iterate only if that fails.
    let bundle = state::ProblemBundle::unreduced(Arc::clone(dispatch.problem))?;
    let cert_status =
        helpers::certify_vertex(dispatch, lp, &bundle.kernel_model, work_clock, global_clock);
    let point = match cert_status {
        completion::CompletionStatus::OptimalExact { values } => {
            candidate::CandidatePoint::ReducedRational(values)
        }
        completion::CompletionStatus::Infeasible | completion::CompletionStatus::Undecided => {
            if let Some(reason) = dispatch.stop_reason(global_clock) {
                let dual = safe_dual(dispatch, safe_bound)?;
                return Ok(dispatch.stopped(reason, dual, optimal.basis, global_clock));
            }
            candidate::CandidatePoint::OriginalRational(helpers::verify_or_convert_primals(
                dispatch.problem,
                &optimal.primal,
            )?)
        }
    };
    let ctx = state::LevelContext::new(bundle, dispatch.active_level.slot(), None)?;
    let check_res = helpers::evaluate_point(dispatch, &ctx, point, work_clock, global_clock);

    let safe_rat = safe_dual(dispatch, safe_bound)?;
    if let Some(reason) = dispatch.stop_reason(global_clock) {
        return Ok(dispatch.stopped(reason, safe_rat, optimal.basis, global_clock));
    }
    // A dyadic safe bound cannot reach a non-dyadic optimum and is missing when an
    // unboxed column or steered row blocks it; the exact duals of the basis then bound the
    // level, and never close optimality without a proven dual bound reaching the vertex.
    let polish_work = dispatch.allowance.left(global_clock);
    let exact_dual = || {
        helpers::run_in_stop_frame(
            dispatch.mip_policy,
            global_clock,
            work_clock,
            |active_clk| {
                lp.exact_dual_polish(
                    &ctx.problems.kernel_model,
                    polish_work,
                    active_clk,
                    dispatch.cancel,
                )
            },
        )
        .map(|raw| ctx.objective.snap_rational_to_lattice(&raw))
    };
    let Some(inc_state) = check_res.incumbent else {
        let dual = helpers::strongest_dual(safe_rat, None, exact_dual);
        let stop = unverified_stop(dispatch, global_clock);
        return Ok(dispatch.stopped(stop, dual, optimal.basis, global_clock));
    };
    let exact_obj = &inc_state.candidate.active_value;
    let dual = helpers::strongest_dual(safe_rat, Some(exact_obj), exact_dual);

    Ok(settle_incumbent(
        dispatch,
        &ctx,
        &inc_state,
        dual,
        optimal,
        global_clock,
    ))
}

/// The level at a verified vertex: optimal when `dual` reaches its objective, stopped otherwise.
fn settle_incumbent(
    dispatch: &super::Dispatch<'_>,
    ctx: &state::LevelContext,
    inc_state: &state::IncumbentState,
    dual: Option<number::Rational>,
    optimal: OptimalLp,
    global_clock: &clock::GlobalClock,
) -> super::PureLpResult {
    let exact_obj = inc_state.candidate.active_value.clone();
    let point_candidate = heur::PrimalCandidate {
        values: inc_state.candidate.original_rational_values.clone(),
        objective: exact_obj.clone(),
        source: heur::CandidateSource::Rounding,
        rule: None,
    };
    let inc = search::IncumbentRecord::new(
        point_candidate,
        0,
        global_clock.level_sub_ticks(),
        vec![exact_obj.clone()],
        inc_state.candidate.source,
        search::Discovery::new(
            heur::ExecutionStage::Root,
            metrics::Phase::RootLp,
            global_clock.cumulative_sub_ticks(),
        ),
    );

    let proven = dual.as_ref().is_some_and(|b| b >= &exact_obj);
    let status = if proven {
        search::SolveStatus::Optimal
    } else {
        let reason = unverified_stop(dispatch, global_clock);
        search::SolveStatus::FeasibleStopped { reason }
    };
    let mut result = dispatch.closed(status, None, optimal.basis, global_clock);
    result.incumbent = Some(inc);
    if proven {
        result.optimality = helpers::build_optimality_witness(
            dispatch.problem,
            &inc_state.candidate,
            dispatch.active_level,
        );
        result.reduced_costs = optimal.reduced_costs.as_ref().and_then(|raw| {
            reduced_costs::SafeReducedCostTable::from_root_outcome(
                dispatch.active_level,
                ctx.objective.base_validity,
                ctx.objective.offset,
                dispatch.problem,
                raw,
                &[],
            )
        });
        result.outcome.best_dual_bound = Some(exact_obj.clone());
    } else {
        result.outcome.best_dual_bound = dual;
    }
    result.outcome.best_incumbent = Some(exact_obj);

    result
}

/// Settles an LP whose infeasibility did not verify: an unboxed level may still have an improving
/// ray, and anything else is a fault.
fn settle_unverified_infeasible(
    dispatch: &super::Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    if !dispatch.problem.boxed() {
        let ray_res = match helpers::run_in_stop_frame_checked(
            dispatch.mip_policy,
            global_clock,
            work_clock,
            dispatch.cancel,
            |active_clk| {
                search::recession::ray_with_held_levels(
                    dispatch.problem,
                    dispatch.active_level,
                    dispatch.held_levels,
                    dispatch.mip_policy,
                    dispatch.cancel,
                    active_clk,
                )
            },
        ) {
            Ok(res) => res?,
            Err(reason) => {
                return Ok(dispatch.stopped(reason, None, saved_basis, global_clock));
            }
        };
        if let Some(ray) = ray_res {
            return feasibility::prove_primal_feasibility(
                dispatch,
                saved_basis,
                ray,
                work_clock,
                global_clock,
            );
        }
    }

    Ok(dispatch.stopped(clock::StopReason::Fault, None, saved_basis, global_clock))
}

fn unverified_stop(
    dispatch: &super::Dispatch<'_>,
    global_clock: &clock::GlobalClock,
) -> clock::StopReason {
    dispatch
        .allowance
        .unverified_stop_reason(dispatch.mip_policy, global_clock, dispatch.cancel)
}
