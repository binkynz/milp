//! Exact verification and result mapping for pure-LP simplex outcomes.

use std::sync::Arc;

use milp_core::{clock, space};
use milp_heur as heur;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, completion, session};
use milp_simplex::solve as simplex_solve;

use super::feasibility;
use super::helpers;
use crate as search;
use crate::branch::{candidate, reduced_costs, state};

/// Verifies `lp_outcome` exactly and maps it onto a level result; an engine or verification
/// failure is a [`clock::StopReason::Fault`] stop.
pub(super) fn settle(
    dispatch: &super::Dispatch<'_>,
    lp: &mut session::LpSession,
    lp_outcome: session::LpOutcome,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let super::Dispatch {
        problem,
        active_level,
        held_levels,
        mip_policy,
        cancel,
        allowance,
        ..
    } = *dispatch;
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
            if clock::CancelToken::any_cancelled(cancel) {
                let dual = safe_bound
                    .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                    .transpose()?;
                return Ok(helpers::stopped_result(
                    active_level,
                    clock::StopReason::Cancelled,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }

            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                let dual = safe_bound
                    .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                    .transpose()?;
                return Ok(helpers::stopped_result(
                    active_level,
                    reason,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }

            // Detect primal unboundedness when an unboxed LP landed against a steering side without
            // a valid finite safe dual bound. Never declare `Unbounded` without certifying exact
            // primal feasibility (either directly at the current vertex, via zero-objective LP, or
            // via ray-shifted feasibility).
            if safe_bound.is_none()
                && !problem.boxed()
                && let Some(res) = helpers::try_settle_unbounded_ray(
                    dispatch,
                    lp,
                    &saved_basis,
                    &mut work_clock,
                    global_clock,
                )?
            {
                return Ok(res);
            }

            if lp.last_vertex_confirmation()
                != simplex_solve::solution::VertexConfirmation::Confirmed
            {
                let dual = safe_bound
                    .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                    .transpose()?;
                let stop = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
                return Ok(helpers::stopped_result(
                    active_level,
                    stop,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }

            // The floating-point iterate is rarely exactly feasible, so verify the exact vertex of
            // the optimal basis first and fall back to the iterate only if that fails.
            let bundle = state::ProblemBundle::unreduced(Arc::clone(problem))?;
            let cert_work = allowance.left(global_clock);
            let cert_status = helpers::run_in_stop_frame(
                mip_policy,
                global_clock,
                &mut work_clock,
                |active_clk| {
                    milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                        lp,
                        &bundle.kernel_model,
                        cert_work,
                        cancel,
                        active_clk,
                    )
                },
            );
            let point = match cert_status {
                completion::CompletionStatus::OptimalExact { values } => {
                    candidate::CandidatePoint::ReducedRational(values)
                }
                completion::CompletionStatus::Infeasible
                | completion::CompletionStatus::Undecided => {
                    if let clock::CheckOutcome::Stop(reason) =
                        search::check_budget(mip_policy, global_clock, cancel)
                    {
                        let dual = safe_bound
                            .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                            .transpose()?;
                        return Ok(helpers::stopped_result(
                            active_level,
                            reason,
                            dual,
                            saved_basis,
                            global_clock.level_sub_ticks(),
                        ));
                    }
                    candidate::CandidatePoint::OriginalRational(helpers::verify_or_convert_primals(
                        problem, &primal,
                    )?)
                }
            };
            let ctx = state::LevelContext::new(bundle, active_level.slot(), None)?;
            let eval_req = candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &mip_policy.lp_bridge,
                incumbent_bound: None,
                incumbent_rank: None,
                incumbent_exact_rank: None,
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::AtMost,
                source: space::lazy::Source::Node,
            };
            let check_res = helpers::run_in_stop_frame(
                mip_policy,
                global_clock,
                &mut work_clock,
                |active_clk| {
                    candidate::CandidateEvaluator::evaluate(eval_req, point, cancel, active_clk)
                },
            );

            let safe_rat = safe_bound
                .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                .transpose()?;
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(helpers::stopped_result(
                    active_level,
                    reason,
                    safe_rat,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }
            // A dyadic safe bound cannot reach a non-dyadic optimum and is missing when an
            // unboxed column or steered row blocks it; the exact duals of the basis then bound the
            // level, and never close optimality without a proven dual bound reaching the vertex.
            let polish_work = allowance.left(global_clock);
            let exact_dual = || {
                helpers::run_in_stop_frame(
                    mip_policy,
                    global_clock,
                    &mut work_clock,
                    |active_clk| {
                        lp.exact_dual_polish(
                            &ctx.problems.kernel_model,
                            polish_work,
                            active_clk,
                            cancel,
                        )
                    },
                )
                .map(|raw| ctx.objective.snap_rational_to_lattice(&raw))
            };
            let Some(inc_state) = check_res.incumbent else {
                let dual = helpers::strongest_dual(safe_rat, None, exact_dual);
                let stop = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
                return Ok(helpers::stopped_result(
                    active_level,
                    stop,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            };

            let exact_obj = inc_state.candidate.active_value.clone();
            let dual = helpers::strongest_dual(safe_rat, Some(&exact_obj), exact_dual);
            let verified_dual_gap = dual.as_ref().is_some_and(|b| b >= &exact_obj);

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

            if verified_dual_gap {
                let opt_witness =
                    helpers::build_optimality_witness(problem, &inc_state.candidate, active_level);
                let rc_table = raw_rc.as_ref().and_then(|raw| {
                    reduced_costs::SafeReducedCostTable::from_root_outcome(
                        active_level,
                        ctx.objective.base_validity,
                        ctx.objective.offset,
                        problem,
                        raw,
                        &[],
                    )
                });
                return Ok(super::PureLpResult {
                    outcome: search::LevelOutcome {
                        level: active_level,
                        status: search::SolveStatus::Optimal,
                        best_dual_bound: Some(exact_obj.clone()),
                        best_incumbent: Some(exact_obj),
                        hold_state: search::HoldState::None,
                        nodes_explored: 1,
                        work_spent_sub_ticks: global_clock.level_sub_ticks(),
                        incumbent_trail: search::IncumbentTrail::default(),
                    },
                    incumbent: Some(inc),
                    ray: None,
                    optimality: opt_witness,
                    basis: saved_basis,
                    reduced_costs: rc_table,
                });
            }

            let reason = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
            Ok(super::PureLpResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::FeasibleStopped { reason },
                    best_dual_bound: dual,
                    best_incumbent: Some(exact_obj),
                    hold_state: search::HoldState::None,
                    nodes_explored: 1,
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                    incumbent_trail: search::IncumbentTrail::default(),
                },
                incumbent: Some(inc),
                ray: None,
                optimality: None,
                basis: saved_basis,
                reduced_costs: None,
            })
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => {
            if !problem.boxed() {
                let ray_res = match helpers::run_in_stop_frame_checked(
                    mip_policy,
                    global_clock,
                    &mut work_clock,
                    cancel,
                    |active_clk| {
                        search::recession::ray_with_held_levels(
                            problem,
                            active_level,
                            held_levels,
                            mip_policy,
                            cancel,
                            active_clk,
                        )
                    },
                ) {
                    Ok(res) => res?,
                    Err(reason) => {
                        return Ok(helpers::stopped_result(
                            active_level,
                            reason,
                            None,
                            saved_basis,
                            global_clock.level_sub_ticks(),
                        ));
                    }
                };
                if let Some(ray) = ray_res {
                    return feasibility::prove_primal_feasibility(
                        dispatch,
                        saved_basis,
                        ray,
                        &mut work_clock,
                        global_clock,
                    );
                }
            }
            Ok(helpers::stopped_result(
                active_level,
                clock::StopReason::Fault,
                None,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(super::PureLpResult {
            outcome: search::LevelOutcome {
                level: active_level,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: 1,
                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: None,
            ray: None,
            optimality: None,
            basis: saved_basis,
            reduced_costs: None,
        }),
        session::LpOutcome::Cutoff { safe_bound } => {
            let dual = helpers::exact_bound_to_rational(problem, active_level, safe_bound)?;
            Ok(helpers::stopped_result(
                active_level,
                clock::StopReason::WorkLimit,
                Some(dual),
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            let dual = bound
                .map(|b| helpers::exact_bound_to_rational(problem, active_level, b))
                .transpose()?;
            let reason = match cause {
                simplex_solve::Cause::Cancelled => clock::StopReason::Cancelled,
                simplex_solve::Cause::Budget => clock::StopReason::WorkLimit,
                _ => clock::StopReason::Fault,
            };
            Ok(helpers::stopped_result(
                active_level,
                reason,
                dual,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
    }
}
