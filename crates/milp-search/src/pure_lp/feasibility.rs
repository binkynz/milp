//! Primal feasibility certification for unbounded pure-LP rays, including shifted ray lifting
//! beyond simplex's finite box clamp.

use std::sync::Arc;

use milp_core::{clock, problem, proof, space};
use milp_model::lp_bridge::{basis, completion, direct, session};
use milp_model::policy;
use milp_presolve::record as presolve_record;
use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

use super::helpers;
use crate::branch::{candidate, state};
use crate::{self as search, root_cuts};

mod shifted;

pub(super) fn unbounded_pure_lp_result(
    active_level: problem::objective::LevelId,
    ray: proof::Ray,
    basis_state: Option<basis::BasisState>,
    work_spent_sub_ticks: u64,
) -> super::PureLpResult {
    super::PureLpResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status: search::SolveStatus::Unbounded,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: Some(ray),
        optimality: None,
        basis: basis_state,
        reduced_costs: None,
    }
}

pub(super) fn prove_primal_feasibility(
    dispatch: &super::Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let super::Dispatch {
        problem,
        active_level,
        mip_policy,
        execution,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let mut builder = problem::builder::Builder::new();
    let map_build_err = |err: problem::builder::Error| {
        search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
    };
    for (_, col) in problem.columns().iter() {
        builder.add_column(*col).map_err(map_build_err)?;
    }
    for (_, con) in problem.constraints().iter() {
        if let Some(lin) = con.as_linear() {
            builder
                .add_linear_domain(lin.terms().to_vec(), lin.range(), con.origin())
                .map_err(map_build_err)?;
        }
    }
    let zero_obj = builder.objective(Vec::new()).map_err(map_build_err)?;
    builder
        .level(problem::objective::Level::new(
            zero_obj,
            0_i128,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .map_err(map_build_err)?;
    let zero_prob = Arc::new(builder.build().map_err(map_build_err)?);
    let zero_level = zero_prob
        .objectives()
        .levels()
        .next()
        .map_or(active_level, |(id, _)| id);
    let zero_lowered = Arc::new(direct::lower_problem(&zero_prob)?);
    let mut zero_lp = session::LpSession::from_lowered(zero_lowered, mip_policy.lp_bridge);
    zero_lp.set_execution(execution.clone());
    let plan_rem = allowance
        .cap
        .map(|_| allowance.left(global_clock).sub_ticks());
    let mut req =
        root_cuts::purge::root_lp_request(mip_policy, zero_prob.constraints().len(), plan_rem);
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    req.bound_mode = policy::BoundEvalMode::Direct;

    let mut out = helpers::run_in_stop_frame(mip_policy, global_clock, work_clock, |active_clk| {
        zero_lp.solve(req, cancel, active_clk)
    })?;
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(helpers::stopped_result(
            active_level,
            reason,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        ));
    }
    if matches!(out, session::LpOutcome::Optimal { .. })
        && (zero_lp.last_vertex_confirmation()
            != simplex_solve::solution::VertexConfirmation::Confirmed
            || {
                let bundle = state::ProblemBundle::unreduced(Arc::clone(&zero_prob))?;
                let cert_work = allowance.left(global_clock);
                !matches!(
                    helpers::run_in_stop_frame(
                        mip_policy,
                        global_clock,
                        work_clock,
                        |active_clk| {
                            milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                                &zero_lp,
                                &bundle.kernel_model,
                                cert_work,
                                cancel,
                                active_clk,
                            )
                        },
                    ),
                    completion::CompletionStatus::OptimalExact { .. }
                )
            })
    {
        let zero_snap = zero_lp.snapshot();
        for pass in simplex_policy::Polish::LADDER {
            if allowance.exhausted(global_clock)
                || !matches!(
                    search::check_budget(mip_policy, global_clock, cancel),
                    clock::CheckOutcome::Continue
                )
            {
                break;
            }
            if !zero_lp.reseat(pass, Some(&zero_snap))? {
                continue;
            }
            req.work =
                policy::DetBudget::from_sub_ticks(allowance.left(global_clock).sub_ticks().max(1));
            let next_out =
                helpers::run_in_stop_frame(mip_policy, global_clock, work_clock, |active_clk| {
                    zero_lp.solve(req, cancel, active_clk)
                })?;
            out = next_out;
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(helpers::stopped_result(
                    active_level,
                    reason,
                    None,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }
            if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
                break;
            }
            if matches!(out, session::LpOutcome::Optimal { .. })
                && zero_lp.last_vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
            {
                break;
            }
        }
    }
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(helpers::stopped_result(
            active_level,
            reason,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        ));
    }
    match out {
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
        session::LpOutcome::Optimal { .. }
            if zero_lp.last_vertex_confirmation()
                == simplex_solve::solution::VertexConfirmation::Confirmed =>
        {
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&zero_prob))?;
            let cert_work = allowance.left(global_clock);
            let cert_status =
                helpers::run_in_stop_frame(mip_policy, global_clock, work_clock, |active_clk| {
                    milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                        &zero_lp,
                        &bundle.kernel_model,
                        cert_work,
                        cancel,
                        active_clk,
                    )
                });
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(helpers::stopped_result(
                    active_level,
                    reason,
                    None,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }
            if let completion::CompletionStatus::OptimalExact { values } = cert_status {
                let ctx = state::LevelContext::new(bundle, zero_level.slot(), None)?;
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
                    work_clock,
                    |active_clk| {
                        candidate::CandidateEvaluator::evaluate(
                            eval_req,
                            candidate::CandidatePoint::ReducedRational(values),
                            cancel,
                            active_clk,
                        )
                    },
                );
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(mip_policy, global_clock, cancel)
                {
                    return Ok(helpers::stopped_result(
                        active_level,
                        reason,
                        None,
                        saved_basis,
                        global_clock.level_sub_ticks(),
                    ));
                }
                if let Some(ref inc) = check_res.incumbent {
                    let families = problem.families().listed();
                    if ray
                        .check_at_rationals_with_held_levels(
                            problem,
                            &inc.candidate.rational_values,
                            proof::RayCheck {
                                level: active_level,
                                effects: &[],
                                families: &families,
                                held_levels: dispatch.held_levels,
                            },
                        )
                        .is_ok()
                    {
                        return Ok(unbounded_pure_lp_result(
                            active_level,
                            ray,
                            saved_basis,
                            global_clock.level_sub_ticks(),
                        ));
                    }
                }
            }
            if let Some(shifted_res) = shifted::prove_feasibility_along_ray(
                dispatch,
                saved_basis.clone(),
                ray.clone(),
                work_clock,
                global_clock,
            )? {
                return Ok(shifted_res);
            }
            Ok(infeasible_or_unbounded_result(
                active_level,
                ray,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Cancelled,
            ..
        } => Ok(helpers::stopped_result(
            active_level,
            clock::StopReason::Cancelled,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )),
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Budget,
            ..
        } => Ok(helpers::stopped_result(
            active_level,
            clock::StopReason::WorkLimit,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )),
        _ if clock::CancelToken::any_cancelled(cancel) => Ok(helpers::stopped_result(
            active_level,
            clock::StopReason::Cancelled,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )),
        _ => {
            if let Some(shifted_res) = shifted::prove_feasibility_along_ray(
                dispatch,
                saved_basis.clone(),
                ray.clone(),
                work_clock,
                global_clock,
            )? {
                return Ok(shifted_res);
            }
            Ok(infeasible_or_unbounded_result(
                active_level,
                ray,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
    }
}

fn infeasible_or_unbounded_result(
    active_level: problem::objective::LevelId,
    ray: proof::Ray,
    basis_state: Option<basis::BasisState>,
    work_spent_sub_ticks: u64,
) -> super::PureLpResult {
    super::PureLpResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status: search::SolveStatus::InfeasibleOrUnbounded,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: Some(ray),
        optimality: None,
        basis: basis_state,
        reduced_costs: None,
    }
}
