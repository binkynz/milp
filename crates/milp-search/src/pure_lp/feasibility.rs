//! Primal feasibility certification for unbounded pure-LP rays, including shifted ray lifting
//! beyond simplex's finite box clamp.

use std::sync::Arc;

use milp_core::{clock, domain, problem, proof, space};
use milp_exact::number;
use milp_lp::recession as lp_recession;
use milp_model::lp_bridge::{basis, completion, direct, session};
use milp_model::policy;
use milp_presolve::record as presolve_record;
use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

use super::helpers;
use crate::branch::{candidate, state};
use crate::{self as search, root_cuts};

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
                let ctx = state::LevelContext::new(bundle, zero_level.slot(), None);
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
            if let Some(shifted_res) = prove_feasibility_along_ray(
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
            if let Some(shifted_res) = prove_feasibility_along_ray(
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

/// Proves primal feasibility when every feasible point lies beyond simplex's `±2^53` box clamp by
/// solving the zero-objective LP over sides where `ray` is stationary and lifting any exact
/// vertex `x0` along `ray` (`x0 + t * ray`, `t >= 0`) to satisfy all original bounds and rows.
fn prove_feasibility_along_ray(
    dispatch: &super::Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<Option<super::PureLpResult>, search::SearchError> {
    let super::Dispatch {
        problem,
        active_level,
        mip_policy,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let num_cols = problem.columns().len();
    let mut ray_steps = vec![0_i128; num_cols];
    for &(col, step) in ray.entries() {
        if let Some(slot) = ray_steps.get_mut(col.slot()) {
            *slot = step;
        }
    }

    let mut builder = problem::builder::Builder::new();
    let map_build_err = |err: problem::builder::Error| {
        search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
    };
    for (col_id, col) in problem.columns().iter() {
        let step = ray_steps.get(col_id.slot()).copied().unwrap_or(0);
        let relaxed_col = if step == 0 {
            *col
        } else {
            let Ok(free) = problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                col.integrality(),
            ) else {
                return Ok(None);
            };
            free
        };
        builder.add_column(relaxed_col).map_err(map_build_err)?;
    }

    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            continue;
        };
        let mut dot_r = Some(0_i128);
        for &(col, coeff) in lin.terms() {
            let step = ray_steps.get(col.slot()).copied().unwrap_or(0);
            if step == 0 || coeff == 0 {
                continue;
            }
            dot_r = dot_r.and_then(|acc| {
                i128::from(coeff)
                    .checked_mul(step)
                    .and_then(|p| acc.checked_add(p))
            });
        }
        let Some(dr) = dot_r else {
            return Ok(None);
        };
        let (lin_lo, lin_hi) = lin.range().bounds();
        let next_range = match dr.cmp(&0) {
            std::cmp::Ordering::Equal => Some(lin.range()),
            std::cmp::Ordering::Greater => lin_hi.map(domain::Range::AtMost),
            std::cmp::Ordering::Less => lin_lo.map(domain::Range::AtLeast),
        };
        if let Some(range) = next_range {
            builder
                .add_linear_domain(lin.terms().to_vec(), range, con.origin())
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
    let rel_prob = Arc::new(builder.build().map_err(map_build_err)?);
    let rel_lowered = Arc::new(direct::lower_problem(&rel_prob)?);
    let mut rel_lp = session::LpSession::from_lowered(rel_lowered, mip_policy.lp_bridge);
    let plan_rem = allowance
        .cap
        .map(|_| allowance.left(global_clock).sub_ticks());
    let mut req =
        root_cuts::purge::root_lp_request(mip_policy, rel_prob.constraints().len(), plan_rem);
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    req.bound_mode = policy::BoundEvalMode::Direct;

    let out = helpers::run_in_stop_frame(mip_policy, global_clock, work_clock, |active_clk| {
        rel_lp.solve(req, cancel, active_clk)
    })?;
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(Some(helpers::stopped_result(
            active_level,
            reason,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )));
    }
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(Some(super::PureLpResult {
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
        })),
        session::LpOutcome::Optimal { .. }
            if rel_lp.last_vertex_confirmation()
                == simplex_solve::solution::VertexConfirmation::Confirmed =>
        {
            let bundle = state::ProblemBundle::unreduced(rel_prob)?;
            let cert_work = allowance.left(global_clock);
            let cert_status =
                helpers::run_in_stop_frame(mip_policy, global_clock, work_clock, |active_clk| {
                    milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                        &rel_lp,
                        &bundle.kernel_model,
                        cert_work,
                        cancel,
                        active_clk,
                    )
                });
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(Some(helpers::stopped_result(
                    active_level,
                    reason,
                    None,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                )));
            }
            if let completion::CompletionStatus::OptimalExact { values } = cert_status
                && shifted_point_feasible(problem, &values, &ray_steps)
            {
                return Ok(Some(unbounded_pure_lp_result(
                    active_level,
                    ray,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                )));
            }
            Ok(None)
        }
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Cancelled,
            ..
        } => Ok(Some(helpers::stopped_result(
            active_level,
            clock::StopReason::Cancelled,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        ))),
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Budget,
            ..
        } => Ok(Some(helpers::stopped_result(
            active_level,
            clock::StopReason::WorkLimit,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        ))),
        _ => Ok(None),
    }
}

/// Checks in exact `BigRational` arithmetic that there exists `t >= 0` (integral when any ray
/// coordinate moves an integer column) such that `base_vals + t * ray_steps` satisfies every
/// original column bound and linear constraint of `problem`.
fn shifted_point_feasible(
    problem: &problem::Problem,
    base_vals: &[number::Rational],
    ray_steps: &[i128],
) -> bool {
    if base_vals.len() != problem.columns().len() || ray_steps.len() != problem.columns().len() {
        return false;
    }
    let big_base: Vec<num_rational::BigRational> = base_vals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let big_ray: Vec<num_rational::BigRational> = ray_steps
        .iter()
        .map(|&step| num_rational::BigRational::from_integer(num_bigint::BigInt::from(step)))
        .collect();

    let mut prime_bounds = Vec::with_capacity(problem.columns().len());
    for (cid, col) in problem.columns().iter() {
        let Some(x0) = big_base.get(cid.slot()) else {
            return false;
        };
        let dr = ray_steps.get(cid.slot()).copied().unwrap_or(0);
        if dr == 0 && col.integrality() == problem::column::Integrality::Integer && !x0.is_integer()
        {
            return false;
        }
        prime_bounds.push((col.lower().finite(), col.upper().finite()));
    }

    let one = number::Rational::one();
    let mut rows = Vec::with_capacity(problem.constraints().len());
    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            return false;
        };
        rows.push(milp_lp::MirrorRow {
            terms: lin
                .terms()
                .iter()
                .map(|&(col, coeff)| (col.slot(), coeff))
                .collect(),
            range: Some(lin.range()),
            scale: one.clone(),
        });
    }

    lp_recession::shifted_point_feasible(&prime_bounds, &rows, &big_base, &big_ray)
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
