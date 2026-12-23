//! Shifted ray-lifting primal feasibility certification for unbounded pure-LP rays beyond
//! simplex's finite box clamp.

use std::sync::Arc;

use milp_core::{clock, domain, invariant, problem, proof};
use milp_exact::number;
use milp_lp::recession as lp_recession;
use milp_model::lp_bridge::{basis, completion, direct, session};
use milp_model::policy;
use milp_presolve::record as presolve_record;
use milp_simplex::solve as simplex_solve;

use super::super::helpers;
use crate::branch::state;
use crate::{self as search, root_cuts};

/// Proves primal feasibility when every feasible point lies beyond simplex's `±2^53` box clamp by
/// solving the zero-objective LP over sides where `ray` is stationary and lifting any exact
/// vertex `x0` along `ray` (`x0 + t * ray`, `t >= 0`) to satisfy all original bounds and rows.
pub(super) fn prove_feasibility_along_ray(
    dispatch: &super::super::Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<Option<super::super::PureLpResult>, search::SearchError> {
    let super::super::Dispatch {
        problem,
        active_level,
        mip_policy,
        execution,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let ray_steps = dense_ray_steps(&ray, problem.columns().len())?;

    let mut builder = problem::builder::Builder::new();
    let map_build_err = |err: problem::builder::Error| {
        search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
    };
    for (col_id, col) in problem.columns().iter() {
        let step = ray_step(&ray_steps, col_id)?;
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
            let step = ray_step(&ray_steps, col)?;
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
    rel_lp.set_execution(execution.clone());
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
        session::LpOutcome::Infeasible { verified: true, .. } => {
            Ok(Some(super::super::PureLpResult {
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
            }))
        }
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
                && shifted_point_feasible(problem, &values, &ray_steps)?
            {
                return Ok(Some(super::unbounded_pure_lp_result(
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

/// Scatters `ray` over `num_cols` columns, failing loudly when it steps along an unknown column.
fn dense_ray_steps(ray: &proof::Ray, num_cols: usize) -> Result<Vec<i128>, invariant::Error> {
    let mut ray_steps = vec![0_i128; num_cols];
    for &(col, step) in ray.entries() {
        *ray_steps.get_mut(col.slot()).ok_or_else(|| {
            invariant::Error::new(&"pure_lp::feasibility::shifted::dense_ray_steps")
        })? = step;
    }

    Ok(ray_steps)
}

/// Returns the step of `col` in the dense `ray_steps`.
fn ray_step(ray_steps: &[i128], col: problem::column::Id) -> Result<i128, invariant::Error> {
    ray_steps
        .get(col.slot())
        .copied()
        .ok_or_else(|| invariant::Error::new(&"pure_lp::feasibility::shifted::ray_step"))
}

/// Checks in exact `BigRational` arithmetic that there exists `t >= 0` (integral when any ray
/// coordinate moves an integer column) such that `base_vals + t * ray_steps` satisfies every
/// original column bound and linear constraint of `problem`.
fn shifted_point_feasible(
    problem: &problem::Problem,
    base_vals: &[number::Rational],
    ray_steps: &[i128],
) -> Result<bool, invariant::Error> {
    if base_vals.len() != problem.columns().len() || ray_steps.len() != problem.columns().len() {
        return Ok(false);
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
            return Ok(false);
        };
        let dr = ray_step(ray_steps, cid)?;
        if dr == 0 && col.integrality() == problem::column::Integrality::Integer && !x0.is_integer()
        {
            return Ok(false);
        }
        prime_bounds.push((col.lower().finite(), col.upper().finite()));
    }

    let one = number::Rational::one();
    let mut rows = Vec::with_capacity(problem.constraints().len());
    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            return Ok(false);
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

    Ok(lp_recession::shifted_point_feasible(
        &prime_bounds,
        &rows,
        &big_base,
        &big_ray,
    ))
}

#[cfg(test)]
mod tests {
    use milp_core::{problem, proof};

    #[test]
    fn dense_ray_steps_fails_loudly_for_a_step_outside_the_problem() {
        let ray = proof::Ray::new(vec![
            (problem::column::Id::new(0), 3),
            (problem::column::Id::new(2), -4),
        ]);
        assert_eq!(super::dense_ray_steps(&ray, 3), Ok(vec![3, 0, -4]));

        let err = super::dense_ray_steps(&ray, 2).unwrap_err();
        assert_eq!(err.at(), "pure_lp::feasibility::shifted::dense_ray_steps");
    }

    #[test]
    fn ray_step_fails_loudly_for_a_column_without_a_step() {
        let steps = [0_i128, -4];
        assert_eq!(super::ray_step(&steps, problem::column::Id::new(1)), Ok(-4));

        let err = super::ray_step(&steps, problem::column::Id::new(2)).unwrap_err();
        assert_eq!(err.at(), "pure_lp::feasibility::shifted::ray_step");
    }
}
