//! Shifted ray-lifting primal feasibility certification for unbounded pure-LP rays beyond
//! simplex's finite box clamp.

use milp_core::{clock, domain, invariant, problem, proof};
use milp_exact::number;
use milp_lp::recession as lp_recession;
use milp_model::lp_bridge::{basis, completion, session};

use super::super::helpers;
use crate as search;
use crate::branch::state;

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
    let problem = dispatch.problem;
    let ray_steps = dense_ray_steps(&ray, problem.columns().len())?;
    let Some(rows) = rows_off_ray(problem, &ray_steps)? else {
        return Ok(None);
    };
    let mut relaxed = super::FeasibilityLp::new(dispatch, rows, global_clock)?;

    let out = relaxed.solve(dispatch, work_clock, global_clock)?;
    if let Some(reason) = dispatch.stop_reason(global_clock) {
        return Ok(Some(dispatch.stopped(
            reason,
            None,
            saved_basis,
            global_clock,
        )));
    }
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            let status = search::SolveStatus::Infeasible;
            Ok(Some(dispatch.closed(
                status,
                None,
                saved_basis,
                global_clock,
            )))
        }
        session::LpOutcome::Optimal { .. } if relaxed.vertex_confirmed() => {
            let bundle = state::ProblemBundle::unreduced(relaxed.problem)?;
            let cert_status = helpers::certify_vertex(
                dispatch,
                &relaxed.lp,
                &bundle.kernel_model,
                work_clock,
                global_clock,
            );
            if let Some(reason) = dispatch.stop_reason(global_clock) {
                return Ok(Some(dispatch.stopped(
                    reason,
                    None,
                    saved_basis,
                    global_clock,
                )));
            }
            if let completion::CompletionStatus::OptimalExact { values } = cert_status
                && shifted_point_feasible(problem, &values, &ray_steps)?
            {
                let status = search::SolveStatus::Unbounded;
                return Ok(Some(dispatch.closed(
                    status,
                    Some(ray),
                    saved_basis,
                    global_clock,
                )));
            }
            Ok(None)
        }
        _ => Ok(super::interrupted(&out)
            .map(|reason| dispatch.stopped(reason, None, saved_basis, global_clock))),
    }
}

/// The columns and linear rows of `problem` with every side that `ray_steps` moves away from
/// dropped, or `None` when a row's motion overflows.
fn rows_off_ray(
    problem: &problem::Problem,
    ray_steps: &[i128],
) -> Result<Option<problem::builder::Builder>, search::SearchError> {
    let mut builder = problem::builder::Builder::new();
    for (col_id, col) in problem.columns().iter() {
        let step = ray_step(ray_steps, col_id)?;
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
        builder
            .add_column(relaxed_col)
            .map_err(super::build_error)?;
    }

    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            continue;
        };
        let mut dot_r = Some(0_i128);
        for &(col, coeff) in lin.terms() {
            let step = ray_step(ray_steps, col)?;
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
                .map_err(super::build_error)?;
        }
    }

    Ok(Some(builder))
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
