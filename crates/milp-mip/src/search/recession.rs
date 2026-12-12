//! Exact improving rays of unbounded relaxations that no single edge of the steered optimum's
//! basis carries.
//!
//! An unboxed side enters the LP as a 2^53 steering stand-in, so an unbounded relaxation ends at
//! an optimum resting on stand-ins its reduced costs push outward. A ray may need several
//! nonbasics to move together, as `x = y = t` does for free `x, y` held by `-3 <= x - y <= 1`, and
//! then no edge out of that basis is one. The recession LP `min c·r` over the linear rows'
//! recession cone, normalized by `-1 <= r_j <= 1` on each side left open, decides it: every side
//! of it is finite, its vertex reconstructs exactly, and a negative objective there is a ray,
//! checked exactly against the whole problem before it is returned. Integral data keep the vertex
//! rational, so scaling it gives an integral ray.
//!
//! Dantzig (1963). Linear Programming and Extensions. Princeton University Press.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain, problem, proof};
use milp_exact::{integer, number, rational};

use crate::kernel::model;
use crate::lp_bridge::{completion, direct, session};
use crate::policy;

/// Solves the recession LP of `problem` at `active_level` and returns an exact improving ray, or
/// `None` when its optimum is zero or the solve or its certification fails.
pub(crate) fn ray(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<proof::Ray> {
    let costs = problem
        .objectives()
        .objective(problem.objectives().level(active_level)?.objective())?
        .terms()
        .to_vec();
    let cone = cone(problem, costs.clone())?;
    let km = model::Model::from_problem(&cone).ok()?;
    let lowered = direct::lower_kernel_model(&km).ok()?;
    let mut lp =
        session::LpSession::from_lowered(std::sync::Arc::new(lowered), mip_policy.lp_bridge);
    let request = session::LpRequest::from_policy(&mip_policy.lp_bridge);
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let solved = lp.solve(request, cancel_atomic, clock).ok()?;
    if !matches!(solved, session::LpOutcome::Optimal { .. }) {
        return None;
    }
    let completion::CompletionStatus::OptimalExact { values } =
        completion::certify_lp_vertex_within(&lp, &km, request.work, cancel_atomic, clock)
    else {
        return None;
    };

    let values: Vec<BigRational> = values
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let gain = costs
        .iter()
        .fold(BigRational::zero(), |acc, &(column, cost)| {
            values
                .get(column.slot())
                .map_or(acc.clone(), |value| acc + value * BigInt::from(cost))
        });
    if !gain.is_negative() {
        return None;
    }
    let entries = integral(&values)?
        .into_iter()
        .enumerate()
        .filter(|&(_, step)| step != 0)
        .map(|(slot, step)| Some((problem::column::Id::new(u32::try_from(slot).ok()?), step)))
        .collect::<Option<Vec<_>>>()?;
    let ray = proof::Ray::new(entries);
    ray.check(problem, active_level, &[], &[]).ok()?;

    Some(ray)
}

// The continuous recession cone of `problem`'s linear rows under `costs`: each finite side at
// zero, each open column side at unit distance. Other constraint kinds are left to the final
// exact check.
fn cone(
    problem: &problem::Problem,
    costs: Vec<(problem::column::Id, i64)>,
) -> Option<problem::Problem> {
    let mut builder = problem::builder::Builder::new();
    for (_, column) in problem.columns().iter() {
        let lower = column.lower().finite().map_or(-1, |_| 0);
        let upper = column.upper().finite().map_or(1, |_| 0);
        builder
            .column(
                domain::Bounds::new(lower, upper).ok()?,
                problem::column::Integrality::Continuous,
            )
            .ok()?;
    }
    for (_, constraint) in problem.constraints().iter() {
        if let Some(linear) = constraint.as_linear() {
            builder
                .add_linear_domain(
                    linear.terms().to_vec(),
                    cone_range(linear.range()),
                    constraint.origin(),
                )
                .ok()?;
        }
    }
    let objective = builder.objective(costs).ok()?;
    builder
        .level(problem::objective::Level::new(
            objective,
            0,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .ok()?;

    builder.build().ok()
}

fn cone_range(range: domain::Range) -> domain::Range {
    match range {
        domain::Range::Equal(_) | domain::Range::Between(_) => domain::Range::Equal(0),
        domain::Range::AtLeast(_) => domain::Range::AtLeast(0),
        domain::Range::AtMost(_) => domain::Range::AtMost(0),
    }
}

// The smallest integral multiple of `values`; `None` if it is zero or an entry leaves `i128`.
fn integral(values: &[BigRational]) -> Option<Vec<i128>> {
    let common = rational::Rational::common_denom(values.iter());
    let scaled: Vec<BigInt> = values
        .iter()
        .map(|value| rational::Rational::scale_to(value, &common))
        .collect();
    let divisor = scaled.iter().fold(BigInt::zero(), |acc, value| {
        integer::gcd_bigint(&acc, value)
    });
    if divisor.is_zero() {
        return None;
    }
    scaled
        .iter()
        .map(|value| (value / &divisor).to_i128())
        .collect()
}
