//! Exact improving rays of unbounded LPs that no single edge of the steered optimum's basis
//! carries.
//!
//! An unboxed side enters the simplex as a 2^53 steering stand-in, so an unbounded LP ends at an
//! optimum resting on stand-ins its reduced costs push outward. Most such optima leave one
//! nonbasic whose edge is a ray, but a ray may need several nonbasics to move together, as
//! `x = y = t` does for free `x, y` held by `-3 <= x - y <= 1`. The recession LP
//! `min c·r` over the LP's recession cone, normalized by `-1 <= r_j <= 1` on each side left open,
//! decides it: every side of it is finite, so its optimum reconstructs exactly, and a negative
//! optimum is an improving ray, verified exactly against the LP before it is returned.
//!
//! Dantzig (1963). Linear Programming and Extensions. Princeton University Press.

use std::sync::atomic::AtomicBool;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::{clock, domain};
use milp_exact::{integer, rational};
use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

use crate::lp;
use crate::lp::verify_exact as ve;

/// Returns `true` when the optimum rests on a stand-in side its reduced cost pushes outward.
pub(crate) fn rests_outward(view: &simplex_solve::solution::View<'_>) -> bool {
    view.ray_candidates().next().is_some() || view.row_ray_candidates().next().is_some()
}

/// Solves the recession LP of `mirror` and returns its optimum as an exact improving ray of
/// `mirror`, or `None` when the optimum is zero or the solve or its verification fails.
pub(crate) fn ray(
    mirror: &lp::session::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&AtomicBool>,
    work_clock: &mut clock::DetClock,
) -> Option<lp::LpRay> {
    let bounds: Vec<(Option<i64>, Option<i64>)> = mirror
        .prime_bounds
        .iter()
        .map(|&(lo, hi)| (Some(lo.map_or(-1, |_| 0)), Some(hi.map_or(1, |_| 0))))
        .collect();
    let rows: Vec<lp::session::MirrorRow> = mirror
        .rows
        .iter()
        .map(|row| lp::session::MirrorRow {
            terms: row.terms.clone(),
            range: row.range.map(cone_range),
            scale: row.scale.clone(),
        })
        .collect();
    let (mut sess, col_ids, row_ids) =
        lp::build::rebuild_simplex_session(&bounds, &rows, mirror.objective, policy).ok()?;
    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let solved = sess.solve_with_clock(req, cancel, work_clock).ok()?;
    if !matches!(solved, simplex_solve::Outcome::Optimal(_)) {
        return None;
    }

    let mut costs_min = vec![0_i64; bounds.len()];
    for &(slot, coeff) in &mirror.objective.terms {
        if let Some(dst) = costs_min.get_mut(slot) {
            *dst = coeff;
        }
    }
    let ctx = lp::verify::PolishContext {
        target: lp::verify::VerifyTarget {
            prime_bounds: &bounds,
            rows: &rows,
            col_ids: &col_ids,
            row_ids: &row_ids,
            costs_min: &costs_min,
            need_duals: ve::NeedDuals::ScaledOnly,
        },
        mirror: None,
        base_policy: policy,
    };
    let lp::verify::VerifiedBasis::Optimal { reconstructed, .. } =
        lp::verify::verify_or_polish_optimal(&ctx, &mut sess, cancel, work_clock).ok()?
    else {
        return None;
    };
    let (values, objective) = match reconstructed.primal {
        ve::PrimalCheck::Exact {
            scaled_primals,
            objective_min,
        } => (
            scaled_primals
                .iter()
                .map(|value| value.to_big_rational())
                .collect::<Vec<_>>(),
            objective_min.to_big_rational(),
        ),
        ve::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num,
            common_den,
        } => (
            primal_nums
                .into_iter()
                .map(|num| BigRational::new(num, common_den.clone()))
                .collect(),
            BigRational::new(objective_min_num, common_den),
        ),
    };
    if !objective.is_negative() {
        return None;
    }

    lp::session::validate_steps_mirror(mirror, integral(&values)?)
}

// The cone's side of a row range: each finite side at zero, an open side left open.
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
