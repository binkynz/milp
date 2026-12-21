//! Pure-linear recession-cone LP formulation and exact ray verification.
//!
//! Decides unboundedness when an optimum rests on steering stand-ins whose reduced costs push
//! outward, even when no single simplex edge carries the improving ray. Every side of the
//! normalized recession LP (`-1 <= r_j <= 1` on open sides, `0` on closed sides) is finite, so
//! its optimal vertex reconstructs exactly; a negative objective certifies an exact integer
//! recession ray in original coordinates, while a non-negative dual bound proves boundedness.
//!
//! Dantzig (1963). Linear Programming and Extensions. Princeton University Press.

use std::collections::BTreeMap;

use num_traits::{Signed as _, Zero as _};

use milp_core::{clock, domain, scale as core_scale};
use milp_exact::{number, rational};
use milp_simplex::{cert as simplex_cert, policy as simplex_policy, solve as simplex_solve};

use crate::polish;
use crate::reconstruct;
use crate::session;
use crate::verify;

/// Outcome proved by solving the normalized pure-linear recession LP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecessionVerdict {
    /// Exact improving integer ray verified against all linear rows and bounds.
    Ray(crate::LpRay),
    /// Non-negative dual bound proves no improving recession direction exists.
    Bounded,
    /// Neither a ray nor boundedness could be certified before stopping.
    Undecided {
        /// Reason the recession LP stopped short of a proof.
        reason: crate::StopReason,
    },
}

/// Returns `true` when the optimum rests on a steering stand-in side its reduced cost pushes
/// outward.
#[must_use]
pub(crate) fn rests_outward(view: &simplex_solve::solution::View<'_>) -> bool {
    view.ray_candidates().next().is_some() || view.row_ray_candidates().next().is_some()
}

/// Scaled-space `(lower, upper)` bound pair (`None` denotes an open side).
pub type ScaledBounds = (Option<i64>, Option<i64>);

/// Finite normalized recession-cone `(bounds, rows)` tuple returned by `build_recession_model`.
pub type RecessionModel = (Vec<ScaledBounds>, Vec<crate::MirrorRow>);

/// Constructs the finite normalized pure-linear recession cone bounds and homogeneous rows.
#[must_use]
pub(crate) fn build_recession_model(
    prime_bounds: &[ScaledBounds],
    rows: &[crate::MirrorRow],
) -> RecessionModel {
    let bounds: Vec<(Option<i64>, Option<i64>)> = prime_bounds
        .iter()
        .map(|&(lo, hi)| (Some(lo.map_or(-1, |_| 0)), Some(hi.map_or(1, |_| 0))))
        .collect();
    let rec_rows: Vec<crate::MirrorRow> = rows
        .iter()
        .map(|row| crate::MirrorRow {
            terms: row.terms.clone(),
            range: row.range.map(domain::Range::recession),
            scale: row.scale.clone(),
        })
        .collect();

    (bounds, rec_rows)
}

/// Solves the normalized recession LP of `mirror` and returns its optimum as an exact improving
/// ray in original variable coordinates (or `None` when bounded or undecided) alongside the
/// simplex pivots executed on the temporary session.
#[must_use]
pub(crate) fn ray(
    mirror: &crate::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> (Option<crate::LpRay>, u64) {
    let (verdict, pivots) = settle_with_pivots(mirror, policy, budget, cancel, work_clock);
    let ray = match verdict {
        RecessionVerdict::Ray(ray) => Some(ray),
        RecessionVerdict::Bounded | RecessionVerdict::Undecided { .. } => None,
    };
    (ray, pivots)
}

/// Solves the normalized pure-linear recession LP of `mirror` and returns whether an exact
/// improving ray exists, the cone is bounded, or the solve stopped undecided.
#[must_use]
pub fn settle(
    mirror: &crate::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> RecessionVerdict {
    settle_with_pivots(mirror, policy, budget, cancel, work_clock).0
}

/// Solves the normalized pure-linear recession LP of `mirror`, returning both its verdict and the
/// simplex pivots executed on the temporary session.
#[must_use]
pub(crate) fn settle_with_pivots(
    mirror: &crate::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> (RecessionVerdict, u64) {
    if clock::CancelToken::any_cancelled(cancel) {
        return (
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Cancelled,
            },
            0,
        );
    }

    let (bounds, rows) = build_recession_model(mirror.prime_bounds, mirror.rows);
    let Ok((mut sess, col_ids, row_ids)) =
        session::model::rebuild_simplex_session(&bounds, &rows, mirror.objective, policy)
    else {
        return (
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            0,
        );
    };

    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let solved = match sess.solve_with_clock(req, cancel, work_clock) {
        Ok(out) => out,
        Err(_) => {
            return (
                RecessionVerdict::Undecided {
                    reason: crate::StopReason::Aborted,
                },
                sess.counters().pivots,
            );
        }
    };

    let safe_bound = match solved {
        simplex_solve::Outcome::Optimal(view) => match view.safe() {
            Ok(opt) => opt.map(|s| number::Rational::from_value(s.value())),
            Err(_) => {
                return (
                    RecessionVerdict::Undecided {
                        reason: crate::StopReason::Aborted,
                    },
                    sess.counters().pivots,
                );
            }
        },
        simplex_solve::Outcome::Unsolved(unsolved) => {
            let reason = match unsolved.cause {
                simplex_solve::Cause::Cancelled => crate::StopReason::Cancelled,
                simplex_solve::Cause::Budget => crate::StopReason::WorkLimit,
                _ => crate::StopReason::Aborted,
            };
            return (
                RecessionVerdict::Undecided { reason },
                sess.counters().pivots,
            );
        }
        _ => {
            return (
                RecessionVerdict::Undecided {
                    reason: crate::StopReason::Aborted,
                },
                sess.counters().pivots,
            );
        }
    };

    if safe_bound.as_ref().is_some_and(|b| !b.is_negative()) {
        return (RecessionVerdict::Bounded, sess.counters().pivots);
    }

    let mut costs_min = vec![0_i64; bounds.len()];
    for &(slot, coeff) in &mirror.objective.terms {
        if let Some(dst) = costs_min.get_mut(slot) {
            *dst = coeff;
        }
    }
    let ctx = polish::PolishContext {
        target: reconstruct::VerifyTarget {
            prime_bounds: &bounds,
            rows: &rows,
            col_ids: &col_ids,
            row_ids: &row_ids,
            costs_min: &costs_min,
            need_duals: verify::NeedDuals::ScaledOnly,
        },
        mirror: None,
        budget: Some(budget),
    };
    let polish::VerifiedBasis::Optimal { reconstructed, .. } =
        (match polish::verify_or_polish_optimal(&ctx, &mut sess, cancel, work_clock) {
            Ok(v) => v,
            Err(_) => {
                return (
                    RecessionVerdict::Undecided {
                        reason: crate::StopReason::Aborted,
                    },
                    sess.counters().pivots,
                );
            }
        })
    else {
        return (
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            sess.counters().pivots,
        );
    };

    let pivots = sess.counters().pivots;
    let (values, objective) = match reconstructed.primal {
        verify::PrimalCheck::Exact {
            scaled_primals,
            objective_min,
        } => (
            scaled_primals
                .iter()
                .map(number::Rational::to_big_rational)
                .collect::<Vec<_>>(),
            objective_min.to_big_rational(),
        ),
        verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num,
            common_den,
        } => (
            primal_nums
                .into_iter()
                .map(|num| num_rational::BigRational::new(num, common_den.clone()))
                .collect(),
            num_rational::BigRational::new(objective_min_num, common_den),
        ),
    };
    if !objective.is_negative() {
        return (RecessionVerdict::Bounded, pivots);
    }

    let Some(scaled_steps) = rational::Rational::scale_to_primitive_i128(&values) else {
        return (
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            pivots,
        );
    };
    let verdict = match validate_steps_mirror(mirror, scaled_steps) {
        Some(ray) => RecessionVerdict::Ray(ray),
        None => RecessionVerdict::Undecided {
            reason: crate::StopReason::Aborted,
        },
    };
    (verdict, pivots)
}

/// Scans candidate column and row rays from `view` and returns the first verified unscaled
/// [`crate::LpRay`].
pub(crate) fn extract_unbounded_ray_mirror(
    mirror: &crate::MirrorView<'_>,
    view: &simplex_solve::solution::View<'_>,
) -> Result<Option<crate::LpRay>, milp_simplex::session::InvariantError> {
    for (scol, _) in view.ray_candidates() {
        if let Some(cand) = view.ray(scol)?
            && let Some(ray) = validate_and_unscale_ray(mirror, &cand)
        {
            return Ok(Some(ray));
        }
    }
    for (srow, _) in view.row_ray_candidates() {
        if let Some(cand) = view.row_ray(srow)?
            && let Some(ray) = validate_and_unscale_ray(mirror, &cand)
        {
            return Ok(Some(ray));
        }
    }

    Ok(None)
}

/// Maps a simplex [`simplex_cert::Ray`] onto `mirror`'s columns and verifies/unscales it.
#[must_use]
pub(crate) fn validate_and_unscale_ray(
    mirror: &crate::MirrorView<'_>,
    cand: &simplex_cert::Ray,
) -> Option<crate::LpRay> {
    let mut s_to_slot = BTreeMap::new();
    for (slot, &sid) in mirror.col_ids.iter().enumerate() {
        s_to_slot.insert(sid, slot);
    }
    let mut steps = vec![0_i128; mirror.prime_bounds.len()];
    for &(sid, step) in cand.entries() {
        let slot = *s_to_slot.get(&sid)?;
        if let Some(dst) = steps.get_mut(slot) {
            *dst = step;
        }
    }
    validate_steps_mirror(mirror, steps)
}

/// Verifies that integer `steps` form an exact improving recession ray of a pure-linear system.
#[must_use]
pub fn verify_linear_recession_ray(
    bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    obj_terms: &[(usize, i64)],
    steps: &[i128],
) -> bool {
    if steps.len() != bounds.len() || steps.iter().all(|&s| s == 0) {
        return false;
    }
    for (&step, &(lo, hi)) in steps.iter().zip(bounds) {
        if step > 0 && hi.is_some() {
            return false;
        }
        if step < 0 && lo.is_some() {
            return false;
        }
    }
    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut activity = 0_i128;
        for &(slot, coeff) in &row.terms {
            let Some(&s) = steps.get(slot) else {
                return false;
            };
            let Some(prod) = i128::from(coeff).checked_mul(s) else {
                return false;
            };
            let Some(next) = activity.checked_add(prod) else {
                return false;
            };
            activity = next;
        }
        let (lo, hi) = range.bounds();
        if activity < 0 && lo.is_some() {
            return false;
        }
        if activity > 0 && hi.is_some() {
            return false;
        }
    }
    let mut obj_slope = 0_i128;
    for &(slot, coeff) in obj_terms {
        let Some(&s) = steps.get(slot) else {
            return false;
        };
        let Some(prod) = i128::from(coeff).checked_mul(s) else {
            return false;
        };
        let Some(next) = obj_slope.checked_add(prod) else {
            return false;
        };
        obj_slope = next;
    }

    obj_slope < 0
}

/// Unscales verified scaled-space `steps` into an original-coordinate [`crate::LpRay`].
#[must_use]
pub(crate) fn validate_steps_mirror(
    mirror: &crate::MirrorView<'_>,
    steps: Vec<i128>,
) -> Option<crate::LpRay> {
    if !verify_linear_recession_ray(
        mirror.prime_bounds,
        mirror.rows,
        &mirror.objective.terms,
        &steps,
    ) {
        return None;
    }

    let rescale = core_scale::Rescale::new(
        mirror.col_scales.to_vec(),
        vec![mirror.objective.rescale.clone()],
    );
    let rat_steps: Vec<number::Rational> = steps.into_iter().map(number::Rational::from).collect();
    let integral = rescale.unscale_integral_ray(&rat_steps).ok()?;
    let entries: Vec<(crate::Var, i128)> = integral
        .into_iter()
        .enumerate()
        .filter_map(|(idx, s)| {
            (s != 0)
                .then(|| {
                    u32::try_from(idx)
                        .ok()
                        .map(|v| (crate::Var::from_slot(v), s))
                })
                .flatten()
        })
        .collect();
    if entries.is_empty() {
        return None;
    }

    Some(crate::LpRay::new(entries))
}

/// Checks whether there exists `t >= 0` such that `base_vals + t * ray_scaled` satisfies every
/// bound in `prime_bounds` and every row range in `rows`.
#[must_use]
pub fn shifted_point_feasible(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    base_vals: &[num_rational::BigRational],
    ray_scaled: &[num_rational::BigRational],
) -> bool {
    if base_vals.len() != prime_bounds.len() || ray_scaled.len() != prime_bounds.len() {
        return false;
    }
    let mut min_t = num_rational::BigRational::zero();
    for ((&(lo_opt, hi_opt), x0), dr) in prime_bounds.iter().zip(base_vals).zip(ray_scaled) {
        if !advance_min_t(lo_opt, hi_opt, x0, dr, &mut min_t) {
            return false;
        }
    }
    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut act0 = num_rational::BigRational::zero();
        let mut act_r = num_rational::BigRational::zero();
        for &(slot, coeff) in &row.terms {
            if coeff == 0 {
                continue;
            }
            let (Some(x0), Some(dr)) = (base_vals.get(slot), ray_scaled.get(slot)) else {
                return false;
            };
            let c_big = num_bigint::BigInt::from(coeff);
            act0 += x0 * &c_big;
            act_r += dr * c_big;
        }
        let (lo_opt, hi_opt) = range.bounds();
        if !advance_min_t(lo_opt, hi_opt, &act0, &act_r, &mut min_t) {
            return false;
        }
    }

    !min_t.is_negative()
}

fn advance_min_t(
    lo_opt: Option<i64>,
    hi_opt: Option<i64>,
    base: &num_rational::BigRational,
    slope: &num_rational::BigRational,
    min_t: &mut num_rational::BigRational,
) -> bool {
    if slope.is_positive() {
        if hi_opt.is_some() {
            return false;
        }
        if let Some(lo) = lo_opt {
            let lo_r = num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo));
            if *base < lo_r {
                let req = (lo_r - base) / slope;
                if req > *min_t {
                    *min_t = req;
                }
            }
        }
    } else if slope.is_negative() {
        if lo_opt.is_some() {
            return false;
        }
        if let Some(hi) = hi_opt {
            let hi_r = num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi));
            if *base > hi_r {
                let req = (base - hi_r) / (-slope);
                if req > *min_t {
                    *min_t = req;
                }
            }
        }
    } else {
        if let Some(lo) = lo_opt
            && *base < num_rational::BigRational::from_integer(num_bigint::BigInt::from(lo))
        {
            return false;
        }
        if let Some(hi) = hi_opt
            && *base > num_rational::BigRational::from_integer(num_bigint::BigInt::from(hi))
        {
            return false;
        }
    }

    true
}
