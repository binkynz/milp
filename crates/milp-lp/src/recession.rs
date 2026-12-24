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

use milp_core::{clock, domain, exec, invariant, scale as core_scale};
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
pub(crate) fn ray(
    mirror: &crate::MirrorView<'_>,
    engine: (simplex_policy::SimplexPolicy, &exec::Execution),
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<(Option<crate::LpRay>, u64), crate::LpError> {
    let (verdict, pivots) = settle_with_pivots(mirror, engine, budget, cancel, work_clock)?;
    let ray = match verdict {
        RecessionVerdict::Ray(ray) => Some(ray),
        RecessionVerdict::Bounded | RecessionVerdict::Undecided { .. } => None,
    };
    Ok((ray, pivots))
}

/// Solves the normalized pure-linear recession LP of `mirror` and returns whether an exact
/// improving ray exists, the cone is bounded, or the solve stopped undecided.
///
/// An engine fault is logged and reported as undecided; [`try_settle`] returns it.
#[must_use]
pub fn settle(
    mirror: &crate::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> RecessionVerdict {
    try_settle(mirror, policy, budget, cancel, work_clock).unwrap_or(RecessionVerdict::Undecided {
        reason: crate::StopReason::Aborted,
    })
}

/// Solves the normalized pure-linear recession LP of `mirror` as [`settle`] does, failing with
/// [`crate::LpError::Invariant`] when an engine or scaling invariant breaks.
pub fn try_settle(
    mirror: &crate::MirrorView<'_>,
    policy: simplex_policy::SimplexPolicy,
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<RecessionVerdict, crate::LpError> {
    let engine = (policy, &exec::Execution::Inline);
    let (verdict, _) = settle_with_pivots(mirror, engine, budget, cancel, work_clock)?;
    Ok(verdict)
}

/// Solves the normalized pure-linear recession LP of `mirror`, returning both its verdict and the
/// simplex pivots executed on the temporary session.
pub(crate) fn settle_with_pivots(
    mirror: &crate::MirrorView<'_>,
    engine: (simplex_policy::SimplexPolicy, &exec::Execution),
    budget: simplex_solve::Budget,
    cancel: Option<&clock::CancelToken>,
    work_clock: &mut clock::DetClock,
) -> Result<(RecessionVerdict, u64), crate::LpError> {
    if clock::CancelToken::any_cancelled(cancel) {
        return Ok((
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Cancelled,
            },
            0,
        ));
    }

    let (policy, execution) = engine;
    let (bounds, rows) = build_recession_model(mirror.prime_bounds, mirror.rows);
    let rebuilt = session::model::rebuild_simplex_session(&bounds, &rows, mirror.objective, policy);
    let Some((mut sess, col_ids, row_ids)) = crate::recoverable(rebuilt)? else {
        return Ok((
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            0,
        ));
    };
    sess.set_execution(execution.clone());

    let req = simplex_solve::Request::new(budget)
        .with_bound(simplex_policy::BoundEvaluationPolicy::Asked);
    let solved = sess
        .solve_with_clock(req, cancel, work_clock)
        .map_err(crate::map_simplex_solve_err)?;

    let safe_bound = match solved {
        simplex_solve::Outcome::Optimal(view) => view
            .safe()
            .map_err(crate::map_simplex_invariant_err)?
            .map(|s| number::Rational::from_value(s.value())),
        simplex_solve::Outcome::Unsolved(unsolved) => {
            let reason = match unsolved.cause {
                simplex_solve::Cause::Cancelled => crate::StopReason::Cancelled,
                simplex_solve::Cause::Budget => crate::StopReason::WorkLimit,
                _ => crate::StopReason::Aborted,
            };
            return Ok((
                RecessionVerdict::Undecided { reason },
                sess.counters().pivots,
            ));
        }
        _ => {
            return Ok((
                RecessionVerdict::Undecided {
                    reason: crate::StopReason::Aborted,
                },
                sess.counters().pivots,
            ));
        }
    };

    if safe_bound.as_ref().is_some_and(|b| !b.is_negative()) {
        return Ok((RecessionVerdict::Bounded, sess.counters().pivots));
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
    let polished = polish::verify_or_polish_optimal(&ctx, &mut sess, cancel, work_clock);
    let Some(polish::VerifiedBasis::Optimal { reconstructed, .. }) = crate::recoverable(polished)?
    else {
        return Ok((
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            sess.counters().pivots,
        ));
    };

    let pivots = sess.counters().pivots;
    let (values, objective) = match reconstructed.primal.into_scaled()? {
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
        return Ok((RecessionVerdict::Bounded, pivots));
    }

    let Some(scaled_steps) = rational::Rational::scale_to_primitive_i128(&values) else {
        return Ok((
            RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted,
            },
            pivots,
        ));
    };
    let verdict = match validate_steps_mirror(mirror, scaled_steps)? {
        Some(ray) => RecessionVerdict::Ray(ray),
        None => RecessionVerdict::Undecided {
            reason: crate::StopReason::Aborted,
        },
    };
    Ok((verdict, pivots))
}

/// Scans candidate column and row rays from `view` and returns the first verified unscaled
/// [`crate::LpRay`].
pub(crate) fn extract_unbounded_ray_mirror(
    mirror: &crate::MirrorView<'_>,
    view: &simplex_solve::solution::View<'_>,
) -> Result<Option<crate::LpRay>, crate::LpError> {
    for (scol, _) in view.ray_candidates() {
        if let Some(cand) = view.ray(scol).map_err(crate::map_simplex_invariant_err)?
            && let Some(ray) = validate_and_unscale_ray(mirror, &cand)?
        {
            return Ok(Some(ray));
        }
    }
    for (srow, _) in view.row_ray_candidates() {
        if let Some(cand) = view
            .row_ray(srow)
            .map_err(crate::map_simplex_invariant_err)?
            && let Some(ray) = validate_and_unscale_ray(mirror, &cand)?
        {
            return Ok(Some(ray));
        }
    }

    Ok(None)
}

/// Maps a simplex [`simplex_cert::Ray`] onto `mirror`'s columns and verifies/unscales it.
pub(crate) fn validate_and_unscale_ray(
    mirror: &crate::MirrorView<'_>,
    cand: &simplex_cert::Ray,
) -> Result<Option<crate::LpRay>, invariant::Error> {
    let mut s_to_slot = BTreeMap::new();
    for (slot, &sid) in mirror.col_ids.iter().enumerate() {
        s_to_slot.insert(sid, slot);
    }
    let mut steps = vec![0_i128; mirror.prime_bounds.len()];
    for &(sid, step) in cand.entries() {
        let Some(&slot) = s_to_slot.get(&sid) else {
            return Ok(None);
        };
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

fn ray_entry(idx: usize, step: i128) -> Result<Option<(crate::Var, i128)>, invariant::Error> {
    if step == 0 {
        return Ok(None);
    }
    let slot =
        u32::try_from(idx).map_err(|_| invariant::Error::engine(&"recession::ray_var_overflow"))?;
    Ok(Some((crate::Var::from_slot(slot), step)))
}

/// Unscales verified scaled-space `steps` into an original-coordinate [`crate::LpRay`].
///
/// Returns `Ok(None)` when the ray is invalid or its unscaled integer entry exceeds `i128`
/// (`ScaleError::Unrepresentable`). Structural scaling mismatches and variable-index overflows
/// return an engine [`invariant::Error`].
pub(crate) fn validate_steps_mirror(
    mirror: &crate::MirrorView<'_>,
    steps: Vec<i128>,
) -> Result<Option<crate::LpRay>, invariant::Error> {
    if !verify_linear_recession_ray(
        mirror.prime_bounds,
        mirror.rows,
        &mirror.objective.terms,
        &steps,
    ) {
        return Ok(None);
    }

    let rescale = core_scale::Rescale::new(
        mirror.col_scales.to_vec(),
        vec![mirror.objective.rescale.clone()],
    );
    let rat_steps: Vec<number::Rational> = steps.into_iter().map(number::Rational::from).collect();
    let integral = match rescale.unscale_integral_ray(&rat_steps) {
        Ok(values) => values,
        Err(core_scale::ScaleError::Unrepresentable { .. }) => return Ok(None),
        Err(core_scale::ScaleError::ColumnCountMismatch { .. }) => {
            return Err(invariant::Error::engine(&"recession::ray_column_mismatch"));
        }
        Err(core_scale::ScaleError::ZeroScale { .. }) => {
            return Err(invariant::Error::engine(&"recession::ray_zero_scale"));
        }
        Err(
            core_scale::ScaleError::InvalidModel(_)
            | core_scale::ScaleError::Aborted
            | core_scale::ScaleError::TriviallyInfeasible { .. }
            | core_scale::ScaleError::InvalidSnapDigits { .. }
            | core_scale::ScaleError::ShiftOverflow
            | core_scale::ScaleError::Domain(_)
            | core_scale::ScaleError::ObjectiveIndexOutOfRange { .. }
            | core_scale::ScaleError::InvalidHoldRule
            | core_scale::ScaleError::ZeroObjectiveScale,
        ) => return Err(invariant::Error::engine(&"recession::ray_scale_error")),
        Err(_) => {
            return Err(invariant::Error::engine(
                &"recession::ray_scale_error_other",
            ));
        }
    };
    let mut entries = Vec::new();
    for (idx, s) in integral.into_iter().enumerate() {
        if let Some(entry) = ray_entry(idx, s)? {
            entries.push(entry);
        }
    }
    if entries.is_empty() {
        return Ok(None);
    }

    Ok(Some(crate::LpRay::new(entries)))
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

#[cfg(test)]
mod tests {
    use milp_core::{clock, invariant, raw, scale as core_scale};
    use milp_exact::number;
    use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

    use crate::recession;

    fn test_objective(terms: Vec<(usize, i64)>) -> crate::MirrorObjective {
        crate::MirrorObjective {
            sense: crate::LpSense::Minimize,
            terms,
            rescale: core_scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::from(1_i128),
                number::Rational::from(0_i128),
            ),
        }
    }

    #[test]
    fn validate_steps_mirror_maps_unrepresentable_ray_to_none() {
        let prime_bounds = [(Some(0), None), (Some(0), None)];
        let objective = test_objective(vec![(0, -1), (1, -1)]);
        let huge = num_bigint::BigInt::from(1_u8) << 130_u32;
        let tiny_scale = number::Rational::from_bigint_parts(num_bigint::BigInt::from(1_u8), huge)
            .expect("positive huge denominator");
        let col_scales = [tiny_scale, number::Rational::from(1_i128)];
        let mirror = crate::MirrorView {
            prime_bounds: &prime_bounds,
            rows: &[],
            objective: &objective,
            col_scales: &col_scales,
            col_ids: &[],
        };

        assert_eq!(
            recession::validate_steps_mirror(&mirror, vec![1, 1]),
            Ok(None)
        );
    }

    #[test]
    fn validate_steps_mirror_errors_on_column_count_mismatch() {
        let prime_bounds = [(Some(0), None)];
        let objective = test_objective(vec![(0, -1)]);
        let col_scales = [
            number::Rational::from(1_i128),
            number::Rational::from(1_i128),
        ];
        let mirror = crate::MirrorView {
            prime_bounds: &prime_bounds,
            rows: &[],
            objective: &objective,
            col_scales: &col_scales,
            col_ids: &[],
        };

        let err = recession::validate_steps_mirror(&mirror, vec![1]).unwrap_err();
        assert_eq!(err.origin(), invariant::Origin::Engine);
        assert_eq!(err.at(), "recession::ray_column_mismatch");
    }

    #[test]
    fn try_settle_returns_the_fault_settle_reports_as_undecided() {
        let prime_bounds = [(Some(0), None)];
        let objective = test_objective(vec![(0, -1)]);
        let col_scales = [
            number::Rational::from(1_i128),
            number::Rational::from(1_i128),
        ];
        let mirror = crate::MirrorView {
            prime_bounds: &prime_bounds,
            rows: &[],
            objective: &objective,
            col_scales: &col_scales,
            col_ids: &[],
        };
        let policy = simplex_policy::SimplexPolicy::default();
        let budget = simplex_solve::Budget::new(simplex_solve::Pivots::new(1_000));
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        let err = recession::try_settle(&mirror, policy, budget, None, &mut clk).unwrap_err();
        let fault = err.engine_fault().expect("typed payload");
        assert_eq!(fault.origin(), invariant::Origin::Engine);
        assert_eq!(fault.at(), "recession::ray_column_mismatch");

        assert_eq!(
            recession::settle(&mirror, policy, budget, None, &mut clk),
            recession::RecessionVerdict::Undecided {
                reason: crate::StopReason::Aborted
            }
        );
    }

    #[test]
    fn validate_steps_mirror_errors_on_zero_column_scale() {
        let prime_bounds = [(Some(0), None)];
        let objective = test_objective(vec![(0, -1)]);
        let col_scales = [number::Rational::from(0_i128)];
        let mirror = crate::MirrorView {
            prime_bounds: &prime_bounds,
            rows: &[],
            objective: &objective,
            col_scales: &col_scales,
            col_ids: &[],
        };

        let err = recession::validate_steps_mirror(&mirror, vec![1]).unwrap_err();
        assert_eq!(err.origin(), invariant::Origin::Engine);
        assert_eq!(err.at(), "recession::ray_zero_scale");
    }

    #[test]
    fn ray_entry_errors_on_u32_slot_overflow() {
        assert_eq!(recession::ray_entry(0, 0), Ok(None));
        assert_eq!(
            recession::ray_entry(3, -5),
            Ok(Some((crate::Var::from_slot(3), -5)))
        );
        if let Some(overflow_idx) = usize::try_from(u32::MAX)
            .ok()
            .and_then(|max| max.checked_add(1))
        {
            let err = recession::ray_entry(overflow_idx, 1).unwrap_err();
            assert_eq!(err.origin(), invariant::Origin::Engine);
            assert_eq!(err.at(), "recession::ray_var_overflow");
        }
    }

    #[test]
    fn validate_steps_mirror_returns_unscaled_ray() {
        let prime_bounds = [(Some(0), None), (Some(0), None)];
        let objective = test_objective(vec![(0, -1)]);
        let col_scales = [
            number::Rational::from(2_i128),
            number::Rational::from(3_i128),
        ];
        let mirror = crate::MirrorView {
            prime_bounds: &prime_bounds,
            rows: &[],
            objective: &objective,
            col_scales: &col_scales,
            col_ids: &[],
        };

        let ray = recession::validate_steps_mirror(&mirror, vec![4, 3])
            .unwrap()
            .unwrap();
        assert_eq!(
            ray.entries(),
            &[(crate::Var::from_slot(0), 2), (crate::Var::from_slot(1), 1)]
        );
    }
}
