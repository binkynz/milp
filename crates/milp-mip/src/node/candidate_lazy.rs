//! Integer and fractional lazy-family enforcement during exact candidate verification.

use num_traits::ToPrimitive as _;

use milp_core::clock;
use milp_core::model::{row, value};
use milp_core::space::{lazy, point};
use milp_exact::number;

use crate::node::candidate;

pub(crate) fn value_to_rational(val: value::Value) -> number::Rational {
    number::Rational::new(val.numerator(), val.denominator())
        .unwrap_or_else(|_| number::Rational::from(val.numerator()))
}

pub(crate) fn enforce_lazy_families(
    ctx: &candidate::EvaluationContext<'_>,
    values: &mut Vec<number::Rational>,
    separated_out: &mut Vec<(lazy::Id, row::Row)>,
    clock: &mut clock::WorkClock,
) -> Result<bool, candidate::RejectionReason> {
    let mut integral_vec = Vec::with_capacity(values.len());
    let mut all_integral = true;
    for val in values.iter() {
        if let Some(whole) = val.as_i128().and_then(|v| i64::try_from(v).ok()) {
            integral_vec.push(whole);
        } else {
            all_integral = false;
            integral_vec.push(0);
        }
    }

    if !all_integral {
        // Fractional continuous values exist: query Fractional-capable families via `separate`,
        // and check IntegralOnly families only if all their support+owned columns are exact i64.
        let relaxed = point::Relaxed::new(
            values
                .iter()
                .map(|r| {
                    let big = r.to_big_rational();
                    big.numer().to_f64().unwrap_or(0.0) / big.denom().to_f64().unwrap_or(1.0)
                })
                .collect(),
        );
        let mut any_separated = false;
        for family in ctx.model.problem.families().iter() {
            if family.capabilities() == lazy::Capabilities::Fractional {
                let mut rows = Vec::new();
                let mut meter = lazy::Meter::default();
                family.separate(&relaxed, &mut rows, &mut meter);
                candidate::charge_meter(clock, &meter, 1);
                if !rows.is_empty() {
                    any_separated = true;
                    for r in rows {
                        separated_out.push((family.id(), r));
                    }
                }
            }
        }
        if any_separated {
            return Err(candidate::RejectionReason::LazyViolated);
        }

        // For families whose support and owned columns are integral, invoke `check`, attempt
        // `complete` on any rejecting families, and re-verify before accepting. Any `IntegralOnly`
        // family whose support/owned columns are non-integral fails closed.
        let mut int_ready = vec![0_i64; values.len()];
        for (slot, val) in values.iter().enumerate() {
            if let Some(whole) = val.as_i128().and_then(|v| i64::try_from(v).ok())
                && let Some(dst) = int_ready.get_mut(slot)
            {
                *dst = whole;
            }
        }
        let mut cur_point = point::Point::new(int_ready);
        let mut integral_families = Vec::new();
        let mut rejecting_indices = Vec::new();
        for family in ctx.model.problem.families().iter() {
            if clock::CancelToken::flag_cancelled(ctx.limits.cancel) {
                return Err(candidate::RejectionReason::Cancelled);
            }
            let support_owned_integral =
                family
                    .support()
                    .iter()
                    .chain(family.owned().iter())
                    .all(|col| {
                        values
                            .get(col.slot())
                            .and_then(number::Rational::as_i128)
                            .and_then(|v| i64::try_from(v).ok())
                            .is_some()
                    });
            if !support_owned_integral {
                if family.capabilities() == lazy::Capabilities::IntegralOnly {
                    return Err(candidate::RejectionReason::LazyViolated);
                }
                continue;
            }
            let fam_idx = integral_families.len();
            integral_families.push(family);
            let mut meter = lazy::Meter::default();
            let verdict = family.check(&cur_point, &mut meter);
            candidate::charge_meter(clock, &meter, 1);
            if let lazy::Verdict::Violated { rows } = verdict {
                for r in rows {
                    separated_out.push((family.id(), r));
                }
                rejecting_indices.push(fam_idx);
            }
        }
        if rejecting_indices.is_empty() {
            return Ok(false);
        }

        for idx in rejecting_indices {
            let Some(family) = integral_families.get(idx) else {
                return Err(candidate::RejectionReason::LazyViolated);
            };
            let mut meter = lazy::Meter::default();
            let Some(next_point) = family.complete(&cur_point, &mut meter) else {
                candidate::charge_meter(clock, &meter, 1);
                return Err(candidate::RejectionReason::LazyViolated);
            };
            candidate::charge_meter(clock, &meter, 1);
            cur_point = next_point;
        }
        for family in &integral_families {
            let mut meter = lazy::Meter::default();
            let verdict = family.check(&cur_point, &mut meter);
            candidate::charge_meter(clock, &meter, 1);
            if let lazy::Verdict::Violated { rows } = verdict {
                for r in rows {
                    separated_out.push((family.id(), r));
                }
                return Err(candidate::RejectionReason::LazyViolated);
            }
        }
        for (_, cut_row) in separated_out.iter() {
            if !row_holds_i64(cut_row, &cur_point) {
                return Err(candidate::RejectionReason::LazyViolated);
            }
        }
        for family in &integral_families {
            for &col in family.owned() {
                if let Some(v) = cur_point.value(col)
                    && let Some(dst) = values.get_mut(col.slot())
                {
                    *dst = number::Rational::from(v);
                }
            }
        }

        return Ok(true);
    }

    let mut cur_point = point::Point::new(integral_vec);
    let mut rejecting_indices = Vec::new();
    for (idx, family) in ctx.model.problem.families().iter().enumerate() {
        if clock::CancelToken::flag_cancelled(ctx.limits.cancel) {
            return Err(candidate::RejectionReason::Cancelled);
        }
        let mut meter = lazy::Meter::default();
        let verdict = family.check(&cur_point, &mut meter);
        candidate::charge_meter(clock, &meter, 1);
        if let lazy::Verdict::Violated { rows } = verdict {
            for r in rows {
                separated_out.push((family.id(), r));
            }
            rejecting_indices.push(idx);
        }
    }

    if rejecting_indices.is_empty() {
        return Ok(false);
    }

    let families: Vec<_> = ctx.model.problem.families().iter().collect();
    for idx in rejecting_indices {
        let Some(family) = families.get(idx) else {
            return Err(candidate::RejectionReason::LazyViolated);
        };
        let mut meter = lazy::Meter::default();
        let Some(next_point) = family.complete(&cur_point, &mut meter) else {
            candidate::charge_meter(clock, &meter, 1);
            return Err(candidate::RejectionReason::LazyViolated);
        };
        candidate::charge_meter(clock, &meter, 1);
        cur_point = next_point;
    }

    // Re-verify all registered lazy families and all previously emitted violated rows.
    for family in &families {
        let mut meter = lazy::Meter::default();
        let verdict = family.check(&cur_point, &mut meter);
        candidate::charge_meter(clock, &meter, 1);
        if let lazy::Verdict::Violated { rows } = verdict {
            for r in rows {
                separated_out.push((family.id(), r));
            }
            return Err(candidate::RejectionReason::LazyViolated);
        }
    }
    for (_, cut_row) in separated_out.iter() {
        if !row_holds_i64(cut_row, &cur_point) {
            return Err(candidate::RejectionReason::LazyViolated);
        }
    }

    *values = cur_point
        .values()
        .iter()
        .copied()
        .map(number::Rational::from)
        .collect();

    Ok(true)
}

fn row_holds_i64(r: &row::Row, pt: &point::Point) -> bool {
    let mut act = 0_i128;
    for &(col, coeff) in r.terms() {
        let Some(v) = pt.value(col) else {
            return false;
        };
        let Some(term) = i128::from(coeff).checked_mul(i128::from(v)) else {
            return false;
        };
        let Some(next) = act.checked_add(term) else {
            return false;
        };
        act = next;
    }

    r.domain_range().contains(act)
}
