//! Exact problem-level lowering of settled lexicographic objective holds into row bounds.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::model::{column, level, problem, row, value};
use milp_core::{domain, scale};
use milp_exact::number;

use crate::solve::holds;

pub(super) fn apply_exact_holds_to_problem(
    problem: &problem::MipProblem,
    held: &[(level::Id, number::Rational)],
) -> Result<problem::MipProblem, holds::HoldError> {
    if held.is_empty() {
        return Ok(problem.clone());
    }

    let mut rows: Vec<row::Row> = problem.rows().iter().map(|(_, r)| r.clone()).collect();

    for (hold_level, limit) in held {
        let Some(listed) = problem.objectives().level(*hold_level) else {
            continue;
        };
        let Some(obj) = problem.objectives().objective(listed.objective()) else {
            continue;
        };
        if obj.terms().is_empty() {
            continue;
        }
        if let Some(grid) = listed.grid().filter(|&g| g > 0) {
            if let Some(whole) = limit.as_i128()
                && whole % grid == 0
            {
                let Some(rhs_i128) = whole.checked_sub(listed.offset()) else {
                    return Err(holds::HoldError::Overflow);
                };
                let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow)?;
                apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            } else {
                let big = limit.to_big_rational();
                let grid_big = BigInt::from(grid);
                let grid_rat = num_rational::BigRational::from_integer(grid_big.clone());
                let tightened_big = (big / grid_rat).floor().to_integer() * grid_big;
                let rhs_big = tightened_big - BigInt::from(listed.offset());
                let Some(rhs_i64) = rhs_big.to_i64() else {
                    return Err(holds::HoldError::Overflow);
                };
                if !domain::Bounds::admits(i128::from(rhs_i64)) {
                    return Err(holds::HoldError::Overflow);
                }
                apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            }
            continue;
        }

        if let Some(whole) = limit.as_i128() {
            let Some(rhs_i128) = whole.checked_sub(listed.offset()) else {
                return Err(holds::HoldError::Overflow);
            };
            let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow)?;
            apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            continue;
        }

        // Exact non-integral hold `c^T x + offset <= p / q` (`q > 1`) when no integer objective
        // lattice exists: scale `(q * c)^T x <= p - q * offset`, verifying coefficient, RHS, and
        // clipped row activity limits.
        let big = limit.to_big_rational();
        let Some((scaled_terms, scaled_rhs)) =
            scale_fractional_hold_row(problem.columns(), obj.terms(), listed.offset(), &big)
        else {
            return Err(holds::HoldError::Overflow);
        };
        rows.push(row::Row::at_most(
            scaled_terms,
            scaled_rhs,
            row::Origin::Level(*hold_level),
        ));
    }

    let mut next = problem::MipProblem::new(
        problem.columns().clone(),
        row::Rows::new(rows),
        problem.indicators().clone(),
        problem.objectives().clone(),
        problem.tie().clone(),
        problem.priorities().clone(),
        problem.annotations().clone(),
    );
    if !problem.families().is_empty() {
        next = next
            .with_families(problem.families().clone())
            .map_err(|_| holds::HoldError::InvalidState)?;
    }

    Ok(next)
}

fn scale_fractional_hold_row(
    columns: &column::Columns,
    terms: &[(column::Id, i64)],
    offset: i128,
    limit: &num_rational::BigRational,
) -> Option<(Vec<(column::Id, i64)>, i64)> {
    let q = limit.denom().to_i128()?;
    let p = limit.numer().to_i128()?;
    let rhs_128 = q.checked_mul(offset).and_then(|qo| p.checked_sub(qo))?;
    if !domain::Bounds::admits(rhs_128) {
        return None;
    }
    let scaled_rhs = i64::try_from(rhs_128).ok()?;

    let mut scaled_terms = Vec::with_capacity(terms.len());
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let scaled = i128::from(coeff).checked_mul(q)?;
        if !domain::Coefficient::admits(scaled) {
            return None;
        }
        let c64 = i64::try_from(scaled).ok()?;
        scaled_terms.push((col, c64));
    }

    if !clipped_activity_within_bound_limit(columns, &scaled_terms, scaled_rhs) {
        return None;
    }

    Some((scaled_terms, scaled_rhs))
}

fn clipped_activity_within_bound_limit(
    columns: &column::Columns,
    terms: &[(column::Id, i64)],
    upper_rhs: i64,
) -> bool {
    let mut act_lower: Option<i128> = Some(0);
    let mut act_upper: Option<i128> = Some(0);
    for &(col_id, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(col) = columns.get(col_id) else {
            return false;
        };
        let coeff_128 = i128::from(coeff);
        let lo_term = match col.lower() {
            column::Side::Finite(l) => match coeff_128.checked_mul(i128::from(l)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let hi_term = match col.upper() {
            column::Side::Finite(u) => match coeff_128.checked_mul(i128::from(u)) {
                Some(v) => Some(v),
                None => return false,
            },
            column::Side::Free => None,
        };
        let (min_contrib, max_contrib) = if coeff > 0 {
            (lo_term, hi_term)
        } else {
            (hi_term, lo_term)
        };
        act_lower = match (act_lower, min_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
        act_upper = match (act_upper, max_contrib) {
            (Some(acc), Some(t)) => match acc.checked_add(t) {
                Some(sum) => Some(sum),
                None => return false,
            },
            _ => None,
        };
    }

    let rhs_128 = i128::from(upper_rhs);
    let clipped_upper = act_upper.map_or(rhs_128, |hi| hi.min(rhs_128));

    act_lower.is_none_or(domain::Bounds::admits) && domain::Bounds::admits(clipped_upper)
}

fn apply_rhs_to_level_row(
    rows: &mut Vec<row::Row>,
    listed: &level::Level,
    obj_terms: &[(column::Id, i64)],
    rhs_i64: i64,
    hold_level: level::Id,
) -> Result<(), holds::HoldError> {
    if let Some(row_id) = listed.row()
        && let Some(existing) = rows.get_mut(row_id.slot())
    {
        let (cur_lo, cur_hi) = existing.bounds();
        let new_hi = cur_hi.map_or(rhs_i64, |u| u.min(rhs_i64));
        let updated = match cur_lo {
            Some(lo) => {
                if lo > new_hi {
                    return Err(holds::HoldError::Infeasible);
                }
                row::Row::between(existing.terms().to_vec(), lo, new_hi, existing.origin())
                    .map_err(|_| holds::HoldError::Overflow)?
            }
            None => row::Row::at_most(existing.terms().to_vec(), new_hi, existing.origin()),
        };
        *existing = updated;
    } else {
        rows.push(row::Row::at_most(
            obj_terms.to_vec(),
            rhs_i64,
            row::Origin::Level(hold_level),
        ));
    }

    Ok(())
}

pub(super) fn apply_rule_rational(
    rule: level::Rule,
    val: &number::Rational,
    rescale: Option<&scale::ObjectiveRescale>,
) -> Result<number::Rational, holds::HoldError> {
    if let Some(obj_rescale) = rescale {
        return obj_rescale
            .hold_limit(rule, val)
            .map_err(|_| holds::HoldError::InvalidState);
    }
    if let Some((num, den)) = val.as_ratio_i128()
        && let Some(core_val) = value::Value::ratio(num, den)
        && let Ok(held_val) = rule.hold(core_val)
    {
        return Ok(value_to_rational(held_val));
    }
    match rule {
        level::Rule::Exact => Ok(val.clone()),
        level::Rule::Absolute { amount } if amount >= 0 => {
            Ok(val.clone() + number::Rational::from(amount))
        }
        level::Rule::AbsoluteRatio {
            numerator,
            denominator,
        } if numerator >= 0 && denominator > 0 => {
            let slack = number::Rational::new(numerator, denominator)
                .map_err(|_| holds::HoldError::InvalidState)?;

            Ok(val.clone() + slack)
        }
        level::Rule::Tolerance {
            numerator,
            denominator,
        } if denominator > 0 => {
            if numerator == 0 || val.is_zero() {
                return Ok(val.clone());
            }
            let big = val.to_big_rational();
            let abs_big = if big.is_negative() {
                -big.clone()
            } else {
                big.clone()
            };
            let ratio =
                num_rational::BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
            Ok(number::Rational::from_big(big + abs_big * ratio))
        }
        _ => Err(holds::HoldError::InvalidState),
    }
}

pub(super) fn rational_to_core_value_ceil(r: &number::Rational) -> value::Value {
    if let Some((n, d)) = r.as_ratio_i128()
        && let Some(v) = value::Value::ratio(n, d)
    {
        return v;
    }
    let ceil_big = r.to_big_rational().ceil().to_integer();
    let clamped = ceil_big.to_i128().unwrap_or_else(|| {
        if ceil_big.is_negative() {
            i128::MIN
        } else {
            i128::MAX
        }
    });

    value::Value::from(clamped)
}

pub(super) fn value_to_rational(v: value::Value) -> number::Rational {
    if let Some(whole) = v.integral() {
        return number::Rational::from(whole);
    }
    let big =
        num_rational::BigRational::new(BigInt::from(v.numerator()), BigInt::from(v.denominator()));

    number::Rational::from_big(big)
}
