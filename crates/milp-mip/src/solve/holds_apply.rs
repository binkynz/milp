//! Exact problem-level lowering of settled lexicographic objective holds into row bounds.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::model::{column, level, problem, row, value};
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
        if let Some(whole) = limit.as_i128() {
            let Some(rhs_i128) = whole.checked_sub(listed.offset()) else {
                return Err(holds::HoldError::Overflow);
            };
            let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow)?;
            apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
            continue;
        }

        // Exact fractional hold `c^T x + offset <= p / q` scales cleanly to
        // `(q * c)^T x <= p - q * offset` whenever all scaled terms and RHS fit in `i64`;
        // otherwise fall back to `ceil` relaxation.
        let big = limit.to_big_rational();
        let scaled_row = big.denom().to_i128().and_then(|q| {
            let p = big.numer().to_i128()?;
            let rhs_128 = q
                .checked_mul(listed.offset())
                .and_then(|qo| p.checked_sub(qo))?;
            let rhs_64 = i64::try_from(rhs_128).ok()?;
            let terms: Option<Vec<(column::Id, i64)>> = obj
                .terms()
                .iter()
                .map(|&(col, coeff)| {
                    i128::from(coeff)
                        .checked_mul(q)
                        .and_then(|v| i64::try_from(v).ok())
                        .map(|c64| (col, c64))
                })
                .collect();
            terms.map(|t| (t, rhs_64))
        });
        if let Some((scaled_terms, scaled_rhs)) = scaled_row {
            rows.push(row::Row::at_most(
                scaled_terms,
                scaled_rhs,
                row::Origin::Level(*hold_level),
            ));
            continue;
        }

        let ceil_big = big.ceil().to_integer();
        let Some(limit_i128) = ceil_big.to_i128() else {
            return Err(holds::HoldError::Overflow);
        };
        let Some(rhs_i128) = limit_i128.checked_sub(listed.offset()) else {
            return Err(holds::HoldError::Overflow);
        };
        let rhs_i64 = i64::try_from(rhs_i128).map_err(|_| holds::HoldError::Overflow)?;
        apply_rhs_to_level_row(&mut rows, listed, obj.terms(), rhs_i64, *hold_level)?;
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
) -> Result<number::Rational, holds::HoldError> {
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
        level::Rule::Tolerance {
            numerator,
            denominator,
        } if denominator > 0 => {
            let big = val.to_big_rational();
            let abs_big = if big.is_negative() {
                -big.clone()
            } else {
                big.clone()
            };
            let slack_big = (abs_big.numer() * BigInt::from(numerator))
                / (abs_big.denom() * BigInt::from(denominator));
            Ok(number::Rational::from_big(
                big + num_rational::BigRational::from_integer(slack_big),
            ))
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
