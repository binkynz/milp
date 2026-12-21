//! Per-row local common-denominator exact verification for wide rational candidate vectors.

use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_exact::{decimal, number, rational};

use crate::raw;

fn check_abort(abort: Option<&AtomicBool>) -> Result<(), super::Violation> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
        return Err(super::Violation::Aborted);
    }

    Ok(())
}

fn decimal_scaled_pow10(dec: &decimal::Decimal, extra_exp: i32) -> Option<num_bigint::BigInt> {
    if dec.is_zero() {
        return Some(num_bigint::BigInt::zero());
    }
    let total_exp = dec.exponent().checked_add(extra_exp)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    let mant = dec.mantissa();
    if exp_u32 == 0 {
        return Some(mant);
    }
    if exp_u32 <= 18
        && let Some(pow) = 10_i64.checked_pow(exp_u32)
    {
        return Some(mant * pow);
    }

    Some(mant * num_bigint::BigInt::from(10_u32).pow(exp_u32))
}

fn common_terms_denom<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<num_bigint::BigInt, super::Violation> {
    let num_columns = point.len();
    let mut common_den = num_bigint::BigInt::one();
    for (idx, (col, coeff)) in terms.enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        let Some(x) = point.get(*col) else {
            return Err(super::Violation::UnknownColumn {
                column: *col,
                num_columns,
            });
        };
        if coeff.is_zero() || x.is_zero() || x.is_integer() {
            continue;
        }
        if let Some((_, d)) = x.as_ratio_i128() {
            let d_big = num_bigint::BigInt::from(d);
            if !(&common_den % &d_big).is_zero() {
                common_den = rational::Rational::lcm(&common_den, &d_big);
            }
        } else {
            let r = x.to_big_rational();
            let d = r.denom();
            if !(&common_den % d).is_zero() {
                common_den = rational::Rational::lcm(&common_den, d);
            }
        }
    }

    Ok(common_den)
}

fn accumulate_scaled_dot_local<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    point: &[number::Rational],
    common_den: &num_bigint::BigInt,
    shift_exp: i32,
    abort: Option<&AtomicBool>,
) -> Result<Option<num_bigint::BigInt>, super::Violation> {
    let num_columns = point.len();
    let mut acc = num_bigint::BigInt::zero();
    for (idx, (col, coeff)) in terms.enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        let Some(x) = point.get(*col) else {
            return Err(super::Violation::UnknownColumn {
                column: *col,
                num_columns,
            });
        };
        if coeff.is_zero() || x.is_zero() {
            continue;
        }
        let Some(scaled_c) = decimal_scaled_pow10(coeff, shift_exp) else {
            return Ok(None);
        };
        let sx = if let Some(n) = x.as_i128() {
            common_den * n
        } else if let Some((n, d)) = x.as_ratio_i128() {
            (common_den / d) * n
        } else {
            let r = x.to_big_rational();
            (common_den / r.denom()) * r.numer()
        };
        if let Some(c_i64) = scaled_c.to_i64() {
            acc += sx * c_i64;
        } else {
            acc += sx * scaled_c;
        }
    }

    Ok(Some(acc))
}

pub(super) fn check_raw_scaled_bigint(
    model: &raw::RawModel,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<Vec<number::Rational>, super::Violation> {
    let num_columns = point.len();

    for (r_idx, row) in model.rows.iter().enumerate() {
        check_abort(abort)?;
        let min_exp = row
            .terms
            .iter()
            .filter(|(_, coeff)| !coeff.is_zero())
            .map(|(_, coeff)| coeff.exponent())
            .chain(row.lower.as_ref().map(decimal::Decimal::exponent))
            .chain(row.upper.as_ref().map(decimal::Decimal::exponent))
            .min()
            .unwrap_or(0);
        let shift_exp = (-min_exp).max(0);
        if shift_exp > 36 {
            super::check_row_rational(r_idx, row, point)?;
            continue;
        }

        let row_den = common_terms_denom(row.terms.iter(), point, abort)?;
        let Some(act_num) =
            accumulate_scaled_dot_local(row.terms.iter(), point, &row_den, shift_exp, abort)?
        else {
            super::check_row_rational(r_idx, row, point)?;
            continue;
        };

        let mut violated = false;
        if let Some(lo_dec) = &row.lower {
            match decimal_scaled_pow10(lo_dec, shift_exp) {
                Some(lo_scaled) => {
                    if act_num < &lo_scaled * &row_den {
                        violated = true;
                    }
                }
                None => violated = true,
            }
        }
        if !violated && let Some(hi_dec) = &row.upper {
            match decimal_scaled_pow10(hi_dec, shift_exp) {
                Some(hi_scaled) => {
                    if act_num > &hi_scaled * &row_den {
                        violated = true;
                    }
                }
                None => violated = true,
            }
        }
        if violated {
            super::check_row_rational(r_idx, row, point)?;
        }
    }

    let mut objectives = Vec::with_capacity(model.objectives.len());
    for obj in &model.objectives {
        check_abort(abort)?;
        let min_exp = obj
            .terms
            .iter()
            .filter(|(_, coeff)| !coeff.is_zero())
            .map(|(_, coeff)| coeff.exponent())
            .chain(std::iter::once(obj.constant.exponent()))
            .min()
            .unwrap_or(0);
        let shift_exp = (-min_exp).max(0);
        let fast = if shift_exp <= 36 {
            let obj_den = common_terms_denom(obj.terms.iter(), point, abort)?;
            if let Some(dot) =
                accumulate_scaled_dot_local(obj.terms.iter(), point, &obj_den, shift_exp, abort)?
                && let Some(const_scaled) = decimal_scaled_pow10(&obj.constant, shift_exp)
                && let Ok(pow_exp) = u32::try_from(shift_exp)
            {
                let row_scale = num_bigint::BigInt::from(10_u32).pow(pow_exp);
                let total_num = dot + const_scaled * &obj_den;
                let total_den = obj_den * row_scale;
                Some(
                    number::Rational::from_bigint_parts(total_num, total_den)
                        .map_err(|_| super::Violation::InvalidDenominator)?,
                )
            } else {
                None
            }
        } else {
            None
        };
        if let Some(val) = fast {
            objectives.push(val);
            continue;
        }
        let mut value = number::Rational::from_decimal(&obj.constant);
        for (col, coeff) in &obj.terms {
            let Some(x) = point.get(*col) else {
                return Err(super::Violation::UnknownColumn {
                    column: *col,
                    num_columns,
                });
            };
            if !coeff.is_zero() && !x.is_zero() {
                value += number::Rational::from_decimal(coeff) * x;
            }
        }
        objectives.push(value);
    }

    Ok(objectives)
}
