//! Cached common-denominator exact verification for wide rational candidate vectors.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_exact::{decimal, number, rational};

use crate::raw;

const GLOBAL_DEN_EXTRA_BITS_LIMIT: u64 = 128;

enum ScaledCoeff {
    Small(i128),
    Big(num_bigint::BigInt),
}

impl ScaledCoeff {
    fn mul_bigint(&self, rhs: &num_bigint::BigInt) -> num_bigint::BigInt {
        match self {
            ScaledCoeff::Small(0) => num_bigint::BigInt::zero(),
            ScaledCoeff::Small(1) => rhs.clone(),
            ScaledCoeff::Small(-1) => -rhs,
            ScaledCoeff::Small(c) => {
                if rhs.is_one() {
                    num_bigint::BigInt::from(*c)
                } else if let Ok(c_i64) = i64::try_from(*c) {
                    rhs * c_i64
                } else {
                    rhs * num_bigint::BigInt::from(*c)
                }
            }
            ScaledCoeff::Big(c) => {
                if rhs.is_one() {
                    c.clone()
                } else {
                    rhs * c
                }
            }
        }
    }
}

fn check_abort(abort: Option<&AtomicBool>) -> Result<(), super::Violation> {
    if abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
        return Err(super::Violation::Aborted);
    }

    Ok(())
}

fn pow10_bigint(exp: u32) -> num_bigint::BigInt {
    if let Some(pow) = 10_i128.checked_pow(exp) {
        return num_bigint::BigInt::from(pow);
    }

    num_bigint::BigInt::from(10_u32).pow(exp)
}

fn decimal_scaled_pow10(dec: &decimal::Decimal, extra_exp: i32) -> Option<ScaledCoeff> {
    if dec.is_zero() {
        return Some(ScaledCoeff::Small(0));
    }
    let total_exp = dec.exponent().checked_add(extra_exp)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    if let Some(m) = dec.mantissa_i128() {
        if exp_u32 == 0 {
            return Some(ScaledCoeff::Small(m));
        }
        if let Some(pow) = 10_i128.checked_pow(exp_u32)
            && let Some(prod) = m.checked_mul(pow)
        {
            return Some(ScaledCoeff::Small(prod));
        }

        return Some(ScaledCoeff::Big(
            num_bigint::BigInt::from(m) * pow10_bigint(exp_u32),
        ));
    }

    let mant = dec.mantissa();
    if exp_u32 == 0 {
        return Some(ScaledCoeff::Big(mant));
    }

    Some(ScaledCoeff::Big(mant * pow10_bigint(exp_u32)))
}

fn add_scaled_term(acc: &mut num_bigint::BigInt, sx: &num_bigint::BigInt, coeff: ScaledCoeff) {
    match coeff {
        ScaledCoeff::Small(0) => {}
        ScaledCoeff::Small(1) => *acc += sx,
        ScaledCoeff::Small(-1) => *acc -= sx,
        ScaledCoeff::Small(c) => {
            if let Ok(c_i64) = i64::try_from(c) {
                *acc += sx * c_i64;
            } else {
                *acc += sx * num_bigint::BigInt::from(c);
            }
        }
        ScaledCoeff::Big(c) => *acc += sx * c,
    }
}

fn cmp_scaled_rhs(
    act_num: &num_bigint::BigInt,
    coeff: ScaledCoeff,
    den: &num_bigint::BigInt,
) -> Ordering {
    match coeff {
        ScaledCoeff::Small(0) => act_num.cmp(&num_bigint::BigInt::zero()),
        _ => act_num.cmp(&coeff.mul_bigint(den)),
    }
}

fn scale_quotient_by_i128(q: num_bigint::BigInt, n: i128) -> num_bigint::BigInt {
    if n == 1 {
        q
    } else if n == -1 {
        -q
    } else if let Ok(n_i64) = i64::try_from(n) {
        q * n_i64
    } else {
        q * num_bigint::BigInt::from(n)
    }
}

fn scale_rational_to_den(
    x: &number::Rational,
    common_den: &num_bigint::BigInt,
) -> num_bigint::BigInt {
    if x.is_zero() {
        return num_bigint::BigInt::zero();
    }
    if let Some(n) = x.as_i128() {
        return if common_den.is_one() {
            num_bigint::BigInt::from(n)
        } else {
            scale_quotient_by_i128(common_den.clone(), n)
        };
    }
    if x.is_integer() {
        let r = x.to_big_rational();
        return if common_den.is_one() {
            r.into_raw().0
        } else {
            r.numer() * common_den
        };
    }
    if let Some((n, d)) = x.as_ratio_i128() {
        if common_den.to_i128() == Some(d) {
            return num_bigint::BigInt::from(n);
        }
        let q = if let Ok(d_i64) = i64::try_from(d) {
            common_den / d_i64
        } else {
            common_den / num_bigint::BigInt::from(d)
        };

        return scale_quotient_by_i128(q, n);
    }

    let r = x.to_big_rational();
    if r.denom() == common_den {
        r.into_raw().0
    } else {
        (common_den / r.denom()) * r.numer()
    }
}

fn fold_denoms_lcm(
    small_denoms: &BTreeSet<i128>,
    big_denoms: &BTreeSet<num_bigint::BigInt>,
    limit_bits: Option<u64>,
    abort: Option<&AtomicBool>,
) -> Result<Option<num_bigint::BigInt>, super::Violation> {
    let mut common_den = num_bigint::BigInt::one();
    for (idx, &d) in small_denoms.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        if common_den.is_one() {
            common_den = num_bigint::BigInt::from(d);
            continue;
        }
        if common_den.to_i128() == Some(d) {
            continue;
        }
        let d_big = num_bigint::BigInt::from(d);
        if (&common_den % &d_big).is_zero() {
            continue;
        }
        common_den = rational::Rational::lcm(&common_den, &d_big);
        if limit_bits.is_some_and(|limit| common_den.bits() > limit) {
            return Ok(None);
        }
    }

    for (idx, d) in big_denoms.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        if common_den.is_one() {
            common_den = d.clone();
            continue;
        }
        if d == &common_den || (&common_den % d).is_zero() {
            continue;
        }
        common_den = rational::Rational::lcm(&common_den, d);
        if limit_bits.is_some_and(|limit| common_den.bits() > limit) {
            return Ok(None);
        }
    }

    Ok(Some(common_den))
}

fn compute_global_denom(
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<Option<num_bigint::BigInt>, super::Violation> {
    let mut small_denoms = BTreeSet::new();
    let mut big_denoms = BTreeSet::new();
    let mut max_col_bits = 0_u64;

    for (idx, x) in point.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        if x.is_zero() || x.is_integer() {
            continue;
        }
        if let Some((_, d)) = x.as_ratio_i128() {
            let bits = u64::from(128 - d.unsigned_abs().leading_zeros());
            max_col_bits = max_col_bits.max(bits);
            small_denoms.insert(d);
        } else {
            let d = x.to_big_rational().into_raw().1;
            max_col_bits = max_col_bits.max(d.bits());
            big_denoms.insert(d);
        }
    }

    let limit_bits = max_col_bits.saturating_add(GLOBAL_DEN_EXTRA_BITS_LIMIT);
    fold_denoms_lcm(&small_denoms, &big_denoms, Some(limit_bits), abort)
}

fn build_scaled_point(
    point: &[number::Rational],
    global_den: &num_bigint::BigInt,
    abort: Option<&AtomicBool>,
) -> Result<Vec<num_bigint::BigInt>, super::Violation> {
    let mut scaled = Vec::with_capacity(point.len());
    for (idx, x) in point.iter().enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        scaled.push(scale_rational_to_den(x, global_den));
    }

    Ok(scaled)
}

fn common_terms_denom<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<num_bigint::BigInt, super::Violation> {
    let num_columns = point.len();
    let mut small_denoms = BTreeSet::new();
    let mut big_denoms = BTreeSet::new();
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
            small_denoms.insert(d);
        } else {
            let d = x.to_big_rational().into_raw().1;
            big_denoms.insert(d);
        }
    }

    Ok(fold_denoms_lcm(&small_denoms, &big_denoms, None, abort)?
        .unwrap_or_else(num_bigint::BigInt::one))
}

fn terms_are_integer_point<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<bool, super::Violation> {
    let num_columns = point.len();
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
        return Ok(false);
    }

    Ok(true)
}

fn accumulate_scaled_dot_cached<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    scaled_point: &[num_bigint::BigInt],
    shift_exp: i32,
    abort: Option<&AtomicBool>,
) -> Result<Option<num_bigint::BigInt>, super::Violation> {
    let num_columns = scaled_point.len();
    let mut acc = num_bigint::BigInt::zero();
    for (idx, (col, coeff)) in terms.enumerate() {
        if idx & 0xFF == 0 {
            check_abort(abort)?;
        }
        let Some(sx) = scaled_point.get(*col) else {
            return Err(super::Violation::UnknownColumn {
                column: *col,
                num_columns,
            });
        };
        if coeff.is_zero() || sx.is_zero() {
            continue;
        }
        let Some(scaled_c) = decimal_scaled_pow10(coeff, shift_exp) else {
            return Ok(None);
        };
        add_scaled_term(&mut acc, sx, scaled_c);
    }

    Ok(Some(acc))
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
        let sx = scale_rational_to_den(x, common_den);
        add_scaled_term(&mut acc, &sx, scaled_c);
    }

    Ok(Some(acc))
}

fn eval_scaled_terms<'a>(
    terms: &'a [(usize, decimal::Decimal)],
    point: &[number::Rational],
    global_cache: Option<(&'a num_bigint::BigInt, &'a [num_bigint::BigInt])>,
    one: &'a num_bigint::BigInt,
    shift_exp: i32,
    abort: Option<&AtomicBool>,
) -> Result<Option<(num_bigint::BigInt, Cow<'a, num_bigint::BigInt>)>, super::Violation> {
    if let Some((global_den, scaled_point)) = global_cache {
        if !global_den.is_one() && terms_are_integer_point(terms.iter(), point, abort)? {
            let dot = accumulate_scaled_dot_local(terms.iter(), point, one, shift_exp, abort)?;
            return Ok(dot.map(|acc| (acc, Cow::Borrowed(one))));
        }
        let dot = accumulate_scaled_dot_cached(terms.iter(), scaled_point, shift_exp, abort)?;
        return Ok(dot.map(|acc| (acc, Cow::Borrowed(global_den))));
    }

    let local_den = common_terms_denom(terms.iter(), point, abort)?;
    let dot = accumulate_scaled_dot_local(terms.iter(), point, &local_den, shift_exp, abort)?;
    Ok(dot.map(|acc| (acc, Cow::Owned(local_den))))
}

pub(super) fn check_raw_scaled_bigint(
    model: &raw::RawModel,
    point: &[number::Rational],
    abort: Option<&AtomicBool>,
) -> Result<Vec<number::Rational>, super::Violation> {
    check_abort(abort)?;
    let num_columns = point.len();
    let one = num_bigint::BigInt::one();
    let global_cache_owned = match compute_global_denom(point, abort)? {
        Some(global_den) => {
            let scaled_point = build_scaled_point(point, &global_den, abort)?;
            Some((global_den, scaled_point))
        }
        None => None,
    };
    let global_cache = global_cache_owned
        .as_ref()
        .map(|(den, scaled)| (den, scaled.as_slice()));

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

        let Some((act_num, row_den)) =
            eval_scaled_terms(&row.terms, point, global_cache, &one, shift_exp, abort)?
        else {
            super::check_row_rational(r_idx, row, point)?;
            continue;
        };

        let mut violated = false;
        if let Some(lo_dec) = &row.lower {
            match decimal_scaled_pow10(lo_dec, shift_exp) {
                Some(lo_scaled) => {
                    if cmp_scaled_rhs(&act_num, lo_scaled, row_den.as_ref()).is_lt() {
                        violated = true;
                    }
                }
                None => violated = true,
            }
        }
        if !violated && let Some(hi_dec) = &row.upper {
            match decimal_scaled_pow10(hi_dec, shift_exp) {
                Some(hi_scaled) => {
                    if cmp_scaled_rhs(&act_num, hi_scaled, row_den.as_ref()).is_gt() {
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
            if let Some((dot, obj_den)) =
                eval_scaled_terms(&obj.terms, point, global_cache, &one, shift_exp, abort)?
                && let Some(const_scaled) = decimal_scaled_pow10(&obj.constant, shift_exp)
                && let Ok(pow_exp) = u32::try_from(shift_exp)
            {
                let total_num = dot + const_scaled.mul_bigint(obj_den.as_ref());
                let total_den = if pow_exp == 0 {
                    obj_den.into_owned()
                } else {
                    let row_scale = pow10_bigint(pow_exp);
                    if obj_den.is_one() {
                        row_scale
                    } else {
                        obj_den.as_ref() * row_scale
                    }
                };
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

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use milp_exact::{decimal, number};

    use crate::check;
    use crate::check::scaled;
    use crate::raw;

    fn dec(s: &str) -> decimal::Decimal {
        s.parse().unwrap()
    }

    fn naive_objective(obj: &raw::RawObjective, point: &[number::Rational]) -> number::Rational {
        let mut total = number::Rational::from_decimal(&obj.constant);
        for (col, coeff) in &obj.terms {
            total += number::Rational::from_decimal(coeff) * point.get(*col).unwrap();
        }
        total
    }

    #[test]
    fn global_den_handles_shared_denoms_integer_only_rows_and_objectives() {
        let big_den = num_bigint::BigInt::from(1_u32) << 140_u32;
        let x_wide =
            number::Rational::from_bigint_parts(&big_den + 1_u32, big_den.clone()).unwrap();
        let x_same =
            number::Rational::from_bigint_parts((&big_den * 3_u32) + 5_u32, big_den).unwrap();
        let x_div = number::Rational::new(1, 2).unwrap();
        let x_int = number::Rational::from(i128::from(i64::MAX) + 17_i128);
        let point = vec![
            x_wide,
            x_same,
            x_div,
            number::Rational::zero(),
            number::Rational::one(),
            number::Rational::from(-1),
            x_int,
        ];

        assert!(
            scaled::compute_global_denom(&point, None)
                .unwrap()
                .is_some()
        );

        let cols: Vec<_> = (0..point.len())
            .map(|i| {
                raw::RawColumn::new(
                    format!("x{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![
            // Integer-only row (skips multiplying by global_den).
            raw::RawRow::at_least(
                "int_only",
                vec![
                    (3, dec("999")),
                    (4, dec("2")),
                    (5, dec("-3")),
                    (6, dec("1")),
                ],
                dec("9223372036854775823"),
            ),
            // Fractional row exercising matching, divisor, zero, and negative exponents.
            raw::RawRow::at_least(
                "frac",
                vec![
                    (0, dec("1e-20")),
                    (1, dec("0.25")),
                    (2, dec("2")),
                    (3, dec("7.5")),
                ],
                dec("1.75"),
            ),
        ];
        let objs = vec![
            raw::RawObjective::new(
                "obj_int",
                raw::RawSense::Minimize,
                vec![(4, dec("3")), (5, dec("5")), (6, dec("1"))],
                dec("0.5"),
            ),
            raw::RawObjective::new(
                "obj_frac",
                raw::RawSense::Maximize,
                vec![(0, dec("1e-18")), (1, dec("-0.125")), (2, dec("4"))],
                dec("0"),
            ),
        ];
        let model = raw::RawModel::new("shared_den", cols, rows, objs).unwrap();

        let got = check::check_raw(&model, &point, check::CheckMode::Relaxed).unwrap();
        let expected: Vec<_> = model
            .objectives
            .iter()
            .map(|obj| naive_objective(obj, &point))
            .collect();
        assert_eq!(got, expected);

        // Violating the integer-only row by 1 returns RowLower (activity = 9223372036854775829).
        let mut bad_rows = model.rows.clone();
        *bad_rows.get_mut(0).unwrap() = raw::RawRow::at_least(
            "int_only",
            vec![
                (3, dec("999")),
                (4, dec("2")),
                (5, dec("-3")),
                (6, dec("1")),
            ],
            dec("9223372036854775830"),
        );
        let bad_model =
            raw::RawModel::new("shared_den_bad", model.columns, bad_rows, model.objectives)
                .unwrap();
        assert!(matches!(
            check::check_raw(&bad_model, &point, check::CheckMode::Relaxed),
            Err(check::Violation::RowLower(m)) if m.row == 0
        ));
    }

    #[test]
    fn coprime_denominators_trigger_local_fallback() {
        let d1 = num_bigint::BigInt::from(1_u32) << 140_u32;
        let d2 = num_bigint::BigInt::from(3_u32).pow(90);
        let x0 = number::Rational::from_bigint_parts(&d1 + 7_u32, d1).unwrap();
        let x1 = number::Rational::from_bigint_parts(&d2 + 11_u32, d2).unwrap();
        let x2 = number::Rational::from(5);
        let point = vec![x0, x1, x2];

        // lcm(2^140, 3^90) is ~283 bits > max_col_bits (~143) + 128 = 271.
        assert!(
            scaled::compute_global_denom(&point, None)
                .unwrap()
                .is_none()
        );

        let cols: Vec<_> = (0..3)
            .map(|i| {
                raw::RawColumn::new(
                    format!("c{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![
            raw::RawRow::at_most("int_row", vec![(2, dec("2"))], dec("10")),
            raw::RawRow::at_least("only_x0", vec![(0, dec("0.5"))], dec("0.5")),
            raw::RawRow::at_least("both", vec![(0, dec("1")), (1, dec("1"))], dec("2")),
        ];
        let objs = vec![
            raw::RawObjective::new(
                "obj_single",
                raw::RawSense::Minimize,
                vec![(0, dec("1.25"))],
                dec("3"),
            ),
            raw::RawObjective::new(
                "obj_both",
                raw::RawSense::Minimize,
                vec![(0, dec("0.5")), (1, dec("-0.25")), (2, dec("2"))],
                dec("-1.5"),
            ),
        ];
        let model = raw::RawModel::new("coprime_wide", cols, rows, objs).unwrap();

        let got = scaled::check_raw_scaled_bigint(&model, &point, None).unwrap();
        let expected: Vec<_> = model
            .objectives
            .iter()
            .map(|obj| naive_objective(obj, &point))
            .collect();
        assert_eq!(got, expected);

        // Many small coprime primes also trigger local fallback.
        let small_primes: Vec<i128> = vec![
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83,
            89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149,
        ];
        let prime_point: Vec<_> = small_primes
            .iter()
            .map(|&p| number::Rational::new(1, p).unwrap())
            .collect();
        assert!(
            scaled::compute_global_denom(&prime_point, None)
                .unwrap()
                .is_none()
        );

        let mut tight_rows = model.rows.clone();
        *tight_rows.get_mut(2).unwrap() =
            raw::RawRow::at_most("tight", vec![(0, dec("1")), (1, dec("1"))], dec("2"));
        let tight_model =
            raw::RawModel::new("coprime_tight", model.columns, tight_rows, model.objectives)
                .unwrap();
        assert!(matches!(
            scaled::check_raw_scaled_bigint(&tight_model, &point, None),
            Err(check::Violation::RowUpper(m)) if m.row == 2
        ));
    }

    #[test]
    fn handles_wide_decimal_mantissas_i128_overflow_and_negative_exponents() {
        let wide_den = num_bigint::BigInt::from(1_u32) << 132_u32;
        let x0 = number::Rational::from_bigint_parts(&wide_den + 1_u32, wide_den).unwrap();
        let point = vec![
            x0.clone(),
            number::Rational::from(2),
            x0,
            number::Rational::from(3),
        ];

        // 45-digit mantissa (> i128), negative exponent, i128 > i64 mantissa, and overflow after shift.
        let wide_zero_exp = dec("123456789012345678901234567890123456789012345");
        let wide_neg_exp = dec("-987654321098765432109876543210987654321098765e-20");
        let mid_i128 = dec("1234567890123456789012345");
        let overflow_after_shift = dec("1e30");
        assert!(wide_zero_exp.mantissa_i128().is_none());
        assert!(wide_neg_exp.mantissa_i128().is_none());
        assert!(mid_i128.mantissa_i128().is_some());
        assert!(matches!(
            scaled::decimal_scaled_pow10(&overflow_after_shift, 20),
            Some(scaled::ScaledCoeff::Big(_))
        ));
        assert!(matches!(
            scaled::decimal_scaled_pow10(&wide_zero_exp, 0),
            Some(scaled::ScaledCoeff::Big(_))
        ));
        assert!(matches!(
            scaled::decimal_scaled_pow10(&mid_i128, 0),
            Some(scaled::ScaledCoeff::Small(_))
        ));
        assert!(scaled::decimal_scaled_pow10(&dec("1e-5"), 2).is_none());

        let cols: Vec<_> = (0..4)
            .map(|i| {
                raw::RawColumn::new(
                    format!("x{i}"),
                    raw::RawVarKind::Continuous,
                    raw::RawBounds::free(),
                )
            })
            .collect();
        let rows = vec![raw::RawRow::at_least(
            "wide_row",
            vec![
                (0, wide_zero_exp.clone()),
                (1, wide_neg_exp.clone()),
                (2, mid_i128.clone()),
                (3, overflow_after_shift.clone()),
            ],
            dec("0"),
        )];
        let objs = vec![raw::RawObjective::new(
            "wide_obj",
            raw::RawSense::Minimize,
            vec![
                (0, wide_zero_exp),
                (1, wide_neg_exp),
                (2, mid_i128),
                (3, overflow_after_shift),
            ],
            dec("1e-10"),
        )];
        let model = raw::RawModel::new("wide_dec", cols, rows, objs).unwrap();

        let got = check::check_raw(&model, &point, check::CheckMode::Relaxed).unwrap();
        assert_eq!(
            got,
            vec![naive_objective(model.objectives.first().unwrap(), &point)]
        );
    }

    #[test]
    fn respects_abort_flag() {
        let model = raw::RawModel::new(
            "abort_test",
            vec![raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::free(),
            )],
            vec![],
            vec![],
        )
        .unwrap();
        let abort = AtomicBool::new(true);
        assert_eq!(
            scaled::check_raw_scaled_bigint(&model, &[number::Rational::one()], Some(&abort)),
            Err(check::Violation::Aborted)
        );
    }
}
