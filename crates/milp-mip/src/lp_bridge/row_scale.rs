//! Exact binary-shift and denominator-clearing rational row integerization.
//!
//! Scales rational cutting planes and reduced rows cleanly into checked
//! `i64` coefficients and conservative outward integer ranges within
//! [`domain::COEFFICIENT_LIMIT`] and [`domain::BOUND_LIMIT`].

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::domain;
use milp_core::problem::column;

use crate::policy;

/// Failures encountered when scaling a rational inequality into integer LP form.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ScaleError {
    /// Scaled row had no nonzero integer coefficients.
    #[error("scaled constraint contains no nonzero coefficients")]
    EmptyRow,
    /// Common integer multiplier exceeded `2^max_shift` or overflowed `i64`.
    #[error("rational row scaling exceeded binary shift ceiling {max_shift}")]
    MultiplierTooLarge {
        /// Configured shift ceiling.
        max_shift: u8,
    },
    /// At least one integerized coefficient exceeded `domain::COEFFICIENT_LIMIT`.
    #[error("integerized row coefficient exceeded domain coefficient limit")]
    CoefficientOverflow,
    /// Resulting endpoint violated `domain::Bounds` limits.
    #[error("integerized row bound exceeded domain limits")]
    RangeOverflow,
}

/// Exact integerized constraint ready to append to a simplex relaxation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledRow {
    /// Nonzero `(column, coefficient)` pairs within `domain::COEFFICIENT_LIMIT`.
    pub terms: Vec<(column::Id, i64)>,
    /// Conservative integer [`domain::Range`] preserving validity.
    pub range: domain::Range,
    /// Positive multiplier applied to clear denominators.
    pub multiplier: BigInt,
}

/// Scales rational linear terms and optional `(lower, upper)` bounds into exact
/// integer `i64` coefficients paired with an outward integer [`domain::Range`].
pub fn scale_rational_row(
    terms: &[(column::Id, BigRational)],
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
    max_shift: policy::ShiftCap,
) -> Result<ScaledRow, ScaleError> {
    let mut lcm_den = BigInt::from(1_u8);
    for (_, coeff) in terms {
        if !coeff.is_zero() {
            lcm_den = big_lcm(&lcm_den, coeff.denom());
        }
    }
    if let Some(lo) = lower {
        lcm_den = big_lcm(&lcm_den, lo.denom());
    }
    if let Some(hi) = upper {
        lcm_den = big_lcm(&lcm_den, hi.denom());
    }

    let max_mult = BigInt::from(1_u8) << usize::from(max_shift.get());
    let mut int_coeffs: Vec<(column::Id, BigInt)> = Vec::with_capacity(terms.len());
    let mut coeff_gcd = BigInt::from(0_u8);
    for &(col, ref q) in terms {
        if q.is_zero() {
            continue;
        }
        let num = q.numer() * (&lcm_den / q.denom());
        coeff_gcd = big_gcd(&coeff_gcd, &num.abs());
        int_coeffs.push((col, num));
    }
    if int_coeffs.is_empty() || coeff_gcd.is_zero() {
        return Err(ScaleError::EmptyRow);
    }

    // Reduce common integer factor cleanly while keeping scaled multiplier exact.
    let eff_mult_num = &lcm_den;
    let common_scale_gcd = big_gcd(eff_mult_num, &coeff_gcd);
    let final_div = if common_scale_gcd > BigInt::from(1_u8) {
        common_scale_gcd
    } else {
        coeff_gcd.clone()
    };

    let effective_multiplier = &lcm_den;
    if effective_multiplier > &(&max_mult * &final_div) {
        return Err(ScaleError::MultiplierTooLarge {
            max_shift: max_shift.get(),
        });
    }

    let mut out_terms = Vec::with_capacity(int_coeffs.len());
    for (col, scaled) in int_coeffs {
        let reduced = &scaled / &coeff_gcd;
        let val_i128 = reduced.to_i128().ok_or(ScaleError::CoefficientOverflow)?;
        if !domain::Coefficient::admits(val_i128) {
            return Err(ScaleError::CoefficientOverflow);
        }
        let coeff_i64 = i64::try_from(val_i128).map_err(|_| ScaleError::CoefficientOverflow)?;
        if coeff_i64 != 0 {
            out_terms.push((col, coeff_i64));
        }
    }
    if out_terms.is_empty() {
        return Err(ScaleError::EmptyRow);
    }

    let lo_i64 = match lower {
        Some(lo) => {
            let scaled = (lo * BigRational::from_integer(lcm_den.clone()))
                / BigRational::from_integer(coeff_gcd.clone());
            let floored = floor_rational(&scaled);
            let v128 = floored.to_i128().ok_or(ScaleError::RangeOverflow)?;
            if !domain::Bounds::admits(v128) {
                return Err(ScaleError::RangeOverflow);
            }
            Some(i64::try_from(v128).map_err(|_| ScaleError::RangeOverflow)?)
        }
        None => None,
    };
    let hi_i64 = match upper {
        Some(hi) => {
            let scaled = (hi * BigRational::from_integer(lcm_den.clone()))
                / BigRational::from_integer(coeff_gcd.clone());
            let ceiled = ceil_rational(&scaled);
            let v128 = ceiled.to_i128().ok_or(ScaleError::RangeOverflow)?;
            if !domain::Bounds::admits(v128) {
                return Err(ScaleError::RangeOverflow);
            }
            Some(i64::try_from(v128).map_err(|_| ScaleError::RangeOverflow)?)
        }
        None => None,
    };

    let range = match (lo_i64, hi_i64) {
        (Some(l), Some(h)) => {
            domain::Range::between(l, h).map_err(|_| ScaleError::RangeOverflow)?
        }
        (Some(l), None) => domain::Range::AtLeast(l),
        (None, Some(h)) => domain::Range::AtMost(h),
        (None, None) => return Err(ScaleError::RangeOverflow),
    };

    Ok(ScaledRow {
        terms: out_terms,
        range,
        multiplier: lcm_den,
    })
}

fn big_gcd(a: &BigInt, b: &BigInt) -> BigInt {
    let mut x = a.abs();
    let mut y = b.abs();
    while !y.is_zero() {
        let r = &x % &y;
        x = y;
        y = r;
    }

    x
}

fn big_lcm(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::from(0_u8);
    }
    let g = big_gcd(a, b);

    (a / g) * b
}

fn floor_rational(q: &BigRational) -> BigInt {
    let (numer, denom) = (q.numer(), q.denom());
    let (quot, _) = div_rem_euclid(numer, denom);

    quot
}

fn ceil_rational(q: &BigRational) -> BigInt {
    let (numer, denom) = (q.numer(), q.denom());
    let (quot, rem) = div_rem_euclid(numer, denom);
    if rem.is_zero() {
        quot
    } else {
        quot + BigInt::from(1_u8)
    }
}

fn div_rem_euclid(numer: &BigInt, denom: &BigInt) -> (BigInt, BigInt) {
    let mut q = numer / denom;
    let mut r = numer % denom;
    if r.is_negative() {
        if denom.is_positive() {
            q -= BigInt::from(1_u8);
            r += denom;
        } else {
            q += BigInt::from(1_u8);
            r -= denom;
        }
    }

    (q, r)
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::domain;
    use milp_core::problem::column;

    use crate::lp_bridge::row_scale;
    use crate::policy;

    #[test]
    fn rational_row_clears_denominators_and_reduces_by_gcd() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let q = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));

        // 1/2 x0 + 1/3 x1 <= 5/6  ==>  3 x0 + 2 x1 <= 5
        let scaled = row_scale::scale_rational_row(
            &[(x0, q(1, 2)), (x1, q(1, 3))],
            None,
            Some(&q(5, 6)),
            policy::ShiftCap::const_clamped(20),
        )
        .unwrap();

        assert_eq!(scaled.terms, vec![(x0, 3), (x1, 2)]);
        assert_eq!(scaled.range, domain::Range::AtMost(5));
    }

    #[test]
    fn shift_ceiling_rejects_excessive_denominators_cleanly() {
        let x0 = column::Id::new(0);
        let q = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));
        let err = row_scale::scale_rational_row(
            &[(x0, q(1, 1024))],
            None,
            Some(&q(1, 1)),
            policy::ShiftCap::const_clamped(5),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            row_scale::ScaleError::MultiplierTooLarge { max_shift: 5 }
        ));
    }
}
