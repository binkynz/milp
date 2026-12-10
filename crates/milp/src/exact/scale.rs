//! Lossless LCM/GCD linear row clearing into coprime exact `i64` coefficients and bounds.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::{integer, number, rational as exact_rational};

use crate::exact;

/// Normalized exact integer linear constraint cleared from fractional rational or decimal inputs.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledRow<K> {
    /// Combined non-zero coprime `(key, coeff)` entries sorted in ascending `K` order.
    pub terms: Vec<(K, i64)>,
    /// Scaled inclusive integer lower bound, if any.
    pub lower: Option<i64>,
    /// Scaled inclusive integer upper bound, if any.
    pub upper: Option<i64>,
}

/// Clears fractional [`exact::Rational`] terms and bounds of `lower <= a^T x <= upper` into coprime
/// `i64` integer form within exact solver domain limits (`±2^46` coefficients, `±2^53` bounds).
pub fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
) -> Result<ScaledRow<K>, exact::ScalingError> {
    scale_rational_row_with_scale(terms, lower, upper).map(|(row, _)| row)
}

/// Clears fractional [`exact::Decimal`] terms and bounds of `lower <= a^T x <= upper` into coprime `i64`
/// integer form.
pub fn scale_decimal_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, exact::Decimal)>,
    lower: Option<exact::Decimal>,
    upper: Option<exact::Decimal>,
) -> Result<ScaledRow<K>, exact::ScalingError> {
    scale_rational_row(
        terms.into_iter().map(|(k, d)| (k, d.to_rational())),
        lower.map(|d| d.to_rational()),
        upper.map(|d| d.to_rational()),
    )
}

pub(crate) fn scale_rational_row_with_scale<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
) -> Result<(ScaledRow<K>, number::Rational), exact::ScalingError> {
    if let (Some(lo), Some(hi)) = (&lower, &upper)
        && lo > hi
    {
        return Err(exact::ScalingError::CrossedRange);
    }

    let mut combined: BTreeMap<K, BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big(),
            None => coeff.into_big(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }
    if combined.is_empty() {
        return Err(exact::ScalingError::EmptyTerms);
    }

    let lower_big = lower.map(exact::Rational::into_big);
    let upper_big = upper.map(exact::Rational::into_big);
    let common_den = exact_rational::Rational::common_denom(
        combined
            .values()
            .chain(lower_big.as_ref())
            .chain(upper_big.as_ref()),
    );

    let scaled_terms: Vec<(K, BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, exact_rational::Rational::scale_to(&v, &common_den)))
        .collect();
    let scaled_lo = lower_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));
    let scaled_hi = upper_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));

    let mut gcd = BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    if let Some(lo) = &scaled_lo {
        gcd = integer::gcd_bigint(&gcd, lo);
    }
    if let Some(hi) = &scaled_hi {
        gcd = integer::gcd_bigint(&gcd, hi);
    }
    let divisor = if gcd.is_zero() { BigInt::one() } else { gcd };
    let factor = number::Rational::from_big(BigRational::new(common_den, divisor.clone()));

    let mut terms_i64 = Vec::with_capacity(scaled_terms.len());
    for (key, val) in scaled_terms {
        let reduced = val / &divisor;
        let coeff = reduced.to_i64().ok_or(exact::ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(exact::ScalingError::OutOfRange);
        }
        if coeff != 0 {
            terms_i64.push((key, coeff));
        }
    }
    if terms_i64.is_empty() {
        return Err(exact::ScalingError::EmptyTerms);
    }

    let lower_i64 = scaled_lo
        .map(|v| checked_bound_i64(&(v / &divisor)))
        .transpose()?;
    let upper_i64 = scaled_hi
        .map(|v| checked_bound_i64(&(v / &divisor)))
        .transpose()?;

    Ok((
        ScaledRow {
            terms: terms_i64,
            lower: lower_i64,
            upper: upper_i64,
        },
        factor,
    ))
}

fn checked_bound_i64(val: &BigInt) -> Result<i64, exact::ScalingError> {
    let as_i128 = val.to_i128().ok_or(exact::ScalingError::OutOfRange)?;
    if !domain::Bounds::admits(as_i128) {
        return Err(exact::ScalingError::OutOfRange);
    }

    i64::try_from(as_i128).map_err(|_| exact::ScalingError::OutOfRange)
}
