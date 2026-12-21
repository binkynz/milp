//! Exact rational-to-`i64` row, column, and objective clearing and scaling.
//!
//! Reuses [`milp_exact::integer::gcd_bigint`] and [`milp_exact::rational::Rational`] for lossless
//! denominator clearing, outward integerization with binary shift ceilings, and column rescaling
//! for incremental exact LP sessions.

use std::collections::BTreeMap;

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::{domain, scale as core_scale};
use milp_exact::{integer, number, rational as exact_rational};
use milp_simplex::model as simplex_model;

/// Failures encountered when clearing or scaling rational linear expressions into `i64` form.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ScalingError {
    /// Constraint had no non-zero terms after combining duplicates.
    #[error("linear constraint contains no non-zero coefficients")]
    EmptyTerms,
    /// Constraint lower bound strictly exceeded upper bound.
    #[error("constraint lower bound exceeds upper bound")]
    CrossedRange,
    /// Scaled coefficient or bound exceeded exact solver domain limits.
    #[error("scaled coefficient or bound exceeds exact integer domain limits")]
    OutOfRange,
    /// Common denominator multiplier exceeded `2^max_shift`.
    #[error("rational row scaling exceeded binary shift ceiling {max_shift}")]
    MultiplierTooLarge {
        /// Configured binary shift ceiling.
        max_shift: u8,
    },
    /// Constraint has neither finite lower nor finite upper bound.
    #[error("constraint has neither finite lower nor finite upper bound")]
    InfiniteConstraint,
}

/// Optional inclusive lower and upper bound endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EndpointPair<T> {
    /// Optional inclusive lower bound endpoint.
    pub lower: Option<T>,
    /// Optional inclusive upper bound endpoint.
    pub upper: Option<T>,
}

/// Losslessly cleared coprime exact integer linear constraint.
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

/// Outwardly rounded exact integerized constraint bounded by a binary shift ceiling.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShiftedScaledRow<K> {
    /// Non-zero `(key, coefficient)` pairs within `domain::COEFFICIENT_LIMIT`.
    pub terms: Vec<(K, i64)>,
    /// Conservative outward integer [`domain::Range`] preserving validity.
    pub range: domain::Range,
    /// Positive denominator multiplier applied to clear denominators.
    pub multiplier: num_bigint::BigInt,
}

/// Clears fractional [`number::Rational`] terms and bounds of `lower <= a^T x <= upper` into
/// coprime `i64` integer form within exact solver domain limits.
pub fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<ScaledRow<K>, ScalingError> {
    scale_rational_row_with_scale(terms, lower, upper).map(|(row, _)| row)
}

/// Clears fractional [`number::Rational`] terms and bounds into coprime `i64` form, also
/// returning the positive rational multiplier `common_den / gcd` relating scaled to original units.
pub(crate) fn scale_rational_row_with_scale<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<(ScaledRow<K>, number::Rational), ScalingError> {
    if let (Some(lo), Some(hi)) = (&lower, &upper)
        && lo > hi
    {
        return Err(ScalingError::CrossedRange);
    }

    let mut combined: BTreeMap<K, num_rational::BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big_rational(),
            None => coeff.into_big_rational(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }
    if combined.is_empty() {
        return Err(ScalingError::EmptyTerms);
    }

    let lower_big = lower.map(number::Rational::into_big_rational);
    let upper_big = upper.map(number::Rational::into_big_rational);
    let common_den = exact_rational::Rational::common_denom(
        combined
            .values()
            .chain(lower_big.as_ref())
            .chain(upper_big.as_ref()),
    );

    let scaled_terms: Vec<(K, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, exact_rational::Rational::scale_to(&v, &common_den)))
        .collect();
    let scaled_lo = lower_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));
    let scaled_hi = upper_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));

    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    if let Some(lo) = &scaled_lo {
        gcd = integer::gcd_bigint(&gcd, lo);
    }
    if let Some(hi) = &scaled_hi {
        gcd = integer::gcd_bigint(&gcd, hi);
    }
    let divisor = if gcd.is_zero() {
        num_bigint::BigInt::one()
    } else {
        gcd
    };
    let factor =
        number::Rational::from_big(num_rational::BigRational::new(common_den, divisor.clone()));

    let mut terms_i64 = Vec::with_capacity(scaled_terms.len());
    for (key, val) in scaled_terms {
        let reduced = val / &divisor;
        let coeff = reduced.to_i64().ok_or(ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(ScalingError::OutOfRange);
        }
        if coeff != 0 {
            terms_i64.push((key, coeff));
        }
    }
    if terms_i64.is_empty() {
        return Err(ScalingError::EmptyTerms);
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

/// Scales rational linear terms and optional `(lower, upper)` bounds into exact integer `i64`
/// coefficients paired with an outward integer [`domain::Range`], rejecting common multipliers
/// exceeding `2^max_shift`.
pub fn scale_rational_row_outward<K: Copy + Ord>(
    terms: &[(K, num_rational::BigRational)],
    lower: Option<&num_rational::BigRational>,
    upper: Option<&num_rational::BigRational>,
    max_shift: u8,
) -> Result<ShiftedScaledRow<K>, ScalingError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) if lo > hi => return Err(ScalingError::CrossedRange),
        (None, None) => return Err(ScalingError::InfiniteConstraint),
        _ => {}
    }

    let mut combined: BTreeMap<K, num_rational::BigRational> = BTreeMap::new();
    for &(key, ref coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff,
            None => coeff.clone(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }
    if combined.is_empty() {
        return Err(ScalingError::EmptyTerms);
    }

    let mut lcm_den = num_bigint::BigInt::one();
    for coeff in combined.values() {
        lcm_den = integer::lcm_bigint(&lcm_den, coeff.denom());
    }
    if let Some(lo) = lower {
        lcm_den = integer::lcm_bigint(&lcm_den, lo.denom());
    }
    if let Some(hi) = upper {
        lcm_den = integer::lcm_bigint(&lcm_den, hi.denom());
    }

    let max_mult = num_bigint::BigInt::one() << usize::from(max_shift);
    let mut int_coeffs: Vec<(K, num_bigint::BigInt)> = Vec::with_capacity(combined.len());
    let mut coeff_gcd = num_bigint::BigInt::zero();
    for (key, q) in combined {
        let num = q.numer() * (&lcm_den / q.denom());
        coeff_gcd = integer::gcd_bigint(&coeff_gcd, &num);
        int_coeffs.push((key, num));
    }
    if int_coeffs.is_empty() || coeff_gcd.is_zero() {
        return Err(ScalingError::EmptyTerms);
    }

    let common_scale_gcd = integer::gcd_bigint(&lcm_den, &coeff_gcd);
    let final_div = if common_scale_gcd > num_bigint::BigInt::one() {
        common_scale_gcd
    } else {
        coeff_gcd.clone()
    };
    if lcm_den > (&max_mult * &final_div) {
        return Err(ScalingError::MultiplierTooLarge { max_shift });
    }

    let mut out_terms = Vec::with_capacity(int_coeffs.len());
    for (key, scaled) in int_coeffs {
        let reduced = &scaled / &coeff_gcd;
        let val_i128 = reduced.to_i128().ok_or(ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(val_i128) {
            return Err(ScalingError::OutOfRange);
        }
        let coeff_i64 = i64::try_from(val_i128).map_err(|_| ScalingError::OutOfRange)?;
        if coeff_i64 != 0 {
            out_terms.push((key, coeff_i64));
        }
    }
    if out_terms.is_empty() {
        return Err(ScalingError::EmptyTerms);
    }

    let lcm_rat = num_rational::BigRational::from_integer(lcm_den.clone());
    let gcd_rat = num_rational::BigRational::from_integer(coeff_gcd);
    let lo_i64 = lower
        .map(|lo| {
            let scaled = (lo * &lcm_rat) / &gcd_rat;
            checked_bound_i64(&floor_rational(&scaled))
        })
        .transpose()?;
    let hi_i64 = upper
        .map(|hi| {
            let scaled = (hi * &lcm_rat) / &gcd_rat;
            checked_bound_i64(&ceil_rational(&scaled))
        })
        .transpose()?;

    let range = opt_bounds_to_domain_range(lo_i64, hi_i64)?;
    Ok(ShiftedScaledRow {
        terms: out_terms,
        range,
        multiplier: lcm_den,
    })
}

/// Converts optional `(lower, upper)` `i64` bounds into a [`domain::Range`].
pub(crate) fn opt_bounds_to_domain_range(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<domain::Range, ScalingError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo > hi {
                return Err(ScalingError::CrossedRange);
            }
            if lo == hi {
                Ok(domain::Range::Equal(lo))
            } else {
                domain::Range::between(lo, hi).map_err(|_| ScalingError::OutOfRange)
            }
        }
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(ScalingError::InfiniteConstraint),
    }
}

/// Checks optional `(lower, upper)` `i64` bounds into steered [`domain::Bounds`].
pub(crate) fn check_domain_bounds(
    lo: Option<i64>,
    hi: Option<i64>,
) -> Result<domain::Bounds, ScalingError> {
    let lo_ep = match lo {
        Some(v) => domain::Endpoint::finite_checked(v).map_err(|_| ScalingError::OutOfRange)?,
        None => domain::Endpoint::Free,
    };
    let hi_ep = match hi {
        Some(v) => domain::Endpoint::finite_checked(v).map_err(|_| ScalingError::OutOfRange)?,
        None => domain::Endpoint::Free,
    };

    domain::Bounds::steered(lo_ep, hi_ep).map_err(|e| match e {
        domain::DomainError::InvertedBounds { .. } => ScalingError::CrossedRange,
        _ => ScalingError::OutOfRange,
    })
}

/// Builds simplex column steering flags from optional finite `(lower, upper)` bounds.
#[must_use]
pub(crate) fn steering_from_bounds(
    lo: Option<i64>,
    hi: Option<i64>,
) -> simplex_model::column::Steering {
    let lo_role = if lo.is_none() {
        simplex_model::column::SideRole::Steering
    } else {
        simplex_model::column::SideRole::Owned
    };
    let hi_role = if hi.is_none() {
        simplex_model::column::SideRole::Steering
    } else {
        simplex_model::column::SideRole::Owned
    };

    simplex_model::column::Steering::of(lo_role, hi_role)
}

/// Scaled integer bound pair paired with its column scale factor `cs` (`x_scaled = cs * x`).
pub type ScaledColumnBounds = ((Option<i64>, Option<i64>), number::Rational);

/// Scales a column's rational `(lower, upper)` bounds into integer bounds and column scale `cs`
/// such that `x_scaled = cs * x`.
pub(crate) fn scale_col_bounds(
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
) -> Result<ScaledColumnBounds, ScalingError> {
    if let (Some(l), Some(h)) = (lower, upper)
        && l > h
    {
        return Err(ScalingError::CrossedRange);
    }
    if let Some(pair) = try_integer_bounds(lower, upper) {
        return Ok(((pair.lower, pair.upper), number::Rational::one()));
    }
    let lo_big = lower.map(number::Rational::to_big_rational);
    let hi_big = upper.map(number::Rational::to_big_rational);
    let lcm = exact_rational::Rational::common_denom(lo_big.iter().chain(hi_big.iter()));
    let lo_i64 = lo_big
        .as_ref()
        .map(|r| checked_bound_i64(&exact_rational::Rational::scale_to(r, &lcm)))
        .transpose()?;
    let hi_i64 = hi_big
        .as_ref()
        .map(|r| checked_bound_i64(&exact_rational::Rational::scale_to(r, &lcm)))
        .transpose()?;

    Ok((
        (lo_i64, hi_i64),
        number::Rational::from_big(num_rational::BigRational::from_integer(lcm)),
    ))
}

/// Scales a linear objective under `col_scales` into a minimization [`crate::MirrorObjective`].
pub(crate) fn scale_objective(
    sense: crate::LpSense,
    terms: &[(usize, number::Rational)],
    constant: &number::Rational,
    col_scales: &[number::Rational],
) -> Result<crate::MirrorObjective, ScalingError> {
    let mut combined: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(idx, ref c) in terms {
        let cs = col_scales.get(idx).ok_or(ScalingError::OutOfRange)?;
        if cs.is_zero() {
            return Err(ScalingError::OutOfRange);
        }
        if c.is_zero() {
            continue;
        }
        let mut rat = c.to_big_rational() / cs.to_big_rational();
        if sense == crate::LpSense::Maximize {
            rat = -rat;
        }
        let next = match combined.remove(&idx) {
            Some(prev) => prev + rat,
            None => rat,
        };
        if !next.is_zero() {
            combined.insert(idx, next);
        }
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    let (divisor, sigma) = if gcd.is_zero() {
        (num_bigint::BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(num_rational::BigRational::new(common_den, gcd)),
        )
    };

    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let coeff = (val / &divisor).to_i64().ok_or(ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(ScalingError::OutOfRange);
        }
        if coeff != 0 {
            out_terms.push((idx, coeff));
        }
    }

    let obj_rescale = core_scale::ObjectiveRescale::new(sense.to_raw(), sigma, constant.clone());
    Ok(crate::MirrorObjective {
        sense,
        terms: out_terms,
        rescale: obj_rescale,
    })
}

/// Rescales mirror rows containing `col_idx` after multiplying column `col_idx`'s scale by `mult`.
pub(crate) fn rescale_rows_for_col(
    rows: &[crate::MirrorRow],
    col_idx: usize,
    mult: &number::Rational,
) -> Result<Vec<crate::MirrorRow>, ScalingError> {
    let mult_big = mult.to_big_rational();
    let mut out = Vec::with_capacity(rows.len());

    for row in rows {
        if !row.terms.iter().any(|&(c, _)| c == col_idx) {
            out.push(row.clone());
            continue;
        }
        let Some(range) = row.range else {
            out.push(row.clone());
            continue;
        };
        let rat_iter = row.terms.iter().map(|&(c, coeff)| {
            let big = if c == col_idx {
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)) / &mult_big
            } else {
                num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff))
            };
            (c, number::Rational::from_big(big))
        });
        let (lo, hi) = range.bounds();
        let (scaled, extra_factor) = scale_rational_row_with_scale(
            rat_iter,
            lo.map(|v| number::Rational::from(i128::from(v))),
            hi.map(|v| number::Rational::from(i128::from(v))),
        )?;
        let next_range = opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;
        out.push(crate::MirrorRow {
            terms: scaled.terms,
            range: Some(next_range),
            scale: &row.scale * &extra_factor,
        });
    }

    Ok(out)
}

/// Rescales a mirror objective when column `col_idx`'s scale is multiplied by `mult`.
pub(crate) fn rescale_objective_for_col(
    obj: &crate::MirrorObjective,
    col_idx: usize,
    mult: &number::Rational,
) -> Result<crate::MirrorObjective, ScalingError> {
    if !obj.terms.iter().any(|&(c, _)| c == col_idx) {
        return Ok(obj.clone());
    }
    let mult_big = mult.to_big_rational();
    if mult_big.is_zero() {
        return Err(ScalingError::OutOfRange);
    }
    let mut combined: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(c, coeff) in &obj.terms {
        if coeff == 0 {
            continue;
        }
        let big = if c == col_idx {
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff)) / &mult_big
        } else {
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(coeff))
        };
        let next = match combined.remove(&c) {
            Some(prev) => prev + big,
            None => big,
        };
        if !next.is_zero() {
            combined.insert(c, next);
        }
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    let (divisor, extra_sigma) = if gcd.is_zero() {
        (num_bigint::BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(num_rational::BigRational::new(common_den, gcd)),
        )
    };
    let mut next_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let coeff = (val / &divisor).to_i64().ok_or(ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(ScalingError::OutOfRange);
        }
        if coeff != 0 {
            next_terms.push((idx, coeff));
        }
    }
    let next_sigma = obj.rescale.sigma() * &extra_sigma;
    let next_rescale = core_scale::ObjectiveRescale::new(
        obj.rescale.sense(),
        next_sigma,
        obj.rescale.constant().clone(),
    );

    Ok(crate::MirrorObjective {
        sense: obj.sense,
        terms: next_terms,
        rescale: next_rescale,
    })
}

/// Computes `floor(q)` for an exact [`num_rational::BigRational`].
#[must_use]
pub fn floor_rational(q: &num_rational::BigRational) -> num_bigint::BigInt {
    div_rem_euclid(q.numer(), q.denom()).0
}

/// Computes `ceil(q)` for an exact [`num_rational::BigRational`].
#[must_use]
pub fn ceil_rational(q: &num_rational::BigRational) -> num_bigint::BigInt {
    let (quot, rem) = div_rem_euclid(q.numer(), q.denom());
    if rem.is_zero() {
        quot
    } else {
        quot + num_bigint::BigInt::one()
    }
}

/// Euclidean `(quotient, remainder)` with `0 <= remainder < |denom|` for positive `denom`.
#[must_use]
pub(crate) fn div_rem_euclid(
    numer: &num_bigint::BigInt,
    denom: &num_bigint::BigInt,
) -> (num_bigint::BigInt, num_bigint::BigInt) {
    let mut q = numer / denom;
    let mut r = numer % denom;
    if r.is_negative() {
        if denom.is_positive() {
            q -= num_bigint::BigInt::one();
            r += denom;
        } else {
            q += num_bigint::BigInt::one();
            r -= denom;
        }
    }

    (q, r)
}

/// Checks whether a [`num_bigint::BigInt`] lies within `domain::Bounds` and fits in `i64`.
pub(crate) fn checked_bound_i64(val: &num_bigint::BigInt) -> Result<i64, ScalingError> {
    let as_i128 = val.to_i128().ok_or(ScalingError::OutOfRange)?;
    if !domain::Bounds::admits(as_i128) {
        return Err(ScalingError::OutOfRange);
    }

    i64::try_from(as_i128).map_err(|_| ScalingError::OutOfRange)
}

fn try_integer_bounds(
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
) -> Option<EndpointPair<i64>> {
    let to_bound = |opt: Option<&number::Rational>| -> Option<Option<i64>> {
        match opt {
            None => Some(None),
            Some(r) => {
                let v = r.as_i128()?;
                if !domain::Bounds::admits(v) {
                    return None;
                }
                Some(Some(i64::try_from(v).ok()?))
            }
        }
    };

    Some(EndpointPair {
        lower: to_bound(lower)?,
        upper: to_bound(upper)?,
    })
}
