//! Column bound scaling, objective clearing, and incremental column rescaling.

use std::collections::BTreeMap;

use num_traits::{One as _, ToPrimitive as _, Zero as _};

use milp_core::{domain, scale as core_scale};
use milp_exact::{integer, number, rational as exact_rational};
use milp_simplex::model as simplex_model;

use super::fast;

/// Scales a column's rational `(lower, upper)` bounds into integer bounds and column scale `cs`
/// such that `x_scaled = cs * x`.
pub(super) fn scale_col_bounds(
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
) -> Result<super::ScaledColumnBounds, super::ScalingError> {
    if let (Some(l), Some(h)) = (lower, upper)
        && l > h
    {
        return Err(super::ScalingError::CrossedRange);
    }
    if let Some(pair) = try_integer_bounds(lower, upper) {
        return Ok(((pair.lower, pair.upper), number::Rational::one()));
    }
    if let (Some(Some((ln, ld))), Some(Some((hn, hd)))) = (
        lower.map(number::Rational::as_ratio_i128),
        upper.map(number::Rational::as_ratio_i128),
    ) && let Some(lcm) = fast::checked_lcm_i128(ld, hd)
        && let (Some(lo_s), Some(hi_s)) = (ln.checked_mul(lcm / ld), hn.checked_mul(lcm / hd))
        && domain::Bounds::admits(lo_s)
        && domain::Bounds::admits(hi_s)
        && let (Ok(lo_i), Ok(hi_i)) = (i64::try_from(lo_s), i64::try_from(hi_s))
    {
        return Ok(((Some(lo_i), Some(hi_i)), number::Rational::from(lcm)));
    }
    let lo_big = lower.map(number::Rational::to_big_rational);
    let hi_big = upper.map(number::Rational::to_big_rational);
    let lcm = exact_rational::Rational::common_denom(lo_big.iter().chain(hi_big.iter()));
    let lo_i64 = lo_big
        .as_ref()
        .map(|r| super::checked_bound_i64(&exact_rational::Rational::scale_to(r, &lcm)))
        .transpose()?;
    let hi_i64 = hi_big
        .as_ref()
        .map(|r| super::checked_bound_i64(&exact_rational::Rational::scale_to(r, &lcm)))
        .transpose()?;

    Ok((
        (lo_i64, hi_i64),
        number::Rational::from_big(num_rational::BigRational::from_integer(lcm)),
    ))
}

/// Scales a linear objective under `col_scales` into a minimization [`crate::MirrorObjective`].
pub(super) fn scale_objective(
    sense: crate::LpSense,
    terms: &[(usize, number::Rational)],
    constant: &number::Rational,
    col_scales: &[number::Rational],
) -> Result<crate::MirrorObjective, super::ScalingError> {
    let mut combined: BTreeMap<usize, num_rational::BigRational> = BTreeMap::new();
    for &(idx, ref c) in terms {
        let cs = col_scales.get(idx).ok_or(super::ScalingError::OutOfRange)?;
        if cs.is_zero() {
            return Err(super::ScalingError::OutOfRange);
        }
        if c.is_zero() {
            continue;
        }
        let mut rat = if cs.as_i128() == Some(1) {
            c.to_big_rational()
        } else {
            c.to_big_rational() / cs.to_big_rational()
        };
        if sense == crate::LpSense::Maximize {
            rat = -rat;
        }
        fast::add_big_term(&mut combined, idx, rat);
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
        if gcd.is_one() {
            break;
        }
    }
    let (divisor, sigma) = if gcd.is_zero() {
        (num_bigint::BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(num_rational::BigRational::new(common_den, gcd)),
        )
    };
    let div_is_one = divisor.is_one();

    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let reduced = if div_is_one { val } else { val / &divisor };
        let coeff = reduced.to_i64().ok_or(super::ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(super::ScalingError::OutOfRange);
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
pub(super) fn rescale_rows_for_col(
    rows: &[crate::MirrorRow],
    col_idx: usize,
    mult: &number::Rational,
) -> Result<Vec<crate::MirrorRow>, super::ScalingError> {
    if mult.is_zero() {
        return Err(super::ScalingError::OutOfRange);
    }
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
        let mut rat_terms = Vec::with_capacity(row.terms.len());
        for &(c, coeff) in &row.terms {
            let val = number::Rational::from(i128::from(coeff));
            let term = if c == col_idx {
                val.checked_div(mult)
                    .ok_or(super::ScalingError::OutOfRange)?
            } else {
                val
            };
            rat_terms.push((c, term));
        }
        let (lo, hi) = range.bounds();
        let (scaled, extra_factor) = super::scale_rational_row_with_scale(
            rat_terms,
            lo.map(|v| number::Rational::from(i128::from(v))),
            hi.map(|v| number::Rational::from(i128::from(v))),
        )?;
        let next_range = super::opt_bounds_to_domain_range(scaled.lower, scaled.upper)?;
        out.push(crate::MirrorRow {
            terms: scaled.terms,
            range: Some(next_range),
            scale: &row.scale * &extra_factor,
        });
    }

    Ok(out)
}

/// Rescales a mirror objective when column `col_idx`'s scale is multiplied by `mult`.
pub(super) fn rescale_objective_for_col(
    obj: &crate::MirrorObjective,
    col_idx: usize,
    mult: &number::Rational,
) -> Result<crate::MirrorObjective, super::ScalingError> {
    if mult.is_zero() {
        return Err(super::ScalingError::OutOfRange);
    }
    if mult.as_i128() == Some(1) || !obj.terms.iter().any(|&(c, _)| c == col_idx) {
        return Ok(obj.clone());
    }
    let mult_big = mult.to_big_rational();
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
        fast::add_big_term(&mut combined, c, big);
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(usize, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, r)| (k, exact_rational::Rational::scale_to(&r, &common_den)))
        .collect();
    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
        if gcd.is_one() {
            break;
        }
    }
    let (divisor, extra_sigma) = if gcd.is_zero() {
        (num_bigint::BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(num_rational::BigRational::new(common_den, gcd)),
        )
    };
    let div_is_one = divisor.is_one();
    let mut next_terms = Vec::with_capacity(scaled_terms.len());
    for (idx, val) in scaled_terms {
        let reduced = if div_is_one { val } else { val / &divisor };
        let coeff = reduced.to_i64().ok_or(super::ScalingError::OutOfRange)?;
        if !domain::Coefficient::admits(i128::from(coeff)) {
            return Err(super::ScalingError::OutOfRange);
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

fn try_integer_bounds(
    lower: Option<&number::Rational>,
    upper: Option<&number::Rational>,
) -> Option<super::EndpointPair<i64>> {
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

    Some(super::EndpointPair {
        lower: to_bound(lower)?,
        upper: to_bound(upper)?,
    })
}

pub(super) fn opt_bounds_to_domain_range(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<domain::Range, super::ScalingError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo > hi {
                return Err(super::ScalingError::CrossedRange);
            }
            if lo == hi {
                Ok(domain::Range::Equal(lo))
            } else {
                domain::Range::between(lo, hi).map_err(|_| super::ScalingError::OutOfRange)
            }
        }
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(super::ScalingError::InfiniteConstraint),
    }
}

pub(super) fn check_domain_bounds(
    lo: Option<i64>,
    hi: Option<i64>,
) -> Result<domain::Bounds, super::ScalingError> {
    let lo_ep = match lo {
        Some(v) => {
            domain::Endpoint::finite_checked(v).map_err(|_| super::ScalingError::OutOfRange)?
        }
        None => domain::Endpoint::Free,
    };
    let hi_ep = match hi {
        Some(v) => {
            domain::Endpoint::finite_checked(v).map_err(|_| super::ScalingError::OutOfRange)?
        }
        None => domain::Endpoint::Free,
    };

    domain::Bounds::steered(lo_ep, hi_ep).map_err(|e| match e {
        domain::DomainError::InvertedBounds { .. } => super::ScalingError::CrossedRange,
        _ => super::ScalingError::OutOfRange,
    })
}

#[must_use]
pub(super) fn steering_from_bounds(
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

pub(super) fn checked_bound_i64(val: &num_bigint::BigInt) -> Result<i64, super::ScalingError> {
    let as_i128 = val.to_i128().ok_or(super::ScalingError::OutOfRange)?;
    if !domain::Bounds::admits(as_i128) {
        return Err(super::ScalingError::OutOfRange);
    }

    i64::try_from(as_i128).map_err(|_| super::ScalingError::OutOfRange)
}
