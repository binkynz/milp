//! Allocation-free `i128` fast-path row clearing and term accumulation helpers.

use std::collections::BTreeMap;

use num_traits::Zero as _;

use milp_core::domain;
use milp_exact::{integer, number};

pub(super) fn add_big_term<K: Ord>(
    combined: &mut BTreeMap<K, num_rational::BigRational>,
    key: K,
    coeff: num_rational::BigRational,
) {
    if coeff.is_zero() {
        return;
    }
    match combined.entry(key) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert(coeff);
        }
        std::collections::btree_map::Entry::Occupied(mut slot) => {
            *slot.get_mut() += coeff;
            if slot.get().is_zero() {
                slot.remove();
            }
        }
    }
}

#[inline]
pub(super) fn checked_lcm_i128(acc: i128, den: i128) -> Option<i128> {
    if den <= 1 || acc == den {
        return Some(acc);
    }
    if acc == 1 {
        return Some(den);
    }
    let g = i128::try_from(integer::gcd_i128(acc, den)).ok()?;
    acc.checked_mul(den / g)
}

pub(super) fn promote_fast_to_map<K: Ord>(
    fast: impl IntoIterator<Item = (K, i128, i128)>,
    map: &mut BTreeMap<K, num_rational::BigRational>,
) {
    for (fk, fn_, fd) in fast {
        let rat = if fd == 1 {
            num_rational::BigRational::from_integer(num_bigint::BigInt::from(fn_))
        } else {
            num_rational::BigRational::new_raw(
                num_bigint::BigInt::from(fn_),
                num_bigint::BigInt::from(fd),
            )
        };
        add_big_term(map, fk, rat);
    }
}

pub(super) fn try_finish_i128_row<K: Copy>(
    fast: &[(K, i128, i128)],
    common_den: i128,
    lower: Option<(i128, i128)>,
    upper: Option<(i128, i128)>,
) -> Option<(super::ScaledRow<K>, number::Rational)> {
    let mut scaled: Vec<(K, i128)> = Vec::with_capacity(fast.len());
    let mut gcd = 0_u128;
    for &(key, n, d) in fast {
        let v = if common_den == 1 || d == common_den {
            n
        } else if d == 1 {
            n.checked_mul(common_den)?
        } else {
            n.checked_mul(common_den / d)?
        };
        if gcd != 1 {
            gcd = integer::gcd_u128(gcd, v.unsigned_abs());
        }
        scaled.push((key, v));
    }
    let scale_opt = |ep: Option<(i128, i128)>| -> Option<Option<i128>> {
        let Some((n, d)) = ep else { return Some(None) };
        let v = if common_den == 1 || d == common_den {
            n
        } else if d == 1 {
            n.checked_mul(common_den)?
        } else {
            n.checked_mul(common_den / d)?
        };
        Some(Some(v))
    };
    let s_lo = scale_opt(lower)?;
    let s_hi = scale_opt(upper)?;
    if gcd != 1
        && let Some(lo) = s_lo
    {
        gcd = integer::gcd_u128(gcd, lo.unsigned_abs());
    }
    if gcd != 1
        && let Some(hi) = s_hi
    {
        gcd = integer::gcd_u128(gcd, hi.unsigned_abs());
    }
    let div_i128 = if gcd == 0 {
        1_i128
    } else {
        i128::try_from(gcd).ok()?
    };
    let mut terms_i64 = Vec::with_capacity(scaled.len());
    for (k, v) in scaled {
        let reduced = if div_i128 == 1 { v } else { v / div_i128 };
        let c = i64::try_from(reduced).ok()?;
        if !domain::Coefficient::admits(i128::from(c)) {
            return None;
        }
        if c != 0 {
            terms_i64.push((k, c));
        }
    }
    let bound_i64 = |v: Option<i128>| -> Option<Option<i64>> {
        let Some(raw) = v else { return Some(None) };
        let r = if div_i128 == 1 { raw } else { raw / div_i128 };
        if !domain::Bounds::admits(r) {
            return None;
        }
        Some(Some(i64::try_from(r).ok()?))
    };
    let lo_i64 = bound_i64(s_lo)?;
    let hi_i64 = bound_i64(s_hi)?;
    let factor = number::Rational::new(common_den, div_i128).ok()?;
    Some((
        super::ScaledRow {
            terms: terms_i64,
            lower: lo_i64,
            upper: hi_i64,
        },
        factor,
    ))
}

#[cfg(test)]
mod tests {
    use milp_core::domain;
    use milp_exact::number;

    use crate::scale;

    #[test]
    fn fast_i128_row_scaling_matches_promoted_fallback_and_handles_overflow()
    -> Result<(), Box<dyn std::error::Error>> {
        let frac = number::Rational::new;

        let fast_terms = [(0_usize, frac(1, 2)?), (2, frac(-3, 5)?), (5, frac(7, 10)?)];
        // Duplicate key (2) forces promotion into the BTreeMap/BigRational fallback path.
        let dup_terms = [
            (0_usize, frac(1, 2)?),
            (2, frac(-1, 5)?),
            (2, frac(-2, 5)?),
            (5, frac(7, 10)?),
        ];
        let lo = Some(frac(1, 2)?);
        let hi = Some(frac(9, 10)?);
        let fast_res = scale::scale_rational_row_with_scale(fast_terms, lo.clone(), hi.clone());
        let dup_res = scale::scale_rational_row_with_scale(dup_terms, lo, hi);
        assert_eq!(fast_res, dup_res);

        // Large coprime denominators force checked_lcm_i128 overflow and promotion.
        let d1 = 1_000_000_000_000_000_000_000_000_000_000_000_000_i128;
        let d2 = 1_000_000_000_000_000_000_000_000_000_000_000_001_i128;
        let big_lcm_terms = [(0_usize, frac(1, d1)?), (1, frac(1, d2)?)];
        let res = scale::scale_rational_row_with_scale(big_lcm_terms, None, None);
        assert!(res.is_err());

        // Exact integer bounds with non-unit GCD reduce cleanly.
        let int_terms = [(0_usize, frac(4, 1)?), (1, frac(6, 1)?)];
        let (row, factor) =
            scale::scale_rational_row_with_scale(int_terms, Some(frac(2, 1)?), Some(frac(8, 1)?))?;
        assert_eq!(row.terms, vec![(0, 2), (1, 3)]);
        assert_eq!(row.lower, Some(1));
        assert_eq!(row.upper, Some(4));
        assert_eq!(factor, frac(1, 2)?);

        Ok(())
    }

    #[test]
    fn col_bounds_and_incremental_rescale_cover_fast_and_error_paths()
    -> Result<(), Box<dyn std::error::Error>> {
        let lo = number::Rational::new(1, 4)?;
        let hi = number::Rational::new(5, 6)?;
        let ((lo_i, hi_i), cs) = scale::scale_col_bounds(Some(&lo), Some(&hi))?;
        assert_eq!((lo_i, hi_i), (Some(3), Some(10)));
        assert_eq!(cs, number::Rational::from(12_i128));
        assert_eq!(
            scale::scale_col_bounds(Some(&hi), Some(&lo)),
            Err(scale::ScalingError::CrossedRange)
        );

        let rows = [crate::MirrorRow {
            terms: vec![(0, 4), (1, 2)],
            range: Some(domain::Range::between(0, 10)?),
            scale: number::Rational::one(),
        }];
        assert_eq!(
            scale::rescale_rows_for_col(&rows, 0, &number::Rational::from(0_i128)),
            Err(scale::ScalingError::OutOfRange)
        );
        let rescaled = scale::rescale_rows_for_col(&rows, 0, &number::Rational::from(2_i128))?;
        assert_eq!(rescaled.len(), 1);
        let first = rescaled.first().ok_or("missing rescaled row")?;
        assert_eq!(first.terms, vec![(0, 1), (1, 1)]);
        assert_eq!(first.scale, number::Rational::new(1, 2)?);

        let obj = scale::scale_objective(
            crate::LpSense::Minimize,
            &[
                (0, number::Rational::from(2_i128)),
                (1, number::Rational::new(1, 2)?),
            ],
            &number::Rational::from(0_i128),
            &[number::Rational::one(), number::Rational::from(2_i128)],
        )?;
        assert_eq!(
            scale::rescale_objective_for_col(&obj, 0, &number::Rational::one())?,
            obj
        );
        assert_eq!(
            scale::rescale_objective_for_col(&obj, 0, &number::Rational::from(0_i128)),
            Err(scale::ScalingError::OutOfRange)
        );
        let rescaled_obj =
            scale::rescale_objective_for_col(&obj, 0, &number::Rational::from(2_i128))?;
        assert_eq!(rescaled_obj.terms, vec![(0, 4), (1, 1)]);

        Ok(())
    }
}
