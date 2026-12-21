//! Term remapping, constant folding, and empty-row contradiction scanning for emission.

use milp_core::{domain, problem};

use super::super::{math, record, working};

/// Scans live linear rows in `ws` and returns the first contradiction whose variables are all
/// eliminated/fixed (`terms.is_empty()` after folding) while the constant violates `[lower, upper]`.
pub(crate) fn first_empty_row_contradiction(
    ws: &working::Working,
) -> Result<Option<record::Contradiction>, record::PresolveError> {
    let dummy_keep = vec![None; ws.cols.num_orig_cols];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if !row.live {
            continue;
        }
        let (terms, constant_shift) = remap_and_fold_terms(&row.terms, &dummy_keep, ws)?;
        let empty = terms.is_empty()
            && row
                .terms
                .iter()
                .all(|&(slot, coeff)| coeff == 0 || ws.fixed_value(slot).is_some());
        if !empty {
            continue;
        }
        let rem_lo = match row.lower {
            Some(l) => Some(
                l.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        let rem_hi = match row.upper {
            Some(u) => Some(
                u.checked_sub(constant_shift)
                    .ok_or(record::PresolveError::ArithmeticOverflow)?,
            ),
            None => None,
        };
        if rem_lo.is_some_and(|l| l > 0) || rem_hi.is_some_and(|u| u < 0) {
            let row_id = row
                .orig_id
                .unwrap_or_else(|| problem::constraint::Id::new(u32::try_from(r_idx).unwrap_or(0)));
            return Ok(Some(record::Contradiction::Row {
                row: row_id,
                least: constant_shift,
                most: constant_shift,
            }));
        }
    }

    Ok(None)
}

pub(super) fn remap_and_fold_terms(
    terms: &[(u32, i64)],
    orig_to_red: &[Option<problem::column::Id>],
    ws: &working::Working,
) -> Result<(Vec<(problem::column::Id, i64)>, i128), record::PresolveError> {
    let mut constant_shift = 0_i128;
    let mut remapped = Vec::with_capacity(terms.len());
    for &(orig_slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        if let Some(red_id) = orig_to_red.get(orig_slot as usize).copied().flatten() {
            remapped.push((red_id, coeff));
        } else {
            let fixed_v = ws.fixed_value(orig_slot).unwrap_or(0);
            let add = i128::from(coeff)
                .checked_mul(i128::from(fixed_v))
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
            constant_shift = constant_shift
                .checked_add(add)
                .ok_or(record::PresolveError::ArithmeticOverflow)?;
        }
    }

    Ok((remapped, constant_shift))
}

pub(super) fn range_from_opt_i128(
    lower: Option<i128>,
    upper: Option<i128>,
) -> Result<domain::Range, record::PresolveError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if !math::side_fits(lo) || !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            if l64 == u64v {
                Ok(domain::Range::Equal(l64))
            } else {
                Ok(domain::Range::between(l64, u64v)?)
            }
        }
        (Some(lo), None) => {
            if !math::side_fits(lo) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let l64 = i64::try_from(lo).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtLeast(l64))
        }
        (None, Some(hi)) => {
            if !math::side_fits(hi) {
                return Err(record::PresolveError::ArithmeticOverflow);
            }
            let u64v = i64::try_from(hi).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
            Ok(domain::Range::AtMost(u64v))
        }
        (None, None) => Ok(domain::Range::AtLeast(0)),
    }
}
