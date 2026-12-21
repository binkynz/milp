//! Exact term canonicalization helper for working linear rows and indicators.

use std::collections::BTreeMap;

use milp_core::{domain, problem};

use super::super::super::record;

/// Combines duplicate columns in `terms` in exact `i128`, drops zeros, and sorts by slot.
pub fn canonicalize_terms(
    terms: &[(problem::column::Id, i64)],
) -> Result<Vec<(u32, i64)>, record::PresolveError> {
    let mut out = Vec::with_capacity(terms.len());
    let mut prev_slot: Option<u32> = None;
    let mut strictly_sorted = true;
    let mut rejected = false;
    for &(col, coeff) in terms {
        let Ok(slot) = u32::try_from(col.slot()) else {
            strictly_sorted = false;
            break;
        };
        if prev_slot.is_some_and(|prev| slot <= prev) {
            strictly_sorted = false;
            break;
        }
        prev_slot = Some(slot);
        if coeff == 0 {
            continue;
        }
        if !domain::Coefficient::admits(i128::from(coeff)) {
            rejected = true;
        }
        out.push((slot, coeff));
    }
    if strictly_sorted {
        if rejected {
            return Err(record::PresolveError::ArithmeticOverflow);
        }
        return Ok(out);
    }

    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for &(col, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Ok(slot) = u32::try_from(col.slot()) else {
            return Err(record::PresolveError::ArithmeticOverflow);
        };
        let e = acc.entry(slot).or_insert(0_i128);
        *e = (*e)
            .checked_add(i128::from(coeff))
            .ok_or(record::PresolveError::ArithmeticOverflow)?;
    }

    out.clear();
    for (slot, val) in acc {
        if val == 0 {
            continue;
        }
        let exact = i64::try_from(val).map_err(|_| record::PresolveError::ArithmeticOverflow)?;
        if !domain::Coefficient::admits(i128::from(exact)) {
            return Err(record::PresolveError::ArithmeticOverflow);
        }
        out.push((slot, exact));
    }

    Ok(out)
}
