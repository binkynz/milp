//! Attributes multipliers priced on bound-implied row sides to the column bounds behind them.
//!
//! The simplex boxes a row by its declared range clipped to the activity its column bounds allow,
//! so a nonbasic row may rest on a side the model never declared. At that activity limit every
//! column in the row rests on the bound the limit is made of, so moving `a_ij * y_i` into each
//! reduced cost and zeroing `y_i` keeps stationarity, signs, and the dual objective exact.

use num_traits::Zero as _;

use crate::verify;

/// Whether a multiplier of sign `sign` prices a side `row` declares.
pub(super) fn prices_declared_side(row: &verify::RowInfo<'_>, sign: verify::SignClass) -> bool {
    let Some(range) = row.range else {
        return matches!(sign, verify::SignClass::Zero);
    };

    verify::is_declared_side(range, (row.box_lower, row.box_upper), sign)
}

/// Whether the side of `row` priced by `sign` is exactly the activity limit of its column bounds.
pub(super) fn rests_on_column_bounds(
    row: &verify::RowInfo<'_>,
    cols: &[verify::ActiveCol],
    sign: verify::SignClass,
) -> bool {
    let (side, at_lower) = match sign {
        verify::SignClass::Zero => return true,
        verify::SignClass::Positive => (row.box_lower, true),
        verify::SignClass::Negative => (row.box_upper, false),
    };
    let limit = row.terms.iter().filter(|&&(_, coeff)| coeff != 0).try_fold(
        0_i128,
        |acc, &(c_idx, coeff)| {
            let col = cols.get(c_idx)?;
            let (bound, freedom) = if (coeff > 0) == at_lower {
                (col.lower, col.free_lower)
            } else {
                (col.upper, col.free_upper)
            };
            if freedom.is_free() {
                return None;
            }
            acc.checked_add(i128::from(coeff).checked_mul(i128::from(bound))?)
        },
    );

    limit == Some(i128::from(side))
}

/// Adds `a_ij * y` to every reduced-cost numerator, or returns `None` on `i128` overflow.
pub(super) fn fold_i128(row: &verify::RowInfo<'_>, y: i128, rc_nums: &mut [i128]) -> Option<()> {
    for &(c_idx, coeff) in row.terms {
        let slot = rc_nums.get_mut(c_idx)?;
        *slot = slot.checked_add(i128::from(coeff).checked_mul(y)?)?;
    }

    Some(())
}

/// Adds `a_ij * y` to every reduced-cost entry over the shared denominator `y_den`.
pub(super) fn fold_big(
    row: &verify::RowInfo<'_>,
    y: &num_bigint::BigInt,
    y_den: &num_bigint::BigInt,
    rc_nums: &mut [super::RcEntry],
) -> Option<()> {
    for &(c_idx, coeff) in row.terms {
        let slot = rc_nums.get_mut(c_idx)?;
        let mut num = match std::mem::replace(slot, super::RcEntry::Zero) {
            super::RcEntry::Zero => num_bigint::BigInt::zero(),
            super::RcEntry::Unperturbed(cost) => y_den * cost,
            super::RcEntry::Scaled(num) => num,
        };
        verify::add_mul_i64(&mut num, y, coeff);
        if !num.is_zero() {
            *slot = super::RcEntry::Scaled(num);
        }
    }

    Some(())
}
