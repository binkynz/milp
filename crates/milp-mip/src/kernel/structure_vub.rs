//! Exact integer rounding and variable-upper-bound pair extraction helpers.

use milp_core::space::validity;

use crate::kernel::{model, structure};

pub(super) fn floor_div_i128(num: i128, den: i128) -> Option<i128> {
    if den == 0 {
        return None;
    }
    if den > 0 {
        num.checked_div_euclid(den)
    } else {
        num.checked_neg()?.checked_div_euclid(den.checked_neg()?)
    }
}

pub(super) fn ceil_div_i128(num: i128, den: i128) -> Option<i128> {
    if den == 0 {
        return None;
    }
    if den > 0 {
        num.checked_neg()?.checked_div_euclid(den)?.checked_neg()
    } else {
        num.checked_div_euclid(den.checked_neg()?)?.checked_neg()
    }
}

pub(super) fn try_extract_vub_pair(
    bin_term: model::CsrTerm,
    var_term: model::CsrTerm,
    (lo, hi): (Option<i64>, Option<i64>),
    var_is_int: bool,
    validity: validity::Validity,
) -> Option<structure::VubEntry> {
    let a_bin = i128::from(bin_term.coeff);
    let a_var = i128::from(var_term.coeff);
    let (rhs0, eff_a_bin, pos_var) = if a_var > 0 {
        (hi.map(i128::from)?, a_bin, a_var)
    } else if a_var < 0 {
        (
            lo.map(i128::from)?.checked_neg()?,
            a_bin.checked_neg()?,
            a_var.checked_neg()?,
        )
    } else {
        return None;
    };
    let rhs1 = rhs0.checked_sub(eff_a_bin)?;
    let (u0, u1) = if var_is_int {
        (
            floor_div_i128(rhs0, pos_var)?,
            floor_div_i128(rhs1, pos_var)?,
        )
    } else {
        (ceil_div_i128(rhs0, pos_var)?, ceil_div_i128(rhs1, pos_var)?)
    };
    let factor = u1.checked_sub(u0)?;
    if factor == 0 {
        return None;
    }

    Some(structure::VubEntry::new(
        var_term.column,
        bin_term.column,
        factor,
        u0,
        validity,
    ))
}
