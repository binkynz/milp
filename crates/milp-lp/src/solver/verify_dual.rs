//! Exact `i128` fast-path and arbitrary-precision dual feasibility & reduced-cost checks.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::number;
use milp_simplex::engine::basis as simplex_basis;

use crate::solver::verify;

#[derive(Clone, Copy)]
enum SignClass {
    Zero,
    Positive,
    Negative,
}

impl SignClass {
    fn of_i128(v: i128) -> Self {
        if v == 0 {
            Self::Zero
        } else if v > 0 {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    fn of_big(v: &BigInt) -> Self {
        if v.is_zero() {
            Self::Zero
        } else if v.is_positive() {
            Self::Positive
        } else {
            Self::Negative
        }
    }
}

fn dual_row_sign_ok(
    row: &verify::RowView<'_>,
    status: simplex_basis::Status,
    sign: SignClass,
) -> bool {
    let Some(val) = verify::nonbasic_row_side(row, status) else {
        return false;
    };
    let at_lo = !row.free_lower.is_free() && val == row.box_lower;
    let at_hi = !row.free_upper.is_free() && val == row.box_upper;
    match sign {
        SignClass::Zero => true,
        SignClass::Positive => at_lo,
        SignClass::Negative => at_hi,
    }
}

fn rc_sign_ok(col: &verify::ActiveCol, status: simplex_basis::Status, sign: SignClass) -> bool {
    if !col.free_lower.is_free() && !col.free_upper.is_free() && col.lower == col.upper {
        return true;
    }
    match status {
        simplex_basis::Status::Basic => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Lower if col.free_lower.is_free() => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Upper if col.free_upper.is_free() => matches!(sign, SignClass::Zero),
        simplex_basis::Status::Lower => !matches!(sign, SignClass::Negative),
        simplex_basis::Status::Upper => !matches!(sign, SignClass::Positive),
    }
}

pub(crate) fn verify_duals_fast(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<Option<(Vec<number::Rational>, Vec<number::Rational>)>> {
    if !y_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_duals_i128(ctx, &y_i128, den_i128)
    {
        return Some(res);
    }

    verify_duals_big(ctx, y_n_nums, y_den).map(Some)
}

pub(crate) fn verify_duals_and_bound(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<number::Rational> {
    if !y_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_duals_and_bound_i128(ctx, &y_i128, den_i128)
    {
        return res;
    }

    verify_duals_and_bound_big(ctx, y_n_nums, y_den)
}

fn compute_rc_i128(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<Vec<i128>>> {
    for (&r_slot, &y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        let status = *ctx.basis.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_i128(y)) {
            return Some(None);
        }
    }

    let mut rc_nums = Vec::with_capacity(ctx.problem.cols.len());
    for &c in ctx.problem.costs_min {
        rc_nums.push(i128::from(c).checked_mul(y_den)?);
    }
    for (&r_slot, &y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            let prod = i128::from(coeff).checked_mul(y)?;
            let slot = rc_nums.get_mut(c_idx)?;
            *slot = slot.checked_sub(prod)?;
        }
    }

    for ((col, &status), &rc) in ctx
        .problem
        .cols
        .iter()
        .zip(ctx.basis.col_statuses)
        .zip(&rc_nums)
    {
        if !rc_sign_ok(col, status, SignClass::of_i128(rc)) {
            return Some(None);
        }
    }

    Some(Some(rc_nums))
}

fn verify_duals_i128(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<(Vec<number::Rational>, Vec<number::Rational>)>> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den)? {
        Some(rc) => rc,
        None => return Some(None),
    };

    match ctx.need_duals {
        verify::NeedDuals::No | verify::NeedDuals::ScaledOnly => {
            Some(Some((Vec::new(), Vec::new())))
        }
        verify::NeedDuals::Yes => {
            let mut duals = vec![number::Rational::zero(); ctx.problem.rows.len()];
            for (&r_slot, &y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = verify::rational_from_i128_pair(y, y_den);
                }
            }
            let rcs = rc_nums
                .into_iter()
                .map(|rc| verify::rational_from_i128_pair(rc, y_den))
                .collect();
            Some(Some((duals, rcs)))
        }
    }
}

fn verify_duals_and_bound_i128(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<number::Rational>> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den)? {
        Some(rc) => rc,
        None => return Some(None),
    };

    let mut obj_num = ctx.problem.offset_min.checked_mul(y_den)?;
    for (&r_slot, &y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        let side = if y > 0 { row.box_lower } else { row.box_upper };
        obj_num = obj_num.checked_add(y.checked_mul(i128::from(side))?)?;
    }
    for (col, &rc) in ctx.problem.cols.iter().zip(&rc_nums) {
        if rc == 0 {
            continue;
        }
        let side = if rc > 0 { col.lower } else { col.upper };
        obj_num = obj_num.checked_add(rc.checked_mul(i128::from(side))?)?;
    }

    Some(Some(verify::rational_from_i128_pair(obj_num, y_den)))
}

fn compute_rc_big(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<Vec<BigInt>> {
    for (&r_slot, y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        let status = *ctx.basis.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, SignClass::of_big(y)) {
            return None;
        }
    }

    let mut rc_nums: Vec<BigInt> = ctx
        .problem
        .costs_min
        .iter()
        .map(|&c| BigInt::from(c) * y_den)
        .collect();
    for (&r_slot, y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            if let Some(rc) = rc_nums.get_mut(c_idx) {
                *rc -= y * coeff;
            }
        }
    }

    for ((col, &status), rc) in ctx
        .problem
        .cols
        .iter()
        .zip(ctx.basis.col_statuses)
        .zip(&rc_nums)
    {
        if !rc_sign_ok(col, status, SignClass::of_big(rc)) {
            return None;
        }
    }

    Some(rc_nums)
}

fn verify_duals_big(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<(Vec<number::Rational>, Vec<number::Rational>)> {
    let rc_nums = compute_rc_big(ctx, y_n_nums, y_den)?;

    match ctx.need_duals {
        verify::NeedDuals::No | verify::NeedDuals::ScaledOnly => Some((Vec::new(), Vec::new())),
        verify::NeedDuals::Yes => {
            let mut duals = vec![number::Rational::zero(); ctx.problem.rows.len()];
            for (&r_slot, y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = verify::rational_from_big_pair(y, y_den);
                }
            }
            let rcs = rc_nums
                .iter()
                .map(|rc| verify::rational_from_big_pair(rc, y_den))
                .collect();
            Some((duals, rcs))
        }
    }
}

fn verify_duals_and_bound_big(
    ctx: &verify::EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<number::Rational> {
    let rc_nums = compute_rc_big(ctx, y_n_nums, y_den)?;
    let mut obj_num = BigInt::from(ctx.problem.offset_min) * y_den;

    for (&r_slot, y) in ctx.basis.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.problem.rows.get(r_idx)?;
        let side = if y.is_positive() {
            row.box_lower
        } else {
            row.box_upper
        };
        obj_num += y * side;
    }
    for (col, rc) in ctx.problem.cols.iter().zip(&rc_nums) {
        if rc.is_zero() {
            continue;
        }
        let side = if rc.is_positive() {
            col.lower
        } else {
            col.upper
        };
        obj_num += rc * side;
    }

    Some(verify::rational_from_big_pair(&obj_num, y_den))
}
