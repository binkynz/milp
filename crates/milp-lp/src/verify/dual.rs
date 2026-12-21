//! Exact `i128` fast-path and `BigInt` fallback dual feasibility, reduced-cost sign checks,
//! and certified weak-duality bound evaluation.

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::{number, rational};
use milp_simplex::session::snapshot as simplex_snapshot;

/// Verifies complementary dual sign feasibility for a nonbasic row multiplier of sign `sign`.
#[must_use]
pub fn dual_row_sign_ok(
    row: &super::RowInfo<'_>,
    status: simplex_snapshot::Status,
    sign: super::SignClass,
) -> bool {
    let Some(val) = super::nonbasic_row_side(row, status) else {
        return false;
    };
    let at_lo = !row.free_lower.is_free() && val == row.box_lower;
    let at_hi = !row.free_upper.is_free() && val == row.box_upper;
    match sign {
        super::SignClass::Zero => true,
        super::SignClass::Positive => at_lo,
        super::SignClass::Negative => at_hi,
    }
}

/// Verifies complementary reduced-cost sign feasibility for a column under its basis `status`.
#[must_use]
pub fn rc_sign_ok(
    col: &super::ActiveCol,
    status: simplex_snapshot::Status,
    sign: super::SignClass,
) -> bool {
    if !col.free_lower.is_free() && !col.free_upper.is_free() && col.lower == col.upper {
        return true;
    }
    match status {
        simplex_snapshot::Status::Basic => matches!(sign, super::SignClass::Zero),
        simplex_snapshot::Status::Lower if col.free_lower.is_free() => {
            matches!(sign, super::SignClass::Zero)
        }
        simplex_snapshot::Status::Upper if col.free_upper.is_free() => {
            matches!(sign, super::SignClass::Zero)
        }
        simplex_snapshot::Status::Lower => !matches!(sign, super::SignClass::Negative),
        simplex_snapshot::Status::Upper => !matches!(sign, super::SignClass::Positive),
    }
}

/// Verifies dual feasibility of `y_n_nums / y_den` and reduced costs `c - A^T y`, returning exact
/// rational vectors when `ctx.need_duals == NeedDuals::Yes`.
#[must_use]
pub fn verify_duals(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<super::DualCheck> {
    if !y_den.is_positive()
        || ctx.nonbasic_rows.len() != y_n_nums.len()
        || ctx.cols.len() != ctx.costs_min.len()
        || ctx.cols.len() != ctx.col_statuses.len()
        || ctx.rows.len() != ctx.row_statuses.len()
    {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(num_bigint::BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
    {
        match verify_duals_i128(ctx, &y_i128, den_i128) {
            super::FastCheck::Verified(res) => return Some(res),
            super::FastCheck::Rejected => return None,
            super::FastCheck::Overflow => {}
        }
    }

    verify_duals_big(ctx, y_n_nums, y_den)
}

/// Verifies dual feasibility of `y_n_nums / y_den` and returns the certified weak-duality
/// minimization lower bound `offset_min + y^T b_side + rc^T x_side`.
#[must_use]
pub fn verify_duals_and_bound(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<number::Rational> {
    if !y_den.is_positive()
        || ctx.nonbasic_rows.len() != y_n_nums.len()
        || ctx.cols.len() != ctx.costs_min.len()
        || ctx.cols.len() != ctx.col_statuses.len()
        || ctx.rows.len() != ctx.row_statuses.len()
    {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(num_bigint::BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
    {
        match verify_duals_and_bound_i128(ctx, &y_i128, den_i128) {
            super::FastCheck::Verified(res) => return Some(res),
            super::FastCheck::Rejected => return None,
            super::FastCheck::Overflow => {}
        }
    }

    verify_duals_and_bound_big(ctx, y_n_nums, y_den)
}

fn compute_rc_i128(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> super::FastCheck<Vec<i128>> {
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let Ok(r_idx) = usize::try_from(r_slot) else {
            return super::FastCheck::Overflow;
        };
        let (Some(row), Some(&status)) = (ctx.rows.get(r_idx), ctx.row_statuses.get(r_idx)) else {
            return super::FastCheck::Overflow;
        };
        if !dual_row_sign_ok(row, status, super::SignClass::of_i128(y)) {
            return super::FastCheck::Rejected;
        }
    }

    let mut rc_nums = Vec::with_capacity(ctx.cols.len());
    for &c in ctx.costs_min {
        let Some(scaled) = i128::from(c).checked_mul(y_den) else {
            return super::FastCheck::Overflow;
        };
        rc_nums.push(scaled);
    }
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let Ok(r_idx) = usize::try_from(r_slot) else {
            return super::FastCheck::Overflow;
        };
        let Some(row) = ctx.rows.get(r_idx) else {
            return super::FastCheck::Overflow;
        };
        for &(c_idx, coeff) in row.terms {
            let Some(prod) = i128::from(coeff).checked_mul(y) else {
                return super::FastCheck::Overflow;
            };
            let Some(slot) = rc_nums.get_mut(c_idx) else {
                return super::FastCheck::Overflow;
            };
            let Some(next) = slot.checked_sub(prod) else {
                return super::FastCheck::Overflow;
            };
            *slot = next;
        }
    }

    for ((col, &status), &rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !rc_sign_ok(col, status, super::SignClass::of_i128(rc)) {
            return super::FastCheck::Rejected;
        }
    }

    super::FastCheck::Verified(rc_nums)
}

fn verify_duals_i128(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> super::FastCheck<super::DualCheck> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den) {
        super::FastCheck::Verified(rc) => rc,
        super::FastCheck::Rejected => return super::FastCheck::Rejected,
        super::FastCheck::Overflow => return super::FastCheck::Overflow,
    };

    match ctx.need_duals {
        super::NeedDuals::ScaledOnly => super::FastCheck::Verified(super::DualCheck::VerifiedOnly),
        super::NeedDuals::Yes => {
            let mut duals_min = vec![number::Rational::zero(); ctx.rows.len()];
            for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                let Ok(r_idx) = usize::try_from(r_slot) else {
                    return super::FastCheck::Overflow;
                };
                if let Some(dst) = duals_min.get_mut(r_idx) {
                    let Some(val) = super::rational_from_i128_pair(y, y_den) else {
                        return super::FastCheck::Overflow;
                    };
                    *dst = val;
                }
            }
            let Some(reduced_costs_min) = rc_nums
                .into_iter()
                .map(|rc| super::rational_from_i128_pair(rc, y_den))
                .collect::<Option<Vec<_>>>()
            else {
                return super::FastCheck::Overflow;
            };
            super::FastCheck::Verified(super::DualCheck::Exact {
                duals_min,
                reduced_costs_min,
            })
        }
    }
}

fn verify_duals_and_bound_i128(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> super::FastCheck<number::Rational> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den) {
        super::FastCheck::Verified(rc) => rc,
        super::FastCheck::Rejected => return super::FastCheck::Rejected,
        super::FastCheck::Overflow => return super::FastCheck::Overflow,
    };

    let Some(mut obj_num) = ctx.offset_min.checked_mul(y_den) else {
        return super::FastCheck::Overflow;
    };
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let Ok(r_idx) = usize::try_from(r_slot) else {
            return super::FastCheck::Overflow;
        };
        let Some(row) = ctx.rows.get(r_idx) else {
            return super::FastCheck::Overflow;
        };
        let side = if y > 0 { row.box_lower } else { row.box_upper };
        let Some(term) = y.checked_mul(i128::from(side)) else {
            return super::FastCheck::Overflow;
        };
        let Some(next) = obj_num.checked_add(term) else {
            return super::FastCheck::Overflow;
        };
        obj_num = next;
    }
    for (col, &rc) in ctx.cols.iter().zip(&rc_nums) {
        if rc == 0 {
            continue;
        }
        let side = if rc > 0 { col.lower } else { col.upper };
        let Some(term) = rc.checked_mul(i128::from(side)) else {
            return super::FastCheck::Overflow;
        };
        let Some(next) = obj_num.checked_add(term) else {
            return super::FastCheck::Overflow;
        };
        obj_num = next;
    }

    match super::rational_from_i128_pair(obj_num, y_den) {
        Some(val) => super::FastCheck::Verified(val),
        None => super::FastCheck::Overflow,
    }
}

fn compute_at_y_big(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
) -> Option<Vec<num_bigint::BigInt>> {
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, super::SignClass::of_big(y)) {
            return None;
        }
    }

    let mut at_y: Vec<num_bigint::BigInt> = vec![num_bigint::BigInt::zero(); ctx.cols.len()];
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for &(c_idx, coeff) in row.terms {
            let acc = at_y.get_mut(c_idx)?;
            super::add_mul_i64(acc, y, coeff);
        }
    }

    Some(at_y)
}

#[inline]
pub(super) fn sub_from_scaled_den(
    c: i64,
    y_den: &num_bigint::BigInt,
    prod: num_bigint::BigInt,
) -> num_bigint::BigInt {
    match c {
        0 => -prod,
        1 => y_den - prod,
        -1 => -(y_den + prod),
        _ => num_bigint::BigInt::from(c) * y_den - prod,
    }
}

/// Returns the sign of `c * y_den - prod`.
///
/// Precondition: `y_den > 0`.
#[inline]
pub(super) fn sign_of_scaled_den_sub(
    c: i64,
    y_den: &num_bigint::BigInt,
    prod: &num_bigint::BigInt,
) -> super::SignClass {
    debug_assert!(y_den.is_positive());
    match c {
        0 => match super::SignClass::of_big(prod) {
            super::SignClass::Zero => super::SignClass::Zero,
            super::SignClass::Positive => super::SignClass::Negative,
            super::SignClass::Negative => super::SignClass::Positive,
        },
        1 => match y_den.cmp(prod) {
            std::cmp::Ordering::Greater => super::SignClass::Positive,
            std::cmp::Ordering::Equal => super::SignClass::Zero,
            std::cmp::Ordering::Less => super::SignClass::Negative,
        },
        -1 => {
            if !prod.is_negative() {
                super::SignClass::Negative
            } else {
                match prod.magnitude().cmp(y_den.magnitude()) {
                    std::cmp::Ordering::Greater => super::SignClass::Positive,
                    std::cmp::Ordering::Equal => super::SignClass::Zero,
                    std::cmp::Ordering::Less => super::SignClass::Negative,
                }
            }
        }
        _ => super::SignClass::of_big(&(num_bigint::BigInt::from(c) * y_den - prod)),
    }
}

pub(super) fn verify_duals_big(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<super::DualCheck> {
    let mut at_y = compute_at_y_big(ctx, y_n_nums)?;

    match ctx.need_duals {
        super::NeedDuals::ScaledOnly => {
            for (((col, &status), &c), at_y_slot) in ctx
                .cols
                .iter()
                .zip(ctx.col_statuses)
                .zip(ctx.costs_min)
                .zip(&at_y)
            {
                let sign = if at_y_slot.is_zero() {
                    super::SignClass::of_i128(i128::from(c))
                } else {
                    sign_of_scaled_den_sub(c, y_den, at_y_slot)
                };
                if !rc_sign_ok(col, status, sign) {
                    return None;
                }
            }
            Some(super::DualCheck::VerifiedOnly)
        }
        super::NeedDuals::Yes => {
            let mut unperturbed = vec![false; ctx.cols.len()];
            for ((((col, &status), &c), at_y_slot), unpert) in ctx
                .cols
                .iter()
                .zip(ctx.col_statuses)
                .zip(ctx.costs_min)
                .zip(&mut at_y)
                .zip(&mut unperturbed)
            {
                if at_y_slot.is_zero() {
                    *unpert = true;
                    if !rc_sign_ok(col, status, super::SignClass::of_i128(i128::from(c))) {
                        return None;
                    }
                } else {
                    let prod = std::mem::take(at_y_slot);
                    *at_y_slot = sub_from_scaled_den(c, y_den, prod);
                    if !rc_sign_ok(col, status, super::SignClass::of_big(at_y_slot)) {
                        return None;
                    }
                }
            }

            let mut fixed_gcd = rational::FixedDenomGcd::new(y_den.magnitude());
            let y_den_neg = y_den.is_negative();
            let mut duals_min = vec![number::Rational::zero(); ctx.rows.len()];
            for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                if y.is_zero() {
                    continue;
                }
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals_min.get_mut(r_idx) {
                    *dst = number::Rational::from_bigint_parts_with_fixed_denom(
                        y.clone(),
                        y_den_neg,
                        &mut fixed_gcd,
                    )
                    .ok()?;
                }
            }
            let reduced_costs_min = at_y
                .into_iter()
                .zip(unperturbed)
                .zip(ctx.costs_min)
                .map(|((rc_num, unpert), &c)| {
                    if unpert {
                        Some(number::Rational::from(i128::from(c)))
                    } else if rc_num.is_zero() {
                        Some(number::Rational::zero())
                    } else {
                        number::Rational::from_bigint_parts_with_fixed_denom(
                            rc_num,
                            y_den_neg,
                            &mut fixed_gcd,
                        )
                        .ok()
                    }
                })
                .collect::<Option<Vec<_>>>()?;

            Some(super::DualCheck::Exact {
                duals_min,
                reduced_costs_min,
            })
        }
    }
}

fn verify_duals_and_bound_big(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<number::Rational> {
    let mut at_y = compute_at_y_big(ctx, y_n_nums)?;
    for (((col, &status), &c), at_y_slot) in ctx
        .cols
        .iter()
        .zip(ctx.col_statuses)
        .zip(ctx.costs_min)
        .zip(&mut at_y)
    {
        let prod = std::mem::take(at_y_slot);
        *at_y_slot = sub_from_scaled_den(c, y_den, prod);
        if !rc_sign_ok(col, status, super::SignClass::of_big(at_y_slot)) {
            return None;
        }
    }

    let mut obj_num = num_bigint::BigInt::from(ctx.offset_min) * y_den;
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let side = if y.is_positive() {
            row.box_lower
        } else {
            row.box_upper
        };
        super::add_mul_i64(&mut obj_num, y, side);
    }
    for (col, rc) in ctx.cols.iter().zip(&at_y) {
        if rc.is_zero() {
            continue;
        }
        let side = if rc.is_positive() {
            col.lower
        } else {
            col.upper
        };
        super::add_mul_i64(&mut obj_num, rc, side);
    }

    let mut scratch = rational::GcdScratch::new();
    super::rational_from_owned_big_pair_with_scratch(obj_num, y_den, &mut scratch)
}
