//! Exact `i128` fast-path and `BigInt` fallback dual feasibility, reduced-cost sign checks,
//! and certified weak-duality bound evaluation.

mod acc;
mod implied;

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

/// Unreduced reduced-cost numerator entry stored until primal verification passes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RcEntry {
    /// Reduced cost is exactly zero.
    Zero,
    /// `(A^T y)_j == 0`, so reduced cost is the exact integer `costs_min[j]`.
    Unperturbed(i64),
    /// Unreduced reduced-cost numerator over `y_den`.
    Scaled(num_bigint::BigInt),
}

/// Deferred dual verification witness holding unreduced numerators and denominator until
/// primal verification succeeds (or until fused unscaling + single GCD reduction).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DeferredDuals {
    /// Dual feasibility verified without retaining dual vectors (`NeedDuals::ScaledOnly`).
    VerifiedOnly,
    /// Inline `i128` unreduced dual multipliers and reduced costs over positive `y_den`.
    Small {
        /// Sparse `(row_idx, numerator)` pairs for non-zero nonbasic row multipliers.
        y_nonbasic: Vec<(usize, i128)>,
        /// Reduced-cost numerators indexed by column slot.
        rc_nums: Vec<i128>,
        /// Strictly positive shared denominator.
        y_den: i128,
    },
    /// Arbitrary-precision unreduced dual multipliers and reduced costs over positive `y_den`.
    Big {
        /// Sparse `(row_idx, numerator)` pairs for non-zero nonbasic row multipliers.
        y_nonbasic: Vec<(usize, num_bigint::BigInt)>,
        /// Reduced-cost entries indexed by column slot.
        rc_nums: Vec<RcEntry>,
        /// Strictly positive shared denominator.
        y_den: num_bigint::BigInt,
    },
}

impl DeferredDuals {
    /// Reduces the deferred unreduced witness into canonical lowest-terms scaled rationals.
    #[must_use]
    pub(crate) fn materialize(self, row_count: usize) -> Option<super::DualCheck> {
        match self {
            Self::VerifiedOnly => Some(super::DualCheck::VerifiedOnly),
            Self::Small {
                y_nonbasic,
                rc_nums,
                y_den,
            } => {
                let mut duals_min = vec![number::Rational::zero(); row_count];
                for (r_idx, y) in y_nonbasic {
                    if let Some(dst) = duals_min.get_mut(r_idx) {
                        *dst = super::rational_from_i128_pair(y, y_den)?;
                    }
                }
                let reduced_costs_min = rc_nums
                    .into_iter()
                    .map(|rc| super::rational_from_i128_pair(rc, y_den))
                    .collect::<Option<Vec<_>>>()?;
                Some(super::DualCheck::Exact {
                    duals_min,
                    reduced_costs_min,
                })
            }
            Self::Big {
                y_nonbasic,
                rc_nums,
                y_den,
            } => {
                let mut fixed_gcd = rational::FixedDenomGcd::new(y_den.magnitude());
                let y_den_neg = y_den.is_negative();
                let mut duals_min = vec![number::Rational::zero(); row_count];
                for (r_idx, y) in y_nonbasic {
                    if let Some(dst) = duals_min.get_mut(r_idx) {
                        *dst = number::Rational::from_bigint_parts_with_fixed_denom(
                            y,
                            y_den_neg,
                            &mut fixed_gcd,
                        )
                        .ok()?;
                    }
                }
                let reduced_costs_min = rc_nums
                    .into_iter()
                    .map(|entry| match entry {
                        RcEntry::Zero => Some(number::Rational::zero()),
                        RcEntry::Unperturbed(c) => Some(number::Rational::from(i128::from(c))),
                        RcEntry::Scaled(rc_num) => {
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
}

/// Verifies dual feasibility of `y_n_nums / y_den` and reduced costs `c - A^T y` without running
/// `FixedDenomGcd` reduction, keeping unreduced numerators when `ctx.need_duals == NeedDuals::Yes`.
///
/// Kept multipliers price declared row sides only; see [`implied`] for the rest.
#[must_use]
pub(crate) fn verify_duals_deferred(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<DeferredDuals> {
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
        match verify_duals_i128_deferred(ctx, &y_i128, den_i128) {
            super::FastCheck::Verified(res) => return Some(res),
            super::FastCheck::Rejected => return None,
            super::FastCheck::Overflow => {}
        }
    }

    verify_duals_big_deferred(ctx, y_n_nums, y_den)
}

/// Verifies dual feasibility of `y_n_nums / y_den` and reduced costs `c - A^T y`, returning exact
/// rational vectors when `ctx.need_duals == NeedDuals::Yes`.
#[must_use]
pub fn verify_duals(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<super::DualCheck> {
    verify_duals_deferred(ctx, y_n_nums, y_den)?.materialize(ctx.rows.len())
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

fn verify_duals_i128_deferred(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> super::FastCheck<DeferredDuals> {
    let rc_nums = match compute_rc_i128(ctx, y_n_nums, y_den) {
        super::FastCheck::Verified(rc) => rc,
        super::FastCheck::Rejected => return super::FastCheck::Rejected,
        super::FastCheck::Overflow => return super::FastCheck::Overflow,
    };

    match ctx.need_duals {
        super::NeedDuals::ScaledOnly => super::FastCheck::Verified(DeferredDuals::VerifiedOnly),
        super::NeedDuals::Yes => {
            let mut rc_nums = rc_nums;
            let mut y_nonbasic = Vec::new();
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
                if implied::prices_declared_side(row, super::SignClass::of_i128(y)) {
                    y_nonbasic.push((r_idx, y));
                    continue;
                }
                if !implied::rests_on_column_bounds(row, ctx.cols, super::SignClass::of_i128(y)) {
                    return super::FastCheck::Rejected;
                }
                if implied::fold_i128(row, y, &mut rc_nums).is_none() {
                    return super::FastCheck::Overflow;
                }
            }
            super::FastCheck::Verified(DeferredDuals::Small {
                y_nonbasic,
                rc_nums,
                y_den,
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
) -> Option<Vec<acc::SplitAcc>> {
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        if !dual_row_sign_ok(row, status, super::SignClass::of_big(y)) {
            return None;
        }
    }

    let mut at_y = vec![acc::SplitAcc::default(); ctx.cols.len()];
    let mut y_limbs = Vec::new();
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let y_neg = y.is_negative();
        y_limbs.clear();
        y_limbs.extend(y.magnitude().iter_u64_digits());
        for &(c_idx, coeff) in row.terms {
            let slot = at_y.get_mut(c_idx)?;
            slot.add_mul_u64_slice_i64(&y_limbs, y_neg, coeff);
        }
    }

    Some(at_y)
}

pub(super) fn verify_duals_big_deferred(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<DeferredDuals> {
    let at_y = compute_at_y_big(ctx, y_n_nums)?;

    match ctx.need_duals {
        super::NeedDuals::ScaledOnly => {
            let mut mul_buf = Vec::new();
            let mut add_buf = Vec::new();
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
                    acc::sign_of_scaled_den_sub_split(
                        c,
                        y_den,
                        at_y_slot,
                        &mut mul_buf,
                        &mut add_buf,
                    )
                };
                if !rc_sign_ok(col, status, sign) {
                    return None;
                }
            }
            Some(DeferredDuals::VerifiedOnly)
        }
        super::NeedDuals::Yes => {
            let mut rc_nums = Vec::with_capacity(ctx.cols.len());
            for (((col, &status), &c), mut at_y_slot) in ctx
                .cols
                .iter()
                .zip(ctx.col_statuses)
                .zip(ctx.costs_min)
                .zip(at_y)
            {
                if at_y_slot.is_zero() {
                    if !rc_sign_ok(col, status, super::SignClass::of_i128(i128::from(c))) {
                        return None;
                    }
                    rc_nums.push(if c == 0 {
                        RcEntry::Zero
                    } else {
                        RcEntry::Unperturbed(c)
                    });
                } else {
                    std::mem::swap(&mut at_y_slot.pos, &mut at_y_slot.neg);
                    at_y_slot.add_mul_bigint_i64(y_den, c);
                    let sign = at_y_slot.sign_class();
                    if !rc_sign_ok(col, status, sign) {
                        return None;
                    }
                    rc_nums.push(if matches!(sign, super::SignClass::Zero) {
                        RcEntry::Zero
                    } else {
                        RcEntry::Scaled(at_y_slot.to_bigint())
                    });
                }
            }

            let mut y_nonbasic = Vec::new();
            for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                if y.is_zero() {
                    continue;
                }
                let r_idx = usize::try_from(r_slot).ok()?;
                let row = ctx.rows.get(r_idx)?;
                let sign = super::SignClass::of_big(y);
                if implied::prices_declared_side(row, sign) {
                    y_nonbasic.push((r_idx, y.clone()));
                    continue;
                }
                if !implied::rests_on_column_bounds(row, ctx.cols, sign) {
                    return None;
                }
                implied::fold_big(row, y, y_den, &mut rc_nums)?;
            }

            Some(DeferredDuals::Big {
                y_nonbasic,
                rc_nums,
                y_den: y_den.clone(),
            })
        }
    }
}

fn verify_duals_and_bound_big(
    ctx: &super::EvalContext<'_>,
    y_n_nums: &[num_bigint::BigInt],
    y_den: &num_bigint::BigInt,
) -> Option<number::Rational> {
    let at_y = compute_at_y_big(ctx, y_n_nums)?;
    let mut obj_acc = acc::SplitAcc::default();
    obj_acc.add_mul_bigint_i128(y_den, ctx.offset_min);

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
        obj_acc.add_mul_bigint_i64(y, side);
    }
    for (((col, &status), &c), mut rc_slot) in ctx
        .cols
        .iter()
        .zip(ctx.col_statuses)
        .zip(ctx.costs_min)
        .zip(at_y)
    {
        std::mem::swap(&mut rc_slot.pos, &mut rc_slot.neg);
        rc_slot.add_mul_bigint_i64(y_den, c);
        let sign = rc_slot.sign_class();
        if !rc_sign_ok(col, status, sign) {
            return None;
        }
        let side = match sign {
            super::SignClass::Zero => continue,
            super::SignClass::Positive => col.lower,
            super::SignClass::Negative => col.upper,
        };
        obj_acc.add_mul_split_i64(&rc_slot, side);
    }

    let mut scratch = rational::GcdScratch::new();
    super::rational_from_owned_big_pair_with_scratch(obj_acc.to_bigint(), y_den, &mut scratch)
}
