//! Exact `i128` fast-path and `BigInt` fallback primal feasibility verification.

pub(crate) mod acc;
mod big;
mod row;

use num_traits::{Signed as _, ToPrimitive as _};

use milp_core::domain;
use milp_exact::number;

/// Unreduced objective numerator verified by [`verify_primals_deferred`].
pub(crate) enum DeferredPrimalObj {
    /// Inline `i128` fast-path primal verification succeeded.
    Small {
        /// Basic variable numerators over `x_den`.
        x_b_nums: Vec<i128>,
        /// Strictly positive shared denominator.
        x_den: i128,
        /// Minimization objective numerator over `x_den`.
        objective_min_num: i128,
    },
    /// Arbitrary-precision primal verification succeeded.
    Big {
        /// Minimization objective numerator over the caller's `x_den`.
        objective_min_num: num_bigint::BigInt,
    },
}

/// Verifies exact primal feasibility of `(x_b_nums / x_den, nonbasic_vals)` without running
/// `FixedDenomGcd` reduction or materializing rational vectors.
#[must_use]
pub(crate) fn verify_primals_deferred(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
) -> Option<DeferredPrimalObj> {
    if !x_den.is_positive() {
        return None;
    }
    if ctx.cols.len() != nonbasic_vals.len()
        || ctx.cols.len() != ctx.col_to_basic.len()
        || ctx.cols.len() != ctx.costs_min.len()
    {
        return None;
    }
    if let Some(den_i128) = x_den.to_i128()
        && let Some(x_i128) = x_b_nums
            .iter()
            .map(num_bigint::BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
    {
        match check_primals_i128_obj(ctx, nonbasic_vals, &x_i128, den_i128) {
            super::FastCheck::Verified(objective_min_num) => {
                return Some(DeferredPrimalObj::Small {
                    x_b_nums: x_i128,
                    x_den: den_i128,
                    objective_min_num,
                });
            }
            super::FastCheck::Rejected => return None,
            super::FastCheck::Overflow => {}
        }
    }

    check_primals_big_obj(ctx, nonbasic_vals, x_b_nums, x_den)
        .map(|objective_min_num| DeferredPrimalObj::Big { objective_min_num })
}

/// Verifies exact primal feasibility of `(x_b_nums / x_den, nonbasic_vals)` against all active
/// column boxes and row ranges, using an `i128` fast path with exact `BigInt` fallback.
#[must_use]
pub fn verify_primals(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
) -> Option<super::PrimalCheck> {
    let obj = verify_primals_deferred(ctx, nonbasic_vals, x_b_nums, x_den)?;
    match obj {
        DeferredPrimalObj::Small {
            x_b_nums: x_i128,
            x_den: den_i128,
            objective_min_num,
        } => {
            if let Some(res) =
                finish_primal_i128(ctx, nonbasic_vals, &x_i128, den_i128, objective_min_num)
            {
                return Some(res);
            }
            let obj_big = num_bigint::BigInt::from(objective_min_num);
            finish_primal_big(ctx, nonbasic_vals, x_b_nums, x_den, obj_big)
        }
        DeferredPrimalObj::Big { objective_min_num } => {
            finish_primal_big(ctx, nonbasic_vals, x_b_nums, x_den, objective_min_num)
        }
    }
}

/// Verifies common-denominator integer `primals / common_den` against original bounds and rows,
/// using an `i128` fast path with exact `BigInt` fallback.
#[must_use]
pub(crate) fn verify_orig_primals(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    primals: &[num_bigint::BigInt],
    common_den: &num_bigint::BigInt,
) -> bool {
    if !common_den.is_positive() || prime_bounds.len() != primals.len() {
        return false;
    }
    if let Some(den_i128) = common_den.to_i128()
        && let Some(p_i128) = primals
            .iter()
            .map(num_bigint::BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(ok) = row::verify_orig_primals_i128(prime_bounds, rows, &p_i128, den_i128)
    {
        return ok;
    }

    verify_orig_primals_big(prime_bounds, rows, primals, common_den)
}

/// Verifies a single linear row `lower <= sum coeff * x[slot] <= upper` against exact rational
/// coordinates `values`, using per-row `i128` LCM scaling with exact `BigInt` fallback.
#[must_use]
pub fn verify_linear_row_rational(
    terms: &[(usize, i64)],
    range: domain::Range,
    values: &[number::Rational],
) -> bool {
    let (lo, hi) = range.bounds();
    if let Some(ok) = row::verify_linear_row_i128(terms, lo, hi, values) {
        return ok;
    }

    row::verify_linear_row_big(terms, lo, hi, values)
}

fn finish_primal_i128(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
    obj_num: i128,
) -> Option<super::PrimalCheck> {
    if ctx.need_duals == super::NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                let scaled = i128::from(nb_val).checked_mul(x_den)?;
                primal_nums.push(num_bigint::BigInt::from(scaled));
            } else {
                let b_idx = usize::try_from(b_slot).ok()?;
                let &x_num = x_b_nums.get(b_idx)?;
                primal_nums.push(num_bigint::BigInt::from(x_num));
            }
        }
        return Some(super::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: num_bigint::BigInt::from(obj_num),
            common_den: num_bigint::BigInt::from(x_den),
        });
    }

    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let &x_num = x_b_nums.get(b_idx)?;
            scaled_primals.push(super::rational_from_i128_pair(x_num, x_den)?);
        }
    }
    let objective_min = super::rational_from_i128_pair(obj_num, x_den)?;
    Some(super::PrimalCheck::Exact {
        scaled_primals,
        objective_min,
    })
}

fn check_primals_i128_obj(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
) -> super::FastCheck<i128> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower.is_free() && nb_val < col.lower)
                || (!col.free_upper.is_free() && nb_val > col.upper)
            {
                return super::FastCheck::Rejected;
            }
            continue;
        }
        let Ok(b_idx) = usize::try_from(b_slot) else {
            return super::FastCheck::Overflow;
        };
        let Some(&x_num) = x_b_nums.get(b_idx) else {
            return super::FastCheck::Overflow;
        };
        if !col.free_lower.is_free() {
            let Some(lo_scaled) = i128::from(col.lower).checked_mul(x_den) else {
                return super::FastCheck::Overflow;
            };
            if x_num < lo_scaled {
                return super::FastCheck::Rejected;
            }
        }
        if !col.free_upper.is_free() {
            let Some(hi_scaled) = i128::from(col.upper).checked_mul(x_den) else {
                return super::FastCheck::Overflow;
            };
            if x_num > hi_scaled {
                return super::FastCheck::Rejected;
            }
        }
    }

    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut basic_acc = 0_i128;
        let mut nonbasic_acc = 0_i128;
        for &(c_idx, coeff) in row.terms {
            let Some(&b_slot) = ctx.col_to_basic.get(c_idx) else {
                return super::FastCheck::Overflow;
            };
            if b_slot == u32::MAX {
                let Some(&nb_val) = nonbasic_vals.get(c_idx) else {
                    return super::FastCheck::Overflow;
                };
                if nb_val != 0 {
                    let Some(prod) = i128::from(coeff).checked_mul(i128::from(nb_val)) else {
                        return super::FastCheck::Overflow;
                    };
                    let Some(next) = nonbasic_acc.checked_add(prod) else {
                        return super::FastCheck::Overflow;
                    };
                    nonbasic_acc = next;
                }
            } else {
                let Ok(b_idx) = usize::try_from(b_slot) else {
                    return super::FastCheck::Overflow;
                };
                let Some(&x_num) = x_b_nums.get(b_idx) else {
                    return super::FastCheck::Overflow;
                };
                if x_num != 0 {
                    let Some(prod) = i128::from(coeff).checked_mul(x_num) else {
                        return super::FastCheck::Overflow;
                    };
                    let Some(next) = basic_acc.checked_add(prod) else {
                        return super::FastCheck::Overflow;
                    };
                    basic_acc = next;
                }
            }
        }
        let Some(nb_scaled) = nonbasic_acc.checked_mul(x_den) else {
            return super::FastCheck::Overflow;
        };
        let Some(act_scaled) = basic_acc.checked_add(nb_scaled) else {
            return super::FastCheck::Overflow;
        };
        match range_admits_i128(range, act_scaled, x_den) {
            Some(true) => {}
            Some(false) => return super::FastCheck::Rejected,
            None => return super::FastCheck::Overflow,
        }
    }

    let mut obj_basic = 0_i128;
    let mut obj_nonbasic = 0_i128;
    for ((&c, &b_slot), &nb_val) in ctx
        .costs_min
        .iter()
        .zip(ctx.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                let Some(prod) = i128::from(c).checked_mul(i128::from(nb_val)) else {
                    return super::FastCheck::Overflow;
                };
                let Some(next) = obj_nonbasic.checked_add(prod) else {
                    return super::FastCheck::Overflow;
                };
                obj_nonbasic = next;
            }
        } else {
            let Ok(b_idx) = usize::try_from(b_slot) else {
                return super::FastCheck::Overflow;
            };
            let Some(&x_num) = x_b_nums.get(b_idx) else {
                return super::FastCheck::Overflow;
            };
            if x_num != 0 {
                let Some(prod) = i128::from(c).checked_mul(x_num) else {
                    return super::FastCheck::Overflow;
                };
                let Some(next) = obj_basic.checked_add(prod) else {
                    return super::FastCheck::Overflow;
                };
                obj_basic = next;
            }
        }
    }
    let Some(obj_nb_scaled) = obj_nonbasic.checked_mul(x_den) else {
        return super::FastCheck::Overflow;
    };
    let Some(obj_num) = obj_nb_scaled.checked_add(obj_basic) else {
        return super::FastCheck::Overflow;
    };
    super::FastCheck::Verified(obj_num)
}

fn range_admits_i128(range: domain::Range, act_scaled: i128, den: i128) -> Option<bool> {
    Some(match range {
        domain::Range::Equal(v) => act_scaled == i128::from(v).checked_mul(den)?,
        domain::Range::AtLeast(v) => act_scaled >= i128::from(v).checked_mul(den)?,
        domain::Range::AtMost(v) => act_scaled <= i128::from(v).checked_mul(den)?,
        domain::Range::Between(b) => {
            act_scaled >= i128::from(b.lower()).checked_mul(den)?
                && act_scaled <= i128::from(b.upper()).checked_mul(den)?
        }
    })
}

#[inline]
pub(super) fn check_primals_big_obj(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
) -> Option<num_bigint::BigInt> {
    big::check_primals_big_obj(ctx, nonbasic_vals, x_b_nums, x_den)
}

#[inline]
pub(super) fn finish_primal_big(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
    obj_num: num_bigint::BigInt,
) -> Option<super::PrimalCheck> {
    big::finish_primal_big(ctx, nonbasic_vals, x_b_nums, x_den, obj_num)
}

#[inline]
pub(super) fn verify_orig_primals_big(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    primals: &[num_bigint::BigInt],
    den: &num_bigint::BigInt,
) -> bool {
    row::verify_orig_primals_big(prime_bounds, rows, primals, den)
}
