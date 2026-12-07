//! Exact `i128` fast-path and arbitrary-precision primal feasibility & objective checks.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_exact::number;
use milp_simplex::model::row as simplex_row;

use crate::solver::verify;

pub(crate) fn verify_primals_fast(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<verify::PrimalCheck> {
    if !x_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = x_den.to_i128()
        && let Some(x_i128) = x_b_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_primals_i128(ctx, nonbasic_vals, &x_i128, den_i128)
    {
        return res;
    }

    verify_primals_big(ctx, nonbasic_vals, x_b_nums, x_den)
}

fn verify_primals_i128(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
) -> Option<Option<verify::PrimalCheck>> {
    for ((col, &b_slot), &nb_val) in ctx
        .problem
        .cols
        .iter()
        .zip(ctx.basis.col_to_basic)
        .zip(nonbasic_vals)
    {
        if b_slot == u32::MAX {
            if (!col.free_lower.is_free() && nb_val < col.lower)
                || (!col.free_upper.is_free() && nb_val > col.upper)
            {
                return Some(None);
            }
            continue;
        }
        let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
        if !col.free_lower.is_free() && x_num < i128::from(col.lower).checked_mul(x_den)? {
            return Some(None);
        }
        if !col.free_upper.is_free() && x_num > i128::from(col.upper).checked_mul(x_den)? {
            return Some(None);
        }
    }

    for row in ctx.problem.rows {
        let mut basic_acc = 0_i128;
        let mut nonbasic_acc = 0_i128;
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = ctx.basis.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nonbasic_acc = nonbasic_acc
                        .checked_add(i128::from(coeff).checked_mul(i128::from(nb_val))?)?;
                }
            } else {
                let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if x_num != 0 {
                    basic_acc = basic_acc.checked_add(i128::from(coeff).checked_mul(x_num)?)?;
                }
            }
        }
        let act_scaled = basic_acc.checked_add(nonbasic_acc.checked_mul(x_den)?)?;
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act_scaled == i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::AtLeast(v) => act_scaled >= i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::AtMost(v) => act_scaled <= i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::Between(b) => {
                act_scaled >= i128::from(b.lower()).checked_mul(x_den)?
                    && act_scaled <= i128::from(b.upper()).checked_mul(x_den)?
            }
        };
        if !ok {
            return Some(None);
        }
    }

    let mut obj_basic = 0_i128;
    let mut obj_nonbasic = 0_i128;
    for ((&c, &b_slot), &nb_val) in ctx
        .problem
        .costs_min
        .iter()
        .zip(ctx.basis.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                obj_nonbasic =
                    obj_nonbasic.checked_add(i128::from(c).checked_mul(i128::from(nb_val))?)?;
            }
        } else {
            let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if x_num != 0 {
                obj_basic = obj_basic.checked_add(i128::from(c).checked_mul(x_num)?)?;
            }
        }
    }
    let obj_num = ctx
        .problem
        .offset_min
        .checked_add(obj_nonbasic)?
        .checked_mul(x_den)?
        .checked_add(obj_basic)?;
    if ctx.need_duals == verify::NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.problem.cols.len());
        for (&b_slot, &nb_val) in ctx.basis.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                primal_nums.push(BigInt::from(i128::from(nb_val).checked_mul(x_den)?));
            } else {
                let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(BigInt::from(x_num));
            }
        }

        return Some(Some(verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: BigInt::from(obj_num),
            common_den: BigInt::from(x_den),
        }));
    }

    let objective_min = verify::rational_from_i128_pair(obj_num, x_den);

    let mut primals = Vec::with_capacity(ctx.problem.cols.len());
    for (&b_slot, &nb_val) in ctx.basis.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            primals.push(verify::rational_from_i128_pair(x_num, x_den));
        }
    }

    Some(Some(verify::PrimalCheck::Exact {
        objective_min,
        primals,
    }))
}

fn verify_primals_big(
    ctx: &verify::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<verify::PrimalCheck> {
    for ((col, &b_slot), &nb_val) in ctx
        .problem
        .cols
        .iter()
        .zip(ctx.basis.col_to_basic)
        .zip(nonbasic_vals)
    {
        if b_slot == u32::MAX {
            if (!col.free_lower.is_free() && nb_val < col.lower)
                || (!col.free_upper.is_free() && nb_val > col.upper)
            {
                return None;
            }
            continue;
        }
        let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
        if (!col.free_lower.is_free() && *x_num < x_den * col.lower)
            || (!col.free_upper.is_free() && *x_num > x_den * col.upper)
        {
            return None;
        }
    }

    for row in ctx.problem.rows {
        let mut basic_acc = BigInt::zero();
        let mut nb_total = BigInt::zero();
        for &(c_slot, coeff) in row.terms {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = ctx.basis.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nb_total += BigInt::from(coeff) * BigInt::from(nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if !x_num.is_zero() {
                    basic_acc += x_num * coeff;
                }
            }
        }
        let act_scaled = basic_acc + nb_total * x_den;
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act_scaled == x_den * v,
            simplex_row::Range::AtLeast(v) => act_scaled >= x_den * v,
            simplex_row::Range::AtMost(v) => act_scaled <= x_den * v,
            simplex_row::Range::Between(b) => {
                act_scaled >= x_den * b.lower() && act_scaled <= x_den * b.upper()
            }
        };
        if !ok {
            return None;
        }
    }

    let mut obj_num = BigInt::from(ctx.problem.offset_min) * x_den;
    for ((&c, &b_slot), &nb_val) in ctx
        .problem
        .costs_min
        .iter()
        .zip(ctx.basis.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                obj_num += (BigInt::from(c) * BigInt::from(nb_val)) * x_den;
            }
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if !x_num.is_zero() {
                obj_num += x_num * c;
            }
        }
    }
    if ctx.need_duals == verify::NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.problem.cols.len());
        for (&b_slot, &nb_val) in ctx.basis.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                if nb_val == 0 {
                    primal_nums.push(BigInt::zero());
                } else {
                    primal_nums.push(x_den * nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(x_num.clone());
            }
        }

        return Some(verify::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: obj_num,
            common_den: x_den.clone(),
        });
    }

    let objective_min = verify::rational_from_big_pair(&obj_num, x_den);

    let mut primals = Vec::with_capacity(ctx.problem.cols.len());
    for (&b_slot, &nb_val) in ctx.basis.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            primals.push(verify::rational_from_big_pair(x_num, x_den));
        }
    }

    Some(verify::PrimalCheck::Exact {
        objective_min,
        primals,
    })
}
