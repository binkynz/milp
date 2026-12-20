//! Exact `i128` fast-path and `BigInt` fallback primal feasibility verification.

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::{integer, number, rational};

use super::{
    EvalContext, NeedDuals, PrimalCheck, rational_from_big_pair_with_scratch,
    rational_from_i128_pair, rational_from_owned_big_pair_with_scratch,
};
use crate::MirrorRow;

/// Verifies exact primal feasibility of `(x_b_nums / x_den, nonbasic_vals)` against all active
/// column boxes and row ranges, using an `i128` fast path with exact `BigInt` fallback.
#[must_use]
pub fn verify_primals(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<PrimalCheck> {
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
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_primals_i128(ctx, nonbasic_vals, &x_i128, den_i128)
    {
        return res;
    }

    verify_primals_big(ctx, nonbasic_vals, x_b_nums, x_den)
}

fn verify_primals_i128(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
) -> Option<Option<PrimalCheck>> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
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

    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut basic_acc = 0_i128;
        let mut nonbasic_acc = 0_i128;
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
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
        if !range_admits_i128(range, act_scaled, x_den)? {
            return Some(None);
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
    let obj_num = obj_nonbasic.checked_mul(x_den)?.checked_add(obj_basic)?;

    if ctx.need_duals == NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                primal_nums.push(BigInt::from(i128::from(nb_val).checked_mul(x_den)?));
            } else {
                let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(BigInt::from(x_num));
            }
        }

        return Some(Some(PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: BigInt::from(obj_num),
            common_den: BigInt::from(x_den),
        }));
    }

    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = *x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(rational_from_i128_pair(x_num, x_den));
        }
    }

    Some(Some(PrimalCheck::Exact {
        scaled_primals,
        objective_min: rational_from_i128_pair(obj_num, x_den),
    }))
}

fn verify_primals_big(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<PrimalCheck> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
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

    for row in ctx.rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut basic_acc = BigInt::zero();
        let mut nb_total = BigInt::zero();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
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
        if !range_admits_big(range, &act_scaled, x_den) {
            return None;
        }
    }

    let mut obj_num = BigInt::zero();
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
                obj_num += (BigInt::from(c) * BigInt::from(nb_val)) * x_den;
            }
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if !x_num.is_zero() {
                obj_num += x_num * c;
            }
        }
    }

    if ctx.need_duals == NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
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

        return Some(PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: obj_num,
            common_den: x_den.clone(),
        });
    }

    let mut gcd_scratch = rational::GcdScratch::new();
    let objective_min = rational_from_owned_big_pair_with_scratch(obj_num, x_den, &mut gcd_scratch);
    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(rational_from_big_pair_with_scratch(
                x_num,
                x_den,
                &mut gcd_scratch,
            ));
        }
    }

    Some(PrimalCheck::Exact {
        scaled_primals,
        objective_min,
    })
}

/// Verifies common-denominator integer `primals / common_den` against original bounds and rows,
/// using an `i128` fast path with exact `BigInt` fallback.
#[must_use]
pub(crate) fn verify_orig_primals(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[MirrorRow],
    primals: &[BigInt],
    common_den: &BigInt,
) -> bool {
    if !common_den.is_positive() || prime_bounds.len() != primals.len() {
        return false;
    }
    if let Some(den_i128) = common_den.to_i128()
        && let Some(p_i128) = primals
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(ok) = verify_orig_primals_i128(prime_bounds, rows, &p_i128, den_i128)
    {
        return ok;
    }

    verify_orig_primals_big(prime_bounds, rows, primals, common_den)
}

fn verify_orig_primals_i128(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[MirrorRow],
    primals: &[i128],
    den: i128,
) -> Option<bool> {
    for (&(lo, hi), &x) in prime_bounds.iter().zip(primals) {
        if let Some(l) = lo
            && x < i128::from(l).checked_mul(den)?
        {
            return Some(false);
        }
        if let Some(u) = hi
            && x > i128::from(u).checked_mul(den)?
        {
            return Some(false);
        }
    }

    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut act = 0_i128;
        for &(c_idx, coeff) in &row.terms {
            let x = *primals.get(c_idx)?;
            if coeff != 0 && x != 0 {
                act = act.checked_add(x.checked_mul(i128::from(coeff))?)?;
            }
        }
        if !range_admits_i128(range, act, den)? {
            return Some(false);
        }
    }

    Some(true)
}

fn verify_orig_primals_big(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[MirrorRow],
    primals: &[BigInt],
    den: &BigInt,
) -> bool {
    for (&(lo, hi), x) in prime_bounds.iter().zip(primals) {
        if let Some(l) = lo
            && *x < den * l
        {
            return false;
        }
        if let Some(u) = hi
            && *x > den * u
        {
            return false;
        }
    }

    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        let mut act = BigInt::zero();
        for &(c_idx, coeff) in &row.terms {
            let Some(x) = primals.get(c_idx) else {
                return false;
            };
            if coeff != 0 && !x.is_zero() {
                act += x * coeff;
            }
        }
        if !range_admits_big(range, &act, den) {
            return false;
        }
    }

    true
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
    if let Some(ok) = verify_linear_row_i128(terms, lo, hi, values) {
        return ok;
    }

    verify_linear_row_big(terms, lo, hi, values)
}

fn verify_linear_row_i128(
    terms: &[(usize, i64)],
    lo: Option<i64>,
    hi: Option<i64>,
    values: &[number::Rational],
) -> Option<bool> {
    let mut row_lcm = 1_u128;
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let val = values.get(slot)?;
        if val.is_zero() {
            continue;
        }
        let (_, den) = val.as_ratio_i128()?;
        let den_u = den.unsigned_abs();
        let g = integer::gcd_u128(row_lcm, den_u);
        row_lcm = (row_lcm / g).checked_mul(den_u)?;
    }
    let den_i128 = i128::try_from(row_lcm).ok()?;
    let mut acc = 0_i128;
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let val = values.get(slot)?;
        if val.is_zero() {
            continue;
        }
        let (num, den) = val.as_ratio_i128()?;
        let scale = den_i128 / den;
        let term = i128::from(coeff).checked_mul(num)?.checked_mul(scale)?;
        acc = acc.checked_add(term)?;
    }
    if let Some(l) = lo
        && acc < i128::from(l).checked_mul(den_i128)?
    {
        return Some(false);
    }
    if let Some(h) = hi
        && acc > i128::from(h).checked_mul(den_i128)?
    {
        return Some(false);
    }

    Some(true)
}

fn verify_linear_row_big(
    terms: &[(usize, i64)],
    lo: Option<i64>,
    hi: Option<i64>,
    values: &[number::Rational],
) -> bool {
    let mut row_den = BigInt::from(1_u8);
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(val) = values.get(slot) else {
            return false;
        };
        if val.is_zero() {
            continue;
        }
        let big = val.to_big_rational();
        let g = integer::gcd_bigint(&row_den, big.denom());
        row_den = (&row_den / g) * big.denom();
    }

    let mut acc = BigInt::zero();
    for &(slot, coeff) in terms {
        if coeff == 0 {
            continue;
        }
        let Some(val) = values.get(slot) else {
            return false;
        };
        if val.is_zero() {
            continue;
        }
        let big = val.to_big_rational();
        let scale = &row_den / big.denom();
        acc += (big.numer() * scale) * coeff;
    }
    if let Some(l) = lo
        && acc < &row_den * l
    {
        return false;
    }
    if let Some(h) = hi
        && acc > &row_den * h
    {
        return false;
    }

    true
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

fn range_admits_big(range: domain::Range, act_scaled: &BigInt, den: &BigInt) -> bool {
    match range {
        domain::Range::Equal(v) => *act_scaled == den * v,
        domain::Range::AtLeast(v) => *act_scaled >= den * v,
        domain::Range::AtMost(v) => *act_scaled <= den * v,
        domain::Range::Between(b) => {
            *act_scaled >= den * b.lower() && *act_scaled <= den * b.upper()
        }
    }
}
