//! Exact `i128` fast-path and `BigInt` fallback primal feasibility verification.

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::{integer, number, rational};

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

enum NbAcc {
    Narrow(i128),
    Wide(num_bigint::BigInt),
}

impl NbAcc {
    const fn new() -> Self {
        Self::Narrow(0)
    }

    fn add_prod(&mut self, coeff: i64, val: i64) {
        if coeff == 0 || val == 0 {
            return;
        }
        let prod = i128::from(coeff) * i128::from(val);
        match self {
            Self::Narrow(acc) => {
                if let Some(next) = acc.checked_add(prod) {
                    *acc = next;
                } else {
                    *self =
                        Self::Wide(num_bigint::BigInt::from(*acc) + num_bigint::BigInt::from(prod));
                }
            }
            Self::Wide(acc) => *acc += num_bigint::BigInt::from(prod),
        }
    }

    fn add_scaled_into(self, target: &mut num_bigint::BigInt, den: &num_bigint::BigInt) {
        match self {
            Self::Narrow(0) => {}
            Self::Narrow(acc) => *target += den * acc,
            Self::Wide(acc) => {
                if !acc.is_zero() {
                    *target += acc * den;
                }
            }
        }
    }
}

pub(super) fn check_primals_big_obj(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
) -> Option<num_bigint::BigInt> {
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
        let mut basic_acc = num_bigint::BigInt::zero();
        let mut nb_total = NbAcc::new();
        for &(c_idx, coeff) in row.terms {
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    nb_total.add_prod(coeff, nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                if !x_num.is_zero() {
                    super::add_mul_i64(&mut basic_acc, x_num, coeff);
                }
            }
        }
        nb_total.add_scaled_into(&mut basic_acc, x_den);
        if !range_admits_big(range, &basic_acc, x_den) {
            return None;
        }
    }

    let mut obj_num = num_bigint::BigInt::zero();
    let mut obj_nb = NbAcc::new();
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
                obj_nb.add_prod(c, nb_val);
            }
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            if !x_num.is_zero() {
                super::add_mul_i64(&mut obj_num, x_num, c);
            }
        }
    }
    obj_nb.add_scaled_into(&mut obj_num, x_den);
    Some(obj_num)
}

pub(super) fn finish_primal_big(
    ctx: &super::EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[num_bigint::BigInt],
    x_den: &num_bigint::BigInt,
    obj_num: num_bigint::BigInt,
) -> Option<super::PrimalCheck> {
    if ctx.need_duals == super::NeedDuals::ScaledOnly {
        let mut primal_nums = Vec::with_capacity(ctx.cols.len());
        for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
            if b_slot == u32::MAX {
                if nb_val == 0 {
                    primal_nums.push(num_bigint::BigInt::zero());
                } else {
                    primal_nums.push(x_den * nb_val);
                }
            } else {
                let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
                primal_nums.push(x_num.clone());
            }
        }

        return Some(super::PrimalCheck::Scaled {
            primal_nums,
            objective_min_num: obj_num,
            common_den: x_den.clone(),
        });
    }

    let mut fixed_gcd = rational::FixedDenomGcd::new(x_den.magnitude());
    let x_den_neg = x_den.is_negative();
    let objective_min =
        number::Rational::from_bigint_parts_with_fixed_denom(obj_num, x_den_neg, &mut fixed_gcd)
            .ok()?;
    let mut scaled_primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            scaled_primals.push(number::Rational::from(i128::from(nb_val)));
        } else {
            let x_num = x_b_nums.get(usize::try_from(b_slot).ok()?)?;
            scaled_primals.push(
                number::Rational::from_bigint_parts_with_fixed_denom(
                    x_num.clone(),
                    x_den_neg,
                    &mut fixed_gcd,
                )
                .ok()?,
            );
        }
    }

    Some(super::PrimalCheck::Exact {
        scaled_primals,
        objective_min,
    })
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
        && let Some(ok) = verify_orig_primals_i128(prime_bounds, rows, &p_i128, den_i128)
    {
        return ok;
    }

    verify_orig_primals_big(prime_bounds, rows, primals, common_den)
}

fn verify_orig_primals_i128(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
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

pub(super) fn verify_orig_primals_big(
    prime_bounds: &[(Option<i64>, Option<i64>)],
    rows: &[crate::MirrorRow],
    primals: &[num_bigint::BigInt],
    den: &num_bigint::BigInt,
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
        let mut act = num_bigint::BigInt::zero();
        for &(c_idx, coeff) in &row.terms {
            let Some(x) = primals.get(c_idx) else {
                return false;
            };
            if coeff != 0 && !x.is_zero() {
                super::add_mul_i64(&mut act, x, coeff);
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
    let mut row_den = num_bigint::BigInt::from(1_u8);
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

    let mut acc = num_bigint::BigInt::zero();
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

fn range_admits_big(
    range: domain::Range,
    act_scaled: &num_bigint::BigInt,
    den: &num_bigint::BigInt,
) -> bool {
    match range {
        domain::Range::Equal(v) => *act_scaled == den * v,
        domain::Range::AtLeast(v) => *act_scaled >= den * v,
        domain::Range::AtMost(v) => *act_scaled <= den * v,
        domain::Range::Between(b) => {
            *act_scaled >= den * b.lower() && *act_scaled <= den * b.upper()
        }
    }
}

#[cfg(test)]
mod unit_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use milp_core::domain;
    use milp_exact::number;
    use milp_simplex::session::snapshot as simplex_snapshot;

    #[test]
    fn verify_primals_big_promotes_nonbasic_i128_accumulator_on_overflow() {
        let free_col = crate::verify::ActiveCol {
            lower: 0,
            upper: 0,
            free_lower: crate::verify::SideFreedom::Free,
            free_upper: crate::verify::SideFreedom::Free,
        };
        let bound_col = crate::verify::ActiveCol {
            lower: i64::MIN,
            upper: i64::MAX,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        };
        let cols = [free_col, bound_col, bound_col, bound_col];
        // Three nonbasic terms each contribute i64::MIN * i64::MIN = 2^126, overflowing i128 on
        // the second addition and verifying cancellation against the large basic term.
        let row_terms = [
            (0_usize, 1_i64),
            (1_usize, i64::MIN),
            (2_usize, i64::MIN),
            (3_usize, i64::MIN),
        ];
        let rows = [crate::verify::RowInfo {
            terms: &row_terms,
            range: Some(domain::Range::Equal(0)),
            box_lower: 0,
            box_upper: 0,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        }];
        let costs_min = [0_i64, i64::MIN, i64::MIN, i64::MIN];
        let col_statuses = [
            simplex_snapshot::Status::Basic,
            simplex_snapshot::Status::Lower,
            simplex_snapshot::Status::Lower,
            simplex_snapshot::Status::Lower,
        ];
        let row_statuses = [simplex_snapshot::Status::Lower];
        let col_to_basic = [0_u32, u32::MAX, u32::MAX, u32::MAX];
        let nonbasic_vals = [0_i64, i64::MIN, i64::MIN, i64::MIN];
        let ctx = crate::verify::EvalContext {
            cols: &cols,
            rows: &rows,
            costs_min: &costs_min,
            offset_min: 0,
            col_statuses: &col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &[],
            need_duals: crate::verify::NeedDuals::Yes,
        };

        let x_den = num_bigint::BigInt::from(1_i128);
        let one_term = num_bigint::BigInt::from(i64::MIN) * num_bigint::BigInt::from(i64::MIN);
        let nb_sum = &one_term * 3_i64;
        let x_b_nums = [-&nb_sum];
        let obj_num = super::check_primals_big_obj(&ctx, &nonbasic_vals, &x_b_nums, &x_den)
            .expect("big primal obj check");
        let crate::verify::PrimalCheck::Exact {
            scaled_primals,
            objective_min,
        } = super::finish_primal_big(&ctx, &nonbasic_vals, &x_b_nums, &x_den, obj_num)
            .expect("big primal verification must promote i128 overflow cleanly")
        else {
            panic!("expected exact primal check");
        };
        assert_eq!(
            scaled_primals.first(),
            Some(&number::Rational::from_big(
                num_rational::BigRational::from_integer(-&nb_sum)
            ))
        );
        assert_eq!(
            objective_min,
            number::Rational::from_big(num_rational::BigRational::from_integer(nb_sum))
        );

        // Negative i128 overflow with x_den > 1: three nonbasic terms each contribute
        // i64::MIN * i64::MAX = -2^126 + 2^63, overflowing i128 negatively on the third addition.
        let neg_rows = [crate::verify::RowInfo {
            terms: &row_terms,
            range: Some(domain::Range::AtMost(0)),
            box_lower: 0,
            box_upper: 0,
            free_lower: crate::verify::SideFreedom::Bounded,
            free_upper: crate::verify::SideFreedom::Bounded,
        }];
        let neg_costs_min = [1_i64, i64::MIN, i64::MIN, i64::MIN];
        let neg_col_statuses = [
            simplex_snapshot::Status::Basic,
            simplex_snapshot::Status::Upper,
            simplex_snapshot::Status::Upper,
            simplex_snapshot::Status::Upper,
        ];
        let neg_nonbasic_vals = [0_i64, i64::MAX, i64::MAX, i64::MAX];
        let neg_ctx = crate::verify::EvalContext {
            cols: &cols,
            rows: &neg_rows,
            costs_min: &neg_costs_min,
            offset_min: 0,
            col_statuses: &neg_col_statuses,
            row_statuses: &row_statuses,
            col_to_basic: &col_to_basic,
            nonbasic_rows: &[],
            need_duals: crate::verify::NeedDuals::Yes,
        };
        let neg_x_den = num_bigint::BigInt::from(6_i128);
        let neg_one_term = num_bigint::BigInt::from(i64::MIN) * num_bigint::BigInt::from(i64::MAX);
        let neg_nb_sum = &neg_one_term * 3_i64;
        let neg_x_b_nums = [-&neg_nb_sum * 6_i64 - 2_i64];
        let neg_obj_num =
            super::check_primals_big_obj(&neg_ctx, &neg_nonbasic_vals, &neg_x_b_nums, &neg_x_den)
                .expect("neg big primal obj check");
        let crate::verify::PrimalCheck::Exact {
            scaled_primals: neg_primals,
            objective_min: neg_obj,
        } = super::finish_primal_big(
            &neg_ctx,
            &neg_nonbasic_vals,
            &neg_x_b_nums,
            &neg_x_den,
            neg_obj_num,
        )
        .expect("big primal verification must promote negative i128 overflow with x_den > 1")
        else {
            panic!("expected exact primal check");
        };
        let expected_x0 = number::Rational::from_big(num_rational::BigRational::new(
            -&neg_nb_sum * 6_i64 - 2_i64,
            neg_x_den,
        ));
        assert_eq!(neg_primals.first(), Some(&expected_x0));
        assert_eq!(neg_obj, number::Rational::new(-1, 3).unwrap());
    }
}
