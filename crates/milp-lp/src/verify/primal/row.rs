//! Original-space common-denominator primal checks and single-row rational verification.

use std::cmp::Ordering;

use num_traits::Zero as _;

use milp_exact::{integer, number};

use super::acc;

pub(super) fn verify_orig_primals_i128(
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
        if !super::range_admits_i128(range, act, den)? {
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
    let mut cmp_scratch = acc::CompareScratch::new();
    for (&(lo, hi), x) in prime_bounds.iter().zip(primals) {
        if let Some(l) = lo
            && cmp_scratch.cmp_big_vs_mul_i64(x, den, l) == Ordering::Less
        {
            return false;
        }
        if let Some(u) = hi
            && cmp_scratch.cmp_big_vs_mul_i64(x, den, u) == Ordering::Greater
        {
            return false;
        }
    }

    let mut act = acc::SplitAcc::new();
    for row in rows {
        let Some(range) = row.range else {
            continue;
        };
        act.clear();
        for &(c_idx, coeff) in &row.terms {
            let Some(x) = primals.get(c_idx) else {
                return false;
            };
            if coeff != 0 && !x.is_zero() {
                act.add_mul_bigint_i64(x, coeff);
            }
        }
        if !cmp_scratch.range_admits_split(range, &act, den) {
            return false;
        }
    }

    true
}

pub(super) fn verify_linear_row_i128(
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

pub(super) fn verify_linear_row_big(
    terms: &[(usize, i64)],
    lo: Option<i64>,
    hi: Option<i64>,
    values: &[number::Rational],
) -> bool {
    let mut row_den = num_bigint::BigInt::from(1_u8);
    let mut limbs_scratch = Vec::new();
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
        if let Some((_, den)) = val.as_ratio_i128() {
            let den_u = den.unsigned_abs();
            if den_u == 1 {
                continue;
            }
            if let Ok(den_u64) = u64::try_from(den_u) {
                let rem = bigint_mod_u64(&row_den, den_u64, &mut limbs_scratch);
                if rem != 0 {
                    let g = integer::gcd_u128(u128::from(den_u64), u128::from(rem));
                    let factor = den_u64 / u64::try_from(g).unwrap_or(1);
                    row_den = mul_bigint_u64(&row_den, factor);
                }
                continue;
            }
            let den_big = num_bigint::BigInt::from(den_u);
            let g = integer::gcd_bigint(&row_den, &den_big);
            if g != den_big {
                row_den = (&row_den / g) * den_big;
            }
            continue;
        }
        let big = val.to_big_rational();
        let g = integer::gcd_bigint(&row_den, big.denom());
        if g != *big.denom() {
            row_den = (&row_den / g) * big.denom();
        }
    }

    let mut total = acc::SplitAcc::new();
    let mut big_acc = num_bigint::BigInt::zero();
    let mut scale_buf = Vec::new();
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
        if let Some((num, den)) = val.as_ratio_i128() {
            let den_u = den.unsigned_abs();
            if let Ok(den_u64) = u64::try_from(den_u) {
                div_bigint_u64_into(&mut scale_buf, &mut limbs_scratch, &row_den, den_u64);
                if let Some(cn) = i128::from(coeff).checked_mul(num) {
                    total.add_mul_u64_slice_i128(&scale_buf, cn);
                } else {
                    let scaled = num_bigint::BigInt::from(num) * coeff;
                    let mut tmp = acc::SplitAcc::new();
                    tmp.add_mul_u64_slice_i128(&scale_buf, 1);
                    total.add_mul_split_bigint(&tmp, &scaled);
                }
                continue;
            }
            let scale = &row_den / den;
            total.add_mul_bigint_i128(&(&scale * coeff), num);
            continue;
        }
        let big = val.to_big_rational();
        let scale = &row_den / big.denom();
        crate::verify::add_mul_i64(&mut big_acc, &(big.numer() * scale), coeff);
    }
    if !big_acc.is_zero() {
        total.add_mul_bigint_i64(&big_acc, 1);
    }

    let mut cmp_scratch = acc::CompareScratch::new();
    if let Some(l) = lo
        && cmp_scratch.cmp_split_vs_mul_i64(&total, &row_den, l) == Ordering::Less
    {
        return false;
    }
    if let Some(h) = hi
        && cmp_scratch.cmp_split_vs_mul_i64(&total, &row_den, h) == Ordering::Greater
    {
        return false;
    }

    true
}

fn bigint_mod_u64(x: &num_bigint::BigInt, d: u64, limbs_scratch: &mut Vec<u64>) -> u64 {
    if x.bits() <= 64 {
        return x.magnitude().iter_u64_digits().next().unwrap_or(0) % d;
    }
    limbs_scratch.clear();
    limbs_scratch.extend(x.magnitude().iter_u64_digits());
    let (mut rem, d_wide) = (0_u64, u128::from(d));
    for &limb in limbs_scratch.iter().rev() {
        rem = (((u128::from(rem) << 64) | u128::from(limb)) % d_wide) as u64;
    }
    rem
}

fn mul_bigint_u64(x: &num_bigint::BigInt, k: u64) -> num_bigint::BigInt {
    if k == 0 || x.is_zero() {
        return num_bigint::BigInt::zero();
    }
    if k == 1 {
        return x.clone();
    }
    if let Ok(k32) = u32::try_from(k) {
        return x * k32;
    }
    let cap = usize::try_from(x.bits() / 32)
        .unwrap_or(0)
        .saturating_add(3);
    let mut u32s = Vec::with_capacity(cap);
    let (mut carry, k_wide) = (0_u128, u128::from(k));
    for d in x.magnitude().iter_u32_digits() {
        let sum = u128::from(d) * k_wide + carry;
        u32s.push(sum as u32);
        carry = sum >> 32;
    }
    while carry != 0 {
        u32s.push(carry as u32);
        carry >>= 32;
    }
    num_bigint::BigInt::from_biguint(x.sign(), num_bigint::BigUint::new(u32s))
}

fn div_bigint_u64_into(
    out: &mut Vec<u64>,
    limbs_scratch: &mut Vec<u64>,
    x: &num_bigint::BigInt,
    d: u64,
) {
    out.clear();
    limbs_scratch.clear();
    limbs_scratch.extend(x.magnitude().iter_u64_digits());
    if limbs_scratch.is_empty() {
        return;
    }
    if d == 1 {
        std::mem::swap(out, limbs_scratch);
        while out.last() == Some(&0) {
            out.pop();
        }
        return;
    }
    let (mut rem, d_wide) = (0_u64, u128::from(d));
    out.reserve(limbs_scratch.len());
    for &limb in limbs_scratch.iter().rev() {
        let cur = (u128::from(rem) << 64) | u128::from(limb);
        let q = (cur / d_wide) as u64;
        rem = (cur % d_wide) as u64;
        if q != 0 || !out.is_empty() {
            out.push(q);
        }
    }
    out.reverse();
}
