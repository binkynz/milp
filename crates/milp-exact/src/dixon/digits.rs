//! Base-`P` binary-splitting digit evaluation and 4-way blocked modular polynomial arithmetic.
//!
//! Supports p-adic lifting following John D. Dixon (1982), "Exact solution of linear equations
//! using p-adic expansions", Numerische Mathematik 40(1):137-141, with stack-buffered 32-digit
//! leaves and 4-way output-blocked multiplication modulo 61-bit primes `P_1 = 2^61 - 1` and
//! `P_2 = 2^61 - 31`.

use num_bigint::{BigInt, Sign};
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use super::modular;

const MUL_CHUNK: usize = 64;
const EVAL_LEAF: usize = 32;

pub(super) fn ensure_p_powers(len: usize, p_powers: &mut Vec<BigInt>) {
    while (1_usize << p_powers.len()) <= len {
        let Some(last) = p_powers.last() else {
            break;
        };
        let next = last * last;
        p_powers.push(next);
    }
}

pub(super) fn modulus_pow(len: usize, p_powers: &mut Vec<BigInt>) -> BigInt {
    ensure_p_powers(len, p_powers);
    let mut acc = BigInt::one();
    for (bit, power) in p_powers.iter().enumerate() {
        if (len >> bit) & 1 == 1 {
            acc *= power;
        }
    }

    acc
}

pub(super) fn eval_coord<P: modular::PrimeSpec>(
    digits: &[Vec<u64>],
    col: usize,
    p_powers: &[BigInt],
) -> BigInt {
    eval_range::<P>(digits, 0, digits.len(), col, p_powers)
}

fn eval_range<P: modular::PrimeSpec>(
    digits: &[Vec<u64>],
    start: usize,
    end: usize,
    col: usize,
    p_powers: &[BigInt],
) -> BigInt {
    let len = end.saturating_sub(start);
    if len == 0 {
        return BigInt::zero();
    }
    if len == 1 {
        let d0 = digits
            .get(start)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        return BigInt::from(d0);
    }
    if len == 2 {
        let d0 = digits
            .get(start)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        let d1 = digits
            .get(start + 1)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        if d1 == 0 {
            return BigInt::from(d0);
        }
        return BigInt::from(i128::from(d1) * P::P_I128 + i128::from(d0));
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = start + (1_usize << bit);
    let low = eval_range::<P>(digits, start, mid, col, p_powers);
    let high = eval_range::<P>(digits, mid, end, col, p_powers);
    if high.is_zero() {
        return low;
    }
    let Some(power) = p_powers.get(bit) else {
        return BigInt::zero();
    };
    let shifted = high * power;
    if low.is_zero() {
        shifted
    } else {
        low + shifted
    }
}

// Computes `(x / P, (x % P) as u64)` via two pseudo-Mersenne folds without hardware division.
#[inline]
pub(super) fn div_rem_p<P: modular::PrimeSpec>(x: u128) -> (u128, u64) {
    let q0 = x >> modular::PRIME_BITS;
    let r0 = x & modular::MASK61;
    let s0 = P::COMPLEMENT * q0 + r0;
    let q1 = s0 >> modular::PRIME_BITS;
    let r1 = s0 & modular::MASK61;
    let s1 = P::COMPLEMENT * q1 + r1;
    let extra = u128::from(s1 >= P::P_U128);
    let rem = (s1 - extra * P::P_U128) as u64;
    (q0 + q1 + extra, rem)
}

pub(super) fn to_base_p<P: modular::PrimeSpec>(value: &BigInt, p_big: &BigInt) -> Vec<u64> {
    if value.is_zero() || value.is_negative() {
        return Vec::new();
    }
    if let Some(mut v) = value.to_u128() {
        let mut out = Vec::new();
        while v > 0 {
            let (q, r) = div_rem_p::<P>(v);
            out.push(r);
            v = q;
        }
        return out;
    }

    let mut cur = value.clone();
    let mut out = Vec::new();
    while cur.is_positive() {
        let rem = (&cur % p_big).to_u64().unwrap_or(0);
        out.push(rem);
        cur /= p_big;
    }
    out
}

pub(super) fn gather_col_digits_rev(digits: &[Vec<u64>], col: usize, col_rev: &mut [u64]) -> bool {
    let mut nonzero = false;
    for (slot, step) in col_rev.iter_mut().rev().zip(digits) {
        let val = step.get(col).copied().unwrap_or(0);
        *slot = val;
        if val != 0 {
            nonzero = true;
        }
    }
    nonzero
}

pub(super) fn mul_mod_pk<P: modular::PrimeSpec>(
    col_rev: &[u64],
    den_digits: &[u64],
    out: &mut [u64],
) {
    let k = col_rev.len();
    if let [1] = den_digits {
        for (slot, &digit) in out.iter_mut().zip(col_rev.iter().rev()) {
            *slot = digit;
        }
        return;
    }
    if den_digits.is_empty() {
        out.fill(0);
        return;
    }

    let m = den_digits.len();
    let mut carry = 0_u128;
    let mut t = 0_usize;

    while t + 4 <= out.len() && t + 4 <= k {
        let start3 = k - 4 - t;
        let lim0 = (t + 1).min(m);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (0_u128, 0_u128, 0_u128, 0_u128);
        let (mut nc0, mut nc1, mut nc2, mut nc3) = (0_u128, 0_u128, 0_u128, 0_u128);

        let mut offset = 0_usize;
        while offset < lim0 {
            let end = (offset + MUL_CHUNK).min(lim0);
            let den_chunk = den_digits.get(offset..end).unwrap_or(&[]);
            let col_chunk = col_rev
                .get(start3 + offset..start3 + end + 3)
                .unwrap_or(&[]);
            let (mut b0, mut b1, mut b2, mut b3) = (0_u128, 0_u128, 0_u128, 0_u128);
            for (&den_d, col_w) in den_chunk.iter().zip(col_chunk.windows(4)) {
                if let [c3, c2, c1, c0] = *col_w {
                    let d = u128::from(den_d);
                    b0 += d * u128::from(c0);
                    b1 += d * u128::from(c1);
                    b2 += d * u128::from(c2);
                    b3 += d * u128::from(c3);
                }
            }
            let (q0, r0) = div_rem_p::<P>(b0);
            let (q1, r1) = div_rem_p::<P>(b1);
            let (q2, r2) = div_rem_p::<P>(b2);
            let (q3, r3) = div_rem_p::<P>(b3);
            nc0 += q0;
            nc1 += q1;
            nc2 += q2;
            nc3 += q3;
            acc0 += u128::from(r0);
            acc1 += u128::from(r1);
            acc2 += u128::from(r2);
            acc3 += u128::from(r3);
            offset = end;
        }

        let mut accs = [acc0, acc1, acc2, acc3];
        let ncs = [nc0, nc1, nc2, nc3];
        for lane in 1..4_usize {
            let lim_l = (t + 1 + lane).min(m);
            let start_l = k - 1 - (t + lane);
            for j in lim0..lim_l {
                let den_d = den_digits.get(j).copied().unwrap_or(0);
                let a_d = col_rev.get(start_l + j).copied().unwrap_or(0);
                if let Some(slot) = accs.get_mut(lane) {
                    *slot += u128::from(den_d) * u128::from(a_d);
                }
            }
        }

        for lane in 0..4_usize {
            let acc_l = accs.get(lane).copied().unwrap_or(0);
            let nc_l = ncs.get(lane).copied().unwrap_or(0);
            let (q, rem) = div_rem_p::<P>(acc_l + carry);
            if let Some(slot) = out.get_mut(t + lane) {
                *slot = rem;
            }
            carry = nc_l + q;
        }
        t += 4;
    }

    for (idx, slot) in out.iter_mut().enumerate().skip(t) {
        let lim = (idx + 1).min(m);
        let Some(start) = k.checked_sub(1 + idx) else {
            break;
        };
        let den_slice = den_digits.get(..lim).unwrap_or(&[]);
        let col_slice = col_rev.get(start..start + lim).unwrap_or(&[]);
        let mut digit_acc = carry;
        let mut next_carry = 0_u128;

        for (den_chunk, col_chunk) in den_slice.chunks(MUL_CHUNK).zip(col_slice.chunks(MUL_CHUNK)) {
            let mut block = 0_u128;
            for (&den_d, &a_d) in den_chunk.iter().zip(col_chunk) {
                block += u128::from(a_d) * u128::from(den_d);
            }
            let (q, r) = div_rem_p::<P>(block);
            next_carry += q;
            digit_acc += u128::from(r);
        }

        let (q, rem) = div_rem_p::<P>(digit_acc);
        *slot = rem;
        carry = next_carry + q;
    }
}

pub(super) fn eval_slice<P: modular::PrimeSpec>(digits: &[u64], p_powers: &[BigInt]) -> BigInt {
    let Some(last) = digits.iter().rposition(|&d| d != 0) else {
        return BigInt::zero();
    };
    digits
        .get(..=last)
        .map_or_else(BigInt::zero, |slice| eval_slice_range::<P>(slice, p_powers))
}

fn eval_slice_range<P: modular::PrimeSpec>(digits: &[u64], p_powers: &[BigInt]) -> BigInt {
    let len = digits.len();
    if len == 0 {
        return BigInt::zero();
    }
    if len == 1 {
        return BigInt::from(digits.first().copied().unwrap_or(0));
    }
    if len == 2 {
        let d0 = digits.first().copied().unwrap_or(0);
        let d1 = digits.get(1).copied().unwrap_or(0);
        if d1 == 0 {
            return BigInt::from(d0);
        }
        return BigInt::from(i128::from(d1) * P::P_I128 + i128::from(d0));
    }
    if len <= EVAL_LEAF {
        return eval_slice_leaf::<P>(digits);
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = 1_usize << bit;
    let (low_slice, high_slice) = digits.split_at(mid);
    let low = eval_slice_range::<P>(low_slice, p_powers);
    let high = eval_slice_range::<P>(high_slice, p_powers);
    if high.is_zero() {
        return low;
    }
    let Some(power) = p_powers.get(bit) else {
        return BigInt::zero();
    };
    let shifted = high * power;
    if low.is_zero() {
        shifted
    } else {
        low + shifted
    }
}

fn eval_slice_leaf<P: modular::PrimeSpec>(digits: &[u64]) -> BigInt {
    let mut limbs = [0_u64; EVAL_LEAF];
    let mut used = 0_usize;
    for &digit in digits.iter().rev() {
        let mut carry = u128::from(digit);
        for slot in limbs.iter_mut().take(used) {
            let val = u128::from(*slot) * P::P_U128 + carry;
            *slot = val as u64;
            carry = val >> 64;
        }
        if carry != 0
            && let Some(slot) = limbs.get_mut(used)
        {
            *slot = carry as u64;
            used += 1;
        }
    }
    if used == 0 {
        return BigInt::zero();
    }
    let mut words = [0_u32; EVAL_LEAF * 2];
    for (idx, &limb) in limbs.iter().take(used).enumerate() {
        if let Some(lo) = words.get_mut(idx * 2) {
            *lo = limb as u32;
        }
        if let Some(hi) = words.get_mut(idx * 2 + 1) {
            *hi = (limb >> 32) as u32;
        }
    }
    BigInt::from_slice(Sign::Plus, words.get(..used * 2).unwrap_or(&[]))
}

const KARA_LEAF: usize = 32;

pub(super) fn gather_col_digits_le(digits: &[Vec<u64>], col: usize, col_le: &mut [u64]) -> bool {
    let mut nonzero = false;
    for (slot, step) in col_le.iter_mut().zip(digits) {
        let val = step.get(col).copied().unwrap_or(0);
        *slot = val;
        if val != 0 {
            nonzero = true;
        }
    }
    nonzero
}

pub(super) fn transpose_digits_le(digits: &[Vec<u64>], unknowns: usize) -> Vec<u64> {
    let k = digits.len();
    let mut out = vec![0_u64; unknowns.saturating_mul(k)];
    const STRIP: usize = 64;
    for col_start in (0..unknowns).step_by(STRIP) {
        let col_end = (col_start + STRIP).min(unknowns);
        for (step_idx, step_row) in digits.iter().enumerate() {
            let Some(src_strip) = step_row.get(col_start..col_end) else {
                continue;
            };
            for (offset, &val) in src_strip.iter().enumerate() {
                if val != 0
                    && let Some(slot) = out.get_mut((col_start + offset) * k + step_idx)
                {
                    *slot = val;
                }
            }
        }
    }
    out
}

#[cfg(test)]
pub(super) fn mul_mod_pk_le<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let mut scratch = Vec::new();
    mul_mod_pk_le_into::<P>(a, b, out, &mut scratch);
}

pub(super) fn mul_mod_pk_le_into<P: modular::PrimeSpec>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut Vec<u64>,
) {
    let k = out.len();
    if k == 0 {
        return;
    }
    if let [1] = b {
        let copy = k.min(a.len());
        if let (Some(dst), Some(src)) = (out.get_mut(..copy), a.get(..copy)) {
            dst.copy_from_slice(src);
        }
        if let Some(tail) = out.get_mut(copy..) {
            tail.fill(0);
        }
        return;
    }
    let a_clamped = a.get(..k.min(a.len())).unwrap_or(a);
    let b_clamped = b.get(..k.min(b.len())).unwrap_or(b);
    let (lhs, rhs) = if a_clamped.len() >= b_clamped.len() {
        (a_clamped, b_clamped)
    } else {
        (b_clamped, a_clamped)
    };
    if rhs.is_empty() {
        out.fill(0);
        return;
    }
    if rhs.len() <= KARA_LEAF || k < 2 * KARA_LEAF {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    }
    let needed = k.saturating_mul(6).max(256);
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }
    mul_mod_pk_le_scratch::<P>(lhs, rhs, out, scratch);
}

fn mul_mod_pk_le_scratch<P: modular::PrimeSpec>(
    lhs: &[u64],
    rhs: &[u64],
    out: &mut [u64],
    scratch: &mut [u64],
) {
    let k = out.len();
    if k == 0 {
        return;
    }
    let a_clamped = lhs.get(..k.min(lhs.len())).unwrap_or(lhs);
    let b_clamped = rhs.get(..k.min(rhs.len())).unwrap_or(rhs);
    let (lhs, rhs) = if a_clamped.len() >= b_clamped.len() {
        (a_clamped, b_clamped)
    } else {
        (b_clamped, a_clamped)
    };
    if rhs.is_empty() {
        out.fill(0);
        return;
    }
    if rhs.len() <= KARA_LEAF || k < 2 * KARA_LEAF {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    }
    let h = k / 2;
    let hi_len = k - h;
    let Some((hi, rest)) = scratch.split_at_mut_checked(hi_len) else {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    };
    let a_mid = h.min(lhs.len());
    let b_mid = h.min(rhs.len());
    let (a0, a1) = lhs.split_at(a_mid);
    let (b0, b1) = rhs.split_at(b_mid);
    let p0_len = a0.len() + b0.len();
    if let Some(p0_out) = out.get_mut(..p0_len) {
        mul_base_p_full_scratch::<P>(a0, b0, p0_out, rest);
    }
    if let Some(tail) = out.get_mut(p0_len..) {
        tail.fill(0);
    }
    if !b1.is_empty() {
        hi.fill(0);
        mul_mod_pk_le_scratch::<P>(a0, b1, hi, rest);
        add_base_p_at::<P>(out, h, hi);
    }
    if !a1.is_empty() {
        hi.fill(0);
        mul_mod_pk_le_scratch::<P>(a1, b0, hi, rest);
        add_base_p_at::<P>(out, h, hi);
    }
    if k & 1 == 1
        && let (Some(&a_top), Some(&b_top), Some(last)) = (a1.first(), b1.first(), out.last_mut())
    {
        let prod = u128::from(a_top) * u128::from(b_top);
        let (_, term) = div_rem_p::<P>(prod);
        let mut sum = *last + term;
        if sum >= P::PRIME {
            sum -= P::PRIME;
        }
        *last = sum;
    }
}

fn schoolbook_base_p_le<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
    if out.len() <= 128 && b.len() <= KARA_LEAF {
        let mut acc = [0_u128; 128];
        let out_len = out.len();
        for (i, &av) in a.iter().take(out_len).enumerate() {
            if av == 0 {
                continue;
            }
            let a_u = u128::from(av);
            let limit = (out_len - i).min(b.len());
            if let (Some(dst), Some(bs)) = (acc.get_mut(i..i + limit), b.get(..limit)) {
                for (d, &bv) in dst.iter_mut().zip(bs) {
                    *d += a_u * u128::from(bv);
                }
            }
        }
        let mut carry = 0_u128;
        for (slot, &sum) in out.iter_mut().zip(&acc) {
            let (q, rem) = div_rem_p::<P>(sum + carry);
            *slot = rem;
            carry = q;
        }
        return;
    }
    let mut carry = 0_u128;
    for (t, slot) in out.iter_mut().enumerate() {
        let j_lo = (t + 1).saturating_sub(a.len());
        let j_hi = (t + 1).min(b.len());
        if j_lo >= j_hi {
            let (q, rem) = div_rem_p::<P>(carry);
            *slot = rem;
            carry = q;
            continue;
        }
        let i_lo = (t + 1) - j_hi;
        let i_hi = (t + 1) - j_lo;
        let mut acc = carry;
        if let (Some(a_sl), Some(b_sl)) = (a.get(i_lo..i_hi), b.get(j_lo..j_hi)) {
            for (&av, &bv) in a_sl.iter().rev().zip(b_sl) {
                acc += u128::from(av) * u128::from(bv);
            }
        }
        let (q, rem) = div_rem_p::<P>(acc);
        *slot = rem;
        carry = q;
    }
}

fn trim_len(xs: &[u64]) -> usize {
    xs.iter().rposition(|&d| d != 0).map_or(0, |i| i + 1)
}

#[cfg(test)]
fn mul_base_p_full<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let mut scratch = vec![0_u64; (a.len() + b.len()).saturating_mul(6).max(256)];
    mul_base_p_full_scratch::<P>(a, b, out, &mut scratch);
}

fn mul_base_p_full_scratch<P: modular::PrimeSpec>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut [u64],
) {
    let a_len = trim_len(a);
    let b_len = trim_len(b);
    let a = a.get(..a_len).unwrap_or(&[]);
    let b = b.get(..b_len).unwrap_or(&[]);
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        out.fill(0);
        return;
    }
    let prod_len = a.len() + b.len();
    if b.len() <= KARA_LEAF {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        if let Some(tail) = out.get_mut(prod_len..) {
            tail.fill(0);
        }
        return;
    }
    let h = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(h);
    if b.len() <= h {
        let p0_len = a0.len() + b.len();
        if let Some(dst) = out.get_mut(..p0_len) {
            mul_base_p_full_scratch::<P>(a0, b, dst, scratch);
        }
        if let Some(tail) = out.get_mut(p0_len..) {
            tail.fill(0);
        }
        let p1_len = a1.len() + b.len();
        let Some((p1, rest)) = scratch.split_at_mut_checked(p1_len) else {
            if let Some(dst) = out.get_mut(..prod_len) {
                schoolbook_base_p_le::<P>(a, b, dst);
            }
            return;
        };
        mul_base_p_full_scratch::<P>(a1, b, p1, rest);
        add_base_p_at::<P>(out, h, p1);
        return;
    }
    let (b0, b1) = b.split_at(h);
    let z0_len = 2 * h;
    if let Some(dst0) = out.get_mut(..z0_len) {
        mul_base_p_full_scratch::<P>(a0, b0, dst0, scratch);
    }
    let z2_len = a1.len() + b1.len();
    if let Some(dst2) = out.get_mut(z0_len..z0_len + z2_len) {
        mul_base_p_full_scratch::<P>(a1, b1, dst2, scratch);
    }
    if let Some(tail) = out.get_mut(z0_len + z2_len..) {
        tail.fill(0);
    }

    let sa_cap = a0.len().max(a1.len()) + 1;
    let sb_cap = b0.len().max(b1.len()) + 1;
    let Some((sum_a_buf, rest1)) = scratch.split_at_mut_checked(sa_cap) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    let sa_len = add_base_p_buf::<P>(a0, a1, sum_a_buf);
    let Some((sum_b_buf, rest2)) = rest1.split_at_mut_checked(sb_cap) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    let sb_len = add_base_p_buf::<P>(b0, b1, sum_b_buf);
    let Some((z1_buf, rest3)) = rest2.split_at_mut_checked(sa_len + sb_len) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    mul_base_p_full_scratch::<P>(
        sum_a_buf.get(..sa_len).unwrap_or(&[]),
        sum_b_buf.get(..sb_len).unwrap_or(&[]),
        z1_buf,
        rest3,
    );
    if let Some(z0) = out.get(..z0_len) {
        sub_base_p_in_place::<P>(z1_buf, z0);
    }
    if let Some(z2) = out.get(z0_len..z0_len + z2_len) {
        sub_base_p_in_place::<P>(z1_buf, z2);
    }
    add_base_p_at::<P>(out, h, z1_buf);
}

fn add_base_p_buf<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) -> usize {
    let max_len = a.len().max(b.len());
    let mut carry = 0_u64;
    let mut written = 0_usize;
    for i in 0..max_len {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        let mut sum = av + bv + carry;
        if sum >= P::PRIME {
            sum -= P::PRIME;
            carry = 1;
        } else {
            carry = 0;
        }
        if let Some(slot) = out.get_mut(i) {
            *slot = sum;
            written = i + 1;
        }
    }
    if carry != 0
        && let Some(slot) = out.get_mut(written)
    {
        *slot = carry;
        written += 1;
    }
    trim_len(out.get(..written).unwrap_or(&[]))
}

fn add_base_p_at<P: modular::PrimeSpec>(acc: &mut [u64], offset: usize, term: &[u64]) {
    let term_len = trim_len(term);
    let mut carry = 0_u64;
    let Some(dst) = acc.get_mut(offset..) else {
        return;
    };
    for (idx, slot) in dst.iter_mut().enumerate() {
        let tv = if idx < term_len {
            term.get(idx).copied().unwrap_or(0)
        } else {
            if carry == 0 {
                break;
            }
            0
        };
        let mut sum = *slot + tv + carry;
        if sum >= P::PRIME {
            sum -= P::PRIME;
            carry = 1;
        } else {
            carry = 0;
        }
        *slot = sum;
    }
}

fn sub_base_p_in_place<P: modular::PrimeSpec>(acc: &mut [u64], rhs: &[u64]) {
    let rhs_len = trim_len(rhs);
    let mut borrow = 0_u64;
    for (idx, slot) in acc.iter_mut().enumerate() {
        let rv = if idx < rhs_len {
            rhs.get(idx).copied().unwrap_or(0)
        } else {
            if borrow == 0 {
                break;
            }
            0
        };
        let sub = rv + borrow;
        if *slot >= sub {
            *slot -= sub;
            borrow = 0;
        } else {
            *slot = *slot + P::PRIME - sub;
            borrow = 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use crate::dixon::{digits, modular};

    fn check_karatsuba_for_prime<P: modular::PrimeSpec>() {
        let p_big = BigInt::from(P::PRIME);
        let mut p_powers = vec![p_big];
        for (n, m) in [(65_usize, 40_usize), (101, 85), (201, 185), (396, 386)] {
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(m);
            let mut state = (n as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for _ in 0..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                a.push(state % P::PRIME);
            }
            for _ in 0..m {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                b.push(state % P::PRIME);
            }
            let mut out = vec![0_u64; n + m];
            digits::mul_base_p_full::<P>(&a, &b, &mut out);
            digits::modulus_pow(n + m + 2, &mut p_powers);
            assert_eq!(
                digits::eval_slice::<P>(&out, &p_powers),
                digits::eval_slice::<P>(&a, &p_powers) * digits::eval_slice::<P>(&b, &p_powers),
                "mul_base_p_full failed at ({n}, {m})"
            );
        }
        for (len_a, len_b, k) in [(45, 41, 45), (120, 95, 110), (396, 386, 402)] {
            let mut a = Vec::with_capacity(len_a);
            let mut b = Vec::with_capacity(len_b);
            let mut state = (len_a as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for _ in 0..len_a {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                a.push(state % P::PRIME);
            }
            for _ in 0..len_b {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                b.push(state % P::PRIME);
            }
            let mut out = vec![0_u64; k];
            digits::mul_mod_pk_le::<P>(&a, &b, &mut out);

            let modulus = digits::modulus_pow(k, &mut p_powers);
            let a_big = digits::eval_slice::<P>(&a, &p_powers);
            let b_big = digits::eval_slice::<P>(&b, &p_powers);
            let out_big = digits::eval_slice::<P>(&out, &p_powers);
            assert_eq!(
                out_big,
                (a_big * b_big) % &modulus,
                "case ({len_a}, {len_b}, {k})"
            );
        }
        // Carry cascade of all PRIME - 1 digits.
        let a = vec![P::PRIME - 1; 100];
        let b = vec![P::PRIME - 1; 90];
        let mut out = vec![0_u64; 105];
        digits::mul_mod_pk_le::<P>(&a, &b, &mut out);
        let modulus = digits::modulus_pow(105, &mut p_powers);
        assert_eq!(
            digits::eval_slice::<P>(&out, &p_powers),
            (digits::eval_slice::<P>(&a, &p_powers) * digits::eval_slice::<P>(&b, &p_powers))
                % modulus
        );
    }

    #[test]
    fn karatsuba_mul_mod_pk_matches_bigint() {
        check_karatsuba_for_prime::<modular::PrimaryPrime>();
        check_karatsuba_for_prime::<modular::SecondaryPrime>();
    }
}
