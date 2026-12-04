//! Base-`P` binary-splitting digit evaluation and 4-way blocked Mersenne polynomial arithmetic.
//!
//! Supports p-adic lifting following John D. Dixon (1982), "Exact solution of linear equations
//! using p-adic expansions", Numerische Mathematik 40(1):137-141, with stack-buffered 32-digit
//! leaves and 4-way output-blocked multiplication modulo `P = 2^61 - 1`.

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

pub(super) fn eval_coord(digits: &[Vec<u64>], col: usize, p_powers: &[BigInt]) -> BigInt {
    eval_range(digits, 0, digits.len(), col, p_powers)
}

fn eval_range(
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
        return BigInt::from(i128::from(d1) * modular::P_I128 + i128::from(d0));
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = start + (1_usize << bit);
    let low = eval_range(digits, start, mid, col, p_powers);
    let high = eval_range(digits, mid, end, col, p_powers);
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

// Computes `(x / PRIME, (x % PRIME) as u64)` without division.
pub(super) fn div_rem_mersenne(mut x: u128) -> (u128, u64) {
    let mut q = 0_u128;
    while x >= modular::P_U128 {
        let high = x >> 61;
        let low = x & modular::P_U128;
        if high == 0 {
            return (q + 1, 0);
        }
        q += high;
        x = high + low;
    }

    (q, x as u64)
}

pub(super) fn to_base_p(value: &BigInt, p_big: &BigInt) -> Vec<u64> {
    if value.is_zero() || value.is_negative() {
        return Vec::new();
    }
    if let Some(mut v) = value.to_u128() {
        let mut out = Vec::new();
        while v > 0 {
            let (q, r) = div_rem_mersenne(v);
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

pub(super) fn mul_mod_pk(col_rev: &[u64], den_digits: &[u64], out: &mut [u64]) {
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
            let (q0, r0) = div_rem_mersenne(b0);
            let (q1, r1) = div_rem_mersenne(b1);
            let (q2, r2) = div_rem_mersenne(b2);
            let (q3, r3) = div_rem_mersenne(b3);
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
            let (q, rem) = div_rem_mersenne(acc_l + carry);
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
            let (q, r) = div_rem_mersenne(block);
            next_carry += q;
            digit_acc += u128::from(r);
        }

        let (q, rem) = div_rem_mersenne(digit_acc);
        *slot = rem;
        carry = next_carry + q;
    }
}

pub(super) fn eval_slice(digits: &[u64], p_powers: &[BigInt]) -> BigInt {
    let Some(last) = digits.iter().rposition(|&d| d != 0) else {
        return BigInt::zero();
    };
    digits
        .get(..=last)
        .map_or_else(BigInt::zero, |slice| eval_slice_range(slice, p_powers))
}

fn eval_slice_range(digits: &[u64], p_powers: &[BigInt]) -> BigInt {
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
        return BigInt::from(i128::from(d1) * modular::P_I128 + i128::from(d0));
    }
    if len <= EVAL_LEAF {
        return eval_slice_leaf(digits);
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = 1_usize << bit;
    let (low_slice, high_slice) = digits.split_at(mid);
    let low = eval_slice_range(low_slice, p_powers);
    let high = eval_slice_range(high_slice, p_powers);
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

fn eval_slice_leaf(digits: &[u64]) -> BigInt {
    let mut limbs = [0_u64; EVAL_LEAF];
    let mut used = 0_usize;
    for &digit in digits.iter().rev() {
        let mut carry = u128::from(digit);
        for slot in limbs.iter_mut().take(used) {
            let val = u128::from(*slot) * modular::P_U128 + carry;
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
