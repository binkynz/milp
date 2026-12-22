//! Zero-allocation sign-separated `u64`-limb accumulators for exact dual verification.

use std::cmp::Ordering;

use num_traits::{Signed as _, Zero as _};

/// Sign-separated arbitrary-precision integer accumulator representing `pos - neg`.
#[derive(Clone, Default)]
pub(super) struct SplitAcc {
    pub(super) pos: Vec<u64>,
    pub(super) neg: Vec<u64>,
}

impl SplitAcc {
    #[inline]
    pub(super) fn is_zero(&self) -> bool {
        trim_slice(&self.pos) == trim_slice(&self.neg)
    }

    #[inline]
    pub(super) fn add_mul_u64_slice_i64(&mut self, limbs: &[u64], y_neg: bool, coeff: i64) {
        if coeff == 0 || limbs.is_empty() {
            return;
        }
        let dst = if y_neg ^ (coeff < 0) {
            &mut self.neg
        } else {
            &mut self.pos
        };
        let k = coeff.unsigned_abs();
        if dst.is_empty() {
            dst.reserve(limbs.len().saturating_add(usize::from(k > 1)));
        }
        add_mul_u64_iter_shifted(dst, limbs.iter().copied(), k, 0);
    }

    #[inline]
    pub(super) fn add_mul_bigint_i64(&mut self, x: &num_bigint::BigInt, coeff: i64) {
        if coeff == 0 || x.is_zero() {
            return;
        }
        let dst = if x.is_negative() ^ (coeff < 0) {
            &mut self.neg
        } else {
            &mut self.pos
        };
        add_mul_u64_iter_shifted(
            dst,
            x.magnitude().iter_u64_digits(),
            coeff.unsigned_abs(),
            0,
        );
    }

    #[inline]
    pub(super) fn add_mul_bigint_i128(&mut self, x: &num_bigint::BigInt, signed_val: i128) {
        if signed_val == 0 || x.is_zero() {
            return;
        }
        let dst = if x.is_negative() ^ (signed_val < 0) {
            &mut self.neg
        } else {
            &mut self.pos
        };
        let mag = signed_val.unsigned_abs();
        if let Ok(k64) = u64::try_from(mag) {
            add_mul_u64_iter_shifted(dst, x.magnitude().iter_u64_digits(), k64, 0);
        } else {
            add_mul_u64_iter_shifted(dst, x.magnitude().iter_u64_digits(), mag as u64, 0);
            add_mul_u64_iter_shifted(dst, x.magnitude().iter_u64_digits(), (mag >> 64) as u64, 1);
        }
    }

    #[inline]
    pub(super) fn add_mul_split_i64(&mut self, other: &Self, coeff: i64) {
        if coeff == 0 {
            return;
        }
        let (k, neg) = (coeff.unsigned_abs(), coeff < 0);
        let (op, on) = (trim_slice(&other.pos), trim_slice(&other.neg));
        if !op.is_empty() {
            let dst = if neg { &mut self.neg } else { &mut self.pos };
            add_mul_u64_iter_shifted(dst, op.iter().copied(), k, 0);
        }
        if !on.is_empty() {
            let dst = if neg { &mut self.pos } else { &mut self.neg };
            add_mul_u64_iter_shifted(dst, on.iter().copied(), k, 0);
        }
    }

    #[inline]
    pub(super) fn sign_class(&self) -> crate::verify::SignClass {
        match cmp_limbs(trim_slice(&self.pos), trim_slice(&self.neg)) {
            Ordering::Equal => crate::verify::SignClass::Zero,
            Ordering::Greater => crate::verify::SignClass::Positive,
            Ordering::Less => crate::verify::SignClass::Negative,
        }
    }

    #[must_use]
    pub(super) fn to_bigint(&self) -> num_bigint::BigInt {
        let (pos, neg) = (trim_slice(&self.pos), trim_slice(&self.neg));
        let (big, small, sign) = match cmp_limbs(pos, neg) {
            Ordering::Equal => return num_bigint::BigInt::zero(),
            Ordering::Greater => (pos, neg, num_bigint::Sign::Plus),
            Ordering::Less => (neg, pos, num_bigint::Sign::Minus),
        };
        let mut u32s = Vec::with_capacity(big.len().saturating_mul(2));
        let mut borrow = 0_u64;
        for (i, &b) in big.iter().enumerate() {
            let s = small.get(i).copied().unwrap_or(0);
            let (d1, b1) = b.overflowing_sub(s);
            let (d2, b2) = d1.overflowing_sub(borrow);
            borrow = u64::from(b1 || b2);
            u32s.push(d2 as u32);
            u32s.push((d2 >> 32) as u32);
        }
        while u32s.last() == Some(&0) {
            u32s.pop();
        }
        num_bigint::BigInt::from_biguint(sign, num_bigint::BigUint::new(u32s))
    }
}

/// Returns the sign of `c * y_den - (acc.pos - acc.neg)` without allocating `BigInt`s.
pub(super) fn sign_of_scaled_den_sub_split(
    c: i64,
    y_den: &num_bigint::BigInt,
    acc: &SplitAcc,
    mul_buf: &mut Vec<u64>,
    add_buf: &mut Vec<u64>,
) -> crate::verify::SignClass {
    let (pos, neg) = (trim_slice(&acc.pos), trim_slice(&acc.neg));
    let ord = if c == 0 {
        cmp_limbs(pos, neg)
    } else {
        let k = c.unsigned_abs();
        let (side, other, flip) = if c > 0 {
            (neg, pos, false)
        } else {
            (pos, neg, true)
        };
        let raw = if side.is_empty() {
            cmp_limbs_vs_big_mul_u64(other, y_den, k, mul_buf)
        } else {
            mul_bigint_u64_into(mul_buf, y_den, k);
            add_limbs_into(add_buf, side, mul_buf);
            cmp_limbs(other, trim_slice(add_buf))
        };
        if flip { raw.reverse() } else { raw }
    };
    match ord {
        Ordering::Greater => crate::verify::SignClass::Negative,
        Ordering::Equal => crate::verify::SignClass::Zero,
        Ordering::Less => crate::verify::SignClass::Positive,
    }
}

#[inline]
fn trim_slice(mut limbs: &[u64]) -> &[u64] {
    while let Some((&0, rest)) = limbs.split_last() {
        limbs = rest;
    }
    limbs
}

#[inline]
fn cmp_limbs(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

fn cmp_limbs_vs_big_mul_u64(
    lhs: &[u64],
    den: &num_bigint::BigInt,
    k: u64,
    mul_buf: &mut Vec<u64>,
) -> Ordering {
    if k == 1 {
        let (mut count, mut last) = (0_usize, Ordering::Equal);
        for d in den.magnitude().iter_u64_digits() {
            if let Some(&l) = lhs.get(count) {
                let o = d.cmp(&l);
                if o != Ordering::Equal {
                    last = o;
                }
            } else if d != 0 {
                return Ordering::Less;
            }
            count += 1;
        }
        return match count.cmp(&lhs.len()) {
            Ordering::Less => Ordering::Greater,
            Ordering::Equal => last.reverse(),
            Ordering::Greater => Ordering::Less,
        };
    }
    let lhs_bits = lhs.last().map_or(0_u64, |&top| {
        u64::try_from(lhs.len().saturating_sub(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(64)
            .saturating_add(u64::from(64 - top.leading_zeros()))
    });
    let k_bits = 64 - u64::from(k.leading_zeros());
    if let Some(sb) = den.bits().checked_add(k_bits) {
        if lhs_bits < sb.saturating_sub(1) {
            return Ordering::Less;
        }
        if lhs_bits > sb {
            return Ordering::Greater;
        }
    }
    mul_bigint_u64_into(mul_buf, den, k);
    cmp_limbs(lhs, trim_slice(mul_buf))
}

fn mul_bigint_u64_into(out: &mut Vec<u64>, x: &num_bigint::BigInt, k: u64) {
    out.clear();
    if k == 0 || x.is_zero() {
        return;
    }
    let (mut carry, kw) = (0_u128, u128::from(k));
    for d in x.magnitude().iter_u64_digits() {
        let sum = u128::from(d) * kw + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
}

fn add_limbs_into(out: &mut Vec<u64>, a: &[u64], b: &[u64]) {
    out.clear();
    let len = a.len().max(b.len());
    out.reserve(len.saturating_add(1));
    let mut carry = 0_u128;
    for i in 0..len {
        let sum = u128::from(a.get(i).copied().unwrap_or(0))
            + u128::from(b.get(i).copied().unwrap_or(0))
            + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
}

fn add_mul_u64_iter_shifted(
    dst: &mut Vec<u64>,
    iter: impl Iterator<Item = u64>,
    k: u64,
    word_shift: usize,
) {
    if k == 0 {
        return;
    }
    if dst.len() < word_shift {
        dst.resize(word_shift, 0);
    }
    let (mut carry, mut idx, kw) = (0_u128, word_shift, u128::from(k));
    for limb in iter {
        let mut sum = u128::from(limb) * kw + carry;
        if let Some(slot) = dst.get_mut(idx) {
            sum += u128::from(*slot);
            *slot = sum as u64;
        } else {
            dst.push(sum as u64);
        }
        carry = sum >> 64;
        idx += 1;
    }
    if let Some(tail) = dst.get_mut(idx..) {
        for slot in tail {
            if carry == 0 {
                return;
            }
            let sum = u128::from(*slot) + carry;
            *slot = sum as u64;
            carry = sum >> 64;
        }
    }
    if carry != 0 {
        dst.push(carry as u64);
    }
}
