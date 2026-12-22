//! Zero-allocation sign-separated `u64`-limb accumulators and comparison scratch buffers.

use std::cmp::Ordering;

use num_traits::{Signed as _, Zero as _};

use milp_core::domain;

/// Sign-separated arbitrary-precision integer accumulator representing `pos - neg`.
#[derive(Clone, Default)]
pub(super) struct SplitAcc {
    pos: Vec<u64>,
    neg: Vec<u64>,
}

impl SplitAcc {
    pub(super) const fn new() -> Self {
        Self {
            pos: Vec::new(),
            neg: Vec::new(),
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.pos.clear();
        self.neg.clear();
    }

    /// Accumulates `x * coeff` into `self` using fused `u64` multiply-add.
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
        let k = coeff.unsigned_abs();
        if k == 1 {
            add_u64_iter(dst, x.magnitude().iter_u64_digits());
        } else {
            add_mul_u64_iter_shifted(dst, x.magnitude().iter_u64_digits(), k, 0);
        }
    }

    /// Accumulates `limbs * signed_val` into `self` (where `limbs` is a non-negative `u64` slice).
    #[inline]
    pub(super) fn add_mul_u64_slice_i128(&mut self, limbs: &[u64], signed_val: i128) {
        if signed_val == 0 || limbs.is_empty() {
            return;
        }
        let dst = if signed_val < 0 {
            &mut self.neg
        } else {
            &mut self.pos
        };
        let mag = signed_val.unsigned_abs();
        if let Ok(k64) = u64::try_from(mag) {
            add_mul_u64_iter_shifted(dst, limbs.iter().copied(), k64, 0);
        } else {
            add_mul_u64_iter_shifted(dst, limbs.iter().copied(), mag as u64, 0);
            add_mul_u64_iter_shifted(dst, limbs.iter().copied(), (mag >> 64) as u64, 1);
        }
    }

    /// Accumulates `x * signed_val` into `self`.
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

    /// Accumulates `(other.pos - other.neg) * den` into `self`.
    pub(super) fn add_mul_split_bigint(&mut self, other: &Self, den: &num_bigint::BigInt) {
        if den.is_zero() {
            return;
        }
        let den_neg = den.is_negative();
        let (pos_other, neg_other) = (trim_slice(&other.pos), trim_slice(&other.neg));
        if !pos_other.is_empty() {
            let dst = if den_neg {
                &mut self.neg
            } else {
                &mut self.pos
            };
            add_mul_schoolbook(dst, pos_other, den.magnitude().iter_u64_digits());
        }
        if !neg_other.is_empty() {
            let dst = if den_neg {
                &mut self.pos
            } else {
                &mut self.neg
            };
            add_mul_schoolbook(dst, neg_other, den.magnitude().iter_u64_digits());
        }
    }

    /// Adds signed `i128` directly into `self` without heap-allocating a `BigInt`.
    #[inline]
    pub(super) fn add_i128(&mut self, v: i128) {
        if v == 0 {
            return;
        }
        let dst = if v < 0 { &mut self.neg } else { &mut self.pos };
        let mag = v.unsigned_abs();
        let (lo, hi) = (mag as u64, (mag >> 64) as u64);
        if hi == 0 {
            add_u64_iter(dst, std::iter::once(lo));
        } else {
            add_u64_iter(dst, [lo, hi].into_iter());
        }
    }

    /// Converts `pos - neg` into a canonical [`num_bigint::BigInt`] in a single allocation.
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

/// Reusable scratch buffers for zero-allocation `BigInt` bound and range comparisons.
#[derive(Default)]
pub(super) struct CompareScratch {
    mul_buf: Vec<u64>,
    add_buf: Vec<u64>,
}

impl CompareScratch {
    pub(super) const fn new() -> Self {
        Self {
            mul_buf: Vec::new(),
            add_buf: Vec::new(),
        }
    }

    /// Compares `x` against `den * bound` (precondition: `den > 0`).
    #[inline]
    pub(super) fn cmp_big_vs_mul_i64(
        &mut self,
        x: &num_bigint::BigInt,
        den: &num_bigint::BigInt,
        bound: i64,
    ) -> Ordering {
        if bound == 0 {
            return x.sign().cmp(&num_bigint::Sign::NoSign);
        }
        if x.is_zero() {
            return if bound > 0 {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let x_neg = x.is_negative();
        if x_neg != (bound < 0) {
            return if x_neg {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let k = bound.unsigned_abs();
        let mag_ord = if k == 1 {
            x.magnitude().cmp(den.magnitude())
        } else {
            let k_bits = 64 - u64::from(k.leading_zeros());
            if let Some(sb) = den.bits().checked_add(k_bits) {
                let x_bits = x.bits();
                if x_bits < sb.saturating_sub(1) {
                    return if x_neg {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    };
                }
                if x_bits > sb {
                    return if x_neg {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    };
                }
            }
            mul_bigint_u64_into(&mut self.mul_buf, den, k);
            cmp_iter_u64_to_slice(x.magnitude(), &self.mul_buf)
        };
        if x_neg { mag_ord.reverse() } else { mag_ord }
    }

    /// Checks whether `acc` (`pos - neg`) lies inside `range` scaled by positive `den`.
    #[inline]
    pub(super) fn range_admits_split(
        &mut self,
        range: domain::Range,
        acc: &SplitAcc,
        den: &num_bigint::BigInt,
    ) -> bool {
        match range {
            domain::Range::Equal(v) => self.cmp_split_vs_mul_i64(acc, den, v) == Ordering::Equal,
            domain::Range::AtLeast(v) => self.cmp_split_vs_mul_i64(acc, den, v) != Ordering::Less,
            domain::Range::AtMost(v) => self.cmp_split_vs_mul_i64(acc, den, v) != Ordering::Greater,
            domain::Range::Between(b) => {
                self.cmp_split_vs_mul_i64(acc, den, b.lower()) != Ordering::Less
                    && self.cmp_split_vs_mul_i64(acc, den, b.upper()) != Ordering::Greater
            }
        }
    }

    /// Compares `acc` (`pos - neg`) against `den * rhs` (precondition: `den > 0`).
    pub(super) fn cmp_split_vs_mul_i64(
        &mut self,
        acc: &SplitAcc,
        den: &num_bigint::BigInt,
        rhs: i64,
    ) -> Ordering {
        let (pos, neg) = (trim_slice(&acc.pos), trim_slice(&acc.neg));
        if rhs == 0 {
            return cmp_limbs(pos, neg);
        }
        let k = rhs.unsigned_abs();
        if rhs > 0 {
            if neg.is_empty() {
                return cmp_limbs_vs_big_mul_u64(pos, den, k, &mut self.mul_buf);
            }
            mul_bigint_u64_into(&mut self.mul_buf, den, k);
            add_limbs_into(&mut self.add_buf, neg, &self.mul_buf);
            cmp_limbs(pos, trim_slice(&self.add_buf))
        } else {
            if pos.is_empty() {
                return cmp_limbs_vs_big_mul_u64(neg, den, k, &mut self.mul_buf).reverse();
            }
            mul_bigint_u64_into(&mut self.mul_buf, den, k);
            add_limbs_into(&mut self.add_buf, pos, &self.mul_buf);
            cmp_limbs(trim_slice(&self.add_buf), neg)
        }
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

fn cmp_iter_u64_to_slice(mag: &num_bigint::BigUint, rhs: &[u64]) -> Ordering {
    let rhs = trim_slice(rhs);
    let (mut count, mut last_diff) = (0_usize, Ordering::Equal);
    for l in mag.iter_u64_digits() {
        if let Some(&r) = rhs.get(count) {
            let ord = l.cmp(&r);
            if ord != Ordering::Equal {
                last_diff = ord;
            }
        } else if l != 0 {
            return Ordering::Greater;
        }
        count += 1;
    }
    count.cmp(&rhs.len()).then(last_diff)
}

fn cmp_limbs_vs_big_mul_u64(
    lhs: &[u64],
    den: &num_bigint::BigInt,
    k: u64,
    mul_buf: &mut Vec<u64>,
) -> Ordering {
    if k == 1 {
        return cmp_iter_u64_to_slice(den.magnitude(), lhs).reverse();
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
    if k == 1 {
        out.extend(x.magnitude().iter_u64_digits());
        while out.last() == Some(&0) {
            out.pop();
        }
        return;
    }
    let (mut carry, k_wide) = (0_u128, u128::from(k));
    for limb in x.magnitude().iter_u64_digits() {
        let sum = u128::from(limb) * k_wide + carry;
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
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        let sum = u128::from(av) + u128::from(bv) + carry;
        out.push(sum as u64);
        carry = sum >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
}

#[inline]
fn add_u64_iter(dst: &mut Vec<u64>, iter: impl Iterator<Item = u64>) {
    add_mul_u64_iter_shifted(dst, iter, 1, 0);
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
    let (mut carry, mut idx, k_wide) = (0_u128, word_shift, u128::from(k));
    for limb in iter {
        let mut sum = u128::from(limb) * k_wide + carry;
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

fn add_mul_schoolbook(dst: &mut Vec<u64>, a: &[u64], b: impl Iterator<Item = u64>) {
    for (shift, b_limb) in b.enumerate() {
        if b_limb != 0 {
            add_mul_u64_iter_shifted(dst, a.iter().copied(), b_limb, shift);
        }
    }
}
