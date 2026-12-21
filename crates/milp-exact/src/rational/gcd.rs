//! Multi-limb greatest common divisor using 127-bit Lehmer reduction and recursive Half-GCD.
//!
//! Lehmer reduction follows Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2:
//! Seminumerical Algorithms, 3rd edition, Section 4.5.2, extended to 127-bit (`u128`) leading
//! approximations with `u64` cofactors `< 2^62`. For large operands, recursive Half-GCD lives in
//! the sibling `hgcd` module.

mod hgcd;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::mem;

use num_traits::{One as _, Zero as _};

use crate::integer;

const LEHMER_COFACTOR_LIMIT: u128 = 1_u128 << 62;
const LOW_64_MASK: u128 = 0xffff_ffff_ffff_ffff;

/// Reusable limb workspace eliminating per-call heap allocations across repeated
/// arbitrary-precision GCD reductions (e.g., common-denominator rational vectors).
#[derive(Clone, Debug, Default)]
pub struct GcdScratch {
    a: Vec<u64>,
    b: Vec<u64>,
    na: Vec<u64>,
    nb: Vec<u64>,
}

impl GcdScratch {
    /// Creates an empty reusable GCD limb workspace.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            na: Vec::new(),
            nb: Vec::new(),
        }
    }
}

/// Call-frame-local GCD workspace caching the trailing-zero shift and shifted odd representation
/// of a fixed shared denominator across a batch of numerators.
#[derive(Clone, Debug)]
pub struct FixedDenomGcd {
    denom_abs: num_bigint::BigUint,
    denom_tz: u64,
    denom_odd: Vec<u64>,
    denom_odd_big: Option<num_bigint::BigUint>,
    scratch: GcdScratch,
}

impl FixedDenomGcd {
    /// Precomputes the trailing-zero shift and odd limbs for `denom`.
    #[must_use]
    pub fn new(denom: &num_bigint::BigUint) -> Self {
        let mut denom_odd = Vec::new();
        let (denom_tz, denom_odd_big) = if denom.is_zero() {
            (0, None)
        } else {
            let tz = denom.trailing_zeros().unwrap_or(0);
            let odd_bits = denom.bits().saturating_sub(tz);
            let cached_big = (odd_bits >= hgcd::HGCD_THRESHOLD)
                .then(|| if tz == 0 { denom.clone() } else { denom >> tz });
            if cached_big.is_none() {
                load_shifted_limbs(denom, tz, &mut denom_odd);
            }
            (tz, cached_big)
        };
        Self {
            denom_abs: denom.clone(),
            denom_tz,
            denom_odd,
            denom_odd_big,
            scratch: GcdScratch::new(),
        }
    }

    /// Returns the fixed denominator magnitude cached by this helper.
    #[must_use]
    pub const fn denom(&self) -> &num_bigint::BigUint {
        &self.denom_abs
    }

    /// Computes `gcd(value, denom)` reusing the cached odd representation and scratch workspace.
    #[must_use]
    pub fn gcd(&mut self, value: &num_bigint::BigUint) -> num_bigint::BigUint {
        if self.denom_abs.is_zero() {
            return value.clone();
        }
        if value.is_zero() {
            return self.denom_abs.clone();
        }
        if value.is_one() || (self.denom_tz == 0 && is_one_limbs(&self.denom_odd)) {
            return num_bigint::BigUint::one();
        }
        let tz_a = value.trailing_zeros().unwrap_or(0);
        let shift = tz_a.min(self.denom_tz);
        if let Some(ref d_odd) = self.denom_odd_big {
            let a_odd = if tz_a == 0 {
                value.clone()
            } else {
                value >> tz_a
            };
            if a_odd.is_one() {
                return num_bigint::BigUint::one() << shift;
            }
            if a_odd.bits() >= hgcd::HGCD_THRESHOLD {
                return hgcd::gcd_odd_biguint_hgcd(a_odd, d_odd.clone(), shift, &mut self.scratch);
            }
            let rem = d_odd % &a_odd;
            if rem.is_zero() {
                return a_odd << shift;
            }
            load_shifted_limbs(&a_odd, 0, &mut self.scratch.a);
            load_shifted_limbs(&rem, 0, &mut self.scratch.b);
            strip_trailing_zeros_limbs(&mut self.scratch.b);
            return gcd_odd_limbs_with_scratch(shift, &mut self.scratch);
        }
        if is_one_limbs(&self.denom_odd) {
            return num_bigint::BigUint::one() << shift;
        }

        load_shifted_limbs(value, tz_a, &mut self.scratch.a);
        self.scratch.b.clear();
        self.scratch.b.extend_from_slice(&self.denom_odd);

        gcd_odd_limbs_with_scratch(shift, &mut self.scratch)
    }
}

/// Unimodular 2x2 cofactor matrix accumulated during a Lehmer reduction step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LehmerMatrix {
    pub(crate) a: u64,
    pub(crate) b: u64,
    pub(crate) c: u64,
    pub(crate) d: u64,
    pub(crate) even: bool,
}

#[inline]
fn trim_limbs(limbs: &mut Vec<u64>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

pub(super) fn load_shifted_limbs(val: &num_bigint::BigUint, shift: u64, out: &mut Vec<u64>) {
    out.clear();
    let word_shift = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit_shift = u32::try_from(shift % 64).unwrap_or(0);
    let mut digits = val.iter_u64_digits();
    for _ in 0..word_shift {
        if digits.next().is_none() {
            return;
        }
    }
    if bit_shift == 0 {
        out.extend(digits);
    } else {
        let Some(mut prev) = digits.next() else {
            return;
        };
        let carry_shift = 64 - bit_shift;
        for cur in digits {
            out.push((prev >> bit_shift) | (cur << carry_shift));
            prev = cur;
        }
        let last = prev >> bit_shift;
        if last != 0 {
            out.push(last);
        }
    }
    trim_limbs(out);
}

fn strip_trailing_zeros_limbs(limbs: &mut Vec<u64>) {
    let Some(first_nz) = limbs.iter().position(|&w| w != 0) else {
        limbs.clear();
        return;
    };
    let bit_shift = limbs.get(first_nz).copied().unwrap_or(0).trailing_zeros();
    let remaining = limbs.len().saturating_sub(first_nz);
    if bit_shift == 0 {
        if first_nz > 0 {
            limbs.copy_within(first_nz.., 0);
            limbs.truncate(remaining);
        }
    } else {
        let carry_shift = 64 - bit_shift;
        for i in 0..remaining {
            let cur = limbs.get(first_nz + i).copied().unwrap_or(0);
            let next = limbs.get(first_nz + i + 1).copied().unwrap_or(0);
            if let Some(dst) = limbs.get_mut(i) {
                *dst = (cur >> bit_shift) | (next << carry_shift);
            }
        }
        limbs.truncate(remaining);
        trim_limbs(limbs);
    }
}

#[inline]
pub(super) fn limbs_bit_len(limbs: &[u64]) -> u64 {
    let Some(&top) = limbs.last() else {
        return 0;
    };
    let high_words = u64::try_from(limbs.len().saturating_sub(1)).unwrap_or(u64::MAX);
    high_words
        .saturating_mul(64)
        .saturating_add(u64::from(64 - top.leading_zeros()))
}

#[inline]
pub(super) fn cmp_limbs(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

#[inline]
fn is_one_limbs(limbs: &[u64]) -> bool {
    limbs.len() == 1 && limbs.first() == Some(&1)
}

#[inline]
fn limbs_to_u128(limbs: &[u64]) -> u128 {
    let lo = limbs.first().copied().unwrap_or(0);
    let hi = limbs.get(1).copied().unwrap_or(0);
    u128::from(lo) | (u128::from(hi) << 64)
}

pub(super) fn limbs_to_biguint(limbs: &[u64]) -> num_bigint::BigUint {
    if limbs.is_empty() {
        return num_bigint::BigUint::zero();
    }
    let mut u32s = Vec::with_capacity(limbs.len().saturating_mul(2));
    for &w in limbs {
        u32s.push(u32::try_from(w & 0xffff_ffff).unwrap_or(0));
        u32s.push(u32::try_from(w >> 32).unwrap_or(0));
    }
    num_bigint::BigUint::new(u32s)
}

#[inline]
fn shift_right_top_u128_limbs(limbs: &[u64], shift: u64) -> u128 {
    let word = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit = u32::try_from(shift % 64).unwrap_or(0);
    let w0 = limbs.get(word).copied().unwrap_or(0);
    let w1 = limbs.get(word.saturating_add(1)).copied().unwrap_or(0);
    if bit == 0 {
        u128::from(w0) | (u128::from(w1) << 64)
    } else {
        let w2 = limbs.get(word.saturating_add(2)).copied().unwrap_or(0);
        let lo = (w0 >> bit) | (w1 << (64 - bit));
        let hi = (w1 >> bit) | (w2 << (64 - bit));
        u128::from(lo) | (u128::from(hi) << 64)
    }
}

fn lehmer_cofactors_limbs(a: &[u64], b: &[u64], a_bits: u64) -> Option<LehmerMatrix> {
    lehmer_cofactors_limbs_inner(a, b, a_bits, None)
}

pub(super) fn lehmer_cofactors_limbs_bounded(
    a: &[u64],
    b: &[u64],
    a_bits: u64,
    stop_bits: u64,
) -> Option<LehmerMatrix> {
    lehmer_cofactors_limbs_inner(a, b, a_bits, Some(stop_bits))
}

fn lehmer_cofactors_limbs_inner(
    a: &[u64],
    b: &[u64],
    a_bits: u64,
    stop_bits: Option<u64>,
) -> Option<LehmerMatrix> {
    if a_bits <= 128 {
        return None;
    }
    let shift = a_bits - 127;
    let mut u = shift_right_top_u128_limbs(a, shift);
    let mut v = shift_right_top_u128_limbs(b, shift);
    if v == 0 {
        return None;
    }
    let b_ceil = stop_bits.map(|sb| {
        if sb < shift {
            1_u128
        } else {
            let gap = sb - shift;
            if gap >= 127 {
                u128::MAX
            } else {
                (1_u128 << gap).saturating_add(1)
            }
        }
    });
    if let Some(bc) = b_ceil
        && v <= bc
    {
        return None;
    }

    let (mut a0, mut b0, mut a1, mut b1) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut even = true;
    let mut steps = 0_u32;

    loop {
        let (u_lo, v_hi, u_hi, v_lo) = if even {
            if u < u128::from(b0) || v <= u128::from(a1) {
                break;
            }
            (
                u - u128::from(b0),
                v + u128::from(b1),
                u + u128::from(a0),
                v - u128::from(a1),
            )
        } else {
            if u < u128::from(a0) || v <= u128::from(b1) {
                break;
            }
            (
                u - u128::from(a0),
                v + u128::from(a1),
                u + u128::from(b0),
                v - u128::from(b1),
            )
        };
        let (q_lo, nu) = if u_lo >= v_hi && u_hi < (v_lo << 1) {
            (1_u128, u - v)
        } else {
            let q_lo = u_lo / v_hi;
            let q_hi = u_hi / v_lo;
            if q_lo != q_hi || q_lo == 0 {
                break;
            }
            (q_lo, u - q_lo * v)
        };
        let (na_wide, nb_wide) = if q_lo == 1 {
            (
                u128::from(a0).saturating_add(u128::from(a1)),
                u128::from(b0).saturating_add(u128::from(b1)),
            )
        } else {
            (
                u128::from(a0).saturating_add(q_lo.saturating_mul(u128::from(a1))),
                u128::from(b0).saturating_add(q_lo.saturating_mul(u128::from(b1))),
            )
        };
        if na_wide >= LEHMER_COFACTOR_LIMIT || nb_wide >= LEHMER_COFACTOR_LIMIT {
            break;
        }
        let (Ok(na), Ok(nb)) = (u64::try_from(na_wide), u64::try_from(nb_wide)) else {
            break;
        };
        if let Some(bc) = b_ceil {
            let min_rem = if even { nb_wide } else { na_wide };
            if nu <= min_rem.saturating_add(bc) {
                break;
            }
        }
        a0 = a1;
        b0 = b1;
        a1 = na;
        b1 = nb;
        u = v;
        v = nu;
        even = !even;
        steps += 1;
    }

    (steps > 0).then_some(LehmerMatrix {
        a: a0,
        b: b0,
        c: a1,
        d: b1,
        even,
    })
}

pub(super) fn fused_add_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    out.clear();
    let n = x.len().max(y.len());
    out.reserve(n.saturating_add(2));
    let kx_u128 = u128::from(kx);
    let ky_u128 = u128::from(ky);
    let mut cx = 0_u128;
    let mut cy = 0_u128;
    let mut carry = 0_u128;
    for i in 0..n {
        let xi = x.get(i).copied().unwrap_or(0);
        let yi = y.get(i).copied().unwrap_or(0);
        let px = u128::from(xi) * kx_u128 + cx;
        let lx = px & LOW_64_MASK;
        cx = px >> 64;
        let py = u128::from(yi) * ky_u128 + cy;
        let ly = py & LOW_64_MASK;
        cy = py >> 64;
        let sum = lx + ly + carry;
        out.push(u64::try_from(sum & LOW_64_MASK).unwrap_or(0));
        carry = sum >> 64;
    }
    let mut tail = cx + cy + carry;
    while tail > 0 {
        out.push(u64::try_from(tail & LOW_64_MASK).unwrap_or(0));
        tail >>= 64;
    }
    trim_limbs(out);
}

pub(super) fn fused_sub_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    out.clear();
    let n = x.len().max(y.len());
    out.reserve(n.saturating_add(1));
    let kx_u128 = u128::from(kx);
    let ky_u128 = u128::from(ky);
    let mut cx = 0_u128;
    let mut cy = 0_u128;
    let mut borrow = 0_u128;
    for i in 0..n {
        let xi = x.get(i).copied().unwrap_or(0);
        let yi = y.get(i).copied().unwrap_or(0);
        let px = u128::from(xi) * kx_u128 + cx;
        let lx = px & LOW_64_MASK;
        cx = px >> 64;
        let py = u128::from(yi) * ky_u128 + cy;
        let ly = py & LOW_64_MASK;
        cy = py >> 64;
        let sub = ly + borrow;
        let digit = if lx >= sub {
            borrow = 0;
            lx - sub
        } else {
            borrow = 1;
            ((1_u128 << 64) + lx) - sub
        };
        out.push(u64::try_from(digit).unwrap_or(0));
    }
    let tail = cy + borrow;
    debug_assert!(cx >= tail);
    if cx > tail {
        out.push(u64::try_from(cx - tail).unwrap_or(0));
    }
    trim_limbs(out);
}

pub(super) fn gcd_odd_limbs_with_scratch(
    shift: u64,
    scratch: &mut GcdScratch,
) -> num_bigint::BigUint {
    while !scratch.b.is_empty() {
        if cmp_limbs(&scratch.a, &scratch.b) == Ordering::Less {
            mem::swap(&mut scratch.a, &mut scratch.b);
        }
        if is_one_limbs(&scratch.b) {
            return num_bigint::BigUint::one() << shift;
        }
        if scratch.a.len() <= 2 {
            return num_bigint::BigUint::from(integer::gcd_u128(
                limbs_to_u128(&scratch.a),
                limbs_to_u128(&scratch.b),
            )) << shift;
        }
        let a_bits = limbs_bit_len(&scratch.a);
        let b_bits = limbs_bit_len(&scratch.b);
        if a_bits.saturating_sub(b_bits) <= 64
            && let Some(m) = lehmer_cofactors_limbs(&scratch.a, &scratch.b, a_bits)
        {
            if m.even {
                fused_sub_mul_limbs(&scratch.a, m.a, &scratch.b, m.b, &mut scratch.na);
                fused_sub_mul_limbs(&scratch.b, m.d, &scratch.a, m.c, &mut scratch.nb);
            } else {
                fused_sub_mul_limbs(&scratch.b, m.b, &scratch.a, m.a, &mut scratch.na);
                fused_sub_mul_limbs(&scratch.a, m.c, &scratch.b, m.d, &mut scratch.nb);
            }
            mem::swap(&mut scratch.a, &mut scratch.na);
            mem::swap(&mut scratch.b, &mut scratch.nb);
        } else {
            let rem = limbs_to_biguint(&scratch.a) % limbs_to_biguint(&scratch.b);
            mem::swap(&mut scratch.a, &mut scratch.b);
            load_shifted_limbs(&rem, 0, &mut scratch.b);
        }
        strip_trailing_zeros_limbs(&mut scratch.a);
        strip_trailing_zeros_limbs(&mut scratch.b);
    }

    limbs_to_biguint(&scratch.a) << shift
}

pub(crate) fn gcd_biguint_ref_with_scratch(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    scratch: &mut GcdScratch,
) -> num_bigint::BigUint {
    if a.is_zero() {
        return b.clone();
    }
    if b.is_zero() {
        return a.clone();
    }
    if a.is_one() || b.is_one() {
        return num_bigint::BigUint::one();
    }
    let tz_a = a.trailing_zeros().unwrap_or(0);
    let tz_b = b.trailing_zeros().unwrap_or(0);
    let shift = tz_a.min(tz_b);
    let a_odd_bits = a.bits().saturating_sub(tz_a);
    let b_odd_bits = b.bits().saturating_sub(tz_b);
    if a_odd_bits >= hgcd::HGCD_THRESHOLD && b_odd_bits >= hgcd::HGCD_THRESHOLD {
        let a_odd = if tz_a == 0 { a.clone() } else { a >> tz_a };
        let b_odd = if tz_b == 0 { b.clone() } else { b >> tz_b };
        return hgcd::gcd_odd_biguint_hgcd(a_odd, b_odd, shift, scratch);
    }
    load_shifted_limbs(a, tz_a, &mut scratch.a);
    load_shifted_limbs(b, tz_b, &mut scratch.b);

    gcd_odd_limbs_with_scratch(shift, scratch)
}

pub(crate) fn gcd_biguint_ref(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
) -> num_bigint::BigUint {
    let mut scratch = GcdScratch::new();
    gcd_biguint_ref_with_scratch(a, b, &mut scratch)
}
