//! Multi-limb greatest common divisor using Lehmer reduction and recursive Half-GCD.
//!
//! Lehmer reduction follows Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2:
//! Seminumerical Algorithms, 3rd edition, Section 4.5.2. Plain GCD takes `u64` cofactors `< 2^63`
//! from the sibling `half` module; bounded reductions certify each quotient on 127-bit (`u128`)
//! leading approximations. For large operands, recursive Half-GCD lives in the sibling `hgcd`
//! module.

mod cached;
mod combine;
mod div_rem;
mod exact_div;
mod half;
mod hgcd;
mod small_ratio;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::mem;

use num_traits::{One as _, Zero as _};

use crate::integer;

const LEHMER_COFACTOR_LIMIT: u128 = 1_u128 << 62;

/// Reusable limb workspace eliminating per-call heap allocations across repeated
/// arbitrary-precision GCD reductions (e.g., common-denominator rational vectors).
#[derive(Clone, Debug, Default)]
pub struct GcdScratch {
    a: Vec<u64>,
    b: Vec<u64>,
    na: Vec<u64>,
    nb: Vec<u64>,
    div_rem: div_rem::DivRemScratch,
    hgcd: hgcd::HgcdScratch,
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
            div_rem: div_rem::DivRemScratch::new(),
            hgcd: hgcd::HgcdScratch::new(),
        }
    }
}

/// Call-frame-local GCD workspace caching the trailing-zero shift and shifted odd representation
/// of a fixed shared denominator across a batch of numerators.
#[derive(Clone, Debug)]
pub struct FixedDenomGcd {
    denom_abs: num_bigint::BigUint,
    denom_bits: u64,
    denom_low0: u64,
    denom_tz: u64,
    denom_odd: Vec<u64>,
    denom_odd_big: Option<num_bigint::BigUint>,
    scratch: GcdScratch,
    div_scratch: exact_div::ExactDivScratch,
    cached_factor: Option<cached::CachedFactor>,
}

impl FixedDenomGcd {
    /// Precomputes the trailing-zero shift and odd limbs for `denom`.
    #[must_use]
    pub fn new(denom: &num_bigint::BigUint) -> Self {
        let mut denom_odd = Vec::new();
        let denom_bits = denom.bits();
        let denom_low0 = denom.iter_u64_digits().next().unwrap_or(0);
        let (denom_tz, denom_odd_big) = if denom.is_zero() {
            (0, None)
        } else {
            let tz = denom.trailing_zeros().unwrap_or(0);
            let odd_bits = denom_bits.saturating_sub(tz);
            let cached_big = (odd_bits >= hgcd::HGCD_THRESHOLD)
                .then(|| if tz == 0 { denom.clone() } else { denom >> tz });
            if cached_big.is_none() {
                load_shifted_limbs(denom, tz, &mut denom_odd);
            }
            (tz, cached_big)
        };
        Self {
            denom_abs: denom.clone(),
            denom_bits,
            denom_low0,
            denom_tz,
            denom_odd,
            denom_odd_big,
            scratch: GcdScratch::new(),
            div_scratch: exact_div::ExactDivScratch::new(),
            cached_factor: None,
        }
    }

    /// Reduces `n_abs / self.denom()` to lowest terms `(rn_abs, rd_abs)` reusing and updating the
    /// cached divisor hint when applicable.
    #[must_use]
    pub(crate) fn reduce_pair(
        &mut self,
        n_abs: num_bigint::BigUint,
    ) -> (num_bigint::BigUint, num_bigint::BigUint) {
        if let Some(ref cf) = self.cached_factor
            && let Some((rn, rd, next)) =
                cf.try_reduce_pair(&n_abs, &mut self.scratch, &mut self.div_scratch)
        {
            if let cached::Next::Replace(next_cache) = next {
                self.cached_factor = next_cache;
            }
            return (rn, rd);
        }
        let g = self.gcd_uncached(&n_abs);
        if g.is_one() {
            self.cached_factor = None;
            return (n_abs, self.denom_abs.clone());
        }
        let rn = exact_div::exact_div_biguint(&n_abs, &g, &mut self.div_scratch);
        let rd = exact_div::exact_div_biguint(&self.denom_abs, &g, &mut self.div_scratch);
        self.cached_factor = cached::CachedFactor::from_factor_and_cofactor(g, rd.clone());
        (rn, rd)
    }

    /// Returns coprime `(p, q)` with `0 < p, q < 2^62` if `numer / self.denom() == p / q` exactly,
    /// avoiding multi-limb GCD and division.
    #[must_use]
    pub(crate) fn try_small_ratio(&self, numer: &num_bigint::BigUint) -> Option<(u64, u64)> {
        small_ratio::try_small_ratio(numer, &self.denom_abs, self.denom_bits, self.denom_low0)
    }

    /// Returns the fixed denominator magnitude cached by this helper.
    #[must_use]
    pub const fn denom(&self) -> &num_bigint::BigUint {
        &self.denom_abs
    }

    /// Computes `gcd(value, denom)` reusing the cached odd representation and scratch workspace.
    #[must_use]
    pub fn gcd(&mut self, value: &num_bigint::BigUint) -> num_bigint::BigUint {
        if let Some(ref cf) = self.cached_factor
            && let Some((g, next)) = cf.try_gcd(value, &mut self.scratch)
        {
            if let cached::Next::Replace(next_cache) = next {
                self.cached_factor = next_cache;
            }
            return g;
        }
        let g = self.gcd_uncached(value);
        if g.bits() >= cached::MIN_CACHED_FACTOR_BITS && g != self.denom_abs {
            let cofactor = exact_div::exact_div_biguint(&self.denom_abs, &g, &mut self.div_scratch);
            self.cached_factor =
                cached::CachedFactor::from_factor_and_cofactor(g.clone(), cofactor);
        } else {
            self.cached_factor = None;
        }
        g
    }

    fn gcd_uncached(&mut self, value: &num_bigint::BigUint) -> num_bigint::BigUint {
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
            let a_odd: std::borrow::Cow<'_, num_bigint::BigUint> = if tz_a == 0 {
                std::borrow::Cow::Borrowed(value)
            } else {
                std::borrow::Cow::Owned(value >> tz_a)
            };
            if a_odd.is_one() {
                return num_bigint::BigUint::one() << shift;
            }
            if a_odd.bits() >= hgcd::HGCD_THRESHOLD {
                return hgcd::gcd_odd_biguint_hgcd(
                    a_odd.into_owned(),
                    d_odd.clone(),
                    shift,
                    &mut self.scratch,
                );
            }
            let rem = d_odd % a_odd.as_ref();
            if rem.is_zero() {
                return a_odd.into_owned() << shift;
            }
            load_shifted_limbs(a_odd.as_ref(), 0, &mut self.scratch.a);
            load_shifted_limbs(&rem, 0, &mut self.scratch.b);
            strip_trailing_zeros_limbs(&mut self.scratch.b);
            return gcd_odd_limbs_with_scratch(shift, &mut self.scratch);
        }
        if is_one_limbs(&self.denom_odd) {
            return num_bigint::BigUint::one() << shift;
        }

        load_shifted_limbs(value, tz_a, &mut self.scratch.a);
        if self.scratch.a.len() <= 2 && self.denom_odd.len() <= 2 {
            return num_bigint::BigUint::from(integer::gcd_u128(
                limbs_to_u128(&self.scratch.a),
                limbs_to_u128(&self.denom_odd),
            )) << shift;
        }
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

pub(crate) fn load_shifted_limbs(val: &num_bigint::BigUint, shift: u64, out: &mut Vec<u64>) {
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
pub(crate) fn limbs_bit_len(limbs: &[u64]) -> u64 {
    let Some(&top) = limbs.last() else {
        return 0;
    };
    let high_words = u64::try_from(limbs.len().saturating_sub(1)).unwrap_or(u64::MAX);
    high_words
        .saturating_mul(64)
        .saturating_add(u64::from(64 - top.leading_zeros()))
}

#[inline]
pub(crate) fn cmp_limbs(a: &[u64], b: &[u64]) -> Ordering {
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

pub(crate) fn limbs_to_biguint(limbs: &[u64]) -> num_bigint::BigUint {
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

#[inline]
pub(crate) fn fused_add_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    combine::fused_add_mul_limbs(x, kx, y, ky, out);
}

#[inline]
pub(crate) fn fused_sub_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
    combine::fused_sub_mul_limbs(x, kx, y, ky, out);
}

pub(crate) fn lehmer_cofactors_limbs_bounded(
    a: &[u64],
    b: &[u64],
    a_bits: u64,
    stop_bits: u64,
) -> Option<LehmerMatrix> {
    lehmer_cofactors_limbs_inner(a, b, a_bits, Some(stop_bits))
}

#[inline]
fn fast_div_u128(num: u128, den: u128) -> u128 {
    debug_assert!(den > 0);
    if num < den {
        return 0;
    }
    if num <= u128::from(u64::MAX) {
        return u128::from(u64::try_from(num).unwrap_or(0) / u64::try_from(den).unwrap_or(1));
    }
    let sh = 64_u32.saturating_sub(num.leading_zeros());
    let d_hi = den >> sh;
    if d_hi >= (1_u128 << 32) {
        let n_hi = u64::try_from(num >> sh).unwrap_or(0);
        let d_hi_u64 = u64::try_from(d_hi).unwrap_or(1);
        let mut q = u128::from(n_hi / d_hi_u64);
        if q > 0 {
            if let Some(p) = q.checked_mul(den) {
                if p > num {
                    q -= 1;
                } else if num - p >= den {
                    q += 1;
                }
            } else {
                q -= 1;
            }
        }
        return q;
    }
    num / den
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
        if u_lo < v_hi {
            break;
        }
        let u_hi_1 = u_hi - v_lo;
        let (q_lo, nu) = if u_hi_1 < v_lo {
            (1_u128, u - v)
        } else {
            let u_lo_1 = u_lo - v_hi;
            if u_lo_1 < v_hi {
                break;
            }
            let u_hi_2 = u_hi_1 - v_lo;
            if u_hi_2 < v_lo {
                (2_u128, u - (v << 1))
            } else {
                let u_lo_2 = u_lo_1 - v_hi;
                if u_lo_2 < v_hi {
                    break;
                }
                let u_hi_3 = u_hi_2 - v_lo;
                if u_hi_3 < v_lo {
                    (3_u128, u - v - (v << 1))
                } else {
                    let q_lo = fast_div_u128(u_lo, v_hi);
                    if q_lo == 0 {
                        break;
                    }
                    let Some(pv_hi) = q_lo.checked_mul(v_lo) else {
                        break;
                    };
                    if pv_hi > u_hi || u_hi - pv_hi >= v_lo {
                        break;
                    }
                    (q_lo, u - q_lo * v)
                }
            }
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

pub(super) fn gcd_odd_limbs_with_scratch(
    shift: u64,
    scratch: &mut GcdScratch,
) -> num_bigint::BigUint {
    let mut a_len = scratch.a.len();
    let mut b_len = scratch.b.len();
    while b_len != 0 {
        let a_sl = scratch.a.get(..a_len).unwrap_or(&[]);
        let b_sl = scratch.b.get(..b_len).unwrap_or(&[]);
        if cmp_limbs(a_sl, b_sl) == Ordering::Less {
            mem::swap(&mut scratch.a, &mut scratch.b);
            mem::swap(&mut a_len, &mut b_len);
        }
        // An overshooting half-word step may zero the first row; the other row is then the GCD.
        if b_len == 0 {
            break;
        }
        let a_sl = scratch.a.get(..a_len).unwrap_or(&[]);
        let b_sl = scratch.b.get(..b_len).unwrap_or(&[]);
        if is_one_limbs(b_sl) {
            return num_bigint::BigUint::one() << shift;
        }
        if a_len <= 2 {
            return num_bigint::BigUint::from(integer::gcd_u128(
                limbs_to_u128(a_sl),
                limbs_to_u128(b_sl),
            )) << shift;
        }
        let a_bits = limbs_bit_len(a_sl);
        let b_bits = limbs_bit_len(b_sl);
        let reduced = if a_bits.saturating_sub(b_bits) <= 31
            && let Some(m) = half::half_cofactors(a_sl, b_sl, a_bits)
        {
            let lens =
                combine::lehmer_combine_pair(a_sl, b_sl, m, &mut scratch.na, &mut scratch.nb);
            let na_bits = limbs_bit_len(scratch.na.get(..lens.0).unwrap_or(&[]));
            let nb_bits = limbs_bit_len(scratch.nb.get(..lens.1).unwrap_or(&[]));
            // A half-word-rule matrix may overshoot; require strict shrinkage so the loop
            // terminates, and otherwise take an exact division step.
            (na_bits.max(nb_bits) < a_bits).then_some(lens)
        } else {
            None
        };
        if let Some((new_a_len, new_b_len)) = reduced {
            mem::swap(&mut scratch.a, &mut scratch.na);
            mem::swap(&mut scratch.b, &mut scratch.nb);
            a_len = new_a_len;
            b_len = new_b_len;
        } else {
            let a_sl = scratch.a.get(..a_len).unwrap_or(&[]);
            let b_sl = scratch.b.get(..b_len).unwrap_or(&[]);
            div_rem::rem_limbs_into(a_sl, b_sl, &mut scratch.na, &mut scratch.div_rem);
            mem::swap(&mut scratch.a, &mut scratch.b);
            a_len = b_len;
            mem::swap(&mut scratch.b, &mut scratch.na);
            b_len = scratch.b.len();
        }
        // Intentionally strip trailing zeros only when a full low 64-bit word is zero.
        // Inputs enter odd with common factors of 2 already extracted into `shift`, and both
        // unimodular Lehmer updates (`det = +/-1`) and `%` steps preserve `gcd(a, b)` exactly
        // even when individual operands become even by 1..=63 bits. Skipping sub-word shifts
        // avoids a full O(n) pass per step (~10-12% faster in release at 16k-65k bits).
        if a_len > 0 && scratch.a.first() == Some(&0) {
            scratch.a.truncate(a_len);
            strip_trailing_zeros_limbs(&mut scratch.a);
            a_len = scratch.a.len();
        }
        if b_len > 0 && scratch.b.first() == Some(&0) {
            scratch.b.truncate(b_len);
            strip_trailing_zeros_limbs(&mut scratch.b);
            b_len = scratch.b.len();
        }
    }

    limbs_to_biguint(scratch.a.get(..a_len).unwrap_or(&[])) << shift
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
