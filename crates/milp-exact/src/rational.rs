//! Exact dyadic floating-point decoding and common-denominator rational scaling helpers.
//!
//! Avoids repeated Euclidean GCD reductions when scaling rows, computing exact dot products, or
//! checking floating-point tolerances in exact arithmetic, and accelerates multi-limb greatest
//! common divisor computations via Lehmer reduction following Donald E. Knuth (1997), *The Art
//! of Computer Programming*, Volume 2: Seminumerical Algorithms, 3rd edition, Section 4.5.2.

mod dyadic;

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::mem;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use crate::integer;

pub use dyadic::Dyadic;

/// Exact rational scaling, common-denominator reduction, and integer dot-product helpers.
pub struct Rational;

impl Rational {
    /// Wraps an `i64` as an exact [`num_rational::BigRational`].
    pub fn integer(value: i64) -> num_rational::BigRational {
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(value))
    }

    /// Converts a slice of finite `f64` values into exact [`num_rational::BigRational`]s, returning `None` if
    /// any element is non-finite.
    pub fn floats(values: &[f64]) -> Option<Vec<num_rational::BigRational>> {
        values
            .iter()
            .map(|&value| num_rational::BigRational::from_float(value))
            .collect()
    }

    /// Computes exact `(numerator / denominator) * 2^exponent`, returning `None` when
    /// `denominator == 0`.
    pub fn scaled(
        numerator: i64,
        denominator: i64,
        exponent: i32,
    ) -> Option<num_rational::BigRational> {
        if denominator == 0 {
            return None;
        }
        if numerator == 0 {
            return Some(num_rational::BigRational::zero());
        }
        let base = num_rational::BigRational::new(
            num_bigint::BigInt::from(numerator),
            num_bigint::BigInt::from(denominator),
        );
        let power = num_rational::BigRational::from_integer(
            num_bigint::BigInt::one() << exponent.unsigned_abs(),
        );

        if exponent >= 0 {
            Some(base * power)
        } else {
            Some(base / power)
        }
    }

    /// Computes non-negative `gcd(a, b)` using Lehmer reduction for multi-limb inputs.
    pub fn gcd(a: num_bigint::BigInt, b: num_bigint::BigInt) -> num_bigint::BigInt {
        let g = gcd_biguint_ref(a.magnitude(), b.magnitude());

        num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, g)
    }

    /// Computes non-negative `lcm(a, b)` (`0` if either input is zero).
    pub fn lcm(a: &num_bigint::BigInt, b: &num_bigint::BigInt) -> num_bigint::BigInt {
        integer::lcm_bigint(a, b)
    }

    /// Computes the least common multiple of the denominators of all nonzero entries in `values`.
    pub fn common_denom<'a>(
        values: impl Iterator<Item = &'a num_rational::BigRational>,
    ) -> num_bigint::BigInt {
        let denoms: BTreeSet<&num_bigint::BigInt> = values
            .filter(|value| !value.is_zero() && !value.denom().is_one())
            .map(num_rational::BigRational::denom)
            .collect();

        denoms
            .into_iter()
            .fold(num_bigint::BigInt::one(), |acc, den| {
                Rational::lcm(&acc, den)
            })
    }

    /// Computes the least common multiple of the denominators of all nonzero entries in `values`,
    /// returning `None` promptly if `abort` is signaled.
    pub fn common_denom_abort<'a>(
        values: impl Iterator<Item = &'a num_rational::BigRational>,
        abort: Option<&AtomicBool>,
    ) -> Option<num_bigint::BigInt> {
        let mut denoms: BTreeSet<&num_bigint::BigInt> = BTreeSet::new();
        for (idx, value) in values.enumerate() {
            if idx & 0xFF == 0 && abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            if !value.is_zero() && !value.denom().is_one() {
                denoms.insert(value.denom());
            }
        }

        let mut acc = num_bigint::BigInt::one();
        for den in denoms {
            if abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            acc = Rational::lcm(&acc, den);
        }

        Some(acc)
    }

    /// Scales `value` by a multiple `common_den` of its denominator into an exact [`num_bigint::BigInt`].
    pub fn scale_to(
        value: &num_rational::BigRational,
        common_den: &num_bigint::BigInt,
    ) -> num_bigint::BigInt {
        if value.is_zero() {
            num_bigint::BigInt::zero()
        } else if common_den.is_one() || value.denom() == common_den {
            value.numer().clone()
        } else if value.denom().is_one() {
            value.numer() * common_den
        } else {
            value.numer() * (common_den / value.denom())
        }
    }

    /// Scales rational direction `values` to their smallest non-zero primitive `i128` multiple,
    /// returning `None` if all entries are zero or any scaled entry overflows `i128`.
    pub fn scale_to_primitive_i128(values: &[num_rational::BigRational]) -> Option<Vec<i128>> {
        let common = Rational::common_denom(values.iter());
        let scaled: Vec<num_bigint::BigInt> = values
            .iter()
            .map(|value| Rational::scale_to(value, &common))
            .collect();
        let divisor = scaled
            .iter()
            .fold(num_bigint::BigInt::zero(), |acc, value| {
                integer::gcd_bigint(&acc, value)
            });
        if divisor.is_zero() {
            return None;
        }
        scaled
            .iter()
            .map(|value| (value / &divisor).to_i128())
            .collect()
    }

    /// Returns `Some(k)` if `value == 2^k` for a positive integer `value`, or `None` otherwise.
    pub fn power_of_two_shift(value: &num_bigint::BigInt) -> Option<u32> {
        if !value.is_positive() {
            return None;
        }
        let bits = value.bits();
        let tz = value.trailing_zeros()?;
        if bits == tz + 1 {
            u32::try_from(tz).ok()
        } else {
            None
        }
    }

    /// Converts `(numerators, denominator)` into reduced [`num_rational::BigRational`] entries, taking the
    /// bit-shift fast path whenever `denominator` is a power of two.
    pub fn to_rationals(
        numerators: &[num_bigint::BigInt],
        denominator: &num_bigint::BigInt,
    ) -> Vec<num_rational::BigRational> {
        if denominator.is_one() {
            return numerators
                .iter()
                .map(|num| num_rational::BigRational::from_integer(num.clone()))
                .collect();
        }
        if let Some(shift) = Rational::power_of_two_shift(denominator) {
            return numerators
                .iter()
                .map(|num| Dyadic::from_bigint_shifted(num.clone(), shift))
                .collect();
        }

        numerators
            .iter()
            .map(|num| {
                if num.is_zero() {
                    num_rational::BigRational::zero()
                } else {
                    num_rational::BigRational::new(num.clone(), denominator.clone())
                }
            })
            .collect()
    }

    /// Computes exact `sum_i costs[i] * (numerators[i] / denominator)` with one final GCD.
    pub fn dot_scaled(
        costs: &[num_rational::BigRational],
        numerators: &[num_bigint::BigInt],
        denominator: &num_bigint::BigInt,
    ) -> num_rational::BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let mut acc = num_bigint::BigInt::zero();
        for (cost, num) in costs.iter().zip(numerators) {
            if cost.is_zero() || num.is_zero() {
                continue;
            }
            if cost_den.is_one() {
                acc += cost.numer() * num;
            } else {
                acc += Rational::scale_to(cost, &cost_den) * num;
            }
        }
        if acc.is_zero() {
            return num_rational::BigRational::zero();
        }
        let total_den = if cost_den.is_one() {
            denominator.clone()
        } else if denominator.is_one() {
            cost_den
        } else {
            cost_den * denominator
        };
        if total_den.is_one() {
            num_rational::BigRational::from_integer(acc)
        } else {
            num_rational::BigRational::new(acc, total_den)
        }
    }

    /// Computes exact `sum_i costs[i] * values[i]` over a single shared denominator.
    pub fn dot(
        costs: &[num_rational::BigRational],
        values: &[num_rational::BigRational],
    ) -> num_rational::BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let val_den = Rational::common_denom(values.iter());

        let mut acc = num_bigint::BigInt::zero();
        for (cost, value) in costs.iter().zip(values) {
            if cost.is_zero() || value.is_zero() {
                continue;
            }
            if cost_den.is_one() {
                acc += cost.numer() * Rational::scale_to(value, &val_den);
            } else if val_den.is_one() {
                acc += Rational::scale_to(cost, &cost_den) * value.numer();
            } else {
                acc += Rational::scale_to(cost, &cost_den) * Rational::scale_to(value, &val_den);
            }
        }

        if acc.is_zero() {
            return num_rational::BigRational::zero();
        }
        let denom = &cost_den * &val_den;
        if denom.is_one() {
            num_rational::BigRational::from_integer(acc)
        } else {
            num_rational::BigRational::new(acc, denom)
        }
    }
}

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

/// Call-frame-local GCD workspace caching the trailing-zero shift and shifted odd limbs of a
/// fixed shared denominator across a batch of numerators.
#[derive(Clone, Debug)]
pub struct FixedDenomGcd {
    denom_abs: num_bigint::BigUint,
    denom_tz: u64,
    denom_odd: Vec<u64>,
    scratch: GcdScratch,
}

impl FixedDenomGcd {
    /// Precomputes the trailing-zero shift and odd limbs for `denom`.
    #[must_use]
    pub fn new(denom: &num_bigint::BigUint) -> Self {
        let mut denom_odd = Vec::new();
        let denom_tz = if denom.is_zero() {
            0
        } else {
            let tz = denom.trailing_zeros().unwrap_or(0);
            load_shifted_limbs(denom, tz, &mut denom_odd);
            tz
        };
        Self {
            denom_abs: denom.clone(),
            denom_tz,
            denom_odd,
            scratch: GcdScratch::new(),
        }
    }

    /// Returns the fixed denominator magnitude cached by this helper.
    #[must_use]
    pub const fn denom(&self) -> &num_bigint::BigUint {
        &self.denom_abs
    }

    /// Computes `gcd(value, denom)` reusing the cached odd limbs and scratch workspace.
    #[must_use]
    pub fn gcd(&mut self, value: &num_bigint::BigUint) -> num_bigint::BigUint {
        if self.denom_odd.is_empty() {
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
        if is_one_limbs(&self.denom_odd) {
            return num_bigint::BigUint::one() << shift;
        }
        load_shifted_limbs(value, tz_a, &mut self.scratch.a);
        self.scratch.b.clear();
        self.scratch.b.extend_from_slice(&self.denom_odd);

        gcd_odd_limbs_with_scratch(shift, &mut self.scratch)
    }
}

#[inline]
fn trim_limbs(limbs: &mut Vec<u64>) {
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
}

fn load_shifted_limbs(val: &num_bigint::BigUint, shift: u64, out: &mut Vec<u64>) {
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
fn limbs_bit_len(limbs: &[u64]) -> u64 {
    let Some(&top) = limbs.last() else {
        return 0;
    };
    let high_words = u64::try_from(limbs.len().saturating_sub(1)).unwrap_or(u64::MAX);
    high_words
        .saturating_mul(64)
        .saturating_add(u64::from(64 - top.leading_zeros()))
}

#[inline]
fn cmp_limbs(a: &[u64], b: &[u64]) -> Ordering {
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

fn limbs_to_biguint(limbs: &[u64]) -> num_bigint::BigUint {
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
fn shift_right_top_u64_limbs(limbs: &[u64], shift: u64) -> u64 {
    let word = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit = u32::try_from(shift % 64).unwrap_or(0);
    let lo = limbs.get(word).copied().unwrap_or(0);
    if bit == 0 {
        lo
    } else {
        let hi = limbs.get(word.saturating_add(1)).copied().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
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

fn lehmer_cofactors_limbs(a: &[u64], b: &[u64], a_bits: u64) -> Option<LehmerMatrix> {
    if a_bits <= 128 {
        return None;
    }
    let shift = a_bits - 63;
    let mut u = shift_right_top_u64_limbs(a, shift);
    let mut v = shift_right_top_u64_limbs(b, shift);
    if v == 0 {
        return None;
    }

    let (mut a0, mut b0, mut a1, mut b1) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut even = true;
    let mut steps = 0_u32;

    loop {
        let (q_lo, q_hi) = if even {
            if u < b0 || v <= a1 {
                break;
            }
            ((u - b0) / (v + b1), (u + a0) / (v - a1))
        } else {
            if u < a0 || v <= b1 {
                break;
            }
            ((u - a0) / (v + a1), (u + b0) / (v - b1))
        };
        if q_lo != q_hi || q_lo == 0 {
            break;
        }
        let na_wide =
            u128::from(a0).saturating_add(u128::from(q_lo).saturating_mul(u128::from(a1)));
        let nb_wide =
            u128::from(b0).saturating_add(u128::from(q_lo).saturating_mul(u128::from(b1)));
        if na_wide >= LEHMER_COFACTOR_LIMIT || nb_wide >= LEHMER_COFACTOR_LIMIT {
            break;
        }
        let (Ok(na), Ok(nb)) = (u64::try_from(na_wide), u64::try_from(nb_wide)) else {
            break;
        };
        let nu = u - q_lo * v;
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

fn fused_sub_mul_limbs(x: &[u64], kx: u64, y: &[u64], ky: u64, out: &mut Vec<u64>) {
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

fn gcd_odd_limbs_with_scratch(shift: u64, scratch: &mut GcdScratch) -> num_bigint::BigUint {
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
        if a_bits.saturating_sub(b_bits) <= 32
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

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Signed as _, Zero as _};
    use proptest::prelude::*;

    use crate::rational;

    fn rat(num: i64, den: i64) -> num_rational::BigRational {
        num_rational::BigRational::new(num_bigint::BigInt::from(num), num_bigint::BigInt::from(den))
    }

    #[test]
    fn common_denom_and_dot_match_direct_rational_arithmetic() {
        let costs = [rat(0, 1), rat(3, 4), rat(-5, 1), rat(7, 6)];
        let vals = [rat(11, 13), rat(2, 9), rat(4, 9), rat(-3, 2)];

        assert_eq!(
            rational::Rational::common_denom(costs.iter()),
            num_bigint::BigInt::from(12)
        );
        assert_eq!(
            rational::Rational::common_denom(vals.iter()),
            num_bigint::BigInt::from(234)
        );

        let expected: num_rational::BigRational = costs.iter().zip(&vals).map(|(c, v)| c * v).sum();
        assert_eq!(rational::Rational::dot(&costs, &vals), expected);

        let int_costs = [rat(2, 1), rat(-3, 1), rat(0, 1)];
        let common_vals = [rat(5, 7), rat(4, 7), rat(9, 7)];
        let expected_int: num_rational::BigRational =
            int_costs.iter().zip(&common_vals).map(|(c, v)| c * v).sum();
        assert_eq!(
            rational::Rational::dot(&int_costs, &common_vals),
            expected_int
        );

        let val_den = num_bigint::BigInt::from(234);
        let val_nums: Vec<num_bigint::BigInt> = vals
            .iter()
            .map(|v| rational::Rational::scale_to(v, &val_den))
            .collect();
        assert_eq!(
            rational::Rational::dot_scaled(&costs, &val_nums, &val_den),
            expected
        );
        assert_eq!(
            rational::Rational::dot_scaled(
                &int_costs,
                &[
                    num_bigint::BigInt::from(5),
                    num_bigint::BigInt::from(4),
                    num_bigint::BigInt::from(9)
                ],
                &num_bigint::BigInt::from(7),
            ),
            expected_int
        );
    }

    #[test]
    fn dyadic_encoding_shift_and_tolerance_boundaries_match_bigrational() {
        let samples = [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.125,
            std::f64::consts::PI,
            -1e-12,
            1e20,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(7),
            12345.6789012345,
        ];
        for &v in &samples {
            let d = rational::Dyadic::from_float(v).unwrap();
            let expected = num_rational::BigRational::from_float(v).unwrap();
            assert_eq!(d.to_rational(), expected, "v={v}");
            for bound in [-1_000_000_i64, -1, 0, 1, 1_000_000] {
                let (num, shift) = d.sub_i64(bound);
                let got = rational::Dyadic::from_bigint_shifted(num, shift);
                assert_eq!(
                    got,
                    &expected
                        - num_rational::BigRational::from_integer(num_bigint::BigInt::from(bound))
                );
            }
        }
        assert!(rational::Dyadic::from_float(f64::NAN).is_none());
        assert!(rational::Dyadic::from_float(f64::INFINITY).is_none());
        assert!(rational::Dyadic::from_float(f64::NEG_INFINITY).is_none());

        assert_eq!(
            rational::Rational::power_of_two_shift(&num_bigint::BigInt::from(1)),
            Some(0)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&(num_bigint::BigInt::from(1) << 127)),
            Some(127)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&num_bigint::BigInt::from(6)),
            None
        );

        let factor = 1_000_000_u64;
        for shift in [0_u32, 10, 53, 80] {
            for exp in [-25_i32, -10, 0, 10] {
                let tol = rational::Rational::scaled(10, 10_000_000, exp).unwrap();
                let k = i64::from(shift) + i64::from(exp);
                let mut candidates = vec![
                    num_bigint::BigInt::from(0),
                    num_bigint::BigInt::from(1),
                    num_bigint::BigInt::from(2),
                ];
                if k >= 0 {
                    let exact = (num_bigint::BigInt::from(1) << (k as u32))
                        / num_bigint::BigInt::from(factor);
                    for delta in [-2_i64, -1, 0, 1, 2] {
                        let c = &exact + num_bigint::BigInt::from(delta);
                        if c >= num_bigint::BigInt::from(0) {
                            candidates.push(c);
                        }
                    }
                }
                for num in candidates {
                    let rat_val = rational::Dyadic::from_bigint_shifted(num.clone(), shift);
                    let got = rational::Dyadic::exceeds_scaled_unit(&num, shift, factor, exp);
                    assert_eq!(got, rat_val > tol, "num={num}, shift={shift}, exp={exp}");
                }
            }
        }
    }

    #[test]
    fn lehmer_gcd_matches_multi_thousand_bit_fibonacci_and_multiples() {
        let mut f0 = num_bigint::BigInt::from(0);
        let mut f1 = num_bigint::BigInt::from(1);
        for _ in 0..5000 {
            let next = &f0 + &f1;
            f0 = f1;
            f1 = next;
        }
        assert_eq!(
            rational::Rational::gcd(f0.clone(), f1.clone()),
            num_bigint::BigInt::one()
        );

        let factor =
            (num_bigint::BigInt::from(1) << 2500) + num_bigint::BigInt::from(123_456_789_u64);
        assert_eq!(
            rational::Rational::gcd(&f0 * &factor, &f1 * &factor),
            factor
        );
        assert_eq!(
            rational::Rational::gcd(num_bigint::BigInt::zero(), f0.clone()),
            f0
        );
        assert_eq!(
            rational::Rational::gcd(-f0.clone(), num_bigint::BigInt::zero()),
            f0
        );

        let mut scratch = rational::GcdScratch::new();
        let prod_a = (&f0 * &factor).into_parts().1;
        let prod_b = (&f1 * &factor).into_parts().1;
        assert_eq!(
            rational::gcd_biguint_ref_with_scratch(&prod_a, &prod_b, &mut scratch),
            factor.into_parts().1
        );
        // Repeated scratch reuse across powers of 2, 128-bit boundaries, and huge gaps.
        for bits in [1_u32, 63, 64, 65, 127, 128, 129, 256, 512, 1024, 2048, 4096] {
            let p2 = num_bigint::BigUint::one() << bits;
            let shifted = (&p2 + 1_u64) << 17_u32;
            let g_p2 =
                rational::gcd_biguint_ref_with_scratch(&p2, &(p2.clone() << 7_u32), &mut scratch);
            assert_eq!(g_p2, p2);
            let g_gap = rational::gcd_biguint_ref_with_scratch(
                &shifted,
                &num_bigint::BigUint::from(3_u64),
                &mut scratch,
            );
            let g_ref = rational::gcd_biguint_ref(&shifted, &num_bigint::BigUint::from(3_u64));
            assert_eq!(g_gap, g_ref);
        }
    }

    #[test]
    fn limb_helpers_handle_equal_products_and_full_zero_low_limbs() {
        let mut out = vec![42_u64];
        let x = [0x1122_3344_5566_7788_u64, 0x99aa_bbcc_ddee_ff00_u64];
        rational::fused_sub_mul_limbs(&x, 17, &x, 17, &mut out);
        assert!(out.is_empty());

        // Cross-limb borrow propagation where high product wins by a carry.
        let a = [0_u64, 1];
        let b = [1_u64, 0];
        rational::fused_sub_mul_limbs(&a, 2, &b, 3, &mut out);
        assert_eq!(out, vec![u64::MAX - 2, 1]);

        let mut aligned = vec![0_u64, 0, 5, 1];
        rational::strip_trailing_zeros_limbs(&mut aligned);
        assert_eq!(aligned, vec![5, 1]);

        let mut unaligned = vec![0_u64, 1_u64 << 7, 3];
        rational::strip_trailing_zeros_limbs(&mut unaligned);
        assert_eq!(unaligned, vec![1_u64 | (3_u64 << 57)]);

        let mut all_zero = vec![0_u64, 0];
        rational::strip_trailing_zeros_limbs(&mut all_zero);
        assert!(all_zero.is_empty());
    }

    #[test]
    fn lcm_and_scaled_handle_negative_and_zero_inputs() {
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-3), &num_bigint::BigInt::from(5)),
            num_bigint::BigInt::from(15)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(1), &num_bigint::BigInt::from(-5)),
            num_bigint::BigInt::from(5)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-5), &num_bigint::BigInt::from(1)),
            num_bigint::BigInt::from(5)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-4), &num_bigint::BigInt::from(-6)),
            num_bigint::BigInt::from(12)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(0), &num_bigint::BigInt::from(5)),
            num_bigint::BigInt::from(0)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-5), &num_bigint::BigInt::from(0)),
            num_bigint::BigInt::from(0)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(0), &num_bigint::BigInt::from(0)),
            num_bigint::BigInt::from(0)
        );

        assert_eq!(rational::Rational::scaled(3, 0, 2), None);
        assert_eq!(
            rational::Rational::scaled(3, 4, 3),
            Some(num_rational::BigRational::from_integer(
                num_bigint::BigInt::from(6)
            ))
        );
        assert_eq!(
            rational::Rational::scaled(3, 4, -2),
            Some(num_rational::BigRational::new(
                num_bigint::BigInt::from(3),
                num_bigint::BigInt::from(16)
            ))
        );
        assert_eq!(
            rational::Rational::scaled(0, 7, i32::MIN),
            Some(num_rational::BigRational::zero())
        );
        assert_eq!(
            rational::Rational::scaled(0, -7, i32::MAX),
            Some(num_rational::BigRational::zero())
        );

        let dyad = rational::Dyadic::from_float(0.25).unwrap();
        assert_eq!(dyad.scaled_to(2), Some(num_bigint::BigInt::from(1)));
        assert_eq!(dyad.scaled_to(4), Some(num_bigint::BigInt::from(4)));
        assert_eq!(dyad.scaled_to(1), None);
        assert_eq!(
            rational::Dyadic {
                mantissa: 0,
                exponent: -10
            }
            .scaled_to(0),
            Some(num_bigint::BigInt::from(0))
        );
    }

    #[test]
    fn fixed_denom_gcd_matches_ref_across_edge_cases_and_wide_gaps() {
        let one = num_bigint::BigUint::one();
        let zero = num_bigint::BigUint::zero();
        let denoms = [
            zero.clone(),
            one.clone(),
            num_bigint::BigUint::from(16_u64),
            &one << 130_u32,
            ((&one << 200_u32) + 17_u64) * 3_u64,
            ((&one << 300_u32) + 123_456_789_u64) << 73_u32,
            ((&one << 1024_u32) - 1_u64) * 7_u64,
        ];
        let nums = [
            zero,
            one.clone(),
            num_bigint::BigUint::from(3_u64),
            num_bigint::BigUint::from(24_u64),
            &one << 12_u32,
            &one << 130_u32,
            &one << 350_u32,
            ((&one << 300_u32) + 123_456_789_u64) * 5_u64,
            ((&one << 1024_u32) - 1_u64) * 21_u64,
            ((&one << 1400_u32) + 99_u64) << 19_u32,
        ];
        for den in &denoms {
            let mut fixed = rational::FixedDenomGcd::new(den);
            assert_eq!(fixed.denom(), den);
            for num in &nums {
                assert_eq!(
                    fixed.gcd(num),
                    rational::gcd_biguint_ref(num, den),
                    "num={num}, den={den}"
                );
            }
        }
        // Confirm one fast path returns 1 without loading scratch limbs.
        let mut scratch = rational::GcdScratch::new();
        let huge = (&one << 1000_u32) + 13_u64;
        assert_eq!(
            rational::gcd_biguint_ref_with_scratch(&huge, &one, &mut scratch),
            one
        );
        assert_eq!(
            rational::gcd_biguint_ref_with_scratch(&one, &huge, &mut scratch),
            one
        );
        assert!(scratch.a.is_empty());
        assert!(scratch.b.is_empty());
    }

    proptest! {
        #[test]
        fn prop_lehmer_gcd_agrees_with_euclidean(
            limbs_a in prop::collection::vec(any::<u64>(), 0..64),
            limbs_b in prop::collection::vec(any::<u64>(), 0..64),
            limbs_g in prop::collection::vec(any::<u64>(), 0..32),
            neg_a in any::<bool>(),
            neg_b in any::<bool>(),
        ) {
            let words_to_uint = |ws: &[u64]| -> num_bigint::BigUint {
                let mut u32s = Vec::with_capacity(ws.len() * 2);
                for &w in ws {
                    let lo = u32::try_from(w & 0xffff_ffff).unwrap_or(0);
                    let hi = u32::try_from(w >> 32).unwrap_or(0);
                    u32s.push(lo);
                    u32s.push(hi);
                }
                num_bigint::BigUint::from_slice(&u32s)
            };
            let ua = words_to_uint(&limbs_a);
            let ub = words_to_uint(&limbs_b);
            let ug = words_to_uint(&limbs_g);
            let mul_g = if ug.is_zero() { num_bigint::BigUint::one() } else { ug };
            let sign_a = if neg_a { num_bigint::Sign::Minus } else { num_bigint::Sign::Plus };
            let sign_b = if neg_b { num_bigint::Sign::Minus } else { num_bigint::Sign::Plus };
            let a = num_bigint::BigInt::from_biguint(sign_a, &ua * &mul_g);
            let b = num_bigint::BigInt::from_biguint(sign_b, &ub * &mul_g);
            let got = rational::Rational::gcd(a.clone(), b.clone());
            let mut scratch = rational::GcdScratch::new();
            let got_scratch = num_bigint::BigInt::from_biguint(
                num_bigint::Sign::Plus,
                rational::gcd_biguint_ref_with_scratch(a.magnitude(), b.magnitude(), &mut scratch),
            );
            let got_int = crate::integer::gcd_bigint(&a, &b);
            let mut ea = a.abs();
            let mut eb = b.abs();
            while !eb.is_zero() {
                let r = ea % &eb;
                ea = eb;
                eb = r;
            }
            prop_assert_eq!(&got, &ea);
            prop_assert_eq!(&got_scratch, &ea);
            prop_assert_eq!(&got_int, &ea);
        }
    }
}
