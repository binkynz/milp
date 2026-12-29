//! Checked integer arithmetic: the one home for rounding division, divisors, and residues.
//!
//! [`Integer`] is the sealed interface shared by `i64`, `i128`, [`Wide`], and [`Vast`], and by
//! `num_bigint::BigInt` under the `bigint` feature. The generic helpers here are written once
//! against it:
//!
//! - [`checked_floor_div`] and [`checked_ceil_div`] round towards minus and plus infinity.
//! - [`Division`] and [`Divisor`] divide exactly from the low end.
//! - [`Fraction`] keeps a ratio in lowest terms with a positive denominator.
//! - [`Mersenne61`] gives cheap residues modulo `2^61 - 1`.
//! - [`gcd_u64`], [`gcd_u128`], [`lcm_u64`], and [`lcm_u128`] serve plain unsigned words.
//!
//! Operations are exact. One whose result does not fit returns `None`; nothing wraps, saturates,
//! or rounds silently.
//!
//! # References
//!
//! - J. Stein (1967), "Computational problems associated with Racah algebra", *Journal of
//!   Computational Physics* 1(3):397-405 (binary greatest common divisor).

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
mod bigint;
mod division;
mod fraction;

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hash;

pub use self::division::{Division, Divisor};
pub use self::fraction::Fraction;
use crate::vast::Vast;
use crate::wide::Wide;

mod sealed {
    /// Prevents implementations of [`super::Integer`] outside this crate.
    pub trait Sealed {}
}

impl sealed::Sealed for i64 {}
impl sealed::Sealed for i128 {}
impl sealed::Sealed for Wide {}
impl sealed::Sealed for Vast {}

/// A signed integer with checked, exact arithmetic.
///
/// Sealed: the generic algorithms in this crate rely on the exact contracts below, so only this
/// crate implements it.
pub trait Integer: sealed::Sealed + Clone + fmt::Debug + fmt::Display + Eq + Ord + Hash {
    /// Converts a word; every implementation holds all of `i64`.
    #[must_use]
    fn from_i64(value: i64) -> Self;

    /// Additive identity.
    #[must_use]
    fn zero() -> Self {
        Self::from_i64(0)
    }

    /// Multiplicative identity.
    #[must_use]
    fn one() -> Self {
        Self::from_i64(1)
    }

    /// Narrows to `i128`, or returns `None` when out of range.
    #[must_use]
    fn to_i128(&self) -> Option<i128>;

    /// Whether the value is zero.
    #[must_use]
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    fn is_negative(&self) -> bool;

    /// Returns `self + other`, or `None` when out of range.
    #[must_use]
    fn checked_add(&self, other: &Self) -> Option<Self>;

    /// Returns `self - other`, or `None` when out of range.
    #[must_use]
    fn checked_sub(&self, other: &Self) -> Option<Self>;

    /// Returns `-self`, or `None` when out of range.
    #[must_use]
    fn checked_neg(&self) -> Option<Self>;

    /// Returns `|self|`, or `None` when out of range.
    #[must_use]
    fn checked_abs(&self) -> Option<Self> {
        if self.is_negative() {
            self.checked_neg()
        } else {
            Some(self.clone())
        }
    }

    /// Returns `self * other`, or `None` when out of range.
    #[must_use]
    fn checked_mul(&self, other: &Self) -> Option<Self>;

    /// Returns `self * 2^bits`, or `None` when out of range.
    #[must_use]
    fn shl(&self, bits: u32) -> Option<Self>;

    /// Returns `floor(self / 2^bits)`.
    #[must_use]
    fn shr(&self, bits: u32) -> Self;

    /// Largest `k` such that `2^k` divides the value, or `None` for zero.
    #[must_use]
    fn trailing_zeros(&self) -> Option<u32>;

    /// Bits in `|self|`, `0` for zero.
    #[must_use]
    fn bit_length(&self) -> u32;

    /// Returns `self mod 2^64`.
    #[must_use]
    fn low_u64(&self) -> u64;

    /// Returns `self * other mod 2^bits` in `[0, 2^bits)`, or `None` when that range does not fit.
    #[must_use]
    fn mul_low(&self, other: &Self, bits: u32) -> Option<Self>;

    /// Returns the quotient truncated towards zero and the remainder, which takes the sign of
    /// `self`; `None` for a zero divisor or a quotient out of range.
    #[must_use]
    fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)>;

    /// Non-negative greatest common divisor, with `gcd(0, 0) == 0`.
    ///
    /// `None` only when the result is the magnitude of the most negative value.
    #[must_use]
    fn gcd(&self, other: &Self) -> Option<Self>;

    /// Compares `|self * factor|` with `|other * other_factor|` in double width, without overflow.
    #[must_use]
    fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering;

    /// Residue modulo `2^61 - 1`.
    #[must_use]
    fn mersenne61(&self) -> Mersenne61;
}

/// Returns `floor(numerator / divisor)`, or `None` for a zero divisor or a quotient out of range.
#[must_use]
pub fn checked_floor_div<I: Integer>(numerator: &I, divisor: &I) -> Option<I> {
    let (quotient, remainder) = numerator.div_rem(divisor)?;
    if remainder.is_zero() || remainder.is_negative() == divisor.is_negative() {
        Some(quotient)
    } else {
        quotient.checked_sub(&I::one())
    }
}

/// Returns `ceil(numerator / divisor)`, or `None` for a zero divisor or a quotient out of range.
#[must_use]
pub fn checked_ceil_div<I: Integer>(numerator: &I, divisor: &I) -> Option<I> {
    let (quotient, remainder) = numerator.div_rem(divisor)?;
    if remainder.is_zero() || remainder.is_negative() != divisor.is_negative() {
        Some(quotient)
    } else {
        quotient.checked_add(&I::one())
    }
}

macro_rules! binary_gcd {
    ($first:expr, $second:expr) => {{
        let (mut small, mut large) = ($first, $second);
        if small == 0 {
            return large;
        }
        if large == 0 {
            return small;
        }
        let twos = (small | large).trailing_zeros();
        small >>= small.trailing_zeros();
        while large != 0 {
            large >>= large.trailing_zeros();
            (small, large) = (small.min(large), small.abs_diff(large));
        }
        small << twos
    }};
}

/// Greatest common divisor, with `gcd(0, 0) == 0`.
#[must_use]
pub fn gcd_u64(first: u64, second: u64) -> u64 {
    binary_gcd!(first, second)
}

/// Greatest common divisor, with `gcd(0, 0) == 0`; runs in single words when both operands fit.
#[must_use]
pub fn gcd_u128(first: u128, second: u128) -> u128 {
    if word::high(first | second) == 0 {
        return u128::from(gcd_u64(word::low(first), word::low(second)));
    }
    binary_gcd!(first, second)
}

/// Least common multiple, `0` when either operand is `0`, or `None` when out of range.
#[must_use]
pub fn lcm_u64(first: u64, second: u64) -> Option<u64> {
    if first == 0 || second == 0 {
        return Some(0);
    }
    (first / gcd_u64(first, second)).checked_mul(second)
}

/// Least common multiple, `0` when either operand is `0`, or `None` when out of range.
#[must_use]
pub fn lcm_u128(first: u128, second: u128) -> Option<u128> {
    if first == 0 || second == 0 {
        return Some(0);
    }
    (first / gcd_u128(first, second)).checked_mul(second)
}

#[cfg(test)]
mod tests;

use std::ops::{Add, Mul, Neg, Sub};

/// A residue modulo `2^61 - 1`, always stored in `[0, 2^61 - 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mersenne61(u64);

impl Mersenne61 {
    /// The prime `2^61 - 1`.
    pub const MODULUS: u64 = (1 << 61) - 1;
    /// Residue of zero.
    pub const ZERO: Self = Self(0);
    /// Residue of one.
    pub const ONE: Self = Self(1);
    /// Weight of one limb: `2^64 == 2^3`.
    const LIMB: Self = Self(8);

    /// Reduces `value`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        let folded = (value & Self::MODULUS) + (value >> 61);
        if folded >= Self::MODULUS {
            Self(folded - Self::MODULUS)
        } else {
            Self(folded)
        }
    }

    /// Reduces the unsigned integer with little-endian `limbs`.
    #[must_use]
    pub fn from_limbs(limbs: &[u64]) -> Self {
        limbs.iter().rev().fold(Self::ZERO, |residue, &limb| {
            residue * Self::LIMB + Self::new(limb)
        })
    }

    /// The representative in `[0, 2^61 - 1)`.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Reduces a product of two residues, which is below `2^122`.
    fn reduce(product: u128) -> Self {
        Self::new((word::low(product) & Self::MODULUS) + word::low(product >> 61))
    }
}

impl Add for Mersenne61 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.0 + other.0)
    }
}

impl Neg for Mersenne61 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(Self::MODULUS - self.0)
    }
}

impl Sub for Mersenne61 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }
}

impl Mul for Mersenne61 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::reduce(u128::from(self.0) * u128::from(other.0))
    }
}

macro_rules! impl_integer {
    ($int:ident, $gcd:ident) => {
        impl Integer for $int {
            fn from_i64(value: i64) -> Self {
                $int::from(value)
            }

            fn to_i128(&self) -> Option<i128> {
                Some(i128::from(*self))
            }

            fn is_negative(&self) -> bool {
                *self < 0
            }

            fn checked_add(&self, other: &Self) -> Option<Self> {
                $int::checked_add(*self, *other)
            }

            fn checked_sub(&self, other: &Self) -> Option<Self> {
                $int::checked_sub(*self, *other)
            }

            fn checked_neg(&self) -> Option<Self> {
                $int::checked_neg(*self)
            }

            fn checked_mul(&self, other: &Self) -> Option<Self> {
                $int::checked_mul(*self, *other)
            }

            fn shl(&self, bits: u32) -> Option<Self> {
                if *self == 0 {
                    return Some(0);
                }
                let shifted = $int::checked_shl(*self, bits)?;
                (shifted >> bits == *self).then_some(shifted)
            }

            fn shr(&self, bits: u32) -> Self {
                $int::checked_shr(*self, bits).unwrap_or(if *self < 0 { -1 } else { 0 })
            }

            fn trailing_zeros(&self) -> Option<u32> {
                (*self != 0).then(|| $int::trailing_zeros(*self))
            }

            fn bit_length(&self) -> u32 {
                $int::BITS - $int::unsigned_abs(*self).leading_zeros()
            }

            fn low_u64(&self) -> u64 {
                word::low(word::to_bits(i128::from(*self)))
            }

            fn mul_low(&self, other: &Self, bits: u32) -> Option<Self> {
                let unused = ($int::BITS - 1).checked_sub(bits)?;
                Some($int::wrapping_mul(*self, *other) & ($int::MAX >> unused))
            }

            fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
                Some((
                    $int::checked_div(*self, *divisor)?,
                    $int::checked_rem(*self, *divisor)?,
                ))
            }

            fn gcd(&self, other: &Self) -> Option<Self> {
                let common = $gcd($int::unsigned_abs(*self), $int::unsigned_abs(*other));
                $int::try_from(common).ok()
            }

            fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering {
                let magnitude = |value: &Self| u128::from($int::unsigned_abs(*value));
                word::mul_wide(magnitude(self), magnitude(factor))
                    .cmp(&word::mul_wide(magnitude(other), magnitude(other_factor)))
            }

            fn mersenne61(&self) -> Mersenne61 {
                let magnitude = u128::from($int::unsigned_abs(*self));
                let residue =
                    Mersenne61::from_limbs(&[word::low(magnitude), word::high(magnitude)]);
                if *self < 0 { -residue } else { residue }
            }
        }
    };
}

impl_integer!(i64, gcd_u64);
impl_integer!(i128, gcd_u128);

pub(crate) mod word {
    /// Bits in one limb.
    pub(crate) const BITS: u32 = u64::BITS;

    /// Low 64 bits of a double word.
    #[inline]
    pub(crate) const fn low(value: u128) -> u64 {
        let [b0, b1, b2, b3, b4, b5, b6, b7, ..] = value.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
    }

    /// High 64 bits of a double word.
    #[inline]
    pub(crate) const fn high(value: u128) -> u64 {
        let [.., b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
        u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])
    }

    /// Lossless conversion from `usize` to `u64` on targets up to 64 bits wide.
    #[inline]
    pub(crate) fn usize_to_u64(value: usize) -> u64 {
        const {
            assert!(usize::BITS <= u64::BITS);
        }
        let mut out = 0_u64;
        for &byte in value.to_le_bytes().iter().rev() {
            out = (out << 8) | u64::from(byte);
        }
        out
    }

    /// The double word `high * 2^64 + low`.
    #[inline]
    pub(crate) fn join(low: u64, high: u64) -> u128 {
        u128::from(low) | (u128::from(high) << 64)
    }

    /// Two's-complement bit pattern of a signed double word.
    #[inline]
    pub(crate) const fn to_bits(value: i128) -> u128 {
        u128::from_ne_bytes(value.to_ne_bytes())
    }

    /// Signed double word with the two's-complement pattern `bits`.
    #[inline]
    pub(crate) const fn from_bits(bits: u128) -> i128 {
        i128::from_ne_bytes(bits.to_ne_bytes())
    }

    /// Computes `a + b + carry`, returning the sum modulo `2^64` and the carry out.
    #[inline]
    pub(crate) fn add_carry(a: u64, b: u64, carry: bool) -> (u64, bool) {
        let (sum, first) = a.overflowing_add(b);
        let (sum, second) = sum.overflowing_add(u64::from(carry));
        (sum, first || second)
    }

    /// Computes `a - b - borrow`, returning the difference modulo `2^64` and the borrow out.
    #[inline]
    pub(crate) fn sub_borrow(a: u64, b: u64, borrow: bool) -> (u64, bool) {
        let (difference, first) = a.overflowing_sub(b);
        let (difference, second) = difference.overflowing_sub(u64::from(borrow));
        (difference, first || second)
    }

    /// Computes `a * b + c + d` as `(low, high)`; the total never exceeds `2^128 - 1`.
    #[inline]
    pub(crate) fn mul_add(a: u64, b: u64, c: u64, d: u64) -> (u64, u64) {
        let total = u128::from(a) * u128::from(b) + u128::from(c) + u128::from(d);
        (low(total), high(total))
    }

    /// Full 256-bit product of two double words as `(high, low)`, which orders lexicographically.
    pub(crate) fn mul_wide(a: u128, b: u128) -> (u128, u128) {
        let (p0, carry) = mul_add(low(a), low(b), 0, 0);
        let (p1, p2) = mul_add(low(a), high(b), carry, 0);
        let (p1, carry) = mul_add(high(a), low(b), p1, 0);
        let (p2, p3) = mul_add(high(a), high(b), p2, carry);
        (join(p2, p3), join(p0, p1))
    }

    /// Inverse of an odd `value` modulo `2^64`.
    ///
    /// `value * value == 1 (mod 8)`, so `value` is its own inverse to 3 bits and each of the five
    /// Newton steps doubles that precision.
    #[inline]
    pub(crate) const fn inverse(value: u64) -> u64 {
        let mut inverse = value;
        let mut step = 0;
        while step < 5 {
            inverse = inverse.wrapping_mul(2_u64.wrapping_sub(value.wrapping_mul(inverse)));
            step += 1;
        }
        inverse
    }
}
