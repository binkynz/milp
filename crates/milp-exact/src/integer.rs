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
mod mersenne;
mod primitive;
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub items under unreachable_pub"
)]
pub(crate) mod word;

use std::cmp::Ordering;
use std::fmt;
use std::hash::Hash;

pub use self::division::{Division, Divisor};
pub use self::fraction::Fraction;
pub use self::mersenne::Mersenne61;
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
