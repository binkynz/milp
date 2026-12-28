//! Zero-dependency exact scalar abstraction shared across generic exact kernels.
//!
//! [`ExactScalar`] exposes checked field arithmetic and deterministic word-size estimation for
//! both fixed-width [`Value`] (no default dependencies) and arbitrary-precision
//! [`Rational`] (behind the `bigint` feature).

use std::fmt;

#[cfg(feature = "bigint")]
use crate::Rational;
use crate::value::Value;

/// An exact rational scalar supporting checked field operations and word-size estimation.
pub trait ExactScalar: Clone + Eq + fmt::Debug + fmt::Display {
    /// Additive identity (`0`).
    fn zero() -> Self;

    /// Multiplicative identity (`1`).
    fn one() -> Self;

    /// Whether `self == 0`.
    fn is_zero(&self) -> bool;

    /// Whether `self < 0`.
    fn is_negative(&self) -> bool;

    /// Whether `self > 0`.
    fn is_positive(&self) -> bool {
        !self.is_negative() && !self.is_zero()
    }

    /// Returns `-self`, or `None` on overflow.
    fn checked_neg(&self) -> Option<Self>;

    /// Returns `1 / self`, or `None` when `self` is zero or on overflow.
    fn checked_recip(&self) -> Option<Self>;

    /// Returns `self + other`, or `None` on overflow.
    fn checked_add(&self, other: &Self) -> Option<Self>;

    /// Returns `self - other`, or `None` on overflow.
    fn checked_sub(&self, other: &Self) -> Option<Self>;

    /// Returns `self * other`, or `None` on overflow.
    fn checked_mul(&self, other: &Self) -> Option<Self>;

    /// Returns `self / other`, or `None` when `other` is zero or on overflow.
    fn checked_div(&self, other: &Self) -> Option<Self>;

    /// Approximate size in 64-bit words for deterministic work accounting (at least `1`).
    fn word_count(&self) -> u64;
}

impl ExactScalar for Value {
    fn zero() -> Self {
        Self::ZERO
    }

    fn one() -> Self {
        Self::ONE
    }

    fn is_zero(&self) -> bool {
        Self::is_zero(self)
    }

    fn is_negative(&self) -> bool {
        Self::is_negative(self)
    }

    fn is_positive(&self) -> bool {
        Self::is_positive(self)
    }

    fn checked_neg(&self) -> Option<Self> {
        Self::checked_neg(self)
    }

    fn checked_recip(&self) -> Option<Self> {
        Self::checked_recip(self)
    }

    fn checked_add(&self, other: &Self) -> Option<Self> {
        Self::checked_add(self, other)
    }

    fn checked_sub(&self, other: &Self) -> Option<Self> {
        Self::checked_sub(self, other)
    }

    fn checked_mul(&self, other: &Self) -> Option<Self> {
        Self::checked_mul(self, other)
    }

    fn checked_div(&self, other: &Self) -> Option<Self> {
        Self::checked_div(self, other)
    }

    fn word_count(&self) -> u64 {
        self.numerator()
            .used_limbs()
            .saturating_add(self.denominator().used_limbs())
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl ExactScalar for Rational {
    fn zero() -> Self {
        Self::ZERO
    }

    fn one() -> Self {
        Self::ONE
    }

    fn is_zero(&self) -> bool {
        Self::is_zero(self)
    }

    fn is_negative(&self) -> bool {
        Self::is_negative(self)
    }

    fn is_positive(&self) -> bool {
        Self::is_positive(self)
    }

    fn checked_neg(&self) -> Option<Self> {
        Some(-self)
    }

    fn checked_recip(&self) -> Option<Self> {
        (Self::ONE / self).ok()
    }

    fn checked_add(&self, other: &Self) -> Option<Self> {
        Some(self + other)
    }

    fn checked_sub(&self, other: &Self) -> Option<Self> {
        Some(self - other)
    }

    fn checked_mul(&self, other: &Self) -> Option<Self> {
        Some(self * other)
    }

    fn checked_div(&self, other: &Self) -> Option<Self> {
        (self / other).ok()
    }

    fn word_count(&self) -> u64 {
        match self.to_i128_parts() {
            Some((numerator, denominator)) => {
                let part = |part: i128| 1 + u64::from(part.unsigned_abs() > u128::from(u64::MAX));
                part(numerator) + part(denominator)
            }
            None => 2 + self.numerator().bits() / 64 + self.denominator().bits() / 64,
        }
    }
}
