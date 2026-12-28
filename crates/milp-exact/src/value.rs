//! Exact rational values over 384-bit integers.
//!
//! [`Value`] is a [`Fraction`] of [`Wide`] parts: lowest terms, positive denominator, and zero as
//! `0 / 1`, so equality and hashing are structural. Arithmetic is exact and returns `None` when a
//! part leaves the 384-bit range. Comparison is total and never overflows.

use std::fmt;

use crate::dyadic::Dyadic;
use crate::integer::Fraction;
use crate::wide::Wide;

/// An exact rational number with a 384-bit numerator and a positive 384-bit denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value {
    ratio: Fraction<Wide>,
}

impl Value {
    /// Additive identity.
    pub const ZERO: Self = Self {
        ratio: Fraction::from_reduced(Wide::ZERO, Wide::ONE),
    };
    /// Multiplicative identity.
    pub const ONE: Self = Self {
        ratio: Fraction::from_reduced(Wide::ONE, Wide::ONE),
    };

    /// Reduces `numerator / denominator`, or returns `None` when the denominator is zero or a
    /// reduced part is out of range.
    #[must_use]
    pub fn new(numerator: Wide, denominator: Wide) -> Option<Self> {
        Fraction::new(numerator, denominator).map(|ratio| Self { ratio })
    }

    /// The integer `value`.
    #[must_use]
    pub const fn from_integer(value: Wide) -> Self {
        Self {
            ratio: Fraction::from_reduced(value, Wide::ONE),
        }
    }

    /// The integer `value`.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_integer(Wide::from_i64(value))
    }

    /// The integer `value`.
    #[must_use]
    pub const fn from_i128(value: i128) -> Self {
        Self::from_integer(Wide::from_i128(value))
    }

    /// Converts an exact [`Dyadic`] value into a [`Value`], returning `None` when the
    /// scaled integer or denominator leaves the 384-bit [`Wide`] range.
    #[must_use]
    pub fn from_dyadic(dyadic: Dyadic) -> Option<Self> {
        if dyadic.exponent() >= 0 {
            dyadic.scaled_wide(0).map(Self::from_integer)
        } else {
            let shift = dyadic.exponent().unsigned_abs();
            Self::new(Wide::from_i64(dyadic.mantissa()), Wide::ONE.shl(shift)?)
        }
    }

    /// Converts a finite IEEE-754 `f64` into its exact [`Value`], returning `None` for
    /// non-finite inputs or exponents outside the 384-bit [`Wide`] range.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        Dyadic::from_f64(value).and_then(Self::from_dyadic)
    }

    /// The reduced numerator, which carries the sign.
    #[must_use]
    pub const fn numerator(&self) -> Wide {
        *self.ratio.numerator()
    }

    /// The reduced, positive denominator.
    #[must_use]
    pub const fn denominator(&self) -> Wide {
        *self.ratio.denominator()
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.ratio.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.ratio.is_negative()
    }

    /// Whether the value is an integer.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.denominator() == Wide::ONE
    }

    /// Greatest integer at most `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn floor(&self) -> Option<Wide> {
        self.ratio.floor()
    }

    /// Least integer at least `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn ceil(&self) -> Option<Wide> {
        self.ratio.ceil()
    }

    /// Returns `self + other`, or `None` when the result or the numerator over the least common
    /// denominator is out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_add(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `self - other`, under the same range conditions as [`Value::checked_add`] with
    /// `-other`.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_sub(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `self * other`, or `None` when the result is out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_mul(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `self / other`, or `None` when `other` is zero or the reciprocal of `other` or the
    /// result is out of range.
    #[must_use]
    pub fn checked_div(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_div(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `-self`, or `None` when the numerator is [`Wide::MIN`].
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        self.ratio.checked_neg().map(|ratio| Self { ratio })
    }

    /// Returns `|self|`, or `None` when the numerator is [`Wide::MIN`].
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        self.ratio.checked_abs().map(|ratio| Self { ratio })
    }
}

impl fmt::Display for Value {
    /// Writes `numerator/denominator`, or the numerator alone for an integer.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.ratio, formatter)
    }
}

/// Bounded proofs of the [`Value`] invariants on small operands.
#[cfg(kani)]
mod proofs {
    use super::Value;
    use crate::wide::Wide;

    fn small() -> Value {
        let (numerator, denominator): (i8, i8) = (kani::any(), kani::any());
        kani::assume(denominator != 0);
        let value = Value::new(
            Wide::from_i64(i64::from(numerator)),
            Wide::from_i64(i64::from(denominator)),
        );
        assert!(value.is_some());
        value.unwrap_or(Value::ZERO)
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn construction_keeps_lowest_terms_and_a_positive_denominator() {
        let value = small();
        assert!(!value.denominator().is_negative() && !value.denominator().is_zero());
        assert_eq!(value.numerator().gcd(&value.denominator()), Some(Wide::ONE));
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn floor_and_ceil_bracket_the_value() {
        let value = small();
        let (Some(floor), Some(ceil)) = (value.floor(), value.ceil()) else {
            unreachable!("a positive denominator keeps rounding in range");
        };
        let (floor, ceil) = (Value::from_integer(floor), Value::from_integer(ceil));
        assert!(floor <= value && value <= ceil);
        let gap = ceil.checked_sub(&floor);
        let expected = if value.is_integer() {
            Value::ZERO
        } else {
            Value::ONE
        };
        assert_eq!(gap, Some(expected));
    }

    #[kani::proof]
    #[kani::unwind(20)]
    fn negation_reverses_order() {
        let (first, second) = (small(), small());
        let (Some(first_negated), Some(second_negated)) =
            (first.checked_neg(), second.checked_neg())
        else {
            unreachable!("small numerators negate");
        };
        assert_eq!(first.cmp(&second), second_negated.cmp(&first_negated));
    }
}

#[cfg(test)]
mod tests;
