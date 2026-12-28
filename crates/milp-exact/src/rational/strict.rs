//! Strictly positive exact rationals supporting infallible reciprocal and division.

use std::fmt;
use std::num::NonZeroU64;
use std::ops::{Add, Div, Mul};

use super::{Error, Rational, Repr};
use crate::integer::Fraction;

/// A canonical [`Rational`] guaranteed to be strictly greater than zero.
///
/// Storing scale factors and denominators as [`PositiveRational`] removes impossible
/// divide-by-zero checks and lets callers divide infallibly with `/`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PositiveRational(Rational);

impl PositiveRational {
    /// Multiplicative identity (`1`).
    pub const ONE: Self = Self(Rational::ONE);

    /// Validates that `value > 0`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonPositive`] when `value <= 0`.
    pub fn new(value: Rational) -> Result<Self, Error> {
        if value.is_positive() {
            Ok(Self(value))
        } else {
            Err(Error::NonPositive)
        }
    }

    /// Wraps a non-zero unsigned integer as a strictly positive rational.
    #[must_use]
    pub fn from_nonzero_u64(value: NonZeroU64) -> Self {
        Self(Rational::from(i128::from(value.get())))
    }

    /// Converts `value` into a strictly positive rational.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonPositive`] when `value == 0`.
    pub fn from_u64(value: u64) -> Result<Self, Error> {
        NonZeroU64::new(value)
            .map(Self::from_nonzero_u64)
            .ok_or(Error::NonPositive)
    }

    /// Borrows the underlying [`Rational`].
    #[must_use]
    pub const fn as_rational(&self) -> &Rational {
        &self.0
    }

    /// Unwraps the underlying [`Rational`].
    #[must_use]
    pub fn into_rational(self) -> Rational {
        self.0
    }

    /// Returns the exact multiplicative inverse `1 / self` in O(1) without division checks.
    #[must_use]
    pub fn recip(&self) -> Self {
        let inverted = match &self.0.repr {
            Repr::Small(ratio) => Rational::small(Fraction::from_reduced(
                *ratio.denominator(),
                *ratio.numerator(),
            )),
            Repr::Big(ratio) => {
                Rational::from_reduced(ratio.denominator().clone(), ratio.numerator().clone())
            }
        };
        Self(inverted)
    }

    /// Returns `self * 2^exponent`, preserving strict positivity.
    #[must_use]
    pub fn mul_pow2(&self, exponent: i32) -> Self {
        Self(self.0.mul_pow2(exponent))
    }
}

impl fmt::Display for PositiveRational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}

impl AsRef<Rational> for PositiveRational {
    fn as_ref(&self) -> &Rational {
        &self.0
    }
}

impl From<PositiveRational> for Rational {
    fn from(value: PositiveRational) -> Self {
        value.0
    }
}

impl TryFrom<Rational> for PositiveRational {
    type Error = Error;

    fn try_from(value: Rational) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

macro_rules! positive_binop {
    ($trait:ident, $method:ident, $lhs:ty, $rhs:ty, $out:ty, $body:expr) => {
        impl $trait<&$rhs> for &$lhs {
            type Output = $out;

            fn $method(self, rhs: &$rhs) -> $out {
                let func: fn(&$lhs, &$rhs) -> $out = $body;
                func(self, rhs)
            }
        }

        impl $trait<$rhs> for &$lhs {
            type Output = $out;

            fn $method(self, rhs: $rhs) -> $out {
                $trait::$method(self, &rhs)
            }
        }

        impl $trait<&$rhs> for $lhs {
            type Output = $out;

            fn $method(self, rhs: &$rhs) -> $out {
                $trait::$method(&self, rhs)
            }
        }

        impl $trait<$rhs> for $lhs {
            type Output = $out;

            fn $method(self, rhs: $rhs) -> $out {
                $trait::$method(&self, &rhs)
            }
        }
    };
}

positive_binop!(
    Div,
    div,
    Rational,
    PositiveRational,
    Rational,
    |lhs, rhs| { lhs * rhs.recip().as_rational() }
);
positive_binop!(
    Mul,
    mul,
    PositiveRational,
    PositiveRational,
    PositiveRational,
    |lhs, rhs| PositiveRational(&lhs.0 * &rhs.0)
);
positive_binop!(
    Div,
    div,
    PositiveRational,
    PositiveRational,
    PositiveRational,
    |lhs, rhs| PositiveRational(&lhs.0 * rhs.recip().as_rational())
);
positive_binop!(
    Add,
    add,
    PositiveRational,
    PositiveRational,
    PositiveRational,
    |lhs, rhs| PositiveRational(&lhs.0 + &rhs.0)
);
