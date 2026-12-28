//! Arithmetic operators and ordering for [`Rational`].
//!
//! Each operation tries the inline form first and falls back to arbitrary precision when a part or
//! an intermediate leaves `i128`. The fallback cancels common factors before multiplying, which
//! keeps the operands of the greatest common divisor small.
//!
//! # References
//!
//! - D. E. Knuth (1997), *The Art of Computer Programming*, volume 2, section 4.5.1 (fractions).

use std::cmp::Ordering;
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

use num_bigint::BigInt;

use super::gcd::gcd;
use super::{Error, Rational, Repr, divide};
use crate::integer::Fraction;

impl Rational {
    /// Returns `1 / self`, or `None` for zero.
    #[must_use]
    pub fn checked_recip(&self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        if let Repr::Small(ratio) = &self.repr {
            if let Some(inverse) = ratio.checked_recip() {
                return Some(Self::small(inverse));
            }
        }
        let ratio = self.to_big().into_owned();
        let (numerator, denominator) = (ratio.numerator(), ratio.denominator());
        Some(if self.is_negative() {
            Self::from_reduced(-denominator, -numerator)
        } else {
            Self::from_reduced(denominator.clone(), numerator.clone())
        })
    }

    /// Returns `self / other`, or `None` when `other` is zero.
    #[must_use]
    pub fn checked_div(&self, other: &Self) -> Option<Self> {
        Some(self * &other.checked_recip()?)
    }
}

/// Applies an operation to two inline values, or returns `None` when either is boxed or the inline
/// arithmetic leaves its range. Integers skip the reduction to lowest terms.
fn inline(
    left: &Rational,
    right: &Rational,
    integers: impl Fn(i128, i128) -> Option<i128>,
    fractions: impl Fn(&Fraction<i128>, &Fraction<i128>) -> Option<Fraction<i128>>,
) -> Option<Rational> {
    let (Repr::Small(left), Repr::Small(right)) = (&left.repr, &right.repr) else {
        return None;
    };
    if (left.denominator(), right.denominator()) == (&1, &1) {
        integers(*left.numerator(), *right.numerator()).map(Rational::from)
    } else {
        fractions(left, right).map(Rational::small)
    }
}

/// Adds in arbitrary precision.
fn add_big(left: &Fraction<BigInt>, right: &Fraction<BigInt>) -> Rational {
    let common = gcd(left.denominator(), right.denominator());
    let left_part = divide(left.denominator().clone(), &common);
    let right_part = divide(right.denominator().clone(), &common);
    let numerator = left.numerator() * &right_part + right.numerator() * &left_part;
    // Any factor the sum shares with the least common denominator divides `common`.
    let shared = gcd(&numerator, &common);
    let rest = divide(right.denominator().clone(), &shared);
    Rational::from_reduced(divide(numerator, &shared), left_part * rest)
}

/// Multiplies in arbitrary precision.
fn mul_big(left: &Fraction<BigInt>, right: &Fraction<BigInt>) -> Rational {
    let first = gcd(left.numerator(), right.denominator());
    let second = gcd(right.numerator(), left.denominator());
    Rational::from_reduced(
        divide(left.numerator().clone(), &first) * divide(right.numerator().clone(), &second),
        divide(left.denominator().clone(), &second) * divide(right.denominator().clone(), &first),
    )
}

fn add(left: &Rational, right: &Rational) -> Rational {
    inline(left, right, i128::checked_add, Fraction::checked_add)
        .unwrap_or_else(|| add_big(&left.to_big(), &right.to_big()))
}

fn sub(left: &Rational, right: &Rational) -> Rational {
    inline(left, right, i128::checked_sub, Fraction::checked_sub)
        .unwrap_or_else(|| add_big(&left.to_big(), &(-right).to_big()))
}

fn mul(left: &Rational, right: &Rational) -> Rational {
    inline(left, right, i128::checked_mul, Fraction::checked_mul)
        .unwrap_or_else(|| mul_big(&left.to_big(), &right.to_big()))
}

fn div(left: &Rational, right: &Rational) -> Result<Rational, Error> {
    left.checked_div(right).ok_or(Error::DivisionByZero)
}

/// Implements a binary operator for every mix of owned and borrowed operands.
macro_rules! binary_operator {
    ($operator:ident, $method:ident, $output:ty) => {
        impl $operator<&Rational> for &Rational {
            type Output = $output;

            fn $method(self, other: &Rational) -> $output {
                $method(self, other)
            }
        }

        impl $operator<Rational> for &Rational {
            type Output = $output;

            fn $method(self, other: Rational) -> $output {
                $method(self, &other)
            }
        }

        impl $operator<&Rational> for Rational {
            type Output = $output;

            fn $method(self, other: &Rational) -> $output {
                $method(&self, other)
            }
        }

        impl $operator<Rational> for Rational {
            type Output = $output;

            fn $method(self, other: Rational) -> $output {
                $method(&self, &other)
            }
        }
    };
}

/// Implements an assigning operator for owned and borrowed operands.
macro_rules! assign_operator {
    ($operator:ident, $method:ident, $function:ident) => {
        impl $operator<&Rational> for Rational {
            fn $method(&mut self, other: &Rational) {
                *self = $function(self, other);
            }
        }

        impl $operator<Rational> for Rational {
            fn $method(&mut self, other: Rational) {
                *self = $function(self, &other);
            }
        }
    };
}

binary_operator!(Add, add, Rational);
binary_operator!(Sub, sub, Rational);
binary_operator!(Mul, mul, Rational);
binary_operator!(Div, div, Result<Rational, Error>);
assign_operator!(AddAssign, add_assign, add);
assign_operator!(SubAssign, sub_assign, sub);
assign_operator!(MulAssign, mul_assign, mul);

impl Neg for &Rational {
    type Output = Rational;

    fn neg(self) -> Rational {
        if let Repr::Small(ratio) = &self.repr {
            if let Some(negated) = ratio.checked_neg() {
                return Rational::small(negated);
            }
        }
        let ratio = self.to_big();
        Rational::from_reduced(-ratio.numerator(), ratio.denominator().clone())
    }
}

impl Neg for Rational {
    type Output = Self;

    fn neg(self) -> Self {
        -&self
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.repr, &other.repr) {
            (Repr::Small(left), Repr::Small(right)) => left.cmp(right),
            _ => self.to_big().cmp(&other.to_big()),
        }
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
