//! Checked lowest-terms fractions over any [`Integer`].
//!
//! The denominator is always positive and coprime to the numerator, and zero is `0 / 1`, so equal
//! values have equal representations. Common factors are removed before multiplying where possible,
//! which keeps intermediates small. An operation returns `None` when the result, or an intermediate
//! named in its documentation, leaves the integer range; it never rounds.

use std::cmp::Ordering;
use std::fmt;

use super::{Divisor, Integer, checked_ceil_div, checked_floor_div};

/// A fraction in lowest terms with a positive denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fraction<I> {
    numerator: I,
    denominator: I,
}

impl<I: Integer> Fraction<I> {
    /// Reduces `numerator / denominator`, or returns `None` when the denominator is zero or a
    /// reduced part is out of range.
    #[must_use]
    pub fn new(numerator: I, denominator: I) -> Option<Self> {
        if denominator.is_zero() {
            return None;
        }
        if numerator.is_zero() {
            return Some(Self::from_integer(numerator));
        }
        if numerator == denominator {
            return Some(Self::from_integer(I::one()));
        }
        let common = numerator.gcd(&denominator)?;
        let (numerator, denominator) = divide_both(numerator, denominator, &common)?;
        if denominator.is_negative() {
            Some(Self {
                numerator: numerator.checked_neg()?,
                denominator: denominator.checked_neg()?,
            })
        } else {
            Some(Self {
                numerator,
                denominator,
            })
        }
    }

    /// The fraction `value / 1`.
    #[must_use]
    pub fn from_integer(value: I) -> Self {
        Self {
            numerator: value,
            denominator: I::one(),
        }
    }

    /// Assembles parts already in lowest terms with a positive denominator.
    pub(crate) const fn from_reduced(numerator: I, denominator: I) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// The reduced numerator, which carries the sign.
    #[must_use]
    pub const fn numerator(&self) -> &I {
        &self.numerator
    }

    /// The reduced, positive denominator.
    #[must_use]
    pub const fn denominator(&self) -> &I {
        &self.denominator
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.numerator.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.numerator.is_negative()
    }

    /// Returns `self + other`, or `None` when the result, either scaled term, or the numerator
    /// over the least common denominator is out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        let common = self.denominator.gcd(&other.denominator)?;
        let (own_part, other_part) =
            divide_both(self.denominator.clone(), other.denominator.clone(), &common)?;
        let numerator = self
            .numerator
            .checked_mul(&other_part)?
            .checked_add(&other.numerator.checked_mul(&own_part)?)?;
        if numerator.is_zero() {
            return Some(Self::from_integer(numerator));
        }
        // Any factor the sum shares with the least common denominator divides `common`.
        let shared = numerator.gcd(&common)?;
        let (numerator, rest) = divide_both(numerator, other.denominator.clone(), &shared)?;
        Some(Self {
            numerator,
            denominator: own_part.checked_mul(&rest)?,
        })
    }

    /// Returns `self - other`, under the same range conditions as [`Fraction::checked_add`] with
    /// `-other`.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        self.checked_add(&other.checked_neg()?)
    }

    /// Returns `-self`, or `None` when the numerator is the most negative integer.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        Some(Self {
            numerator: self.numerator.checked_neg()?,
            denominator: self.denominator.clone(),
        })
    }

    /// Returns `|self|`, or `None` when the numerator is the most negative integer.
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        if self.is_negative() {
            self.checked_neg()
        } else {
            Some(self.clone())
        }
    }

    /// Returns `self * other`, or `None` when the result is out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        if self.is_zero() || other.is_zero() {
            return Some(Self::from_integer(I::zero()));
        }
        let first = self.numerator.gcd(&other.denominator)?;
        let second = other.numerator.gcd(&self.denominator)?;
        let (numerator, other_denominator) =
            divide_both(self.numerator.clone(), other.denominator.clone(), &first)?;
        let (other_numerator, denominator) =
            divide_both(other.numerator.clone(), self.denominator.clone(), &second)?;
        Some(Self {
            numerator: numerator.checked_mul(&other_numerator)?,
            denominator: denominator.checked_mul(&other_denominator)?,
        })
    }

    /// Returns `1 / self`, or `None` when it is zero or a part is out of range.
    #[must_use]
    pub fn checked_recip(&self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        if self.is_negative() {
            Some(Self {
                numerator: self.denominator.checked_neg()?,
                denominator: self.numerator.checked_neg()?,
            })
        } else {
            Some(Self {
                numerator: self.denominator.clone(),
                denominator: self.numerator.clone(),
            })
        }
    }

    /// Returns `self / other`, or `None` when `other` is zero or the reciprocal of `other` or the
    /// result is out of range.
    #[must_use]
    pub fn checked_div(&self, other: &Self) -> Option<Self> {
        self.checked_mul(&other.checked_recip()?)
    }

    /// Greatest integer at most `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn floor(&self) -> Option<I> {
        checked_floor_div(&self.numerator, &self.denominator)
    }

    /// Least integer at least `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn ceil(&self) -> Option<I> {
        checked_ceil_div(&self.numerator, &self.denominator)
    }
}

impl<I: Integer> Ord for Fraction<I> {
    /// Compares by double-width cross products, so no pair of fractions overflows.
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_negative(), other.is_negative()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (negative, _) => {
                let magnitudes = self.numerator.cmp_products(
                    &other.denominator,
                    &other.numerator,
                    &self.denominator,
                );
                if negative {
                    magnitudes.reverse()
                } else {
                    magnitudes
                }
            }
        }
    }
}

impl<I: Integer> PartialOrd for Fraction<I> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<I: Integer> fmt::Display for Fraction<I> {
    /// Writes `numerator/denominator`, or the numerator alone for an integer.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.denominator == I::one() {
            write!(formatter, "{}", self.numerator)
        } else {
            write!(formatter, "{}/{}", self.numerator, self.denominator)
        }
    }
}

/// Divides both values by a positive common divisor.
fn divide_both<I: Integer>(first: I, second: I, common: &I) -> Option<(I, I)> {
    if *common == I::one() {
        return Some((first, second));
    }
    let quotient_bits = first
        .bit_length()
        .max(second.bit_length())
        .saturating_sub(common.bit_length())
        .saturating_add(1);
    let divisor = Divisor::new(common, quotient_bits)?;
    Some((divisor.exact(&first)?, divisor.exact(&second)?))
}
