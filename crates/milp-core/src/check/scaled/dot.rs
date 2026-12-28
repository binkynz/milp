//! Fixed-width dot products over common denominators.
//!
//! # Range
//!
//! Every factor is an `i128`, so a product has a magnitude of at most `2^254`. A [`Wide`] holds
//! magnitudes below `2^383`, which leaves room for more than `2^128` products: accumulating cannot
//! overflow for any form that fits in memory. Only folding the integer part into the common
//! denominator can, and [`Dot::ratio`] reports that as `None`. All steps use checked operations
//! anyway, so nothing rests on this estimate but speed.

use std::cmp::Ordering;

use milp_exact::Rational;
use milp_exact::integer::Integer;
use milp_exact::wide::Wide;

/// Coordinate of a point with a common denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coordinate {
    /// An integer, not multiplied by the common denominator.
    Integer(i128),
    /// Numerator over the common denominator.
    Fraction(i128),
}

/// Running sum `integer + fraction / denominator`.
///
/// Integer coordinates are kept apart so that they do not grow by the size of the denominator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Dot {
    integer: Wide,
    fraction: Wide,
}

impl Default for Dot {
    fn default() -> Dot {
        Dot {
            integer: Wide::ZERO,
            fraction: Wide::ZERO,
        }
    }
}

impl Dot {
    /// Adds a product.
    pub(super) fn add(&mut self, coefficient: i128, coordinate: Coordinate) -> Option<()> {
        let (sum, value) = match coordinate {
            Coordinate::Integer(value) => (&mut self.integer, value),
            Coordinate::Fraction(value) => (&mut self.fraction, value),
        };
        let product = match coefficient.checked_mul(value) {
            Some(product) => Wide::from_i128(product),
            None => Wide::from_i128(coefficient).checked_mul(&Wide::from_i128(value))?,
        };
        *sum = sum.checked_add(&product)?;
        Some(())
    }

    /// Divides the sum over `denominator` by `scale`; both must be positive.
    pub(super) fn ratio(&self, denominator: i128, scale: i128) -> Option<Ratio> {
        let denominator = Wide::from_i128(denominator);
        let numerator = self
            .integer
            .checked_mul(&denominator)?
            .checked_add(&self.fraction)?;
        Some(Ratio {
            numerator,
            denominator: denominator.checked_mul(&Wide::from_i128(scale))?,
        })
    }
}

/// Quotient with a positive denominator, not necessarily in lowest terms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Ratio {
    numerator: Wide,
    denominator: Wide,
}

impl Ratio {
    /// Compares with `limit`, or returns `None` when a part of `limit` does not fit in a word.
    pub(super) fn compare(&self, limit: &Rational) -> Option<Ordering> {
        let (numerator, denominator) = limit.to_i128_parts()?;
        let signs = sign(&self.numerator).cmp(&sign(&Wide::from_i128(numerator)));
        if signs.is_ne() {
            return Some(signs);
        }
        // Cross products of magnitudes are compared in double width.
        let magnitudes = Integer::cmp_products(
            &self.numerator,
            &Wide::from_i128(denominator),
            &Wide::from_i128(numerator),
            &self.denominator,
        );
        Some(if self.numerator.is_negative() {
            magnitudes.reverse()
        } else {
            magnitudes
        })
    }

    /// Reduces to lowest terms, or returns `None` when a part does not fit in a word.
    pub(super) fn to_rational(&self) -> Option<Rational> {
        let common = self.numerator.gcd(&self.denominator)?;
        let (numerator, _) = self.numerator.div_rem(&common)?;
        let (denominator, _) = self.denominator.div_rem(&common)?;
        Rational::new(numerator.to_i128()?, denominator.to_i128()?).ok()
    }
}

fn sign(value: &Wide) -> Ordering {
    value.cmp(&Wide::ZERO)
}
