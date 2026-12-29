//! Exact evaluation of many linear forms at one point.
//!
//! [`Evaluator`] brings the whole point to one common denominator if that fits in a word, so each
//! linear form becomes an integer [`Dot`]. Otherwise every form takes the common
//! denominator of its own coordinates. Points with dyadic or decimal coordinates have denominators
//! that divide each other, so they usually share one.
//!
//! The scaled path never decides on incomplete information: if any part leaves its fixed width, the
//! form is evaluated over [`Rational`].

use std::borrow::Cow;
use std::cmp::Ordering;

use milp_exact::Rational;
use milp_exact::integer::lcm_u128;

use super::model::Terms;
use crate::index::{IndexVec, Key};

/// Coordinates over a positive common denominator, in a table of type `T`.
struct Scaled<T> {
    denominator: i128,
    coordinates: T,
}

impl<T> Scaled<T> {
    /// Scales `values` into `Vec<Coordinate>`, or returns `None` when a part does not fit.
    fn scale_iter<'a>(
        values: impl Iterator<Item = &'a Rational> + Clone,
    ) -> Option<(i128, Vec<Coordinate>)> {
        let denominator = Scaled::<()>::common_denominator(values.clone())?;
        let coordinates = values
            .map(|value| {
                let (numerator, own) = value.to_i128_parts()?;
                if own == 1 {
                    return Some(Coordinate::Integer(numerator));
                }
                numerator
                    .checked_mul(denominator / own)
                    .map(Coordinate::Fraction)
            })
            .collect::<Option<Vec<_>>>()?;
        Some((denominator, coordinates))
    }
}

impl Scaled<Vec<Coordinate>> {
    fn from_values<'a>(values: impl Iterator<Item = &'a Rational> + Clone) -> Option<Self> {
        let (denominator, coordinates) = Scaled::<()>::scale_iter(values)?;
        Some(Scaled {
            denominator,
            coordinates,
        })
    }
}

impl<K: Key> Scaled<IndexVec<K, Coordinate>> {
    fn from_values<'a>(values: impl Iterator<Item = &'a Rational> + Clone) -> Option<Self> {
        let (denominator, coordinates) = Scaled::<()>::scale_iter(values)?;
        let coordinates = IndexVec::try_from_iter(coordinates).ok()?;
        Some(Scaled {
            denominator,
            coordinates,
        })
    }
}

/// Evaluates linear forms at a fixed point.
pub(super) struct Evaluator<'a, K> {
    point: &'a IndexVec<K, Rational>,
    /// The whole point over one denominator, if that fits.
    shared: Option<Scaled<IndexVec<K, Coordinate>>>,
}

impl<'a, K: Key> Evaluator<'a, K> {
    pub(super) fn new(point: &'a IndexVec<K, Rational>) -> Evaluator<'a, K> {
        Evaluator {
            point,
            shared: Scaled::<IndexVec<K, Coordinate>>::from_values(point.as_slice().iter()),
        }
    }

    /// Evaluates a linear form, or returns the first key that the point has no value for.
    pub(super) fn dot<'t>(&self, terms: &'t Terms<'t, K>) -> Result<Activity<'t>, K>
    where
        'a: 't,
    {
        let mut factors = Vec::with_capacity(terms.len());
        for (key, coefficient) in terms {
            let value = self.point.get(*key).ok_or(*key)?;
            factors.push((coefficient, value));
        }
        Ok(Activity {
            ratio: self.ratio(terms, &factors),
            factors,
        })
    }

    /// Evaluates in fixed width, or returns `None` when a part does not fit.
    fn ratio(
        &self,
        terms: &Terms<'_, K>,
        factors: &[(&Cow<'_, Rational>, &Rational)],
    ) -> Option<Ratio> {
        let scale = Scaled::<()>::common_denominator(
            factors.iter().map(|(coefficient, _)| &***coefficient),
        )?;
        let mut dot = Dot::default();
        let mut add = |coefficient: &Rational, coordinate| {
            let (numerator, own) = coefficient.to_i128_parts()?;
            dot.add(numerator.checked_mul(scale / own)?, coordinate)
        };
        let denominator = if let Some(shared) = &self.shared {
            for (key, coefficient) in terms {
                add(coefficient, *shared.coordinates.get(*key)?)?;
            }
            shared.denominator
        } else {
            let own =
                Scaled::<Vec<Coordinate>>::from_values(factors.iter().map(|(_, value)| *value))?;
            for ((coefficient, _), coordinate) in factors.iter().zip(own.coordinates) {
                add(coefficient, coordinate)?;
            }
            own.denominator
        };
        dot.ratio(denominator, scale)
    }
}

/// Exact value of a linear form.
pub(super) struct Activity<'t> {
    ratio: Option<Ratio>,
    factors: Vec<(&'t Cow<'t, Rational>, &'t Rational)>,
}

impl Activity<'_> {
    /// Compares the value with `limit`.
    pub(super) fn compare(&self, limit: &Rational) -> Ordering {
        self.ratio
            .as_ref()
            .and_then(|ratio| ratio.compare(limit))
            .unwrap_or_else(|| self.value().cmp(limit))
    }

    /// Returns the value in lowest terms.
    pub(super) fn value(&self) -> Rational {
        self.ratio
            .as_ref()
            .and_then(Ratio::to_rational)
            .unwrap_or_else(|| {
                let mut sum = Rational::ZERO;
                for (coefficient, value) in &self.factors {
                    sum += &***coefficient * *value;
                }
                sum
            })
    }
}

impl<T> Scaled<T> {
    /// Least common denominator, or `None` when it or one of the values does not fit in a word.
    fn common_denominator<'a>(values: impl Iterator<Item = &'a Rational>) -> Option<i128> {
        let mut common = 1_u128;
        for value in values {
            let (_, own) = value.to_i128_parts()?;
            common = lcm_u128(common, own.unsigned_abs())?;
        }
        i128::try_from(common).ok()
    }
}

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
        let signs = self
            .numerator
            .cmp(&Wide::ZERO)
            .cmp(&Wide::from_i128(numerator).cmp(&Wide::ZERO));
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
