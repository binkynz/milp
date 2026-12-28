//! Exact evaluation of many linear forms at one point.
//!
//! [`Evaluator`] brings the whole point to one common denominator if that fits in a word, so each
//! linear form becomes an integer [`Dot`]. Otherwise every form takes the common
//! denominator of its own coordinates. Points with dyadic or decimal coordinates have denominators
//! that divide each other, so they usually share one.
//!
//! The scaled path never decides on incomplete information: if any part leaves its fixed width, the
//! form is evaluated over [`Rational`].

mod dot;

use std::borrow::Cow;
use std::cmp::Ordering;

use milp_exact::Rational;
use milp_exact::integer::lcm_u128;

use self::dot::{Coordinate, Dot, Ratio};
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
