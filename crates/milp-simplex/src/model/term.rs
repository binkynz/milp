//! Canonical, duplicate-free linear expressions and validated integer coefficients.

use std::collections::BTreeSet;

use milp_core::domain;

use crate::model::column;

/// A matrix or objective coefficient admitted by a [`crate::model::Model`].
///
/// Guarantees a non-zero `i64` whose magnitude does not exceed [`Coefficient::LIMIT`].
pub type Coefficient = domain::Coefficient;

/// Errors returned when constructing a [`Coefficient`] from an `i64`.
pub type CoefficientError = domain::DomainError;

/// A validated list of `(column, coefficient)` terms for a row or objective.
///
/// Guarantees every coefficient is non-zero and within [`Coefficient::LIMIT`], every column
/// appears at most once, and terms are stored in ascending [`column::Id`] order.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Terms {
    entries: Vec<(column::Id, Coefficient)>,
}

impl Terms {
    /// Builds a canonical term list from validated `(column, coefficient)` pairs.
    ///
    /// Fails with [`Error::Duplicate`] if any column appears more than once (reporting the first
    /// repeated column in input order).
    pub fn new(terms: impl IntoIterator<Item = (column::Id, Coefficient)>) -> Result<Terms, Error> {
        let mut entries: Vec<(column::Id, Coefficient)> = terms.into_iter().collect();
        if entries.is_sorted_by(|(left, _), (right, _)| left < right) {
            return Ok(Terms { entries });
        }
        // A repeated column is reported as inserting the terms one by one first meets it.
        let given = entries.clone();
        entries.sort_by_key(|(column, _)| *column);
        let repeated = entries.windows(2).find_map(|pair| match pair {
            [(left, _), (right, _)] if left == right => Some(*left),
            _ => None,
        });
        if let Some(repeated) = repeated {
            return Err(Error::Duplicate {
                column: Terms::duplicate(&given).unwrap_or(repeated),
            });
        }

        Ok(Terms { entries })
    }

    // The first term's column, in the order given, that an earlier term already has.
    fn duplicate(given: &[(column::Id, Coefficient)]) -> Option<column::Id> {
        let mut seen: BTreeSet<column::Id> = BTreeSet::new();

        given
            .iter()
            .find(|(column, _)| !seen.insert(*column))
            .map(|(column, _)| *column)
    }

    /// Builds a canonical term list from raw `(column, i64)` pairs.
    ///
    /// Fails with [`Error::Coefficient`] if any value is zero or exceeds [`Coefficient::LIMIT`],
    /// or [`Error::Duplicate`] if any column appears more than once.
    pub fn from_values(terms: impl IntoIterator<Item = (column::Id, i64)>) -> Result<Terms, Error> {
        terms
            .into_iter()
            .map(|(column, value)| {
                Coefficient::try_from(value)
                    .map(|coefficient| (column, coefficient))
                    .map_err(|error| Error::Coefficient { column, error })
            })
            .collect::<Result<Vec<_>, Error>>()
            .and_then(Terms::new)
    }

    /// Iterates over the terms in ascending [`column::Id`] order.
    pub fn iter(&self) -> impl Iterator<Item = (column::Id, Coefficient)> + '_ {
        self.entries.iter().copied()
    }

    /// Returns the number of non-zero terms.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the expression has no non-zero terms.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Errors returned when constructing [`Terms`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A column appeared more than once in the input terms.
    #[error("{column} appears twice in one row or objective")]
    Duplicate {
        /// The first duplicated column in input order.
        column: column::Id,
    },
    /// A raw coefficient value was invalid for the given column.
    #[error("{column}: {error}")]
    Coefficient {
        /// The column whose coefficient was rejected.
        column: column::Id,
        /// Why the coefficient was rejected.
        error: CoefficientError,
    },
}

#[cfg(test)]
mod tests {
    use crate::model::{builder, fixture, term};

    const LIMIT: i64 = term::Coefficient::LIMIT;

    #[test]
    fn zero_is_not_a_coefficient() {
        assert_eq!(
            term::Coefficient::try_from(0),
            Err(term::CoefficientError::ZeroCoefficient)
        );
    }

    #[test]
    fn the_magnitude_limit_is_inclusive_on_both_sides() {
        assert_eq!(
            term::Coefficient::try_from(LIMIT).map(term::Coefficient::get),
            Ok(LIMIT)
        );
        assert_eq!(
            term::Coefficient::try_from(-LIMIT).map(term::Coefficient::get),
            Ok(-LIMIT)
        );
        assert_eq!(
            term::Coefficient::try_from(-LIMIT - 1),
            Err(term::CoefficientError::CoefficientOutOfRange { value: -LIMIT - 1 })
        );
        assert_eq!(
            term::Coefficient::try_from(i64::MAX),
            Err(term::CoefficientError::CoefficientOutOfRange { value: i64::MAX })
        );
    }

    #[test]
    fn duplicate_term() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();
        let one = term::Coefficient::try_from(1).unwrap();
        let two = term::Coefficient::try_from(2).unwrap();

        assert_eq!(
            term::Terms::new([(x, one), (y, one), (x, two)]),
            Err(term::Error::Duplicate { column: x })
        );
        assert_eq!(
            term::Terms::new([(y, one), (y, one)]),
            Err(term::Error::Duplicate { column: y })
        );
    }

    #[test]
    fn terms_come_out_in_column_order() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();
        let one = term::Coefficient::try_from(1).unwrap();
        let two = term::Coefficient::try_from(-2).unwrap();

        let terms = term::Terms::new([(y, two), (x, one)]).unwrap();

        assert_eq!(terms.iter().collect::<Vec<_>>(), vec![(x, one), (y, two)]);
        assert_eq!(terms.len(), 2);
        assert!(term::Terms::default().is_empty());
    }

    #[test]
    fn a_raw_value_that_is_not_a_coefficient_names_its_column() {
        let mut builder = builder::Builder::new();
        let x = builder.column(fixture::bounds(0, 1)).unwrap();
        let y = builder.column(fixture::bounds(0, 1)).unwrap();

        assert_eq!(
            term::Terms::from_values([(x, 1), (y, 0)]),
            Err(term::Error::Coefficient {
                column: y,
                error: term::CoefficientError::ZeroCoefficient,
            })
        );
        assert_eq!(
            term::Terms::from_values([(y, i64::MAX)]),
            Err(term::Error::Coefficient {
                column: y,
                error: term::CoefficientError::CoefficientOutOfRange { value: i64::MAX },
            })
        );
        assert_eq!(
            term::Terms::from_values([(x, 2), (x, 3)]),
            Err(term::Error::Duplicate { column: x })
        );
    }
}
