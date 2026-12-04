//! Validated non-zero integer coefficients for rows and objectives.

/// A matrix or objective coefficient admitted by a [`crate::model::Model`].
///
/// Guarantees a non-zero `i64` whose magnitude does not exceed [`Coefficient::LIMIT`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Coefficient(i64);

impl Coefficient {
    /// Maximum allowed absolute value (`2^46`) for a matrix or objective coefficient.
    pub const LIMIT: i64 = 1 << 46;

    /// Returns the underlying non-zero `i64` value.
    pub fn get(self) -> i64 {
        self.0
    }
}

impl TryFrom<i64> for Coefficient {
    type Error = Error;

    fn try_from(value: i64) -> Result<Coefficient, Error> {
        if value == 0 {
            return Err(Error::Zero);
        }
        if value.unsigned_abs() > Coefficient::LIMIT.unsigned_abs() {
            return Err(Error::OutOfRange { value });
        }

        Ok(Coefficient(value))
    }
}

/// Errors returned when constructing a [`Coefficient`] from an `i64`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The supplied value was zero.
    #[error("a coefficient cannot be zero")]
    Zero,
    /// The supplied value exceeded [`Coefficient::LIMIT`] in magnitude.
    #[error("coefficient {value} is beyond the model's magnitude limit")]
    OutOfRange {
        /// The rejected value.
        value: i64,
    },
}

#[cfg(test)]
mod tests {
    use crate::coefficient::{Coefficient, Error};

    const LIMIT: i64 = Coefficient::LIMIT;

    #[test]
    fn zero_is_not_a_coefficient() {
        assert_eq!(Coefficient::try_from(0), Err(Error::Zero));
    }

    #[test]
    fn the_magnitude_limit_is_inclusive_on_both_sides() {
        assert_eq!(
            Coefficient::try_from(LIMIT).map(Coefficient::get),
            Ok(LIMIT)
        );
        assert_eq!(
            Coefficient::try_from(-LIMIT).map(Coefficient::get),
            Ok(-LIMIT)
        );
        assert_eq!(
            Coefficient::try_from(-LIMIT - 1),
            Err(Error::OutOfRange { value: -LIMIT - 1 })
        );
        assert_eq!(
            Coefficient::try_from(i64::MAX),
            Err(Error::OutOfRange { value: i64::MAX })
        );
    }
}
