//! Validated non-zero integer coefficients for rows and objectives.

use milp_core::domain;

/// A matrix or objective coefficient admitted by a [`crate::model::Model`].
///
/// Guarantees a non-zero `i64` whose magnitude does not exceed [`Coefficient::LIMIT`].
pub type Coefficient = domain::Coefficient;

/// Errors returned when constructing a [`Coefficient`] from an `i64`.
pub type Error = domain::DomainError;

#[cfg(test)]
mod tests {
    use crate::coefficient::{Coefficient, Error};

    const LIMIT: i64 = Coefficient::LIMIT;

    #[test]
    fn zero_is_not_a_coefficient() {
        assert_eq!(Coefficient::try_from(0), Err(Error::ZeroCoefficient));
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
            Err(Error::CoefficientOutOfRange { value: -LIMIT - 1 })
        );
        assert_eq!(
            Coefficient::try_from(i64::MAX),
            Err(Error::CoefficientOutOfRange { value: i64::MAX })
        );
    }
}
