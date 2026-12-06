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
    use crate::coefficient;

    const LIMIT: i64 = coefficient::Coefficient::LIMIT;

    #[test]
    fn zero_is_not_a_coefficient() {
        assert_eq!(
            coefficient::Coefficient::try_from(0),
            Err(coefficient::Error::ZeroCoefficient)
        );
    }

    #[test]
    fn the_magnitude_limit_is_inclusive_on_both_sides() {
        assert_eq!(
            coefficient::Coefficient::try_from(LIMIT).map(coefficient::Coefficient::get),
            Ok(LIMIT)
        );
        assert_eq!(
            coefficient::Coefficient::try_from(-LIMIT).map(coefficient::Coefficient::get),
            Ok(-LIMIT)
        );
        assert_eq!(
            coefficient::Coefficient::try_from(-LIMIT - 1),
            Err(coefficient::Error::CoefficientOutOfRange { value: -LIMIT - 1 })
        );
        assert_eq!(
            coefficient::Coefficient::try_from(i64::MAX),
            Err(coefficient::Error::CoefficientOutOfRange { value: i64::MAX })
        );
    }
}
