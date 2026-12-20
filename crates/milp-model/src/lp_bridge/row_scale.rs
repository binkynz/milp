//! Exact binary-shift and denominator-clearing rational row integerization.
//!
//! Delegates rational denominator clearing and GCD/LCM reduction to [`milp_lp::scale`], scaling
//! rational cutting planes and reduced rows cleanly into checked `i64` coefficients and
//! conservative outward integer ranges within [`domain::COEFFICIENT_LIMIT`] and
//! [`domain::BOUND_LIMIT`].

use num_bigint::BigInt;
use num_rational::BigRational;
use thiserror::Error;

use milp_core::domain;
use milp_core::problem::column;
use milp_lp::scale as lp_scale;

use crate::policy;

/// Failures encountered when scaling a rational inequality into integer LP form.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ScaleError {
    /// Scaled row had no nonzero integer coefficients.
    #[error("scaled constraint contains no nonzero coefficients")]
    EmptyRow,
    /// Common integer multiplier exceeded `2^max_shift` or overflowed `i64`.
    #[error("rational row scaling exceeded binary shift ceiling {max_shift}")]
    MultiplierTooLarge {
        /// Configured shift ceiling.
        max_shift: u8,
    },
    /// At least one integerized coefficient exceeded `domain::COEFFICIENT_LIMIT`.
    #[error("integerized row coefficient exceeded domain coefficient limit")]
    CoefficientOverflow,
    /// Resulting endpoint violated `domain::Bounds` limits.
    #[error("integerized row bound exceeded domain limits")]
    RangeOverflow,
}

/// Exact integerized constraint ready to append to a simplex relaxation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledRow {
    /// Nonzero `(column, coefficient)` pairs within `domain::COEFFICIENT_LIMIT`.
    pub terms: Vec<(column::Id, i64)>,
    /// Conservative integer [`domain::Range`] preserving validity.
    pub range: domain::Range,
    /// Positive multiplier applied to clear denominators.
    pub multiplier: BigInt,
}

/// Scales rational linear terms and optional `(lower, upper)` bounds into exact
/// integer `i64` coefficients paired with an outward integer [`domain::Range`].
pub fn scale_rational_row(
    terms: &[(column::Id, BigRational)],
    lower: Option<&BigRational>,
    upper: Option<&BigRational>,
    max_shift: policy::ShiftCap,
) -> Result<ScaledRow, ScaleError> {
    let scaled = lp_scale::scale_rational_row_outward(terms, lower, upper, max_shift.get())
        .map_err(|err| match err {
            lp_scale::ScalingError::EmptyTerms => ScaleError::EmptyRow,
            lp_scale::ScalingError::MultiplierTooLarge { max_shift } => {
                ScaleError::MultiplierTooLarge { max_shift }
            }
            lp_scale::ScalingError::OutOfRange => ScaleError::CoefficientOverflow,
            lp_scale::ScalingError::CrossedRange | lp_scale::ScalingError::InfiniteConstraint => {
                ScaleError::RangeOverflow
            }
            _ => ScaleError::RangeOverflow,
        })?;

    Ok(ScaledRow {
        terms: scaled.terms,
        range: scaled.range,
        multiplier: scaled.multiplier,
    })
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_core::domain;
    use milp_core::problem::column;

    use crate::lp_bridge::row_scale;
    use crate::policy;

    #[test]
    fn rational_row_clears_denominators_and_reduces_by_gcd() {
        let x0 = column::Id::new(0);
        let x1 = column::Id::new(1);
        let q = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));

        // 1/2 x0 + 1/3 x1 <= 5/6  ==>  3 x0 + 2 x1 <= 5
        let scaled = row_scale::scale_rational_row(
            &[(x0, q(1, 2)), (x1, q(1, 3))],
            None,
            Some(&q(5, 6)),
            policy::ShiftCap::const_clamped(20),
        )
        .unwrap();

        assert_eq!(scaled.terms, vec![(x0, 3), (x1, 2)]);
        assert_eq!(scaled.range, domain::Range::AtMost(5));
    }

    #[test]
    fn shift_ceiling_rejects_excessive_denominators_cleanly() {
        let x0 = column::Id::new(0);
        let q = |n: i64, d: i64| BigRational::new(BigInt::from(n), BigInt::from(d));
        let err = row_scale::scale_rational_row(
            &[(x0, q(1, 1024))],
            None,
            Some(&q(1, 1)),
            policy::ShiftCap::const_clamped(5),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            row_scale::ScaleError::MultiplierTooLarge { max_shift: 5 }
        ));
    }
}
