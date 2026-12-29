//! Re-export of [`milp_core::domain::Coeff`] plus `milp-simplex` error-mapping helpers.

pub use milp_core::domain::Coeff;
use milp_core::domain::{Endpoint, Interval};

use super::error::{BoundError, Error, ModelError};

/// Validates `value != i64::MIN`, mapping failures to [`Error::InvalidModel`].
#[expect(
    clippy::redundant_pub_crate,
    reason = "private module cannot use pub under unreachable_pub"
)]
pub(crate) fn parse_coeff(value: i64) -> Result<Coeff, Error> {
    Coeff::new(value).map_err(|_| Error::InvalidModel(ModelError::MinIntCoeff))
}

/// Validates a finite `Endpoint<i64>` does not equal `i64::MIN`, mapping failures to
/// [`Error::InvalidBound`].
#[expect(
    clippy::redundant_pub_crate,
    reason = "private module cannot use pub under unreachable_pub"
)]
pub(crate) fn parse_endpoint(endpoint: Endpoint<i64>) -> Result<Endpoint<Coeff>, Error> {
    Coeff::from_endpoint(endpoint).map_err(|_| Error::InvalidBound(BoundError::MinIntEndpoint))
}

/// Validates an `Interval<i64>` has no `i64::MIN` endpoint, mapping failures to
/// [`Error::InvalidBound`].
#[expect(
    clippy::redundant_pub_crate,
    reason = "private module cannot use pub under unreachable_pub"
)]
pub(crate) fn parse_interval(interval: Interval<i64>) -> Result<Interval<Coeff>, Error> {
    Coeff::from_interval(interval).map_err(|_| Error::InvalidBound(BoundError::MinIntEndpoint))
}
