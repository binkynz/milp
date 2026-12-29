//! Signed non-`i64::MIN` exact integer coefficient newtype.
//!
//! Enforcing `value != i64::MIN` once at the construction boundary makes negation and magnitude
//! extraction infallible throughout modeling, scaling, and certification.

use std::fmt;
use std::ops::Neg;

use milp_core::domain::{Endpoint, Interval};

use super::error::Error;

/// Exact `i64` coefficient or finite bound endpoint guaranteed not to equal `i64::MIN`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Coeff(i64);

impl Coeff {
    /// Zero coefficient.
    pub const ZERO: Self = Self(0);

    /// Wraps `value` when `value != i64::MIN`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidModel`] when `value == i64::MIN`.
    pub const fn new(value: i64) -> Result<Self, Error> {
        if value == i64::MIN {
            Err(Error::InvalidModel("i64 value cannot be i64::MIN"))
        } else {
            Ok(Self(value))
        }
    }

    /// Wraps `value` when `value != i64::MIN`, returning `None` otherwise.
    #[must_use]
    pub(crate) const fn from_non_min(value: i64) -> Option<Self> {
        if value == i64::MIN {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Returns the underlying `i64` value (never `i64::MIN`).
    #[must_use]
    pub const fn get(self) -> i64 {
        self.0
    }

    /// Returns `true` when `self == 0`.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Returns the exact absolute value as a non-negative `i64`.
    #[must_use]
    pub const fn abs(self) -> i64 {
        self.0.abs()
    }

    /// Converts an `Interval<i64>` into `Interval<Coeff>` at a validation boundary.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] if either finite endpoint equals `i64::MIN`.
    pub fn from_interval(interval: Interval<i64>) -> Result<Interval<Self>, Error> {
        let lower = Self::from_endpoint(*interval.lower())?;
        let upper = Self::from_endpoint(*interval.upper())?;
        Interval::new(lower, upper).map_err(|_| Error::InvalidBound("inverted bounds"))
    }

    /// Converts an `Endpoint<i64>` into `Endpoint<Coeff>` at a validation boundary.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidBound`] if `endpoint` is `Endpoint::Finite(i64::MIN)`.
    pub const fn from_endpoint(endpoint: Endpoint<i64>) -> Result<Endpoint<Self>, Error> {
        match endpoint {
            Endpoint::Finite(i64::MIN) => Err(Error::InvalidBound(
                "finite bound endpoint cannot be i64::MIN",
            )),
            Endpoint::Finite(v) => Ok(Endpoint::Finite(Self(v))),
            Endpoint::Unbounded => Ok(Endpoint::Unbounded),
        }
    }
}

impl Neg for Coeff {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl TryFrom<i64> for Coeff {
    type Error = Error;

    fn try_from(value: i64) -> Result<Self, Error> {
        Self::new(value)
    }
}

impl From<Coeff> for i64 {
    fn from(value: Coeff) -> Self {
        value.0
    }
}

impl fmt::Display for Coeff {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}
