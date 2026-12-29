//! Signed non-`i64::MIN` exact integer coefficient newtype.
//!
//! Enforcing `value != i64::MIN` once at the construction boundary makes negation and magnitude
//! extraction infallible throughout modeling, propagation, scaling, and certification.

use std::fmt;
use std::ops::Neg;

use super::{Endpoint, Interval, Sign};

/// Error returned when an `i64` model coefficient or finite bound endpoint equals `i64::MIN`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("i64 value cannot be i64::MIN")]
pub struct MinIntError;

/// Exact `i64` coefficient or finite bound endpoint guaranteed not to equal `i64::MIN`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct Coeff(i64);

impl Coeff {
    /// Zero coefficient (`0`).
    pub const ZERO: Self = Self(0);

    /// Unit coefficient (`1`).
    pub const ONE: Self = Self(1);

    /// Wraps `value` when `value != i64::MIN`.
    ///
    /// # Errors
    ///
    /// Returns [`MinIntError`] when `value == i64::MIN`.
    pub const fn new(value: i64) -> Result<Self, MinIntError> {
        if value == i64::MIN {
            Err(MinIntError)
        } else {
            Ok(Self(value))
        }
    }

    /// Wraps `value` when `value != i64::MIN`, returning `None` otherwise.
    #[must_use]
    pub const fn from_non_min(value: i64) -> Option<Self> {
        if value == i64::MIN {
            None
        } else {
            Some(Self(value))
        }
    }

    /// Narrows an exact `i128` into a non-`i64::MIN` [`Coeff`].
    #[must_use]
    pub fn from_i128(value: i128) -> Option<Self> {
        crate::util::narrow_model_i64(value).map(Self)
    }

    /// Converts a [`milp_exact::wide::Wide`] integer into a non-`i64::MIN` [`Coeff`].
    #[must_use]
    pub fn from_wide(value: milp_exact::wide::Wide) -> Option<Self> {
        value.to_i64().and_then(Self::from_non_min)
    }

    /// Widens this coefficient into a [`milp_exact::wide::Wide`] integer.
    #[must_use]
    pub fn to_wide(self) -> milp_exact::wide::Wide {
        milp_exact::wide::Wide::from_i64(self.0)
    }

    /// Exact integer quotient `num / den` as [`Coeff`] only when remainder is zero and result fits.
    #[must_use]
    pub fn div_exact_wide(num: milp_exact::wide::Wide, den: Self) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        let (q, r) = num.div_rem(&den.to_wide())?;
        if r != milp_exact::wide::Wide::ZERO {
            return None;
        }
        Self::from_wide(q)
    }

    /// Exact integer quotient `num / den` in `i128` as [`Coeff`] when remainder is zero and fits.
    #[must_use]
    pub fn div_exact_i128(num: i128, den: Self) -> Option<Self> {
        let d = i128::from(den.get());
        if d == 0 || num % d != 0 {
            return None;
        }
        let q = i64::try_from(num / d).ok()?;
        Self::from_non_min(q)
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
    /// Returns [`MinIntError`] if either finite endpoint equals `i64::MIN`.
    pub fn from_interval(interval: Interval<i64>) -> Result<Interval<Self>, MinIntError> {
        let lower = Self::from_endpoint(*interval.lower())?;
        let upper = Self::from_endpoint(*interval.upper())?;
        Interval::new(lower, upper).map_err(|_| MinIntError)
    }

    /// Converts an `Endpoint<i64>` into `Endpoint<Coeff>` at a validation boundary.
    ///
    /// # Errors
    ///
    /// Returns [`MinIntError`] if `endpoint` is `Endpoint::Finite(i64::MIN)`.
    pub const fn from_endpoint(endpoint: Endpoint<i64>) -> Result<Endpoint<Self>, MinIntError> {
        match endpoint {
            Endpoint::Finite(i64::MIN) => Err(MinIntError),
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
    type Error = MinIntError;

    fn try_from(value: i64) -> Result<Self, Self::Error> {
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

/// Validated non-zero, non-`i64::MIN` exact integer coefficient.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct NonZeroCoeff(Coeff);

impl NonZeroCoeff {
    /// Wraps `coeff` when it is non-zero.
    #[must_use]
    pub const fn new(coeff: Coeff) -> Option<Self> {
        if coeff.is_zero() {
            None
        } else {
            Some(Self(coeff))
        }
    }

    /// Wraps `value` when `value != 0` and `value != i64::MIN`.
    #[must_use]
    pub const fn from_i64(value: i64) -> Option<Self> {
        match Coeff::from_non_min(value) {
            Some(coeff) => Self::new(coeff),
            None => None,
        }
    }

    /// Returns the underlying non-zero `i64` value (never `0` or `i64::MIN`).
    #[must_use]
    pub const fn get(self) -> i64 {
        self.0.get()
    }

    /// Returns the underlying [`Coeff`].
    #[must_use]
    pub const fn coeff(self) -> Coeff {
        self.0
    }

    /// Returns the sign of this non-zero coefficient.
    #[must_use]
    pub const fn sign(self) -> Sign {
        Sign::from_bool(self.0.get() > 0)
    }
}

impl Neg for NonZeroCoeff {
    type Output = Self;

    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl From<NonZeroCoeff> for Coeff {
    fn from(value: NonZeroCoeff) -> Self {
        value.0
    }
}

impl From<NonZeroCoeff> for i64 {
    fn from(value: NonZeroCoeff) -> Self {
        value.get()
    }
}

impl fmt::Display for NonZeroCoeff {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, formatter)
    }
}
