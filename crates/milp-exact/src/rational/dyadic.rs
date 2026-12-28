//! Conversions between [`Dyadic`] values, [`Rational`], and `f64`.
//!
//! Conversion from a finite float is exact; conversion to one rounds to nearest with ties to even
//! and is meant for reporting and steering only.

use num_bigint::BigInt;

use super::{Error, Rational};
use crate::dyadic::Dyadic;

impl From<Dyadic> for Rational {
    fn from(value: Dyadic) -> Self {
        Self::from_dyadic(BigInt::from(value.mantissa()), value.exponent())
    }
}

impl Rational {
    /// The value `mantissa * 2^exponent`, reduced by shifting alone.
    #[must_use]
    pub fn from_dyadic(mantissa: BigInt, exponent: i32) -> Self {
        let bits = u64::from(exponent.unsigned_abs());
        if exponent >= 0 {
            return Self::from(mantissa << bits);
        }
        let Some(zeros) = mantissa.trailing_zeros() else {
            return Self::ZERO;
        };
        let shared = zeros.min(bits);
        Self::from_reduced(mantissa >> shared, BigInt::from(1) << (bits - shared))
    }

    /// Returns `self * 2^exponent`.
    #[must_use]
    pub fn mul_pow2(&self, exponent: i32) -> Self {
        self * Self::from_dyadic(BigInt::from(1), exponent)
    }

    /// Converts a float to exactly the value it represents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFinite`] for an infinity or a NaN.
    pub fn from_f64_exact(value: f64) -> Result<Self, Error> {
        Dyadic::from_f64(value)
            .map(Self::from)
            .ok_or(Error::NotFinite)
    }
}
