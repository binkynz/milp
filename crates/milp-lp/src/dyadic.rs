//! Exact dyadic multiplier decoding for simplex Farkas certificates.
//!
//! Converts compact `numerator * 2^-exponent` dyadic multipliers produced by `milp-simplex`
//! into normalized [`DyadicMultiplier`] values and exact [`number::Rational`] weights.

use num_traits::One as _;

use milp_exact::number;
use milp_simplex::{bound as simplex_bound, cert as simplex_cert, model as simplex_model};

/// Maximum supported absolute binary exponent for compact [`DyadicMultiplier`] normalization.
pub const MAX_EXPONENT: u16 = 1024;

/// Compact normalized non-zero dyadic multiplier `numerator * 2^-exponent`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DyadicMultiplier {
    /// Odd signed significand (`numerator != 0`).
    pub numerator: i64,
    /// Binary exponent such that value equals `numerator * 2^-exponent`.
    pub exponent: i16,
}

impl DyadicMultiplier {
    /// Normalizes raw `(numerator, exponent)` parts into a compact non-zero [`DyadicMultiplier`],
    /// returning `None` when `numerator == 0`, `|exponent| > MAX_EXPONENT`, or shift overflows.
    #[must_use]
    pub fn from_simplex_parts(numerator: i64, exponent: i16) -> Option<Self> {
        from_simplex_parts(numerator, exponent)
    }

    /// Converts a simplex [`simplex_bound::Multiplier`] into a normalized [`DyadicMultiplier`].
    #[must_use]
    pub fn from_simplex(mult: simplex_bound::Multiplier) -> Option<Self> {
        from_simplex_parts(mult.numerator(), mult.exponent())
    }

    /// Converts this dyadic multiplier into an exact [`number::Rational`].
    #[must_use]
    pub fn to_rational(self) -> number::Rational {
        dyadic_parts_to_rational(self.numerator, self.exponent)
    }
}

/// Normalizes `(numerator, exponent)` representing `numerator * 2^-exponent` into a compact
/// non-zero [`DyadicMultiplier`].
#[must_use]
pub fn from_simplex_parts(numerator: i64, exponent: i16) -> Option<DyadicMultiplier> {
    if numerator == 0 || exponent.unsigned_abs() > MAX_EXPONENT {
        return None;
    }
    let tz = numerator.trailing_zeros();
    let reduced = numerator >> tz;
    let exp_i32 = i32::from(exponent).checked_sub(i32::try_from(tz).ok()?)?;
    let reduced_exp = i16::try_from(exp_i32).ok()?;
    Some(DyadicMultiplier {
        numerator: reduced,
        exponent: reduced_exp,
    })
}

/// Converts raw dyadic parts `(numer, exp)` representing `numer * 2^-exp` to an exact
/// [`number::Rational`].
#[must_use]
pub fn dyadic_parts_to_rational(numer: i64, exp: i16) -> number::Rational {
    let shift = usize::from(exp.unsigned_abs());
    let big = if exp >= 0 {
        let den = num_bigint::BigInt::one() << shift;
        num_rational::BigRational::new(num_bigint::BigInt::from(numer), den)
    } else {
        let val = num_bigint::BigInt::from(numer) << shift;
        num_rational::BigRational::from_integer(val)
    };

    number::Rational::from_big(big)
}

/// Decodes a simplex [`simplex_cert::Farkas`] certificate into exact `(row_id, multiplier)` pairs
/// and its exact contradiction margin.
#[must_use]
pub(crate) fn multiplier_to_rational(
    farkas: &simplex_cert::Farkas,
) -> (
    Vec<(simplex_model::row::Id, number::Rational)>,
    number::Rational,
) {
    let pairs = farkas
        .multipliers()
        .iter()
        .map(|&(rid, m)| (rid, dyadic_parts_to_rational(m.numerator(), m.exponent())))
        .collect();
    let margin = number::Rational::from_value(farkas.margin());

    (pairs, margin)
}
