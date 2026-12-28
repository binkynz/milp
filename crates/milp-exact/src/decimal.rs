//! Exact decimal numbers for reading and writing model data.
//!
//! A [`Decimal`] is `mantissa * 10^-scale` with an arbitrary-precision mantissa. Trailing zeros of
//! the mantissa always move into the scale, and zero is `0 * 10^0`, so equal values have equal
//! parts. Parsing, printing, arithmetic, and conversion to [`Rational`] are lossless.
//!
//! The scale stays within [`Decimal::MAX_SCALE`] in both directions. That covers every finite `f64`
//! written out in full, and it bounds the memory a short literal such as `1e999999999` can demand.
//! An operation whose result leaves the range reports it instead of rounding.

use std::cmp::Ordering;
use std::fmt;
use std::ops::Neg;
use std::str::FromStr;

use num_bigint::BigInt;
use num_integer::Integer as _;

use crate::rational::Rational;

/// The exact value `mantissa * 10^-scale`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Decimal {
    mantissa: BigInt,
    scale: i32,
}

/// Reasons a [`Decimal`] cannot be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Text was not a decimal number.
    InvalidLiteral,
    /// The normalized scale exceeded [`Decimal::MAX_SCALE`] in magnitude.
    ScaleOutOfRange,
    /// The reduced denominator has a prime factor other than `2` or `5`.
    NonTerminating,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidLiteral => "invalid decimal literal",
            Self::ScaleOutOfRange => "the decimal exponent is out of range",
            Self::NonTerminating => "the rational has a non-terminating decimal expansion",
        })
    }
}

impl std::error::Error for Error {}

impl Decimal {
    /// Largest magnitude of a scale.
    pub const MAX_SCALE: i32 = 10_000;
    /// Additive identity.
    pub const ZERO: Self = Self {
        mantissa: BigInt::ZERO,
        scale: 0,
    };

    /// Normalizes `mantissa * 10^-scale`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ScaleOutOfRange`] when the normalized scale is out of range.
    pub fn new(mantissa: BigInt, scale: i32) -> Result<Self, Error> {
        Self::normalize(mantissa, i64::from(scale)).ok_or(Error::ScaleOutOfRange)
    }

    /// The mantissa, which carries the sign and has no trailing decimal zero.
    #[must_use]
    pub const fn mantissa(&self) -> &BigInt {
        &self.mantissa
    }

    /// Digits after the decimal point, or minus the number of zeros that end an integer.
    #[must_use]
    pub const fn scale(&self) -> i32 {
        self.scale
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.mantissa == BigInt::ZERO
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.mantissa < BigInt::ZERO
    }

    /// Converts a [`Rational`] to a terminating [`Decimal`], which exists iff the reduced
    /// denominator factors as `2^a * 5^b` within [`Decimal::MAX_SCALE`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NonTerminating`] when the denominator has a prime factor other than
    /// `2` or `5`, or [`Error::ScaleOutOfRange`] when the resulting scale exceeds
    /// [`Decimal::MAX_SCALE`].
    pub fn try_from_rational(value: &Rational) -> Result<Self, Error> {
        let denominator = value.denominator();
        let twos = denominator.trailing_zeros().ok_or(Error::NonTerminating)?;
        let twos = i32::try_from(twos).map_err(|_| Error::ScaleOutOfRange)?;
        if twos > Self::MAX_SCALE {
            return Err(Error::ScaleOutOfRange);
        }
        let mut rest = denominator.as_ref() >> twos;
        let five = BigInt::from(5_u32);
        let one = BigInt::from(1_u32);
        let zero = BigInt::ZERO;
        let mut fives = 0_i32;
        while &rest % &five == zero {
            if fives == Self::MAX_SCALE {
                return Err(Error::ScaleOutOfRange);
            }
            rest /= &five;
            fives += 1;
        }
        if rest != one {
            return Err(Error::NonTerminating);
        }
        let scale = twos.max(fives);
        let power = Self::new(one, -scale)?;
        let mantissa = value * &power.to_rational();
        Self::new(mantissa.numerator().into_owned(), scale)
    }

    /// Returns `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            mantissa: BigInt::from(self.mantissa.magnitude().clone()),
            scale: self.scale,
        }
    }

    /// Returns `self + other`, or `None` when the scale of the result is out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        let (left, right, scale) = self.align(other);
        Self::normalize(left + right, i64::from(scale))
    }

    /// Returns `self - other`, or `None` when the scale of the result is out of range.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        let (left, right, scale) = self.align(other);
        Self::normalize(left - right, i64::from(scale))
    }

    /// Returns `self * other`, or `None` when the scale of the result is out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        let scale = i64::from(self.scale) + i64::from(other.scale);
        Self::normalize(&self.mantissa * &other.mantissa, scale)
    }

    /// Converts without loss.
    #[must_use]
    pub fn to_rational(&self) -> Rational {
        let power = power_of_ten(self.scale.unsigned_abs());
        if self.scale > 0 {
            Rational::reduce(self.mantissa.clone(), power)
        } else {
            Rational::from(&self.mantissa * power)
        }
    }

    /// Moves trailing decimal zeros into the scale, or returns `None` when it is out of range.
    fn normalize(mut mantissa: BigInt, mut scale: i64) -> Option<Self> {
        // A multiple of `10^k` is a multiple of `2^k`, which bounds the divisions worth trying.
        let Some(limit) = mantissa.trailing_zeros() else {
            return Some(Self::ZERO);
        };
        let ten = BigInt::from(10);
        for _ in 0..limit {
            let (quotient, digit) = mantissa.div_rem(&ten);
            if digit != BigInt::ZERO {
                break;
            }
            mantissa = quotient;
            scale = scale.checked_sub(1)?;
        }
        let scale = i32::try_from(scale).ok()?;
        (-Self::MAX_SCALE..=Self::MAX_SCALE)
            .contains(&scale)
            .then_some(Self { mantissa, scale })
    }

    /// Both mantissas at the larger of the two scales, and that scale.
    fn align(&self, other: &Self) -> (BigInt, BigInt, i32) {
        let scale = self.scale.max(other.scale);
        let widen = |value: &Self| &value.mantissa * power_of_ten(scale.abs_diff(value.scale));
        (widen(self), widen(other), scale)
    }
}

impl From<i64> for Decimal {
    fn from(value: i64) -> Self {
        let (mut mantissa, mut scale) = (value, 0);
        // At most 18 zeros end a nonzero `i64`, so the scale stays in range.
        while mantissa != 0 && mantissa % 10 == 0 {
            mantissa /= 10;
            scale -= 1;
        }
        Self {
            mantissa: BigInt::from(mantissa),
            scale,
        }
    }
}

impl From<i128> for Decimal {
    fn from(value: i128) -> Self {
        let (mut mantissa, mut scale) = (value, 0);
        // At most 38 zeros end a nonzero `i128`, so the scale stays in range.
        while mantissa != 0 && mantissa % 10 == 0 {
            mantissa /= 10;
            scale -= 1;
        }
        Self {
            mantissa: BigInt::from(mantissa),
            scale,
        }
    }
}

impl TryFrom<&Rational> for Decimal {
    type Error = Error;

    fn try_from(value: &Rational) -> Result<Self, Self::Error> {
        Self::try_from_rational(value)
    }
}

impl TryFrom<Rational> for Decimal {
    type Error = Error;

    fn try_from(value: Rational) -> Result<Self, Self::Error> {
        Self::try_from_rational(&value)
    }
}

impl Neg for &Decimal {
    type Output = Decimal;

    fn neg(self) -> Decimal {
        Decimal {
            mantissa: -&self.mantissa,
            scale: self.scale,
        }
    }
}

impl Neg for Decimal {
    type Output = Self;

    fn neg(self) -> Self {
        Self {
            mantissa: -self.mantissa,
            scale: self.scale,
        }
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.mantissa
            .sign()
            .cmp(&other.mantissa.sign())
            .then_with(|| {
                let (left, right, _) = self.align(other);
                left.cmp(&right)
            })
    }
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Decimal {
    /// Writes every digit, without an exponent.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut digits = self.mantissa.magnitude().to_string();
        let places = usize::try_from(self.scale.unsigned_abs()).map_err(|_| fmt::Error)?;
        if self.scale > 0 {
            // At least one digit stands before the point.
            let missing = (places + 1).saturating_sub(digits.len());
            digits.insert_str(0, &"0".repeat(missing));
            digits.insert(digits.len() - places, '.');
        } else {
            digits.push_str(&"0".repeat(places));
        }
        formatter.pad_integral(!self.is_negative(), "", &digits)
    }
}

impl FromStr for Decimal {
    type Err = Error;

    /// Parses `[sign] digits [. digits] [exponent]`, with a digit on at least one side of the point.
    ///
    /// The exponent is an optionally signed integer after `e`, `E`, `d`, or `D`.
    fn from_str(text: &str) -> Result<Self, Error> {
        let (number, exponent) = match text.split_once(['e', 'E', 'd', 'D']) {
            Some((number, exponent)) => (number, Some(exponent)),
            None => (text, None),
        };
        let unsigned = number.strip_prefix(['+', '-']).unwrap_or(number);
        let (whole, fraction) = unsigned.split_once('.').unwrap_or((unsigned, ""));
        let digits = [whole, fraction].concat();
        let exponent_digits = exponent.map(|text| text.strip_prefix(['+', '-']).unwrap_or(text));
        if !is_digits(&digits) || !exponent_digits.is_none_or(is_digits) {
            return Err(Error::InvalidLiteral);
        }

        // Dropping zeros as text is linear, unlike dividing them out of the mantissa.
        let significant = digits.trim_end_matches('0');
        let magnitude = significant.trim_start_matches('0');
        if magnitude.is_empty() {
            return Ok(Self::ZERO);
        }
        let magnitude: BigInt = magnitude.parse().map_err(|_| Error::InvalidLiteral)?;
        let mantissa = if number.starts_with('-') {
            -magnitude
        } else {
            magnitude
        };
        // Only an exponent past `i64` fails to parse here, and no text is long enough to offset it.
        let exponent = exponent.map_or(Ok(0), str::parse::<i64>);
        let count = |text: &str| i64::try_from(text.len()).ok();
        let scale = exponent.ok().and_then(|exponent| {
            let dropped = count(&digits)?.checked_sub(count(significant)?)?;
            count(fraction)?.checked_sub(dropped)?.checked_sub(exponent)
        });
        scale
            .and_then(|scale| Self::normalize(mantissa, scale))
            .ok_or(Error::ScaleOutOfRange)
    }
}

/// Whether the text is one or more ASCII digits.
fn is_digits(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit())
}

/// Returns `10^exponent`.
fn power_of_ten(exponent: u32) -> BigInt {
    BigInt::from(10).pow(exponent)
}

#[cfg(test)]
mod tests;
