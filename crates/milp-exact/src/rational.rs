//! The canonical exact rational number.
//!
//! [`Rational`] is always in lowest terms with a positive denominator, and zero is `0 / 1`. Values
//! whose parts both fit in `i128` are stored inline and anything larger is boxed, so each value has
//! exactly one representation and equality and hashing are structural. Results move between the two
//! forms as needed: arithmetic never overflows, rounds, or wraps.
//!
//! Operators are total except for division, which returns a [`Result`] because the divisor may be
//! zero. [`Dyadic`] and the methods next to it handle powers of two and binary floats.

pub(crate) mod gcd;
mod ops;
pub(crate) mod strict;

use std::borrow::Cow;
use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};
use std::str::FromStr;

use num_bigint::BigInt;

use self::gcd::{gcd, lcm};
use crate::decimal::Decimal;
use crate::integer::{Fraction, gcd_u128, lcm_u128};
use crate::value::Value;
use crate::vast::Vast;
use crate::wide::Wide;

/// An exact rational number of any size.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    repr: Repr,
}

/// Storage for a reduced fraction; `Big` is used only when a part does not fit in `i128`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Repr {
    Small(Fraction<i128>),
    Big(Box<Fraction<BigInt>>),
}

/// Reasons a [`Rational`] cannot be produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// A fraction was given a zero denominator.
    ZeroDenominator,
    /// The divisor of a quotient was zero.
    DivisionByZero,
    /// A float was infinite or not a number.
    NotFinite,
    /// Text was not an integer or a fraction of two integers.
    InvalidLiteral,
    /// A value expected to be strictly positive was zero or negative.
    NonPositive,
    /// A value did not fit in the target fixed-width representation.
    OutOfRange,
    /// A value expected to be an integer had a denominator greater than one.
    NotInteger,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::ZeroDenominator => "the denominator is zero",
            Self::DivisionByZero => "division by zero",
            Self::NotFinite => "the float is not finite",
            Self::InvalidLiteral => "invalid rational literal",
            Self::NonPositive => "the value must be strictly positive",
            Self::OutOfRange => "the value is out of range for the target type",
            Self::NotInteger => "the value is not an integer",
        })
    }
}

impl std::error::Error for Error {}

impl Rational {
    /// Additive identity.
    pub const ZERO: Self = Self::small(Fraction::from_reduced(0, 1));
    /// Multiplicative identity.
    pub const ONE: Self = Self::small(Fraction::from_reduced(1, 1));

    /// Reduces `numerator / denominator`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ZeroDenominator`] when `denominator` is zero.
    pub fn new(numerator: i128, denominator: i128) -> Result<Self, Error> {
        if denominator == 1 {
            return Ok(Self::from(numerator));
        }
        Fraction::new(numerator, denominator).map_or_else(
            || Self::from_bigints(BigInt::from(numerator), BigInt::from(denominator)),
            |ratio| Ok(Self::small(ratio)),
        )
    }

    /// Reduces `numerator / denominator`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ZeroDenominator`] when `denominator` is zero.
    pub fn from_bigints(numerator: BigInt, denominator: BigInt) -> Result<Self, Error> {
        if denominator == BigInt::ZERO {
            return Err(Error::ZeroDenominator);
        }
        Ok(Self::reduce(numerator, denominator))
    }

    /// Reduces a fraction whose denominator is known to be nonzero.
    pub(crate) fn reduce(numerator: BigInt, denominator: BigInt) -> Self {
        if let (Ok(numerator), Ok(denominator)) =
            (i128::try_from(&numerator), i128::try_from(&denominator))
            && let Some(ratio) = Fraction::new(numerator, denominator)
        {
            return Self::small(ratio);
        }
        let common = gcd(&numerator, &denominator);
        let numerator = divide(numerator, &common);
        let denominator = divide(denominator, &common);
        if denominator < BigInt::ZERO {
            Self::from_reduced(-numerator, -denominator)
        } else {
            Self::from_reduced(numerator, denominator)
        }
    }

    /// Stores parts already in lowest terms with a positive denominator.
    pub(super) fn from_reduced(numerator: BigInt, denominator: BigInt) -> Self {
        match (i128::try_from(&numerator), i128::try_from(&denominator)) {
            (Ok(numerator), Ok(denominator)) => {
                Self::small(Fraction::from_reduced(numerator, denominator))
            }
            _ => Self {
                repr: Repr::Big(Box::new(Fraction::from_reduced(numerator, denominator))),
            },
        }
    }

    /// Stores a fraction inline.
    pub(super) const fn small(ratio: Fraction<i128>) -> Self {
        Self {
            repr: Repr::Small(ratio),
        }
    }

    /// Returns `(numerator, denominator)` when this rational fits in the small `i128` tier.
    pub(crate) const fn small_ratio(&self) -> Option<(i128, i128)> {
        match &self.repr {
            Repr::Small(ratio) => Some((*ratio.numerator(), *ratio.denominator())),
            Repr::Big(_) => None,
        }
    }

    /// The reduced fraction in arbitrary precision, borrowed when it is already stored that way.
    pub(crate) fn to_big(&self) -> Cow<'_, Fraction<BigInt>> {
        match &self.repr {
            Repr::Small(ratio) => Cow::Owned(Fraction::from_reduced(
                BigInt::from(*ratio.numerator()),
                BigInt::from(*ratio.denominator()),
            )),
            Repr::Big(ratio) => Cow::Borrowed(ratio),
        }
    }

    /// The reduced numerator, which carries the sign.
    #[must_use]
    pub fn numerator(&self) -> Cow<'_, BigInt> {
        match &self.repr {
            Repr::Small(ratio) => Cow::Owned(BigInt::from(*ratio.numerator())),
            Repr::Big(ratio) => Cow::Borrowed(ratio.numerator()),
        }
    }

    /// The reduced, positive denominator.
    #[must_use]
    pub fn denominator(&self) -> Cow<'_, BigInt> {
        match &self.repr {
            Repr::Small(ratio) => Cow::Owned(BigInt::from(*ratio.denominator())),
            Repr::Big(ratio) => Cow::Borrowed(ratio.denominator()),
        }
    }

    /// The reduced numerator and denominator, or `None` when either is outside `i128`.
    #[must_use]
    pub fn to_i128_parts(&self) -> Option<(i128, i128)> {
        match &self.repr {
            Repr::Small(ratio) => Some((*ratio.numerator(), *ratio.denominator())),
            Repr::Big(_) => None,
        }
    }

    /// The value as an `i128`, or `None` when it is not an integer in that range.
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        self.to_i128_parts()
            .and_then(|(numerator, denominator)| (denominator == 1).then_some(numerator))
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.to_i128() == Some(0)
    }

    /// Whether the value is above zero.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.is_negative() && !self.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        match &self.repr {
            Repr::Small(ratio) => ratio.is_negative(),
            Repr::Big(ratio) => ratio.is_negative(),
        }
    }

    /// Whether the value is an integer.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        match &self.repr {
            Repr::Small(ratio) => *ratio.denominator() == 1,
            Repr::Big(ratio) => *ratio.denominator() == BigInt::from(1),
        }
    }

    /// Returns `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        if self.is_negative() {
            -self
        } else {
            self.clone()
        }
    }

    /// Greatest non-negative rational of which both `self` and `other` are integer multiples.
    ///
    /// For reduced fractions `n1/d1` and `n2/d2`, this is `gcd(|n1|, |n2|) / lcm(d1, d2)`,
    /// which is already in lowest terms. Returns `0` when both arguments are zero.
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.abs();
        }
        if other.is_zero() {
            return self.abs();
        }
        if let (Repr::Small(left), Repr::Small(right)) = (&self.repr, &other.repr) {
            let num = gcd_u128(
                left.numerator().unsigned_abs(),
                right.numerator().unsigned_abs(),
            );
            if let Some(den) = lcm_u128(
                left.denominator().unsigned_abs(),
                right.denominator().unsigned_abs(),
            ) && let (Ok(num), Ok(den)) = (i128::try_from(num), i128::try_from(den))
            {
                return Self::small(Fraction::from_reduced(num, den));
            }
        }
        let numerator = gcd(&self.numerator(), &other.numerator());
        let denominator = lcm(&self.denominator(), &other.denominator());
        Self::from_reduced(numerator, denominator)
    }

    /// Greatest non-negative rational of which every value is an integer multiple, or `0` if
    /// all values are zero (or the iterator is empty).
    #[must_use]
    pub fn common_divisor<'a>(values: impl IntoIterator<Item = &'a Self>) -> Self {
        values
            .into_iter()
            .fold(Self::ZERO, |acc, value| acc.gcd(value))
    }

    /// Greatest integer at most `self`.
    #[must_use]
    pub fn floor(&self) -> BigInt {
        match &self.repr {
            // Euclidean division rounds down for a positive divisor.
            Repr::Small(ratio) => BigInt::from(ratio.numerator().div_euclid(*ratio.denominator())),
            Repr::Big(ratio) => {
                num_integer::Integer::div_floor(ratio.numerator(), ratio.denominator())
            }
        }
    }

    /// Least integer at least `self`.
    #[must_use]
    pub fn ceil(&self) -> BigInt {
        if self.is_integer() {
            self.floor()
        } else {
            self.floor() + 1
        }
    }

    /// Nearest integer, with ties away from zero as in [`f64::round`].
    #[must_use]
    pub fn round(&self) -> BigInt {
        let half = Self::small(Fraction::from_reduced(1, 2));
        if self.is_negative() {
            (self - half).ceil()
        } else {
            (self + half).floor()
        }
    }

    /// Finds the smallest-denominator continued-fraction convergent `p / q` of `target` with
    /// `1 <= q <= max_denom` satisfying `|p / q - target| <= abs_tol` within at most `max_steps`
    /// Euclidean steps.
    ///
    /// Uses only exact arbitrary-precision integer arithmetic; returns `None` when `abs_tol` is
    /// negative or no convergent within `max_denom` and `max_steps` meets the bound.
    #[must_use]
    pub fn from_convergent_exact(
        target: &Self,
        max_denom: NonZeroU64,
        abs_tol: &Self,
        max_steps: NonZeroU32,
    ) -> Option<Self> {
        if abs_tol.is_negative() {
            return None;
        }
        if target.is_zero() {
            return Some(Self::ZERO);
        }
        let negative = target.is_negative();
        let abs_target = target.abs();
        if abs_target <= *abs_tol {
            return Some(Self::ZERO);
        }

        let max_d = BigInt::from(max_denom.get());
        let mut rem_num = abs_target.numerator().into_owned();
        let mut rem_den = abs_target.denominator().into_owned();
        let mut p_prev = BigInt::ZERO;
        let mut p_curr = BigInt::from(1);
        let mut q_prev = BigInt::from(1);
        let mut q_curr = BigInt::ZERO;

        for _ in 0..max_steps.get() {
            if rem_den == BigInt::ZERO {
                break;
            }
            let (quot, rem) = num_integer::Integer::div_rem(&rem_num, &rem_den);
            let p_next = &quot * &p_curr + &p_prev;
            let q_next = &quot * &q_curr + &q_prev;
            if q_next > max_d {
                break;
            }
            p_prev = std::mem::replace(&mut p_curr, p_next);
            q_prev = std::mem::replace(&mut q_curr, q_next);
            // Continued-fraction convergents satisfy p_k*q_{k-1} - p_{k-1}*q_k = (-1)^(k-1),
            // so gcd(p_curr, q_curr) == 1 and q_curr >= 1.
            let candidate = Self::from_reduced(p_curr.clone(), q_curr.clone());
            if (&candidate - &abs_target).abs() <= *abs_tol {
                return Some(if negative { -candidate } else { candidate });
            }
            rem_num = rem_den;
            rem_den = rem;
        }
        None
    }
}

impl Default for Rational {
    fn default() -> Self {
        Self::ZERO
    }
}

impl From<i32> for Rational {
    fn from(value: i32) -> Self {
        Self::from(i128::from(value))
    }
}

impl From<i64> for Rational {
    fn from(value: i64) -> Self {
        Self::from(i128::from(value))
    }
}

impl From<i128> for Rational {
    fn from(value: i128) -> Self {
        Self::small(Fraction::from_reduced(value, 1))
    }
}

impl From<BigInt> for Rational {
    fn from(value: BigInt) -> Self {
        Self::from_reduced(value, BigInt::from(1))
    }
}

impl From<Wide> for Rational {
    fn from(value: Wide) -> Self {
        Self::from(value.to_bigint())
    }
}

impl From<Vast> for Rational {
    fn from(value: Vast) -> Self {
        Self::from(value.to_bigint())
    }
}

impl From<Value> for Rational {
    fn from(value: Value) -> Self {
        value.to_rational()
    }
}

impl From<Decimal> for Rational {
    fn from(value: Decimal) -> Self {
        value.to_rational()
    }
}

impl TryFrom<&Rational> for Wide {
    type Error = Error;

    fn try_from(value: &Rational) -> Result<Self, Self::Error> {
        if !value.is_integer() {
            return Err(Error::NotInteger);
        }
        Self::from_bigint(&value.numerator()).ok_or(Error::OutOfRange)
    }
}

impl TryFrom<Rational> for Wide {
    type Error = Error;

    fn try_from(value: Rational) -> Result<Self, Self::Error> {
        Self::try_from(&value)
    }
}

impl fmt::Display for Rational {
    /// Writes `numerator/denominator`, or the numerator alone for an integer.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            Repr::Small(ratio) => fmt::Display::fmt(ratio, formatter),
            Repr::Big(ratio) => fmt::Display::fmt(ratio, formatter),
        }
    }
}

impl FromStr for Rational {
    type Err = Error;

    /// Parses an integer or `numerator/denominator`, each with an optional sign.
    ///
    /// Decimal notation is handled by [`Decimal`].
    fn from_str(text: &str) -> Result<Self, Error> {
        match text.split_once('/') {
            Some((numerator, denominator)) => {
                Self::from_bigints(parse_integer(numerator)?, parse_integer(denominator)?)
            }
            None => parse_integer(text).map(Self::from),
        }
    }
}

/// Returns the positive least common multiple of the denominators of `values`
/// (`1` when `values` is empty).
#[must_use]
pub fn lcm_denominators<'a>(values: impl IntoIterator<Item = &'a Value>) -> BigInt {
    let mut common = BigInt::from(1);
    for value in values {
        let den = value.denominator();
        if den == Wide::ONE {
            continue;
        }
        common = lcm(&common, &den.to_bigint());
    }
    common
}

/// Parses ASCII digits with an optional sign.
fn parse_integer(text: &str) -> Result<BigInt, Error> {
    let digits = text.strip_prefix(['+', '-']).unwrap_or(text);
    // The library parser also accepts digit separators.
    if !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Error::InvalidLiteral);
    }
    text.parse().map_err(|_| Error::InvalidLiteral)
}

/// Divides by a positive divisor of `value`.
fn divide(value: BigInt, divisor: &BigInt) -> BigInt {
    if *divisor == BigInt::from(1) {
        value
    } else {
        value / divisor
    }
}

#[cfg(test)]
mod tests;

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
