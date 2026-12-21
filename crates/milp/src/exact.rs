//! Exact numeric scalars (`Rational`, `Decimal`, `Scalar`) and lossless rational row scaling.
//!
//! Provides exact arbitrary-precision [`Rational`] and decimal-string [`Decimal`] values backed by
//! `milp-exact`, plus a sealed [`Scalar`] trait implemented for `i64`, [`Rational`], and
//! [`Decimal`] so integer literals infer naturally as `i64` without accidental floating-point
//! conversion.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::iter::Sum;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::str::FromStr;

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::{decimal, number, rational as exact_rational};

pub use milp_lp::ScalingError;
pub use milp_lp::scale::ScaledRow;
pub(crate) static ZERO_RATIONAL: Rational = Rational::ZERO;

/// Clears fractional [`Rational`] terms and bounds of `lower <= a^T x <= upper` into coprime
/// `i64` integer form within exact solver domain limits (`±2^46` coefficients, `±2^53` bounds).
pub fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, Rational)>,
    lower: Option<Rational>,
    upper: Option<Rational>,
) -> Result<ScaledRow<K>, ScalingError> {
    milp_lp::scale::scale_rational_row(
        terms.into_iter().map(|(k, r)| (k, r.into_number())),
        lower.map(Rational::into_number),
        upper.map(Rational::into_number),
    )
}

/// Clears fractional [`Decimal`] terms and bounds of `lower <= a^T x <= upper` into coprime `i64`
/// integer form.
pub fn scale_decimal_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, Decimal)>,
    lower: Option<Decimal>,
    upper: Option<Decimal>,
) -> Result<ScaledRow<K>, ScalingError> {
    scale_rational_row(
        terms.into_iter().map(|(k, d)| (k, d.to_rational())),
        lower.map(|d| d.to_rational()),
        upper.map(|d| d.to_rational()),
    )
}

/// Errors returned when constructing or parsing [`Rational`] or [`Decimal`] values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum NumericError {
    /// Attempted to construct a [`Rational`] with a zero denominator or divide by zero.
    #[error("rational denominator cannot be zero")]
    ZeroDenominator,
    /// Input string could not be parsed as an exact integer, fraction `num/den`, or decimal literal.
    #[error("invalid exact numeric syntax")]
    InvalidSyntax,
    /// Floating-point input was `NaN`, infinite, or unrepresentable as a finite rational.
    #[error("non-finite floating-point value cannot be converted to an exact rational")]
    NonFiniteFloat,
}

/// Exact canonical rational number in lowest terms (`denominator > 0`).
#[derive(Clone, Eq)]
pub struct Rational {
    inner: number::Rational,
}

impl Rational {
    /// Exact additive identity (`0/1`).
    pub const ZERO: Self = Self {
        inner: number::Rational::zero(),
    };

    /// Exact multiplicative identity (`1/1`).
    pub const ONE: Self = Self {
        inner: number::Rational::one(),
    };

    /// Returns the exact zero rational `0`.
    #[must_use]
    pub const fn zero() -> Self {
        Self::ZERO
    }

    /// Returns the exact unit rational `1`.
    #[must_use]
    pub const fn one() -> Self {
        Self::ONE
    }

    /// Constructs a reduced rational `numerator / denominator`.
    ///
    /// Fails with [`NumericError::ZeroDenominator`] if `denominator == 0`.
    pub fn new(numerator: i128, denominator: i128) -> Result<Self, NumericError> {
        number::Rational::new(numerator, denominator)
            .map(|inner| Self { inner })
            .map_err(|_| NumericError::ZeroDenominator)
    }

    /// Wraps an integer as `value / 1`.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_i128(i128::from(value))
    }

    /// Wraps a 128-bit integer as `value / 1`.
    #[must_use]
    pub fn from_i128(value: i128) -> Self {
        Self {
            inner: number::Rational::from(value),
        }
    }

    /// Converts an arbitrary [`num_rational::BigRational`] into an exact [`Rational`].
    #[cfg(feature = "num-rational-interop")]
    #[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
    #[must_use]
    pub fn from_big(value: num_rational::BigRational) -> Self {
        Self {
            inner: number::Rational::from_big(value),
        }
    }

    /// Converts an exact [`Decimal`] literal into a reduced [`Rational`].
    #[must_use]
    pub fn from_decimal(dec: &Decimal) -> Self {
        Self {
            inner: number::Rational::from_decimal(&dec.inner),
        }
    }

    /// Decodes a finite `f64` from its shortest roundtrip decimal representation.
    ///
    /// Prefer [`Rational::new`] or [`Decimal::from_str`] for fractional constants such as `1/3` or
    /// `0.1`. Fails with [`NumericError::NonFiniteFloat`] for `NaN` or `±Infinity`.
    pub fn from_f64_literal(value: f64) -> Result<Self, NumericError> {
        if !value.is_finite() {
            return Err(NumericError::NonFiniteFloat);
        }
        if value == 0.0 {
            return Ok(Self::ZERO);
        }
        let text = value.to_string();
        let dec = Decimal::from_str(&text)?;

        Ok(Self::from_decimal(&dec))
    }

    /// Decodes the exact IEEE-754 dyadic value `mantissa * 2^exponent` of a finite `f64`.
    ///
    /// Fails with [`NumericError::NonFiniteFloat`] for `NaN` or `±Infinity`.
    pub fn from_f64_dyadic(value: f64) -> Result<Self, NumericError> {
        let dy = exact_rational::Dyadic::from_float(value).ok_or(NumericError::NonFiniteFloat)?;
        let (mantissa, exp) = (dy.mantissa, dy.exponent);
        let shift = usize::try_from(exp.unsigned_abs()).unwrap_or(usize::MAX);
        let big = if exp >= 0 {
            let num = num_bigint::BigInt::from(mantissa) << shift;
            num_rational::BigRational::from_integer(num)
        } else {
            let den = num_bigint::BigInt::one() << shift;
            num_rational::BigRational::new(num_bigint::BigInt::from(mantissa), den)
        };

        Ok(Self::from_number(number::Rational::from_big(big)))
    }

    /// Returns `true` if `self == 0`.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Returns `true` if `self > 0`.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        self.inner.is_positive()
    }

    /// Returns `true` if `self < 0`.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.inner.is_negative()
    }

    /// Returns `true` if the reduced denominator equals `1`.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.inner.is_integer()
    }

    /// Returns the exact integer value if `is_integer()` and the value fits in `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        self.inner.as_i128().and_then(|v| i64::try_from(v).ok())
    }

    /// Returns the exact integer value if `is_integer()` and the value fits in `i128`.
    #[must_use]
    pub fn as_i128(&self) -> Option<i128> {
        self.inner.as_i128()
    }

    /// Returns reduced `(numerator, denominator)` if both fit in `i128`.
    #[must_use]
    pub fn as_ratio_i128(&self) -> Option<(i128, i128)> {
        self.inner.as_ratio_i128()
    }

    /// Returns an exact [`num_rational::BigRational`] copy.
    #[cfg(feature = "num-rational-interop")]
    #[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
    #[must_use]
    pub fn to_big(&self) -> num_rational::BigRational {
        self.inner.to_big_rational()
    }

    /// Consumes `self` into a [`num_rational::BigRational`].
    #[cfg(feature = "num-rational-interop")]
    #[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
    #[must_use]
    pub fn into_big(self) -> num_rational::BigRational {
        self.inner.into_big_rational()
    }

    /// Returns `-self`.
    #[must_use]
    pub fn negated(&self) -> Self {
        Self {
            inner: self.inner.negated(),
        }
    }

    /// Returns `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        if self.is_negative() {
            self.negated()
        } else {
            self.clone()
        }
    }

    /// Divides `self` by `rhs`, returning `None` if `rhs` is zero.
    #[must_use]
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        self.inner
            .checked_div(&rhs.inner)
            .map(|inner| Self { inner })
    }

    /// Formats `self` as a finite terminating decimal string when the reduced denominator has only
    /// factors of `2` and `5`.
    #[must_use]
    pub fn to_decimal_string(&self) -> Option<String> {
        let big = self.inner.to_big_rational();
        if big.is_zero() {
            return Some(String::from("0"));
        }

        let negative = big.is_negative();
        let numer = big.numer().abs();
        let mut rem_den = big.denom().clone();
        let two = num_bigint::BigInt::from(2_u8);
        let five = num_bigint::BigInt::from(5_u8);

        let mut pow2 = 0_usize;
        while (&rem_den % &two).is_zero() {
            rem_den /= &two;
            pow2 += 1;
        }
        let mut pow5 = 0_usize;
        while (&rem_den % &five).is_zero() {
            rem_den /= &five;
            pow5 += 1;
        }
        if !rem_den.is_one() {
            return None;
        }

        let scale_exp = pow2.max(pow5);
        let extra2 = scale_exp.saturating_sub(pow2);
        let extra5 = scale_exp.saturating_sub(pow5);
        let mul2 = two.pow(u32::try_from(extra2).ok()?);
        let mul5 = five.pow(u32::try_from(extra5).ok()?);
        let scaled = numer * mul2 * mul5;

        let sign = if negative { "-" } else { "" };
        let digits = scaled.to_string();
        if scale_exp == 0 {
            return Some(format!("{sign}{digits}"));
        }

        let formatted = if digits.len() <= scale_exp {
            format!("0.{}{digits}", "0".repeat(scale_exp - digits.len()))
        } else {
            let (int_part, frac_part) = digits.split_at(digits.len() - scale_exp);
            format!("{int_part}.{frac_part}")
        };
        let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
        Some(format!("{sign}{trimmed}"))
    }

    /// Returns a floating-point approximation for logging or display; never use for pruning or bounds.
    #[must_use]
    pub fn to_f64_lossy(&self) -> f64 {
        self.inner.to_f64_lossy()
    }

    /// Returns the greatest integer `<= self`.
    #[must_use]
    pub fn floor_i128(&self) -> Option<i128> {
        self.inner.floor_bigint().to_i128()
    }

    /// Returns the least integer `>= self`.
    #[must_use]
    pub fn ceil_i128(&self) -> Option<i128> {
        self.inner.ceil_bigint().to_i128()
    }

    pub(crate) const fn from_number(inner: number::Rational) -> Self {
        Self { inner }
    }

    pub(crate) const fn as_number(&self) -> &number::Rational {
        &self.inner
    }

    pub(crate) fn to_number(&self) -> number::Rational {
        self.inner.clone()
    }

    pub(crate) fn into_number(self) -> number::Rational {
        self.inner
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

macro_rules! impl_rational_ord_hash {
    () => {
        impl PartialEq for Rational {
            fn eq(&self, other: &Self) -> bool {
                self.inner == other.inner
            }
        }
        impl PartialOrd for Rational {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for Rational {
            fn cmp(&self, other: &Self) -> Ordering {
                self.inner.cmp(&other.inner)
            }
        }
        impl Hash for Rational {
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.inner.hash(state);
            }
        }
        impl Default for Rational {
            fn default() -> Self {
                Self::ZERO
            }
        }
    };
}
impl_rational_ord_hash!();

macro_rules! impl_rational_from_int {
    ($($t:ty => $f:expr),+ $(,)?) => {$(
        impl From<$t> for Rational {
            fn from(value: $t) -> Self { $f(value) }
        }
    )+};
}
impl_rational_from_int!(
    i32 => |v| Self::from_i64(i64::from(v)),
    i64 => Self::from_i64,
    i128 => Self::from_i128,
    &Decimal => Self::from_decimal,
    Decimal => |v: Decimal| Self::from_decimal(&v),
);

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<num_rational::BigRational> for Rational {
    fn from(value: num_rational::BigRational) -> Self {
        Self::from_big(value)
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<&num_rational::BigRational> for Rational {
    fn from(value: &num_rational::BigRational) -> Self {
        Self::from_big(value.clone())
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<Rational> for num_rational::BigRational {
    fn from(value: Rational) -> Self {
        value.into_big()
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<&Rational> for num_rational::BigRational {
    fn from(value: &Rational) -> Self {
        value.to_big()
    }
}

impl FromStr for Rational {
    type Err = NumericError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some((num_str, den_str)) = trimmed.split_once('/') {
            let num = num_bigint::BigInt::from_str(num_str.trim())
                .map_err(|_| NumericError::InvalidSyntax)?;
            let den = num_bigint::BigInt::from_str(den_str.trim())
                .map_err(|_| NumericError::InvalidSyntax)?;
            return number::Rational::from_bigint_parts(num, den)
                .map(Self::from_number)
                .map_err(|_| NumericError::ZeroDenominator);
        }

        let dec = Decimal::from_str(trimmed)?;
        Ok(Self::from_decimal(&dec))
    }
}

impl Neg for Rational {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self { inner: -self.inner }
    }
}

impl Neg for &Rational {
    type Output = Rational;

    fn neg(self) -> Self::Output {
        self.negated()
    }
}

macro_rules! impl_rational_binop {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for Rational {
            type Output = Rational;

            fn $method(self, rhs: Self) -> Self::Output {
                Rational {
                    inner: self.inner $op rhs.inner,
                }
            }
        }

        impl $trait<&Rational> for Rational {
            type Output = Rational;

            fn $method(self, rhs: &Rational) -> Self::Output {
                Rational {
                    inner: self.inner $op &rhs.inner,
                }
            }
        }

        impl $trait<Rational> for &Rational {
            type Output = Rational;

            fn $method(self, rhs: Rational) -> Self::Output {
                Rational {
                    inner: &self.inner $op rhs.inner,
                }
            }
        }

        impl $trait<&Rational> for &Rational {
            type Output = Rational;

            fn $method(self, rhs: &Rational) -> Self::Output {
                Rational {
                    inner: &self.inner $op &rhs.inner,
                }
            }
        }
    };
}

impl_rational_binop!(Add, add, +);
impl_rational_binop!(Sub, sub, -);
impl_rational_binop!(Mul, mul, *);

impl Div for Rational {
    type Output = Result<Rational, NumericError>;

    fn div(self, rhs: Self) -> Self::Output {
        self.checked_div(&rhs).ok_or(NumericError::ZeroDenominator)
    }
}

impl Div<&Rational> for &Rational {
    type Output = Result<Rational, NumericError>;

    fn div(self, rhs: &Rational) -> Self::Output {
        self.checked_div(rhs).ok_or(NumericError::ZeroDenominator)
    }
}

impl Sum for Rational {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, item| acc + item)
    }
}

impl<'a> Sum<&'a Rational> for Rational {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, item| acc + item)
    }
}

/// Exact decimal literal (`Decimal::from_str("0.5")`) preserved with zero binary rounding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Decimal {
    inner: decimal::Decimal,
}

impl Decimal {
    /// Additive zero decimal (`0`).
    #[must_use]
    pub fn zero() -> Self {
        Self::from_i64(0)
    }

    /// Constructs a decimal literal from an exact integer.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self {
            inner: decimal::Decimal::integer(value),
        }
    }

    /// Converts this decimal literal into its exact reduced [`Rational`].
    #[must_use]
    pub fn to_rational(&self) -> Rational {
        Rational::from_decimal(self)
    }

    /// Returns an approximate `f64` for display or logging only.
    #[must_use]
    pub fn to_f64_lossy(&self) -> f64 {
        self.to_rational().to_f64_lossy()
    }
}

impl Default for Decimal {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl From<i64> for Decimal {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl FromStr for Decimal {
    type Err = NumericError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        decimal::Decimal::from_str(s.trim())
            .map_err(|_| NumericError::InvalidSyntax)
            .map(|inner| Self { inner })
    }
}

mod sealed {
    use crate::exact;

    pub trait Sealed: Sized {
        fn zero_scalar() -> Self;
        fn visit_scalar<R>(
            self,
            on_int: impl FnOnce(i64) -> R,
            on_rational: impl FnOnce(exact::Rational) -> R,
        ) -> R;
    }

    impl Sealed for i64 {
        fn zero_scalar() -> Self {
            0
        }

        fn visit_scalar<R>(
            self,
            on_int: impl FnOnce(i64) -> R,
            _on_rational: impl FnOnce(exact::Rational) -> R,
        ) -> R {
            on_int(self)
        }
    }

    impl Sealed for exact::Rational {
        fn zero_scalar() -> Self {
            Self::ZERO
        }

        fn visit_scalar<R>(
            self,
            _on_int: impl FnOnce(i64) -> R,
            on_rational: impl FnOnce(exact::Rational) -> R,
        ) -> R {
            on_rational(self)
        }
    }

    impl Sealed for exact::Decimal {
        fn zero_scalar() -> Self {
            Self::zero()
        }

        fn visit_scalar<R>(
            self,
            _on_int: impl FnOnce(i64) -> R,
            on_rational: impl FnOnce(exact::Rational) -> R,
        ) -> R {
            on_rational(self.to_rational())
        }
    }
}

/// Sealed trait implemented exclusively for exact scalar inputs (`i64`, [`Rational`], [`Decimal`]).
///
/// Restricting the impl set to `i64` (among integer types) allows Rust integer literals like `2`
/// or `14` to infer cleanly without type annotations.
pub trait Scalar: sealed::Sealed + Clone {}

impl Scalar for i64 {}
impl Scalar for Rational {}
impl Scalar for Decimal {}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ScalarValue {
    Int(i64),
    Rational(Rational),
}

impl ScalarValue {
    pub(crate) fn into_rational(self) -> Rational {
        match self {
            Self::Int(v) => Rational::from_i64(v),
            Self::Rational(r) => r,
        }
    }
}

pub(crate) fn zero_scalar<T: Scalar>() -> T {
    <T as sealed::Sealed>::zero_scalar()
}

pub(crate) fn into_scalar_value<T: Scalar>(value: T) -> ScalarValue {
    value.visit_scalar(ScalarValue::Int, ScalarValue::Rational)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr as _;

    use crate::exact;

    #[test]
    fn rational_and_decimal_roundtrip() {
        let half = exact::Rational::new(2, 4).expect("valid rational");
        assert_eq!(half.to_decimal_string().as_deref(), Some("0.5"));
        let third = exact::Rational::from_str("1/3").expect("fraction parses");
        assert_eq!(third.to_decimal_string(), None);
        assert_eq!(
            exact::Rational::new(1, 0),
            Err(exact::NumericError::ZeroDenominator)
        );

        let dec = exact::Decimal::from_str("0.125").expect("decimal parses");
        assert_eq!(dec.to_rational(), exact::Rational::new(1, 8).expect("1/8"));
    }

    #[test]
    fn scale_row_helpers_clear_denominators() {
        let r1 = exact::scale_rational_row(
            [
                (0_u32, exact::Rational::new(1, 2).expect("1/2")),
                (1, exact::Rational::new(1, 3).expect("1/3")),
            ],
            None,
            Some(exact::Rational::new(5, 6).expect("5/6")),
        )
        .expect("rational row scales");
        assert_eq!(r1.terms, vec![(0, 3), (1, 2)]);
        assert_eq!(r1.upper, Some(5));

        let d1 = exact::scale_decimal_row(
            [
                (0_u32, exact::Decimal::from_str("0.2").expect("0.2")),
                (1, exact::Decimal::from_str("0.4").expect("0.4")),
            ],
            Some(exact::Decimal::from_str("0.6").expect("0.6")),
            None,
        )
        .expect("decimal row scales");
        assert_eq!(d1.terms, vec![(0, 1), (1, 2)]);
        assert_eq!(d1.lower, Some(3));
    }
}
