//! Exact rational and decimal numbers plus lossless row-scaling helpers.
//!
//! All numeric inputs parse and combine in exact integer and rational arithmetic without
//! intermediate floating-point conversion. Linear constraints with fractional [`Rational`] or
//! [`Decimal`] coefficients are cleared to coprime integer rows by multiplying through by the least
//! common multiple of all denominators and dividing by the greatest common divisor of the scaled
//! terms, preserving the exact feasible set without silent rounding.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::str::FromStr;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::domain;
use milp_exact::{decimal as exact_decimal, number, rational as exact_rational};

use crate::model;

/// Errors returned when constructing or parsing an exact [`Rational`] or [`Decimal`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum NumericError {
    /// Rational denominator was zero.
    #[error("rational denominator must be non-zero")]
    ZeroDenominator,
    /// Decimal exponent exceeded the supported range (`[-1000, 1000]`).
    #[error("decimal exponent {exponent} exceeds the supported range")]
    ExponentOutOfRange {
        /// Out-of-range base-10 exponent.
        exponent: i64,
    },
    /// Input string was not a valid exact rational or decimal literal.
    #[error("invalid exact numeric literal")]
    InvalidLiteral,
}

/// Errors returned when clearing fractional coefficients in a linear row to exact `i64` integers.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ScalingError {
    /// Lower bound exceeded upper bound (`lower > upper`).
    #[error("invalid range: lower bound exceeds upper bound")]
    CrossedRange,
    /// Scaling a coefficient or right-hand side overflowed exact 64-bit integer limits.
    #[error("scaled coefficient or right-hand side overflowed exact i64 limits")]
    Overflow,
    /// A scaled coefficient exceeded the engine coefficient limit (`±2^46`).
    #[error("scaled coefficient {coefficient} exceeds the exact engine limit")]
    CoefficientLimitExceeded {
        /// Out-of-range scaled integer coefficient.
        coefficient: i64,
    },
}

/// Exact arbitrary-precision rational number stored in lowest terms with a positive denominator.
///
/// Backed by [`milp_exact::number::Rational`] with an inline 128-bit reduced-fraction fast path
/// that transparently promotes to arbitrary-precision rationals when values exceed 128 bits.
#[derive(Clone)]
pub struct Rational {
    inner: number::Rational,
}

impl Rational {
    /// Exact zero (`0/1`).
    pub const fn zero() -> Self {
        Self {
            inner: number::Rational::zero(),
        }
    }

    /// Exact one (`1/1`).
    pub const fn one() -> Self {
        Self {
            inner: number::Rational::one(),
        }
    }

    /// Constructs `numerator / denominator` reduced to lowest terms.
    ///
    /// Fails with [`NumericError::ZeroDenominator`] if `denominator == 0`.
    pub fn new(numerator: i128, denominator: i128) -> Result<Self, NumericError> {
        number::Rational::new(numerator, denominator)
            .map(Self::from_number)
            .map_err(|err| match err {
                number::NumericError::ZeroDenominator => NumericError::ZeroDenominator,
                number::NumericError::ExponentOutOfRange { exponent } => {
                    NumericError::ExponentOutOfRange { exponent }
                }
                _ => NumericError::InvalidLiteral,
            })
    }

    pub(crate) fn from_number(inner: number::Rational) -> Self {
        Self { inner }
    }

    pub(crate) fn to_number(&self) -> number::Rational {
        self.inner.clone()
    }

    #[cfg(any(feature = "num-rational-interop", test))]
    pub(crate) fn from_big(r: BigRational) -> Self {
        Self {
            inner: number::Rational::from_big(r),
        }
    }

    pub(crate) fn to_big(&self) -> BigRational {
        self.inner.to_big_rational()
    }

    pub(crate) fn non_negative_u128_parts(&self) -> Option<(u128, u128)> {
        if self.is_negative() {
            return None;
        }
        if let Some((numer, denom)) = self.inner.as_ratio_i128() {
            return Some((numer.unsigned_abs(), denom.unsigned_abs()));
        }
        let big = self.to_big();

        Some((big.numer().to_u128()?, big.denom().to_u128()?))
    }

    pub(crate) fn from_u128_ratio(numer: u128, denom: u128) -> Self {
        if let (Ok(n), Ok(d)) = (i128::try_from(numer), i128::try_from(denom))
            && let Ok(r) = Self::new(n, d)
        {
            return r;
        }

        Self {
            inner: number::Rational::from_big(BigRational::new(
                BigInt::from(numer),
                BigInt::from(denom),
            )),
        }
    }

    pub(crate) fn into_big(self) -> BigRational {
        self.inner.into_big_rational()
    }

    /// Returns `true` if `self == 0`.
    pub fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Returns `true` if `self > 0`.
    pub fn is_positive(&self) -> bool {
        self.inner.is_positive()
    }

    /// Returns `true` if `self < 0`.
    pub fn is_negative(&self) -> bool {
        self.inner.is_negative()
    }

    /// Returns `true` if `self` is an integer (`denominator == 1`).
    pub fn is_integer(&self) -> bool {
        self.inner.is_integer()
    }

    /// Returns the reduced numerator if it fits in `i128`.
    pub fn numerator_i128(&self) -> Option<i128> {
        self.inner.as_ratio_i128().map(|(n, _)| n)
    }

    /// Returns the positive reduced denominator if it fits in `i128`.
    pub fn denominator_i128(&self) -> Option<i128> {
        self.inner.as_ratio_i128().map(|(_, d)| d)
    }

    /// Returns `(numerator, denominator)` in lowest terms if both fit in `i128`.
    pub fn as_i128_ratio(&self) -> Option<(i128, i128)> {
        self.inner.as_ratio_i128()
    }

    /// Returns this rational as an `i128` if it is an integer fitting in `i128`.
    pub fn as_i128(&self) -> Option<i128> {
        self.inner.as_i128()
    }

    /// Returns the exact reduced numerator formatted as a base-10 string.
    pub fn numerator_string(&self) -> String {
        if let Some((numer, _)) = self.inner.as_ratio_i128() {
            return numer.to_string();
        }

        self.to_big().numer().to_string()
    }

    /// Returns the exact positive reduced denominator formatted as a base-10 string.
    pub fn denominator_string(&self) -> String {
        if let Some((_, denom)) = self.inner.as_ratio_i128() {
            return denom.to_string();
        }

        self.to_big().denom().to_string()
    }

    /// Formats `self` as an exact terminating base-10 decimal string when its reduced denominator
    /// is of the form `2^a * 5^b` with `max(a, b) <= 1000`, or `None` if it requires a repeating
    /// expansion.
    pub fn to_decimal_string(&self) -> Option<String> {
        if self.is_zero() {
            return Some(String::from("0"));
        }

        let (negative, numer_abs, mut denom_rem) =
            if let Some((numer, denom)) = self.inner.as_ratio_i128() {
                (
                    numer < 0,
                    BigUint::from(numer.unsigned_abs()),
                    BigUint::from(denom.unsigned_abs()),
                )
            } else {
                let big = self.to_big();
                (
                    big.is_negative(),
                    big.numer().magnitude().clone(),
                    big.denom().magnitude().clone(),
                )
            };

        let twos = denom_rem.trailing_zeros().unwrap_or(0);
        if twos > 1000 {
            return None;
        }
        if twos > 0 {
            denom_rem >>= twos;
        }

        let five = BigUint::from(5_u32);
        let mut fives: u64 = 0;
        while (&denom_rem % &five).is_zero() {
            fives += 1;
            if fives > 1000 {
                return None;
            }
            denom_rem /= &five;
        }
        if !denom_rem.is_one() {
            return None;
        }

        let scale = twos.max(fives);
        let mut scaled = numer_abs;
        if scale > fives
            && let Ok(pow5) = u32::try_from(scale - fives)
        {
            scaled *= five.pow(pow5);
        }
        if scale > twos {
            scaled <<= scale - twos;
        }

        let sign = if negative { "-" } else { "" };
        if scale == 0 {
            return Some(format!("{sign}{scaled}"));
        }

        let digits = scaled.to_string();
        let scale_usize = usize::try_from(scale).ok()?;
        if digits.len() <= scale_usize {
            let zeros = "0".repeat(scale_usize - digits.len());
            return Some(format!("{sign}0.{zeros}{digits}"));
        }

        let split_at = digits.len() - scale_usize;
        let int_part = digits.get(..split_at)?;
        let frac_part = digits.get(split_at..)?;

        Some(format!("{sign}{int_part}.{frac_part}"))
    }

    /// Returns a lossy floating-point approximation for display or reporting.
    pub fn to_f64_lossy(&self) -> f64 {
        self.inner.to_f64_lossy()
    }

    /// Returns `|self|`.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            inner: self.inner.abs(),
        }
    }

    /// Returns `-self`.
    #[must_use]
    pub fn negated(&self) -> Self {
        Self {
            inner: self.inner.negated(),
        }
    }

    /// Computes `self / rhs`, returning `None` if `rhs == 0`.
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        self.inner.checked_div(&rhs.inner).map(Self::from_number)
    }
}

impl From<i32> for Rational {
    fn from(value: i32) -> Self {
        Self::from_number(number::Rational::from(value))
    }
}

impl From<i64> for Rational {
    fn from(value: i64) -> Self {
        Self::from_number(number::Rational::from(value))
    }
}

impl From<i128> for Rational {
    fn from(value: i128) -> Self {
        Self::from_number(number::Rational::from(value))
    }
}

impl From<Decimal> for Rational {
    fn from(value: Decimal) -> Self {
        value.to_rational()
    }
}

impl From<&Decimal> for Rational {
    fn from(value: &Decimal) -> Self {
        value.to_rational()
    }
}

impl FromStr for Rational {
    type Err = NumericError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        number::Rational::from_str(text)
            .map(Self::from_number)
            .map_err(|err| match err {
                number::NumericError::ZeroDenominator => NumericError::ZeroDenominator,
                number::NumericError::ExponentOutOfRange { exponent } => {
                    NumericError::ExponentOutOfRange { exponent }
                }
                _ => NumericError::InvalidLiteral,
            })
    }
}

impl PartialEq for Rational {
    fn eq(&self, other: &Self) -> bool {
        self.inner == other.inner
    }
}

impl Eq for Rational {}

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

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Rational({})", self.inner)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<BigRational> for Rational {
    fn from(value: BigRational) -> Self {
        Self::from_big(value)
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<Rational> for BigRational {
    fn from(value: Rational) -> Self {
        value.into_big()
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<&Rational> for BigRational {
    fn from(value: &Rational) -> Self {
        value.to_big()
    }
}

/// Exact normalized base-10 decimal number `mantissa * 10^exponent`.
///
/// Parses exact decimal strings such as `"0.1"`, `"-2.75"`, or `"1.5e-3"` without ever passing
/// through `f64`.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Decimal {
    inner: exact_decimal::Decimal,
}

impl PartialOrd for Decimal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Decimal {
    fn cmp(&self, other: &Self) -> Ordering {
        self.to_rational().cmp(&other.to_rational())
    }
}

impl Decimal {
    /// Constructs an exact decimal from an integer.
    pub fn from_i64(value: i64) -> Self {
        Self {
            inner: exact_decimal::Decimal::integer(value),
        }
    }

    /// Constructs an exact decimal from a 128-bit integer.
    pub fn from_i128(value: i128) -> Self {
        Self {
            inner: exact_decimal::Decimal::integer(value),
        }
    }

    /// Constructs `mantissa * 10^exponent`.
    ///
    /// Fails with [`NumericError::ExponentOutOfRange`] if normalization leaves `[-1000, 1000]`.
    pub fn new(mantissa: i128, exponent: i32) -> Result<Self, NumericError> {
        let base = exact_decimal::Decimal::integer(mantissa);
        let shifted = base.shifted(exponent).map_err(|err| match err {
            exact_decimal::Error::Exponent { exponent } => {
                NumericError::ExponentOutOfRange { exponent }
            }
            _ => NumericError::InvalidLiteral,
        })?;

        Ok(Self { inner: shifted })
    }

    /// Returns the normalized mantissa if it fits in `i128`.
    pub fn mantissa_i128(&self) -> Option<i128> {
        self.inner.mantissa_i128()
    }

    /// Returns the normalized base-10 exponent.
    pub fn exponent(&self) -> i32 {
        self.inner.exponent()
    }

    /// Returns the number of digits right of the decimal point (`0` for integers).
    pub fn decimal_places(&self) -> u32 {
        self.inner.decimals()
    }

    /// Returns `true` if `self == 0`.
    pub fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    /// Converts this decimal into an exact reduced [`Rational`].
    pub fn to_rational(&self) -> Rational {
        Rational::from_number(number::Rational::from_decimal(&self.inner))
    }

    /// Returns a lossy floating-point approximation for display or reporting.
    pub fn to_f64_lossy(&self) -> f64 {
        self.to_rational().to_f64_lossy()
    }
}

impl From<i32> for Decimal {
    fn from(value: i32) -> Self {
        Self::from_i64(i64::from(value))
    }
}

impl From<i64> for Decimal {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<i128> for Decimal {
    fn from(value: i128) -> Self {
        Self::from_i128(value)
    }
}

impl FromStr for Decimal {
    type Err = NumericError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let parsed = exact_decimal::Decimal::from_str(text.trim()).map_err(|err| match err {
            exact_decimal::Error::Exponent { exponent } => {
                NumericError::ExponentOutOfRange { exponent }
            }
            _ => NumericError::InvalidLiteral,
        })?;

        Ok(Self { inner: parsed })
    }
}

impl fmt::Debug for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Decimal({})", self.inner)
    }
}

impl fmt::Display for Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner)
    }
}

mod sealed {
    pub trait Sealed: Sized {
        fn zero_scalar() -> Self;
        fn visit_scalar<R>(
            self,
            on_int: impl FnOnce(i64) -> R,
            on_rational: impl FnOnce(super::Rational) -> R,
        ) -> R;
    }
}

/// Sealed trait implemented exclusively by exact numeric scalar types accepted by [`crate::model`]
/// and [`crate::lp`] builder APIs: [`i64`], [`Rational`], and [`Decimal`].
///
/// Sealed so integer literals unambiguously infer `i64` without type annotations and every linear
/// coefficient, right-hand side, and objective offset combines in exact integer or rational
/// arithmetic without intermediate floating-point conversion.
pub trait Scalar: sealed::Sealed + Clone {}

pub(crate) enum ScalarValue {
    Int(i64),
    Rational(Rational),
}

impl ScalarValue {
    pub(crate) fn into_rational(self) -> Rational {
        match self {
            Self::Int(v) => Rational::from(v),
            Self::Rational(r) => r,
        }
    }
}

impl sealed::Sealed for i64 {
    fn zero_scalar() -> Self {
        0
    }

    fn visit_scalar<R>(
        self,
        on_int: impl FnOnce(i64) -> R,
        _on_rational: impl FnOnce(Rational) -> R,
    ) -> R {
        on_int(self)
    }
}

impl Scalar for i64 {}

impl sealed::Sealed for Rational {
    fn zero_scalar() -> Self {
        Self::zero()
    }

    fn visit_scalar<R>(
        self,
        _on_int: impl FnOnce(i64) -> R,
        on_rational: impl FnOnce(Rational) -> R,
    ) -> R {
        on_rational(self)
    }
}

impl Scalar for Rational {}

impl sealed::Sealed for Decimal {
    fn zero_scalar() -> Self {
        Self::from_i64(0)
    }

    fn visit_scalar<R>(
        self,
        _on_int: impl FnOnce(i64) -> R,
        on_rational: impl FnOnce(Rational) -> R,
    ) -> R {
        on_rational(self.to_rational())
    }
}

impl Scalar for Decimal {}

pub(crate) fn zero_scalar<T: Scalar>() -> T {
    <T as sealed::Sealed>::zero_scalar()
}

pub(crate) fn into_scalar_value<T: Scalar>(value: T) -> ScalarValue {
    value.visit_scalar(ScalarValue::Int, ScalarValue::Rational)
}

enum ScalarTerms<K> {
    Int(Vec<(K, i64)>),
    Rational(Vec<(K, Rational)>),
}

impl<K> ScalarTerms<K> {
    fn into_rational(self) -> Vec<(K, Rational)> {
        match self {
            Self::Int(terms) => terms
                .into_iter()
                .map(|(k, v)| (k, Rational::from(v)))
                .collect(),
            Self::Rational(terms) => terms,
        }
    }
}

fn collect_scalar_terms<K, T: Scalar>(terms: impl IntoIterator<Item = (K, T)>) -> ScalarTerms<K> {
    let mut int_terms = Vec::new();
    let mut rat_terms: Option<Vec<(K, Rational)>> = None;

    for (k, val) in terms {
        match into_scalar_value(val) {
            ScalarValue::Int(i) => match &mut rat_terms {
                Some(rat) => rat.push((k, Rational::from(i))),
                None => int_terms.push((k, i)),
            },
            ScalarValue::Rational(r) => {
                let rat = rat_terms.get_or_insert_with(|| {
                    int_terms
                        .drain(..)
                        .map(|(ik, iv)| (ik, Rational::from(iv)))
                        .collect()
                });
                rat.push((k, r));
            }
        }
    }

    match rat_terms {
        Some(rat) => ScalarTerms::Rational(rat),
        None => ScalarTerms::Int(int_terms),
    }
}

pub(crate) enum ScalarRow<K> {
    Int {
        terms: Vec<(K, i64)>,
        lower: Option<i64>,
        upper: Option<i64>,
    },
    Rational {
        terms: Vec<(K, Rational)>,
        lower: Option<Rational>,
        upper: Option<Rational>,
    },
}

pub(crate) fn collect_scalar_row<K, T: Scalar>(
    terms: impl IntoIterator<Item = (K, T)>,
    lower: Option<T>,
    upper: Option<T>,
) -> ScalarRow<K> {
    let collected = collect_scalar_terms(terms);
    let lower_val = lower.map(into_scalar_value);
    let upper_val = upper.map(into_scalar_value);
    let (lower_is_int, lower_i64) = match &lower_val {
        None => (true, None),
        Some(ScalarValue::Int(lo)) => (true, Some(*lo)),
        Some(ScalarValue::Rational(_)) => (false, None),
    };
    let (upper_is_int, upper_i64) = match &upper_val {
        None => (true, None),
        Some(ScalarValue::Int(hi)) => (true, Some(*hi)),
        Some(ScalarValue::Rational(_)) => (false, None),
    };

    let terms = match collected {
        ScalarTerms::Int(terms) if lower_is_int && upper_is_int => {
            return ScalarRow::Int {
                terms,
                lower: lower_i64,
                upper: upper_i64,
            };
        }
        other => other.into_rational(),
    };

    ScalarRow::Rational {
        terms,
        lower: lower_val.map(ScalarValue::into_rational),
        upper: upper_val.map(ScalarValue::into_rational),
    }
}

pub(crate) enum ScalarLevel<K> {
    Int {
        terms: Vec<(K, i64)>,
        offset: i64,
    },
    Rational {
        terms: Vec<(K, Rational)>,
        offset: Rational,
    },
}

pub(crate) fn collect_scalar_level<K, T: Scalar>(
    terms: impl IntoIterator<Item = (K, T)>,
    offset: T,
) -> ScalarLevel<K> {
    let collected = collect_scalar_terms(terms);

    match (collected, into_scalar_value(offset)) {
        (ScalarTerms::Int(terms), ScalarValue::Int(offset)) => ScalarLevel::Int { terms, offset },
        (terms, offset) => ScalarLevel::Rational {
            terms: terms.into_rational(),
            offset: offset.into_rational(),
        },
    }
}

pub(crate) enum ScalarIndicator<K> {
    Int {
        terms: Vec<(K, i64)>,
        constraint: model::LinearRange<i64>,
    },
    Rational {
        terms: Vec<(K, Rational)>,
        constraint: model::LinearRange<Rational>,
    },
}

fn single_endpoint_indicator<K>(
    collected: ScalarTerms<K>,
    bound: ScalarValue,
    int_wrap: fn(i64) -> model::LinearRange<i64>,
    rat_wrap: fn(Rational) -> model::LinearRange<Rational>,
) -> ScalarIndicator<K> {
    match (collected, bound) {
        (ScalarTerms::Int(terms), ScalarValue::Int(val)) => ScalarIndicator::Int {
            terms,
            constraint: int_wrap(val),
        },
        (terms, val) => ScalarIndicator::Rational {
            terms: terms.into_rational(),
            constraint: rat_wrap(val.into_rational()),
        },
    }
}

pub(crate) fn collect_scalar_indicator<K, T: Scalar>(
    terms: impl IntoIterator<Item = (K, T)>,
    constraint: model::LinearRange<T>,
) -> ScalarIndicator<K> {
    let collected = collect_scalar_terms(terms);

    match constraint {
        model::LinearRange::Le(upper) => single_endpoint_indicator(
            collected,
            into_scalar_value(upper),
            model::LinearRange::Le,
            model::LinearRange::Le,
        ),
        model::LinearRange::Ge(lower) => single_endpoint_indicator(
            collected,
            into_scalar_value(lower),
            model::LinearRange::Ge,
            model::LinearRange::Ge,
        ),
        model::LinearRange::Eq(rhs) => single_endpoint_indicator(
            collected,
            into_scalar_value(rhs),
            model::LinearRange::Eq,
            model::LinearRange::Eq,
        ),
        model::LinearRange::Range { lower, upper } => match (
            collected,
            into_scalar_value(lower),
            into_scalar_value(upper),
        ) {
            (ScalarTerms::Int(terms), ScalarValue::Int(lo), ScalarValue::Int(hi)) => {
                ScalarIndicator::Int {
                    terms,
                    constraint: model::LinearRange::Range {
                        lower: lo,
                        upper: hi,
                    },
                }
            }
            (terms, lo, hi) => ScalarIndicator::Rational {
                terms: terms.into_rational(),
                constraint: model::LinearRange::Range {
                    lower: lo.into_rational(),
                    upper: hi.into_rational(),
                },
            },
        },
    }
}

/// Losslessly scaled integer constraint row produced by [`scale_rational_row`] or
/// [`scale_decimal_row`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledRow<K> {
    /// Combined, coprime non-zero integer `(key, coefficient)` terms sorted by `K`.
    pub terms: Vec<(K, i64)>,
    /// Scaled integer lower right-hand side, if any.
    pub lower: Option<i64>,
    /// Scaled integer upper right-hand side, if any.
    pub upper: Option<i64>,
}

/// Clears fractional [`Rational`] terms and bounds of a linear constraint `lower <= a^T x <= upper`
/// into an equivalent exact integer row with minimal coprime `i64` coefficients.
///
/// Combines duplicate keys in exact rational arithmetic before scaling, multiplies through by the
/// least common multiple of all denominators, divides by the greatest common divisor of all scaled
/// integers, and validates every scaled coefficient against the exact engine limit (`±2^46`).
pub fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, Rational)>,
    lower: Option<Rational>,
    upper: Option<Rational>,
) -> Result<ScaledRow<K>, ScalingError> {
    scale_rational_row_with_scale(terms, lower, upper).map(|(row, _)| row)
}

pub(crate) fn scale_rational_row_with_scale<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, Rational)>,
    lower: Option<Rational>,
    upper: Option<Rational>,
) -> Result<(ScaledRow<K>, number::Rational), ScalingError> {
    if let (Some(lo), Some(hi)) = (&lower, &upper)
        && lo > hi
    {
        return Err(ScalingError::CrossedRange);
    }

    let mut combined: BTreeMap<K, BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big(),
            None => coeff.into_big(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }

    let lower_big = lower.map(Rational::into_big);
    let upper_big = upper.map(Rational::into_big);
    let common_den = exact_rational::Rational::common_denom(
        combined
            .values()
            .chain(lower_big.as_ref())
            .chain(upper_big.as_ref()),
    );

    let scaled_terms: Vec<(K, BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, exact_rational::Rational::scale_to(&v, &common_den)))
        .collect();
    let scaled_lower = lower_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));
    let scaled_upper = upper_big
        .as_ref()
        .map(|v| exact_rational::Rational::scale_to(v, &common_den));

    let divisor = scaled_terms
        .iter()
        .map(|(_, c)| c)
        .chain(scaled_lower.as_ref())
        .chain(scaled_upper.as_ref())
        .fold(BigInt::zero(), |acc, val| {
            if acc.is_one() {
                acc
            } else {
                exact_rational::Rational::gcd(acc, val.abs())
            }
        });
    let reduce = |value: BigInt| -> BigInt {
        if divisor.is_zero() || divisor.is_one() {
            value
        } else {
            value / &divisor
        }
    };

    let limit = domain::COEFFICIENT_LIMIT.unsigned_abs();
    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (k, c) in scaled_terms {
        let reduced = reduce(c);
        let coeff = reduced.to_i64().ok_or(ScalingError::Overflow)?;
        if coeff.unsigned_abs() > limit {
            return Err(ScalingError::CoefficientLimitExceeded { coefficient: coeff });
        }
        out_terms.push((k, coeff));
    }

    let out_lower = scaled_lower
        .map(|v| reduce(v).to_i64().ok_or(ScalingError::Overflow))
        .transpose()?;
    let out_upper = scaled_upper
        .map(|v| reduce(v).to_i64().ok_or(ScalingError::Overflow))
        .transpose()?;
    let sigma_den = if divisor.is_zero() {
        BigInt::one()
    } else {
        divisor
    };
    let row_scale = number::Rational::from_big(BigRational::new(common_den, sigma_den));

    Ok((
        ScaledRow {
            terms: out_terms,
            lower: out_lower,
            upper: out_upper,
        },
        row_scale,
    ))
}

pub(crate) enum ColumnBoundsError {
    Bounds(model::BoundsError),
    Overflow,
}

impl From<model::BoundsError> for ColumnBoundsError {
    fn from(err: model::BoundsError) -> Self {
        Self::Bounds(err)
    }
}

fn bigint_to_bound(value: BigInt) -> Result<i64, ColumnBoundsError> {
    let small = value.to_i64().ok_or(ColumnBoundsError::Overflow)?;
    if !(model::Bounds::MIN..=model::Bounds::MAX).contains(&small) {
        return Err(ColumnBoundsError::Bounds(
            model::BoundsError::LimitExceeded { bound: small },
        ));
    }

    Ok(small)
}

pub(crate) fn scale_column_bounds<T: Scalar>(
    bounds: model::Bounds<T>,
    kind: model::VarKind,
) -> Result<(model::Bounds<i64>, number::Rational), ColumnBoundsError> {
    let lo_val = bounds.lower().map(into_scalar_value);
    let hi_val = bounds.upper().map(into_scalar_value);
    match (&lo_val, &hi_val) {
        (None, None) => return Ok((model::Bounds::free(), number::Rational::one())),
        (Some(ScalarValue::Int(lo)), None) => {
            return Ok((model::Bounds::at_least(*lo)?, number::Rational::one()));
        }
        (None, Some(ScalarValue::Int(hi))) => {
            return Ok((model::Bounds::at_most(*hi)?, number::Rational::one()));
        }
        (Some(ScalarValue::Int(lo)), Some(ScalarValue::Int(hi))) => {
            return Ok((model::Bounds::between(*lo, *hi)?, number::Rational::one()));
        }
        _ => {}
    }

    let lo_rat = lo_val.map(|v| v.into_rational().to_number());
    let hi_rat = hi_val.map(|v| v.into_rational().to_number());

    match kind {
        model::VarKind::Integer => {
            let lo_big = lo_rat.as_ref().map(number::Rational::ceil_bigint);
            let hi_big = hi_rat.as_ref().map(number::Rational::floor_bigint);
            if let (Some(lo), Some(hi)) = (&lo_big, &hi_big)
                && lo > hi
            {
                return Err(ColumnBoundsError::Bounds(model::BoundsError::CrossedRange));
            }
            let lo_i64 = lo_big.map(bigint_to_bound).transpose()?;
            let hi_i64 = hi_big.map(bigint_to_bound).transpose()?;
            let scaled = model::Bounds::new(lo_i64, hi_i64)?;

            Ok((scaled, number::Rational::one()))
        }
        model::VarKind::Continuous => {
            let mut col_scale_big = BigInt::one();
            for side in [&lo_rat, &hi_rat].into_iter().flatten() {
                let big = side.to_big_rational();
                if !big.denom().is_one() {
                    col_scale_big = exact_rational::Rational::lcm(&col_scale_big, big.denom());
                }
            }
            let scale_rat = BigRational::from_integer(col_scale_big);
            let lo_big = lo_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
            let hi_big = hi_rat.map(|r| (r.into_big_rational() * &scale_rat).to_integer());
            if let (Some(lo), Some(hi)) = (&lo_big, &hi_big)
                && lo > hi
            {
                return Err(ColumnBoundsError::Bounds(model::BoundsError::CrossedRange));
            }
            let lo_i64 = lo_big.map(bigint_to_bound).transpose()?;
            let hi_i64 = hi_big.map(bigint_to_bound).transpose()?;
            let scaled = model::Bounds::new(lo_i64, hi_i64)?;
            let col_scale = number::Rational::from_big(scale_rat);

            Ok((scaled, col_scale))
        }
    }
}

/// Clears fractional [`Decimal`] terms and bounds of a linear constraint `lower <= a^T x <= upper`
/// into an equivalent exact integer row with minimal coprime `i64` coefficients.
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

pub(crate) struct ScaledLevel<K> {
    pub(crate) terms: Vec<(K, i64)>,
    pub(crate) sigma: number::Rational,
    pub(crate) constant: number::Rational,
}

pub(crate) fn scale_rational_level<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, Rational)>,
    offset: Rational,
) -> Result<ScaledLevel<K>, ScalingError> {
    let mut combined: BTreeMap<K, BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big(),
            None => coeff.into_big(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }

    let common_den = exact_rational::Rational::common_denom(combined.values());
    let scaled_terms: Vec<(K, BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, exact_rational::Rational::scale_to(&v, &common_den)))
        .collect();

    let coeff_limit = BigInt::from(domain::COEFFICIENT_LIMIT);
    let already_fits =
        common_den.is_one() && scaled_terms.iter().all(|(_, c)| c.abs() <= coeff_limit);

    let divisor = if already_fits {
        BigInt::one()
    } else {
        scaled_terms
            .iter()
            .map(|(_, c)| c)
            .fold(BigInt::zero(), |acc, val| {
                if acc.is_one() {
                    acc
                } else {
                    exact_rational::Rational::gcd(acc, val.abs())
                }
            })
    };

    let reduce = |value: BigInt| -> BigInt {
        if divisor.is_zero() || divisor.is_one() {
            value
        } else {
            value / &divisor
        }
    };

    let limit = domain::COEFFICIENT_LIMIT.unsigned_abs();
    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (k, c) in scaled_terms {
        let coeff = reduce(c).to_i64().ok_or(ScalingError::Overflow)?;
        if coeff.unsigned_abs() > limit {
            return Err(ScalingError::CoefficientLimitExceeded { coefficient: coeff });
        }
        out_terms.push((k, coeff));
    }

    let sigma_den = if divisor.is_zero() {
        BigInt::one()
    } else {
        divisor
    };
    let sigma = number::Rational::from_big(BigRational::new(common_den, sigma_den));

    Ok(ScaledLevel {
        terms: out_terms,
        sigma,
        constant: offset.to_number(),
    })
}

#[cfg(test)]
mod tests {
    use std::str::FromStr as _;

    use num_bigint::BigInt;
    use num_rational::BigRational;

    use milp_exact::number;

    use crate::exact;

    #[test]
    fn rational_and_decimal_parse_and_scale_without_floating_point_error() {
        let r1 = exact::Rational::from_str("2/3").unwrap();
        let r2 = exact::Rational::from_str("4/9").unwrap();
        let rhs = exact::Rational::from_str("8/3").unwrap();
        let scaled =
            exact::scale_rational_row([(0_u32, r1), (1_u32, r2)], None, Some(rhs)).unwrap();
        assert_eq!(scaled.terms, vec![(0, 3), (1, 2)]);
        assert_eq!(scaled.lower, None);
        assert_eq!(scaled.upper, Some(12));

        let d1 = exact::Decimal::from_str("0.1").unwrap();
        let d2 = exact::Decimal::from_str("0.2").unwrap();
        let d3 = exact::Decimal::from_str("0.3").unwrap();
        let dec_scaled =
            exact::scale_decimal_row([(0_u32, d1), (1_u32, d2)], Some(d3.clone()), Some(d3))
                .unwrap();
        assert_eq!(dec_scaled.terms, vec![(0, 1), (1, 2)]);
        assert_eq!(dec_scaled.lower, Some(3));
        assert_eq!(dec_scaled.upper, Some(3));
    }

    #[test]
    fn rational_rejects_zero_denominator_and_crossed_range() {
        assert_eq!(
            exact::Rational::new(1, 0),
            Err(exact::NumericError::ZeroDenominator)
        );
        assert_eq!(
            exact::Rational::from_str("5/0"),
            Err(exact::NumericError::ZeroDenominator)
        );
        let crossed = exact::scale_rational_row(
            [(0_u32, exact::Rational::from(1))],
            Some(exact::Rational::from(5)),
            Some(exact::Rational::from(2)),
        );
        assert_eq!(crossed, Err(exact::ScalingError::CrossedRange));
    }

    #[test]
    fn rational_promotes_past_i128_without_overflow_or_loss() {
        let huge_num = BigInt::from(i128::MAX) * BigInt::from(1000) + BigInt::from(7);
        let huge_den = BigInt::from(i128::MAX) + BigInt::from(19);
        let rat = BigRational::new(huge_num, huge_den);
        let val = exact::Rational::from_big(rat.clone());
        assert_eq!(val.as_i128(), None);
        assert_eq!(val.as_i128_ratio(), None);
        assert_eq!(val.numerator_i128(), None);
        assert_eq!(val.denominator_i128(), None);
        assert!(!val.is_integer());
        assert!(val.to_f64_lossy().is_finite());
        assert_eq!(val.to_string(), rat.to_string());
        assert_eq!(format!("{val:?}"), format!("Rational({rat})"));

        let larger = exact::Rational::from_big(rat + BigRational::from_integer(BigInt::from(1)));
        assert!(val < larger);
        assert_eq!(val.negated().negated(), val);

        let small = exact::Rational::from(42_i64);
        assert!(small.is_integer());
        assert_eq!(small.as_i128(), Some(42));
        assert_eq!(small.numerator_i128(), Some(42));
        assert_eq!(small.denominator_i128(), Some(1));
        assert_eq!(
            exact::Rational::new(6, 4).unwrap(),
            exact::Rational::new(3, 2).unwrap()
        );
        assert_eq!(
            exact::Rational::new(3, 2).unwrap().numerator_i128(),
            Some(3)
        );
        assert_eq!(
            exact::Rational::new(3, 2).unwrap().denominator_i128(),
            Some(2)
        );
    }

    #[test]
    fn rational_accessors_decimal_string_and_level_scaling_work_without_interop() {
        assert_eq!(
            exact::Rational::zero().to_decimal_string().as_deref(),
            Some("0")
        );
        assert_eq!(
            exact::Rational::from(-7).to_decimal_string().as_deref(),
            Some("-7")
        );
        assert_eq!(
            exact::Rational::new(1, 2)
                .unwrap()
                .to_decimal_string()
                .as_deref(),
            Some("0.5")
        );
        assert_eq!(
            exact::Rational::new(-1, 40)
                .unwrap()
                .to_decimal_string()
                .as_deref(),
            Some("-0.025")
        );
        assert_eq!(
            exact::Rational::new(-125, 4)
                .unwrap()
                .to_decimal_string()
                .as_deref(),
            Some("-31.25")
        );
        assert_eq!(
            exact::Rational::new(1, 3).unwrap().to_decimal_string(),
            None
        );

        let r = exact::Rational::new(-6, 8).unwrap();
        assert!(r.is_negative());
        assert!(!r.is_positive());
        assert_eq!(r.abs(), exact::Rational::new(3, 4).unwrap());
        assert_eq!(r.as_i128_ratio(), Some((-3, 4)));
        assert_eq!(r.numerator_string(), "-3");
        assert_eq!(r.denominator_string(), "4");
        assert_eq!(r.checked_div(&exact::Rational::zero()), None);
        assert_eq!(
            r.checked_div(&exact::Rational::new(3, 2).unwrap()),
            Some(exact::Rational::new(-1, 2).unwrap())
        );

        let huge_num = BigInt::from(i128::MAX) * BigInt::from(10) + BigInt::from(3);
        let huge_den = BigInt::from(10_i64).pow(42);
        let huge = exact::Rational::from_big(BigRational::new(huge_num.clone(), huge_den.clone()));
        assert_eq!(huge.as_i128_ratio(), None);
        assert_eq!(huge.numerator_string(), huge_num.to_string());
        assert_eq!(huge.denominator_string(), huge_den.to_string());
        let huge_dec = huge.to_decimal_string().unwrap();
        assert!(huge_dec.starts_with("0.0017"));
        assert_eq!(exact::Rational::from_str(&huge_dec).unwrap(), huge);

        let lvl = exact::scale_rational_level(
            [
                (0_u32, exact::Rational::new(2, 3).unwrap()),
                (1_u32, exact::Rational::new(4, 3).unwrap()),
                (0_u32, exact::Rational::zero()),
            ],
            exact::Rational::new(1, 5).unwrap(),
        )
        .unwrap();
        assert_eq!(lvl.terms, vec![(0, 1), (1, 2)]);
        assert_eq!(lvl.sigma, number::Rational::new(3, 2).unwrap());
        assert_eq!(lvl.constant, number::Rational::new(1, 5).unwrap());

        let big_int_lvl = exact::scale_rational_level(
            [
                (0_u32, exact::Rational::from(1_000_000_000_000_000_i64)),
                (1_u32, exact::Rational::from(2_000_000_000_000_000_i64)),
            ],
            exact::Rational::zero(),
        )
        .unwrap();
        assert_eq!(big_int_lvl.terms, vec![(0, 1), (1, 2)]);
        assert_eq!(
            big_int_lvl.sigma,
            number::Rational::new(1, 1_000_000_000_000_000).unwrap()
        );
    }
}
