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

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::domain;
use milp_exact::{decimal as exact_decimal, number, rational as exact_rational};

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

    pub(crate) fn into_big(self) -> BigRational {
        self.inner.into_big_rational()
    }

    /// Returns `true` if `self == 0`.
    pub fn is_zero(&self) -> bool {
        self.inner.is_zero()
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
    pub fn as_ratio(&self) -> Option<(i128, i128)> {
        self.inner.as_ratio_i128()
    }

    /// Returns this rational as an `i128` if it is an integer fitting in `i128`.
    pub fn as_i128(&self) -> Option<i128> {
        self.inner.as_i128()
    }

    /// Returns a lossy floating-point approximation for display or telemetry.
    pub fn to_f64_lossy(&self) -> f64 {
        self.inner.to_f64_lossy()
    }

    /// Returns `-self`.
    #[must_use]
    pub fn negated(&self) -> Self {
        Self {
            inner: self.inner.negated(),
        }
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

    /// Returns a lossy floating-point approximation for display or telemetry.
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

    Ok(ScaledRow {
        terms: out_terms,
        lower: out_lower,
        upper: out_upper,
    })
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

#[cfg(test)]
mod tests {
    use std::str::FromStr as _;

    use num_bigint::BigInt;
    use num_rational::BigRational;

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
        assert_eq!(val.as_ratio(), None);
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
}
