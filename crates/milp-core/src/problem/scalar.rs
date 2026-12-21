//! Exact scalar inputs (`i64`, [`number::Rational`], [`decimal::Decimal`]), validated variable
//! bounds, constraint ranges, and lossless LCM/GCD rational row clearing.

use std::collections::BTreeMap;

use num_traits::{One as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::{decimal, integer, number, rational};

use crate::domain;

mod sealed {
    use milp_exact::number;

    pub trait Sealed: Sized {
        fn zero_scalar() -> Self;
        fn into_scalar_value(self) -> super::ScalarValue;
    }

    impl Sealed for i64 {
        fn zero_scalar() -> Self {
            0
        }

        fn into_scalar_value(self) -> super::ScalarValue {
            super::ScalarValue::Int(self)
        }
    }

    impl Sealed for number::Rational {
        fn zero_scalar() -> Self {
            number::Rational::zero()
        }

        fn into_scalar_value(self) -> super::ScalarValue {
            super::ScalarValue::Rational(self)
        }
    }

    impl Sealed for milp_exact::decimal::Decimal {
        fn zero_scalar() -> Self {
            milp_exact::decimal::Decimal::integer(0)
        }

        fn into_scalar_value(self) -> super::ScalarValue {
            super::ScalarValue::Rational(number::Rational::from_decimal(&self))
        }
    }
}

/// Sealed trait implemented exclusively by exact numeric scalar types accepted by
/// [`crate::problem::builder::Builder`] (`i64`, [`number::Rational`], [`decimal::Decimal`]).
///
/// Sealed so integer literals infer cleanly as `i64` and every coefficient, bound, right-hand
/// side, and objective offset combines without intermediate floating-point rounding.
pub trait Scalar: sealed::Sealed + Clone {}

impl Scalar for i64 {}
impl Scalar for number::Rational {}
impl Scalar for decimal::Decimal {}

/// Normalized exact numeric scalar value.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScalarValue {
    /// Exact 64-bit signed integer.
    Int(i64),
    /// Exact canonical rational.
    Rational(number::Rational),
}

impl ScalarValue {
    /// Converts `self` into an exact canonical [`number::Rational`].
    pub fn into_rational(self) -> number::Rational {
        match self {
            ScalarValue::Int(v) => number::Rational::from(v),
            ScalarValue::Rational(r) => r,
        }
    }

    /// Returns the exact integer value if representable as `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ScalarValue::Int(v) => Some(*v),
            ScalarValue::Rational(r) => r.as_i128().and_then(|v| i64::try_from(v).ok()),
        }
    }
}

/// Returns the additive zero for scalar type `T`.
pub fn zero_scalar<T: Scalar>() -> T {
    <T as sealed::Sealed>::zero_scalar()
}

/// Converts any [`Scalar`] into a [`ScalarValue`].
pub fn into_scalar_value<T: Scalar>(value: T) -> ScalarValue {
    value.into_scalar_value()
}

/// Exact optional variable bounds `[lower, upper]` over any [`Scalar`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bounds<T: Scalar> {
    lower: Option<T>,
    upper: Option<T>,
}

impl<T: Scalar> Bounds<T> {
    /// Constructs validated bounds `[lower, upper]`, rejecting `lower > upper` in exact arithmetic.
    pub fn new(lower: Option<T>, upper: Option<T>) -> Result<Bounds<T>, ScalarError> {
        if let (Some(lo), Some(hi)) = (&lower, &upper) {
            let lo_rat = into_scalar_value(lo.clone()).into_rational();
            let hi_rat = into_scalar_value(hi.clone()).into_rational();
            if lo_rat > hi_rat {
                return Err(ScalarError::CrossedRange);
            }
        }

        Ok(Bounds { lower, upper })
    }

    /// Constructs finite closed bounds `[lower, upper]`.
    pub fn between(lower: T, upper: T) -> Result<Bounds<T>, ScalarError> {
        Bounds::new(Some(lower), Some(upper))
    }

    /// Constructs lower-bounded `[lower, +inf)`.
    pub fn at_least(lower: T) -> Bounds<T> {
        Bounds {
            lower: Some(lower),
            upper: None,
        }
    }

    /// Constructs upper-bounded `(-inf, upper]`.
    pub fn at_most(upper: T) -> Bounds<T> {
        Bounds {
            lower: None,
            upper: Some(upper),
        }
    }

    /// Constructs fixed singleton bounds `[value, value]`.
    pub fn fixed(value: T) -> Bounds<T> {
        Bounds {
            lower: Some(value.clone()),
            upper: Some(value),
        }
    }

    /// Constructs doubly-unbounded `(-inf, +inf)` bounds.
    pub fn free() -> Bounds<T> {
        Bounds {
            lower: None,
            upper: None,
        }
    }

    /// Constructs non-negative `[0, +inf)` bounds.
    pub fn nonnegative() -> Bounds<T> {
        Bounds {
            lower: Some(zero_scalar()),
            upper: None,
        }
    }

    /// Returns the optional lower bound.
    pub fn lower(&self) -> Option<&T> {
        self.lower.as_ref()
    }

    /// Returns the optional upper bound.
    pub fn upper(&self) -> Option<&T> {
        self.upper.as_ref()
    }

    /// Converts both optional endpoints into exact [`number::Rational`] values.
    pub fn into_rationals(self) -> (Option<number::Rational>, Option<number::Rational>) {
        (
            self.lower.map(|v| into_scalar_value(v).into_rational()),
            self.upper.map(|v| into_scalar_value(v).into_rational()),
        )
    }
}

impl Bounds<i64> {
    /// Standard integer binary bounds `[0, 1]`.
    pub const fn binary() -> Bounds<i64> {
        Bounds {
            lower: Some(0),
            upper: Some(1),
        }
    }
}

/// Exact linear constraint range over any [`Scalar`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinearRange<T: Scalar> {
    /// Upper-bounded `a^T x <= upper`.
    Le(T),
    /// Lower-bounded `a^T x >= lower`.
    Ge(T),
    /// Equality `a^T x = rhs`.
    Eq(T),
    /// Two-sided range `lower <= a^T x <= upper`.
    Between {
        /// Inclusive lower limit.
        lower: T,
        /// Inclusive upper limit.
        upper: T,
    },
}

impl<T: Scalar> LinearRange<T> {
    /// Constructs `a^T x <= upper`.
    pub fn le(upper: T) -> LinearRange<T> {
        LinearRange::Le(upper)
    }

    /// Constructs `a^T x >= lower`.
    pub fn ge(lower: T) -> LinearRange<T> {
        LinearRange::Ge(lower)
    }

    /// Constructs `a^T x = rhs`.
    pub fn eq(rhs: T) -> LinearRange<T> {
        LinearRange::Eq(rhs)
    }

    /// Constructs `lower <= a^T x <= upper`, validating `lower <= upper` in exact arithmetic.
    pub fn between(lower: T, upper: T) -> Result<LinearRange<T>, ScalarError> {
        let lo = into_scalar_value(lower.clone()).into_rational();
        let hi = into_scalar_value(upper.clone()).into_rational();
        if lo > hi {
            return Err(ScalarError::CrossedRange);
        }

        Ok(LinearRange::Between { lower, upper })
    }

    /// Extracts `(lower, upper)` endpoints in exact [`number::Rational`] arithmetic.
    pub fn into_rationals(
        self,
    ) -> Result<(Option<number::Rational>, Option<number::Rational>), ScalarError> {
        match self {
            LinearRange::Le(upper) => Ok((None, Some(into_scalar_value(upper).into_rational()))),
            LinearRange::Ge(lower) => Ok((Some(into_scalar_value(lower).into_rational()), None)),
            LinearRange::Eq(rhs) => {
                let r = into_scalar_value(rhs).into_rational();
                Ok((Some(r.clone()), Some(r)))
            }
            LinearRange::Between { lower, upper } => {
                let lo = into_scalar_value(lower).into_rational();
                let hi = into_scalar_value(upper).into_rational();
                if lo > hi {
                    return Err(ScalarError::CrossedRange);
                }
                Ok((Some(lo), Some(hi)))
            }
        }
    }
}

/// Losslessly scaled coprime integer linear expression and positive scaling factor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledLinear<K> {
    /// Combined, coprime non-zero integer `(key, coefficient)` terms sorted by `K`.
    pub terms: Vec<(K, i64)>,
    /// Scaled integer activity range.
    pub range: domain::Range,
    /// Strictly positive rational multiplier applied (`scaled = scale * original`).
    pub scale: number::Rational,
}

/// Clears fractional rational coefficients and `(lower, upper)` endpoints of a linear constraint
/// into coprime `i64` terms within `±COEFFICIENT_LIMIT` and a [`domain::Range`].
pub fn clear_rational_linear<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<ScaledLinear<K>, ScalarError> {
    if lower.is_none() && upper.is_none() {
        return Err(ScalarError::InfiniteRange);
    }
    if let (Some(lo), Some(hi)) = (&lower, &upper)
        && lo > hi
    {
        return Err(ScalarError::CrossedRange);
    }

    let mut combined: BTreeMap<K, num_rational::BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big_rational(),
            None => coeff.into_big_rational(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }

    let lower_big = lower.map(number::Rational::into_big_rational);
    let upper_big = upper.map(number::Rational::into_big_rational);
    let common_den = rational::Rational::common_denom(
        combined
            .values()
            .chain(lower_big.as_ref())
            .chain(upper_big.as_ref()),
    );

    let scaled_terms: Vec<(K, num_bigint::BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, rational::Rational::scale_to(&v, &common_den)))
        .collect();
    let scaled_lower = lower_big
        .as_ref()
        .map(|v| rational::Rational::scale_to(v, &common_den));
    let scaled_upper = upper_big
        .as_ref()
        .map(|v| rational::Rational::scale_to(v, &common_den));

    let mut gcd = num_bigint::BigInt::zero();
    for (_, val) in &scaled_terms {
        gcd = integer::gcd_bigint(&gcd, val);
    }
    if let Some(lo) = &scaled_lower {
        gcd = integer::gcd_bigint(&gcd, lo);
    }
    if let Some(hi) = &scaled_upper {
        gcd = integer::gcd_bigint(&gcd, hi);
    }

    let (divisor, scale) = if gcd.is_zero() {
        (num_bigint::BigInt::one(), number::Rational::one())
    } else {
        (
            gcd.clone(),
            number::Rational::from_big(num_rational::BigRational::new(common_den, gcd)),
        )
    };

    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (k, val) in scaled_terms {
        let reduced = val / &divisor;
        let coeff_i64 = reduced.to_i64().ok_or(ScalarError::Overflow)?;
        if !domain::Coefficient::admits(i128::from(coeff_i64)) {
            return Err(ScalarError::CoefficientLimitExceeded {
                coefficient: coeff_i64,
            });
        }
        if coeff_i64 != 0 {
            out_terms.push((k, coeff_i64));
        }
    }

    let lo_i64 = match scaled_lower {
        Some(lo) => Some((lo / &divisor).to_i64().ok_or(ScalarError::Overflow)?),
        None => None,
    };
    let hi_i64 = match scaled_upper {
        Some(hi) => Some((hi / &divisor).to_i64().ok_or(ScalarError::Overflow)?),
        None => None,
    };

    let range = match (lo_i64, hi_i64) {
        (Some(lo), Some(hi)) if lo == hi => domain::Range::Equal(lo),
        (Some(lo), Some(hi)) => {
            domain::Range::between(lo, hi).map_err(|_| ScalarError::CrossedRange)?
        }
        (Some(lo), None) => domain::Range::AtLeast(lo),
        (None, Some(hi)) => domain::Range::AtMost(hi),
        (None, None) => return Err(ScalarError::InfiniteRange),
    };

    Ok(ScaledLinear {
        terms: out_terms,
        range,
        scale,
    })
}

/// Errors returned when validating or clearing [`Scalar`] inputs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum ScalarError {
    /// Lower endpoint exceeded upper endpoint (`lower > upper`).
    #[error("lower limit exceeds upper limit")]
    CrossedRange,
    /// Neither lower nor upper limit was finite.
    #[error("constraint range has neither lower nor upper finite limit")]
    InfiniteRange,
    /// Clearing fractional denominators overflowed exact 64-bit integer limits.
    #[error("scaled coefficient or bound overflowed i64 limits")]
    Overflow,
    /// A scaled coefficient exceeded `±COEFFICIENT_LIMIT` (`2^46`).
    #[error("scaled coefficient {coefficient} exceeds magnitude limit")]
    CoefficientLimitExceeded {
        /// Out-of-range scaled integer coefficient.
        coefficient: i64,
    },
}
