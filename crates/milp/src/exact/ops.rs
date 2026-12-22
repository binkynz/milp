//! Formatting, conversion, ordering, hashing, and arithmetic trait implementations
//! for [`exact::Rational`] and [`exact::Decimal`].

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::iter::Sum;
use std::ops::{Add, Div, Mul, Neg, Sub};
use std::str::FromStr;

use milp_exact::{decimal, number};

use crate::exact;

impl fmt::Debug for exact::Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for exact::Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

macro_rules! impl_rational_ord_hash {
    () => {
        impl PartialEq for exact::Rational {
            fn eq(&self, other: &Self) -> bool {
                self.inner == other.inner
            }
        }
        impl PartialOrd for exact::Rational {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for exact::Rational {
            fn cmp(&self, other: &Self) -> Ordering {
                self.inner.cmp(&other.inner)
            }
        }
        impl Hash for exact::Rational {
            fn hash<H: Hasher>(&self, state: &mut H) {
                self.inner.hash(state);
            }
        }
        impl Default for exact::Rational {
            fn default() -> Self {
                Self::ZERO
            }
        }
    };
}
impl_rational_ord_hash!();

macro_rules! impl_rational_from_int {
    ($($t:ty => $f:expr),+ $(,)?) => {$(
        impl From<$t> for exact::Rational {
            fn from(value: $t) -> Self { $f(value) }
        }
    )+};
}
impl_rational_from_int!(
    i32 => |v| Self::from_i64(i64::from(v)),
    i64 => Self::from_i64,
    i128 => Self::from_i128,
    &exact::Decimal => Self::from_decimal,
    exact::Decimal => |v: exact::Decimal| Self::from_decimal(&v),
);

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<num_rational::BigRational> for exact::Rational {
    fn from(value: num_rational::BigRational) -> Self {
        Self::from_big(value)
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<&num_rational::BigRational> for exact::Rational {
    fn from(value: &num_rational::BigRational) -> Self {
        Self::from_big(value.clone())
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<exact::Rational> for num_rational::BigRational {
    fn from(value: exact::Rational) -> Self {
        value.into_big()
    }
}

#[cfg(feature = "num-rational-interop")]
#[cfg_attr(docsrs, doc(cfg(feature = "num-rational-interop")))]
impl From<&exact::Rational> for num_rational::BigRational {
    fn from(value: &exact::Rational) -> Self {
        value.to_big()
    }
}

impl FromStr for exact::Rational {
    type Err = exact::NumericError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if let Some((num_str, den_str)) = trimmed.split_once('/') {
            let num = num_bigint::BigInt::from_str(num_str.trim())
                .map_err(|_| exact::NumericError::InvalidSyntax)?;
            let den = num_bigint::BigInt::from_str(den_str.trim())
                .map_err(|_| exact::NumericError::InvalidSyntax)?;
            return number::Rational::from_bigint_parts(num, den)
                .map(Self::from_number)
                .map_err(|_| exact::NumericError::ZeroDenominator);
        }

        let dec = exact::Decimal::from_str(trimmed)?;
        Ok(Self::from_decimal(&dec))
    }
}

impl Neg for exact::Rational {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self { inner: -self.inner }
    }
}

impl Neg for &exact::Rational {
    type Output = exact::Rational;

    fn neg(self) -> Self::Output {
        self.negated()
    }
}

macro_rules! impl_rational_binop {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for exact::Rational {
            type Output = exact::Rational;

            fn $method(self, rhs: Self) -> Self::Output {
                exact::Rational {
                    inner: self.inner $op rhs.inner,
                }
            }
        }

        impl $trait<&exact::Rational> for exact::Rational {
            type Output = exact::Rational;

            fn $method(self, rhs: &exact::Rational) -> Self::Output {
                exact::Rational {
                    inner: self.inner $op &rhs.inner,
                }
            }
        }

        impl $trait<exact::Rational> for &exact::Rational {
            type Output = exact::Rational;

            fn $method(self, rhs: exact::Rational) -> Self::Output {
                exact::Rational {
                    inner: &self.inner $op rhs.inner,
                }
            }
        }

        impl $trait<&exact::Rational> for &exact::Rational {
            type Output = exact::Rational;

            fn $method(self, rhs: &exact::Rational) -> Self::Output {
                exact::Rational {
                    inner: &self.inner $op &rhs.inner,
                }
            }
        }
    };
}

impl_rational_binop!(Add, add, +);
impl_rational_binop!(Sub, sub, -);
impl_rational_binop!(Mul, mul, *);

impl Div for exact::Rational {
    type Output = Result<exact::Rational, exact::NumericError>;

    fn div(self, rhs: Self) -> Self::Output {
        self.checked_div(&rhs)
            .ok_or(exact::NumericError::ZeroDenominator)
    }
}

impl Div<&exact::Rational> for &exact::Rational {
    type Output = Result<exact::Rational, exact::NumericError>;

    fn div(self, rhs: &exact::Rational) -> Self::Output {
        self.checked_div(rhs)
            .ok_or(exact::NumericError::ZeroDenominator)
    }
}

impl Sum for exact::Rational {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, item| acc + item)
    }
}

impl<'a> Sum<&'a exact::Rational> for exact::Rational {
    fn sum<I: Iterator<Item = &'a Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, |acc, item| acc + item)
    }
}

impl Default for exact::Decimal {
    fn default() -> Self {
        Self::zero()
    }
}

impl fmt::Display for exact::Decimal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl From<i64> for exact::Decimal {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl FromStr for exact::Decimal {
    type Err = exact::NumericError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        decimal::Decimal::from_str(s.trim())
            .map_err(|_| exact::NumericError::InvalidSyntax)
            .map(|inner| Self { inner })
    }
}
