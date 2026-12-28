//! Exact rational values over 384-bit integers.
//!
//! [`Value`] is a [`Fraction`] of [`Wide`] parts: lowest terms, positive denominator, and zero as
//! `0 / 1`, so equality and hashing are structural. Arithmetic is exact and returns `None` when a
//! part leaves the 384-bit range. Comparison is total and never overflows.

use std::fmt;
use std::num::{NonZeroU32, NonZeroU64};

use crate::dyadic::Dyadic;
use crate::integer::Fraction;
use crate::vast::Vast;
use crate::wide::Wide;

/// An exact rational number with a 384-bit numerator and a positive 384-bit denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Value {
    ratio: Fraction<Wide>,
}

impl Value {
    /// Additive identity.
    pub const ZERO: Self = Self {
        ratio: Fraction::from_reduced(Wide::ZERO, Wide::ONE),
    };
    /// Multiplicative identity.
    pub const ONE: Self = Self {
        ratio: Fraction::from_reduced(Wide::ONE, Wide::ONE),
    };

    /// Reduces `numerator / denominator`, or returns `None` when the denominator is zero or a
    /// reduced part is out of range.
    #[must_use]
    pub fn new(numerator: Wide, denominator: Wide) -> Option<Self> {
        Fraction::new(numerator, denominator).map(|ratio| Self { ratio })
    }

    /// The integer `value`.
    #[must_use]
    pub const fn from_integer(value: Wide) -> Self {
        Self {
            ratio: Fraction::from_reduced(value, Wide::ONE),
        }
    }

    /// The integer `value`.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_integer(Wide::from_i64(value))
    }

    /// The integer `value`.
    #[must_use]
    pub const fn from_i128(value: i128) -> Self {
        Self::from_integer(Wide::from_i128(value))
    }

    /// Converts an exact [`Dyadic`] value into a [`Value`], returning `None` when the
    /// scaled integer or denominator leaves the 384-bit [`Wide`] range.
    #[must_use]
    pub fn from_dyadic(dyadic: Dyadic) -> Option<Self> {
        if dyadic.exponent() >= 0 {
            dyadic.scaled_wide(0).map(Self::from_integer)
        } else {
            let shift = dyadic.exponent().unsigned_abs();
            Self::new(Wide::from_i64(dyadic.mantissa()), Wide::ONE.shl(shift)?)
        }
    }

    /// Converts a finite IEEE-754 `f64` into its exact [`Value`], returning `None` for
    /// non-finite inputs or exponents outside the 384-bit [`Wide`] range.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        Dyadic::from_f64(value).and_then(Self::from_dyadic)
    }

    /// Finds the smallest-denominator continued-fraction convergent `p / q` of `target` with
    /// `1 <= q <= max_denom` satisfying the exact cross-multiplied inequality
    /// `|p - q * target| <= abs_tol * q` within at most `max_steps` Euclidean steps.
    ///
    /// Uses only exact integer arithmetic over [`Wide`] and [`Vast`]; returns `None` when
    /// `abs_tol` is negative or no convergent within `max_denom` and `max_steps` meets the bound.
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
        let abs_target = target.checked_abs()?;
        if abs_target <= *abs_tol {
            return Some(Self::ZERO);
        }

        let max_d = Wide::from_i128(i128::from(max_denom.get()));
        let t_num = Vast::from_wide(&abs_target.numerator());
        let t_den = Vast::from_wide(&abs_target.denominator());
        let tol_num = Vast::from_wide(&abs_tol.numerator());
        let tol_den = Vast::from_wide(&abs_tol.denominator());

        let mut rem_num = abs_target.numerator();
        let mut rem_den = abs_target.denominator();
        let mut p_prev = Wide::ZERO;
        let mut p_curr = Wide::ONE;
        let mut q_prev = Wide::ONE;
        let mut q_curr = Wide::ZERO;

        for _ in 0..max_steps.get() {
            if rem_den.is_zero() {
                break;
            }
            let (quot, rem) = rem_num.div_rem(&rem_den)?;
            let Some(p_next) = quot
                .checked_mul(&p_curr)
                .and_then(|t| t.checked_add(&p_prev))
            else {
                break;
            };
            let Some(q_next) = quot
                .checked_mul(&q_curr)
                .and_then(|t| t.checked_add(&q_prev))
            else {
                break;
            };
            if q_next > max_d {
                break;
            }
            p_prev = p_curr;
            p_curr = p_next;
            q_prev = q_curr;
            q_curr = q_next;

            if convergent_within_tol(&p_curr, &q_curr, &t_num, &t_den, &tol_num, &tol_den)? {
                let signed_p = if negative {
                    p_curr.checked_neg()?
                } else {
                    p_curr
                };
                return Self::new(signed_p, q_curr);
            }
            rem_num = rem_den;
            rem_den = rem;
        }
        None
    }

    /// Converts without loss to an arbitrary-precision [`Rational`](crate::rational::Rational).
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn to_rational(&self) -> crate::rational::Rational {
        crate::rational::Rational::from_reduced(
            self.numerator().to_bigint(),
            self.denominator().to_bigint(),
        )
    }

    /// Narrows a [`Rational`](crate::rational::Rational) to [`Value`], returning `None` when
    /// the reduced numerator or denominator falls outside the 384-bit [`Wide`] range.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn from_rational(value: &crate::rational::Rational) -> Option<Self> {
        let numerator = Wide::from_bigint(&value.numerator())?;
        let denominator = Wide::from_bigint(&value.denominator())?;
        Some(Self {
            ratio: Fraction::from_reduced(numerator, denominator),
        })
    }

    /// The reduced numerator, which carries the sign.
    #[must_use]
    pub const fn numerator(&self) -> Wide {
        *self.ratio.numerator()
    }

    /// The reduced, positive denominator.
    #[must_use]
    pub const fn denominator(&self) -> Wide {
        *self.ratio.denominator()
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.ratio.is_zero()
    }

    /// Whether the value is strictly greater than zero.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.is_negative() && !self.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.ratio.is_negative()
    }

    /// Whether the value is an integer.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.denominator() == Wide::ONE
    }

    /// Greatest integer at most `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn floor(&self) -> Option<Wide> {
        self.ratio.floor()
    }

    /// Least integer at least `self`. A positive denominator keeps it in range, so this is always
    /// `Some`.
    #[must_use]
    pub fn ceil(&self) -> Option<Wide> {
        self.ratio.ceil()
    }

    /// Returns `self + other`, or `None` when the result or the numerator over the least common
    /// denominator is out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_add(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `self - other`, under the same range conditions as [`Value::checked_add`] with
    /// `-other`.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_sub(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `self * other`, or `None` when the result is out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_mul(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `1 / self`, or `None` when `self` is zero or a reduced part is out of range.
    #[must_use]
    pub fn checked_recip(&self) -> Option<Self> {
        self.ratio.checked_recip().map(|ratio| Self { ratio })
    }

    /// Returns `self / other`, or `None` when `other` is zero or the reciprocal of `other` or the
    /// result is out of range.
    #[must_use]
    pub fn checked_div(&self, other: &Self) -> Option<Self> {
        self.ratio
            .checked_div(&other.ratio)
            .map(|ratio| Self { ratio })
    }

    /// Returns `-self`, or `None` when the numerator is [`Wide::MIN`].
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        self.ratio.checked_neg().map(|ratio| Self { ratio })
    }

    /// Returns `|self|`, or `None` when the numerator is [`Wide::MIN`].
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        self.ratio.checked_abs().map(|ratio| Self { ratio })
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<i128> for Value {
    fn from(value: i128) -> Self {
        Self::from_i128(value)
    }
}

impl From<Wide> for Value {
    fn from(value: Wide) -> Self {
        Self::from_integer(value)
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl TryFrom<&crate::rational::Rational> for Value {
    type Error = crate::rational::Error;

    fn try_from(value: &crate::rational::Rational) -> Result<Self, Self::Error> {
        Self::from_rational(value).ok_or(crate::rational::Error::OutOfRange)
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl TryFrom<crate::rational::Rational> for Value {
    type Error = crate::rational::Error;

    fn try_from(value: crate::rational::Rational) -> Result<Self, Self::Error> {
        Self::try_from(&value)
    }
}

/// Checks `|p * t_den - q * t_num| * tol_den <= tol_num * q * t_den` exactly in [`Vast`].
fn convergent_within_tol(
    p: &Wide,
    q: &Wide,
    t_num: &Vast,
    t_den: &Vast,
    tol_num: &Vast,
    tol_den: &Vast,
) -> Option<bool> {
    let p_vast = Vast::from_wide(p);
    let q_vast = Vast::from_wide(q);
    let lhs = p_vast
        .checked_mul(t_den)?
        .checked_sub(&q_vast.checked_mul(t_num)?)?
        .checked_abs()?
        .checked_mul(tol_den)?;
    let rhs = tol_num.checked_mul(&q_vast)?.checked_mul(t_den)?;
    Some(lhs <= rhs)
}

impl fmt::Display for Value {
    /// Writes `numerator/denominator`, or the numerator alone for an integer.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.ratio, formatter)
    }
}

#[cfg(test)]
mod tests;
