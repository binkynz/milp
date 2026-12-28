//! Exact rational values over 384-bit integers.
//!
//! [`Value`] is a [`Fraction`] of [`Wide`] parts: lowest terms, positive denominator, and zero as
//! `0 / 1`, so equality and hashing are structural. Arithmetic is exact and returns `None` when a
//! part leaves the 384-bit range. Comparison is total and never overflows.

use std::fmt;

use crate::dyadic::Dyadic;
use crate::integer::Fraction;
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

    /// Reconstructs a small-denominator [`Value`] approximating finite `value` via bounded
    /// continued fractions within relative tolerance `tol * (1 + |value|)`.
    ///
    /// Snaps magnitudes `<= 1e-13` to [`Value::ZERO`] and returns `None` for non-finite
    /// inputs, non-positive `max_denom`, invalid `tol`, or magnitudes above `1e18`.
    #[must_use]
    pub fn reconstruct_f64(value: f64, max_denom: i64, tol: f64) -> Option<Self> {
        const MAX_CF_STEPS: usize = 64;
        const ZERO_SNAP_TOL: f64 = 1e-13;
        const MAX_CF_MAG: f64 = 1e18;

        if !value.is_finite() || max_denom <= 0 || !tol.is_finite() || tol < 0.0 {
            return None;
        }
        let abs_val = value.abs();
        if abs_val <= ZERO_SNAP_TOL {
            return Some(Self::ZERO);
        }
        if abs_val > MAX_CF_MAG {
            return None;
        }
        let negative = value.is_sign_negative();
        let scale = 1.0 + abs_val;
        let max_d = i128::from(max_denom);

        let mut x = abs_val;
        let mut p_prev = 0_i128;
        let mut p_curr = 1_i128;
        let mut q_prev = 1_i128;
        let mut q_curr = 0_i128;

        for _ in 0..MAX_CF_STEPS {
            let floor_val = x.floor();
            if !(0.0..=MAX_CF_MAG).contains(&floor_val) {
                break;
            }
            let Some(a) = Dyadic::from_f64(floor_val).and_then(|d| d.scaled_i128(0)) else {
                break;
            };
            let Some(p_next) = a.checked_mul(p_curr).and_then(|t| t.checked_add(p_prev)) else {
                break;
            };
            let Some(q_next) = a.checked_mul(q_curr).and_then(|t| t.checked_add(q_prev)) else {
                break;
            };
            if q_next > max_d {
                break;
            }
            p_prev = p_curr;
            p_curr = p_next;
            q_prev = q_curr;
            q_curr = q_next;

            let approx = Wide::from_i128(p_curr).to_f64() / Wide::from_i128(q_curr).to_f64();
            if approx.is_finite() && (approx - abs_val).abs() <= tol * scale {
                let signed_p = if negative {
                    p_curr.checked_neg()?
                } else {
                    p_curr
                };
                return Self::new(Wide::from_i128(signed_p), Wide::from_i128(q_curr));
            }
            let frac = x - floor_val;
            if frac <= ZERO_SNAP_TOL {
                break;
            }
            x = 1.0 / frac;
            if !x.is_finite() || x > MAX_CF_MAG {
                break;
            }
        }

        if q_curr > 0 {
            let approx = Wide::from_i128(p_curr).to_f64() / Wide::from_i128(q_curr).to_f64();
            if approx.is_finite() && (approx - abs_val).abs() <= tol * scale {
                let signed_p = if negative {
                    p_curr.checked_neg()?
                } else {
                    p_curr
                };
                return Self::new(Wide::from_i128(signed_p), Wide::from_i128(q_curr));
            }
        }
        None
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

impl fmt::Display for Value {
    /// Writes `numerator/denominator`, or the numerator alone for an integer.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.ratio, formatter)
    }
}

#[cfg(test)]
mod tests;
