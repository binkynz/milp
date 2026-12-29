//! Opaque exact scalar returned by presolve terminal outcomes and generic postsolve scalar trait.

use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

use milp_exact::ExactScalar;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use crate::types::Error;

/// Opaque exact scalar returned by presolve terminal outcomes without depending on the
/// certification tier.
///
/// The internal representation is private and always normalizes values fitting in 384-bit
/// [`Value`] to the inline form, keeping [`Eq`], [`Ord`], and [`Hash`] strictly consistent.
#[derive(Clone, Debug)]
pub struct ExactVal(ExactValRepr);

#[derive(Clone, Debug)]
enum ExactValRepr {
    Small(Value),
    #[cfg(feature = "bigint")]
    Big(Rational),
}

impl ExactVal {
    /// Exact zero.
    pub const ZERO: Self = Self(ExactValRepr::Small(Value::ZERO));
    /// Exact one.
    pub const ONE: Self = Self(ExactValRepr::Small(Value::ONE));

    /// Wraps an `i64` exactly.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self(ExactValRepr::Small(Value::from_i64(value)))
    }

    /// Wraps a 384-bit [`Value`].
    #[must_use]
    pub const fn from_value(value: Value) -> Self {
        Self(ExactValRepr::Small(value))
    }

    /// Wraps a [`Rational`], normalizing to the inline 384-bit form when it fits.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn from_rational(value: Rational) -> Self {
        match Value::from_rational(&value) {
            Some(small) => Self(ExactValRepr::Small(small)),
            None => Self(ExactValRepr::Big(value)),
        }
    }

    /// Converts back to [`Value`], returning `None` if outside 384-bit range.
    #[must_use]
    pub const fn to_value(&self) -> Option<Value> {
        match self.0 {
            ExactValRepr::Small(v) => Some(v),
            #[cfg(feature = "bigint")]
            ExactValRepr::Big(_) => None,
        }
    }

    /// Converts losslessly to arbitrary-precision [`Rational`].
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn to_rational(&self) -> Rational {
        match &self.0 {
            ExactValRepr::Small(v) => v.to_rational(),
            ExactValRepr::Big(r) => r.clone(),
        }
    }

    /// Returns `true` when `self == 0`.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match &self.0 {
            ExactValRepr::Small(v) => v.is_zero(),
            #[cfg(feature = "bigint")]
            ExactValRepr::Big(r) => r.is_zero(),
        }
    }

    #[cfg_attr(
        feature = "bigint",
        expect(
            clippy::unnecessary_wraps,
            reason = "without bigint, negating Value::MIN returns Error::ExactOverflow"
        )
    )]
    pub(super) fn negate(&self) -> Result<Self, Error> {
        match &self.0 {
            #[cfg(feature = "bigint")]
            ExactValRepr::Small(v) => Ok(v
                .checked_neg()
                .map_or_else(|| Self::from_rational(-v.to_rational()), Self::from_value)),
            #[cfg(not(feature = "bigint"))]
            ExactValRepr::Small(v) => v
                .checked_neg()
                .map(Self::from_value)
                .ok_or(Error::ExactOverflow),
            #[cfg(feature = "bigint")]
            ExactValRepr::Big(r) => Ok(Self(ExactValRepr::Big(-r.clone()))),
        }
    }
}

impl PartialEq for ExactVal {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for ExactVal {}

impl PartialOrd for ExactVal {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ExactVal {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (ExactValRepr::Small(a), ExactValRepr::Small(b)) => a.cmp(b),
            #[cfg(feature = "bigint")]
            _ => self.to_rational().cmp(&other.to_rational()),
        }
    }
}

impl Hash for ExactVal {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            ExactValRepr::Small(v) => {
                0_u8.hash(state);
                v.hash(state);
            }
            #[cfg(feature = "bigint")]
            ExactValRepr::Big(r) => {
                1_u8.hash(state);
                r.hash(state);
            }
        }
    }
}

/// Exact ordered scalar interface driving generic postsolve without duplicating `Value` vs
/// `Rational` implementations.
pub trait PostsolveScalar: ExactScalar + Ord {
    /// Converts an `i64` exactly.
    fn from_i64(value: i64) -> Self;
    /// Converts `self` into [`ExactVal`].
    fn into_exact_val(self) -> ExactVal;
}

impl PostsolveScalar for Value {
    fn from_i64(value: i64) -> Self {
        Self::from_i64(value)
    }

    fn into_exact_val(self) -> ExactVal {
        ExactVal::from_value(self)
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl PostsolveScalar for Rational {
    fn from_i64(value: i64) -> Self {
        Self::from(value)
    }

    fn into_exact_val(self) -> ExactVal {
        ExactVal::from_rational(self)
    }
}
