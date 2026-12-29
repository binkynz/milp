//! Opaque canonical [`CertValue`] scalar with automatic 384-bit [`Value`] to [`Rational`]
//! widening under `feature = "bigint"`, plus slice/vector narrowing and lifting helpers.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use milp_core::index::{IndexVec, Key};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use crate::types::Error;

/// Canonical exact certificate scalar backed by 384-bit [`Value`], widening to
/// [`milp_exact::Rational`] when `feature = "bigint"` is enabled.
///
/// The internal representation is private and always normalized to `Small` whenever the reduced
/// fraction fits in 384-bit [`Value`], so [`Eq`], [`Ord`], and [`Hash`] are strictly consistent.
#[derive(Clone, Debug)]
pub struct CertValue(Repr);

#[derive(Clone, Debug)]
enum Repr {
    Small(Value),
    #[cfg(feature = "bigint")]
    Big(Rational),
}

impl CertValue {
    /// Additive identity (`0`).
    pub const ZERO: Self = Self(Repr::Small(Value::ZERO));
    /// Multiplicative identity (`1`).
    pub const ONE: Self = Self(Repr::Small(Value::ONE));

    /// Wraps an `i64` exactly.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self(Repr::Small(Value::from_i64(value)))
    }

    /// Wraps a 384-bit [`Value`].
    #[must_use]
    pub const fn from_value(value: Value) -> Self {
        Self(Repr::Small(value))
    }

    /// Wraps a [`Rational`], normalizing into the inline 384-bit representation when it fits.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn from_rational(value: Rational) -> Self {
        match Value::from_rational(&value) {
            Some(small) => Self(Repr::Small(small)),
            None => Self(Repr::Big(value)),
        }
    }

    /// Converts back to [`Value`], returning `None` if outside 384-bit range.
    #[must_use]
    pub const fn to_value(&self) -> Option<Value> {
        match self.0 {
            Repr::Small(v) => Some(v),
            #[cfg(feature = "bigint")]
            Repr::Big(_) => None,
        }
    }

    /// Converts losslessly to arbitrary-precision [`Rational`].
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn to_rational(&self) -> Rational {
        match &self.0 {
            Repr::Small(v) => v.to_rational(),
            Repr::Big(r) => r.clone(),
        }
    }

    /// Returns `true` when `self == 0`.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match &self.0 {
            Repr::Small(v) => v.is_zero(),
            #[cfg(feature = "bigint")]
            Repr::Big(r) => r.is_zero(),
        }
    }

    /// Returns `true` when `self < 0`.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        match &self.0 {
            Repr::Small(v) => v.is_negative(),
            #[cfg(feature = "bigint")]
            Repr::Big(r) => r.is_negative(),
        }
    }

    /// Returns `true` when `self > 0`.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        match &self.0 {
            Repr::Small(v) => v.is_positive(),
            #[cfg(feature = "bigint")]
            Repr::Big(r) => r.is_positive(),
        }
    }

    /// Returns `-self`, or `None` on 384-bit overflow without `bigint`.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        match &self.0 {
            Repr::Small(v) => {
                if let Some(res) = v.checked_neg() {
                    return Some(Self(Repr::Small(res)));
                }
                #[cfg(feature = "bigint")]
                return Some(Self::from_rational(-v.to_rational()));
                #[cfg(not(feature = "bigint"))]
                None
            }
            #[cfg(feature = "bigint")]
            Repr::Big(r) => Some(Self::from_rational(-r)),
        }
    }

    /// Returns `|self|`, or `None` on 384-bit overflow without `bigint`.
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        if self.is_negative() {
            self.checked_neg()
        } else {
            Some(self.clone())
        }
    }

    /// Returns `self + other`, escalating to [`Rational`] under `feature = "bigint"`.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        self.binary_op(
            other,
            Value::checked_add,
            #[cfg(feature = "bigint")]
            |a, b| Some(a + b),
        )
    }

    /// Returns `self - other`, escalating to [`Rational`] under `feature = "bigint"`.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        self.binary_op(
            other,
            Value::checked_sub,
            #[cfg(feature = "bigint")]
            |a, b| Some(a - b),
        )
    }

    /// Returns `self * other`, escalating to [`Rational`] under `feature = "bigint"`.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        self.binary_op(
            other,
            Value::checked_mul,
            #[cfg(feature = "bigint")]
            |a, b| Some(a * b),
        )
    }

    /// Returns `self / other`, returning `None` on division by zero or overflow without `bigint`.
    #[must_use]
    pub fn checked_div(&self, other: &Self) -> Option<Self> {
        self.binary_op(
            other,
            Value::checked_div,
            #[cfg(feature = "bigint")]
            |a, b| (a / b).ok(),
        )
    }

    /// Attempts a fast 384-bit [`Value`] computation, escalating to [`Rational`] strictly on
    /// `None` input or [`Error::ExactOverflow`] under `feature = "bigint"`.
    pub(crate) fn escalate<T>(
        small_attempt: impl FnOnce() -> Result<Option<Result<T, Error>>, Error>,
        #[cfg(feature = "bigint")] big_attempt: impl FnOnce() -> Result<T, Error>,
    ) -> Result<T, Error> {
        if let Some(res) = small_attempt()? {
            match res {
                Ok(val) => return Ok(val),
                Err(Error::ExactOverflow) => {}
                Err(err) => return Err(err),
            }
        }
        #[cfg(feature = "bigint")]
        {
            big_attempt()
        }
        #[cfg(not(feature = "bigint"))]
        {
            Err(Error::ExactOverflow)
        }
    }

    pub(super) fn narrow_slice(values: &[Self]) -> Option<Vec<Value>> {
        values.iter().map(Self::to_value).collect()
    }

    pub(crate) fn narrow_vec<K: Key>(
        values: &IndexVec<K, Self>,
    ) -> Result<Option<IndexVec<K, Value>>, Error> {
        let mut out = IndexVec::with_capacity(values.len());
        for (_, val) in values.iter() {
            let Some(small) = val.to_value() else {
                return Ok(None);
            };
            let _ = out.push(small)?;
        }
        Ok(Some(out))
    }

    pub(crate) fn narrow_pairs<K: Copy>(pairs: &[(K, Self)]) -> Option<Vec<(K, Value)>> {
        pairs
            .iter()
            .map(|&(k, ref v)| v.to_value().map(|s| (k, s)))
            .collect()
    }

    #[cfg(feature = "bigint")]
    pub(crate) fn lift_vec<K: Key>(
        values: &IndexVec<K, Self>,
    ) -> Result<IndexVec<K, Rational>, Error> {
        let mut out = IndexVec::with_capacity(values.len());
        for (_, val) in values.iter() {
            let _ = out.push(val.to_rational())?;
        }
        Ok(out)
    }

    #[cfg(feature = "bigint")]
    pub(crate) fn lift_pairs<K: Copy>(pairs: &[(K, Self)]) -> Vec<(K, Rational)> {
        pairs
            .iter()
            .map(|&(k, ref v)| (k, v.to_rational()))
            .collect()
    }

    fn binary_op(
        &self,
        other: &Self,
        small_op: impl FnOnce(&Value, &Value) -> Option<Value>,
        #[cfg(feature = "bigint")] big_op: impl FnOnce(&Rational, &Rational) -> Option<Rational>,
    ) -> Option<Self> {
        if let (Repr::Small(a), Repr::Small(b)) = (&self.0, &other.0)
            && let Some(res) = small_op(a, b)
        {
            return Some(Self(Repr::Small(res)));
        }
        #[cfg(feature = "bigint")]
        {
            big_op(&self.to_rational(), &other.to_rational()).map(Self::from_rational)
        }
        #[cfg(not(feature = "bigint"))]
        {
            None
        }
    }
}

impl Default for CertValue {
    fn default() -> Self {
        Self::ZERO
    }
}
impl PartialEq for CertValue {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for CertValue {}
impl PartialOrd for CertValue {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CertValue {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.0, &other.0) {
            (Repr::Small(a), Repr::Small(b)) => a.cmp(b),
            #[cfg(feature = "bigint")]
            _ => self.to_rational().cmp(&other.to_rational()),
        }
    }
}
impl Hash for CertValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            Repr::Small(v) => {
                0_u8.hash(state);
                v.hash(state);
            }
            #[cfg(feature = "bigint")]
            Repr::Big(r) => {
                1_u8.hash(state);
                r.hash(state);
            }
        }
    }
}
impl fmt::Display for CertValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(v) => fmt::Display::fmt(v, f),
            #[cfg(feature = "bigint")]
            Repr::Big(r) => fmt::Display::fmt(r, f),
        }
    }
}
impl From<i64> for CertValue {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}
impl From<Value> for CertValue {
    fn from(value: Value) -> Self {
        Self::from_value(value)
    }
}
#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl From<Rational> for CertValue {
    fn from(value: Rational) -> Self {
        Self::from_rational(value)
    }
}
