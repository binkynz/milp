//! Exact certificate scalar supporting inline 384-bit [`Value`] and optional
//! arbitrary-precision [`milp_exact::Rational`].

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;
#[cfg(feature = "bigint")]
use milp_exact::wide::Wide;

/// Exact rational scalar stored in a certificate.
///
/// Coordinates fitting in 384 bits live inline in [`CertValue::Small`]; coordinates that
/// exceed 384 bits live in [`CertValue::Big`] when the `bigint` feature is enabled, so
/// default and WebAssembly builds never link `num-bigint`.
#[derive(Clone, Debug)]
pub enum CertValue {
    /// Inline exact 384-bit rational.
    Small(Value),
    /// Exact arbitrary-precision rational used when values exceed 384 bits.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    Big(Rational),
}

impl CertValue {
    /// Canonical zero.
    pub const ZERO: CertValue = CertValue::Small(Value::ZERO);

    /// Canonical one.
    pub const ONE: CertValue = CertValue::Small(Value::ONE);

    /// Wraps an exact 384-bit [`Value`].
    #[must_use]
    pub const fn from_value(value: Value) -> CertValue {
        CertValue::Small(value)
    }

    /// Converts an `i64` into an inline [`CertValue`].
    #[must_use]
    pub fn from_i64(value: i64) -> CertValue {
        CertValue::Small(Value::from_i64(value))
    }

    /// Converts an exact [`Rational`] into its canonical [`CertValue`], narrowing to
    /// [`CertValue::Small`] whenever both reduced parts fit in [`Wide`].
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn from_rational(value: Rational) -> CertValue {
        if let (Some(num), Some(den)) = (
            Wide::from_bigint(&value.numerator()),
            Wide::from_bigint(&value.denominator()),
        ) && let Some(small) = Value::new(num, den)
        {
            return CertValue::Small(small);
        }
        CertValue::Big(value)
    }

    /// Returns this scalar as a 384-bit [`Value`] if it fits.
    #[must_use]
    pub fn as_value(&self) -> Option<Value> {
        match self {
            CertValue::Small(value) => Some(*value),
            #[cfg(feature = "bigint")]
            CertValue::Big(value) => {
                let num = Wide::from_bigint(&value.numerator())?;
                let den = Wide::from_bigint(&value.denominator())?;
                Value::new(num, den)
            }
        }
    }

    /// Converts this scalar losslessly into an arbitrary-precision [`Rational`].
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn to_rational(&self) -> Rational {
        match self {
            CertValue::Small(value) => value.to_rational(),
            CertValue::Big(value) => value.clone(),
        }
    }

    /// Returns `true` when this scalar equals exact zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match self {
            CertValue::Small(value) => value.is_zero(),
            #[cfg(feature = "bigint")]
            CertValue::Big(value) => value.is_zero(),
        }
    }

    /// Returns `true` when this scalar is strictly negative.
    #[must_use]
    pub fn is_negative(&self) -> bool {
        match self {
            CertValue::Small(value) => value.is_negative(),
            #[cfg(feature = "bigint")]
            CertValue::Big(value) => value.is_negative(),
        }
    }

    /// Returns `true` when this scalar is strictly positive.
    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.is_zero() && !self.is_negative()
    }
}

/// Lifts a dense vector of 384-bit [`Value`] scalars into [`CertValue::Small`].
pub(super) fn lift_vec<K: milp_core::index::Key>(
    values: &milp_core::index::IndexVec<K, Value>,
) -> Result<milp_core::index::IndexVec<K, CertValue>, crate::error::Error> {
    Ok(milp_core::index::IndexVec::try_from_iter(
        values.as_slice().iter().copied().map(CertValue::Small),
    )?)
}

/// Narrows a dense vector of [`CertValue`] scalars to 384-bit [`Value`], returning `None`
/// if any entry exceeds 384 bits.
pub(super) fn narrow_vec<K: milp_core::index::Key>(
    values: &milp_core::index::IndexVec<K, CertValue>,
) -> Result<Option<milp_core::index::IndexVec<K, Value>>, crate::error::Error> {
    let mut out = milp_core::index::IndexVec::with_capacity(values.len());
    for (_, val) in values.iter() {
        let Some(small) = val.as_value() else {
            return Ok(None);
        };
        let _ = out.push(small)?;
    }
    Ok(Some(out))
}

/// Lifts sparse `(key, Value)` pairs into `(key, CertValue::Small)`.
pub(super) fn lift_pairs<K: Copy>(pairs: &[(K, Value)]) -> Vec<(K, CertValue)> {
    pairs
        .iter()
        .map(|&(k, v)| (k, CertValue::Small(v)))
        .collect()
}

/// Narrows sparse `(key, CertValue)` pairs to `(key, Value)`, returning `None` if any
/// entry exceeds 384 bits.
pub(super) fn narrow_pairs<K: Copy>(pairs: &[(K, CertValue)]) -> Option<Vec<(K, Value)>> {
    let mut out = Vec::with_capacity(pairs.len());
    for &(k, ref v) in pairs {
        out.push((k, v.as_value()?));
    }
    Some(out)
}

impl Default for CertValue {
    fn default() -> CertValue {
        CertValue::ZERO
    }
}

impl From<Value> for CertValue {
    fn from(value: Value) -> CertValue {
        CertValue::Small(value)
    }
}

#[cfg(feature = "bigint")]
impl From<Rational> for CertValue {
    fn from(value: Rational) -> CertValue {
        CertValue::from_rational(value)
    }
}

impl PartialEq for CertValue {
    fn eq(&self, other: &CertValue) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for CertValue {}

impl PartialOrd for CertValue {
    fn partial_cmp(&self, other: &CertValue) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CertValue {
    fn cmp(&self, other: &CertValue) -> Ordering {
        match (self, other) {
            (CertValue::Small(a), CertValue::Small(b)) => a.cmp(b),
            #[cfg(feature = "bigint")]
            (left, right) => left.to_rational().cmp(&right.to_rational()),
        }
    }
}

impl PartialEq<Value> for CertValue {
    fn eq(&self, other: &Value) -> bool {
        self.cmp(&CertValue::Small(*other)).is_eq()
    }
}

impl PartialEq<CertValue> for Value {
    fn eq(&self, other: &CertValue) -> bool {
        CertValue::Small(*self).cmp(other).is_eq()
    }
}

impl PartialOrd<Value> for CertValue {
    fn partial_cmp(&self, other: &Value) -> Option<Ordering> {
        Some(self.cmp(&CertValue::Small(*other)))
    }
}

impl PartialOrd<CertValue> for Value {
    fn partial_cmp(&self, other: &CertValue) -> Option<Ordering> {
        Some(CertValue::Small(*self).cmp(other))
    }
}

impl Hash for CertValue {
    fn hash<H: Hasher>(&self, state: &mut H) {
        #[cfg(feature = "bigint")]
        {
            self.to_rational().hash(state);
        }
        #[cfg(not(feature = "bigint"))]
        {
            let CertValue::Small(value) = self;
            value.hash(state);
        }
    }
}

impl fmt::Display for CertValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CertValue::Small(value) => fmt::Display::fmt(value, formatter),
            #[cfg(feature = "bigint")]
            CertValue::Big(value) => fmt::Display::fmt(value, formatter),
        }
    }
}
