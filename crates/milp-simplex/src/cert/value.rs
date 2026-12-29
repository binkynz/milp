//! Re-export of [`milp_exact::CertValue`] plus `milp-simplex`-local escalation and collection
//! helpers.

use milp_core::index::{IndexVec, Key};
pub use milp_exact::CertValue;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::value::Value;

use crate::types::Error;

/// Attempts a fast 384-bit [`Value`] computation, escalating to [`Rational`] strictly on
/// `None` input or [`Error::ExactOverflow`] under `feature = "bigint"`.
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub under unreachable_pub"
)]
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

/// Narrows every element of an [`IndexVec`] into 384-bit [`Value`]s when all fit.
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub under unreachable_pub"
)]
pub(crate) fn narrow_vec<K: Key>(
    values: &IndexVec<K, CertValue>,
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

/// Narrows every pair value into a 384-bit [`Value`] when all fit.
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub under unreachable_pub"
)]
pub(crate) fn narrow_pairs<K: Copy>(pairs: &[(K, CertValue)]) -> Option<Vec<(K, Value)>> {
    pairs
        .iter()
        .map(|&(k, ref v)| v.to_value().map(|s| (k, s)))
        .collect()
}

/// Losslessly lifts every element of an [`IndexVec`] into [`Rational`].
#[cfg(feature = "bigint")]
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub under unreachable_pub"
)]
pub(crate) fn lift_vec<K: Key>(
    values: &IndexVec<K, CertValue>,
) -> Result<IndexVec<K, Rational>, Error> {
    let mut out = IndexVec::with_capacity(values.len());
    for (_, val) in values.iter() {
        let _ = out.push(val.to_rational())?;
    }
    Ok(out)
}

/// Losslessly lifts every pair value into [`Rational`].
#[cfg(feature = "bigint")]
#[expect(
    clippy::redundant_pub_crate,
    reason = "pub(crate) module cannot use pub under unreachable_pub"
)]
pub(crate) fn lift_pairs<K: Copy>(pairs: &[(K, CertValue)]) -> Vec<(K, Rational)> {
    pairs
        .iter()
        .map(|&(k, ref v)| (k, v.to_rational()))
        .collect()
}
