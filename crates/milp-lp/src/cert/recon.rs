//! Exact continued-fraction convergent and dyadic rational reconstruction from finite `f64` values.

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::index::{IndexVec, Key};
use milp_core::units::{NonNegFiniteF64, non_neg_finite_f64};
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

use super::{CertScalar, CertValue};

const DEFAULT_MAX_DENOM: NonZeroU64 = NonZeroU64::MIN.saturating_add(99_999_999);
const DEFAULT_CF_TOL: NonNegFiniteF64 = non_neg_finite_f64!(1e-9);
const ZERO_SNAP_TOL: NonNegFiniteF64 = non_neg_finite_f64!(1e-13);
const MAX_CF_MAG: f64 = 1e18;
const MAX_CF_STEPS: NonZeroU32 = NonZeroU32::MIN.saturating_add(63);

/// Mode converting a finite `f64` candidate into an exact scalar.
///
/// Both modes snap magnitudes `<= 1e-13` directly to exact zero; [`Self::Rational`] also accepts
/// `0` whenever `|value| <= 1e-9 * (1 + |value|)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ReconMode {
    /// Small-denominator continued-fraction convergent reconstruction with exact dyadic fallback.
    #[default]
    Rational,
    /// Exact IEEE-754 dyadic decoding, snapping values with `|value| <= 1e-13` to exact zero.
    Dyadic,
}

impl ReconMode {
    #[must_use]
    fn reconstruct_cf<S: CertScalar>(
        value: f64,
        max_denom: NonZeroU64,
        rel_tol: NonNegFiniteF64,
        max_steps: NonZeroU32,
    ) -> Option<S> {
        if !value.is_finite() {
            return None;
        }
        let abs_val = value.abs();
        if abs_val.total_cmp(&ZERO_SNAP_TOL.get()).is_le() {
            return Some(S::zero());
        }
        if abs_val.total_cmp(&MAX_CF_MAG).is_gt() {
            return None;
        }
        let target = S::from_f64(value)?;
        let abs_tol = S::from_f64(rel_tol.get() * (1.0 + abs_val))?;
        S::convergent_within_tol(&target, max_denom, &abs_tol, max_steps)
    }

    #[must_use]
    fn reconstruct_dyadic<S: CertScalar>(value: f64, zero_snap_tol: NonNegFiniteF64) -> Option<S> {
        if !value.is_finite() {
            return None;
        }
        if value.abs().total_cmp(&zero_snap_tol.get()).is_le() {
            Some(S::zero())
        } else {
            Dyadic::from_f64(value).and_then(S::from_dyadic)
        }
    }

    #[must_use]
    pub(super) fn reconstruct_f64<S: CertScalar>(self, value: f64) -> Option<S> {
        match self {
            Self::Rational => {
                Self::reconstruct_cf::<S>(value, DEFAULT_MAX_DENOM, DEFAULT_CF_TOL, MAX_CF_STEPS)
                    .or_else(|| Self::reconstruct_dyadic::<S>(value, ZERO_SNAP_TOL))
            }
            Self::Dyadic => Self::reconstruct_dyadic::<S>(value, ZERO_SNAP_TOL),
        }
    }

    /// Reconstructs a finite `f64` into a [`CertValue`], attempting 384-bit [`Value`] first and
    /// escalating to [`milp_exact::Rational`] when `feature = "bigint"` is enabled.
    #[must_use]
    pub(crate) fn reconstruct_cert(self, value: f64) -> Option<CertValue> {
        if let Some(small) = self.reconstruct_f64::<Value>(value) {
            return Some(CertValue::from_value(small));
        }
        #[cfg(feature = "bigint")]
        {
            self.reconstruct_f64::<Rational>(value)
                .map(CertValue::from_rational)
        }
        #[cfg(not(feature = "bigint"))]
        {
            None
        }
    }

    /// Reconstructs an entire [`IndexVec`] of finite `f64` candidates into [`CertValue`]s under
    /// `self`.
    #[must_use]
    pub(crate) fn reconstruct_vec<K: Key>(
        self,
        values: &IndexVec<K, f64>,
    ) -> Option<IndexVec<K, CertValue>> {
        let mut out = IndexVec::with_capacity(values.len());
        for (_, &v) in values.iter() {
            out.push(self.reconstruct_cert(v)?).ok()?;
        }
        Some(out)
    }
}
