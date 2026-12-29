//! Generic continued-fraction rational reconstruction with exact [`Dyadic`] fallback.

use std::num::{NonZeroU32, NonZeroU64};

use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

use super::{CertScalar, CertValue};

const DEFAULT_MAX_DENOM: u64 = 100_000_000;
const DEFAULT_CF_TOL: f64 = 1e-9;
const ZERO_SNAP_TOL: f64 = 1e-13;
const MAX_CF_MAG: f64 = 1e18;
const MAX_CF_STEPS: u32 = 64;

/// Mode converting a finite `f64` candidate into an exact scalar.
///
/// Both modes snap magnitudes `<= 1e-13` directly to exact zero; [`Self::Rational`] also accepts
/// `0` whenever `|value| <= 1e-9 * (1 + |value|)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ReconMode {
    /// Small-denominator continued-fraction convergent reconstruction with exact dyadic fallback.
    #[default]
    Rational,
    /// Exact IEEE-754 dyadic decoding, snapping values with `|value| <= 1e-13` to exact zero.
    Dyadic,
}

#[must_use]
pub(super) fn reconstruct_cf<S: CertScalar>(
    value: f64,
    max_denom: NonZeroU64,
    rel_tol: f64,
    max_steps: NonZeroU32,
) -> Option<S> {
    if !value.is_finite() || !rel_tol.is_finite() || rel_tol < 0.0 {
        return None;
    }
    let abs_val = value.abs();
    if abs_val.total_cmp(&ZERO_SNAP_TOL).is_le() {
        return Some(S::zero());
    }
    if abs_val.total_cmp(&MAX_CF_MAG).is_gt() {
        return None;
    }
    let target = S::from_f64(value)?;
    let abs_tol = S::from_f64(rel_tol * (1.0 + abs_val))?;
    S::convergent_within_tol(&target, max_denom, &abs_tol, max_steps)
}

#[must_use]
pub(super) fn reconstruct_dyadic<S: CertScalar>(value: f64, zero_snap_tol: f64) -> Option<S> {
    if !value.is_finite() {
        return None;
    }
    if value.abs().total_cmp(&zero_snap_tol).is_le() {
        Some(S::zero())
    } else {
        Dyadic::from_f64(value).and_then(S::from_dyadic)
    }
}

#[must_use]
pub(super) fn reconstruct_f64<S: CertScalar>(value: f64, mode: ReconMode) -> Option<S> {
    match mode {
        ReconMode::Rational => {
            let max_d = NonZeroU64::new(DEFAULT_MAX_DENOM)?;
            let steps = NonZeroU32::new(MAX_CF_STEPS)?;
            reconstruct_cf::<S>(value, max_d, DEFAULT_CF_TOL, steps)
                .or_else(|| reconstruct_dyadic::<S>(value, ZERO_SNAP_TOL))
        }
        ReconMode::Dyadic => reconstruct_dyadic::<S>(value, ZERO_SNAP_TOL),
    }
}

/// Reconstructs a finite `f64` into a [`CertValue`], attempting 384-bit [`Value`] first and
/// escalating to [`milp_exact::Rational`] when `feature = "bigint"` is enabled.
#[must_use]
pub fn reconstruct_f64_cert(value: f64, mode: ReconMode) -> Option<CertValue> {
    if let Some(small) = reconstruct_f64::<Value>(value, mode) {
        return Some(CertValue::from_value(small));
    }
    #[cfg(feature = "bigint")]
    {
        reconstruct_f64::<milp_exact::Rational>(value, mode).map(CertValue::from_rational)
    }
    #[cfg(not(feature = "bigint"))]
    {
        None
    }
}

/// Exact integer-loop continued-fraction convergent search over arbitrary-precision
/// [`milp_exact::Rational`].
#[cfg(feature = "bigint")]
pub(super) fn bigint_convergent_exact(
    target: &milp_exact::Rational,
    max_denom: NonZeroU64,
    abs_tol: &milp_exact::Rational,
    max_steps: NonZeroU32,
) -> Option<milp_exact::Rational> {
    use milp_exact::Rational;
    use milp_exact::integer::Integer;

    if abs_tol.is_negative() {
        return None;
    }
    if target.is_zero() {
        return Some(Rational::ZERO);
    }
    let negative = target.is_negative();
    let abs_target = target.abs();
    if &abs_target <= abs_tol {
        return Some(Rational::ZERO);
    }
    let max_d = Rational::from(i128::from(max_denom.get()))
        .numerator()
        .into_owned();
    let mut rem_num = abs_target.numerator().into_owned();
    let mut rem_den = abs_target.denominator().into_owned();
    let mut p_prev = Rational::ZERO.numerator().into_owned();
    let mut p_curr = Rational::ONE.numerator().into_owned();
    let mut q_prev = p_curr.clone();
    let mut q_curr = p_prev.clone();

    for _ in 0..max_steps.get() {
        let Some((quot, rem)) = rem_num.div_rem(&rem_den) else {
            break;
        };
        let p_next = quot.checked_mul(&p_curr)?.checked_add(&p_prev)?;
        let q_next = quot.checked_mul(&q_curr)?.checked_add(&q_prev)?;
        if q_next > max_d {
            break;
        }
        (p_prev, p_curr) = (p_curr, p_next);
        (q_prev, q_curr) = (q_curr, q_next);
        let candidate = Rational::from_bigints(p_curr.clone(), q_curr.clone()).ok()?;
        if (&candidate - &abs_target).abs() <= *abs_tol {
            return Some(if negative { -candidate } else { candidate });
        }
        (rem_num, rem_den) = (rem_den, rem);
    }
    None
}
