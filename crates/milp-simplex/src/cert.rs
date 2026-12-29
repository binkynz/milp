//! Rank-2 exact verification, rational reconstruction, exact basis linear solves, and
//! self-checking LP proof certificates.
//!
//! Public verifiers execute one generic kernel over [`milp_exact::ExactScalar`]: 384-bit
//! [`Value`] is attempted first, escalating to [`milp_exact::Rational`] (under `feature = "bigint"`)
//! only on overflow or when an input already requires arbitrary precision.

mod solve;
#[cfg(test)]
mod tests;
pub(crate) mod verify;

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{IndexVec, Key};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public type name re-exported at crate root and crate::cert"
)]
pub use milp_exact::CertValue;
use milp_exact::ExactScalar;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

pub(crate) use self::solve::{
    solve_basis_exact, solve_basis_pair, solve_basis_transpose_exact, solve_farkas_basis,
};
pub(crate) use self::verify::{exact_objective, exact_residuals};
use crate::error::{CertError, Error};
use crate::lp::WorkingView;

/// Crate-private extension trait over [`ExactScalar`] powering generic verification, postsolve,
/// and CF reconstruction without duplicating `Value` vs `Rational` code paths.
pub(crate) trait CertScalar: ExactScalar + Ord {
    fn from_i64(value: i64) -> Self;
    fn from_dyadic(dyadic: Dyadic) -> Option<Self>;
    fn from_f64(value: f64) -> Option<Self>;
    fn checked_abs(&self) -> Option<Self>;
    fn to_cert_value(&self) -> CertValue;
    fn convergent_within_tol(
        target: &Self,
        max_denom: NonZeroU64,
        abs_tol: &Self,
        max_steps: NonZeroU32,
    ) -> Option<Self>;
}

impl CertScalar for Value {
    fn from_i64(value: i64) -> Self {
        Self::from_i64(value)
    }
    fn from_dyadic(dyadic: Dyadic) -> Option<Self> {
        Self::from_dyadic(dyadic)
    }
    fn from_f64(value: f64) -> Option<Self> {
        Self::from_f64(value)
    }
    fn checked_abs(&self) -> Option<Self> {
        Self::checked_abs(self)
    }
    fn to_cert_value(&self) -> CertValue {
        CertValue::from_value(*self)
    }
    fn convergent_within_tol(
        target: &Self,
        max_denom: NonZeroU64,
        abs_tol: &Self,
        max_steps: NonZeroU32,
    ) -> Option<Self> {
        Self::from_convergent_exact(target, max_denom, abs_tol, max_steps)
    }
}

#[cfg(feature = "bigint")]
impl CertScalar for Rational {
    fn from_i64(value: i64) -> Self {
        Self::from(value)
    }
    fn from_dyadic(dyadic: Dyadic) -> Option<Self> {
        Some(Self::from(dyadic))
    }
    fn from_f64(value: f64) -> Option<Self> {
        Self::from_f64_exact(value).ok()
    }
    fn checked_abs(&self) -> Option<Self> {
        Some(self.abs())
    }
    fn to_cert_value(&self) -> CertValue {
        CertValue::from_rational(self.clone())
    }
    fn convergent_within_tol(
        target: &Self,
        max_denom: NonZeroU64,
        abs_tol: &Self,
        max_steps: NonZeroU32,
    ) -> Option<Self> {
        bigint_convergent_exact(target, max_denom, abs_tol, max_steps)
    }
}

/// Exact primal, dual, and minimization-sense duality-gap residual summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExactResiduals {
    /// Maximum exact variable or row bound violation (`>= 0`).
    pub max_primal_violation: CertValue,
    /// Maximum exact dual multiplier or reduced-cost sign violation (`>= 0`).
    pub max_dual_violation: CertValue,
    /// Exact minimization-sense duality gap (`primal_obj_min - dual_obj_min`).
    pub duality_gap: CertValue,
}

impl ExactResiduals {
    /// Returns `true` when every variable and row bound holds exactly.
    #[must_use]
    pub(crate) fn is_primal_feasible(&self) -> bool {
        self.max_primal_violation.is_zero()
    }
    /// Returns `true` when every dual sign condition holds exactly.
    #[must_use]
    pub(crate) fn is_dual_feasible(&self) -> bool {
        self.max_dual_violation.is_zero()
    }
}

/// Self-verifying exact proof of LP optimality.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimalityCertificate {
    primal: IndexVec<LpCol, CertValue>,
    dual: IndexVec<LpRow, CertValue>,
    objective: CertValue,
}

impl OptimalityCertificate {
    /// Verifies `(primal, dual)` exactly against `view` and constructs a certificate.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(
        view: WorkingView<'_>,
        primal: IndexVec<LpCol, CertValue>,
        dual: IndexVec<LpRow, CertValue>,
    ) -> Result<Self, Error> {
        let residuals = exact_residuals(view, &primal, &dual)?;
        if !residuals.is_primal_feasible() {
            return Err(Error::InvalidCertificate(CertError::PrimalInfeasible));
        }
        if !residuals.is_dual_feasible() {
            return Err(Error::InvalidCertificate(CertError::DualInfeasible));
        }
        if !residuals.duality_gap.is_zero() {
            return Err(Error::InvalidCertificate(CertError::NonzeroGap));
        }
        let objective = exact_objective(view, &primal)?;
        Ok(Self {
            primal,
            dual,
            objective,
        })
    }

    /// Re-verifies this certificate against `view`.
    /// # Errors
    /// Returns [`Error`] if verification fails against `view`.
    pub fn verify_against(&self, view: WorkingView<'_>) -> Result<(), Error> {
        let checked = Self::verify(view, self.primal.clone(), self.dual.clone())?;
        if checked.objective != self.objective {
            return Err(Error::InvalidCertificate(CertError::ObjectiveMismatch));
        }
        Ok(())
    }

    /// Exact primal variable values.
    #[must_use]
    pub const fn primal(&self) -> &IndexVec<LpCol, CertValue> {
        &self.primal
    }
    /// Exact dual row multipliers.
    #[must_use]
    pub const fn dual(&self) -> &IndexVec<LpRow, CertValue> {
        &self.dual
    }
    /// Exact optimal objective value in the model's original sense.
    #[must_use]
    pub const fn objective(&self) -> &CertValue {
        &self.objective
    }

    /// Converts this certificate's dual multipliers into a [`milp_core::proof::DualBound`] for
    /// `objective_index` under `sense` (negating minimization-oriented multipliers when
    /// `sense == Maximize`).
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if row ordering or multiplier canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_dual_bound(
        &self,
        objective_index: usize,
        sense: milp_core::domain::ObjSense,
    ) -> Result<milp_core::proof::DualBound, milp_core::proof::Error> {
        let mut multipliers = Vec::new();
        for (row, val) in self.dual.iter() {
            if val.is_zero() {
                continue;
            }
            let raw = val.to_rational();
            let oriented = match sense {
                milp_core::domain::ObjSense::Minimize => raw,
                milp_core::domain::ObjSense::Maximize => -&raw,
            };
            multipliers.push((milp_core::coord::OrigRow::new(row.get()), oriented));
        }
        milp_core::proof::DualBound::new(objective_index, self.objective.to_rational(), multipliers)
    }
}

/// Self-verifying exact Farkas proof of primal infeasibility (`0 >= margin > 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasCertificate {
    dual_ray: Vec<(LpRow, CertValue)>,
    margin: CertValue,
}

impl FarkasCertificate {
    /// Verifies sparse `dual_ray` as an exact infeasibility proof against `view`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(view: WorkingView<'_>, dual_ray: Vec<(LpRow, CertValue)>) -> Result<Self, Error> {
        let margin = self::verify::verify_farkas(view, &dual_ray)?;
        Ok(Self { dual_ray, margin })
    }

    /// Re-verifies this certificate against `view`.
    /// # Errors
    /// Returns [`Error`] if verification fails against `view`.
    pub fn verify_against(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if self::verify::verify_farkas(view, &self.dual_ray)? != self.margin {
            return Err(Error::InvalidCertificate(CertError::FarkasMarginMismatch));
        }
        Ok(())
    }

    /// Sparse nonzero dual ray multipliers.
    #[must_use]
    pub fn dual_ray(&self) -> &[(LpRow, CertValue)] {
        &self.dual_ray
    }
    /// Strictly positive exact contradiction margin.
    #[must_use]
    pub const fn margin(&self) -> &CertValue {
        &self.margin
    }

    /// Converts this sparse Farkas ray into a canonical [`milp_core::proof::Farkas`] certificate.
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if row ordering or multiplier canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_farkas(&self) -> Result<milp_core::proof::Farkas, milp_core::proof::Error> {
        let mut multipliers: Vec<(milp_core::coord::OrigRow, Rational)> = self
            .dual_ray
            .iter()
            .filter(|(_, val)| !val.is_zero())
            .map(|(row, val)| (milp_core::coord::OrigRow::new(row.get()), val.to_rational()))
            .collect();
        multipliers.sort_unstable_by_key(|&(row, _)| row);
        milp_core::proof::Farkas::new(multipliers)
    }
}

/// Self-verifying exact proof of primal unboundedness (feasible point plus recession ray).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnboundedRayCertificate {
    base_point: IndexVec<LpCol, CertValue>,
    ray: Vec<(LpCol, CertValue)>,
    objective_rate: CertValue,
}

impl UnboundedRayCertificate {
    /// Verifies `(base_point, ray)` as an exact unboundedness proof against `view`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(
        view: WorkingView<'_>,
        base_point: IndexVec<LpCol, CertValue>,
        ray: Vec<(LpCol, CertValue)>,
    ) -> Result<Self, Error> {
        let objective_rate = self::verify::verify_unbounded(view, &base_point, &ray)?;
        Ok(Self {
            base_point,
            ray,
            objective_rate,
        })
    }

    /// Re-verifies this certificate against `view`.
    /// # Errors
    /// Returns [`Error`] if verification fails against `view`.
    pub fn verify_against(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if self::verify::verify_unbounded(view, &self.base_point, &self.ray)? != self.objective_rate
        {
            return Err(Error::InvalidCertificate(CertError::UnboundedRateMismatch));
        }
        Ok(())
    }

    /// Exact feasible base point.
    #[must_use]
    pub const fn base_point(&self) -> &IndexVec<LpCol, CertValue> {
        &self.base_point
    }
    /// Sparse nonzero recession direction entries.
    #[must_use]
    pub fn ray(&self) -> &[(LpCol, CertValue)] {
        &self.ray
    }
    /// Exact objective change per unit step along the ray in the model's original sense.
    #[must_use]
    pub const fn objective_rate(&self) -> &CertValue {
        &self.objective_rate
    }

    /// Converts this sparse recession direction into a canonical [`milp_core::proof::Ray`].
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if column ordering or step canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_ray(&self) -> Result<milp_core::proof::Ray, milp_core::proof::Error> {
        let mut entries: Vec<(milp_core::coord::OrigCol, Rational)> = self
            .ray
            .iter()
            .filter(|(_, val)| !val.is_zero())
            .map(|(col, val)| (milp_core::coord::OrigCol::new(col.get()), val.to_rational()))
            .collect();
        entries.sort_unstable_by_key(|&(col, _)| col);
        milp_core::proof::Ray::new(entries)
    }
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

/// Narrows every element of an [`IndexVec`] into 384-bit [`Value`]s when all fit.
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
pub(crate) fn narrow_pairs<K: Copy>(pairs: &[(K, CertValue)]) -> Option<Vec<(K, Value)>> {
    pairs
        .iter()
        .map(|&(k, ref v)| v.to_value().map(|s| (k, s)))
        .collect()
}

/// Losslessly lifts every element of an [`IndexVec`] into [`Rational`].
#[cfg(feature = "bigint")]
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
pub(crate) fn lift_pairs<K: Copy>(pairs: &[(K, CertValue)]) -> Vec<(K, Rational)> {
    pairs
        .iter()
        .map(|&(k, ref v)| (k, v.to_rational()))
        .collect()
}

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
pub(crate) enum ReconMode {
    /// Small-denominator continued-fraction convergent reconstruction with exact dyadic fallback.
    #[default]
    Rational,
    /// Exact IEEE-754 dyadic decoding, snapping values with `|value| <= 1e-13` to exact zero.
    Dyadic,
}

#[must_use]
fn reconstruct_cf<S: CertScalar>(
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
fn reconstruct_dyadic<S: CertScalar>(value: f64, zero_snap_tol: f64) -> Option<S> {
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
fn reconstruct_f64<S: CertScalar>(value: f64, mode: ReconMode) -> Option<S> {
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
pub(crate) fn reconstruct_f64_cert(value: f64, mode: ReconMode) -> Option<CertValue> {
    if let Some(small) = reconstruct_f64::<Value>(value, mode) {
        return Some(CertValue::from_value(small));
    }
    #[cfg(feature = "bigint")]
    {
        reconstruct_f64::<Rational>(value, mode).map(CertValue::from_rational)
    }
    #[cfg(not(feature = "bigint"))]
    {
        None
    }
}

/// Exact integer-loop continued-fraction convergent search over arbitrary-precision
/// [`milp_exact::Rational`].
#[cfg(feature = "bigint")]
fn bigint_convergent_exact(
    target: &Rational,
    max_denom: NonZeroU64,
    abs_tol: &Rational,
    max_steps: NonZeroU32,
) -> Option<Rational> {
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
