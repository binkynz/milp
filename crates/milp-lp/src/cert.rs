//! Rank-3 exact verification, rational reconstruction, exact basis linear solves, and
//! self-checking LP proof certificates.
//!
//! Public verifiers execute one generic kernel over [`milp_exact::ExactScalar`]: 384-bit
//! [`Value`] is attempted first, escalating to [`milp_exact::Rational`] (under `feature = "bigint"`)
//! only on overflow or when an input already requires arbitrary precision.

mod recon;
mod solve;
#[cfg(test)]
mod tests;
mod verify;

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::clock::StopKind;
use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{IndexVec, Key};
use milp_core::util::total_eq_slice;
pub use milp_exact::CertValue;
use milp_exact::ExactScalar;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

pub(crate) use self::recon::ReconMode;
pub(crate) use self::solve::BasisMatrix;
pub(crate) use self::verify::Verifier;
use crate::error::{CertError, Error};
use crate::lp::{Model, WorkingView};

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
        Self::from_convergent_exact(target, max_denom, abs_tol, max_steps)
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
    /// Verifies `(primal, dual)` exactly against `model` and constructs a certificate.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(
        model: &Model,
        primal: IndexVec<LpCol, CertValue>,
        dual: IndexVec<LpRow, CertValue>,
    ) -> Result<Self, Error> {
        Self::verify_view(WorkingView::from_model(model), primal, dual)
    }

    /// Verifies borrowed `(primal, dual)` against `model` without cloning, returning the exact
    /// objective value.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify_ref(
        model: &Model,
        primal: &IndexVec<LpCol, CertValue>,
        dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<CertValue, Error> {
        Self::verify_view_ref(WorkingView::from_model(model), primal, dual)
    }

    /// Internal overlay-aware variant of [`Self::verify`].
    pub(crate) fn verify_view(
        view: WorkingView<'_>,
        primal: IndexVec<LpCol, CertValue>,
        dual: IndexVec<LpRow, CertValue>,
    ) -> Result<Self, Error> {
        let objective = Self::verify_view_ref(view, &primal, &dual)?;
        Ok(Self {
            primal,
            dual,
            objective,
        })
    }

    /// Internal overlay-aware non-cloning variant of [`Self::verify_ref`].
    pub(crate) fn verify_view_ref(
        view: WorkingView<'_>,
        primal: &IndexVec<LpCol, CertValue>,
        dual: &IndexVec<LpRow, CertValue>,
    ) -> Result<CertValue, Error> {
        let verifier = Verifier::new(view);
        let residuals = verifier.residuals(primal, dual)?;
        if !residuals.is_primal_feasible() {
            return Err(Error::InvalidCertificate(CertError::PrimalInfeasible));
        }
        if !residuals.is_dual_feasible() {
            return Err(Error::InvalidCertificate(CertError::DualInfeasible));
        }
        if !residuals.duality_gap.is_zero() {
            return Err(Error::InvalidCertificate(CertError::NonzeroGap));
        }
        verifier.objective(primal)
    }

    /// Re-verifies this certificate against `model` without cloning.
    /// # Errors
    /// Returns [`Error`] if verification fails against `model`.
    pub fn verify_against(&self, model: &Model) -> Result<(), Error> {
        self.verify_against_view(WorkingView::from_model(model))
    }

    /// Internal overlay-aware non-cloning re-verification.
    pub(crate) fn verify_against_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if Self::verify_view_ref(view, &self.primal, &self.dual)? != self.objective {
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
    /// `objective_index` under `sense` using explicit `row_map` coordinate translation.
    ///
    /// Returns `Ok(None)` if any nonzero row multiplier cannot be mapped by `row_map`.
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if multiplier canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_dual_bound(
        &self,
        objective_index: usize,
        sense: milp_core::domain::ObjSense,
        row_map: impl Fn(LpRow) -> Option<milp_core::coord::OrigRow>,
    ) -> Result<Option<milp_core::proof::DualBound>, milp_core::proof::Error> {
        let mut multipliers = Vec::new();
        for (row, val) in self.dual.iter() {
            if val.is_zero() {
                continue;
            }
            let Some(orig_row) = row_map(row) else {
                return Ok(None);
            };
            let raw = val.to_rational();
            let oriented = match sense {
                milp_core::domain::ObjSense::Minimize => raw,
                milp_core::domain::ObjSense::Maximize => -&raw,
            };
            multipliers.push((orig_row, oriented));
        }
        multipliers.sort_unstable_by_key(|&(row, _)| row);
        milp_core::proof::DualBound::new(objective_index, self.objective.to_rational(), multipliers)
            .map(Some)
    }
}

/// Self-verifying exact Farkas proof of primal infeasibility (`0 >= margin > 0`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasCertificate {
    dual_ray: Vec<(LpRow, CertValue)>,
    margin: CertValue,
}

impl FarkasCertificate {
    /// Verifies sparse `dual_ray` as an exact infeasibility proof against `model`, storing the
    /// canonicalized nonzero sorted ray.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(model: &Model, dual_ray: Vec<(LpRow, CertValue)>) -> Result<Self, Error> {
        Self::verify_view(WorkingView::from_model(model), dual_ray)
    }

    /// Verifies borrowed sparse `dual_ray` against `model` without cloning.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify_ref(model: &Model, dual_ray: &[(LpRow, CertValue)]) -> Result<CertValue, Error> {
        Verifier::new(WorkingView::from_model(model)).verify_farkas(dual_ray)
    }

    /// Internal overlay-aware variant of [`Self::verify`].
    pub(crate) fn verify_view(
        view: WorkingView<'_>,
        dual_ray: Vec<(LpRow, CertValue)>,
    ) -> Result<Self, Error> {
        let dual_ray = Verifier::canonicalize_ray(dual_ray, CertError::DuplicateRow)?;
        let margin = Verifier::new(view).verify_farkas(&dual_ray)?;
        Ok(Self { dual_ray, margin })
    }

    /// Re-verifies this certificate against `model` without cloning.
    /// # Errors
    /// Returns [`Error`] if verification fails against `model`.
    pub fn verify_against(&self, model: &Model) -> Result<(), Error> {
        self.verify_against_view(WorkingView::from_model(model))
    }

    /// Internal overlay-aware non-cloning re-verification.
    pub(crate) fn verify_against_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if Verifier::new(view).verify_farkas(&self.dual_ray)? != self.margin {
            return Err(Error::InvalidCertificate(CertError::FarkasMarginMismatch));
        }
        Ok(())
    }

    /// Canonical sorted nonzero dual ray multipliers.
    #[must_use]
    pub fn dual_ray(&self) -> &[(LpRow, CertValue)] {
        &self.dual_ray
    }
    /// Strictly positive exact contradiction margin.
    #[must_use]
    pub const fn margin(&self) -> &CertValue {
        &self.margin
    }

    /// Converts this sparse Farkas ray into a canonical [`milp_core::proof::Farkas`] certificate
    /// using explicit `row_map` coordinate translation.
    ///
    /// Returns `Ok(None)` if any nonzero row cannot be mapped by `row_map`.
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if multiplier canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_farkas(
        &self,
        row_map: impl Fn(LpRow) -> Option<milp_core::coord::OrigRow>,
    ) -> Result<Option<milp_core::proof::Farkas>, milp_core::proof::Error> {
        let mut multipliers: Vec<(milp_core::coord::OrigRow, Rational)> = Vec::new();
        for (row, val) in &self.dual_ray {
            if val.is_zero() {
                continue;
            }
            let Some(orig_row) = row_map(*row) else {
                return Ok(None);
            };
            multipliers.push((orig_row, val.to_rational()));
        }
        multipliers.sort_unstable_by_key(|&(row, _)| row);
        milp_core::proof::Farkas::new(multipliers).map(Some)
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
    /// Verifies `(base_point, ray)` as an exact unboundedness proof against `model`, storing the
    /// canonicalized nonzero sorted ray.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(
        model: &Model,
        base_point: IndexVec<LpCol, CertValue>,
        ray: Vec<(LpCol, CertValue)>,
    ) -> Result<Self, Error> {
        Self::verify_view(WorkingView::from_model(model), base_point, ray)
    }

    /// Verifies borrowed `(base_point, ray)` against `model` without cloning.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify_ref(
        model: &Model,
        base_point: &IndexVec<LpCol, CertValue>,
        ray: &[(LpCol, CertValue)],
    ) -> Result<CertValue, Error> {
        Verifier::new(WorkingView::from_model(model)).verify_unbounded(base_point, ray)
    }

    /// Internal overlay-aware variant of [`Self::verify`].
    pub(crate) fn verify_view(
        view: WorkingView<'_>,
        base_point: IndexVec<LpCol, CertValue>,
        ray: Vec<(LpCol, CertValue)>,
    ) -> Result<Self, Error> {
        let ray = Verifier::canonicalize_ray(ray, CertError::DuplicateCol)?;
        let objective_rate = Verifier::new(view).verify_unbounded(&base_point, &ray)?;
        Ok(Self {
            base_point,
            ray,
            objective_rate,
        })
    }

    /// Re-verifies this certificate against `model` without cloning.
    /// # Errors
    /// Returns [`Error`] if verification fails against `model`.
    pub fn verify_against(&self, model: &Model) -> Result<(), Error> {
        self.verify_against_view(WorkingView::from_model(model))
    }

    /// Internal overlay-aware non-cloning re-verification.
    pub(crate) fn verify_against_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if Verifier::new(view).verify_unbounded(&self.base_point, &self.ray)? != self.objective_rate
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
    /// Canonical sorted nonzero recession direction entries.
    #[must_use]
    pub fn ray(&self) -> &[(LpCol, CertValue)] {
        &self.ray
    }
    /// Exact objective change per unit step along the ray in the model's original sense.
    #[must_use]
    pub const fn objective_rate(&self) -> &CertValue {
        &self.objective_rate
    }

    /// Converts this sparse recession direction into a canonical [`milp_core::proof::Ray`] using
    /// explicit `col_map` coordinate translation.
    ///
    /// Returns `Ok(None)` if any nonzero column cannot be mapped by `col_map`.
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if step canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_ray(
        &self,
        col_map: impl Fn(LpCol) -> Option<milp_core::coord::OrigCol>,
    ) -> Result<Option<milp_core::proof::Ray>, milp_core::proof::Error> {
        Verifier::map_core_ray(&self.ray, col_map)
    }
}

/// Self-verifying exact dual-infeasibility proof consisting solely of an improving recession ray
/// of the feasible cone (no feasible base point required).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DualFarkasCertificate {
    ray: Vec<(LpCol, CertValue)>,
    objective_rate: CertValue,
}

impl DualFarkasCertificate {
    /// Verifies sparse `ray` as an exact improving recession ray of `model`'s feasible cone,
    /// storing the canonicalized nonzero sorted ray.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify(model: &Model, ray: Vec<(LpCol, CertValue)>) -> Result<Self, Error> {
        Self::verify_view(WorkingView::from_model(model), ray)
    }

    /// Verifies borrowed sparse `ray` against `model` without cloning.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::ExactOverflow`], [`Error::InvalidModel`], or
    /// [`Error::InvalidCertificate`].
    pub fn verify_ref(model: &Model, ray: &[(LpCol, CertValue)]) -> Result<CertValue, Error> {
        Verifier::new(WorkingView::from_model(model)).verify_dual_farkas(ray)
    }

    /// Internal overlay-aware variant of [`Self::verify`].
    pub(crate) fn verify_view(
        view: WorkingView<'_>,
        ray: Vec<(LpCol, CertValue)>,
    ) -> Result<Self, Error> {
        let ray = Verifier::canonicalize_ray(ray, CertError::DuplicateCol)?;
        let objective_rate = Verifier::new(view).verify_dual_farkas(&ray)?;
        Ok(Self {
            ray,
            objective_rate,
        })
    }

    /// Re-verifies this certificate against `model` without cloning.
    /// # Errors
    /// Returns [`Error`] if verification fails against `model`.
    pub fn verify_against(&self, model: &Model) -> Result<(), Error> {
        self.verify_against_view(WorkingView::from_model(model))
    }

    /// Internal overlay-aware non-cloning re-verification.
    pub(crate) fn verify_against_view(&self, view: WorkingView<'_>) -> Result<(), Error> {
        if Verifier::new(view).verify_dual_farkas(&self.ray)? != self.objective_rate {
            return Err(Error::InvalidCertificate(CertError::UnboundedRateMismatch));
        }
        Ok(())
    }

    /// Canonical sorted nonzero recession direction entries.
    #[must_use]
    pub fn ray(&self) -> &[(LpCol, CertValue)] {
        &self.ray
    }
    /// Exact objective change per unit step along the ray in the model's original sense.
    #[must_use]
    pub const fn objective_rate(&self) -> &CertValue {
        &self.objective_rate
    }

    /// Converts this sparse improving recession ray into a canonical [`milp_core::proof::Ray`]
    /// using explicit `col_map` coordinate translation.
    ///
    /// Returns `Ok(None)` if any nonzero column cannot be mapped by `col_map`.
    ///
    /// # Errors
    /// Returns [`milp_core::proof::Error`] if step canonicalization fails.
    #[cfg(feature = "bigint")]
    pub fn to_core_ray(
        &self,
        col_map: impl Fn(LpCol) -> Option<milp_core::coord::OrigCol>,
    ) -> Result<Option<milp_core::proof::Ray>, milp_core::proof::Error> {
        Verifier::map_core_ray(&self.ray, col_map)
    }
}

impl Verifier<'_> {
    fn canonicalize_ray<K: Ord>(
        mut entries: Vec<(K, CertValue)>,
        dup_err: CertError,
    ) -> Result<Vec<(K, CertValue)>, Error> {
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if entries
            .windows(2)
            .any(|pair| pair.first().map(|e| &e.0) == pair.get(1).map(|e| &e.0))
        {
            return Err(Error::InvalidCertificate(dup_err));
        }
        entries.retain(|(_, val)| !val.is_zero());
        Ok(entries)
    }

    #[cfg(feature = "bigint")]
    fn map_core_ray(
        ray: &[(LpCol, CertValue)],
        col_map: impl Fn(LpCol) -> Option<milp_core::coord::OrigCol>,
    ) -> Result<Option<milp_core::proof::Ray>, milp_core::proof::Error> {
        let mut entries: Vec<(milp_core::coord::OrigCol, Rational)> = Vec::new();
        for (col, val) in ray {
            if val.is_zero() {
                continue;
            }
            let Some(orig_col) = col_map(*col) else {
                return Ok(None);
            };
            entries.push((orig_col, val.to_rational()));
        }
        entries.sort_unstable_by_key(|&(col, _)| col);
        milp_core::proof::Ray::new(entries).map(Some)
    }

    /// Attempts 384-bit [`Value`], escalating to [`Rational`] under `feature = "bigint"`.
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
}

/// Terminal or cooperatively stopped outcome returned by [`crate::Session::solve`] and
/// [`crate::solve`].
#[derive(Clone, Debug)]
pub enum LpOutcome {
    /// Exact certified optimal solution.
    Optimal(OptimalityCertificate),
    /// Exact certified Farkas proof of primal infeasibility.
    Infeasible(FarkasCertificate),
    /// Exact certified proof of primal unboundedness.
    Unbounded(UnboundedRayCertificate),
    /// Exact certified improving recession ray proving dual infeasibility without requiring a
    /// feasible base point.
    DualInfeasible(DualFarkasCertificate),
    /// Execution halted cooperatively before reaching a terminal proof.
    Stopped {
        /// Reason execution stopped.
        kind: StopKind,
        /// Exact verified dual bound when an unperturbed dual-feasible iterate exists.
        dual_bound: Option<CertValue>,
        /// Unscaled primal values when all structural entries are finite.
        primal: Option<IndexVec<LpCol, f64>>,
    },
}

impl LpOutcome {
    /// Constructs a validated [`Self::Stopped`] outcome, dropping `primal` if any entry is
    /// non-finite so callers enforce primal finiteness in one place.
    #[must_use]
    pub fn stopped(
        kind: StopKind,
        dual_bound: Option<CertValue>,
        primal: Option<IndexVec<LpCol, f64>>,
    ) -> Self {
        let primal = primal.filter(|vec| vec.as_slice().iter().all(|v| v.is_finite()));
        Self::Stopped {
            kind,
            dual_bound,
            primal,
        }
    }

    /// Returns `true` when `self` carries an exact terminal proof certificate.
    #[must_use]
    pub const fn is_certified_terminal(&self) -> bool {
        matches!(
            self,
            Self::Optimal(_) | Self::Infeasible(_) | Self::Unbounded(_) | Self::DualInfeasible(_)
        )
    }

    /// Optimal exact objective value when `self` is [`Self::Optimal`].
    #[must_use]
    pub const fn objective(&self) -> Option<&CertValue> {
        match self {
            Self::Optimal(cert) => Some(cert.objective()),
            Self::Infeasible(_)
            | Self::Unbounded(_)
            | Self::DualInfeasible(_)
            | Self::Stopped { .. } => None,
        }
    }

    /// Cooperative stop reason when `self` is [`Self::Stopped`].
    #[must_use]
    pub const fn stop_kind(&self) -> Option<StopKind> {
        match self {
            Self::Stopped { kind, .. } => Some(*kind),
            Self::Optimal(_)
            | Self::Unbounded(_)
            | Self::Infeasible(_)
            | Self::DualInfeasible(_) => None,
        }
    }

    fn eq_opt_primal(a: Option<&IndexVec<LpCol, f64>>, b: Option<&IndexVec<LpCol, f64>>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(va), Some(vb)) => total_eq_slice(va.as_slice(), vb.as_slice()),
            (Some(_), None) | (None, Some(_)) => false,
        }
    }
}

impl PartialEq for LpOutcome {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Optimal(a), Self::Optimal(b)) => a == b,
            (Self::Infeasible(a), Self::Infeasible(b)) => a == b,
            (Self::Unbounded(a), Self::Unbounded(b)) => a == b,
            (Self::DualInfeasible(a), Self::DualInfeasible(b)) => a == b,
            (
                Self::Stopped {
                    kind: ka,
                    dual_bound: da,
                    primal: pa,
                },
                Self::Stopped {
                    kind: kb,
                    dual_bound: db,
                    primal: pb,
                },
            ) => ka == kb && da == db && Self::eq_opt_primal(pa.as_ref(), pb.as_ref()),
            (
                Self::Optimal(_)
                | Self::Infeasible(_)
                | Self::Unbounded(_)
                | Self::DualInfeasible(_)
                | Self::Stopped { .. },
                _,
            ) => false,
        }
    }
}
