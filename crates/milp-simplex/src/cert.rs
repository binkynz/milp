//! Rank-2 exact verification, rational reconstruction, exact basis linear solves, and
//! self-checking LP proof certificates.
//!
//! Public verifiers execute one generic kernel over [`milp_exact::ExactScalar`]: 384-bit
//! [`Value`] is attempted first, escalating to [`milp_exact::Rational`] (under `feature = "bigint"`)
//! only on overflow or when an input already requires arbitrary precision.

mod recon;
mod solve;
#[cfg(test)]
mod tests;
pub(crate) mod value;
mod verify;

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::coord::{LpCol, LpRow};
use milp_core::index::IndexVec;
use milp_exact::ExactScalar;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

pub(crate) use self::recon::{ReconMode, reconstruct_f64_cert};
pub(crate) use self::solve::{
    solve_basis_exact, solve_basis_pair, solve_basis_transpose_exact, solve_farkas_basis,
};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public type name re-exported at crate root and crate::cert"
)]
pub use self::value::CertValue;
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
        self::recon::bigint_convergent_exact(target, max_denom, abs_tol, max_steps)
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
