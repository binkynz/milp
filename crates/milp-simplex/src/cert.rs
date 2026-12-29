//! Rank-4 exact verification, rational reconstruction, exact basis linear solves, and
//! self-checking LP proof certificates.
//!
//! Public verifiers execute one generic kernel over [`milp_exact::ExactScalar`]: 384-bit
//! [`Value`] is attempted first, escalating to [`milp_exact::Rational`] (under `feature = "bigint"`)
//! only on overflow or when an input already requires arbitrary precision.

mod recon;
mod solve;
#[cfg(test)]
mod tests;
mod value;
mod verify;

use std::num::{NonZeroU32, NonZeroU64};

use milp_core::index::IndexVec;
use milp_exact::ExactScalar;
#[cfg(feature = "bigint")]
use milp_exact::Rational;
use milp_exact::dyadic::Dyadic;
use milp_exact::value::Value;

#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public re-export name at crate root"
)]
pub use self::recon::{ReconMode, reconstruct_f64_cert};
pub use self::solve::{solve_basis_exact, solve_basis_pair, solve_farkas_basis};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical certificate scalar name exported at crate root"
)]
pub use self::value::CertValue;
#[cfg(feature = "bigint")]
pub(crate) use self::value::{lift_pairs_big, lift_vec_big};
pub(crate) use self::value::{narrow_pairs, narrow_vec};
pub use self::verify::{exact_objective, exact_residuals};
use crate::lp::WorkingView;
use crate::types::{Error, LpCol, LpRow};

/// Crate-private extension trait over [`ExactScalar`] powering generic verification and CF
/// reconstruction without duplicating `Value` vs `Rational` code paths.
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
pub struct ExactResiduals {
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
    pub fn is_primal_feasible(&self) -> bool {
        self.max_primal_violation.is_zero()
    }
    /// Returns `true` when every dual sign condition holds exactly.
    #[must_use]
    pub fn is_dual_feasible(&self) -> bool {
        self.max_dual_violation.is_zero()
    }
    /// Returns `true` when primal feasibility, dual feasibility, and zero duality gap hold.
    #[must_use]
    pub fn is_optimal(&self) -> bool {
        self.is_primal_feasible() && self.is_dual_feasible() && self.duality_gap.is_zero()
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
            return Err(Error::InvalidCertificate("primal feasibility violated"));
        }
        if !residuals.is_dual_feasible() {
            return Err(Error::InvalidCertificate("dual feasibility violated"));
        }
        if !residuals.duality_gap.is_zero() {
            return Err(Error::InvalidCertificate("duality gap is nonzero"));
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
            return Err(Error::InvalidCertificate("objective value mismatch"));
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
            return Err(Error::InvalidCertificate("farkas margin mismatch"));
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
            return Err(Error::InvalidCertificate(
                "unbounded objective rate mismatch",
            ));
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
}
