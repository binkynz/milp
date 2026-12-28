//! Exact LP presolve reductions and certificate-preserving postsolve recovery.
//!
//! [`run`] reduces an exact `i64` [`Model`] without floating-point rounding. Whenever
//! [`Outcome::Reduced`] is returned, its reduced model is guaranteed to contain at least
//! one decision variable (`var_count() >= 1`). Empty or trivial models are resolved
//! immediately into certified terminal outcomes.

use milp_core::index::IndexVec;
use milp_exact::value::Value;

use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::slot::Var;

/// Outcome produced by running exact LP presolve on a [`Model`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Outcome {
    /// Model was reduced into a non-empty equivalent LP (`model.var_count() >= 1`).
    Reduced(Reduced),
    /// Presolve proved optimality directly with an exact certificate.
    Optimal(OptimalityCertificate),
    /// Presolve proved primal infeasibility directly with an exact Farkas certificate.
    Infeasible(FarkasCertificate),
    /// Presolve proved unboundedness directly with an exact recession ray certificate.
    Unbounded(UnboundedRayCertificate),
    /// Presolve halted cooperatively before finishing.
    Stopped(StopKind),
}

/// Reduced LP paired with its exact [`Postsolve`] recovery stack.
///
/// Invariant: `self.model.var_count() >= 1`.
#[derive(Clone, Debug)]
pub struct Reduced {
    model: Model,
    postsolve: Postsolve,
}

impl Reduced {
    /// Borrows the reduced LP model.
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Borrows the exact [`Postsolve`] recovery stack.
    #[must_use]
    pub const fn postsolve(&self) -> &Postsolve {
        &self.postsolve
    }

    /// Consumes this bundle into `(reduced_model, postsolve)`.
    #[must_use]
    pub fn into_parts(self) -> (Model, Postsolve) {
        (self.model, self.postsolve)
    }
}

/// Opaque exact reduction stack mapping reduced-model certificates back to the original [`Model`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Postsolve {
    original_vars: usize,
    original_rows: usize,
}

impl Postsolve {
    /// Lifts and re-certifies an optimal certificate from the reduced model onto `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_optimal(
        &self,
        _original: &Model,
        _cert: &OptimalityCertificate,
    ) -> Result<OptimalityCertificate, Error> {
        let _ = (self.original_vars, self.original_rows);
        Err(Error::NumericalFailure {
            stage: "presolve_recover_optimal_pending",
        })
    }

    /// Lifts and re-certifies a Farkas infeasibility certificate onto `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_infeasible(
        &self,
        _original: &Model,
        _cert: &FarkasCertificate,
    ) -> Result<FarkasCertificate, Error> {
        Err(Error::NumericalFailure {
            stage: "presolve_recover_infeasible_pending",
        })
    }

    /// Lifts a reduced feasible base point and improving recession ray onto `original`,
    /// certifying the recovered ray directly on `original`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if dimensions disagree or exact verification fails.
    pub fn recover_unbounded(
        &self,
        _original: &Model,
        _reduced_base: &IndexVec<Var, Value>,
        _reduced_ray: &UnboundedRayCertificate,
    ) -> Result<UnboundedRayCertificate, Error> {
        Err(Error::NumericalFailure {
            stage: "presolve_recover_unbounded_pending",
        })
    }
}

/// Runs exact LP presolve reductions on `model`.
///
/// # Errors
///
/// Returns [`Error`] on invalid model state or internal invariant violations.
pub fn run(_model: &Model, _control: &mut RunControl<'_>) -> Result<Outcome, Error> {
    Err(Error::NumericalFailure {
        stage: "presolve_pending",
    })
}
