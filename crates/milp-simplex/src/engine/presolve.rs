//! Exact LP presolve reductions and certificate-preserving postsolve recovery.
//!
//! [`run`] reduces an exact `i64` [`Model`] without floating-point rounding. Whenever
//! [`Outcome::Reduced`] is returned, its reduced model is guaranteed to contain at least
//! one decision variable (`var_count() >= 1`). Empty or trivial models are resolved
//! immediately into certified terminal outcomes.
//!
//! Reductions, each repeated until none applies or the scan effort limit is reached:
//!
//! - rows whose implied activity lies inside their bounds are dropped;
//! - rows whose implied activity meets one bound exactly force their variables;
//! - rows with one open variable become bounds on it, if those bounds are exact `i64`;
//! - bounded rows tighten exact `i64` implied bounds on open variables;
//! - variables whose reduced cost is provably signed from row signs and singleton columns
//!   are fixed at the corresponding finite bound;
//! - free or implied-free singleton columns are eliminated with their sole active row
//!   when exact `i64` objective substitution succeeds;
//! - fixed variables are substituted out, unless a shifted `i64` bound would overflow.
//!
//! # References
//!
//! - E. D. Andersen and K. D. Andersen (1995), "Presolving in linear programming",
//!   *Mathematical Programming*.

mod recovery;
mod reduce;

pub(crate) use self::recovery::Postsolve;
use self::reduce::Reducer;
use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;

/// Outcome produced by running exact LP presolve on a [`Model`].
#[derive(Clone, Debug)]
pub(crate) enum Outcome {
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
pub(crate) struct Reduced {
    model: Box<Model>,
    postsolve: Postsolve,
}

impl Reduced {
    /// Borrows the reduced LP model.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn model(&self) -> &Model {
        &self.model
    }

    /// Borrows the exact [`Postsolve`] recovery stack.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn postsolve(&self) -> &Postsolve {
        &self.postsolve
    }

    /// Consumes this bundle into `(reduced_model, postsolve)`.
    #[must_use]
    pub(crate) fn into_parts(self) -> (Model, Postsolve) {
        (*self.model, self.postsolve)
    }
}

/// Runs exact LP presolve reductions on `model`.
///
/// # Errors
///
/// Returns [`Error`] on invalid model state or internal invariant violations.
pub(crate) fn run(model: &Model, control: &mut RunControl<'_>) -> Result<Outcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(Outcome::Stopped(stop));
    }
    Reducer::new(model)?.run(control)
}

#[cfg(test)]
mod tests;
