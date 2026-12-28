//! Terminal LP solve outcomes and internal phase handoff types.
//!
//! Public [`LpOutcome`] carries exact 384-bit certificates for optimal, infeasible,
//! and unbounded statuses. Internal `PhaseOutcome` holds unscaled floating-point
//! candidate rays produced by simplex or crossover phases; it intentionally omits
//! `PartialEq` and `PartialOrd` because it holds raw `f64` vectors.

use milp_core::index::IndexVec;

use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::StopKind;
use crate::slot::{Row, Var};

/// Certified terminal outcome returned by [`crate::solve()`] and [`crate::Session::solve`].
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical LP outcome type re-exported at crate root"
)]
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LpOutcome {
    /// Proven optimal solution with exact primal, dual, and zero-gap certificate.
    Optimal(OptimalityCertificate),
    /// Proven primal infeasible model with an exact Farkas certificate.
    Infeasible(FarkasCertificate),
    /// Proven unbounded model with an exact improving recession ray certificate.
    Unbounded(UnboundedRayCertificate),
    /// Dual infeasibility detected without a feasible primal base point to certify unboundedness.
    DualInfeasible,
    /// Solve halted cooperatively due to cancellation, work limit, budget limit, or iteration cap.
    Stopped(StopKind),
}

/// Internal result of a simplex or crossover phase over unscaled original model coordinates.
///
/// Vectors returned in [`PhaseOutcome::PrimalInfeasible`] and [`PhaseOutcome::DualInfeasible`]
/// are always in **unscaled** original model coordinates so certification can run directly
/// against `model`.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "ray fields read by certifier in solve.rs")
)]
#[derive(Clone, Debug)]
pub(crate) enum PhaseOutcome {
    /// Candidate primal/dual basis is optimal within solver tolerances.
    Optimal,
    /// Candidate dual ray proving primal infeasibility (unscaled row coordinates).
    PrimalInfeasible {
        /// Unscaled Farkas multiplier candidate keyed by [`Row`].
        farkas: IndexVec<Row, f64>,
    },
    /// Candidate recession ray proving dual infeasibility (unscaled variable coordinates).
    DualInfeasible {
        /// Unscaled primal ray candidate keyed by [`Var`].
        ray: IndexVec<Var, f64>,
    },
    /// Phase stopped early due to a cooperative limit.
    Stopped(StopKind),
    /// Phase reached numerical breakdown and should fall back or report failure.
    NumericalLimit,
}
