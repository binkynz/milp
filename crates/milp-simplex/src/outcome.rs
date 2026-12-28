//! Certified terminal LP solve outcomes.
//!
//! Public [`LpOutcome`] carries exact certificates for optimal, infeasible, and unbounded
//! statuses.

use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::StopKind;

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
    /// Proven unbounded model with an exact self-contained recession ray certificate.
    Unbounded(UnboundedRayCertificate),
    /// Dual infeasibility detected without a feasible primal base point to certify unboundedness.
    DualInfeasible,
    /// Solve halted cooperatively due to cancellation, work limit, budget limit, or iteration cap.
    Stopped(StopKind),
}

impl LpOutcome {
    /// Returns `true` when this outcome carries an exact terminal certificate.
    #[must_use]
    pub(crate) const fn is_certified_terminal(&self) -> bool {
        matches!(
            self,
            LpOutcome::Optimal(_) | LpOutcome::Infeasible(_) | LpOutcome::Unbounded(_)
        )
    }
}
