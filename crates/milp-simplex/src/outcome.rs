//! Outcomes returned by [`crate::engine::Engine::solve`].

use crate::{bound, certificate, solution};

/// Result of a single [`crate::engine::Engine::solve`] call.
///
/// Every pruning claim (`Infeasible`, `Cutoff`) and every safe bound attached to `Optimal` or
/// `Unsolved` is verified in exact arithmetic. Numerical issues appear as [`Outcome::Unsolved`],
/// never as an `Err`.
#[non_exhaustive]
#[must_use]
#[derive(Debug)]
pub enum Outcome<'e> {
    /// The active LP solved to optimality under true costs; borrow [`solution::View`] to inspect
    /// the primal/dual iterate and obtain its exact safe dual bound.
    Optimal(solution::View<'e>),
    /// The active LP is proven infeasible by an exact [`certificate::Farkas`] certificate.
    Infeasible(certificate::Farkas),
    /// The exact safe dual bound proved the active LP's objective strictly exceeds the requested
    /// [`crate::solve::Request::cutoff`].
    Cutoff(bound::Safe),
    /// The solve stopped before proving optimality, infeasibility, or cutoff.
    Unsolved(Unsolved),
}

/// Details of a solve that stopped before reaching optimality, infeasibility, or cutoff.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unsolved {
    /// Why the solve stopped.
    pub cause: Cause,
    /// Exact safe dual bound at the stopped iterate when [`crate::solve::Bound::Each`]
    /// was requested and a finite exact bound could be proved; otherwise `None`.
    pub bound: Option<bound::Safe>,
}

/// Reason a solve ended as [`Outcome::Unsolved`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The requested pivot budget was exhausted; calling [`crate::engine::Engine::solve`] again
    /// with no intervening state mutations continues from where the solve stopped.
    Budget,
    /// Cooperative cancellation was requested via the caller-supplied flag passed to
    /// [`crate::engine::Engine::solve_with_cancel`]; calling [`crate::engine::Engine::solve`]
    /// afterwards starts fresh from the engine's current basis without corrupting state.
    Cancelled,
    /// Numerical difficulty prevented certifying an optimum or infeasibility certificate.
    Numerical(Trouble),
}

/// Specific numerical condition that caused [`Cause::Numerical`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// Basis refactorization could not recover a non-singular basis.
    Singular,
    /// Repeated pivot instability prevented further reliable updates.
    PivotInstability,
    /// Primal or dual residuals remained above acceptance thresholds after refactorization.
    Residual,
    /// Post-perturbation cleanup could not restore a verified optimal iterate.
    Cleanup,
    /// Dual ray failed exact Farkas certificate verification (for example, when infeasibility
    /// depended on a steering stand-in side).
    Certificate,
    /// Exact vertex verification (on scaled/wide-box LPs or after a lowered-exponent retry)
    /// rejected the candidate optimum twice.
    Vertex,
    /// Candidate optimum failed the model-unit reduced-cost check and retrying at lower objective
    /// exponents exhausted its retry allowance or available exponents.
    Dual,
}
