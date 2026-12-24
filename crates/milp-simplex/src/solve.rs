//! Solve request parameters, deterministic pivot budgets, solve outcomes, and solution views.

pub mod solution;
pub mod tableau;

use std::fmt;

use milp_core::clock;

use crate::bound;
use crate::cert as certificate;
use crate::policy;
use crate::session;

/// Parameters controlling a single call to [`session::Session::solve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// Deterministic pivot budget for this solve call.
    pub budget: Budget,
    /// Optional integer objective cutoff; if the exact safe dual bound proves the objective
    /// strictly exceeds this value, the solve terminates early with [`Outcome::Cutoff`].
    pub cutoff: Option<i64>,
    /// Policy controlling whether an exact dual bound is evaluated automatically when a solve
    /// ends as [`Outcome::Unsolved`].
    pub bound: Bound,
}

impl Request {
    /// Creates a solve request with `budget`, no integer cutoff, and [`Bound::Each`].
    pub const fn new(budget: Budget) -> Request {
        Request {
            budget,
            cutoff: None,
            bound: Bound::Each,
        }
    }

    /// Returns a copy of this request with an optional integer objective `cutoff`.
    #[must_use]
    pub const fn with_cutoff(mut self, cutoff: Option<i64>) -> Request {
        self.cutoff = cutoff;
        self
    }

    /// Returns a copy of this request with automatic stopped-bound policy `bound`.
    #[must_use]
    pub const fn with_bound(mut self, bound: Bound) -> Request {
        self.bound = bound;
        self
    }
}

/// Deterministic work budget for a solve request.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Maximum number of dual simplex pivots allowed in one solve call.
    pub pivots: Pivots,
    /// Optional quantized deterministic work-tick budget polled through [`clock::DetClock`].
    pub work: clock::QuantizedCap,
}

impl Budget {
    /// Creates a deterministic pivot budget capping solves at `pivots` with unbounded clock
    /// ticks.
    pub const fn new(pivots: Pivots) -> Budget {
        Budget {
            pivots,
            work: clock::QuantizedCap::UNBOUNDED,
        }
    }

    /// Creates an unbounded-pivot budget capped strictly at `work` deterministic ticks.
    pub const fn from_work(work: clock::QuantizedCap) -> Budget {
        Budget {
            pivots: Pivots::new(u32::MAX),
            work,
        }
    }

    /// Attaches a quantized deterministic work-tick cap to this budget.
    #[must_use]
    pub const fn with_work(mut self, work: clock::QuantizedCap) -> Budget {
        self.work = work;
        self
    }
}

/// Maximum number of dual simplex pivots permitted in a single [`session::Session::solve`] call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pivots(u32);

impl Pivots {
    /// Creates a pivot cap from a raw pivot count.
    pub const fn new(value: u32) -> Pivots {
        Pivots(value)
    }

    /// Returns the pivot cap as a `u32`.
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Pivots {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} pivots", self.0)
    }
}

impl From<Pivots> for u32 {
    fn from(pivots: Pivots) -> u32 {
        pivots.0
    }
}

/// Policy controlling automatic exact safe dual bound evaluation for a solve request.
pub type Bound = policy::BoundEvaluationPolicy;

/// Result of a single [`session::Session::solve`] call.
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
    /// [`Request::cutoff`]; [`session::Session::cutoff_certificate`] returns its dual proof.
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
    /// Exact safe dual bound at the stopped iterate when [`Bound::Each`]
    /// was requested and a finite exact bound could be proved; otherwise `None`.
    pub bound: Option<bound::Safe>,
}

/// Reason a solve ended as [`Outcome::Unsolved`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cause {
    /// The requested pivot budget was exhausted; calling [`session::Session::solve`] again
    /// with no intervening state mutations continues from where the solve stopped.
    Budget,
    /// Cooperative cancellation was requested via the caller-supplied flag passed to
    /// [`session::Session::solve_with_cancel`]; calling [`session::Session::solve`]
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

/// Errors returned by [`session::Session::solve`].
///
/// Numerical issues are reported as [`Outcome::Unsolved`], never as `Err`.
/// Receiving `Err(Error::Invariant(_))` means an internal invariant broke and the engine's
/// iterate is unspecified until restored via [`session::Session::renew`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An internal engine invariant was violated during the solve.
    #[error(transparent)]
    Invariant(#[from] session::InvariantError),
}

#[cfg(test)]
mod tests {
    use crate::solve;

    #[test]
    fn pivots_get_is_const_and_converts_to_u32() {
        const ZERO_CAP: solve::Pivots = solve::Pivots::new(0);
        const CAP: solve::Pivots = solve::Pivots::new(250);
        const MAX_CAP: solve::Pivots = solve::Pivots::new(u32::MAX);
        const ZERO_RAW: u32 = ZERO_CAP.get();
        const RAW: u32 = CAP.get();
        const MAX_RAW: u32 = MAX_CAP.get();
        assert_eq!(ZERO_RAW, 0);
        assert_eq!(u32::from(ZERO_CAP), 0);
        assert_eq!(RAW, 250);
        assert_eq!(u32::from(CAP), 250);
        assert_eq!(MAX_RAW, u32::MAX);
        assert_eq!(u32::from(MAX_CAP), u32::MAX);
    }
}
