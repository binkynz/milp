//! Solve request parameters, deterministic pivot budgets, and solve errors.

use std::fmt;

use crate::invariant;

/// Parameters controlling a single call to [`crate::engine::Engine::solve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    /// Deterministic pivot budget for this solve call.
    pub budget: Budget,
    /// Optional integer objective cutoff; if the exact safe dual bound proves the objective
    /// strictly exceeds this value, the solve terminates early with
    /// [`crate::outcome::Outcome::Cutoff`].
    pub cutoff: Option<i64>,
    /// Policy controlling whether an exact dual bound is evaluated automatically when a solve
    /// ends as [`crate::outcome::Outcome::Unsolved`].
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
}

impl Budget {
    /// Creates a deterministic pivot budget capping solves at `pivots`.
    pub const fn new(pivots: Pivots) -> Budget {
        Budget { pivots }
    }
}

/// Maximum number of dual simplex pivots permitted in a single [`crate::engine::Engine::solve`]
/// call.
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

/// Controls when an exact safe dual bound is computed for an
/// [`crate::outcome::Outcome::Unsolved`] solve ending.
///
/// Neither choice alters which pivots are taken.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bound {
    /// Evaluate the exact safe dual bound before returning and populate
    /// [`crate::outcome::Unsolved::bound`].
    Each,
    /// Leave [`crate::outcome::Unsolved::bound`] as `None`; callers may evaluate it on demand via
    /// [`crate::engine::Engine::bound`] or defer it via [`crate::engine::Engine::defer_bound`].
    Asked,
}

/// Errors returned by [`crate::engine::Engine::solve`].
///
/// Numerical issues are reported as [`crate::outcome::Outcome::Unsolved`], never as `Err`.
/// Receiving `Err(Error::Invariant(_))` means an internal invariant broke and the engine's
/// iterate is unspecified until restored via [`crate::engine::Engine::renew`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// An internal engine invariant was violated during the solve.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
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
