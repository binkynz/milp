//! Solve outcomes, exact rational solutions, rays, warm starts, observers, and errors.

use std::fmt;

use thiserror::Error;

use milp_core::invariant as core_invariant;

use crate::{certificate, exact, model};

/// Final claim of a solve or an individual lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Feasible solution found and optimality proven exactly.
    Optimal,
    /// Proven that no feasible solution exists.
    Infeasible,
    /// Feasible solution and exact integer recession ray prove the objective is unbounded.
    Unbounded,
    /// Exact recession ray found, but no feasible solution was found to confirm unboundedness.
    InfeasibleOrUnbounded,
    /// Feasible solution found, but optimality was not proven before stopping.
    Feasible,
    /// Neither feasibility nor infeasibility was proven before stopping.
    Unknown,
    /// Continuous completion could not certify an integral candidate; no proof claim is made.
    Unproven,
}

/// Reason why the solve terminated.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// The solve ran to completion without hitting a limit.
    Completed,
    /// A deterministic work budget or limit was reached.
    WorkLimit,
    /// The wall-clock [`crate::options::TimeLimit`] safety net fired.
    TimeLimit,
    /// The branch-and-bound [`crate::options::TreeMemoryLimit`] was reached.
    MemoryLimit,
    /// The solve was aborted early.
    Aborted,
    /// An internal numerical or invariant fault prevented continuation.
    Fault,
}

/// Exact primal solution assigning an exact [`exact::Rational`] to every variable in the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Solution {
    values: Vec<exact::Rational>,
}

impl Solution {
    pub(crate) fn new(values: Vec<exact::Rational>) -> Self {
        Self { values }
    }

    /// Returns the exact value of `var`, or `None` if `var` does not belong to this model.
    pub fn value(&self, var: model::Var) -> Option<&exact::Rational> {
        self.values.get(var.index())
    }

    /// Returns the integer value of `var` if it belongs to this model and its value fits in `i128`.
    pub fn int_value(&self, var: model::Var) -> Option<i128> {
        self.value(var).and_then(exact::Rational::as_i128)
    }

    /// Iterates over all `(Var, &exact::Rational)` pairs in canonical variable order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, &exact::Rational)> + '_ {
        self.values.iter().enumerate().filter_map(|(slot, val)| {
            u32::try_from(slot)
                .ok()
                .map(|s| (model::Var::from_slot(s), val))
        })
    }
}

/// Exact integer recession ray proving unboundedness on a specific level.
///
/// Moving from any feasible solution along any non-negative integer multiple of this ray preserves
/// all constraints and earlier held levels while strictly improving [`Ray::level`] without bound.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    level: model::LevelId,
    entries: Vec<(model::Var, i128)>,
}

impl Ray {
    pub(crate) fn new(level: model::LevelId, entries: Vec<(model::Var, i128)>) -> Self {
        Self { level, entries }
    }

    /// Returns the level whose objective is unbounded along this ray.
    pub const fn level(&self) -> model::LevelId {
        self.level
    }

    /// Returns the non-zero ray entry for `var`, or `None` if `var` does not move along the ray.
    pub fn get(&self, var: model::Var) -> Option<i128> {
        self.entries
            .binary_search_by_key(&var, |&(v, _)| v)
            .ok()
            .and_then(|at| self.entries.get(at))
            .map(|&(_, entry)| entry)
    }

    /// Iterates over all non-zero `(Var, i128)` ray entries in canonical variable order.
    pub fn iter(&self) -> impl Iterator<Item = (model::Var, i128)> + '_ {
        self.entries.iter().copied()
    }
}

/// Per-level outcome reported in [`Outcome::levels`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOutcome {
    /// Lexicographic level identifier.
    pub level: model::LevelId,
    /// Status proven or reached at this level.
    pub status: Status,
    /// Exact objective value of the incumbent at this level (in the level's original `Sense`).
    pub objective: Option<exact::Rational>,
    /// Exact dual bound proven at this level (in the level's original `Sense`).
    pub bound: Option<exact::Rational>,
}

/// Deterministic solve statistics.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Total deterministic work units recorded across the solve (1:1 with
    /// [`crate::options::WorkTicks`]).
    pub work_units: u64,
    /// Total branch-and-bound nodes processed (`0` when solved directly as a pure LP).
    pub nodes: u64,
    /// Count of integral candidates whose continuous completion could not be decided.
    pub undecided_points: u64,
}

/// Complete result of solving a [`model::Model`].
#[derive(Clone, Debug)]
pub struct Outcome {
    status: Status,
    stop_reason: StopReason,
    objective: Option<exact::Rational>,
    bound: Option<exact::Rational>,
    root_bound: Option<f64>,
    solution: Option<Solution>,
    ray: Option<Ray>,
    levels: Vec<LevelOutcome>,
    stats: Stats,
    certificate: Option<certificate::Certificate>,
}

pub(crate) struct OutcomeParts {
    pub(crate) status: Status,
    pub(crate) stop_reason: StopReason,
    pub(crate) objective: Option<exact::Rational>,
    pub(crate) bound: Option<exact::Rational>,
    pub(crate) root_bound: Option<f64>,
    pub(crate) solution: Option<Solution>,
    pub(crate) ray: Option<Ray>,
    pub(crate) levels: Vec<LevelOutcome>,
    pub(crate) stats: Stats,
    pub(crate) certificate: Option<certificate::Certificate>,
}

impl Outcome {
    pub(crate) fn from_parts(parts: OutcomeParts) -> Self {
        Self {
            status: parts.status,
            stop_reason: parts.stop_reason,
            objective: parts.objective,
            bound: parts.bound,
            root_bound: parts.root_bound,
            solution: parts.solution,
            ray: parts.ray,
            levels: parts.levels,
            stats: parts.stats,
            certificate: parts.certificate,
        }
    }

    /// Overall solve status.
    pub const fn status(&self) -> Status {
        self.status
    }

    /// Reason the solve stopped.
    pub const fn stop_reason(&self) -> StopReason {
        self.stop_reason
    }

    /// Objective value of the first level (or single objective) in its original [`model::Sense`].
    pub fn objective(&self) -> Option<&exact::Rational> {
        self.objective.as_ref()
    }

    /// Proven dual bound of the first level (or single objective) in its original [`model::Sense`].
    pub fn bound(&self) -> Option<&exact::Rational> {
        self.bound.as_ref()
    }

    /// Initial (pre-cut) approximate root LP relaxation bound of the first objective level in its
    /// original [`model::Sense`], if a root LP was solved at level 0.
    pub const fn root_bound(&self) -> Option<f64> {
        self.root_bound
    }

    /// Best feasible solution found, if any.
    pub fn solution(&self) -> Option<&Solution> {
        self.solution.as_ref()
    }

    /// Exact recession ray proving unboundedness, if the solve ended `Unbounded` or `InfeasibleOrUnbounded`.
    pub fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Per-level outcomes in lexicographic order.
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Deterministic solve counters.
    pub const fn stats(&self) -> Stats {
        self.stats
    }

    /// Proof certificate handle when solved via [`model::Model::solve_certified`].
    pub fn certificate(&self) -> Option<&certificate::Certificate> {
        self.certificate.as_ref()
    }
}

/// Caller-supplied integral warm start evaluated against exact feasibility before search begins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmStart {
    values: Vec<(model::Var, i64)>,
}

impl WarmStart {
    /// Constructs a warm start from `(Var, i64)` pairs; omitted variables default to `0` clamped
    /// to their bounds (the finite bound closest to `0`).
    pub fn new(values: impl IntoIterator<Item = (model::Var, i64)>) -> Self {
        Self {
            values: values.into_iter().collect(),
        }
    }

    /// Returns the explicit variable assignments stored in this warm start.
    pub fn entries(&self) -> &[(model::Var, i64)] {
        &self.values
    }
}

/// Read-only progress event emitted to an [`Observer`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgressEvent {
    /// A lexicographic level has started.
    LevelStarted {
        /// Identifier of the level starting.
        level: model::LevelId,
    },
    /// A strictly better feasible incumbent was accepted.
    Incumbent {
        /// Level at which the incumbent was recorded.
        level: model::LevelId,
        /// Exact objective value in the level's original [`model::Sense`].
        objective: exact::Rational,
        /// Deterministic work units spent so far.
        work_units: u64,
    },
    /// A strictly stronger exact dual bound was proven.
    Bound {
        /// Level at which the bound was raised.
        level: model::LevelId,
        /// Exact dual bound in the level's original [`model::Sense`].
        bound: exact::Rational,
        /// Deterministic work units spent so far.
        work_units: u64,
    },
    /// A lexicographic level has finished.
    LevelFinished {
        /// Identifier of the level that finished.
        level: model::LevelId,
        /// Status reached at this level.
        status: Status,
        /// Deterministic work units spent so far.
        work_units: u64,
    },
}

/// Strictly read-only progress observer.
///
/// Implementing `Observer` is guaranteed not to influence solver decisions or determinism.
pub trait Observer {
    /// Receives a read-only progress event during the solve.
    fn on_event(&mut self, event: &ProgressEvent);
}

/// Opaque internal solver invariant error.
///
/// Indicates an unexpected internal condition inside the solver engine; it never exposes internal
/// crate types.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct InvariantError {
    inner: core_invariant::Error,
}

impl InvariantError {
    pub(crate) fn new(inner: core_invariant::Error) -> Self {
        Self { inner }
    }
}

impl fmt::Debug for InvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("InvariantError")
            .field(&self.inner.to_string())
            .finish()
    }
}

impl fmt::Display for InvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("internal solver invariant failed")
    }
}

impl std::error::Error for InvariantError {}

/// Errors returned by [`model::Model::solve`] and its variants.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SolveError {
    /// [`crate::options::Options::level_overrides`] named a level that does not exist in the model.
    #[error("level override references unknown level index {}", .0.index())]
    UnknownLevelOverride(model::LevelId),
    /// A [`crate::lazy::LazyFamily`] returned an empty, malformed, out-of-support, or unviolated cut.
    #[error("invalid lazy cut returned at runtime: {reason}")]
    InvalidLazyCut {
        /// Plain explanation of the cut contract violation.
        reason: &'static str,
    },
    /// A caller-supplied [`WarmStart`] referenced an unknown variable or failed exact feasibility.
    #[error("invalid warm start: {reason}")]
    InvalidWarmStart {
        /// Plain explanation of why the warm start was rejected.
        reason: &'static str,
    },
    /// Certified solving does not support models with registered lazy constraint families.
    #[error("certified solving is not supported when lazy constraint families are registered")]
    LazyUnsupportedInCertified,
    /// Caller options cannot be combined cleanly for this model.
    #[error("incompatible solver options: {reason}")]
    IncompatibleOptions {
        /// Plain explanation of the incompatibility.
        reason: &'static str,
    },
    /// An internal solver invariant failed.
    #[error(transparent)]
    Invariant(InvariantError),
}

#[cfg(test)]
mod tests {
    use milp_core::invariant;

    use crate::{model, solve};

    #[test]
    fn invariant_error_display_is_opaque_while_debug_keeps_site() {
        let err = solve::InvariantError::new(invariant::Error::new(&"milp::test::secret_site"));

        assert_eq!(err.to_string(), "internal solver invariant failed");
        assert!(format!("{err:?}").contains("milp::test::secret_site"));

        let solve_err = solve::SolveError::Invariant(err);
        assert_eq!(solve_err.to_string(), "internal solver invariant failed");
    }

    #[test]
    fn unknown_level_override_displays_index_without_debug() {
        let err = solve::SolveError::UnknownLevelOverride(model::LevelId::from_slot(3));

        assert_eq!(
            err.to_string(),
            "level override references unknown level index 3"
        );
    }
}
