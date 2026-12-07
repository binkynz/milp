//! Solve outcomes, exact rational solutions, recession rays, warm starts, read-only observers,
//! deterministic solve statistics, and typed solve errors.

pub(crate) mod driver;
pub(crate) mod lazy;
pub(crate) mod translate;

use std::fmt;

use thiserror::Error;

use milp_core::invariant as core_invariant;

use crate::{certificate, exact, exec, model};

/// Final status claim of a solve or an individual lexicographic level.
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
    /// Cooperative [`crate::exec::CancelToken`] was signaled.
    Cancelled,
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

    /// Returns the dense slice of exact rational values in canonical variable order.
    pub fn as_slice(&self) -> &[exact::Rational] {
        &self.values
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
    #[must_use]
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

/// Hold enforcement mode installed after solving a lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HoldKind {
    /// No hold installed (unsettled stopped level, skipped level, or final level).
    #[default]
    None,
    /// Strict hold at the proven optimal value of this level.
    Exact,
    /// Loosened relative or absolute hold installed from a feasible or optimal level value.
    Relative,
    /// Hold explicitly dropped so later levels ignore this level's objective bound.
    Drop,
}

/// Per-level outcome reported in [`Outcome::levels`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOutcome {
    /// Lexicographic level identifier.
    pub level: model::LevelId,
    /// Status proven or reached at this level.
    pub status: Status,
    /// Hold enforcement mode installed at this level for subsequent lexicographic levels.
    pub hold_kind: HoldKind,
    /// Exact objective value of the incumbent at this level (in the level's original `Sense`).
    pub objective: Option<exact::Rational>,
    /// Exact dual bound proven at this level (in the level's original `Sense`).
    pub bound: Option<exact::Rational>,
    /// Deterministic solve counters accumulated during this level.
    pub stats: Stats,
}

/// Deterministic work-unit and epoch counters inside [`Stats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkStats {
    /// Total deterministic work units recorded across the solve (1:1 with
    /// [`crate::options::WorkUnits`]).
    pub work_units: u64,
    /// Barrier epochs completed.
    pub epochs: u64,
}

/// Deterministic branch-and-bound node, probing, and incumbent counters inside [`Stats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TreeStats {
    /// Total branch-and-bound nodes processed (`0` when solved directly as a pure LP).
    pub nodes: u64,
    /// Search nodes pruned or fathomed.
    pub nodes_pruned: u64,
    /// Search nodes branched.
    pub nodes_branched: u64,
    /// Strong-branching child probes executed.
    pub strong_probes: u64,
    /// Improving primal incumbents accepted.
    pub incumbents_found: u64,
    /// Count of integral candidates whose continuous completion could not be decided.
    pub undecided_points: u64,
}

/// Deterministic cutting-plane and conflict-learning counters inside [`Stats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutStats {
    /// Cutting planes generated.
    pub cuts_generated: u64,
    /// Cutting planes applied into LP relaxations.
    pub cuts_applied: u64,
    /// Learned conflict clauses or conflict rows.
    pub conflicts_learned: u64,
}

/// Relative optimality gap and root-gap closure metrics inside [`Stats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GapStats {
    /// Relative optimality gap in parts per million (`0..=1_000_000`), if both bounds exist.
    pub optimality_gap_ppm: Option<u64>,
    /// Root-gap closure in parts per million (`0..=1_000_000`), if root and incumbent bounds exist.
    pub root_gap_closure_ppm: Option<u64>,
}

/// Deterministic solve statistics grouped into [`WorkStats`], [`TreeStats`], [`CutStats`], and
/// [`GapStats`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Work-unit and epoch counters.
    pub work: WorkStats,
    /// Search-tree node, probing, and incumbent counters.
    pub tree: TreeStats,
    /// Cutting-plane and conflict counters.
    pub cuts: CutStats,
    /// Optimality gap and root-gap closure metrics.
    pub gap: GapStats,
}

#[derive(Clone, Debug)]
pub(crate) struct OutcomeHeader {
    pub(crate) status: Status,
    pub(crate) stop_reason: StopReason,
    pub(crate) stats: Stats,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ExactOutcomeValues {
    pub(crate) objective: Option<exact::Rational>,
    pub(crate) bound: Option<exact::Rational>,
    pub(crate) root_bound: Option<f64>,
    pub(crate) solution: Option<Solution>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct OutcomeWitness {
    pub(crate) ray: Option<Ray>,
    pub(crate) certificate: Option<certificate::Certificate>,
}

/// Complete result of solving a [`model::Model`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Outcome {
    pub(crate) header: OutcomeHeader,
    pub(crate) exact: ExactOutcomeValues,
    pub(crate) witness: OutcomeWitness,
    pub(crate) levels: Vec<LevelOutcome>,
}

impl Outcome {
    #[cfg(feature = "mps")]
    pub(crate) fn trivial_infeasible() -> Self {
        let lvl = LevelOutcome {
            level: model::LevelId::from_slot(0),
            status: Status::Infeasible,
            hold_kind: HoldKind::None,
            objective: None,
            bound: None,
            stats: Stats::default(),
        };
        Self {
            header: OutcomeHeader {
                status: Status::Infeasible,
                stop_reason: StopReason::Completed,
                stats: Stats::default(),
            },
            exact: ExactOutcomeValues::default(),
            witness: OutcomeWitness::default(),
            levels: vec![lvl],
        }
    }

    /// Overall solve [`Status`].
    #[must_use]
    pub const fn status(&self) -> Status {
        self.header.status
    }

    /// Reason the solve stopped.
    #[must_use]
    pub const fn stop_reason(&self) -> StopReason {
        self.header.stop_reason
    }

    /// Objective value of the first level (or single objective) in its original [`model::Sense`].
    pub fn objective(&self) -> Option<&exact::Rational> {
        self.exact.objective.as_ref()
    }

    /// Proven dual bound of the first level (or single objective) in its original [`model::Sense`].
    pub fn bound(&self) -> Option<&exact::Rational> {
        self.exact.bound.as_ref()
    }

    /// Initial (pre-cut) approximate root LP relaxation bound of the first objective level in its
    /// original [`model::Sense`], if a root LP was solved at level 0.
    #[must_use]
    pub const fn root_bound(&self) -> Option<f64> {
        self.exact.root_bound
    }

    /// Best feasible solution found, if any.
    pub fn solution(&self) -> Option<&Solution> {
        self.exact.solution.as_ref()
    }

    /// Exact recession ray proving unboundedness, if the solve ended `Unbounded` or `InfeasibleOrUnbounded`.
    pub fn ray(&self) -> Option<&Ray> {
        self.witness.ray.as_ref()
    }

    /// Per-level outcomes in lexicographic order.
    pub fn levels(&self) -> &[LevelOutcome] {
        &self.levels
    }

    /// Deterministic solve counters.
    #[must_use]
    pub const fn stats(&self) -> Stats {
        self.header.stats
    }

    /// Proof certificate handle when solved via [`model::Model::solve_certified`].
    pub fn certificate(&self) -> Option<&certificate::Certificate> {
        self.witness.certificate.as_ref()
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
#[non_exhaustive]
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
    /// Parallel execution backend or worker pool failure.
    #[error(transparent)]
    Execution(#[from] exec::ExecError),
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
