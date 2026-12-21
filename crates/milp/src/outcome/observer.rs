//! Progress observer traits, coarse search events, and solve error types.

use std::fmt;

use thiserror::Error;

use milp_core::invariant as core_invariant;

use super::telemetry::LevelOutcome;
use crate::{exact, exec, model};

/// High-level search phase reported via [`ProgressEvent::StageEntered`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverStage {
    /// Presolve reduction and structural analysis.
    Presolve,
    /// Fast pre-LP implied bound propagation gate.
    BeforeLpGate,
    /// Coordinated root relaxation and cutting-plane passes.
    ParRoot,
    /// Barrier-synchronous branch-and-bound tree search.
    EpochTreeSearch,
    /// Solution polishing stage.
    Polish,
    /// Lexicographic hold installation between priority levels.
    LexHoldTransition,
}

/// Coarse deterministic search event delivered to [`Observer`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgressEvent {
    /// Entered solver `stage` while optimizing `level`.
    StageEntered {
        /// Active solver stage.
        stage: DriverStage,
        /// Active lexicographic level.
        level: model::LevelId,
    },
    /// Accepted an improving verified incumbent on `level` in original units and sense.
    IncumbentAccepted {
        /// Priority level evaluated.
        level: model::LevelId,
        /// Exact objective value in original model coordinates.
        objective: exact::Rational,
        /// Cumulative deterministic work units spent when the incumbent was accepted.
        work_units: u64,
    },
    /// Improved the dual bound of `level` outside an epoch commit (root LP, root cut rounds, root
    /// proofs, root restarts). Bounds of a level strictly improve across this event and
    /// [`ProgressEvent::EpochCommitted`].
    DualBoundImproved {
        /// Priority level the bound applies to.
        level: model::LevelId,
        /// Exact dual bound in original model coordinates.
        dual_bound: exact::Rational,
        /// Cumulative deterministic work units spent when the bound was established.
        work_units: u64,
    },
    /// Committed one parallel or sequential tree barrier epoch.
    EpochCommitted {
        /// Priority level the epoch ran on.
        level: model::LevelId,
        /// One-based epoch ordinal.
        epoch: u64,
        /// Total nodes explored so far.
        nodes_explored: u64,
        /// Tightest exact dual bound established so far in original model coordinates, if any.
        dual_bound: Option<exact::Rational>,
        /// Cumulative deterministic work units spent at the commit.
        work_units: u64,
        /// Estimated tree progress after the commit, in parts per million (see
        /// [`super::Stats::tree_progress_ppm`]).
        tree_progress_ppm: u32,
        /// Estimated work units the tree still needs after the commit (see
        /// [`super::Stats::tree_remaining_work_units`]).
        tree_remaining_work_units: Option<u64>,
    },
    /// Completed a lexicographic objective level.
    LevelSettled {
        /// Completed level summary.
        outcome: LevelOutcome,
    },
}

/// Read-only observer receiving deterministic [`ProgressEvent`] updates during a solve.
pub trait Observer {
    /// Invoked whenever a coarse search milestone occurs.
    fn on_event(&mut self, event: &ProgressEvent);
}

/// Convenience [`Observer`] forwarding progress events to a caller closure.
pub struct FnObserver<F> {
    handler: F,
}

impl<F: FnMut(&ProgressEvent)> FnObserver<F> {
    /// Wraps closure `handler` as a [`Observer`].
    #[must_use]
    pub const fn new(handler: F) -> Self {
        Self { handler }
    }
}

impl<F: FnMut(&ProgressEvent)> Observer for FnObserver<F> {
    fn on_event(&mut self, event: &ProgressEvent) {
        (self.handler)(event);
    }
}

/// Structural invariant error detail attached to [`SolveError::Invariant`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvariantError {
    at: &'static str,
}

impl InvariantError {
    pub(crate) fn from_core(err: core_invariant::Error) -> Self {
        Self { at: err.at() }
    }

    /// Returns the internal component tag where the invariant fault occurred.
    #[must_use]
    pub const fn at(self) -> &'static str {
        self.at
    }
}

impl fmt::Display for InvariantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "solver internal invariant fault at {}", self.at)
    }
}

impl std::error::Error for InvariantError {}

/// Errors returned if a solve request cannot execute cleanly or encounters invalid inputs.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SolveError {
    /// Option validation failed or option combination is incompatible with the model.
    #[error("invalid solver options: {detail}")]
    InvalidOptions {
        /// Plain explanation.
        detail: String,
    },
    /// An override entry named a [`model::LevelId`] that does not exist on the [`model::BuiltModel`].
    #[error("level override targets unknown objective level {}", .0.index())]
    UnknownLevel(model::LevelId),
    /// A warm-start vector length did not match [`model::BuiltModel::num_vars`].
    #[error("warm start length {actual} does not match model variable count {expected}")]
    InvalidWarmStart {
        /// Expected variable count.
        expected: usize,
        /// Supplied vector length.
        actual: usize,
    },
    /// A lazy callback returned an empty cut, non-violating cut from `check`, out-of-scope
    /// variable, or overflowing coefficient.
    #[error("lazy callback emitted invalid cut: {reason}")]
    InvalidLazyCut {
        /// Failure detail.
        reason: String,
    },
    /// Certified solving failed because the model contains lazy callbacks or unrepresentable
    /// scaling for standalone proof logging.
    #[error("certified solving unsupported for this model: {reason}")]
    UnsupportedForCertification {
        /// Reason certification is unsupported.
        reason: &'static str,
    },
    /// Parallel worker pool or barrier execution failed.
    #[error("execution backend failure: {0}")]
    Execution(#[from] exec::ExecError),
    /// Unrecoverable internal solver invariant fault.
    #[error(transparent)]
    Invariant(InvariantError),
}
