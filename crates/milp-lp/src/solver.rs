//! Exact-verified LP solver supporting both direct [`scale::ScaledSpec`] pipelines and
//! incremental warm-started modeling.
//!
//! Combines `milp-simplex`'s dual simplex engine with exact rational basis reconstruction
//! ([`milp_exact::linear`]), automatic tight-tolerance basis polishing (`1e-12`,
//! `Perturbation::Off`), exact `i128` LP presolve/postsolve with unpresolved fallback, and exact
//! Farkas / recession-ray certification.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

mod builder;
mod direct;
mod incremental;
mod outcome;
mod polish;
mod presolve;
mod rebuild;
mod row_scale;
mod session;
#[cfg(test)]
mod tests;
pub(crate) mod verify;
mod verify_basis;
pub(crate) mod verify_dual;
mod verify_primal;

use thiserror::Error;

use milp_core::{domain, invariant as core_invariant, raw, scale};
use milp_exact::number;
use milp_simplex::counter as simplex_counter;
use milp_simplex::engine::trail as simplex_trail;

use crate::basis;
use crate::solver::polish as solver_polish;
use crate::solver::rebuild as solver_rebuild;
use crate::solver::row_scale as solver_row_scale;

pub(crate) fn record_counters(
    clock: &mut milp_core::clock::WorkClock,
    before: simplex_counter::Counters,
    after: simplex_counter::Counters,
) {
    solver_polish::record_counters(clock, before, after);
}

pub(crate) fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<solver_row_scale::ScaledRationalRow<K>, LpError> {
    solver_row_scale::scale_rational_row(terms, lower, upper)
}

/// Opaque variable handle minted by [`LpBuilder`] or indexing columns of a solved LP.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

/// Opaque constraint row handle minted by [`LpBuilder`] or [`LpSolver::add_row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row(u32);

/// Bound side of a variable (`Lower` or `Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower variable bound (`x >= value`).
    Lower,
    /// Upper variable bound (`x <= value`).
    Upper,
}

/// Result of tightening a variable bound on [`LpSolver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tightened {
    /// Bound strictly narrowed the variable's active interval and was recorded on the undo trail.
    Applied,
    /// Requested bound was no tighter than the currently active bound; nothing changed.
    Unchanged,
    /// Requested bound crossed the opposite bound, leaving an empty box without modifying state.
    Empty,
}

/// Opaque undo-trail checkpoint captured by [`LpSolver::mark`] and restored by [`LpSolver::undo`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    pub(crate) solver_id: u64,
    pub(crate) top_stamp: u64,
    pub(crate) top_len: usize,
    pub(crate) engine_mark: simplex_trail::Mark,
    pub(crate) engine_gen: u64,
}

/// Matrix equilibration scaling mode used by the dual simplex engine for steering.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ScalingMode {
    /// Geometric mean equilibration scaling across rows and columns (recommended default).
    #[default]
    Equilibrated,
    /// Box-row power-of-two scaling only.
    BoxRow,
}

/// Policy controlling automatic tight-tolerance basis polishing when exact verification initially
/// rejects a simplex optimum.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PolishMode {
    /// Warm-start a `Perturbation::Off` polish pass with `1e-12` feasibility tolerances when
    /// initial exact verification rejects a simplex iterate (default).
    #[default]
    Auto,
    /// Do not run automatic basis polishing.
    Off,
}

/// Policy controlling exact `i128` LP presolve before invoking the simplex engine.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PresolveMode {
    /// Run exact `i128` presolve, exact postsolve, and unpresolved fallback on refusal (default).
    #[default]
    Auto,
    /// Solve directly on the unpresolved model.
    Off,
}

/// Checked deterministic simplex pivot limit for a single LP solve call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PivotLimit(u32);

/// Configuration options for [`LpSolver`].
///
/// Only steering, presolve scheduling, and deterministic pivot caps are configurable; every
/// returned solution, bound, ray, and Farkas proof remains exact.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LpOptions {
    /// Dual simplex matrix scaling strategy.
    pub scaling: ScalingMode,
    /// Basis-polishing policy when exact verification rejects an iterate.
    pub polish: PolishMode,
    /// Exact LP presolve policy.
    pub presolve: PresolveMode,
    /// Optional explicit pivot cap; when `None`, uses a size-scaled default cap.
    pub pivot_limit: Option<PivotLimit>,
    /// Row-count threshold strictly above which amortised refactorization triggering is enabled.
    pub refactor_amortised_rows: usize,
}

/// Terminal verdict of an exact LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LpVerdict {
    /// Exact primal optimal solution and matching exact optimality certificate verified.
    Optimal,
    /// Proven infeasible (with exact [`FarkasProof`] when solved directly).
    Infeasible,
    /// Verified primal feasible point and exact recession [`Ray`] proving unboundedness.
    Unbounded,
    /// Exact recession [`Ray`] found without confirming primal feasibility.
    InfeasibleOrUnbounded,
    /// Stopped because the deterministic simplex pivot limit was reached.
    PivotLimit,
    /// Stopped because the deterministic work-clock frame or cap was reached.
    WorkLimit,
    /// Stopped promptly because cooperative cancellation was signaled.
    Cancelled,
    /// Stopped without proving optimality, infeasibility, or unboundedness.
    Unsolved,
}

/// Exact Farkas infeasibility proof returned when [`LpOutcome::verdict`] is [`LpVerdict::Infeasible`].
///
/// The non-zero row multipliers prove a strictly positive contradiction [`FarkasProof::margin`]
/// over active non-steering bounds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    pub(crate) multipliers: Vec<(Row, number::Rational)>,
    pub(crate) margin: number::Rational,
}

/// Exact rational recession ray proving objective unboundedness along free variable sides.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    pub(crate) entries: Vec<(Var, number::Rational)>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExactOutcome {
    pub(crate) objective: Option<number::Rational>,
    pub(crate) bound: Option<number::Rational>,
    pub(crate) primals: Option<Vec<number::Rational>>,
    pub(crate) duals: Option<Vec<number::Rational>>,
    pub(crate) reduced_costs: Option<Vec<number::Rational>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ScaledOutcome {
    pub(crate) objective: Option<number::Rational>,
    pub(crate) bound: Option<number::Rational>,
    pub(crate) primals: Option<Vec<number::Rational>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FeasibilityProof {
    pub(crate) farkas: Option<FarkasProof>,
    pub(crate) ray: Option<Ray>,
}

/// Complete exact result returned by [`LpSolver`] solve entrypoints.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpOutcome {
    pub(crate) verdict: LpVerdict,
    pub(crate) exact: ExactOutcome,
    pub(crate) scaled: ScaledOutcome,
    pub(crate) proof: FeasibilityProof,
    pub(crate) pivots: u64,
}

/// Errors returned while constructing, lowering, mutating, or solving an LP.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LpError {
    /// Variable bound, row range, or coefficient violated domain limits.
    #[error(transparent)]
    Domain(#[from] domain::DomainError),
    /// Exact scaling or rescaling failed.
    #[error(transparent)]
    Scale(#[from] scale::ScaleError),
    /// Basis snapshot validation or loading failed.
    #[error(transparent)]
    Basis(#[from] basis::BasisError),
    /// Referenced a variable handle not belonging to this LP.
    #[error("unknown LP variable index {}", .0.index())]
    UnknownVar(Var),
    /// Linear coefficient exceeded `domain::COEFFICIENT_LIMIT` (`2^46`).
    #[error("coefficient {coefficient} exceeds exact limit")]
    CoefficientLimitExceeded {
        /// Out-of-range coefficient value.
        coefficient: i64,
    },
    /// Rational row bounds were inverted (`lower > upper`).
    #[error("constraint lower bound exceeds upper bound")]
    CrossedRange,
    /// Exact integer arithmetic overflowed during lowering or scaling.
    #[error("coefficient, bound, or activity overflowed exact arithmetic")]
    Overflow,
    /// Attempted to add an empty constraint row with no non-zero terms.
    #[error("constraint row must contain at least one non-zero term")]
    EmptyRow,
    /// Constraint row is unreachable over its variables' active bounds.
    #[error("constraint row is unreachable over its variables' bounds")]
    UnreachableRow,
    /// Requested bound tightening would widen the active interval.
    #[error("requested bound would widen the currently active bound")]
    WidensBound,
    /// Undo mark was stale or came from another solver instance.
    #[error("undo mark is stale or belongs to a different LP solver")]
    StaleMark,
    /// Called `build()` without setting an objective.
    #[error("LP builder has no objective")]
    NoObjective,
    /// Exceeded internal 32-bit item index capacity.
    #[error("LP exceeded maximum count of {kind}")]
    TooManyItems {
        /// Category that exceeded capacity.
        kind: &'static str,
    },
    /// Lowered engine row steering flags disagreed with the scaled specification.
    #[error("engine and scaled specification row steering flags disagree at row {row}")]
    SteeringMismatch {
        /// Zero-based index of the disagreeing row.
        row: usize,
    },
    /// An internal solver invariant failed.
    #[error(transparent)]
    Invariant(#[from] core_invariant::Error),
}

pub(crate) struct PendingObjective {
    pub(crate) sense: raw::RawSense,
    pub(crate) terms: Vec<(u32, i64)>,
    pub(crate) offset: i64,
}

/// Incremental builder for a stateful warm-started [`LpSolver`].
#[derive(Default)]
pub struct LpBuilder {
    pub(crate) vars: Vec<(domain::Endpoint, domain::Endpoint)>,
    pub(crate) rows: Vec<solver_rebuild::PendingRow>,
    pub(crate) objective: Option<PendingObjective>,
}

/// Stateful incremental warm-started exact dual simplex LP solver.
///
/// Supports both one-shot solving of [`scale::ScaledSpec`] models ([`LpSolver::solve_scaled`])
/// and incremental modeling with `mark`/`undo`, bound tightening, row appending, and basis
/// snapshot warm-starting.
#[non_exhaustive]
pub struct LpSolver {
    pub(crate) config: solver_rebuild::SolverConfig,
    pub(crate) objective: solver_rebuild::ObjectiveSpec,
    pub(crate) engine: solver_rebuild::EngineRuntime,
    pub(crate) trail: solver_rebuild::BoundTrail,
}
