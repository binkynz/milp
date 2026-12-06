//! Epoch-synchronized parallel branch-and-cut executive, pure-LP dispatch, and deterministic
//! fixed-coordinate restarts.
//!
//! Coordinates single-level branch-and-cut solves through [`coordinator::EpochCoordinator`] over
//! [`milp_core::exec::Execution`] (`Inline`, `Dedicated`, or `Pool`), enforcing deterministic
//! barrier reduction in canonical [`milp_core::clock::WorkerId`] order, intra-epoch chunking with
//! exact lower-bound conservation across paused tasks, shallow parallel strong branching,
//! cutting-plane pool synchronization, distributed `TreeMemoryLimit` halting, and fixed-coordinate
//! restart re-presolve.
//!
//! # References
//!
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.

pub mod coordinator;
pub mod epoch;
pub mod pure_lp;
pub mod restart;

use std::sync::Arc;

use thiserror::Error;

use milp_core::certificate::proof;
use milp_core::model::{level, problem};
use milp_core::space::hold;
use milp_core::{clock, exec, invariant, raw, scale};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver as lp_solver};
use milp_presolve::outcome as presolve_outcome;

use crate::config::types;
use crate::search::state;
use crate::{config, lex, telemetry};

#[cfg(feature = "vipr")]
use crate::vipr;

/// Terminal cause stopping a branch-and-cut level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Search exhausted all open nodes or proved infeasibility/unboundedness.
    Completed,
    /// Deterministic global work limit reached cleanly at an epoch barrier.
    WorkLimit,
    /// Deterministic `TreeMemoryLimit` reached cleanly at an epoch barrier.
    MemoryLimit,
    /// Cooperative [`clock::CancelToken`] was signaled.
    Cancelled,
}

/// Exact classification of a solved or stopped lexicographic level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelVerdict {
    /// Proven optimal (exact global dual bound matches verified best incumbent).
    Optimal,
    /// Proven infeasible (no feasible solution exists).
    Infeasible,
    /// Verified primal feasible point and exact integral improving recession ray.
    Unbounded,
    /// Verified improving recession ray without a confirmed feasible primal point.
    InfeasibleOrUnbounded,
    /// Verified feasible incumbent found; stopped before proving optimality.
    Feasible,
    /// Stopped without an incumbent or infeasibility/unboundedness proof.
    Unknown,
}

/// Outcome returned by [`coordinator::EpochCoordinator::solve_level`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelResult {
    /// Exact classification of this level's outcome.
    pub verdict: LevelVerdict,
    /// Deterministic stop cause.
    pub stop_reason: StopReason,
    /// Best verified incumbent found during this level, if any.
    pub incumbent: Option<state::IncumbentState>,
    /// Conserved global exact dual lower bound at termination, if available.
    pub dual_bound: Option<number::Rational>,
    /// Verified exact integral recession ray if unbounded or infeasible-or-unbounded.
    pub ray: Option<proof::Ray>,
    /// Opaque root/level basis snapshot for cross-level warm-starting.
    pub basis: Option<basis::BasisSnapshot>,
    /// Opaque crossover selector snapshot for cross-level warm-starting.
    pub crossover: Option<basis::CrossoverSnapshot>,
    /// Aggregated deterministic search telemetry and work clock.
    pub telemetry: telemetry::SearchTelemetry,
    /// Serialized VIPR 1.0 certificate bytes when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

impl LevelResult {
    /// Creates a [`LevelResult`] with empty optional witnesses and the given verdict, stop reason,
    /// and telemetry.
    #[must_use]
    pub fn new(
        verdict: LevelVerdict,
        stop_reason: StopReason,
        telemetry: telemetry::SearchTelemetry,
    ) -> Self {
        Self {
            verdict,
            stop_reason,
            incumbent: None,
            dual_bound: None,
            ray: None,
            basis: None,
            crossover: None,
            telemetry,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }
}

/// Errors raised by [`coordinator::EpochCoordinator`] or top-level [`solve`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum ExecutiveError {
    /// Error from `milp-lp` direct LP solver.
    #[error("LP solver error: {0}")]
    Lp(#[from] lp_solver::LpError),
    /// Error from warm-started node LP relaxation solver.
    #[error("node LP error: {0}")]
    NodeLp(#[from] lp_node::NodeError),
    /// Error from `milp-presolve`.
    #[error("presolve error: {0}")]
    Presolve(#[from] presolve_outcome::PresolveError),
    /// Error from `milp-cuts`.
    #[error("cut separation error: {0}")]
    Cuts(#[from] cut::CutError),
    /// Error from parallel worker execution pool.
    #[error("execution pool error: {0}")]
    Exec(#[from] exec::ExecError),
    /// Configuration validation error.
    #[error("configuration error: {0}")]
    Config(#[from] types::ConfigError),
    /// Requested lexicographic objective level does not exist on the problem.
    #[error("invalid objective level {0:?}")]
    InvalidLevel(level::Id),
    /// Internal solver invariant violation.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
    /// VIPR certification prerequisite or serialization error.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR proof error: {0}")]
    Vipr(#[from] vipr::ViprError),
}

/// Read-only deterministic progress event emitted by [`coordinator::EpochCoordinator`] and
/// [`lex::LexOrchestrator`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgressEvent {
    /// A lexicographic level has started.
    LevelStarted {
        /// Identifier of the level starting.
        level: level::Id,
    },
    /// A strictly better verified incumbent was accepted at the active level.
    Incumbent {
        /// Level at which the incumbent was recorded.
        level: level::Id,
        /// Exact objective value in `MipProblem` coordinates.
        objective: number::Rational,
        /// Cumulative deterministic raw work units spent so far.
        work_units: u64,
    },
    /// A strictly stronger exact dual lower bound was proven at the active level.
    Bound {
        /// Level at which the bound was raised.
        level: level::Id,
        /// Exact dual lower bound in `MipProblem` coordinates.
        bound: number::Rational,
        /// Cumulative deterministic raw work units spent so far.
        work_units: u64,
    },
    /// A lexicographic level has finished.
    LevelFinished {
        /// Identifier of the level that finished.
        level: level::Id,
        /// Verdict reached at this level.
        verdict: LevelVerdict,
        /// Cumulative deterministic raw work units spent so far.
        work_units: u64,
    },
}

/// Strictly read-only progress observer notified at deterministic epoch and level boundaries.
pub trait ProgressObserver {
    /// Receives a read-only [`ProgressEvent`].
    fn on_event(&mut self, event: &ProgressEvent);
}

/// Request parameters for solving a single lexicographic level through [`coordinator::EpochCoordinator`].
#[non_exhaustive]
pub struct SolveRequest<'a> {
    /// Target MIP problem for this level.
    pub problem: Arc<problem::MipProblem>,
    /// Active objective level identifier.
    pub active_level: level::Id,
    /// Held limits from earlier settled lexicographic levels.
    pub held_limits: Vec<hold::Hold>,
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map pairing `problem` with `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
    /// Optional warm-start basis snapshot.
    pub initial_basis: Option<basis::BasisSnapshot>,
    /// Optional warm-start crossover selector snapshot.
    pub initial_crossover: Option<basis::CrossoverSnapshot>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> SolveRequest<'a> {
    /// Creates a [`SolveRequest`] for `problem` at `active_level`.
    #[must_use]
    pub fn new(problem: Arc<problem::MipProblem>, active_level: level::Id) -> Self {
        Self {
            problem,
            active_level,
            held_limits: Vec::new(),
            raw_model: None,
            rescale: None,
            initial_basis: None,
            initial_crossover: None,
            cancel: None,
        }
    }

    /// Attaches held earlier-level limits.
    #[must_use]
    pub fn with_held(mut self, held_limits: Vec<hold::Hold>) -> Self {
        self.held_limits = held_limits;
        self
    }

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`].
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw_model = Some(raw_model);
        self.rescale = Some(rescale);
        self
    }

    /// Attaches optional warm-start basis and crossover snapshots.
    #[must_use]
    pub fn with_warm_start(
        mut self,
        basis: Option<basis::BasisSnapshot>,
        crossover: Option<basis::CrossoverSnapshot>,
    ) -> Self {
        self.initial_basis = basis;
        self.initial_crossover = crossover;
        self
    }

    /// Attaches an optional cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Solves a single-level or multi-level [`problem::MipProblem`] end-to-end under `cfg` using
/// [`lex::LexOrchestrator`] and [`coordinator::EpochCoordinator`].
pub fn solve(
    problem: Arc<problem::MipProblem>,
    cfg: &config::EngineConfig,
) -> Result<lex::SolveOutcome, ExecutiveError> {
    let execution = cfg.execution.to_core_execution()?;
    solve_with(problem, cfg, execution, None)
}

/// Solves `problem` under `cfg` with an explicit [`exec::Execution`] policy (such as a shared
/// [`exec::ThreadPool`]) and optional [`clock::CancelToken`].
pub fn solve_with(
    problem: Arc<problem::MipProblem>,
    cfg: &config::EngineConfig,
    execution: exec::Execution,
    cancel: Option<&clock::CancelToken>,
) -> Result<lex::SolveOutcome, ExecutiveError> {
    let mut opts = lex::SolveOptions::new().with_execution(execution);
    opts.cancel = cancel.cloned();

    lex::LexOrchestrator::new()
        .solve(problem, cfg, &opts)
        .map_err(|err| match err {
            lex::LexError::Executive(e) => *e,
            _other => ExecutiveError::Invariant(invariant::Error::new(&"executive::lex")),
        })
}
