//! Top-level MIP solver orchestration: single-level branch-and-cut (`EpochCoordinator`),
//! lean multi-level lexicographic coordinator (`LexOrchestrator`), root stage (`root`),
//! intra-epoch barrier runner (`barrier`), pure-LP fast path (`pure_lp`), and lexicographic holds
//! (`holds`).
//!
//! # References
//!
//! - A. H. Land, A. G. Doig (1960). An automatic method of solving discrete programming problems.
//!   Econometrica 28(3):497-520.
//! - Tobias Achterberg, Daniel Junglas, Roland Wunderling (2012). Deterministic parallelization
//!   through atomic task computation. US Patent 8,601,486 B2.
//! - Matthias Ehrgott (2005). Multicriteria Optimization, 2nd edition. Springer, Berlin.

pub mod barrier;
mod commit;
mod coordinator;
mod epoch_exec;
pub mod holds;
mod holds_apply;
mod level_state;
mod levels;
mod node_tasks;
pub mod pure_lp;
pub mod root;
mod root_cuts;
mod root_heuristics;
mod root_tasks;
#[cfg(test)]
mod tests;
mod tie_passes;
mod tree_heur;
mod walk_tasks;

use std::collections::BTreeMap;
use std::sync::Arc;

use thiserror::Error;

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::hold;
use milp_core::{clock, domain, exec, invariant, raw, scale};
use milp_cuts::cut;
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver as lp_solver};
use milp_presolve::outcome as presolve_outcome;

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{self, state};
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

/// Exact classification of a solved or stopped lexicographic level or multi-level problem.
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

/// Warm-start basis and crossover snapshots returned inside [`LevelWitnesses`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct LevelWarmResult {
    /// Opaque root/level basis snapshot for cross-level warm-starting.
    pub basis: Option<basis::BasisSnapshot>,
    /// Opaque crossover selector snapshot for cross-level warm-starting.
    pub crossover: Option<basis::CrossoverSnapshot>,
    /// Exact zero-gap reduced-cost bound fixings valid on the optimal face when presolve preserved
    /// original column coordinates.
    pub(crate) optimal_face_fixings: Vec<(column::Id, domain::Side, i64)>,
}

/// Incumbent, dual bound, recession ray, and warm-start witnesses inside [`LevelResult`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct LevelWitnesses {
    /// Best verified incumbent found during this level, if any.
    pub incumbent: Option<state::IncumbentState>,
    /// Conserved global exact dual lower bound at termination, if available.
    pub dual_bound: Option<number::Rational>,
    /// Verified exact integral recession ray if unbounded or infeasible-or-unbounded.
    pub ray: Option<certificate::Ray>,
    /// Saved basis and crossover snapshots for downstream level warm-starting.
    pub warm_start: LevelWarmResult,
}

/// Outcome returned by [`EpochCoordinator::solve_level`].
#[non_exhaustive]
#[derive(Clone)]
pub struct LevelResult {
    /// Exact classification of this level's outcome.
    pub verdict: LevelVerdict,
    /// Deterministic stop cause.
    pub stop_reason: StopReason,
    /// Primal, dual, ray, and warm-start witnesses proved during this level.
    pub witnesses: LevelWitnesses,
    /// Aggregated deterministic search metrics and work clock.
    pub metrics: metrics::SearchMetrics,
    /// Outcome of VIPR proof generation for this level.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_status: vipr::ViprStatus,
    /// Serialized VIPR 1.0 certificate bytes when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

impl LevelResult {
    /// Creates a [`LevelResult`] with empty witnesses and the given verdict, stop reason, and
    /// metrics.
    #[must_use]
    pub fn new(
        verdict: LevelVerdict,
        stop_reason: StopReason,
        metrics: metrics::SearchMetrics,
    ) -> Self {
        Self {
            verdict,
            stop_reason,
            witnesses: LevelWitnesses::default(),
            metrics,
            #[cfg(feature = "vipr")]
            vipr_status: vipr::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }
}

/// Errors raised by [`EpochCoordinator`] or top-level [`solve`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum SolveError {
    /// Error from `milp-lp` direct LP solver.
    #[error("LP solver error: {0}")]
    Lp(#[from] lp_solver::LpError),
    /// Error from warm-started node LP relaxation solver.
    #[error("node LP error: {0}")]
    NodeLp(#[from] lp_node::NodeError),
    /// Cutting-plane separation error.
    #[error("cut separation error: {0}")]
    Cuts(#[from] cut::CutError),
    /// Error from parallel worker execution pool.
    #[error("execution pool error: {0}")]
    Exec(#[from] exec::ExecError),
    /// Error from `milp-presolve`.
    #[error("presolve error: {0}")]
    Presolve(#[from] presolve_outcome::PresolveError),
    /// Configuration validation error.
    #[error("configuration error: {0}")]
    Config(#[from] types::ConfigError),
    /// Requested lexicographic objective level does not exist on the problem.
    #[error("invalid objective level {0:?}")]
    InvalidLevel(level::Id),
    /// Internal solver invariant violation.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
    /// Node execution step fault.
    #[error("node step failed: {0}")]
    NodeStep(String),
    /// VIPR certification prerequisite or serialization error.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[error("VIPR proof error: {0}")]
    Vipr(#[from] vipr::ViprError),
}

impl From<node::NodeStepError> for SolveError {
    fn from(err: node::NodeStepError) -> Self {
        match err {
            node::NodeStepError::NodeLp(e) => Self::NodeLp(e),
            #[cfg(feature = "vipr")]
            node::NodeStepError::Vipr(e) => Self::Vipr(e),
            other => Self::NodeStep(other.to_string()),
        }
    }
}

/// Read-only deterministic progress event emitted by [`EpochCoordinator`] and [`LexOrchestrator`].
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

/// Problem identity and held limits inside [`SolveRequest`].
#[non_exhaustive]
#[derive(Clone)]
pub struct SolveRequestInput {
    /// Target MIP problem for this level.
    pub problem: Arc<problem::MipProblem>,
    /// Active objective level identifier.
    pub active_level: level::Id,
    /// Held limits from earlier settled lexicographic levels.
    pub held_limits: Vec<hold::Hold>,
    /// Exact arbitrary-precision held limits paired with [`Self::held_limits`].
    pub(crate) exact_held_limits: Vec<(level::Id, number::Rational)>,
}

/// Optional unscaled raw model handles inside [`SolveRequest`] and [`SolveOptions`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct SolveRawHandles {
    /// Optional unscaled raw model for independent exact checking.
    pub raw_model: Option<Arc<raw::RawModel>>,
    /// Optional rescaling map pairing the working problem with `raw_model`.
    pub rescale: Option<Arc<scale::Rescale>>,
}

/// Optional warm-start basis and crossover snapshots inside [`SolveRequest`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct SolveWarmStart {
    /// Optional warm-start basis snapshot.
    pub initial_basis: Option<basis::BasisSnapshot>,
    /// Optional warm-start crossover selector snapshot.
    pub initial_crossover: Option<basis::CrossoverSnapshot>,
}

/// Request parameters for solving a single lexicographic level through [`EpochCoordinator`].
#[non_exhaustive]
pub struct SolveRequest<'a> {
    /// Target MIP problem, active objective level, and held earlier-level limits.
    pub input: SolveRequestInput,
    /// Optional unscaled raw model and rescaling map.
    pub raw: SolveRawHandles,
    /// Optional warm-start basis and crossover snapshots.
    pub warm_start: SolveWarmStart,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
}

impl<'a> SolveRequest<'a> {
    /// Creates a [`SolveRequest`] for `problem` at `active_level`.
    #[must_use]
    pub fn new(problem: Arc<problem::MipProblem>, active_level: level::Id) -> Self {
        Self {
            input: SolveRequestInput {
                problem,
                active_level,
                held_limits: Vec::new(),
                exact_held_limits: Vec::new(),
            },
            raw: SolveRawHandles::default(),
            warm_start: SolveWarmStart::default(),
            cancel: None,
        }
    }

    /// Attaches held earlier-level limits.
    #[must_use]
    pub fn with_held(mut self, held_limits: Vec<hold::Hold>) -> Self {
        self.input.held_limits = held_limits;
        self
    }

    /// Attaches exact arbitrary-precision held earlier-level limits.
    #[must_use]
    pub(crate) fn with_exact_held(
        mut self,
        exact_held_limits: Vec<(level::Id, number::Rational)>,
    ) -> Self {
        self.input.exact_held_limits = exact_held_limits;
        self
    }

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`].
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.raw_model = Some(raw_model);
        self.raw.rescale = Some(rescale);
        self
    }

    /// Attaches an optional [`scale::Rescale`] without a raw model.
    #[must_use]
    pub fn with_rescale(mut self, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.rescale = Some(rescale);
        self
    }

    /// Attaches optional warm-start basis and crossover snapshots.
    #[must_use]
    pub fn with_warm_start(
        mut self,
        basis: Option<basis::BasisSnapshot>,
        crossover: Option<basis::CrossoverSnapshot>,
    ) -> Self {
        self.warm_start.initial_basis = basis;
        self.warm_start.initial_crossover = crossover;
        self
    }

    /// Attaches an optional cooperative cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Whether earlier-level held limits have already been lowered into `LevelInput::problem`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum HoldLowering {
    #[default]
    Unlowered,
    Lowered,
}

/// Problem, objective level, holds, and hold table inside [`LevelSpec`].
#[non_exhaustive]
#[derive(Clone)]
pub struct LevelInput {
    /// Unreduced level problem (with earlier-level holds already lowered into rows/bounds).
    pub problem: Arc<problem::MipProblem>,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Active held limits from earlier levels.
    pub held_limits: Vec<hold::Hold>,
    /// Exact arbitrary-precision held limits paired with [`Self::held_limits`].
    pub(crate) exact_held_limits: Vec<(level::Id, number::Rational)>,
    /// Whether active holds have already been lowered into `problem`.
    pub(crate) hold_lowering: HoldLowering,
    /// Optional outer lexicographic [`holds::HoldTable`] for cross-level validity filtering.
    pub hold_table: Option<holds::HoldTable>,
}

/// Optional warm-start basis, crossover, and initial incumbent inside [`LevelSpec`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct LevelWarmStart {
    /// Optional warm-start basis snapshot from an earlier level.
    pub basis: Option<basis::BasisSnapshot>,
    /// Optional warm-start crossover snapshot from an earlier level.
    pub crossover: Option<basis::CrossoverSnapshot>,
    /// Optional pre-verified initial incumbent for warm-starting search and cutoffs.
    pub incumbent: Option<state::IncumbentState>,
}

/// Solver configuration, execution policy, and worker solve identifier inside [`LevelSpec`].
#[non_exhaustive]
#[derive(Clone)]
pub struct LevelExecution {
    /// Validated solver configuration.
    pub cfg: Arc<config::EngineConfig>,
    /// Execution backend policy.
    pub execution: exec::Execution,
    /// Unique solve identifier for pool worker isolation.
    pub solve_id: exec::SolveId,
}

/// Decomposed immutable inputs for solving a single lexicographic objective level.
#[non_exhaustive]
#[derive(Clone)]
pub struct LevelSpec {
    /// Working problem, active level, held limits, and hold validity table.
    pub input: LevelInput,
    /// Optional unscaled raw model and rescaling handles.
    pub raw: SolveRawHandles,
    /// Optional basis, crossover, and pre-verified initial incumbent.
    pub warm_start: LevelWarmStart,
    /// Solver configuration, execution backend, and solve identifier.
    pub execution: LevelExecution,
}

impl LevelSpec {
    /// Creates a [`LevelSpec`] from a [`SolveRequest`], `cfg`, `execution`, and `solve_id`.
    #[must_use]
    pub fn from_request(
        req: &SolveRequest<'_>,
        cfg: Arc<config::EngineConfig>,
        execution: exec::Execution,
        solve_id: exec::SolveId,
    ) -> Self {
        Self {
            input: LevelInput {
                problem: Arc::clone(&req.input.problem),
                active_level: req.input.active_level,
                held_limits: req.input.held_limits.clone(),
                exact_held_limits: req.input.exact_held_limits.clone(),
                hold_lowering: HoldLowering::Unlowered,
                hold_table: None,
            },
            raw: req.raw.clone(),
            warm_start: LevelWarmStart {
                basis: req.warm_start.initial_basis.clone(),
                crossover: req.warm_start.initial_crossover,
                incumbent: None,
            },
            execution: LevelExecution {
                cfg,
                execution,
                solve_id,
            },
        }
    }

    /// Attaches a pre-verified initial incumbent for warm-starting search and cutoffs.
    #[must_use]
    pub fn with_initial_incumbent(mut self, incumbent: Option<state::IncumbentState>) -> Self {
        self.warm_start.incumbent = incumbent;
        self
    }

    /// Attaches an outer lexicographic [`holds::HoldTable`] for cross-level validity filtering.
    #[must_use]
    pub fn with_hold_table(mut self, hold_table: holds::HoldTable) -> Self {
        self.input.hold_table = Some(hold_table);
        self
    }

    /// Marks whether earlier-level holds have already been lowered into `input.problem`.
    #[must_use]
    pub(crate) const fn with_holds_lowered(mut self, lowering: HoldLowering) -> Self {
        self.input.hold_lowering = lowering;
        self
    }
}

/// Optional runtime handles passed into [`EpochCoordinator`].
#[non_exhaustive]
#[derive(Default)]
pub struct LevelRuntime<'c, 'o, 't> {
    /// Optional cooperative cancellation signal.
    pub cancel: Option<&'c clock::CancelToken>,
    /// Optional read-only progress observer.
    pub observer: Option<&'o mut (dyn ProgressObserver + 't)>,
    /// Cumulative deterministic work units spent in earlier levels (for progress reporting).
    pub prior_work: u64,
}

impl<'c, 'o, 't> LevelRuntime<'c, 'o, 't> {
    /// Creates a runtime handle with optional `cancel`.
    #[must_use]
    pub const fn new(cancel: Option<&'c clock::CancelToken>) -> Self {
        Self {
            cancel,
            observer: None,
            prior_work: 0,
        }
    }

    /// Attaches a read-only progress observer.
    #[must_use]
    pub fn with_observer<'n, 'nt>(
        self,
        observer: Option<&'n mut (dyn ProgressObserver + 'nt)>,
    ) -> LevelRuntime<'c, 'n, 'nt> {
        LevelRuntime {
            cancel: self.cancel,
            observer,
            prior_work: self.prior_work,
        }
    }

    /// Sets cumulative work units spent in prior lexicographic levels.
    #[must_use]
    pub const fn with_prior_work(mut self, prior_work: u64) -> Self {
        self.prior_work = prior_work;
        self
    }
}

/// Deterministic epoch-synchronized single-level branch-and-cut coordinator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EpochCoordinator;

impl EpochCoordinator {
    /// Creates an [`EpochCoordinator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Solves the single lexicographic level described by `spec` under `runtime`.
    pub fn solve_level(
        &self,
        spec: LevelSpec,
        runtime: LevelRuntime<'_, '_, '_>,
    ) -> Result<LevelResult, SolveError> {
        coordinator::run_epoch_coordinator(spec, runtime)
    }
}

/// Errors raised during lexicographic multi-level orchestration or hold computation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LexError {
    /// Underlying single-level solve failure.
    #[error("solve failed: {0}")]
    Solve(Box<SolveError>),
    /// Problem had zero objective levels or an invalid level identifier.
    #[error("problem contains no objective levels")]
    NoLevels,
    /// Multi-component input list was empty or disagreed on level count.
    #[error("invalid multi-component configuration")]
    InvalidComponents,
    /// Hold computation or application failed.
    #[error(transparent)]
    Hold(#[from] holds::HoldError),
    /// Underlying LP solver failed during twin verification.
    #[error("twin verification LP error: {0}")]
    TwinLp(#[from] lp_solver::LpError),
}

impl From<SolveError> for LexError {
    fn from(err: SolveError) -> Self {
        Self::Solve(Box::new(err))
    }
}

/// Execution backend, initial incumbent, and cancellation options inside [`SolveOptions`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct SolveRuntimeOptions {
    /// Optional explicit execution backend (such as a caller-owned [`exec::ThreadPool`]).
    pub execution: Option<exec::Execution>,
    /// Optional pre-verified initial incumbent for single-component solving.
    pub initial_incumbent: Option<state::IncumbentState>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<clock::CancelToken>,
}

/// Caller options for [`LexOrchestrator::solve`] and [`LexOrchestrator::solve_components`].
#[non_exhaustive]
#[derive(Clone, Default)]
pub struct SolveOptions {
    /// Per-level configuration overrides keyed by [`level::Id`].
    pub level_overrides: BTreeMap<level::Id, holds::LevelOptions>,
    /// Per-level multi-component objective combination mode (`Sum` or `Max`).
    pub level_combinations: BTreeMap<level::Id, holds::Combination>,
    /// Optional execution backend, initial incumbent, and cancellation token.
    pub runtime: SolveRuntimeOptions,
    /// Optional unscaled raw model and rescaling map for single-component exact checking.
    pub raw: SolveRawHandles,
}

impl SolveOptions {
    /// Creates default [`SolveOptions`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit [`exec::Execution`] backend.
    #[must_use]
    pub fn with_execution(mut self, execution: exec::Execution) -> Self {
        self.runtime.execution = Some(execution);
        self
    }

    /// Attaches per-level configuration overrides for `level`.
    #[must_use]
    pub fn with_level_override(mut self, level: level::Id, options: holds::LevelOptions) -> Self {
        self.level_overrides.insert(level, options);
        self
    }

    /// Sets [`holds::Combination`] (`Sum` or `Max`) for `level`.
    #[must_use]
    pub fn with_level_combination(
        mut self,
        level: level::Id,
        combination: holds::Combination,
    ) -> Self {
        self.level_combinations.insert(level, combination);
        self
    }

    /// Attaches unscaled [`raw::RawModel`] and [`scale::Rescale`] for independent raw checking.
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.raw_model = Some(raw_model);
        self.raw.rescale = Some(rescale);
        self
    }

    /// Attaches an optional [`scale::Rescale`] for unscaled hold and outcome translation.
    #[must_use]
    pub fn with_rescale(mut self, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.rescale = Some(rescale);
        self
    }

    /// Attaches a pre-verified initial incumbent for single-component solving.
    #[must_use]
    pub fn with_initial_incumbent(mut self, incumbent: state::IncumbentState) -> Self {
        self.runtime.initial_incumbent = Some(incumbent);
        self
    }

    /// Attaches a cooperative [`clock::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, cancel: clock::CancelToken) -> Self {
        self.runtime.cancel = Some(cancel);
        self
    }
}

/// Objective level identity, terminal verdict, stop cause, and installed hold for [`LevelOutcomeRecord`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelRecordStatus {
    /// Objective level identifier.
    pub level: level::Id,
    /// Terminal verdict at this level.
    pub verdict: LevelVerdict,
    /// Stop reason at this level.
    pub stop_reason: StopReason,
    /// Hold mode installed for subsequent levels.
    pub hold_kind: holds::HoldKind,
}

/// Objective value and proven dual lower bound for [`LevelOutcomeRecord`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LevelRecordBounds {
    /// Combined objective value at this level (or component value for single-component).
    pub objective_value: Option<number::Rational>,
    /// Dual lower bound proved at this level.
    pub dual_bound: Option<number::Rational>,
}

/// Per-level execution summary recorded inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct LevelOutcomeRecord {
    /// Objective level identity, verdict, stop reason, and installed hold mode.
    pub status: LevelRecordStatus,
    /// Combined objective value and dual lower bound at this level.
    pub bounds: LevelRecordBounds,
    /// Deterministic search metrics accumulated during this level.
    pub metrics: metrics::SearchMetrics,
    /// Certification outcome for this level when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_status: vipr::ViprStatus,
    /// Serialized VIPR 1.0 certificate bytes for this level when single-component `certified` mode
    /// and the `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

impl LevelOutcomeRecord {
    /// Creates a [`LevelOutcomeRecord`] summarizing one lexicographic level.
    #[must_use]
    pub fn new(
        status: LevelRecordStatus,
        bounds: LevelRecordBounds,
        metrics: metrics::SearchMetrics,
    ) -> Self {
        Self {
            status,
            bounds,
            metrics,
            #[cfg(feature = "vipr")]
            vipr_status: vipr::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            vipr_proof: None,
        }
    }

    /// Attaches a serialized per-level VIPR certificate and status to this record.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_outcome(mut self, status: vipr::ViprStatus, proof: Option<Vec<u8>>) -> Self {
        self.vipr_status = status;
        self.vipr_proof = proof;
        self
    }

    /// Attaches a serialized per-level VIPR certificate to this record.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_proof(mut self, proof: Option<Vec<u8>>) -> Self {
        if proof.is_some() {
            self.vipr_status = vipr::ViprStatus::Certified;
        }
        self.vipr_proof = proof;
        self
    }
}

/// Aggregate verdict and stop cause inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SolveStatus {
    /// Aggregate terminal verdict across all solved levels.
    pub verdict: LevelVerdict,
    /// Stop cause terminating the solve.
    pub stop_reason: StopReason,
}

/// Per-level objective values, dual lower bounds, and records inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct OutcomeLevels {
    /// Exact objective values across all problem levels for the final incumbent, if any.
    pub level_values: Vec<number::Rational>,
    /// Dual lower bounds per level in priority order.
    pub dual_bounds: Vec<Option<number::Rational>>,
    /// Per-level execution summaries.
    pub records: Vec<LevelOutcomeRecord>,
}

/// Verified recession ray paired with its improving lexicographic level.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct RayWitness {
    /// Verified improving integral recession ray.
    pub ray: certificate::Ray,
    /// Level at which `ray` improves the objective.
    pub level: level::Id,
}

/// Primal incumbents, optional ray witness, and optional VIPR certificate inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct OutcomeWitnesses {
    /// Best verified primal incumbent (for single-component solves), if any.
    pub incumbent: Option<state::IncumbentState>,
    /// Per-component incumbents (populated for multi-component solves).
    pub component_incumbents: Vec<Option<state::IncumbentState>>,
    /// Verified improving integral recession ray and improving level, if unbounded.
    pub ray: Option<RayWitness>,
    /// Serialized VIPR 1.0 certificate bytes when `certified` mode and `vipr` feature are active.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    pub vipr_proof: Option<Vec<u8>>,
}

/// Canonical multi-level lexicographic solve outcome returned by [`LexOrchestrator`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Aggregate verdict and stop reason across all solved levels.
    pub status: SolveStatus,
    /// Exact per-level values, dual bounds, and level outcome records.
    pub levels: OutcomeLevels,
    /// Incumbent, recession ray, and optional VIPR proof witnesses.
    pub witnesses: OutcomeWitnesses,
    /// Aggregated deterministic search metrics across all levels and components.
    pub metrics: metrics::SearchMetrics,
}

impl SolveOutcome {
    /// Creates a [`SolveOutcome`] from terminal verdict, stop reason, and metrics.
    #[must_use]
    pub fn new(
        verdict: LevelVerdict,
        stop_reason: StopReason,
        metrics: metrics::SearchMetrics,
    ) -> Self {
        Self {
            status: SolveStatus {
                verdict,
                stop_reason,
            },
            levels: OutcomeLevels::default(),
            witnesses: OutcomeWitnesses::default(),
            metrics,
        }
    }

    /// Returns aggregate terminal [`LevelVerdict`].
    #[must_use]
    pub const fn verdict(&self) -> LevelVerdict {
        self.status.verdict
    }

    /// Returns deterministic [`StopReason`].
    #[must_use]
    pub const fn stop_reason(&self) -> StopReason {
        self.status.stop_reason
    }

    /// Returns the best verified single-component incumbent, if any.
    #[must_use]
    pub const fn incumbent(&self) -> Option<&state::IncumbentState> {
        self.witnesses.incumbent.as_ref()
    }

    /// Attaches a serialized VIPR certificate to this outcome.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_proof(mut self, proof: Option<Vec<u8>>) -> Self {
        self.witnesses.vipr_proof = proof;
        self
    }
}

/// Outer lexicographic multi-level orchestrator.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LexOrchestrator;

impl LexOrchestrator {
    /// Creates a [`LexOrchestrator`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Solves a single-component `problem` across all lexicographic levels under `cfg` and `opts`.
    pub fn solve(
        &self,
        problem: Arc<problem::MipProblem>,
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
    ) -> Result<SolveOutcome, LexError> {
        self.solve_with_observer(problem, cfg, opts, None)
    }

    /// Solves a single-component `problem` while streaming read-only progress events to `observer`.
    pub fn solve_with_observer(
        &self,
        problem: Arc<problem::MipProblem>,
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
        observer: Option<&mut dyn ProgressObserver>,
    ) -> Result<SolveOutcome, LexError> {
        let mut comp = holds::ComponentInput::new(problem);
        if let Some(rm) = &opts.raw.raw_model {
            comp.raw_model = Some(Arc::clone(rm));
        }
        if let Some(rs) = &opts.raw.rescale {
            comp.rescale = Some(Arc::clone(rs));
        }

        self.solve_components_with_observer(&[comp], cfg, opts, observer)
    }

    /// Solves one or more independent `components` across all shared lexicographic levels,
    /// enforcing `Sum`/`Max` holds, validity filtering, and twin verification.
    pub fn solve_components(
        &self,
        components: &[holds::ComponentInput],
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
    ) -> Result<SolveOutcome, LexError> {
        self.solve_components_with_observer(components, cfg, opts, None)
    }

    /// Solves one or more independent `components` across all shared lexicographic levels while
    /// delivering read-only progress events to `observer`.
    pub fn solve_components_with_observer(
        &self,
        components: &[holds::ComponentInput],
        cfg: &config::EngineConfig,
        opts: &SolveOptions,
        observer: Option<&mut dyn ProgressObserver>,
    ) -> Result<SolveOutcome, LexError> {
        levels::solve_components_with_observer(components, cfg, opts, observer)
    }
}

/// Solves a single-level or multi-level [`problem::MipProblem`] end-to-end under `cfg` using
/// [`LexOrchestrator`] and [`EpochCoordinator`].
pub fn solve(
    problem: Arc<problem::MipProblem>,
    cfg: &config::EngineConfig,
) -> Result<SolveOutcome, SolveError> {
    let execution = cfg.runtime.execution.to_core_execution()?;
    solve_with(problem, cfg, execution, None)
}

/// Solves `problem` under `cfg` with an explicit [`exec::Execution`] policy (such as a shared
/// [`exec::ThreadPool`]) and optional [`clock::CancelToken`].
pub fn solve_with(
    problem: Arc<problem::MipProblem>,
    cfg: &config::EngineConfig,
    execution: exec::Execution,
    cancel: Option<&clock::CancelToken>,
) -> Result<SolveOutcome, SolveError> {
    let mut opts = SolveOptions::new().with_execution(execution);
    opts.runtime.cancel = cancel.cloned();

    LexOrchestrator::new()
        .solve(problem, cfg, &opts)
        .map_err(|err| match err {
            LexError::Solve(e) => *e,
            _other => SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::lex")),
        })
}
