//! Unified Node 0 through parallel branch-and-bound and lexicographic hold orchestration.
//!
//! Coordinates pure-LP dispatch, pre-LP primal racing (`before_lp`), parallel root tasks and
//! cutting-plane loops (`par_root`, `root_cuts`), barrier-synchronous worker epochs (`epoch`,
//! `barrier`, `commit`), deterministic restarts (`restart`), optimal-face tie resolution
//! (`tie_passes`), and persistent lexicographic working formulations (`holds`, `levels`).

use thiserror::Error;

use milp_core::{clock, exec, invariant, problem, proof};
use milp_exact::number;

use crate::branch;
use crate::cert;
use crate::heur;
use crate::kernel::{metrics, model};
use crate::lp_bridge::{basis, direct, session};
use crate::policy;
use crate::presolve::record as presolve_record;
use crate::symmetry;

mod barrier;
mod before_lp;
mod commit;
mod coordinator;
mod driver;
mod epoch;
mod holds;
mod holds_apply;
mod levels;
mod node_tasks;
mod par_root;
mod pure_lp;
mod restart;
mod root;
mod root_cuts;
mod root_tasks;
mod tie_passes;

pub use holds::LexLevelCoordinator;

/// Context wrapping validated [`policy::SearchPolicy`] for search stage coordination.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SearchContext {
    /// Active search orchestration policy.
    pub policy: policy::SearchPolicy,
}

impl SearchContext {
    /// Creates a search context from `policy`.
    #[must_use]
    pub const fn new(policy: policy::SearchPolicy) -> Self {
        Self { policy }
    }
}

/// Exact anytime termination status produced for a level or full multi-level solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SolveStatus {
    /// Proven exact optimality matching incumbent objective and exact dual bound.
    Optimal,
    /// Proven exact primal infeasibility across all feasible assignments and disjunctions.
    Infeasible,
    /// Proven exact dual infeasibility with unbounded minimization ray.
    Unbounded,
    /// Solver proved either primal infeasibility or unboundedness without settling between them.
    InfeasibleOrUnbounded,
    /// Stopped early under a valid budget or cancel request while holding a verified incumbent.
    FeasibleStopped {
        /// Deterministic stop trigger that terminated search.
        reason: clock::StopReason,
    },
    /// Stopped early without a verified primal incumbent; never implies infeasibility.
    UnsettledStopped {
        /// Deterministic stop trigger that terminated search.
        reason: clock::StopReason,
    },
}

/// Lexicographic hold state settled after completing one objective level.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HoldState {
    /// No hold installed (single-level problem or level did not settle cleanly).
    None,
    /// Exact or tolerance hold lowered onto downstream levels in `LexWorkingClone`.
    Enforced {
        /// Held objective level identifier.
        level: problem::objective::LevelId,
        /// Exact rational hold limit enforced on downstream levels.
        bound: number::Rational,
    },
    /// Earlier hold dropped unsettled, cascading downstream validity invalidation.
    DroppedUnsettled {
        /// Earliest dropped objective level identifier.
        level: problem::objective::LevelId,
    },
}

/// Coarse execution stage transitions reported through [`SearchObserver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DriverStage {
    /// Presolve reduction and component analysis.
    Presolve,
    /// Fast pre-LP implied/probing pass and race gate.
    BeforeLpGate,
    /// Parallel root strategies and coordinated Node 0 cutting-plane loop.
    ParRoot,
    /// Barrier-synchronous tree exploration epochs.
    EpochTreeSearch,
    /// Post-incumbent solution polishing stage.
    Polish,
    /// Lexicographic hold tightening and level carry-over transition.
    LexHoldTransition,
}

/// Role assigned to a worker participating in parallel root execution.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootTaskRole {
    /// Main root cutting-plane separation and LP resolve loop.
    CutLoop,
    /// Parallel diving / heuristic root search worker.
    DiveWorker,
    /// Auxiliary alternative-strategy root LP solver.
    AuxLp,
}

/// Task kind planned for one worker slot inside a search epoch.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EpochTaskKind {
    /// Bounded batch of branch-and-bound node evaluations and child generation.
    NodeBatch,
    /// Parallel strong branching probe evaluation.
    StrongBranchProbe,
    /// Targeted heuristic slot execution (`HeuristicSlot`).
    HeuristicSlot(policy::HeuristicSlot),
}

/// Verified incumbent point paired with deterministic search discovery metadata.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IncumbentRecord {
    /// Full verified candidate solution, objective, and source.
    pub point: heur::PrimalCandidate,
    /// Search node sequence at which this incumbent was verified.
    pub found_at_node: u64,
    /// Deterministic sub-tick timestamp within the active level when verified.
    pub found_work_sub_ticks: u64,
    /// Exact rational values across all problem objective levels.
    pub rank_objectives: Vec<number::Rational>,
}

/// Settled result summary for one objective level inside [`SolveOutcome`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelOutcome {
    /// Objective level identifier.
    pub level: problem::objective::LevelId,
    /// Settled or stopped level status.
    pub status: SolveStatus,
    /// Tightest exact dual bound established at this level, if available.
    pub best_dual_bound: Option<number::Rational>,
    /// Best verified primal objective achieved at this level, if any.
    pub best_incumbent: Option<number::Rational>,
    /// Hold enforcement state handed forward to subsequent levels.
    pub hold_state: HoldState,
    /// Total branch-and-bound nodes explored for this level.
    pub nodes_explored: u64,
    /// Deterministic sub-ticks expended on this level.
    pub work_spent_sub_ticks: u64,
}

/// Exact verification witnesses and optional VIPR proof emitted by a solve.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveWitnesses {
    /// Exact global optimality proof across objectives and ties when proven optimal.
    pub optimality: Option<proof::Optimality>,
    /// Exact recession ray witness when proven unbounded.
    pub infeasibility_ray: Option<proof::Ray>,
    /// Exact certificate emission status.
    pub vipr_status: cert::ViprStatus,
    /// Emitted VIPR proof certificate bytes and checksum when `vipr` feature is enabled.
    #[cfg(feature = "vipr")]
    pub vipr_proof: Option<cert::EmittedProof>,
}

/// Complete final result returned by [`SolveDriver::solve`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct SolveOutcome {
    /// Overall terminal or stopped status.
    pub status: SolveStatus,
    /// Verified incumbent solution whenever feasible (`Some` required whenever `FeasibleStopped`).
    pub incumbent: Option<IncumbentRecord>,
    /// Per-level execution outcomes in lexicographic order.
    pub levels: Vec<LevelOutcome>,
    /// Deterministic search work and event counters.
    pub metrics: metrics::Metrics,
    /// Accumulated per-slot heuristic execution statistics.
    pub heuristics: heur::HeuristicLedger,
    /// Exact solution, ray, and certificate witnesses.
    pub witnesses: SolveWitnesses,
}

impl SolveOutcome {
    /// Returns `true` iff the solve proved global optimality with a verified incumbent.
    #[must_use]
    pub const fn is_optimal(&self) -> bool {
        matches!(self.status, SolveStatus::Optimal)
    }

    /// Returns `true` iff a verified primal incumbent solution was found.
    #[must_use]
    pub const fn has_incumbent(&self) -> bool {
        self.incumbent.is_some()
    }
}

/// Structured deterministic search progress event emitted to [`SearchObserver`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SearchEvent {
    /// Driver transitioned into `stage` while solving `level`.
    StageEntered {
        /// Entered solver stage.
        stage: DriverStage,
        /// Active objective level.
        level: problem::objective::LevelId,
    },
    /// Verified strictly improving incumbent accepted during search.
    IncumbentAccepted {
        /// Level at which candidate was evaluated.
        level: problem::objective::LevelId,
        /// Exact objective value of accepted solution.
        objective: number::Rational,
        /// Heuristic or relaxation source identifier.
        source: heur::CandidateSource,
    },
    /// Barrier epoch committed cleanly with monotonic dual bound and node counts.
    EpochCommitted {
        /// Zero-based committed epoch ordinal.
        epoch: u64,
        /// Total nodes explored so far.
        nodes_explored: u64,
        /// Tightest exact dual bound known after commit, if any.
        best_dual_bound: Option<number::Rational>,
    },
    /// Lexicographic level finished execution and recorded hold transition state.
    LexLevelSettled {
        /// Completed level summary.
        outcome: LevelOutcome,
    },
}

/// Observer receiving deterministic coarse search events during [`SolveDriver::solve`].
pub trait SearchObserver {
    /// Receives one deterministic progress event.
    fn on_event(&mut self, event: &SearchEvent);
}

/// Zero-overhead [`SearchObserver`] discarding all events.
#[derive(Clone, Copy, Debug, Default)]
pub struct NullObserver;

impl SearchObserver for NullObserver {
    fn on_event(&mut self, _event: &SearchEvent) {}
}

/// Errors returned by global search orchestration or level coordination.
#[non_exhaustive]
#[derive(Debug, Error)]
pub enum SearchError {
    /// Caller supplied an invalid policy configuration.
    #[error("invalid policy: {error}")]
    InvalidPolicy {
        /// Underlying policy validation error.
        #[from]
        error: policy::PolicyError,
    },
    /// Input model or kernel compilation failed.
    #[error("model error: {detail}")]
    Model {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Presolve reduction encountered an invalid formulation state.
    #[error("presolve error: {error}")]
    Presolve {
        /// Underlying presolve error.
        #[from]
        error: presolve_record::PresolveError,
    },
    /// Symmetry detection or graph compilation failed.
    #[error("symmetry error: {error}")]
    Symmetry {
        /// Underlying symmetry error.
        #[from]
        error: symmetry::SymmetryError,
    },
    /// LP relaxation lower or session solve failed.
    #[error("LP bridge error: {detail}")]
    Lp {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Exact bound/Farkas/rational candidate verification failed.
    #[error("verification error: {detail}")]
    Verify {
        /// Human-readable diagnostic.
        detail: String,
    },
    /// Branch-and-cut node evaluation or branching step failed.
    #[error("branching error: {error}")]
    Branch {
        /// Underlying branch error.
        #[from]
        error: branch::BranchError,
    },
    /// Primal heuristic engine returned an internal fault.
    #[error("heuristic error: {error}")]
    Heur {
        /// Underlying heuristic error.
        #[from]
        error: heur::HeurError,
    },
    /// Parallel worker execution runtime faulted.
    #[error("execution error: {source}")]
    Exec {
        /// Underlying execution runtime error.
        #[from]
        source: exec::ExecError,
    },
    /// Proof recording or emission failed.
    #[cfg(feature = "vipr")]
    #[error("VIPR proof error: {error}")]
    Vipr {
        /// Underlying certification error.
        #[from]
        error: cert::ViprError,
    },
    /// Internal invariant guard failed loudly.
    #[error("invariant violation: {detail}")]
    Invariant {
        /// Exact invariant failure metadata.
        detail: invariant::Error,
    },
}

impl From<model::ModelError> for SearchError {
    fn from(err: model::ModelError) -> Self {
        Self::Model {
            detail: err.to_string(),
        }
    }
}

impl From<direct::DirectError> for SearchError {
    fn from(err: direct::DirectError) -> Self {
        Self::Lp {
            detail: err.to_string(),
        }
    }
}

impl From<session::SessionError> for SearchError {
    fn from(err: session::SessionError) -> Self {
        Self::Lp {
            detail: err.to_string(),
        }
    }
}

impl From<basis::BridgeBasisError> for SearchError {
    fn from(err: basis::BridgeBasisError) -> Self {
        Self::Lp {
            detail: err.to_string(),
        }
    }
}

impl From<invariant::Error> for SearchError {
    fn from(detail: invariant::Error) -> Self {
        Self::Invariant { detail }
    }
}

/// Complete solve request bundling immutable problem definition, policy, execution backend,
/// optional cancel token, optional warm starts, and optional per-level policy overrides.
pub struct SearchRequest<'a> {
    /// Problem to optimize.
    pub problem: &'a problem::Problem,
    /// Validated complete MIP configuration policy.
    pub policy: &'a policy::MipPolicy,
    /// Deterministic single- or multi-worker execution topology.
    pub execution: exec::Execution,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a clock::CancelToken>,
    /// Optional caller-supplied initial variable assignments to verify as warm incumbents.
    pub initial_starts: &'a [Vec<number::Rational>],
    /// Optional per-level policy overrides keyed by [`problem::objective::LevelId`].
    pub level_overrides: Vec<(problem::objective::LevelId, policy::MipPolicy)>,
}

impl<'a> SearchRequest<'a> {
    /// Constructs a [`SearchRequest`] with default inline execution and no initial starts.
    #[must_use]
    pub const fn new(
        problem: &'a problem::Problem,
        policy: &'a policy::MipPolicy,
        execution: exec::Execution,
    ) -> Self {
        Self {
            problem,
            policy,
            execution,
            cancel: None,
            initial_starts: &[],
            level_overrides: Vec::new(),
        }
    }

    /// Attaches a cooperative [`clock::CancelToken`].
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a clock::CancelToken>) -> Self {
        self.cancel = cancel;
        self
    }

    /// Attaches caller-supplied exact rational warm starts for exact verification.
    #[must_use]
    pub const fn with_initial_starts(mut self, starts: &'a [Vec<number::Rational>]) -> Self {
        self.initial_starts = starts;
        self
    }

    /// Attaches independent per-level [`policy::MipPolicy`] overrides keyed by [`problem::objective::LevelId`].
    #[must_use]
    pub fn with_level_overrides(
        mut self,
        overrides: Vec<(problem::objective::LevelId, policy::MipPolicy)>,
    ) -> Self {
        self.level_overrides = overrides;
        self
    }
}

/// Execution interface implemented by the exact Node 0 + B&C + Lex solve driver.
pub trait SolveDriver {
    /// Solves `request` deterministically to optimality, proof of infeasibility/unboundedness,
    /// or earliest anytime stop reason while emitting coarse [`SearchEvent`]s to `observer`.
    fn solve(
        &mut self,
        request: SearchRequest<'_>,
        observer: &mut dyn SearchObserver,
    ) -> Result<SolveOutcome, SearchError>;
}

/// Concrete exact deterministic search driver implementing [`SolveDriver`].
#[derive(Clone, Copy, Debug, Default)]
pub struct KernelSearchDriver;

impl KernelSearchDriver {
    /// Creates a new [`KernelSearchDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SolveDriver for KernelSearchDriver {
    fn solve(
        &mut self,
        request: SearchRequest<'_>,
        observer: &mut dyn SearchObserver,
    ) -> Result<SolveOutcome, SearchError> {
        driver::run_solve_driver(request, observer)
    }
}

/// Persistent lexicographic hold and working-clone coordinator across problem levels.
pub trait LevelCoordinator {
    /// Active objective level currently targeted for solving.
    fn active_level(&self) -> problem::objective::LevelId;

    /// Current hold enforcement state attached to `level`.
    fn hold_state(&self, level: problem::objective::LevelId) -> HoldState;

    /// Transitions level state across levels respecting [`policy::LexHoldPolicy`].
    fn advance_level(
        &mut self,
        outcome: LevelOutcome,
        policy: &policy::LexHoldPolicy,
    ) -> Result<(), SearchError>;
}

/// Computes the cumulative deterministic stop ceiling in sub-ticks combining global
/// `execution.work_limit` and per-level `search.budgets.level_work_limit`.
pub(crate) fn effective_cumulative_limit_sub_ticks(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
) -> Option<u64> {
    let exec_limit = mip_policy
        .execution
        .work_limit
        .map(policy::DetBudget::sub_ticks);
    let level_limit = mip_policy.search.budgets.level_work_limit.map(|budget| {
        global_clock
            .historical_sub_ticks()
            .saturating_add(budget.sub_ticks())
    });

    match (exec_limit, level_limit) {
        (Some(exec_lim), Some(lvl_lim)) => Some(exec_lim.min(lvl_lim)),
        (Some(exec_lim), None) => Some(exec_lim),
        (None, Some(lvl_lim)) => Some(lvl_lim),
        (None, None) => None,
    }
}

/// Returns remaining cumulative deterministic work in sub-ticks before hitting either
/// `execution.work_limit` or `search.budgets.level_work_limit`.
pub(crate) fn remaining_work_sub_ticks(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
) -> Option<u64> {
    effective_cumulative_limit_sub_ticks(mip_policy, global_clock)
        .map(|limit| limit.saturating_sub(global_clock.cumulative_sub_ticks()))
}

/// Evaluates stop conditions on `global_clock` against both `execution.work_limit` and
/// `search.budgets.level_work_limit` plus cooperative `cancel`.
pub(crate) fn check_budget(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
    cancel: Option<&clock::CancelToken>,
) -> clock::CheckOutcome {
    global_clock.check(
        effective_cumulative_limit_sub_ticks(mip_policy, global_clock),
        cancel,
    )
}

/// Returns `true` if cumulative work across levels has reached `execution.work_limit`.
pub(crate) const fn execution_limit_reached(
    mip_policy: &policy::MipPolicy,
    cumulative_sub_ticks: u64,
) -> bool {
    match mip_policy.execution.work_limit {
        Some(limit) => cumulative_sub_ticks >= limit.sub_ticks(),
        None => false,
    }
}
