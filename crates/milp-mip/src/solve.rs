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
pub mod holds;
pub mod pure_lp;
pub mod root;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use thiserror::Error;

use milp_core::certificate;
use milp_core::model::{column, level, problem};
use milp_core::space::{acceptor, hold, solution};
use milp_core::{check, clock, domain, exec, invariant, raw, row_origin, scale};
use milp_cuts::{cut, pool};
use milp_exact::number;
use milp_lp::{basis, node as lp_node, solver as lp_solver, structure};
use milp_presolve::{outcome as presolve_outcome, postsolve, primal, scheduler as presolve_sched};

use crate::config;
use crate::config::types;
use crate::metrics;
use crate::node::{self, branch, conflict, state, store};
use crate::schedule::{self, heuristics, restart};

#[cfg(feature = "vipr")]
use crate::vipr::{self, dag, stitch};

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

    /// Attaches optional unscaled [`raw::RawModel`] and [`scale::Rescale`].
    #[must_use]
    pub fn with_raw(mut self, raw_model: Arc<raw::RawModel>, rescale: Arc<scale::Rescale>) -> Self {
        self.raw.raw_model = Some(raw_model);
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

#[derive(Clone, Default)]
pub(crate) struct IncumbentArcSnapshot {
    pub rank: Option<solution::Rank>,
    pub values: Option<Arc<Vec<i64>>>,
}

#[derive(Clone)]
pub(crate) struct CutArcSnapshot {
    pub shared_cuts: Arc<Vec<(row_origin::RowRef, cut::Cut)>>,
    pub cut_pool: Arc<pool::CutPool>,
    pub cuts_rev: u64,
}

#[derive(Clone)]
pub(crate) struct LearningArcSnapshot {
    pub global_fixings: Arc<Vec<state::GlobalFixing>>,
    pub conflict_clauses: Arc<conflict::ConflictClauseStore>,
    pub pseudocosts: Arc<branch::PseudocostTable>,
}

pub(crate) struct SharedArcCache {
    pub root_primals: Option<Arc<Vec<f64>>>,
    pub incumbent: IncumbentArcSnapshot,
    pub cuts: CutArcSnapshot,
    pub learning: LearningArcSnapshot,
}

impl SharedArcCache {
    fn new(shared: &state::SharedState) -> Self {
        Self {
            root_primals: None,
            incumbent: IncumbentArcSnapshot::default(),
            cuts: CutArcSnapshot {
                shared_cuts: Arc::new(Vec::new()),
                cut_pool: Arc::new(shared.cuts.cut_pool.clone()),
                cuts_rev: 1,
            },
            learning: LearningArcSnapshot {
                global_fixings: Arc::new(shared.tree.global_fixings.clone()),
                conflict_clauses: Arc::new(shared.cuts.conflict_clauses.clone()),
                pseudocosts: Arc::new(shared.tree.pseudocosts.clone()),
            },
        }
    }

    pub(crate) fn refresh_cuts(&mut self, shared: &state::SharedState, active_level: level::Id) {
        let cuts: Vec<(row_origin::RowRef, cut::Cut)> = shared
            .cuts
            .cut_pool
            .cuts_valid_at(active_level, None)
            .into_iter()
            .map(|(rref, c)| (rref, c.clone()))
            .collect();
        self.cuts.shared_cuts = Arc::new(cuts);
        self.cuts.cut_pool = Arc::new(shared.cuts.cut_pool.clone());
        self.cuts.cuts_rev = self.cuts.cuts_rev.saturating_add(1);
    }

    fn refresh_clauses(&mut self, shared: &state::SharedState) {
        self.learning.conflict_clauses = Arc::new(shared.cuts.conflict_clauses.clone());
    }

    fn refresh_pseudocosts(&mut self, shared: &state::SharedState) {
        self.learning.pseudocosts = Arc::new(shared.tree.pseudocosts.clone());
    }

    fn refresh_fixings(&mut self, shared: &state::SharedState) {
        self.learning.global_fixings = Arc::new(shared.tree.global_fixings.clone());
    }

    fn clear_on_root_restart(&mut self, shared: &state::SharedState, active_level: level::Id) {
        self.root_primals = None;
        self.incumbent = IncumbentArcSnapshot::default();
        self.refresh_fixings(shared);
        self.refresh_cuts(shared, active_level);
        self.refresh_clauses(shared);
        self.refresh_pseudocosts(shared);
    }
}

pub(crate) struct SharedSearchState {
    pub ctx: Arc<state::LevelContext>,
    pub state: state::SharedState,
    pub cache: SharedArcCache,
}

#[derive(Default)]
pub(crate) struct LevelRootWarm {
    pub basis: Option<basis::BasisSnapshot>,
    pub crossover: Option<basis::CrossoverSnapshot>,
    pub reduced_costs: Option<state::SafeReducedCostTable>,
}

#[derive(Default)]
pub(crate) struct RootStatusFlags {
    pub verified_ray: Option<certificate::Ray>,
    pub unbounded_relaxation: bool,
}

#[derive(Default)]
pub(crate) struct ObserverWatermarks {
    pub last_observed_inc: Option<number::Rational>,
    pub last_observed_bound: Option<number::Rational>,
}

pub(crate) struct RootSearchState {
    pub primals: Option<Vec<f64>>,
    pub warm: LevelRootWarm,
    pub status: RootStatusFlags,
    pub observers: ObserverWatermarks,
}

pub(crate) struct SearchSchedulerState {
    pub policy: schedule::PolicyState,
    pub paused_nodes: BTreeMap<clock::WorkerId, store::NodeRecord>,
    pub pending_sb: Option<schedule::PendingStrongBranch>,
    pub generation: u16,
}

#[derive(Default)]
pub(crate) struct LevelProofState {
    #[cfg(feature = "vipr")]
    pub recorder: Option<vipr::ViprRecorder>,
    #[cfg(feature = "vipr")]
    pub root_claim: Option<dag::ProvedClaim>,
}

/// Decomposed coordinator-owned mutable state (`shared`, `root`, `scheduler`, `proof`) for a
/// single lexicographic level solve (`BarrierRunner` owns the worker slots).
pub(crate) struct LevelState {
    pub shared: SharedSearchState,
    pub root: RootSearchState,
    pub scheduler: SearchSchedulerState,
    #[cfg_attr(
        not(feature = "vipr"),
        expect(dead_code, reason = "populates VIPR proof recorder under feature vipr")
    )]
    pub proof: LevelProofState,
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
        mut runtime: LevelRuntime<'_, '_, '_>,
    ) -> Result<LevelResult, SolveError> {
        let problem = &spec.input.problem;
        let active_level = spec.input.active_level;
        let cfg = &spec.execution.cfg;
        if problem.objectives().level(active_level).is_none() {
            return Err(SolveError::InvalidLevel(active_level));
        }

        #[cfg(feature = "vipr")]
        let mut vipr_recorder = if cfg.certified.is_on() {
            Some(vipr::ViprRecorder::new(
                problem,
                active_level,
                cfg,
                &spec.execution.execution,
                spec.raw.rescale.as_deref(),
            )?)
        } else {
            None
        };

        if let Some(cancel_tok) = runtime.cancel
            && cancel_tok.is_cancelled()
        {
            let m = metrics::SearchMetrics::new(cfg.work.family_weights(), cfg.heur.pace.lp_floor);
            let res = LevelResult::new(LevelVerdict::Unknown, StopReason::Cancelled, m);
            #[cfg(feature = "vipr")]
            if let Some(ref mut rec) = vipr_recorder {
                let mut res = res;
                res.vipr_proof = Some(rec.finish_and_emit(None, None)?);
                return Ok(res);
            }
            return Ok(res);
        }

        if pure_lp::is_pure_lp(problem, cfg) {
            let mut req = SolveRequest::new(Arc::clone(problem), active_level)
                .with_held(spec.input.held_limits.clone())
                .with_cancel(runtime.cancel);
            if let (Some(rm), Some(rs)) = (&spec.raw.raw_model, &spec.raw.rescale) {
                req = req.with_raw(Arc::clone(rm), Arc::clone(rs));
            }
            req.warm_start.initial_basis = spec.warm_start.basis.clone();
            req.warm_start.initial_crossover = spec.warm_start.crossover;
            let res = pure_lp::solve_pure_lp(&req, cfg)?;
            if let Some(obs) = runtime.observer.as_deref_mut() {
                let total_work = runtime.prior_work.saturating_add(res.metrics.total_raw());
                if let Some(ref inc) = res.witnesses.incumbent {
                    obs.on_event(&ProgressEvent::Incumbent {
                        level: active_level,
                        objective: inc.candidate.active_value.clone(),
                        work_units: total_work,
                    });
                }
                if let Some(ref bound) = res.witnesses.dual_bound {
                    obs.on_event(&ProgressEvent::Bound {
                        level: active_level,
                        bound: bound.clone(),
                        work_units: total_work,
                    });
                }
            }
            return Ok(res);
        }

        let effective_execution =
            schedule::select_effective_execution(&spec.execution.execution, &cfg.work, problem);

        let mut init_clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, cfg.work.family_weights());
        let (reduced_problem, postsolve_map, structure_store, presolve_infeasible) =
            run_initial_presolve(&spec, &mut init_clock, runtime.cancel)?;
        let presolve_raw = init_clock.spent_raw();

        if presolve_infeasible {
            return Ok(early_presolve_result(
                cfg,
                init_clock,
                presolve_raw,
                LevelVerdict::Infeasible,
                StopReason::Completed,
            ));
        }
        if is_cancelled(runtime.cancel) {
            return Ok(early_presolve_result(
                cfg,
                init_clock,
                presolve_raw,
                LevelVerdict::Unknown,
                StopReason::Cancelled,
            ));
        }
        if cfg
            .work
            .work_limit
            .is_some_and(|limit| presolve_raw >= limit)
        {
            return Ok(early_presolve_result(
                cfg,
                init_clock,
                presolve_raw,
                LevelVerdict::Unknown,
                StopReason::WorkLimit,
            ));
        }

        let mut ctx = state::LevelContext::new(
            reduced_problem,
            Arc::clone(problem),
            postsolve_map,
            &structure_store,
            active_level,
            spec.input.held_limits.clone(),
        );
        if let Some(ref ht) = spec.input.hold_table {
            let filtered = holds::filter_structure(&structure_store, ht, active_level);
            let mut base_validity = ctx.problems.problem.validity();
            let entry_val = ht.level_entry_validity(active_level);
            base_validity = base_validity.join(entry_val).unwrap_or(base_validity);
            for h in &spec.input.held_limits {
                let after_h = level::View::new(h.level(), level::Position::Earlier).after();
                base_validity = base_validity.join(after_h).unwrap_or(base_validity);
            }
            ctx = ctx.with_hold_filtered(filtered, base_validity);
        }
        if let (Some(rm), Some(rs)) = (&spec.raw.raw_model, &spec.raw.rescale) {
            ctx = ctx.with_raw(Arc::clone(rm), Arc::clone(rs));
        }
        let ctx_arc = Arc::new(ctx);

        let mut shared_state =
            state::SharedState::new(ctx_arc.problems.problem.columns().len(), cfg);
        if presolve_raw > 0 {
            let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
            d.record_phase(metrics::Phase::Presolve, presolve_raw);
            d.work.clock_delta = Some(init_clock.take_delta());
            shared_state.metrics.merge_delta(d);
        }

        let mut runner = barrier::BarrierRunner::new(
            effective_execution,
            spec.execution.solve_id,
            &ctx_arc,
            0,
            cfg,
        )?;

        let arc_cache = SharedArcCache::new(&shared_state);
        let mut st = LevelState {
            shared: SharedSearchState {
                ctx: ctx_arc,
                state: shared_state,
                cache: arc_cache,
            },
            root: RootSearchState {
                primals: None,
                warm: LevelRootWarm::default(),
                status: RootStatusFlags::default(),
                observers: ObserverWatermarks::default(),
            },
            scheduler: SearchSchedulerState {
                policy: schedule::PolicyState::new(),
                paused_nodes: BTreeMap::new(),
                pending_sb: None,
                generation: 0,
            },
            proof: LevelProofState {
                #[cfg(feature = "vipr")]
                recorder: vipr_recorder,
                #[cfg(feature = "vipr")]
                root_claim: None,
            },
        };

        if let Some(ref inc) = spec.warm_start.incumbent {
            st.shared.state.offer_incumbent(inc.clone());
            refresh_after_incumbent(&spec, &mut st);
            emit_progress(&spec, &mut st, &mut runtime);
        }

        if let Some(early) = root::run_root_stage(&spec, &mut st, &mut runner, &mut runtime)? {
            return finalize_with_vipr(&spec, &mut st, early);
        }

        let stop_reason = self.run_epoch_loop(&spec, &mut st, &mut runner, &mut runtime)?;
        let result = assemble_result(&spec, &mut st, stop_reason);
        finalize_with_vipr(&spec, &mut st, result)
    }

    fn run_epoch_loop(
        &self,
        spec: &LevelSpec,
        st: &mut LevelState,
        runner: &mut barrier::BarrierRunner,
        runtime: &mut LevelRuntime<'_, '_, '_>,
    ) -> Result<StopReason, SolveError> {
        let cfg = &spec.execution.cfg;
        let num_workers = runner.num_workers();

        loop {
            if is_cancelled(runtime.cancel) {
                return Ok(StopReason::Cancelled);
            }
            if st.shared.state.tree.node_store.is_empty() && st.scheduler.pending_sb.is_none() {
                return Ok(StopReason::Completed);
            }
            if work_limit_reached(spec, st) {
                return Ok(StopReason::WorkLimit);
            }
            if st
                .shared
                .state
                .tree
                .node_store
                .is_over_hard_limit(&cfg.memory)
            {
                return Ok(StopReason::MemoryLimit);
            }
            if is_gap_closed(st) && st.scheduler.pending_sb.is_none() {
                return Ok(StopReason::Completed);
            }
            if st.root.status.verified_ray.is_some() && st.shared.state.incumbent.is_some() {
                return Ok(StopReason::Completed);
            }

            if let Some(deferred_plan) = schedule::plan_deferred_root_heuristics(
                cfg,
                &st.shared.state.metrics,
                st.scheduler.policy.heuristics.deferred_root,
                st.shared.state.incumbent.is_some(),
                st.root.primals.is_some() && st.root.warm.basis.is_some(),
            ) {
                st.scheduler.policy.heuristics.deferred_root = schedule::DeferredRootStage::Done;
                if !deferred_plan.roles.is_empty() {
                    root::dispatch_root_plan(spec, st, runner, &deferred_plan, runtime.cancel)?;
                    emit_progress(spec, st, runtime);
                    continue;
                }
            }

            if let Some(pending) = st.scheduler.pending_sb.take() {
                if let Some(stop) = run_pending_strong_branch(spec, st, runner, runtime, pending)? {
                    return Ok(stop);
                }
                continue;
            }

            let paused_flags: Vec<bool> = (0..num_workers)
                .map(|w| {
                    let wid = clock::WorkerId::new(u16::try_from(w).unwrap_or(0));
                    st.scheduler.paused_nodes.contains_key(&wid)
                })
                .collect();
            let submip_flags = runner.paused_submip_flags();
            let avail = schedule::EpochAvailability {
                num_workers,
                paused_count: st.scheduler.paused_nodes.len(),
                worker_has_paused_sb: &paused_flags,
                worker_has_paused_submip: &submip_flags,
            };
            let plan = schedule::plan_epoch(
                &st.scheduler.policy,
                &st.shared.state,
                &st.shared.state.metrics,
                &st.shared.ctx,
                cfg,
                st.root.primals.as_ref(),
                avail,
            );
            st.scheduler.policy.heuristics.next_heur_idx = plan.next_heur_idx;
            let tasks = materialize_epoch_tasks(spec, st, &plan);
            let effective_node_cuts = schedule::effective_cut_families(
                &cfg.cuts,
                &st.shared.ctx.problems.problem,
                schedule::CutScope::Node,
            );

            let results = run_epoch_dispatch(
                spec,
                st,
                runner,
                barrier::EpochDispatchPlan {
                    tasks: tasks.clone(),
                    allow_shallow_sb: plan.directives.allow_shallow_sb,
                    effective_node_cuts,
                },
                runtime.cancel,
            )?;
            if is_cancelled(runtime.cancel) && results.is_empty() {
                for task in tasks {
                    if let schedule::EpochTask::ProcessNode { node, .. } = task {
                        let _ = st
                            .shared
                            .state
                            .tree
                            .node_store
                            .return_active(node.id, &cfg.memory);
                    }
                }
                return Ok(StopReason::Cancelled);
            }

            #[cfg(feature = "vipr")]
            let mut results = results;
            #[cfg(feature = "vipr")]
            if let Some(ref mut rec) = st.proof.recorder {
                let fragments: Vec<stitch::WorkerProofFragment> = results
                    .iter_mut()
                    .filter_map(|r| r.vipr_fragment.take())
                    .collect();
                rec.stitch_fragments(fragments)?;
            }

            #[cfg(feature = "vipr")]
            let prev_inc = st.shared.state.incumbent_objective().cloned();
            let pruned_ids = commit_worker_results(spec, st, results)?;
            emit_progress(spec, st, runtime);
            #[cfg(feature = "vipr")]
            close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
            #[cfg(not(feature = "vipr"))]
            let _ = pruned_ids;

            if st
                .shared
                .state
                .tree
                .node_store
                .is_over_hard_limit(&cfg.memory)
            {
                return Ok(StopReason::MemoryLimit);
            }

            if let Some(stop) = evaluate_and_run_barrier_restart(spec, st, runner, runtime.cancel)?
            {
                return Ok(stop);
            }
        }
    }
}

fn early_presolve_result(
    cfg: &config::EngineConfig,
    mut init_clock: clock::WorkClock,
    presolve_raw: u64,
    verdict: LevelVerdict,
    stop: StopReason,
) -> LevelResult {
    let mut metrics_state =
        metrics::SearchMetrics::new(cfg.work.family_weights(), cfg.heur.pace.lp_floor);
    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    d.record_phase(metrics::Phase::Presolve, presolve_raw);
    d.work.clock_delta = Some(init_clock.take_delta());
    metrics_state.commit_barrier_epoch([d], None, None);

    LevelResult::new(verdict, stop, metrics_state)
}

fn materialize_epoch_tasks(
    spec: &LevelSpec,
    st: &mut LevelState,
    plan: &schedule::EpochPlan,
) -> Vec<schedule::EpochTask> {
    let cfg = &spec.execution.cfg;
    let mut tasks = Vec::with_capacity(plan.slots.len());
    for slot in &plan.slots {
        match slot {
            schedule::SlotPlan::ResumePaused {
                worker,
                tree_cuts: _,
                shallow_sb,
            } => {
                if let Some(paused_rec) = st.scheduler.paused_nodes.remove(worker) {
                    let _ = st
                        .shared
                        .state
                        .tree
                        .node_store
                        .resume_paused(*worker, paused_rec.clone());
                    let run_cuts = schedule::should_run_tree_cuts(
                        cfg,
                        &st.shared.state.metrics,
                        paused_rec.depth,
                    );
                    tasks.push(schedule::EpochTask::ProcessNode {
                        node: paused_rec,
                        options: schedule::NodeTaskOptions {
                            entry_mode: schedule::NodeEntryMode::Resumed,
                            tree_cuts: if run_cuts {
                                schedule::TreeCutDirective::Separate
                            } else {
                                schedule::TreeCutDirective::Skip
                            },
                            tree_heur: None,
                            shallow_sb: *shallow_sb,
                        },
                    });
                } else {
                    tasks.push(schedule::EpochTask::Idle);
                }
            }
            schedule::SlotPlan::ContinueSubMip { budget_raw, cutoff } => {
                tasks.push(schedule::EpochTask::SubMipChunk {
                    spec: schedule::SubMipTaskSpec {
                        kind: crate::primal::submip::SubMipKind::Rins,
                        relaxed: st.root.primals.clone(),
                        incumbent: None,
                        budget_raw: *budget_raw,
                    },
                    cutoff: *cutoff,
                });
            }
            schedule::SlotPlan::StartSubMip {
                spec: submip_spec,
                cutoff,
            } => {
                tasks.push(schedule::EpochTask::SubMipChunk {
                    spec: submip_spec.clone(),
                    cutoff: *cutoff,
                });
            }
            schedule::SlotPlan::PopFrontier {
                tree_heur,
                shallow_sb,
            } => {
                if let Some(node) = st
                    .shared
                    .state
                    .tree
                    .node_store
                    .pop_next_with(&cfg.memory, plan.directives.pop_strategy)
                {
                    let run_cuts =
                        schedule::should_run_tree_cuts(cfg, &st.shared.state.metrics, node.depth);
                    tasks.push(schedule::EpochTask::ProcessNode {
                        node,
                        options: schedule::NodeTaskOptions {
                            entry_mode: schedule::NodeEntryMode::Fresh,
                            tree_cuts: if run_cuts {
                                schedule::TreeCutDirective::Separate
                            } else {
                                schedule::TreeCutDirective::Skip
                            },
                            tree_heur: *tree_heur,
                            shallow_sb: *shallow_sb,
                        },
                    });
                } else {
                    tasks.push(schedule::EpochTask::Idle);
                }
            }
            schedule::SlotPlan::Idle => tasks.push(schedule::EpochTask::Idle),
        }
    }

    tasks
}

fn run_pending_strong_branch(
    spec: &LevelSpec,
    st: &mut LevelState,
    runner: &mut barrier::BarrierRunner,
    runtime: &mut LevelRuntime<'_, '_, '_>,
    pending: schedule::PendingStrongBranch,
) -> Result<Option<StopReason>, SolveError> {
    let cfg = &spec.execution.cfg;
    let num_workers = runner.num_workers();
    let mut buckets: Vec<Vec<branch::BranchCandidate>> = vec![Vec::new(); num_workers];
    for (idx, cand) in pending.batch.candidates.iter().enumerate() {
        let w_idx = idx % num_workers;
        if let Some(bucket) = buckets.get_mut(w_idx) {
            bucket.push(*cand);
        }
    }
    let tasks: Vec<schedule::EpochTask> = buckets
        .into_iter()
        .map(|bucket| {
            if bucket.is_empty() {
                schedule::EpochTask::Idle
            } else {
                schedule::EpochTask::StrongBranchProbe {
                    context: schedule::ProbeTaskContext {
                        lineage: pending.node_state.node.lineage.clone(),
                        deltas: pending.node_state.node.deltas.clone(),
                        parent_basis: pending.batch.parent_basis.clone(),
                        parent_obj: pending.node_state.parent_obj,
                    },
                    candidates: bucket,
                    budget: pending.batch.budget,
                }
            }
        })
        .collect();

    let results = run_epoch_dispatch(
        spec,
        st,
        runner,
        barrier::EpochDispatchPlan {
            tasks,
            allow_shallow_sb: schedule::ShallowSbDirective::Disabled,
            effective_node_cuts: 0,
        },
        runtime.cancel,
    )?;
    if is_cancelled(runtime.cancel) {
        if !results.is_empty() {
            #[cfg(feature = "vipr")]
            let prev_inc = st.shared.state.incumbent_objective().cloned();
            let pruned_ids = commit_worker_results(spec, st, results)?;
            emit_progress(spec, st, runtime);
            #[cfg(feature = "vipr")]
            close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
            #[cfg(not(feature = "vipr"))]
            let _ = pruned_ids;
        }
        st.scheduler.pending_sb = Some(pending);
        return Ok(Some(StopReason::Cancelled));
    }

    let mut all_probes = Vec::new();
    for res in &results {
        all_probes.extend(res.side.probe_results.iter().cloned());
    }
    #[cfg(feature = "vipr")]
    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let sb_probe_pruned = commit_worker_results(spec, st, results)?;
    #[cfg(feature = "vipr")]
    close_vipr_pruned_leaves(st, prev_inc.as_ref(), sb_probe_pruned)?;
    #[cfg(not(feature = "vipr"))]
    let _ = sb_probe_pruned;

    let (choice, pruned_cand) = {
        let slot = runner
            .slots
            .first()
            .ok_or_else(|| {
                SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::sb::slot"))
            })?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slot.state
            .policies
            .branch_scheduler
            .reduce_probe_results_with_witness(
                &pending.batch.ordered,
                &all_probes,
                pending.node_state.parent_obj,
                &mut st.shared.state.tree.pseudocosts,
            )
    };
    #[cfg(not(feature = "vipr"))]
    let _ = pruned_cand;
    let _ = st
        .shared
        .state
        .tree
        .node_store
        .resume_paused(pending.node_state.worker, pending.node_state.node.clone());
    st.scheduler.paused_nodes.remove(&pending.node_state.worker);

    let mut spawned = Vec::new();
    let d = {
        let mut slot = runner
            .slots
            .first()
            .ok_or_else(|| {
                SolveError::Invariant(invariant::Error::new(&"milp_mip::solve::sb::slot"))
            })?
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut choice =
            node::tighten_branch_choice(&st.shared.ctx.objective.cutoff_config, choice);
        if cfg.certified.is_on()
            && let Some(branch::BranchChoice::Fix(ref fixes)) = choice
            && fixes.len() > 1
            && let Some(&(first_cand, _)) = pending.batch.ordered.first()
        {
            choice = Some(branch::BranchChoice::Branch {
                candidate: first_cand,
                down_bound: None,
                up_bound: None,
            });
        }
        node::spawn_from_choice(
            choice,
            node::SpawnParent::new(
                &pending.node_state.node,
                pending.node_state.dual_bound,
                pending.node_state.parent_obj,
                pending.batch.parent_basis,
            ),
            &st.shared.state.tree.pseudocosts,
            &mut slot.state,
            &mut spawned,
        );
        #[cfg(feature = "vipr")]
        if let Some(rec) = &mut st.proof.recorder {
            record_coordinator_spawn_vipr(
                rec,
                &st.shared.ctx,
                pending.node_state.node.id,
                (
                    &spawned,
                    pruned_cand,
                    &mut slot.state.runtime.node_allocator,
                ),
            )?;
        }
        let mut d = slot.state.flush_epoch_output();
        d.metrics.tree.processed = d.metrics.tree.processed.saturating_add(1);
        d.nodes.spawned = spawned;
        d.nodes.completed.push(pending.node_state.node.id);
        d
    };
    #[cfg(feature = "vipr")]
    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let pruned_ids = st
        .shared
        .state
        .commit_epoch_barrier_collecting(vec![d], &st.shared.ctx, cfg);
    clear_pruned_pending_state(st, &pruned_ids);
    #[cfg(feature = "vipr")]
    close_vipr_pruned_leaves(st, prev_inc.as_ref(), pruned_ids)?;
    #[cfg(not(feature = "vipr"))]
    let _ = pruned_ids;

    Ok(None)
}

fn evaluate_and_run_barrier_restart(
    spec: &LevelSpec,
    st: &mut LevelState,
    runner: &mut barrier::BarrierRunner,
    cancel: Option<&clock::CancelToken>,
) -> Result<Option<StopReason>, SolveError> {
    let cfg = &spec.execution.cfg;
    match restart::evaluate_restart(
        cfg,
        &st.shared.state,
        &st.shared.state.metrics,
        &st.shared.ctx,
        st.scheduler.policy.restarts.done,
        st.scheduler.policy.restarts.last_nodes,
    ) {
        restart::RestartDecision::None => Ok(None),
        restart::RestartDecision::Apply(scope) => {
            if scope == types::RestartScope::CleanFrontier {
                for (wid, rec) in std::mem::take(&mut st.scheduler.paused_nodes) {
                    let _ = st.shared.state.tree.node_store.return_paused_to_frontier(
                        wid,
                        rec,
                        &cfg.memory,
                    );
                }
                st.scheduler.pending_sb = None;
            }
            let r_out =
                restart::execute_restart(scope, cfg, &st.shared.ctx, &mut st.shared.state, cancel);
            st.scheduler.policy.restarts.done = st.scheduler.policy.restarts.done.saturating_add(1);
            st.scheduler.policy.restarts.last_nodes = st.shared.state.metrics.nodes_processed();
            match r_out {
                restart::RestartOutcome::ProvenInfeasible { presolve_raw } => {
                    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
                    d.record_phase(metrics::Phase::RestartLexHandoff, presolve_raw);
                    st.shared.state.metrics.merge_delta(d);
                    Ok(Some(StopReason::Completed))
                }
                restart::RestartOutcome::Restarted {
                    mut new_ctx,
                    presolve_raw,
                } => {
                    if let Some(ref ht) = spec.input.hold_table {
                        let base_struct = new_ctx.problems.structure.clone();
                        let active = new_ctx.objective.active_level;
                        let filtered = holds::filter_structure(&base_struct, ht, active);
                        let mut base_validity = new_ctx.problems.problem.validity();
                        let entry_val = ht.level_entry_validity(active);
                        base_validity = base_validity.join(entry_val).unwrap_or(base_validity);
                        for h in &new_ctx.objective.held_limits {
                            let after_h =
                                level::View::new(h.level(), level::Position::Earlier).after();
                            base_validity = base_validity.join(after_h).unwrap_or(base_validity);
                        }
                        new_ctx = Arc::new(
                            (*new_ctx)
                                .clone()
                                .with_hold_filtered(filtered, base_validity),
                        );
                    }
                    st.shared.ctx = new_ctx;
                    st.scheduler.generation = st.shared.state.tree.node_store.generation();
                    if scope == types::RestartScope::RestartRoot {
                        st.scheduler.paused_nodes.clear();
                        st.scheduler.pending_sb = None;
                        st.root.primals = None;
                        st.root.warm = LevelRootWarm::default();
                        st.shared.cache.clear_on_root_restart(
                            &st.shared.state,
                            st.shared.ctx.objective.active_level,
                        );
                        runner.rebuild_slots(&st.shared.ctx, st.scheduler.generation, cfg)?;
                    }
                    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
                    d.record_phase(metrics::Phase::RestartLexHandoff, presolve_raw);
                    st.shared.state.metrics.merge_delta(d);
                    Ok(None)
                }
            }
        }
    }
}

pub(crate) fn run_epoch_dispatch(
    spec: &LevelSpec,
    st: &mut LevelState,
    runner: &barrier::BarrierRunner,
    dispatch_plan: barrier::EpochDispatchPlan,
    cancel: Option<&clock::CancelToken>,
) -> Result<Vec<barrier::WorkerEpochResult>, SolveError> {
    let dive_strategy = st.scheduler.policy.dive_bandit.select(
        st.root.primals.is_some(),
        st.shared.state.metrics.nodes_processed(),
        st.shared.state.incumbent.is_some(),
    );
    let single_work_remaining = if runner.num_workers() == 1 {
        spec.execution
            .cfg
            .work
            .work_limit
            .map(|lim| lim.saturating_sub(st.shared.state.metrics.total_raw()))
    } else {
        None
    };

    #[cfg(feature = "vipr")]
    let vipr_snapshot = if let Some(ref rec) = st.proof.recorder {
        let task_nodes: Vec<Option<store::NodeId>> = dispatch_plan
            .tasks
            .iter()
            .map(|t| match t {
                schedule::EpochTask::ProcessNode { node, .. } => Some(node.id),
                _ => None,
            })
            .collect();
        Some(Arc::new(rec.snapshot_for_nodes(&task_nodes)?))
    } else {
        None
    };

    let epoch_input = Arc::new(barrier::EpochInput {
        env: barrier::EpochEnv {
            ctx: Arc::clone(&st.shared.ctx),
            cfg: Arc::clone(&spec.execution.cfg),
            effective_workers: runner.num_workers(),
            runtime: barrier::EpochRuntimeControls {
                cancel: cancel.cloned(),
                single_work_remaining,
            },
        },
        snapshot: barrier::SearchSnapshot {
            state: barrier::EpochSharedState {
                metrics: st.shared.state.metrics.clone(),
                committed_mem_bytes: st.shared.state.tree.node_store.tree_bytes(),
                incumbent_bound: st.shared.state.incumbent_objective().cloned(),
                incumbent_values: st.shared.cache.incumbent.values.clone(),
            },
            tables: barrier::EpochTableSnapshot {
                pseudocosts: Arc::clone(&st.shared.cache.learning.pseudocosts),
                conflict_clauses: Arc::clone(&st.shared.cache.learning.conflict_clauses),
                global_fixings: Arc::clone(&st.shared.cache.learning.global_fixings),
                root_primals: st.shared.cache.root_primals.clone(),
            },
            cuts: barrier::EpochCutSnapshot {
                cut_pool: Arc::clone(&st.shared.cache.cuts.cut_pool),
                cut_scheduler: st.shared.state.cuts.cut_scheduler.clone(),
                shared_cuts: Arc::clone(&st.shared.cache.cuts.shared_cuts),
                cuts_rev: st.shared.cache.cuts.cuts_rev,
            },
            policy: barrier::EpochPolicySnapshot {
                heur_mgr: st.scheduler.policy.heur_mgr.clone(),
                dive_strategy,
                #[cfg(feature = "vipr")]
                vipr_snapshot,
            },
        },
        plan: dispatch_plan,
    });

    runner.run_epoch(epoch_input)
}

pub(crate) fn commit_worker_results(
    spec: &LevelSpec,
    st: &mut LevelState,
    results: Vec<barrier::WorkerEpochResult>,
) -> Result<Vec<store::NodeId>, SolveError> {
    let mut outputs = Vec::with_capacity(results.len());
    let mut heur_deltas = Vec::with_capacity(results.len());
    let mut sb_candidate: Option<schedule::PendingStrongBranch> = None;

    let prev_inc = st.shared.state.incumbent_objective().cloned();
    let prev_lb = st.shared.state.metrics.dual_bound().cloned();
    let had_cuts = results
        .iter()
        .any(|r| !r.output.learning.cuts.cuts.is_empty());
    let had_clauses = results
        .iter()
        .any(|r| !r.output.learning.cuts.learned_clauses.is_empty());
    let had_fixings = results
        .iter()
        .any(|r| !r.output.learning.global_fixings.is_empty());
    let had_pseudocosts = results.iter().any(|r| {
        !r.output.learning.pseudocosts.observations.is_empty()
            || !r.output.learning.pseudocosts.conflict_bumps.is_empty()
            || !r.output.learning.pseudocosts.closures.is_empty()
            || !r.output.learning.pseudocosts.inferences.is_empty()
    });

    for res in results {
        if let Some(pnode) = res.side.paused_node {
            st.scheduler.paused_nodes.insert(res.output.worker(), pnode);
        }
        if let Some(sb) = res.side.pending_sb
            && sb_candidate.is_none()
        {
            sb_candidate = Some(sb);
        }
        for (strat, elapsed, ok) in res.heuristics.dive_outcomes {
            st.scheduler.policy.dive_bandit.record(strat, elapsed, ok);
        }
        heur_deltas.push(res.heuristics.heur_delta);
        outputs.push(res.output);
    }

    st.scheduler.pending_sb = sb_candidate;
    st.scheduler.policy.heur_mgr.merge_deltas(heur_deltas);
    let pruned_ids = st.shared.state.commit_epoch_barrier_collecting(
        outputs,
        &st.shared.ctx,
        &spec.execution.cfg,
    );
    clear_pruned_pending_state(st, &pruned_ids);

    let new_inc = st.shared.state.incumbent_objective().cloned();
    let new_lb = st.shared.state.metrics.dual_bound().cloned();
    if had_cuts {
        st.shared
            .cache
            .refresh_cuts(&st.shared.state, st.shared.ctx.objective.active_level);
    }
    if had_clauses {
        st.shared.cache.refresh_clauses(&st.shared.state);
    }
    if had_pseudocosts {
        st.shared.cache.refresh_pseudocosts(&st.shared.state);
    }
    if had_fixings {
        st.shared.cache.refresh_fixings(&st.shared.state);
    }
    if new_inc != prev_inc {
        st.scheduler
            .policy
            .heur_mgr
            .record_progress(heuristics::ProgressSignal::IncumbentFound);
        refresh_after_incumbent(spec, st);
    } else if new_lb != prev_lb {
        st.scheduler
            .policy
            .heur_mgr
            .record_progress(heuristics::ProgressSignal::DualBoundImproved);
    }

    if st.root.status.unbounded_relaxation {
        st.shared.state.metrics.update_bounds(None, new_inc);
    }

    Ok(pruned_ids)
}

#[cfg(feature = "vipr")]
fn record_coordinator_spawn_vipr(
    rec: &mut vipr::ViprRecorder,
    ctx: &state::LevelContext,
    parent_id: store::NodeId,
    (spawned, pruned_cand, allocator): (
        &[store::NodeRecord],
        Option<branch::BranchCandidate>,
        &mut store::WorkerNodeAllocator,
    ),
) -> Result<(), SolveError> {
    if spawned.len() == 2
        && let (Some(c0), Some(c1)) = (spawned.first(), spawned.get(1))
        && let Some(last_delta) = c0.deltas.last()
    {
        let below = match last_delta.side {
            domain::Side::Upper => last_delta.value,
            domain::Side::Lower => last_delta
                .value
                .checked_sub(1)
                .ok_or(vipr::ViprError::CapacityOverflow)?,
        };
        let (down_id, up_id) = match last_delta.side {
            domain::Side::Upper => (c0.id, c1.id),
            domain::Side::Lower => (c1.id, c0.id),
        };
        rec.record_branch(parent_id, last_delta.column, below, down_id, up_id)?;
        return Ok(());
    }
    if spawned.len() == 1
        && let Some(c0) = spawned.first()
        && let Some(last_delta) = c0.deltas.last()
    {
        let closed_id = allocator.next_id();
        rec.record_unary_branch(
            parent_id,
            last_delta.column,
            last_delta.side,
            last_delta.value,
            c0.id,
            closed_id,
        )?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
            closed_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }
    if spawned.is_empty()
        && let Some(cand) = pruned_cand
    {
        let down_id = allocator.next_id();
        let up_id = allocator.next_id();
        rec.record_branch(parent_id, cand.column, cand.below, down_id, up_id)?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
            down_id,
            vipr::CutoffUsage::Allowed,
        )?;
        let _ = vipr::derive_exact_leaf_into_dag(
            rec,
            &ctx.problems.problem,
            ctx.objective.active_level,
            up_id,
            vipr::CutoffUsage::Allowed,
        )?;
        return Ok(());
    }

    let _ = vipr::derive_exact_leaf_into_dag(
        rec,
        &ctx.problems.problem,
        ctx.objective.active_level,
        parent_id,
        vipr::CutoffUsage::Allowed,
    )?;

    Ok(())
}

fn clear_pruned_pending_state(st: &mut LevelState, pruned_ids: &[store::NodeId]) {
    if pruned_ids.is_empty() {
        return;
    }
    let pruned_set: BTreeSet<store::NodeId> = pruned_ids.iter().copied().collect();
    st.scheduler
        .paused_nodes
        .retain(|_, rec| !pruned_set.contains(&rec.id));
    if st
        .scheduler
        .pending_sb
        .as_ref()
        .is_some_and(|sb| pruned_set.contains(&sb.node_state.node.id))
    {
        st.scheduler.pending_sb = None;
    }
}

#[cfg(feature = "vipr")]
fn close_vipr_pruned_leaves(
    st: &mut LevelState,
    prev_inc: Option<&number::Rational>,
    pruned_ids: Vec<store::NodeId>,
) -> Result<(), SolveError> {
    if let Some(rec) = &mut st.proof.recorder {
        if let Some(new_inc) = st.shared.state.incumbent_objective()
            && Some(new_inc) != prev_inc
        {
            let _ = rec.assume_gridded_cutoff(new_inc)?;
        }
        for pid in pruned_ids {
            let _ = vipr::derive_exact_leaf_into_dag(
                rec,
                &st.shared.ctx.problems.problem,
                st.shared.ctx.objective.active_level,
                pid,
                vipr::CutoffUsage::Allowed,
            )?;
        }
    }

    Ok(())
}

pub(crate) fn set_root_primals(st: &mut LevelState, primals: Option<Vec<f64>>) {
    st.shared.cache.root_primals = primals.as_ref().map(|p| Arc::new(p.clone()));
    st.root.primals = primals;
}

pub(crate) fn record_root_reduced_costs(
    spec: &LevelSpec,
    st: &mut LevelState,
    safe_bound: Option<&number::Rational>,
    reduced_costs: &[lp_node::SafeReducedCost],
) {
    let cfg = &spec.execution.cfg;
    if cfg.cuts.policy.root_fixing.is_off() || cfg.certified.is_on() {
        return;
    }
    let Some(sb) = safe_bound else {
        return;
    };
    let Some(table) = state::SafeReducedCostTable::from_root_outcome(
        st.shared.ctx.objective.active_level,
        &st.shared.ctx.problems.problem,
        st.shared.ctx.objective.cutoff_config,
        st.shared.ctx.objective.base_validity,
        sb,
        reduced_costs,
        &st.shared.state.tree.global_fixings,
    ) else {
        return;
    };
    let should_replace = st
        .root
        .warm
        .reduced_costs
        .as_ref()
        .is_none_or(|cur| table.raw_lp_lb() >= cur.raw_lp_lb());
    if should_replace {
        st.root.warm.reduced_costs = Some(table);
        apply_root_reduced_cost_fixings(spec, st);
    }
}

fn apply_root_reduced_cost_fixings(spec: &LevelSpec, st: &mut LevelState) {
    let cfg = &spec.execution.cfg;
    if cfg.cuts.policy.root_fixing.is_off() || cfg.certified.is_on() {
        return;
    }
    let Some(inc_obj) = st.shared.state.incumbent_objective().cloned() else {
        return;
    };
    let Some(table) = st.root.warm.reduced_costs.as_mut() else {
        return;
    };
    let new_fixings = table.derive_fixings(&inc_obj);
    if !new_fixings.is_empty() {
        st.shared.state.tree.global_fixings.extend(new_fixings);
        st.shared.cache.refresh_fixings(&st.shared.state);
    }
}

pub(crate) fn refresh_after_incumbent(spec: &LevelSpec, st: &mut LevelState) {
    apply_root_reduced_cost_fixings(spec, st);
    if let Some(inc) = st.shared.state.incumbent.as_ref()
        && st.shared.cache.incumbent.rank.as_ref() != Some(&inc.rank)
    {
        let vals = st
            .shared
            .ctx
            .problems
            .problem
            .columns()
            .iter()
            .map(|(cid, _)| {
                st.shared
                    .ctx
                    .problems
                    .postsolve
                    .original(cid)
                    .and_then(|orig_c| inc.candidate.values.get(orig_c.slot()))
                    .and_then(number::Rational::as_i128)
                    .map_or(0, |v| {
                        i64::try_from(v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)))
                            .unwrap_or(0)
                    })
            })
            .collect();
        st.shared.cache.incumbent.rank = Some(inc.rank.clone());
        st.shared.cache.incumbent.values = Some(Arc::new(vals));
    }
}

fn assemble_result(_spec: &LevelSpec, st: &mut LevelState, stop_reason: StopReason) -> LevelResult {
    let inc = st.shared.state.incumbent.clone();
    let verdict = match stop_reason {
        StopReason::Completed => {
            if st.root.status.verified_ray.is_some() && inc.is_some() {
                LevelVerdict::Unbounded
            } else if inc.is_some() {
                LevelVerdict::Optimal
            } else if st.root.status.verified_ray.is_some() {
                LevelVerdict::InfeasibleOrUnbounded
            } else {
                LevelVerdict::Infeasible
            }
        }
        StopReason::WorkLimit | StopReason::MemoryLimit | StopReason::Cancelled => {
            if inc.is_some() {
                LevelVerdict::Feasible
            } else {
                LevelVerdict::Unknown
            }
        }
    };
    let dual_bound = if verdict == LevelVerdict::Optimal {
        inc.as_ref().map(|i| i.candidate.active_value.clone())
    } else if st.root.status.unbounded_relaxation {
        None
    } else {
        st.shared
            .state
            .tree
            .node_store
            .global_lower_bound()
            .or_else(|| st.shared.state.metrics.dual_bound().cloned())
    };

    let mut res = LevelResult::new(verdict, stop_reason, st.shared.state.metrics.clone());
    res.witnesses.incumbent = inc;
    res.witnesses.dual_bound = dual_bound;
    res.witnesses.ray = st.root.status.verified_ray.clone();
    res.witnesses.warm_start.basis = st.root.warm.basis.clone();
    res.witnesses.warm_start.crossover = st.root.warm.crossover;

    res
}

#[cfg(feature = "vipr")]
fn finalize_with_vipr(
    _spec: &LevelSpec,
    st: &mut LevelState,
    mut res: LevelResult,
) -> Result<LevelResult, SolveError> {
    if let Some(rec) = &mut st.proof.recorder {
        let inc_vals = res
            .witnesses
            .incumbent
            .as_ref()
            .map(|i| i.candidate.values.as_slice());
        let inc_obj = res
            .witnesses
            .incumbent
            .as_ref()
            .map(|i| &i.candidate.active_value);

        if !st.root.status.unbounded_relaxation {
            let open_leaves = rec.open_leaf_ids();
            if res.stop_reason == StopReason::Completed {
                if open_leaves.as_slice() == [store::NodeId::ROOT]
                    && res.verdict != LevelVerdict::Infeasible
                    && let Some(ref root_claim) = st.proof.root_claim
                {
                    rec.record_leaf(store::NodeId::ROOT, root_claim.clone())?;
                } else {
                    if let Some(obj) = inc_obj {
                        let _ = rec.assume_gridded_cutoff(obj)?;
                    }
                    for nid in open_leaves {
                        let _ = vipr::derive_exact_leaf_into_dag(
                            rec,
                            &st.shared.ctx.problems.problem,
                            st.shared.ctx.objective.active_level,
                            nid,
                            vipr::CutoffUsage::Allowed,
                        )?;
                    }
                }
                if !rec.open_leaf_ids().is_empty() {
                    return Err(SolveError::Invariant(invariant::Error::new(
                        &"milp_mip::solve::vipr::open_leaves_on_completed",
                    )));
                }
                let bytes = rec.finish_and_emit(inc_vals, inc_obj)?;
                res.vipr_proof = Some(bytes);
                return Ok(res);
            }

            if res.stop_reason != StopReason::Cancelled
                && !open_leaves.is_empty()
                && open_leaves.len() <= 256
            {
                if let Some(obj) = inc_obj {
                    let _ = rec.assume_gridded_cutoff(obj)?;
                }
                for nid in open_leaves {
                    let _ = vipr::derive_exact_leaf_into_dag(
                        rec,
                        &st.shared.ctx.problems.problem,
                        st.shared.ctx.objective.active_level,
                        nid,
                        vipr::CutoffUsage::Allowed,
                    )?;
                }
            }
            let bytes =
                rec.finish_and_emit_with_fallback(inc_vals, inc_obj, st.proof.root_claim.as_ref())?;
            res.vipr_proof = Some(bytes);
            return Ok(res);
        }

        let bytes = rec.finish_and_emit(inc_vals, inc_obj)?;
        res.vipr_proof = Some(bytes);
    }

    Ok(res)
}

#[cfg(not(feature = "vipr"))]
fn finalize_with_vipr(
    _spec: &LevelSpec,
    _st: &mut LevelState,
    res: LevelResult,
) -> Result<LevelResult, SolveError> {
    Ok(res)
}

fn run_initial_presolve(
    spec: &LevelSpec,
    work_clock: &mut clock::WorkClock,
    cancel: Option<&clock::CancelToken>,
) -> Result<
    (
        Arc<problem::MipProblem>,
        Arc<postsolve::Postsolve>,
        structure::Structure,
        bool,
    ),
    SolveError,
> {
    let cfg = &spec.execution.cfg;
    let problem = &spec.input.problem;
    if cfg.presolve.enabled.is_off() || cfg.certified.is_on() {
        return Ok((
            Arc::clone(problem),
            Arc::new(postsolve::Postsolve::identity()),
            structure::Structure::new(),
            false,
        ));
    }

    let pset = cfg.presolve.to_presolve_settings()?;
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let mut limit_frame = work_clock.push_frame(cfg.work.work_limit.unwrap_or(u64::MAX / 2));
    let mut sched = presolve_sched::PresolveScheduler::new(limit_frame.clock_mut(), cancel_atom);
    let no_hold = primal::NoHold::new();
    let acceptance = if problem.families().is_empty() {
        acceptor::Acceptance::Every
    } else {
        acceptor::Acceptance::Refusing
    };
    match primal::Presolve::run_scheduled(problem, pset, &no_hold, acceptance, &mut sched) {
        presolve_outcome::Outcome::Infeasible(_) => Ok((
            Arc::clone(problem),
            Arc::new(postsolve::Postsolve::identity()),
            structure::Structure::new(),
            true,
        )),
        presolve_outcome::Outcome::Reduced(reduced) => Ok((
            Arc::clone(reduced.problem()),
            Arc::clone(reduced.postsolve()),
            reduced.structure().clone(),
            false,
        )),
        presolve_outcome::Outcome::Unchanged(_) | presolve_outcome::Outcome::Stopped { .. } | _ => {
            Ok((
                Arc::clone(problem),
                Arc::new(postsolve::Postsolve::identity()),
                structure::Structure::new(),
                false,
            ))
        }
    }
}

pub(crate) fn is_gap_closed(st: &LevelState) -> bool {
    if st.root.status.unbounded_relaxation {
        return false;
    }
    let Some(inc) = st.shared.state.incumbent_objective() else {
        return false;
    };
    let Some(lb) = st
        .shared
        .state
        .tree
        .node_store
        .global_lower_bound()
        .or_else(|| st.shared.state.metrics.dual_bound().cloned())
    else {
        return false;
    };
    match st.shared.ctx.objective.cutoff_config.position {
        level::Position::Earlier => lb >= *inc,
        level::Position::Last => {
            lb > *inc || (lb == *inc && st.shared.ctx.problems.problem.tie().entries().is_empty())
        }
    }
}

pub(crate) fn remaining_single_work(
    spec: &LevelSpec,
    st: &LevelState,
    unflushed_raw: u64,
) -> Option<u64> {
    spec.execution.cfg.work.work_limit.map(|lim| {
        lim.saturating_sub(
            st.shared
                .state
                .metrics
                .total_raw()
                .saturating_add(unflushed_raw),
        )
    })
}

pub(crate) fn work_limit_reached(spec: &LevelSpec, st: &LevelState) -> bool {
    spec.execution
        .cfg
        .work
        .work_limit
        .is_some_and(|limit| st.shared.state.metrics.total_raw() >= limit)
}

pub(crate) fn emit_progress(
    spec: &LevelSpec,
    st: &mut LevelState,
    runtime: &mut LevelRuntime<'_, '_, '_>,
) {
    let Some(obs) = runtime.observer.as_deref_mut() else {
        return;
    };
    let work_units = runtime
        .prior_work
        .saturating_add(st.shared.state.metrics.total_raw());
    if let Some(inc) = st.shared.state.incumbent_objective()
        && st.root.observers.last_observed_inc.as_ref() != Some(inc)
    {
        st.root.observers.last_observed_inc = Some(inc.clone());
        obs.on_event(&ProgressEvent::Incumbent {
            level: spec.input.active_level,
            objective: inc.clone(),
            work_units,
        });
    }
    if !st.root.status.unbounded_relaxation
        && let Some(bound) = st.shared.state.metrics.dual_bound()
        && st.root.observers.last_observed_bound.as_ref() != Some(bound)
    {
        st.root.observers.last_observed_bound = Some(bound.clone());
        obs.on_event(&ProgressEvent::Bound {
            level: spec.input.active_level,
            bound: bound.clone(),
            work_units,
        });
    }
}

pub(crate) fn is_cancelled(cancel: Option<&clock::CancelToken>) -> bool {
    cancel.is_some_and(clock::CancelToken::is_cancelled)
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
            vipr_proof: None,
        }
    }

    /// Attaches a serialized per-level VIPR certificate to this record.
    #[cfg(feature = "vipr")]
    #[cfg_attr(docsrs, doc(cfg(feature = "vipr")))]
    #[must_use]
    pub fn with_vipr_proof(mut self, proof: Option<Vec<u8>>) -> Self {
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
        if let (Some(rm), Some(rs)) = (&opts.raw.raw_model, &opts.raw.rescale) {
            comp = comp.with_raw(Arc::clone(rm), Arc::clone(rs));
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
        mut observer: Option<&mut dyn ProgressObserver>,
    ) -> Result<SolveOutcome, LexError> {
        let first_comp = components.first().ok_or(LexError::InvalidComponents)?;
        let level_defs: Vec<(level::Id, level::Level)> = first_comp
            .problem
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        if level_defs.is_empty() {
            return Err(LexError::NoLevels);
        }
        for comp in components {
            if comp.problem.objectives().levels().count() != level_defs.len() {
                return Err(LexError::InvalidComponents);
            }
        }

        let base_execution = match &opts.runtime.execution {
            Some(ex) => ex.clone(),
            None => cfg
                .execution
                .to_core_execution()
                .map_err(SolveError::from)?,
        };
        let solve_id = match &base_execution {
            exec::Execution::Pool { pool, .. } => pool.next_solve_id(),
            _ => exec::SolveId::new(1),
        };

        let mut hold_table = holds::HoldTable::new(level_defs.len(), components.len());
        let mut handoffs = vec![holds::WarmStartHandoff::new(); components.len()];
        let mut comp_incumbents: Vec<Option<state::IncumbentState>> = vec![None; components.len()];
        if components.len() == 1
            && let Some(ref init_inc) = opts.runtime.initial_incumbent
            && let Some(slot) = comp_incumbents.first_mut()
        {
            *slot = Some(init_inc.clone());
        }
        let mut level_records = Vec::with_capacity(level_defs.len());
        let mut dual_bounds = Vec::with_capacity(level_defs.len());
        let mut agg_metrics =
            metrics::SearchMetrics::new(cfg.work.family_weights(), cfg.heur.pace.lp_floor);
        let mut level0_root_dual: Option<number::Rational> = None;

        #[cfg(feature = "vipr")]
        let mut last_vipr_proof: Option<Vec<u8>> = None;

        let coordinator_drv = EpochCoordinator::new();
        let mut final_verdict = LevelVerdict::Optimal;
        let mut final_stop = StopReason::Completed;
        let mut final_ray: Option<RayWitness> = None;
        let mut any_unsettled = false;

        for (lvl_idx, &(lvl_id, lvl_def)) in level_defs.iter().enumerate() {
            let has_level_work_override = opts
                .level_overrides
                .get(&lvl_id)
                .and_then(holds::LevelOptions::work_limit)
                .is_some();
            let mut level_cfg = opts
                .level_overrides
                .get(&lvl_id)
                .map_or(*cfg, |ov| ov.apply_to(cfg));
            if !has_level_work_override && let Some(global_limit) = cfg.work.work_limit {
                let remaining = global_limit.saturating_sub(agg_metrics.total_raw());
                if remaining == 0 {
                    final_stop = StopReason::WorkLimit;
                    final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                        LevelVerdict::Feasible
                    } else {
                        LevelVerdict::Unknown
                    };
                    break;
                }
                level_cfg.work.work_limit = Some(remaining);
            }
            let level_cfg_arc = Arc::new(level_cfg);
            let combine = opts
                .level_combinations
                .get(&lvl_id)
                .copied()
                .unwrap_or(holds::Combination::Sum);

            if let Some(obs) = observer.as_deref_mut() {
                obs.on_event(&ProgressEvent::LevelStarted { level: lvl_id });
            }

            let mut comp_results = Vec::with_capacity(components.len());
            let mut readings = Vec::with_capacity(components.len());
            let mut any_infeasible = false;
            let mut any_unbounded = false;
            let mut any_inf_or_unb = false;
            let mut level_stop = StopReason::Completed;
            let mut all_optimal = true;
            #[cfg(feature = "vipr")]
            let mut level_vipr_proof: Option<Vec<u8>> = None;

            for (c_idx, comp) in components.iter().enumerate() {
                let held_limits = hold_table.active_holds_for_component(c_idx, lvl_idx);
                let held_problem = match holds::apply_holds_to_problem(&comp.problem, &held_limits)
                {
                    Ok(p) => Arc::new(p),
                    Err(holds::HoldError::Infeasible) => {
                        any_infeasible = true;
                        break;
                    }
                    Err(err) => return Err(err.into()),
                };

                let (warm_basis, warm_cross) = handoffs
                    .get(c_idx)
                    .map_or((None, None), |h| h.for_level(&hold_table, lvl_id));

                let mut spec = LevelSpec::from_request(
                    &SolveRequest::new(Arc::clone(&held_problem), lvl_id)
                        .with_held(held_limits)
                        .with_warm_start(warm_basis, warm_cross),
                    Arc::clone(&level_cfg_arc),
                    base_execution.clone(),
                    solve_id,
                )
                .with_hold_table(hold_table.clone());
                if lvl_idx == 0 && components.len() == 1 {
                    spec = spec.with_initial_incumbent(opts.runtime.initial_incumbent.clone());
                }
                if let (Some(rm), Some(rs)) = (&comp.raw_model, &comp.rescale) {
                    spec.raw.raw_model = Some(Arc::clone(rm));
                    spec.raw.rescale = Some(Arc::clone(rs));
                }

                let prior_work = agg_metrics.total_raw();
                let runtime_obs = if components.len() == 1 {
                    observer.as_deref_mut()
                } else {
                    None
                };
                let mut res = coordinator_drv.solve_level(
                    spec,
                    LevelRuntime::new(opts.runtime.cancel.as_ref())
                        .with_prior_work(prior_work)
                        .with_observer(runtime_obs),
                )?;

                if res.verdict == LevelVerdict::Infeasible
                    && let Some(inc) = &res.witnesses.incumbent
                    && check::check_problem(
                        &held_problem,
                        &inc.candidate.values,
                        check::CheckMode::Integral,
                    )
                    .is_ok()
                {
                    res.verdict = LevelVerdict::Feasible;
                }
                if matches!(
                    res.verdict,
                    LevelVerdict::Unbounded | LevelVerdict::InfeasibleOrUnbounded
                ) {
                    if let Some(ref ray) = res.witnesses.ray
                        && ray.check(&held_problem, lvl_id, &[], &[]).is_err()
                    {
                        res.witnesses.ray = None;
                    }
                    if res.verdict == LevelVerdict::InfeasibleOrUnbounded
                        && let Some(is_feas) =
                            twin_check_lp_feasible(&held_problem, opts.runtime.cancel.as_ref())?
                    {
                        if !is_feas {
                            res.verdict = LevelVerdict::Infeasible;
                            res.witnesses.ray = None;
                        } else if res.witnesses.ray.is_some() && res.witnesses.incumbent.is_some() {
                            res.verdict = LevelVerdict::Unbounded;
                        }
                    }
                }

                #[cfg(feature = "vipr")]
                if let Some(bytes) = res.vipr_proof.take() {
                    if components.len() == 1 {
                        level_vipr_proof = Some(bytes.clone());
                    }
                    last_vipr_proof = Some(bytes);
                }

                if let Some(ref inc) = res.witnesses.incumbent {
                    if let Some(dst) = comp_incumbents.get_mut(c_idx) {
                        *dst = Some(inc.clone());
                    }
                } else if let Some(prev_inc) = comp_incumbents.get(c_idx).and_then(|o| o.as_ref())
                    && check::check_problem(
                        &held_problem,
                        &prev_inc.candidate.values,
                        check::CheckMode::Integral,
                    )
                    .is_ok()
                    && res.verdict != LevelVerdict::Infeasible
                    && res.verdict == LevelVerdict::Unknown
                {
                    res.verdict = LevelVerdict::Feasible;
                }

                if let Some(handoff) = handoffs.get_mut(c_idx) {
                    let b_val = hold_table.level_entry_validity(lvl_id);
                    handoff.capture(
                        res.witnesses.warm_start.basis.clone(),
                        b_val,
                        res.witnesses.warm_start.crossover,
                    );
                }

                agg_metrics.merge_delta(metrics_to_delta(&res.metrics));

                match res.verdict {
                    LevelVerdict::Optimal => {}
                    LevelVerdict::Feasible | LevelVerdict::Unknown => {
                        all_optimal = false;
                    }
                    LevelVerdict::Infeasible => {
                        all_optimal = false;
                        any_infeasible = true;
                    }
                    LevelVerdict::Unbounded => {
                        all_optimal = false;
                        any_unbounded = true;
                        final_ray = res
                            .witnesses
                            .ray
                            .clone()
                            .map(|ray| RayWitness { ray, level: lvl_id });
                    }
                    LevelVerdict::InfeasibleOrUnbounded => {
                        all_optimal = false;
                        any_inf_or_unb = true;
                        final_ray = res
                            .witnesses
                            .ray
                            .clone()
                            .map(|ray| RayWitness { ray, level: lvl_id });
                    }
                }
                if res.stop_reason != StopReason::Completed {
                    level_stop = res.stop_reason;
                }

                let val_opt = res
                    .witnesses
                    .incumbent
                    .as_ref()
                    .map(|i| i.candidate.active_value.clone())
                    .or_else(|| {
                        comp_incumbents
                            .get(c_idx)
                            .and_then(|o| o.as_ref())
                            .and_then(|i| i.candidate.level_values.get(lvl_id.slot()).cloned())
                    });
                readings.push((val_opt, comp.participation));
                comp_results.push(res);
            }

            if lvl_idx == 0 {
                level0_root_dual = comp_results
                    .first()
                    .and_then(|r| r.metrics.root_dual_bound().cloned());
            }
            let level_dual = combine_dual_bounds(combine, &comp_results);
            dual_bounds.push(level_dual.clone());
            let level_obj_val = combine_incumbent_values(combine, &readings);

            let is_last = lvl_idx + 1 == level_defs.len();
            let can_advance_unsettled = !is_last
                && !any_infeasible
                && !any_unbounded
                && !any_inf_or_unb
                && has_level_work_override
                && level_stop == StopReason::WorkLimit;

            let (level_verdict, hold_kind, advanced_unsettled) = if any_infeasible {
                (LevelVerdict::Infeasible, holds::HoldKind::None, false)
            } else if any_unbounded {
                (LevelVerdict::Unbounded, holds::HoldKind::None, false)
            } else if any_inf_or_unb {
                (
                    LevelVerdict::InfeasibleOrUnbounded,
                    holds::HoldKind::None,
                    false,
                )
            } else if all_optimal {
                let hk = if !is_last {
                    hold_table
                        .install_hold(
                            lvl_idx,
                            lvl_def.rule(),
                            holds::LevelStatus::Optimal,
                            combine,
                            &readings,
                        )?
                        .kind
                } else {
                    holds::HoldKind::None
                };
                (LevelVerdict::Optimal, hk, false)
            } else if can_advance_unsettled {
                let all_vals = readings.iter().all(|(v, _)| v.is_some());
                if !matches!(lvl_def.rule(), level::Rule::Exact) && all_vals {
                    let rec = hold_table.install_hold(
                        lvl_idx,
                        lvl_def.rule(),
                        holds::LevelStatus::Feasible,
                        combine,
                        &readings,
                    )?;
                    (LevelVerdict::Feasible, rec.kind, true)
                } else {
                    hold_table.mark_dropped(lvl_idx);
                    let v = if level_obj_val.is_some() {
                        LevelVerdict::Feasible
                    } else {
                        LevelVerdict::Unknown
                    };
                    (v, holds::HoldKind::Drop, true)
                }
            } else if level_obj_val.is_some() {
                (LevelVerdict::Feasible, holds::HoldKind::None, false)
            } else {
                (LevelVerdict::Unknown, holds::HoldKind::None, false)
            };

            let level_metrics = comp_results
                .first()
                .map_or_else(metrics::SearchMetrics::default, |r| r.metrics.clone());
            let level_rec = LevelOutcomeRecord::new(
                LevelRecordStatus {
                    level: lvl_id,
                    verdict: level_verdict,
                    stop_reason: level_stop,
                    hold_kind,
                },
                LevelRecordBounds {
                    objective_value: level_obj_val,
                    dual_bound: level_dual,
                },
                level_metrics,
            );
            #[cfg(feature = "vipr")]
            let level_rec = level_rec.with_vipr_proof(level_vipr_proof);
            level_records.push(level_rec);

            if let Some(obs) = observer.as_deref_mut() {
                obs.on_event(&ProgressEvent::LevelFinished {
                    level: lvl_id,
                    verdict: level_verdict,
                    work_units: agg_metrics.total_raw(),
                });
            }

            if any_infeasible {
                final_verdict = LevelVerdict::Infeasible;
                final_stop = StopReason::Completed;
                break;
            }
            if any_unbounded {
                final_verdict = LevelVerdict::Unbounded;
                final_stop = StopReason::Completed;
                break;
            }
            if any_inf_or_unb {
                final_verdict = LevelVerdict::InfeasibleOrUnbounded;
                final_stop = StopReason::Completed;
                break;
            }
            if advanced_unsettled {
                any_unsettled = true;
                continue;
            }
            if level_stop != StopReason::Completed || !all_optimal {
                final_stop = level_stop;
                final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                    LevelVerdict::Feasible
                } else {
                    LevelVerdict::Unknown
                };
                break;
            }
            if any_unsettled && is_last {
                final_verdict = if comp_incumbents.iter().all(Option::is_some) {
                    LevelVerdict::Feasible
                } else {
                    LevelVerdict::Unknown
                };
            }
        }

        let single_incumbent = if components.len() == 1 {
            comp_incumbents.first().cloned().flatten()
        } else {
            None
        };
        let level_values = if let Some(ref inc) = single_incumbent {
            inc.candidate.level_values.clone()
        } else {
            level_records
                .iter()
                .filter_map(|r| r.bounds.objective_value.clone())
                .collect()
        };

        if let Some(root_dual) =
            level0_root_dual.or_else(|| dual_bounds.first().and_then(|o| o.clone()))
        {
            agg_metrics.set_root_dual_bound(root_dual);
        }
        agg_metrics.update_bounds(
            dual_bounds.first().and_then(|o| o.clone()),
            level_values.first().cloned(),
        );

        Ok(SolveOutcome {
            status: SolveStatus {
                verdict: final_verdict,
                stop_reason: final_stop,
            },
            levels: OutcomeLevels {
                level_values,
                dual_bounds,
                records: level_records,
            },
            witnesses: OutcomeWitnesses {
                incumbent: single_incumbent,
                component_incumbents: comp_incumbents,
                ray: final_ray,
                #[cfg(feature = "vipr")]
                vipr_proof: last_vipr_proof,
            },
            metrics: agg_metrics,
        })
    }
}

/// Solves a single-level or multi-level [`problem::MipProblem`] end-to-end under `cfg` using
/// [`LexOrchestrator`] and [`EpochCoordinator`].
pub fn solve(
    problem: Arc<problem::MipProblem>,
    cfg: &config::EngineConfig,
) -> Result<SolveOutcome, SolveError> {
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

fn combine_dual_bounds(
    combine: holds::Combination,
    results: &[LevelResult],
) -> Option<number::Rational> {
    if results.is_empty() {
        return None;
    }
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for r in results {
                let b = r.witnesses.dual_bound.as_ref()?;
                sum = sum + b;
            }
            Some(sum)
        }
        holds::Combination::Max => results
            .iter()
            .filter_map(|r| r.witnesses.dual_bound.as_ref())
            .max()
            .cloned(),
    }
}

fn combine_incumbent_values(
    combine: holds::Combination,
    readings: &[(Option<number::Rational>, holds::Participation)],
) -> Option<number::Rational> {
    match combine {
        holds::Combination::Sum => {
            let mut sum = number::Rational::zero();
            for (v_opt, _) in readings {
                let v = v_opt.as_ref()?;
                sum = sum + v;
            }
            Some(sum)
        }
        holds::Combination::Max => {
            let has_taking = readings
                .iter()
                .any(|(_, p)| *p == holds::Participation::Taking);
            if has_taking {
                let vals: Option<Vec<&number::Rational>> = readings
                    .iter()
                    .filter(|(_, p)| *p == holds::Participation::Taking)
                    .map(|(v, _)| v.as_ref())
                    .collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            } else {
                let vals: Option<Vec<&number::Rational>> =
                    readings.iter().map(|(v, _)| v.as_ref()).collect();
                vals.and_then(|vs| vs.into_iter().max().cloned())
            }
        }
    }
}

fn metrics_to_delta(m: &metrics::SearchMetrics) -> metrics::MetricsDelta {
    let mut d = metrics::MetricsDelta::new(clock::WorkerId::MAIN);
    for phase in metrics::Phase::ALL {
        d.record_phase(phase, m.phase_raw(phase));
    }
    d.work.node_lp_raw = m.node_lp_raw();
    d.work.heur_lp_raw = m.heur_lp_raw();
    d.tree.processed = m.nodes_processed();
    d.tree.pruned = m.nodes_pruned();
    d.tree.branched = m.nodes_branched();
    d.tree.events.strong_probes = m.strong_probes();
    d.cuts.generated = m.cuts_generated();
    d.cuts.applied = m.cuts_applied();
    d.cuts.conflicts_learned = m.conflicts_learned();
    d.tree.events.incumbents_found = m.incumbents_found();
    d.work.clock_delta = Some(clock::ClockDelta::new(
        clock::WorkerId::MAIN,
        *m.global_clock().stats(),
        m.total_raw(),
    ));

    d
}

fn twin_check_lp_feasible(
    problem: &problem::MipProblem,
    cancel: Option<&clock::CancelToken>,
) -> Result<Option<bool>, LexError> {
    let mut builder = lp_solver::LpBuilder::new();
    let mut vars = Vec::with_capacity(problem.columns().len());
    for (_, col_def) in problem.columns().iter() {
        let lo = match col_def.lower() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        let hi = match col_def.upper() {
            column::Side::Finite(v) => domain::Endpoint::Finite(v),
            column::Side::Free => domain::Endpoint::Free,
        };
        vars.push(builder.add_var(lo, hi)?);
    }
    for (_, row_def) in problem.rows().iter() {
        let terms: Vec<(lp_solver::Var, i64)> = row_def
            .terms()
            .iter()
            .filter(|&&(_, c)| c != 0)
            .filter_map(|&(c, coeff)| vars.get(c.slot()).copied().map(|v| (v, coeff)))
            .collect();
        let range = row_def.domain_range();
        if terms.is_empty() {
            if !range.contains(0) {
                return Ok(Some(false));
            }
            continue;
        }
        builder.add_row(terms, range)?;
    }
    builder.set_objective(raw::RawSense::Minimize, Vec::new())?;
    let mut lp = match builder.build_with_options(lp_solver::LpOptions::default()) {
        Ok(lp) => lp,
        Err(lp_solver::LpError::UnreachableRow | lp_solver::LpError::CrossedRange) => {
            return Ok(Some(false));
        }
        Err(err) => return Err(err.into()),
    };
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let out = lp.solve_with_cancel(100_000, &mut clk, cancel.map(clock::CancelToken::as_atomic))?;
    match out.verdict() {
        lp_solver::LpVerdict::Optimal => Ok(Some(true)),
        lp_solver::LpVerdict::Infeasible => Ok(Some(false)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::model::{builder, column, level, row};
    use milp_core::space::{node as space_node, validity};
    use milp_exact::number;

    use crate::config;
    use crate::solve::{self, holds};

    #[test]
    fn hold_table_enforces_drop_cascade_and_no_stale_cut_leakage() {
        let mut table = holds::HoldTable::new(3, 2);
        let l0 = level::Id::new(0);
        let l1 = level::Id::new(1);
        let l2 = level::Id::new(2);

        // Exact hold requires Optimal.
        assert!(
            table
                .install_hold(
                    0,
                    level::Rule::Exact,
                    holds::LevelStatus::Feasible,
                    holds::Combination::Max,
                    &[
                        (
                            Some(number::Rational::from(3)),
                            holds::Participation::Taking
                        ),
                        (Some(number::Rational::from(9)), holds::Participation::Idle),
                    ],
                )
                .is_err()
        );

        // Max combination holds both components at max over Taking components (3).
        let r0 = table
            .install_hold(
                0,
                level::Rule::Exact,
                holds::LevelStatus::Optimal,
                holds::Combination::Max,
                &[
                    (
                        Some(number::Rational::from(3)),
                        holds::Participation::Taking,
                    ),
                    (Some(number::Rational::from(9)), holds::Participation::Idle),
                ],
            )
            .unwrap();
        assert_eq!(r0.kind, holds::HoldKind::Exact);
        assert_eq!(
            r0.limits,
            vec![number::Rational::from(3), number::Rational::from(3)]
        );

        table
            .install_hold(
                1,
                level::Rule::Absolute { amount: 2 },
                holds::LevelStatus::Feasible,
                holds::Combination::Sum,
                &[
                    (
                        Some(number::Rational::from(4)),
                        holds::Participation::Taking,
                    ),
                    (
                        Some(number::Rational::from(5)),
                        holds::Participation::Taking,
                    ),
                ],
            )
            .unwrap();

        let after_0 = level::View::new(l0, level::Position::Earlier).after();
        let after_1 = level::View::new(l1, level::Position::Earlier).after();
        assert!(table.is_valid_at(after_0, l2, None));
        assert!(table.is_valid_at(after_1, l2, None));

        // Dropping hold 0 cascades Drop to hold 1 and invalidates both After(0) and After(1).
        table.drop_hold(0, 2);
        assert!(!table.is_valid_at(after_0, l2, None));
        assert!(!table.is_valid_at(after_1, l2, None));

        // BasisSnapshot handoff rejects stale After(0) validity fail-closed, while preserving
        // CrossoverSnapshot unconditionally.
        let mut handoff = holds::WarmStartHandoff::new();
        handoff.capture(None, after_0, None);
        let (b, _) = handoff.for_level(&table, l2);
        assert!(b.is_none());
        let _ = (validity::Region::Global, space_node::Lineage::default());
    }

    #[test]
    fn lex_orchestrator_solves_two_level_mip_with_exact_hold() {
        // min x + y s.t. x + y >= 1 (x, y binary), then min y (unique opt: x=1, y=0).
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj0 = b.objective(vec![(x, 1), (y, 1)]).unwrap();
        let obj1 = b.objective(vec![(y, 1)]).unwrap();
        b.level(level::Level::new(
            obj0,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            obj1,
            0,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let cfg = config::EngineConfig::default();
        let outcome = solve::LexOrchestrator::new()
            .solve(problem, &cfg, &solve::SolveOptions::new())
            .unwrap();
        assert_eq!(outcome.levels.level_values.len(), 2);
        assert_eq!(
            outcome.levels.level_values.first(),
            Some(&number::Rational::from(1))
        );
        assert_eq!(
            outcome.levels.level_values.get(1),
            Some(&number::Rational::from(0))
        );
    }
}
