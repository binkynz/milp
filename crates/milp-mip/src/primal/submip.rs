//! Chunked single-worker inline LNS sub-MIP runner supporting `Rins`, `Rens`,
//! `LocalBranching`, and `Proximity`.
//!
//! **Execution invariant:** [`SubMipRunner`] and [`SubMipSession`] execute strictly inline on a
//! single local [`crate::node::worker::WorkerState`] (`ExecutionMode::Inline`), never spawning
//! pool tasks from inside a pool worker, and chunk work deterministically via
//! [`milp_core::clock::ClockFrame`] so long sub-MIP neighborhoods yield cleanly across epochs.
//!
//! # References
//!
//! - Emilie Danna, Edward Rothberg, Claude Le Pape (2005). Exploring relaxation induced
//!   neighborhoods to improve MIP solutions. Mathematical Programming 102(1):71-90.
//! - Timo Berthold (2014). RENS: The optimal rounding. Mathematical Programming Computation
//!   6(1):33-54.
//! - Matteo Fischetti, Andrea Lodi (2003). Local branching. Mathematical Programming
//!   98(1-3):23-47.
//! - Matteo Fischetti, Michele Monaci (2014). Proximity search for 0-1 mixed-integer convex
//!   programming. Journal of Heuristics 20(6):709-731.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::clock;
use milp_core::model::{level, problem};
use milp_core::space::{acceptor, node as space_node, point};
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::{
    outcome as presolve_outcome, postsolve, primal as presolve_primal, scheduler as presolve_sched,
    settings as presolve_settings,
};

use crate::config;
use crate::config::types;
use crate::node::{self, conflict, pseudocost, spawn, state, store, worker};
use crate::primal::{self, neighborhood};

/// Large-neighborhood search sub-MIP family.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubMipKind {
    /// Relaxation Induced Neighborhood Search (with optional soft agreement floor).
    Rins,
    /// Relaxation Enforced Neighborhood Search.
    Rens,
    /// Fischetti-Lodi Local Branching Hamming-ball neighborhood.
    LocalBranching,
    /// Fischetti-Monaci Proximity Search minimizing Hamming distance under an objective cutoff.
    Proximity,
    /// Partial lock-fixing sub-MIP fixing a prefix of propagated integer columns.
    Fixing,
}

/// Terminal or intermediate outcome of one [`SubMipSession::step`] chunk.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubMipStepOutcome {
    /// Deterministic chunk work limit reached with open nodes remaining; resume in next epoch.
    Yielded {
        /// Raw deterministic work spent in this chunk.
        spent_raw: u64,
    },
    /// Found a feasible integral assignment on the child problem (must be evaluated on parent).
    Found {
        /// Integral child assignment in `problem` column coordinates.
        point: point::Point,
        /// Raw deterministic work spent in this chunk.
        spent_raw: u64,
    },
    /// Neighborhood sub-MIP proven infeasible within its cutoffs/bounds.
    Infeasible {
        /// Raw deterministic work spent in this chunk.
        spent_raw: u64,
    },
    /// Total sub-MIP deterministic budget or node cap exhausted without an improved point.
    Exhausted {
        /// Raw deterministic work spent in this chunk.
        spent_raw: u64,
    },
    /// Halted promptly on cooperative cancellation.
    Cancelled {
        /// Raw deterministic work spent before cancellation.
        spent_raw: u64,
    },
}

/// Early-stop policy once an inline sub-MIP discovers an improving incumbent.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SubMipStopMode {
    /// Halt immediately after finding the first improving feasible point.
    StopOnFirst,
    /// Continue searching within budget to sharpen the solution quality.
    ContinueImproving,
}

/// Specification parameters for opening a chunked inline [`SubMipSession`].
#[non_exhaustive]
pub struct SubMipSpec {
    /// LNS neighborhood family.
    pub kind: SubMipKind,
    /// Restricted working/child level context.
    pub ctx: Arc<state::LevelContext>,
    /// Inline sub-MIP engine configuration.
    pub config: config::EngineConfig,
    /// Stop immediately on first improving integer feasible candidate (`Proximity` / `Fixing`).
    pub stop_mode: SubMipStopMode,
}

/// Persistent single-worker sub-MIP search tables (`PseudocostTable` and conflict clauses).
#[non_exhaustive]
pub struct SubMipTables {
    /// Local pseudocost table.
    pub pseudocosts: pseudocost::PseudocostTable,
    /// Local 1-UIP conflict clause store.
    pub clauses: conflict::ConflictClauseStore,
}

/// Best child solution tracked across resumable sub-MIP step slices.
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct SubMipIncumbent {
    /// Best integral child point discovered so far, in `problem` column coordinates.
    pub best_point: Option<point::Point>,
    /// Best active-level objective value discovered so far.
    pub best_obj: Option<number::Rational>,
}

/// Mutable search state owned by a [`SubMipSession`].
#[non_exhaustive]
pub struct SubMipRunState {
    /// Single inline worker state (`ExecutionMode::Inline`).
    pub worker: worker::WorkerState,
    /// Open/active node frontier conserving child sub-MIP lower bounds.
    pub node_store: store::NodeStore,
    /// Pseudocost and conflict-clause tables.
    pub tables: SubMipTables,
    /// Best candidate discovered across slices so far.
    pub incumbent: SubMipIncumbent,
}

/// Deterministic chunk and total work budgets for a [`SubMipSession`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubMipBudget {
    /// Cumulative raw work spent across previous slices.
    pub total_spent_raw: u64,
    /// Hard total raw work ceiling across the entire sub-MIP session.
    pub total_budget_raw: u64,
    /// Deterministic slice cap executed per epoch step.
    pub chunk_work_raw: u64,
}

/// Resumable single-worker inline sub-MIP execution session (`Send`, zero pool recursion).
#[non_exhaustive]
pub struct SubMipSession {
    /// Immutable sub-MIP model, configuration, and stop policy.
    pub spec: SubMipSpec,
    /// Mutable single-worker search, frontier, learning tables, and best point.
    pub state: SubMipRunState,
    /// Cumulative work spent and per-chunk / total budget limits.
    pub budget: SubMipBudget,
}

impl SubMipSession {
    /// Returns the neighborhood family executed by this session.
    #[must_use]
    pub const fn kind(&self) -> SubMipKind {
        self.spec.kind
    }

    /// Returns cumulative deterministic work spent across all chunks of this sub-MIP session.
    #[must_use]
    pub const fn total_spent_raw(&self) -> u64 {
        self.budget.total_spent_raw
    }

    fn record_clock_delta(
        &mut self,
        parent_clock: &mut clock::WorkClock,
        clock_delta: Option<clock::ClockDelta>,
    ) -> u64 {
        let delta = clock_delta.unwrap_or_else(|| self.state.worker.runtime.clock.take_delta());
        let before = parent_clock.spent_raw();
        for family in clock::CounterFamily::ALL {
            let count = delta.stats().get(family);
            if count > 0 {
                parent_clock.record(family, count);
            }
        }
        let spent = parent_clock.spent_raw().saturating_sub(before);
        self.budget.total_spent_raw = self.budget.total_spent_raw.saturating_add(spent);
        spent
    }

    fn flush_step_work(&mut self, parent_clock: &mut clock::WorkClock) -> u64 {
        self.record_clock_delta(parent_clock, None)
    }

    /// Executes at most one deterministic work chunk (`budget.chunk_work_raw`) inline on this
    /// session's single [`worker::WorkerState`], returning [`SubMipStepOutcome`].
    pub fn step(
        &mut self,
        parent_clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> SubMipStepOutcome {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return SubMipStepOutcome::Cancelled { spent_raw: 0 };
        }
        if parent_clock.is_frame_expired()
            || self.budget.total_spent_raw >= self.budget.total_budget_raw
        {
            let tail = self.flush_step_work(parent_clock);
            return match self.state.incumbent.best_point.clone() {
                Some(pt) => SubMipStepOutcome::Found {
                    point: pt,
                    spent_raw: tail,
                },
                None => SubMipStepOutcome::Exhausted { spent_raw: tail },
            };
        }

        let remaining = self
            .budget
            .total_budget_raw
            .saturating_sub(self.budget.total_spent_raw);
        let slice_cap = self.budget.chunk_work_raw.min(remaining).max(1);
        let mut step_spent = 0_u64;

        loop {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                let tail = self.flush_step_work(parent_clock);
                step_spent = step_spent.saturating_add(tail);
                return SubMipStepOutcome::Cancelled {
                    spent_raw: step_spent,
                };
            }

            if parent_clock.is_frame_expired()
                || self.budget.total_spent_raw >= self.budget.total_budget_raw
            {
                return match self.state.incumbent.best_point.clone() {
                    Some(pt) => SubMipStepOutcome::Found {
                        point: pt,
                        spent_raw: step_spent,
                    },
                    None => SubMipStepOutcome::Exhausted {
                        spent_raw: step_spent,
                    },
                };
            }
            if step_spent >= slice_cap {
                return SubMipStepOutcome::Yielded {
                    spent_raw: step_spent,
                };
            }

            let Some(mut node_rec) = self
                .state
                .node_store
                .pop_next(&self.spec.config.control.memory)
            else {
                let tail = self.flush_step_work(parent_clock);
                step_spent = step_spent.saturating_add(tail);
                return match self.state.incumbent.best_point.clone() {
                    Some(pt) => SubMipStepOutcome::Found {
                        point: pt,
                        spent_raw: step_spent,
                    },
                    None => SubMipStepOutcome::Infeasible {
                        spent_raw: step_spent,
                    },
                };
            };

            let inc_ref = self.state.incumbent.best_obj.clone();
            let node_id = node_rec.id;
            let run_spec = node::NodeRunSpec {
                ctx: &self.spec.ctx,
                cfg: &self.spec.config,
                shared: node::NodeSharedSlice {
                    global_fixings: &[],
                    incumbent_bound: inc_ref.as_ref(),
                    parallel_workers: false,
                },
                limits: node::NodeRunLimits {
                    chunked_slice: false,
                    run_tree_cuts: false,
                    effective_cut_families: 0,
                    single_work_remaining: None,
                },
            };
            let mut tables = node::NodeSolveTables {
                pseudocosts: &self.state.tables.pseudocosts,
                clauses: Some(&mut self.state.tables.clauses),
                cut_pool: None,
                cancel,
            };
            let outcome = node::run_node_step(
                &run_spec,
                &mut node_rec,
                &mut self.state.worker,
                &mut tables,
                |w, s, n, f, t| {
                    let budget = w.policies.branch_scheduler.budget_for_depth(
                        &s.cfg.search.branch,
                        n.tree.depth,
                        t.pseudocosts.reliable_fraction_ppm(
                            &s.ctx.problems.problem,
                            s.cfg.search.branch.reliability.get(),
                        ),
                        0,
                        16_384,
                    );
                    let (children, _pruned_cand) = spawn::branch_fractional_inline(
                        s,
                        n,
                        f,
                        w,
                        t.pseudocosts,
                        budget,
                        t.cancel,
                    );
                    Ok(node::FractionalResolution::Branched {
                        children,
                        incumbent: None,
                        emitted_cuts: Vec::new(),
                    })
                },
            );
            let epoch_out = self.state.worker.flush_epoch_output();
            if !epoch_out.learning.pseudocosts.observations.is_empty()
                || !epoch_out.learning.pseudocosts.conflict_bumps.is_empty()
                || !epoch_out.learning.pseudocosts.closures.is_empty()
                || !epoch_out.learning.pseudocosts.inferences.is_empty()
            {
                self.state
                    .tables
                    .pseudocosts
                    .merge_deltas(&[epoch_out.learning.pseudocosts]);
            }
            let node_spent =
                self.record_clock_delta(parent_clock, epoch_out.metrics.work.clock_delta);
            step_spent = step_spent.saturating_add(node_spent);

            let accepted_inc = match outcome {
                Ok(step_res) => match step_res.kind {
                    node::NodeStepKind::DomainCrossed
                    | node::NodeStepKind::ClosedInfeasible
                    | node::NodeStepKind::ClosedCutoff
                    | node::NodeStepKind::ClosedDominated
                    | node::NodeStepKind::IntegralRejected => {
                        self.state.node_store.complete_active(node_id);
                        None
                    }
                    node::NodeStepKind::IntegralAccepted {
                        children,
                        incumbent,
                        ..
                    } => {
                        for child in children {
                            self.state
                                .node_store
                                .push_frontier(child, &self.spec.config.control.memory);
                        }
                        self.state.node_store.complete_active(node_id);
                        incumbent
                    }
                    node::NodeStepKind::LazyReenqueue { child } => {
                        self.state
                            .node_store
                            .push_frontier(child, &self.spec.config.control.memory);
                        self.state.node_store.complete_active(node_id);
                        None
                    }
                    node::NodeStepKind::FallbackBranched { children, .. } => {
                        for child in children {
                            self.state
                                .node_store
                                .push_frontier(child, &self.spec.config.control.memory);
                        }
                        self.state.node_store.complete_active(node_id);
                        None
                    }
                    node::NodeStepKind::FractionalResolved { resolution } => match *resolution {
                        node::FractionalResolution::Branched {
                            children,
                            incumbent,
                            ..
                        } => {
                            for child in children {
                                self.state
                                    .node_store
                                    .push_frontier(child, &self.spec.config.control.memory);
                            }
                            self.state.node_store.complete_active(node_id);
                            incumbent
                        }
                        node::FractionalResolution::Paused { .. } => {
                            self.state
                                .node_store
                                .return_active(node_id, &self.spec.config.control.memory);
                            if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                                return SubMipStepOutcome::Cancelled {
                                    spent_raw: step_spent,
                                };
                            }
                            if parent_clock.is_frame_expired()
                                || self.budget.total_spent_raw >= self.budget.total_budget_raw
                                || step_spent == 0
                            {
                                return match self.state.incumbent.best_point.clone() {
                                    Some(pt) => SubMipStepOutcome::Found {
                                        point: pt,
                                        spent_raw: step_spent,
                                    },
                                    None => SubMipStepOutcome::Exhausted {
                                        spent_raw: step_spent,
                                    },
                                };
                            }
                            return SubMipStepOutcome::Yielded {
                                spent_raw: step_spent,
                            };
                        }
                    },
                    node::NodeStepKind::Paused { .. } => {
                        self.state
                            .node_store
                            .return_active(node_id, &self.spec.config.control.memory);
                        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                            return SubMipStepOutcome::Cancelled {
                                spent_raw: step_spent,
                            };
                        }
                        if parent_clock.is_frame_expired()
                            || self.budget.total_spent_raw >= self.budget.total_budget_raw
                            || step_spent == 0
                        {
                            return match self.state.incumbent.best_point.clone() {
                                Some(pt) => SubMipStepOutcome::Found {
                                    point: pt,
                                    spent_raw: step_spent,
                                },
                                None => SubMipStepOutcome::Exhausted {
                                    spent_raw: step_spent,
                                },
                            };
                        }
                        return SubMipStepOutcome::Yielded {
                            spent_raw: step_spent,
                        };
                    }
                },
                Err(_) => {
                    self.state
                        .node_store
                        .return_active(node_id, &self.spec.config.control.memory);
                    return match self.state.incumbent.best_point.clone() {
                        Some(pt) => SubMipStepOutcome::Found {
                            point: pt,
                            spent_raw: step_spent,
                        },
                        None => SubMipStepOutcome::Exhausted {
                            spent_raw: step_spent,
                        },
                    };
                }
            };

            if let Some(inc) = accepted_inc {
                let pts: Vec<i64> = inc
                    .candidate
                    .values
                    .iter()
                    .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()).unwrap_or(0))
                    .collect();
                let pt = point::Point::new(pts);
                let better = self
                    .state
                    .incumbent
                    .best_obj
                    .as_ref()
                    .is_none_or(|cur| inc.candidate.active_value < *cur);
                if better {
                    self.state.incumbent.best_obj = Some(inc.candidate.active_value);
                    self.state.incumbent.best_point = Some(pt.clone());
                    if self.spec.stop_mode == SubMipStopMode::StopOnFirst {
                        return SubMipStepOutcome::Found {
                            point: pt,
                            spent_raw: step_spent,
                        };
                    }
                }
            }
        }
    }
}

/// Stateless builder and inline single-worker launcher for LNS neighborhood sub-MIPs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubMipRunner;

impl SubMipRunner {
    /// Creates a [`SubMipRunner`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Builds the restricted child [`problem::MipProblem`] for `spec`, returning `None` if no
    /// non-trivial neighborhood could be formed.
    #[must_use]
    pub fn build_neighborhood(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
    ) -> Option<problem::MipProblem> {
        let base_boxes = primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
        match spec.target.kind {
            SubMipKind::Rins => neighborhood::build_rins(spec, &base_boxes),
            SubMipKind::Rens => neighborhood::build_rens(spec, &base_boxes),
            SubMipKind::LocalBranching => neighborhood::build_local_branching(spec, &base_boxes),
            SubMipKind::Proximity => neighborhood::build_proximity(spec, &base_boxes),
            SubMipKind::Fixing => neighborhood::build_fixing(spec, &base_boxes),
        }
    }

    /// Opens a chunked inline [`SubMipSession`] for `spec` bounded by `total_budget_raw` and
    /// `cfg.heur.submip.budget.chunk_work`.
    ///
    /// Always configures `ExecutionMode::Inline` and disables nested heuristics/sub-MIPs inside
    /// the child solve to guarantee zero recursive thread-pool dispatch.
    #[must_use]
    pub fn start_session(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
    ) -> Option<SubMipSession> {
        self.start_session_with_cancel(spec, cfg, total_budget_raw, None)
    }

    /// Opens a chunked inline [`SubMipSession`] with cooperative cancellation propagated into
    /// child lightweight presolve.
    #[must_use]
    pub fn start_session_with_cancel(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<SubMipSession> {
        self.start_session_inner(spec, cfg, total_budget_raw, None, cancel)
            .0
    }

    fn start_session_inner(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        pre_clock_target: Option<&mut clock::WorkClock>,
        cancel: Option<&AtomicBool>,
    ) -> (Option<SubMipSession>, u64) {
        let Some(built_child) = self.build_neighborhood(spec) else {
            return (None, 0);
        };
        let child_problem = Arc::new(built_child);
        let child_level = match spec.target.kind {
            SubMipKind::Proximity => level::Id::new(0),
            _ => spec.target.active_level,
        };
        let mut child_cfg = config::EngineConfig::without_heuristics()
            .with_seed(cfg.runtime.seed ^ 0x517C_C1B7_2722_0A95)
            .with_execution(types::ExecutionMode::Inline);
        child_cfg.control.work.slice.epoch_slice = cfg.control.work.slice.epoch_slice;

        let mut local_pre_clock = clock::WorkClock::new(
            clock::WorkerId::MAIN,
            child_cfg.control.work.family_weights(),
        );
        let pre_using_external = pre_clock_target.is_some();
        let active_pre_clock: &mut clock::WorkClock = match pre_clock_target {
            Some(ext) => ext,
            None => &mut local_pre_clock,
        };
        let presolve_col_cap = match spec.target.kind {
            SubMipKind::Fixing | SubMipKind::Rens | SubMipKind::Rins => {
                primal::SUBMIP_PRESOLVE_COL_CAP
            }
            SubMipKind::LocalBranching | SubMipKind::Proximity => {
                primal::SUBMIP_HAMMING_PRESOLVE_COL_CAP
            }
        };
        let pre_budget = (total_budget_raw / 4)
            .clamp(
                primal::SUBMIP_PRESOLVE_MIN_BUDGET,
                primal::SUBMIP_PRESOLVE_MAX_BUDGET,
            )
            .min(total_budget_raw);
        let mut pre_spent = 0_u64;
        let (reduced_problem, postsolve_map, sub_structure, child_problem) = if cfg
            .relaxation
            .presolve
            .enabled
            .is_on()
            && child_problem.columns().len() > primal::SUBMIP_MIN_PRESOLVE_COLS
            && child_problem.columns().len() <= presolve_col_cap
        {
            let Ok(mut pset) = cfg.relaxation.presolve.to_presolve_settings() else {
                return (None, 0);
            };
            if let presolve_settings::PresolveMode::On(ref mut caps) = pset.mode {
                caps.rounds = presolve_settings::Rounds::new(2).unwrap_or(caps.rounds);
                caps.effort = presolve_settings::Effort::new(4).unwrap_or(caps.effort);
            }
            pset.strengthen = presolve_settings::StrengthenMode::Off;
            pset.structure = presolve_settings::StructureMode::Off;
            let mut pre_frame = active_pre_clock.push_frame(pre_budget);
            let mut sched = presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
            let no_hold = presolve_primal::NoHold::new();
            let acceptance = if child_problem.families().is_empty() {
                acceptor::Acceptance::Every
            } else {
                acceptor::Acceptance::Refusing
            };
            let primary_out = presolve_primal::Presolve::run_scheduled(
                &child_problem,
                pset,
                &no_hold,
                acceptance,
                &mut sched,
            );
            match primary_out {
                presolve_outcome::Outcome::Infeasible(_) => {
                    if spec.target.kind == SubMipKind::Rens && !pre_frame.is_expired() {
                        let base_boxes =
                            primal::active_bounds_vec(spec.target.problem, spec.target.bounds);
                        let zero_floor = types::PerMille::default();
                        let tight_only = neighborhood::NeighborhoodSpec {
                            params: neighborhood::NeighborhoodParams {
                                floor_per_mille: zero_floor,
                                ..spec.params
                            },
                            ..*spec
                        };
                        let Some(relaxed_child) = neighborhood::build_rens_with_mode(
                            &tight_only,
                            &base_boxes,
                            neighborhood::RensFractionalMode::Tighten,
                        )
                        .or_else(|| {
                            neighborhood::build_rens_with_mode(
                                spec,
                                &base_boxes,
                                neighborhood::RensFractionalMode::LeaveOpen,
                            )
                        }) else {
                            let sp = pre_frame.finish();
                            return (None, sp);
                        };
                        let child_prob = Arc::new(relaxed_child);
                        let mut retry_sched =
                            presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
                        let retry_out = presolve_primal::Presolve::run_scheduled(
                            &child_prob,
                            pset,
                            &no_hold,
                            acceptance,
                            &mut retry_sched,
                        );
                        pre_spent = pre_frame.finish();
                        match retry_out {
                            presolve_outcome::Outcome::Infeasible(_) => {
                                return (None, pre_spent);
                            }
                            presolve_outcome::Outcome::Reduced(r) => (
                                Arc::clone(r.problem()),
                                Arc::clone(r.postsolve()),
                                r.structure().clone(),
                                child_prob,
                            ),
                            presolve_outcome::Outcome::Unchanged(_)
                            | presolve_outcome::Outcome::Stopped { .. }
                            | _ => (
                                Arc::clone(&child_prob),
                                Arc::new(postsolve::Postsolve::identity()),
                                structure::Structure::new(),
                                child_prob,
                            ),
                        }
                    } else {
                        pre_spent = pre_frame.finish();
                        return (None, pre_spent);
                    }
                }
                presolve_outcome::Outcome::Reduced(r) => {
                    pre_spent = pre_frame.finish();
                    (
                        Arc::clone(r.problem()),
                        Arc::clone(r.postsolve()),
                        r.structure().clone(),
                        child_problem,
                    )
                }
                presolve_outcome::Outcome::Unchanged(_)
                | presolve_outcome::Outcome::Stopped { .. }
                | _ => {
                    pre_spent = pre_frame.finish();
                    (
                        Arc::clone(&child_problem),
                        Arc::new(postsolve::Postsolve::identity()),
                        structure::Structure::new(),
                        child_problem,
                    )
                }
            }
        } else {
            (
                Arc::clone(&child_problem),
                Arc::new(postsolve::Postsolve::identity()),
                structure::Structure::new(),
                child_problem,
            )
        };
        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&reduced_problem),
            Arc::clone(&child_problem),
            postsolve_map,
            &sub_structure,
            child_level,
            Vec::new(),
        ));
        let Ok(mut worker) = worker::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &child_cfg)
        else {
            return (None, pre_spent);
        };
        if !pre_using_external {
            for family in clock::CounterFamily::ALL {
                let count = local_pre_clock.view().family_count(family);
                if count > 0 {
                    worker.runtime.clock.record(family, count);
                }
            }
        }
        let mut node_store = store::NodeStore::new();
        let root = store::NodeRecord::new(
            store::NodeId::ROOT,
            number::Rational::from(-(1_i128 << 60)),
            primal::SUBMIP_ROOT_ESTIMATE,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        node_store.push_frontier(root, &child_cfg.control.memory);

        let chunk_work_raw = cfg.search.heur.submip.budget.chunk_work.get().max(1_024);
        let initial_spent = if pre_using_external { pre_spent } else { 0 };
        let session = SubMipSession {
            spec: SubMipSpec {
                kind: spec.target.kind,
                ctx,
                config: child_cfg,
                stop_mode: if matches!(spec.target.kind, SubMipKind::Proximity | SubMipKind::Fixing)
                {
                    SubMipStopMode::StopOnFirst
                } else {
                    SubMipStopMode::ContinueImproving
                },
            },
            state: SubMipRunState {
                worker,
                node_store,
                tables: SubMipTables {
                    pseudocosts: pseudocost::PseudocostTable::new(reduced_problem.columns().len()),
                    clauses: conflict::ConflictClauseStore::default(),
                },
                incumbent: SubMipIncumbent::default(),
            },
            budget: SubMipBudget {
                total_spent_raw: initial_spent,
                total_budget_raw: total_budget_raw.max(1),
                chunk_work_raw,
            },
        };

        (Some(session), initial_spent)
    }

    /// Runs a complete sub-MIP neighborhood inline to completion or budget exhaustion.
    pub fn run_inline(
        &self,
        spec: &neighborhood::NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> SubMipStepOutcome {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return SubMipStepOutcome::Cancelled { spent_raw: 0 };
        }
        if clock.is_frame_expired() {
            return SubMipStepOutcome::Exhausted { spent_raw: 0 };
        }
        let (maybe_session, pre_spent) =
            self.start_session_inner(spec, cfg, total_budget_raw, Some(clock), cancel);
        let Some(mut session) = maybe_session else {
            return SubMipStepOutcome::Infeasible {
                spent_raw: pre_spent,
            };
        };
        let mut total_delta = pre_spent;
        loop {
            match session.step(clock, cancel) {
                SubMipStepOutcome::Yielded { spent_raw } => {
                    total_delta = total_delta.saturating_add(spent_raw);
                    if spent_raw == 0 || clock.is_frame_expired() {
                        return match session.state.incumbent.best_point {
                            Some(pt) => SubMipStepOutcome::Found {
                                point: pt,
                                spent_raw: total_delta,
                            },
                            None => SubMipStepOutcome::Exhausted {
                                spent_raw: total_delta,
                            },
                        };
                    }
                }
                SubMipStepOutcome::Found { point, spent_raw } => {
                    return SubMipStepOutcome::Found {
                        point,
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                SubMipStepOutcome::Infeasible { spent_raw } => {
                    return SubMipStepOutcome::Infeasible {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                SubMipStepOutcome::Exhausted { spent_raw } => {
                    return SubMipStepOutcome::Exhausted {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
                SubMipStepOutcome::Cancelled { spent_raw } => {
                    return SubMipStepOutcome::Cancelled {
                        spent_raw: total_delta.saturating_add(spent_raw),
                    };
                }
            }
        }
    }
}
