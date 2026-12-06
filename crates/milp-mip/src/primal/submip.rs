//! Chunked single-worker inline LNS sub-MIP runner supporting `Rins`, `Rens`,
//! `LocalBranching`, and `Proximity`.
//!
//! **Execution invariant:** [`SubMipRunner`] and [`SubMipSession`] execute strictly inline on a
//! single local [`crate::node::state::WorkerState`] (`ExecutionMode::Inline`), never spawning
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

use std::cmp::Ordering;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::ToPrimitive as _;

use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{acceptor, node as space_node, point};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::{
    outcome as presolve_outcome, postsolve, primal as presolve_primal, scheduler as presolve_sched,
    settings as presolve_settings,
};

use crate::config;
use crate::config::types;
use crate::node::{self, branch, conflict, state, store};
use crate::primal;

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

/// Specification used to construct a neighborhood sub-MIP child problem.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct NeighborhoodSpec<'a> {
    /// Parent working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level identifier.
    pub active_level: level::Id,
    /// Active domain bounds at the parent node/root.
    pub bounds: &'a [domain::Bounds],
    /// Neighborhood kind (`Rins`, `Rens`, `LocalBranching`, `Proximity`, or `Fixing`).
    pub kind: SubMipKind,
    /// Reference LP relaxation primal values (`Rins` / `Rens`).
    pub relaxed: Option<&'a [f64]>,
    /// Reference incumbent integer values (`Rins`, `LocalBranching`, `Proximity`).
    pub incumbent: Option<&'a [i64]>,
    /// Pre-propagated partial `(column, value)` integer fixings for `Fixing`.
    pub fixed_assignments: Option<&'a [(column::Id, i64)]>,
    /// Minimum fixed-integer ratio in per-mille (`0..=1_000`) for soft `Rins`/`Rens`.
    pub floor_per_mille: types::PerMille,
    /// Hamming-ball radius `k` for `LocalBranching`.
    pub radius: u32,
    /// Linear objective cutoff `c^T x <= target_linear` for `Proximity`.
    pub proximity_target_linear: Option<i64>,
}

impl<'a> NeighborhoodSpec<'a> {
    /// Creates a [`NeighborhoodSpec`] for `kind`.
    #[must_use]
    pub fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        kind: SubMipKind,
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            kind,
            relaxed: None,
            incumbent: None,
            fixed_assignments: None,
            floor_per_mille: types::PerMille::new(250).unwrap_or_default(),
            radius: 20,
            proximity_target_linear: None,
        }
    }

    /// Attaches reference LP relaxation and/or incumbent primal vectors.
    #[must_use]
    pub const fn with_references(
        mut self,
        relaxed: Option<&'a [f64]>,
        incumbent: Option<&'a [i64]>,
    ) -> Self {
        self.relaxed = relaxed;
        self.incumbent = incumbent;
        self
    }

    /// Attaches partial integer fixings for [`SubMipKind::Fixing`].
    #[must_use]
    pub const fn with_fixed_assignments(
        mut self,
        fixed_assignments: Option<&'a [(column::Id, i64)]>,
    ) -> Self {
        self.fixed_assignments = fixed_assignments;
        self
    }

    /// Sets the soft fixing floor in per-mille, Hamming radius, and proximity target.
    #[must_use]
    pub const fn with_params(
        mut self,
        floor_per_mille: types::PerMille,
        radius: u32,
        proximity_target_linear: Option<i64>,
    ) -> Self {
        self.floor_per_mille = floor_per_mille;
        self.radius = radius;
        self.proximity_target_linear = proximity_target_linear;
        self
    }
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
    pub stop_on_first: bool,
}

/// Persistent single-worker sub-MIP search tables (`PseudocostTable` and conflict clauses).
#[non_exhaustive]
pub struct SubMipTables {
    /// Local pseudocost table.
    pub pseudocosts: branch::PseudocostTable,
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
    pub worker: state::WorkerState,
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

    fn flush_step_work(&mut self, parent_clock: &mut clock::WorkClock) -> u64 {
        let clock_delta = self.state.worker.runtime.clock.take_delta();
        let before = parent_clock.spent_raw();
        for family in clock::CounterFamily::ALL {
            let count = clock_delta.stats().get(family);
            if count > 0 {
                parent_clock.record(family, count);
            }
        }
        let spent = parent_clock.spent_raw().saturating_sub(before);
        self.budget.total_spent_raw = self.budget.total_spent_raw.saturating_add(spent);
        spent
    }

    /// Executes at most one deterministic work chunk (`budget.chunk_work_raw`) inline on this
    /// session's single [`state::WorkerState`], returning [`SubMipStepOutcome`].
    pub fn step(
        &mut self,
        parent_clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> SubMipStepOutcome {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return SubMipStepOutcome::Cancelled { spent_raw: 0 };
        }
        if self.budget.total_spent_raw >= self.budget.total_budget_raw {
            return match self.state.incumbent.best_point.clone() {
                Some(pt) => SubMipStepOutcome::Found {
                    point: pt,
                    spent_raw: 0,
                },
                None => SubMipStepOutcome::Exhausted { spent_raw: 0 },
            };
        }

        let remaining = self
            .budget
            .total_budget_raw
            .saturating_sub(self.budget.total_spent_raw);
        let slice_cap = self.budget.chunk_work_raw.min(remaining).max(1);
        let before = self.state.worker.runtime.clock.spent_raw();

        loop {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                let delta = self.flush_step_work(parent_clock);
                return SubMipStepOutcome::Cancelled { spent_raw: delta };
            }

            let elapsed_slice = self
                .state
                .worker
                .runtime
                .clock
                .spent_raw()
                .saturating_sub(before);
            if elapsed_slice >= slice_cap {
                let delta = self.flush_step_work(parent_clock);
                if self.budget.total_spent_raw >= self.budget.total_budget_raw {
                    return match self.state.incumbent.best_point.clone() {
                        Some(pt) => SubMipStepOutcome::Found {
                            point: pt,
                            spent_raw: delta,
                        },
                        None => SubMipStepOutcome::Exhausted { spent_raw: delta },
                    };
                }
                return SubMipStepOutcome::Yielded { spent_raw: delta };
            }

            let Some(mut node_rec) = self.state.node_store.pop_next(&self.spec.config.memory)
            else {
                let delta = self.flush_step_work(parent_clock);
                return match self.state.incumbent.best_point.clone() {
                    Some(pt) => SubMipStepOutcome::Found {
                        point: pt,
                        spent_raw: delta,
                    },
                    None => SubMipStepOutcome::Infeasible { spent_raw: delta },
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
                pseudocosts: &mut self.state.tables.pseudocosts,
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
                        &s.cfg.branch,
                        n.depth,
                        t.pseudocosts.reliable_fraction_ppm(
                            &s.ctx.problems.problem,
                            s.cfg.branch.reliability.get(),
                        ),
                        0,
                        16_384,
                    );
                    let (children, _pruned_cand) =
                        node::branch_fractional_inline(s, n, f, w, t.pseudocosts, budget, t.cancel);
                    Ok(node::FractionalResolution::Branched {
                        children,
                        incumbent: None,
                        emitted_cuts: Vec::new(),
                    })
                },
            );
            let _ = self.state.worker.flush_epoch_output();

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
                                .push_frontier(child, &self.spec.config.memory);
                        }
                        self.state.node_store.complete_active(node_id);
                        incumbent
                    }
                    node::NodeStepKind::LazyReenqueue { child } => {
                        self.state
                            .node_store
                            .push_frontier(child, &self.spec.config.memory);
                        self.state.node_store.complete_active(node_id);
                        None
                    }
                    node::NodeStepKind::FallbackBranched { children, .. } => {
                        for child in children {
                            self.state
                                .node_store
                                .push_frontier(child, &self.spec.config.memory);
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
                                    .push_frontier(child, &self.spec.config.memory);
                            }
                            self.state.node_store.complete_active(node_id);
                            incumbent
                        }
                        node::FractionalResolution::Paused { .. } => {
                            self.state
                                .node_store
                                .return_active(node_id, &self.spec.config.memory);
                            let delta = self.flush_step_work(parent_clock);
                            if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                                return SubMipStepOutcome::Cancelled { spent_raw: delta };
                            }
                            if self.budget.total_spent_raw >= self.budget.total_budget_raw {
                                return match self.state.incumbent.best_point.clone() {
                                    Some(pt) => SubMipStepOutcome::Found {
                                        point: pt,
                                        spent_raw: delta,
                                    },
                                    None => SubMipStepOutcome::Exhausted { spent_raw: delta },
                                };
                            }
                            return SubMipStepOutcome::Yielded { spent_raw: delta };
                        }
                    },
                    node::NodeStepKind::Paused { .. } => {
                        self.state
                            .node_store
                            .return_active(node_id, &self.spec.config.memory);
                        let delta = self.flush_step_work(parent_clock);
                        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                            return SubMipStepOutcome::Cancelled { spent_raw: delta };
                        }
                        if self.budget.total_spent_raw >= self.budget.total_budget_raw {
                            return match self.state.incumbent.best_point.clone() {
                                Some(pt) => SubMipStepOutcome::Found {
                                    point: pt,
                                    spent_raw: delta,
                                },
                                None => SubMipStepOutcome::Exhausted { spent_raw: delta },
                            };
                        }
                        return SubMipStepOutcome::Yielded { spent_raw: delta };
                    }
                },
                Err(_) => {
                    self.state
                        .node_store
                        .return_active(node_id, &self.spec.config.memory);
                    let delta = self.flush_step_work(parent_clock);
                    return match self.state.incumbent.best_point.clone() {
                        Some(pt) => SubMipStepOutcome::Found {
                            point: pt,
                            spent_raw: delta,
                        },
                        None => SubMipStepOutcome::Exhausted { spent_raw: delta },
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
                    if self.spec.stop_on_first {
                        let delta = self.flush_step_work(parent_clock);
                        return SubMipStepOutcome::Found {
                            point: pt,
                            spent_raw: delta,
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
    pub fn build_neighborhood(&self, spec: &NeighborhoodSpec<'_>) -> Option<problem::MipProblem> {
        let base_boxes = primal::active_bounds_vec(spec.problem, spec.bounds);
        match spec.kind {
            SubMipKind::Rins => build_rins(spec, &base_boxes),
            SubMipKind::Rens => build_rens(spec, &base_boxes),
            SubMipKind::LocalBranching => build_local_branching(spec, &base_boxes),
            SubMipKind::Proximity => build_proximity(spec, &base_boxes),
            SubMipKind::Fixing => build_fixing(spec, &base_boxes),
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
        spec: &NeighborhoodSpec<'_>,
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
        spec: &NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        cancel: Option<&AtomicBool>,
    ) -> Option<SubMipSession> {
        let child_problem = Arc::new(self.build_neighborhood(spec)?);
        let child_level = match spec.kind {
            SubMipKind::Proximity => level::Id::new(0),
            _ => spec.active_level,
        };
        let mut child_cfg = config::EngineConfig::without_heuristics()
            .with_seed(cfg.seed ^ 0x517C_C1B7_2722_0A95)
            .with_execution(types::ExecutionMode::Inline);
        child_cfg.work.slice.epoch_slice = cfg.work.slice.epoch_slice;

        let mut pre_clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, child_cfg.work.family_weights());
        let presolve_col_cap = match spec.kind {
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
        let (reduced_problem, postsolve_map, sub_structure, child_problem) = if cfg
            .presolve
            .enabled
            .is_on()
            && child_problem.columns().len() > primal::SUBMIP_MIN_PRESOLVE_COLS
            && child_problem.columns().len() <= presolve_col_cap
        {
            let mut pset = cfg.presolve.to_presolve_settings().ok()?;
            if let presolve_settings::PresolveMode::On(ref mut caps) = pset.mode {
                caps.rounds = presolve_settings::Rounds::new(2).unwrap_or(caps.rounds);
                caps.effort = presolve_settings::Effort::new(4).unwrap_or(caps.effort);
            }
            pset.strengthen = presolve_settings::StrengthenMode::Off;
            pset.structure = presolve_settings::StructureMode::Off;
            let mut pre_frame = pre_clock.push_frame(pre_budget);
            let mut sched = presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
            let no_hold = presolve_primal::NoHold::new();
            let acceptance = if child_problem.families().is_empty() {
                acceptor::Acceptance::Every
            } else {
                acceptor::Acceptance::Refusing
            };
            match presolve_primal::Presolve::run_scheduled(
                &child_problem,
                pset,
                &no_hold,
                acceptance,
                &mut sched,
            ) {
                presolve_outcome::Outcome::Infeasible(_) => {
                    if spec.kind == SubMipKind::Rens && !pre_frame.is_expired() {
                        let base_boxes = primal::active_bounds_vec(spec.problem, spec.bounds);
                        let zero_floor = types::PerMille::default();
                        let tight_only = NeighborhoodSpec {
                            floor_per_mille: zero_floor,
                            ..*spec
                        };
                        let relaxed_child = build_rens_with_mode(&tight_only, &base_boxes, true)
                            .or_else(|| build_rens_with_mode(spec, &base_boxes, false))?;
                        let child_prob = Arc::new(relaxed_child);
                        let mut retry_sched =
                            presolve_sched::PresolveScheduler::new(pre_frame.clock_mut(), cancel);
                        match presolve_primal::Presolve::run_scheduled(
                            &child_prob,
                            pset,
                            &no_hold,
                            acceptance,
                            &mut retry_sched,
                        ) {
                            presolve_outcome::Outcome::Infeasible(_) => return None,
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
                        return None;
                    }
                }
                presolve_outcome::Outcome::Reduced(r) => (
                    Arc::clone(r.problem()),
                    Arc::clone(r.postsolve()),
                    r.structure().clone(),
                    child_problem,
                ),
                presolve_outcome::Outcome::Unchanged(_)
                | presolve_outcome::Outcome::Stopped { .. }
                | _ => (
                    Arc::clone(&child_problem),
                    Arc::new(postsolve::Postsolve::identity()),
                    structure::Structure::new(),
                    child_problem,
                ),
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
        let mut worker =
            state::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &child_cfg).ok()?;
        for family in clock::CounterFamily::ALL {
            let count = pre_clock.view().family_count(family);
            if count > 0 {
                worker.runtime.clock.record(family, count);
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
        node_store.push_frontier(root, &child_cfg.memory);

        let chunk_work_raw = cfg.heur.submip.budget.chunk_work.max(1_024);
        Some(SubMipSession {
            spec: SubMipSpec {
                kind: spec.kind,
                ctx,
                config: child_cfg,
                stop_on_first: matches!(spec.kind, SubMipKind::Proximity | SubMipKind::Fixing),
            },
            state: SubMipRunState {
                worker,
                node_store,
                tables: SubMipTables {
                    pseudocosts: branch::PseudocostTable::new(reduced_problem.columns().len()),
                    clauses: conflict::ConflictClauseStore::default(),
                },
                incumbent: SubMipIncumbent::default(),
            },
            budget: SubMipBudget {
                total_spent_raw: 0,
                total_budget_raw: total_budget_raw.max(1),
                chunk_work_raw,
            },
        })
    }

    /// Runs a complete sub-MIP neighborhood inline to completion or budget exhaustion.
    pub fn run_inline(
        &self,
        spec: &NeighborhoodSpec<'_>,
        cfg: &config::EngineConfig,
        total_budget_raw: u64,
        clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> SubMipStepOutcome {
        let Some(mut session) = self.start_session_with_cancel(spec, cfg, total_budget_raw, cancel)
        else {
            return SubMipStepOutcome::Infeasible { spent_raw: 0 };
        };
        let mut total_delta = 0_u64;
        loop {
            match session.step(clock, cancel) {
                SubMipStepOutcome::Yielded { spent_raw } => {
                    total_delta = total_delta.saturating_add(spent_raw);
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

fn build_rins(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let lp = spec.relaxed?;
    let inc = spec.incumbent?;
    let mut updated = base_boxes.to_vec();
    let mut fixed_count = 0_usize;
    let mut total_ints = 0_usize;
    let mut soft_pool: Vec<(f64, column::Id, i64)> = Vec::new();

    for (col_id, col_def) in spec.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let lv = lp.get(col_id.slot()).copied().unwrap_or(0.0);
        let iv = inc
            .get(col_id.slot())
            .copied()
            .unwrap_or(b.lower())
            .clamp(b.lower(), b.upper());
        let diff = (lv - iv.to_f64().unwrap_or(0.0)).abs();
        if diff <= node::INTEGRALITY_EPS {
            if let Ok(fb) = domain::Bounds::fixed(iv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        } else {
            soft_pool.push((diff, col_id, iv));
        }
    }

    if total_ints <= 1 {
        return None;
    }
    let target = (total_ints
        .saturating_mul(usize::try_from(spec.floor_per_mille.get()).unwrap_or(0)))
    .div_ceil(1_000)
    .min(total_ints.saturating_sub(1));
    if fixed_count < target {
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, col_id, iv) in soft_pool {
            if fixed_count >= target {
                break;
            }
            if let Ok(fb) = domain::Bounds::fixed(iv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        }
    }
    if fixed_count == 0 || fixed_count >= total_ints {
        return None;
    }

    rebuild_with_bounds(spec.problem, &updated, &[], None)
}

fn build_rens(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    build_rens_with_mode(spec, base_boxes, true)
}

fn build_rens_with_mode(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
    tighten_fractionals: bool,
) -> Option<problem::MipProblem> {
    let lp = spec.relaxed?;
    let mut updated = base_boxes.to_vec();
    let mut fixed_count = 0_usize;
    let mut tightened_count = 0_usize;
    let mut total_ints = 0_usize;
    let mut extra_cands: Vec<(f64, u64, column::Id, i64)> = Vec::new();
    let mut abs_costs = vec![0_u64; spec.problem.columns().len()];
    if let Some(lvl) = spec.problem.objectives().level(spec.active_level)
        && let Some(obj) = spec.problem.objectives().objective(lvl.objective())
    {
        for (col_id, coeff) in obj.terms() {
            if let Some(cell) = abs_costs.get_mut(col_id.slot()) {
                *cell = (*cell).max(coeff.unsigned_abs());
            }
        }
    }

    for (col_id, col_def) in spec.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        total_ints = total_ints.saturating_add(1);
        let lv = lp.get(col_id.slot()).copied().unwrap_or(0.0);
        if !lv.is_finite() {
            continue;
        }
        let rounded = lv.round();
        let diff = (lv - rounded).abs();
        if diff <= node::INTEGRALITY_EPS
            && let Some(rv) = rounded.to_i64()
        {
            let rv = rv.clamp(b.lower(), b.upper());
            if let Ok(fb) = domain::Bounds::fixed(rv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        } else {
            if let Some(target) = rounded.to_i64() {
                let clamped = target.clamp(b.lower(), b.upper());
                let cost = abs_costs.get(col_id.slot()).copied().unwrap_or(0);
                extra_cands.push((diff, cost, col_id, clamped));
            }
            if tighten_fractionals
                && let (Some(lo_raw), Some(hi_raw)) = (lv.floor().to_i64(), lv.ceil().to_i64())
            {
                let lo = lo_raw.clamp(b.lower(), b.upper());
                let hi = hi_raw.clamp(lo, b.upper());
                if (lo > b.lower() || hi < b.upper())
                    && let Ok(nb) = domain::Bounds::new(lo, hi)
                    && let Some(slot) = updated.get_mut(col_id.slot())
                {
                    *slot = nb;
                    tightened_count = tightened_count.saturating_add(1);
                }
            }
        }
    }

    if total_ints <= 1 {
        return None;
    }
    let required = usize::try_from(
        u128::from(spec.floor_per_mille.get())
            .saturating_mul(u128::try_from(total_ints).unwrap_or(u128::MAX))
            .div_ceil(1_000_u128),
    )
    .unwrap_or(usize::MAX)
    .min(total_ints.saturating_sub(1));
    if tighten_fractionals && fixed_count < required && !extra_cands.is_empty() {
        extra_cands.sort_by(|(ld, lc, lid, _), (rd, rc, rid, _)| {
            ld.total_cmp(rd)
                .then_with(|| rc.cmp(lc))
                .then_with(|| lid.cmp(rid))
        });
        let need = required.saturating_sub(fixed_count);
        for (_, _, col_id, target) in extra_cands.into_iter().take(need) {
            if let Ok(fb) = domain::Bounds::fixed(target)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        }
    }
    if (fixed_count == 0 && tightened_count == 0) || fixed_count >= total_ints {
        return None;
    }

    rebuild_with_bounds(spec.problem, &updated, &[], None)
}

fn build_fixing(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let fixed = spec.fixed_assignments?;
    if fixed.is_empty() {
        return None;
    }
    let mut updated = base_boxes.to_vec();
    let mut applied = 0_usize;
    for &(col_id, val) in fixed {
        let Some(col_def) = spec.problem.columns().get(col_id) else {
            continue;
        };
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = updated.get(col_id.slot()).copied()?;
        if b.is_fixed() {
            continue;
        }
        let clamped = val.clamp(b.lower(), b.upper());
        if let Ok(fb) = domain::Bounds::fixed(clamped)
            && let Some(slot) = updated.get_mut(col_id.slot())
        {
            *slot = fb;
            applied = applied.saturating_add(1);
        }
    }
    if applied == 0 {
        return None;
    }
    let remaining_ints = spec
        .problem
        .columns()
        .iter()
        .filter(|(cid, cdef)| {
            cdef.integrality() == column::Integrality::Integer
                && updated.get(cid.slot()).is_some_and(|b| !b.is_fixed())
        })
        .count();
    if remaining_ints == 0 {
        return None;
    }

    rebuild_with_bounds(spec.problem, &updated, &[], None)
}

fn build_local_branching(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let inc = spec.incumbent?;
    let mut terms = Vec::new();
    let mut ones = 0_i64;
    let mut binaries = 0_u32;

    for (col_id, col_def) in spec.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.lower() == 0 && b.upper() == 1 {
            binaries = binaries.saturating_add(1);
            let iv = inc.get(col_id.slot()).copied().unwrap_or(0);
            if iv == 1 {
                terms.push((col_id, -1));
                ones = ones.saturating_add(1);
            } else {
                terms.push((col_id, 1));
            }
        }
    }
    if binaries <= 2 || spec.radius == 0 || spec.radius >= binaries {
        return None;
    }
    let rhs = i64::from(spec.radius).checked_sub(ones)?;
    let extra_row = row::Row::at_most(terms, rhs, row::Origin::Level(spec.active_level));

    rebuild_with_bounds(spec.problem, base_boxes, &[extra_row], None)
}

fn build_proximity(
    spec: &NeighborhoodSpec<'_>,
    base_boxes: &[domain::Bounds],
) -> Option<problem::MipProblem> {
    let inc = spec.incumbent?;
    let target_linear = spec.proximity_target_linear?;
    let lvl = spec.problem.objectives().level(spec.active_level)?;
    let obj = spec.problem.objectives().objective(lvl.objective())?;
    let cutoff_row = row::Row::at_most(
        obj.terms().to_vec(),
        target_linear,
        row::Origin::Level(spec.active_level),
    );

    let mut hamming_terms = Vec::new();
    let mut ones = 0_i128;
    for (col_id, col_def) in spec.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let b = base_boxes.get(col_id.slot()).copied()?;
        if b.lower() == 0 && b.upper() == 1 {
            let iv = inc.get(col_id.slot()).copied().unwrap_or(0);
            if iv == 1 {
                hamming_terms.push((col_id, -1_i64));
                ones = ones.saturating_add(1);
            } else {
                hamming_terms.push((col_id, 1_i64));
            }
        }
    }
    if hamming_terms.is_empty() {
        return None;
    }

    rebuild_with_bounds(
        spec.problem,
        base_boxes,
        &[cutoff_row],
        Some((hamming_terms, ones)),
    )
}

fn rebuild_with_bounds(
    src: &problem::MipProblem,
    bounds: &[domain::Bounds],
    extra_rows: &[row::Row],
    override_obj: Option<(Vec<(column::Id, i64)>, i128)>,
) -> Option<problem::MipProblem> {
    let mut built = builder::Builder::new();
    let mut col_ids = Vec::with_capacity(src.columns().len());

    for (idx, (_, col_def)) in src.columns().iter().enumerate() {
        let b = bounds.get(idx).copied()?;
        let new_col = column::Column::from_domain(b, col_def.integrality());
        col_ids.push(built.add_column(new_col).ok()?);
    }

    let remap_terms = |terms: &[(column::Id, i64)]| -> Option<Vec<(column::Id, i64)>> {
        terms
            .iter()
            .map(|&(c, coeff)| Some((*col_ids.get(c.slot())?, coeff)))
            .collect()
    };

    for (_, r_def) in src.rows().iter() {
        let terms = remap_terms(r_def.terms())?;
        built
            .add_row(row::Row::from_domain(
                terms,
                r_def.domain_range(),
                r_def.origin(),
            ))
            .ok()?;
    }
    for er in extra_rows {
        let terms = remap_terms(er.terms())?;
        built
            .add_row(row::Row::from_domain(terms, er.domain_range(), er.origin()))
            .ok()?;
    }

    if let Some((hamming_terms, offset)) = override_obj {
        let mapped = remap_terms(&hamming_terms)?;
        let oid = built.objective(mapped).ok()?;
        built
            .level(level::Level::new(
                oid,
                offset,
                Some(1),
                level::Rule::Exact,
                None,
                level::Position::Last,
            ))
            .ok()?;
    } else {
        let mut obj_ids = Vec::new();
        for obj in src.objectives().objectives() {
            let mapped = remap_terms(obj.terms())?;
            obj_ids.push(built.objective(mapped).ok()?);
        }
        for (_, lvl) in src.objectives().levels() {
            let oid = *obj_ids.get(lvl.objective().slot())?;
            built
                .level(level::Level::new(
                    oid,
                    lvl.offset(),
                    lvl.grid(),
                    lvl.rule(),
                    None,
                    lvl.position(),
                ))
                .ok()?;
        }
    }

    let built_prob = built.build();
    let _ = Ordering::Equal;
    built_prob.with_families(src.families().clone()).ok()
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};

    use crate::config;
    use crate::primal::submip;

    #[test]
    fn submip_runner_builds_and_runs_all_four_neighborhoods_inline_with_chunking() {
        let mut b = builder::Builder::new();
        let x0 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let x1 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let x2 = b.add_column(column::Column::binary().unwrap()).unwrap();
        let x3 = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            2,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b
            .objective(vec![(x0, 5), (x1, 1), (x2, 2), (x3, 4)])
            .unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let runner = submip::SubMipRunner::new();
        let cfg = config::EngineConfig::default();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());

        // RINS: LP agrees with incumbent on x0=0 and x3=0, frees x1, x2 -> finds optimum x1=1, x2=1.
        let rins_spec = submip::NeighborhoodSpec::new(
            &problem,
            level::Id::new(0),
            &[],
            submip::SubMipKind::Rins,
        )
        .with_references(Some(&[0.0, 0.5, 0.5, 0.0]), Some(&[0, 1, 0, 1]));
        let rins_out = runner.run_inline(&rins_spec, &cfg, 100_000, &mut clk, None);
        assert!(matches!(rins_out, submip::SubMipStepOutcome::Found { .. }));

        // RENS: builds valid restricted child problem.
        let rens_spec = submip::NeighborhoodSpec::new(
            &problem,
            level::Id::new(0),
            &[],
            submip::SubMipKind::Rens,
        )
        .with_references(Some(&[0.0, 0.5, 0.5, 0.0]), None);
        assert!(runner.build_neighborhood(&rens_spec).is_some());

        // LocalBranching with k=2 over 4 binaries.
        let lb_spec = submip::NeighborhoodSpec::new(
            &problem,
            level::Id::new(0),
            &[],
            submip::SubMipKind::LocalBranching,
        )
        .with_references(None, Some(&[1, 0, 0, 1]))
        .with_params(cfg.heur.submip.rins.floor_per_mille, 2, None);
        let lb_out = runner.run_inline(&lb_spec, &cfg, 100_000, &mut clk, None);
        assert!(matches!(lb_out, submip::SubMipStepOutcome::Found { .. }));

        // Proximity targeting objective <= 4 from [1, 0, 0, 1] (obj=9).
        let prox_spec = submip::NeighborhoodSpec::new(
            &problem,
            level::Id::new(0),
            &[],
            submip::SubMipKind::Proximity,
        )
        .with_references(None, Some(&[1, 0, 0, 1]))
        .with_params(cfg.heur.submip.rins.floor_per_mille, 2, Some(4));
        let prox_out = runner.run_inline(&prox_spec, &cfg, 100_000, &mut clk, None);
        assert!(matches!(prox_out, submip::SubMipStepOutcome::Found { .. }));

        // Fixing half the integer columns leaves a solvable residual child MIP.
        let fixed = vec![(x0, 0), (x1, 1)];
        let fix_spec = submip::NeighborhoodSpec::new(
            &problem,
            level::Id::new(0),
            &[],
            submip::SubMipKind::Fixing,
        )
        .with_fixed_assignments(Some(&fixed));
        let fix_out = runner.run_inline(&fix_spec, &cfg, 100_000, &mut clk, None);
        assert!(matches!(fix_out, submip::SubMipStepOutcome::Found { .. }));
    }
}
