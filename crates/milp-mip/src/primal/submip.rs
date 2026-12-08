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
use milp_core::space::point;
use milp_exact::number;

use crate::config;
use crate::node::{self, conflict, pseudocost, spawn, state, store, worker};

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
                    topology: node::ExecutionTopology::SingleWorker,
                    nodes_processed: 0,
                },
                limits: node::NodeRunLimits {
                    slice_mode: node::SliceMode::Whole,
                    tree_cuts: node::TreeCutsMode::Off,
                    effective_cut_families: 0,
                    single_work_remaining: Some(
                        self.budget
                            .total_budget_raw
                            .saturating_sub(self.budget.total_spent_raw)
                            .max(1),
                    ),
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
                        spawn::InlineBranchInput {
                            spec: s,
                            node: n,
                            frac: f,
                            pseudocosts: t.pseudocosts,
                            budget,
                            ordered: None,
                            cancel: t.cancel,
                        },
                        w,
                    );
                    Ok(node::FractionalResolution::Branched {
                        children,
                        incumbent: None,
                        emitted_cuts: Vec::new(),
                    })
                },
            );
            let epoch_out = self.state.worker.flush_epoch_output();
            if !epoch_out.learning.pseudocosts.is_empty() {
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
                    | node::NodeStepKind::Narrowed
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
