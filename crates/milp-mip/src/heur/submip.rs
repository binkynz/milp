//! Chunked single-worker inline LNS sub-MIP runner supporting `Rins`, `Rens`,
//! `LocalBranching`, and `Proximity`.
//!
//! **Execution invariant:** [`SubMipRunner`] and [`SubMipSession`] execute strictly inline on a
//! single local [`crate::search::state::WorkerState`] (`ExecutionMode::Inline`), never spawning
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

use milp_core::model::{builder, column, level, problem, row};
use milp_core::space::{node as space_node, point};
use milp_core::{clock, domain};
use milp_exact::number;
use milp_lp::structure;
use milp_presolve::postsolve;

use crate::config;
use crate::config::types;
use crate::search::{self, branch, conflict, node_store, state};

const AGREE_EPS: f64 = 1e-6;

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
    /// Neighborhood kind (`Rins`, `Rens`, `LocalBranching`, or `Proximity`).
    pub kind: SubMipKind,
    /// Reference LP relaxation primal values (`Rins` / `Rens`).
    pub relaxed: Option<&'a [f64]>,
    /// Reference incumbent integer values (`Rins`, `LocalBranching`, `Proximity`).
    pub incumbent: Option<&'a [i64]>,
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

/// Resumable single-worker inline sub-MIP execution session (`Send`, zero pool recursion).
#[non_exhaustive]
pub struct SubMipSession {
    kind: SubMipKind,
    ctx: Arc<state::LevelContext>,
    worker: state::WorkerState,
    node_store: node_store::NodeStore,
    pseudocosts: branch::PseudocostTable,
    clauses: conflict::ConflictClauseStore,
    config: config::EngineConfig,
    best_point: Option<point::Point>,
    best_obj: Option<number::Rational>,
    total_spent_raw: u64,
    total_budget_raw: u64,
    chunk_work_raw: u64,
    stop_on_first: bool,
}

impl SubMipSession {
    /// Returns the neighborhood family executed by this session.
    #[must_use]
    pub const fn kind(&self) -> SubMipKind {
        self.kind
    }

    /// Returns cumulative deterministic work spent across all chunks of this sub-MIP session.
    #[must_use]
    pub const fn total_spent_raw(&self) -> u64 {
        self.total_spent_raw
    }

    /// Executes at most one deterministic work chunk (`chunk_work_raw`) inline on this session's
    /// single [`state::WorkerState`], returning [`SubMipStepOutcome`].
    pub fn step(
        &mut self,
        parent_clock: &mut clock::WorkClock,
        cancel: Option<&AtomicBool>,
    ) -> SubMipStepOutcome {
        if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
            return SubMipStepOutcome::Cancelled { spent_raw: 0 };
        }
        if self.total_spent_raw >= self.total_budget_raw {
            return match self.best_point.clone() {
                Some(pt) => SubMipStepOutcome::Found {
                    point: pt,
                    spent_raw: 0,
                },
                None => SubMipStepOutcome::Exhausted { spent_raw: 0 },
            };
        }

        let remaining = self.total_budget_raw.saturating_sub(self.total_spent_raw);
        let slice_cap = self.chunk_work_raw.min(remaining).max(1);
        let before = self.worker.clock.spent_raw();
        let kernel = search::SearchKernel::new();

        loop {
            if cancel.is_some_and(|c| c.load(AtomicOrdering::Acquire)) {
                let delta = self.worker.clock.spent_raw().saturating_sub(before);
                self.total_spent_raw = self.total_spent_raw.saturating_add(delta);
                parent_clock.record(clock::CounterFamily::Polish, delta);
                return SubMipStepOutcome::Cancelled { spent_raw: delta };
            }

            let elapsed_slice = self.worker.clock.spent_raw().saturating_sub(before);
            if elapsed_slice >= slice_cap {
                self.total_spent_raw = self.total_spent_raw.saturating_add(elapsed_slice);
                parent_clock.record(clock::CounterFamily::Polish, elapsed_slice);
                return SubMipStepOutcome::Yielded {
                    spent_raw: elapsed_slice,
                };
            }

            let Some(node) = self.node_store.pop_next(&self.config.memory) else {
                let delta = self.worker.clock.spent_raw().saturating_sub(before);
                self.total_spent_raw = self.total_spent_raw.saturating_add(delta);
                parent_clock.record(clock::CounterFamily::Polish, delta);
                return match self.best_point.clone() {
                    Some(pt) => SubMipStepOutcome::Found {
                        point: pt,
                        spent_raw: delta,
                    },
                    None => SubMipStepOutcome::Infeasible { spent_raw: delta },
                };
            };

            let inc_ref = self.best_obj.clone();
            let dispatch =
                search::NodeDispatch::new(&self.ctx, &node, inc_ref.as_ref(), &self.config, cancel);
            let outcome = kernel.process_node(
                dispatch,
                &mut self.worker,
                &mut self.pseudocosts,
                &mut self.clauses,
            );

            match outcome {
                Ok(search::NodeProcessOutcome::Fathomed { incumbent, .. }) => {
                    self.node_store.complete_active(node.id);
                    if let Some(inc) = incumbent {
                        let pts: Vec<i64> = inc
                            .candidate
                            .values
                            .iter()
                            .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()).unwrap_or(0))
                            .collect();
                        let pt = point::Point::new(pts);
                        let better = self
                            .best_obj
                            .as_ref()
                            .is_none_or(|cur| inc.candidate.active_value < *cur);
                        if better {
                            self.best_obj = Some(inc.candidate.active_value);
                            self.best_point = Some(pt.clone());
                            if self.stop_on_first {
                                let delta = self.worker.clock.spent_raw().saturating_sub(before);
                                self.total_spent_raw = self.total_spent_raw.saturating_add(delta);
                                parent_clock.record(clock::CounterFamily::Polish, delta);
                                return SubMipStepOutcome::Found {
                                    point: pt,
                                    spent_raw: delta,
                                };
                            }
                        }
                    }
                }
                Ok(search::NodeProcessOutcome::Branched {
                    children,
                    incumbent,
                    ..
                }) => {
                    self.node_store.complete_active(node.id);
                    if let Some(inc) = incumbent {
                        let pts: Vec<i64> = inc
                            .candidate
                            .values
                            .iter()
                            .map(|r| r.as_i128().and_then(|v| i64::try_from(v).ok()).unwrap_or(0))
                            .collect();
                        self.best_obj = Some(inc.candidate.active_value);
                        self.best_point = Some(point::Point::new(pts));
                    }
                    for child in children {
                        self.node_store.push_frontier(child, &self.config.memory);
                    }
                }
                Ok(search::NodeProcessOutcome::Paused(_)) | Err(_) => {
                    self.node_store.return_active(node.id, &self.config.memory);
                    let delta = self.worker.clock.spent_raw().saturating_sub(before);
                    self.total_spent_raw = self.total_spent_raw.saturating_add(delta);
                    parent_clock.record(clock::CounterFamily::Polish, delta);
                    return SubMipStepOutcome::Cancelled { spent_raw: delta };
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
        let base_boxes = active_bounds_vec(spec.problem, spec.bounds);
        match spec.kind {
            SubMipKind::Rins => build_rins(spec, &base_boxes),
            SubMipKind::Rens => build_rens(spec, &base_boxes),
            SubMipKind::LocalBranching => build_local_branching(spec, &base_boxes),
            SubMipKind::Proximity => build_proximity(spec, &base_boxes),
        }
    }

    /// Opens a chunked inline [`SubMipSession`] for `spec` bounded by `total_budget_raw` and
    /// `cfg.heur.submip_chunk_work`.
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
        let child_problem = Arc::new(self.build_neighborhood(spec)?);
        let child_level = match spec.kind {
            SubMipKind::Proximity => level::Id::new(0),
            _ => spec.active_level,
        };
        let mut child_cfg = config::EngineConfig::without_heuristics()
            .with_seed(cfg.seed ^ 0x517C_C1B7_2722_0A95)
            .with_execution(types::ExecutionMode::Inline);
        child_cfg.work.epoch_slice = cfg.work.epoch_slice;

        let ctx = Arc::new(state::LevelContext::new(
            Arc::clone(&child_problem),
            Arc::clone(&child_problem),
            Arc::new(postsolve::Postsolve::identity()),
            &structure::Structure::new(),
            child_level,
            Vec::new(),
        ));
        let worker = state::WorkerState::new(&ctx, clock::WorkerId::MAIN, 0, &child_cfg).ok()?;
        let mut store = node_store::NodeStore::new();
        let root = node_store::NodeRecord::new(
            node_store::NodeId::ROOT,
            number::Rational::from(-(1_i128 << 60)),
            -1e12,
            0,
            0,
            space_node::Lineage::default(),
            Vec::new(),
        );
        store.push_frontier(root, &child_cfg.memory);

        Some(SubMipSession {
            kind: spec.kind,
            ctx,
            worker,
            node_store: store,
            pseudocosts: branch::PseudocostTable::new(child_problem.columns().len()),
            clauses: conflict::ConflictClauseStore::default(),
            config: child_cfg,
            best_point: None,
            best_obj: None,
            total_spent_raw: 0,
            total_budget_raw: total_budget_raw.max(1),
            chunk_work_raw: cfg.heur.submip_chunk_work.max(1_024),
            stop_on_first: spec.kind == SubMipKind::Proximity,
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
        let Some(mut session) = self.start_session(spec, cfg, total_budget_raw) else {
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

fn active_bounds_vec(
    problem: &problem::MipProblem,
    bounds: &[domain::Bounds],
) -> Vec<domain::Bounds> {
    if bounds.len() == problem.columns().len() {
        return bounds.to_vec();
    }
    problem
        .columns()
        .iter()
        .map(|(_, col)| {
            let lo = match col.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            domain::Bounds::steered(lo, hi).unwrap_or(domain::Bounds::ZERO)
        })
        .collect()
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
        let diff = (lv - (iv as f64)).abs();
        if diff <= AGREE_EPS {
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
    let lp = spec.relaxed?;
    let mut updated = base_boxes.to_vec();
    let mut fixed_count = 0_usize;
    let mut tightened_count = 0_usize;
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
        if !lv.is_finite() {
            continue;
        }
        let rounded = lv.round();
        let diff = (lv - rounded).abs();
        if diff <= AGREE_EPS && rounded.abs() < 9.0e15 {
            let rv = (rounded as i64).clamp(b.lower(), b.upper());
            if let Ok(fb) = domain::Bounds::fixed(rv)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = fb;
                fixed_count = fixed_count.saturating_add(1);
            }
        } else if lv.floor().abs() < 9.0e15 && lv.ceil().abs() < 9.0e15 {
            let lo = (lv.floor() as i64).clamp(b.lower(), b.upper());
            let hi = (lv.ceil() as i64).clamp(lo, b.upper());
            if (lo > b.lower() || hi < b.upper())
                && let Ok(nb) = domain::Bounds::new(lo, hi)
                && let Some(slot) = updated.get_mut(col_id.slot())
            {
                *slot = nb;
                tightened_count = tightened_count.saturating_add(1);
            }
            let target_v = (rounded as i64).clamp(lo, hi);
            soft_pool.push((diff, col_id, target_v));
        }
    }

    if total_ints <= 1 {
        return None;
    }
    let required = (total_ints
        .saturating_mul(usize::try_from(spec.floor_per_mille.get()).unwrap_or(0)))
    .div_ceil(1_000)
    .min(total_ints.saturating_sub(1));
    if fixed_count < required {
        soft_pool.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, col_id, val) in soft_pool {
            if fixed_count >= required {
                break;
            }
            if let Ok(fb) = domain::Bounds::fixed(val)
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
    use crate::heur::submip;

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
        .with_params(cfg.heur.rins_floor_per_mille, 2, None);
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
        .with_params(cfg.heur.rins_floor_per_mille, 2, Some(4));
        let prox_out = runner.run_inline(&prox_spec, &cfg, 100_000, &mut clk, None);
        assert!(matches!(prox_out, submip::SubMipStepOutcome::Found { .. }));
    }
}
