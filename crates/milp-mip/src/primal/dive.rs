//! Five-strategy LP-guided diving ([`DivingDriver`]) and multi-pass post-root sprint
//! orchestration ([`RootSprint`]).
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.

use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{basis, node as lp_node, propagation, solver, structure};

use crate::config;
use crate::node::{self, branch, candidate};
use crate::primal::{self, jump, rounding};

const RAY_EPS: f64 = 1e-6;
const ROUND_PROP_BACKTRACKS: usize = 10;

/// The five LP-guided variable-selection and rounding-direction diving strategies.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiveStrategy {
    /// Dive on the integer variable closest to integrality.
    Fractional,
    /// Dive toward fewer structural locks (tie-broken by objective cost).
    Coefficient,
    /// Normalize fractionality by column degree `min_frac / (degree + 1)`.
    VectorLength,
    /// Ray linesearch from root LP point toward current iterate.
    Linesearch,
    /// Follow incumbent values when present, or cheapest pseudocost direction otherwise.
    Guided,
}

impl DiveStrategy {
    /// Total number of diving strategies.
    pub const COUNT: usize = 5;

    /// All five strategies in canonical rotation order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::Fractional,
        Self::Coefficient,
        Self::VectorLength,
        Self::Linesearch,
        Self::Guided,
    ];

    /// Dense zero-based index (`0..5`).
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fractional => 0,
            Self::Coefficient => 1,
            Self::VectorLength => 2,
            Self::Linesearch => 3,
            Self::Guided => 4,
        }
    }
}

/// Request bundle for [`DivingDriver::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct DiveRequest<'a> {
    /// Active working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Selected diving strategy.
    pub strategy: DiveStrategy,
    /// Active column bounds at dive start.
    pub bounds: &'a [domain::Bounds],
    /// Optional root LP primal values for `Linesearch`.
    pub root_point: Option<&'a [f64]>,
    /// Optional incumbent integer values for `Guided`.
    pub incumbent_values: Option<&'a [i64]>,
    /// Optional pseudocost table for `Guided`.
    pub pseudocosts: Option<&'a branch::PseudocostTable>,
    /// Diving configuration parameters.
    pub config: &'a config::DiveConfig,
    /// Optional integer LP cutoff.
    pub cutoff: Option<i64>,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> DiveRequest<'a> {
    /// Creates a [`DiveRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        strategy: DiveStrategy,
        bounds: &'a [domain::Bounds],
        config: &'a config::DiveConfig,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            strategy,
            bounds,
            root_point: None,
            incumbent_values: None,
            pseudocosts: None,
            config,
            cutoff: None,
            cancel: None,
        }
    }

    /// Attaches optional root LP values, incumbent values, and pseudocosts.
    #[must_use]
    pub const fn with_guidance(
        mut self,
        root_point: Option<&'a [f64]>,
        incumbent_values: Option<&'a [i64]>,
        pseudocosts: Option<&'a branch::PseudocostTable>,
    ) -> Self {
        self.root_point = root_point;
        self.incumbent_values = incumbent_values;
        self.pseudocosts = pseudocosts;
        self
    }

    /// Attaches an optional cutoff and cancellation token.
    #[must_use]
    pub const fn with_cutoff_and_cancel(
        mut self,
        cutoff: Option<i64>,
        cancel: Option<&'a AtomicBool>,
    ) -> Self {
        self.cutoff = cutoff;
        self.cancel = cancel;
        self
    }
}

/// Outcome of an LP-guided dive, root sprint, or feasibility pump invocation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiveOutcome {
    /// Produced an integral candidate ready for [`candidate::CandidateEvaluator`].
    Candidate(candidate::CandidatePoint),
    /// Exhausted frame or backtracks without finding a feasible integral assignment.
    NoPoint,
    /// Halted promptly on cooperative cancellation.
    Cancelled,
}

/// Five-strategy LP-guided diving driver with reversible backtracking and propagation tail
/// completion.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DivingDriver;

impl DivingDriver {
    /// Creates a [`DivingDriver`].
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes an LP-guided dive from `lp`'s current iterate, restoring `lp` via `mark` / `undo`
    /// and `parent_basis` before returning.
    pub fn run(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        parent_basis: Option<&basis::BasisSnapshot>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let lp_mark = lp.mark();
        if lp.iterate().is_none() {
            if let Some(snap) = parent_basis {
                let _ = lp.load_basis(snap);
            }
            let mut warm_req = lp_node::NodeSolveRequest::default();
            warm_req.pivot_limit =
                solver::PivotLimit::new(req.config.pass.pivots.get().saturating_mul(16).max(2_048));
            warm_req.cutoff = req.cutoff;
            warm_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;
            if !matches!(
                lp.solve_with_cancel(warm_req, frame.clock_mut(), req.cancel),
                Ok(lp_node::NodeOutcome::Optimal { .. })
            ) {
                let _ = lp.undo(lp_mark);
                if let Some(snap) = parent_basis {
                    let _ = lp.load_basis(snap);
                }
                return DiveOutcome::NoPoint;
            }
        }
        let outcome = self.run_inner(req, lp, frame);
        let _ = lp.undo(lp_mark);
        if let Some(snap) = parent_basis {
            let _ = lp.load_basis(snap);
        }

        outcome
    }

    fn run_inner(
        &self,
        req: &DiveRequest<'_>,
        lp: &mut lp_node::NodeLp,
        frame: &mut clock::ClockFrame<'_>,
    ) -> DiveOutcome {
        let mut active_boxes = primal::active_bounds_vec(req.problem, req.bounds);
        let costs = primal::level_costs(req.problem, req.active_level);
        let degrees = primal::column_degrees(req.problem);

        let no_inc_boost = req.incumbent_values.is_none() && req.config.lp_free.rapid.is_on();
        let max_backtracks = if no_inc_boost { 8_usize } else { 4_usize };
        let mut backtracks = 0_usize;
        let mut batch_cap = req
            .config
            .pass
            .cadence
            .batch
            .cap_for_columns(req.problem.columns().len());
        let mut prop =
            propagation::activity::ActivityPropagator::with_bounds(req.problem, &active_boxes);

        loop {
            if frame.is_expired() || primal::is_cancelled(req.cancel) {
                if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return if primal::is_cancelled(req.cancel) {
                    DiveOutcome::Cancelled
                } else {
                    DiveOutcome::NoPoint
                };
            }

            let Some(iter) = lp.iterate() else {
                return DiveOutcome::NoPoint;
            };
            let primals = iter.col_values();
            let picks = pick_dive_candidates(req, &active_boxes, &primals, &costs, &degrees);

            if picks.is_empty() {
                let int_vals: Vec<i64> = req
                    .problem
                    .columns()
                    .iter()
                    .map(|(id, col)| {
                        if col.integrality() == column::Integrality::Integer {
                            let v = primals.get(id.slot()).copied().unwrap_or(0.0);
                            let b = active_boxes
                                .get(id.slot())
                                .copied()
                                .unwrap_or(domain::Bounds::ZERO);
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0
                        }
                    })
                    .collect();
                return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                    point::Point::new(int_vals),
                ));
            }

            let mut step_advanced = false;
            loop {
                if frame.is_expired() || primal::is_cancelled(req.cancel) {
                    break;
                }
                let step_mark = lp.mark();
                let prop_mark = prop.mark();
                let saved_boxes = active_boxes.clone();
                let batch_size =
                    if req.incumbent_values.is_none() && picks.len() > 16 && batch_cap > 1 {
                        (picks.len() / 8).clamp(1, batch_cap)
                    } else {
                        1
                    };

                let mut tighten_ok = true;
                for &(col, dir, below) in picks.iter().take(batch_size) {
                    let (side, val) = match dir {
                        branch::BranchDirection::Down => (domain::Side::Upper, below),
                        branch::BranchDirection::Up => match below.checked_add(1) {
                            Some(v) => (domain::Side::Lower, v),
                            None => {
                                tighten_ok = false;
                                break;
                            }
                        },
                    };
                    if !tighten_box(&mut active_boxes, col, side, val)
                        || matches!(
                            lp.tighten(col, side, val),
                            Err(_) | Ok(solver::Tightened::Empty)
                        )
                        || prop.tighten(col, side, val)
                            == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                        break;
                    }
                }

                if tighten_ok {
                    if prop.propagate(4_096, frame.clock_mut())
                        == propagation::activity::PropagationVerdict::Empty
                    {
                        tighten_ok = false;
                    } else {
                        sync_prop_into_lp(req.problem, &prop, &mut active_boxes, lp);
                    }
                }

                if tighten_ok {
                    let mut lp_req = lp_node::NodeSolveRequest::default();
                    lp_req.pivot_limit =
                        solver::PivotLimit::new(req.config.pass.pivots.get().max(512));
                    lp_req.cutoff = req.cutoff;
                    lp_req.bound_policy = lp_node::BoundEvaluationPolicy::OnDemand;

                    match lp.solve_with_cancel(lp_req, frame.clock_mut(), req.cancel) {
                        Ok(lp_node::NodeOutcome::Optimal { .. }) => {
                            step_advanced = true;
                            break;
                        }
                        Ok(lp_node::NodeOutcome::Unsolved { .. }) => {
                            if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                                return DiveOutcome::Candidate(
                                    candidate::CandidatePoint::ReducedIntegral(pt),
                                );
                            }
                        }
                        _ => {}
                    }
                }

                // Dead end: undo and shrink batch first before spending alternate-side backtracks.
                let _ = lp.undo(step_mark);
                prop.undo(prop_mark);
                active_boxes = saved_boxes;
                if batch_size > 1 {
                    batch_cap = (batch_cap / 2).max(1);
                    continue;
                }
                break;
            }
            if step_advanced {
                continue;
            }
            if frame.is_expired() || primal::is_cancelled(req.cancel) {
                continue;
            }
            if backtracks >= max_backtracks {
                if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                    return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
                }
                return DiveOutcome::NoPoint;
            }
            backtracks = backtracks.saturating_add(1);

            if let Some(&(col, dir, below)) = picks.first() {
                let (alt_side, alt_val) = match dir {
                    branch::BranchDirection::Down => match below.checked_add(1) {
                        Some(v) => (domain::Side::Lower, v),
                        None => return DiveOutcome::NoPoint,
                    },
                    branch::BranchDirection::Up => (domain::Side::Upper, below),
                };
                if !tighten_box(&mut active_boxes, col, alt_side, alt_val)
                    || matches!(
                        lp.tighten(col, alt_side, alt_val),
                        Err(_) | Ok(solver::Tightened::Empty)
                    )
                    || prop.tighten(col, alt_side, alt_val)
                        == propagation::activity::PropagationVerdict::Empty
                {
                    return DiveOutcome::NoPoint;
                }
                let mut lp_req = lp_node::NodeSolveRequest::default();
                lp_req.pivot_limit = solver::PivotLimit::new(req.config.pass.pivots.get().max(512));
                lp_req.cutoff = req.cutoff;
                let alt_res = lp.solve_with_cancel(lp_req, frame.clock_mut(), req.cancel);
                if !matches!(alt_res, Ok(lp_node::NodeOutcome::Optimal { .. })) {
                    if let Some(pt) = tail_complete(req.problem, &active_boxes, lp, frame) {
                        return DiveOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                            pt,
                        ));
                    }
                    return DiveOutcome::NoPoint;
                }
            } else {
                return DiveOutcome::NoPoint;
            }
        }
    }
}

/// Individual pass executed inside [`RootSprint`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RootSprintPass {
    /// LP-free multi-start shift-and-propagate constructive pass.
    ShiftPropagate,
    /// LP-guided diving pass.
    Diving,
    /// LP-free feasibility jump walk pass.
    FeasibilityJump,
}

/// Request bundle for [`RootSprint::run`] and [`RootSprint::run_with_recorder`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RootSprintRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Solver configuration.
    pub config: &'a config::EngineConfig,
    /// Node LP raw work spent at sprint start.
    pub node_lp_raw: u64,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RootSprintRequest<'a> {
    /// Creates a [`RootSprintRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        config: &'a config::EngineConfig,
        node_lp_raw: u64,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            config,
            node_lp_raw,
            cancel: None,
        }
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// Root-sprint orchestrator cycling constructive, LP-guided diving, and jump passes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RootSprint;

impl RootSprint {
    /// Creates a [`RootSprint`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes up to 4 sprint cycles metered directly on `clock`.
    pub fn run(
        &self,
        req: &RootSprintRequest<'_>,
        lp: &mut lp_node::NodeLp,
        clock: &mut clock::WorkClock,
        rng: &mut clock::DeterministicRng,
    ) -> DiveOutcome {
        self.run_with_recorder(req, lp, clock, rng, |_, _, _| {})
    }

    /// Executes up to 4 sprint cycles metered on `clock`, invoking `on_pass(pass, spent, succeeded)`
    /// after each sub-pass so callers can update heuristic portfolio statistics without coupling
    /// [`crate::primal`] to [`crate::schedule`].
    pub fn run_with_recorder(
        &self,
        req: &RootSprintRequest<'_>,
        lp: &mut lp_node::NodeLp,
        clock: &mut clock::WorkClock,
        rng: &mut clock::DeterministicRng,
        mut on_pass: impl FnMut(RootSprintPass, u64, bool),
    ) -> DiveOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let cfg = req.config;
        let cancel = req.cancel;
        if cfg.dive.sprint.enabled.is_off() {
            return DiveOutcome::NoPoint;
        }
        let budget = cfg
            .dive
            .sprint
            .work_factor
            .saturating_mul(cfg.dive.sprint.base_work.max(req.node_lp_raw))
            .min(primal::ROOT_SPRINT_MAX_WORK);
        let stage_cap = (budget / 3).max(primal::ROOT_SPRINT_STAGE_MIN);
        let bounds = primal::active_bounds_vec(problem, &[]);
        let parent_basis = lp.save_basis(basis::WeightRetention::Keep);
        let relaxed = lp
            .iterate()
            .map_or_else(|| vec![0.0; problem.columns().len()], |it| it.col_values());

        let mut total_elapsed = 0_u64;
        for cycle in 0..4_u32 {
            if total_elapsed >= budget || primal::is_cancelled(cancel) {
                break;
            }
            let room = budget.saturating_sub(total_elapsed).min(stage_cap);
            let before_cycle = total_elapsed;

            if cycle == 0 && cfg.dive.lp_free.rapid.is_on() {
                let mut frame = clock.push_frame(room);
                let sreq = rounding::ShiftRequest::new(
                    problem,
                    structure_store,
                    active_level,
                    &bounds,
                    &relaxed,
                    cfg.dive.lp_free.rapid_starts,
                )
                .with_cancel(cancel);
                let out = rounding::ShiftPropagate::new().run(&sreq, &mut frame);
                let used = frame.finish();
                let res = match out {
                    primal::LpFreeOutcome::Candidate(c) => DiveOutcome::Candidate(c),
                    primal::LpFreeOutcome::Cancelled => DiveOutcome::Cancelled,
                    primal::LpFreeOutcome::NoPoint => DiveOutcome::NoPoint,
                };
                on_pass(
                    RootSprintPass::ShiftPropagate,
                    used,
                    matches!(res, DiveOutcome::Candidate(_)),
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let strategy = match cycle % 4 {
                0 => DiveStrategy::Coefficient,
                1 => DiveStrategy::Fractional,
                2 => DiveStrategy::VectorLength,
                _ => DiveStrategy::Guided,
            };
            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 {
                let mut frame = clock.push_frame(rem);
                let dreq = DiveRequest::new(
                    problem,
                    structure_store,
                    active_level,
                    strategy,
                    &bounds,
                    &cfg.dive,
                )
                .with_guidance(Some(&relaxed), None, None)
                .with_cutoff_and_cancel(None, cancel);
                let res = DivingDriver::new().run(&dreq, lp, Some(&parent_basis), &mut frame);
                let used = frame.finish();
                on_pass(
                    RootSprintPass::Diving,
                    used,
                    matches!(res, DiveOutcome::Candidate(_)),
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            let rem = budget.saturating_sub(total_elapsed).min(stage_cap);
            if rem > 0 && cfg.dive.lp_free.lp_jump.is_on() {
                let seed: Vec<i64> = bounds
                    .iter()
                    .enumerate()
                    .map(|(i, b)| {
                        let v = relaxed.get(i).copied().unwrap_or(0.0);
                        if v.is_finite() {
                            v.round().to_i64().unwrap_or(0).clamp(b.lower(), b.upper())
                        } else {
                            0_i64.clamp(b.lower(), b.upper())
                        }
                    })
                    .collect();
                let mut frame = clock.push_frame(rem);
                let jreq = jump::JumpRequest::new(
                    problem,
                    active_level,
                    &bounds,
                    &seed,
                    jump::JumpConfig::default(),
                )
                .with_cancel(cancel);
                let out = jump::FeasibilityJump::new().run(&jreq, rng, &mut frame);
                let used = frame.finish();
                let res = match out {
                    primal::LpFreeOutcome::Candidate(c) => DiveOutcome::Candidate(c),
                    primal::LpFreeOutcome::Cancelled => DiveOutcome::Cancelled,
                    primal::LpFreeOutcome::NoPoint => DiveOutcome::NoPoint,
                };
                on_pass(
                    RootSprintPass::FeasibilityJump,
                    used,
                    matches!(res, DiveOutcome::Candidate(_)),
                );
                total_elapsed = total_elapsed.saturating_add(used);
                if !matches!(res, DiveOutcome::NoPoint) {
                    return res;
                }
            }

            if total_elapsed == before_cycle {
                break;
            }
        }

        DiveOutcome::NoPoint
    }
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn pick_dive_candidates(
    req: &DiveRequest<'_>,
    boxes: &[domain::Bounds],
    primals: &[f64],
    costs: &[i64],
    degrees: &[u32],
) -> Vec<(column::Id, branch::BranchDirection, i64)> {
    let mut scored: Vec<(f64, u32, f64, column::Id, branch::BranchDirection, i64)> = Vec::new();
    for (col_id, col_def) in req.problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some(b) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if b.is_fixed() {
            continue;
        }
        let v = primals.get(col_id.slot()).copied().unwrap_or(0.0);
        if !v.is_finite() || (v - v.round()).abs() <= node::INTEGRALITY_EPS {
            continue;
        }
        let Some(cand) = branch::BranchCandidate::from_lp(col_id, b, v) else {
            continue;
        };
        let d_down = cand.dist_down;
        let d_up = cand.dist_up;
        let closer_dir = if d_down <= d_up {
            branch::BranchDirection::Down
        } else {
            branch::BranchDirection::Up
        };
        let min_frac = d_down.min(d_up);

        let (dir, primary, sec_u32, tert) = match req.strategy {
            DiveStrategy::Fractional => (closer_dir, normalize_zero(min_frac), 0, 0.0),
            DiveStrategy::Coefficient => {
                let lc = req.structure.locks.counts(col_id, req.active_level, None);
                let cost = costs
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(0)
                    .to_f64()
                    .unwrap_or(0.0);
                let dir = if lc.down < lc.up {
                    branch::BranchDirection::Down
                } else if lc.up < lc.down {
                    branch::BranchDirection::Up
                } else if cost > 0.0 {
                    branch::BranchDirection::Down
                } else if cost < 0.0 {
                    branch::BranchDirection::Up
                } else {
                    closer_dir
                };
                let locks_used = match dir {
                    branch::BranchDirection::Down => lc.down,
                    branch::BranchDirection::Up => lc.up,
                };
                let worse = match dir {
                    branch::BranchDirection::Down => -cost * d_down,
                    branch::BranchDirection::Up => cost * d_up,
                };
                (
                    dir,
                    normalize_zero(worse),
                    locks_used,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::VectorLength => {
                let deg = f64::from(degrees.get(col_id.slot()).copied().unwrap_or(0));
                let score = min_frac / (deg + 1.0);
                (
                    closer_dir,
                    normalize_zero(score),
                    0,
                    normalize_zero(min_frac),
                )
            }
            DiveStrategy::Linesearch => {
                if let Some(root_p) = req.root_point
                    && let Some(&r_val) = root_p.get(col_id.slot())
                {
                    let diff = v - r_val;
                    if diff.abs() > RAY_EPS {
                        if diff > 0.0 {
                            (
                                branch::BranchDirection::Up,
                                normalize_zero(d_up / diff),
                                0,
                                0.0,
                            )
                        } else {
                            (
                                branch::BranchDirection::Down,
                                normalize_zero(d_down / (-diff)),
                                0,
                                0.0,
                            )
                        }
                    } else {
                        continue;
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
            DiveStrategy::Guided => {
                if let Some(inc) = req.incumbent_values
                    && let Some(&target) = inc.get(col_id.slot())
                {
                    let dir = if target <= cand.below {
                        branch::BranchDirection::Down
                    } else {
                        branch::BranchDirection::Up
                    };
                    let gap = (v - target.to_f64().unwrap_or(0.0)).abs();
                    let dist = match dir {
                        branch::BranchDirection::Down => d_down,
                        branch::BranchDirection::Up => d_up,
                    };
                    (dir, normalize_zero(gap), 0, normalize_zero(dist))
                } else if let Some(pc) = req.pseudocosts {
                    let ed = pc.estimate(col_id, branch::BranchDirection::Down, d_down);
                    let eu = pc.estimate(col_id, branch::BranchDirection::Up, d_up);
                    if ed <= eu {
                        (
                            branch::BranchDirection::Down,
                            normalize_zero(ed),
                            0,
                            normalize_zero(min_frac),
                        )
                    } else {
                        (
                            branch::BranchDirection::Up,
                            normalize_zero(eu),
                            0,
                            normalize_zero(min_frac),
                        )
                    }
                } else {
                    (closer_dir, normalize_zero(min_frac), 0, 0.0)
                }
            }
        };

        scored.push((primary, sec_u32, tert, col_id, dir, cand.below));
    }

    if scored.is_empty() && req.strategy != DiveStrategy::Fractional {
        let fallback_req = DiveRequest {
            strategy: DiveStrategy::Fractional,
            ..*req
        };
        return pick_dive_candidates(&fallback_req, boxes, primals, costs, degrees);
    }

    scored.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.0.total_cmp(&b.0))
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    scored
        .into_iter()
        .map(|(_, _, _, col, dir, below)| (col, dir, below))
        .collect()
}

fn tighten_box(
    boxes: &mut [domain::Bounds],
    col: column::Id,
    side: domain::Side,
    value: i64,
) -> bool {
    let Some(cur) = boxes.get_mut(col.slot()) else {
        return false;
    };
    let (lo, hi) = match side {
        domain::Side::Lower => (cur.lower().max(value), cur.upper()),
        domain::Side::Upper => (cur.lower(), cur.upper().min(value)),
    };
    if lo > hi {
        return false;
    }
    if let Ok(next) = domain::Bounds::new(lo, hi) {
        *cur = next;
        true
    } else {
        false
    }
}

fn sync_prop_into_lp(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    boxes: &mut [domain::Bounds],
    lp: &mut lp_node::NodeLp,
) {
    for (col_id, _) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            continue;
        };
        let Some(cur) = boxes.get(col_id.slot()).copied() else {
            continue;
        };
        if let domain::Endpoint::Finite(lo) = lo_ep
            && lo > cur.lower()
            && tighten_box(boxes, col_id, domain::Side::Lower, lo)
        {
            let _ = lp.tighten(col_id, domain::Side::Lower, lo);
        }
        if let domain::Endpoint::Finite(hi) = hi_ep
            && hi < cur.upper()
            && tighten_box(boxes, col_id, domain::Side::Upper, hi)
        {
            let _ = lp.tighten(col_id, domain::Side::Upper, hi);
        }
    }
}

fn tail_complete(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp: &lp_node::NodeLp,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<point::Point> {
    let lp_vals = lp.iterate().map(|it| it.col_values()).unwrap_or_default();
    let vals = round_with_propagation(problem, boxes, &lp_vals, frame);
    if primal::count_pure_int_violations(problem, &vals) == 0 {
        Some(point::Point::new(vals))
    } else {
        None
    }
}

fn round_with_propagation(
    problem: &problem::MipProblem,
    boxes: &[domain::Bounds],
    lp_vals: &[f64],
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<i64> {
    let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, boxes);
    let mut order: Vec<(bool, f64, column::Id)> = problem
        .columns()
        .iter()
        .filter(|(_, c)| c.integrality() == column::Integrality::Integer)
        .map(|(id, _)| {
            let b = boxes
                .get(id.slot())
                .copied()
                .unwrap_or(domain::Bounds::ZERO);
            let is_bin = b.lower() >= 0 && b.upper() <= 1;
            let v = lp_vals.get(id.slot()).copied().unwrap_or(0.0);
            let frac = if v.is_finite() {
                (v - v.round()).abs()
            } else {
                0.5
            };
            (!is_bin, frac, id)
        })
        .collect();
    order.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut chosen_vals: Vec<i64> = boxes.iter().map(|b| b.lower()).collect();
    let mut backtracks = 0_usize;

    for (_, _, col) in order {
        let Some((lo_ep, hi_ep)) = prop.bounds(col) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        let v = lp_vals.get(col.slot()).copied().unwrap_or(0.0);
        let nearest = if v.is_finite() {
            v.round().to_i64().unwrap_or(0).clamp(lo, hi)
        } else {
            0_i64.clamp(lo, hi)
        };
        if lo == hi || frame.is_expired() {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
            continue;
        }

        let mark = prop.mark();
        let ok = prop.tighten(col, domain::Side::Lower, nearest)
            != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col, domain::Side::Upper, nearest)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(2_048, frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if ok {
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        } else {
            prop.undo(mark);
            if backtracks < ROUND_PROP_BACKTRACKS {
                backtracks = backtracks.saturating_add(1);
                let alt = if nearest < hi {
                    nearest + 1
                } else {
                    nearest - 1
                }
                .clamp(lo, hi);
                let mark2 = prop.mark();
                let ok2 = prop.tighten(col, domain::Side::Lower, alt)
                    != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col, domain::Side::Upper, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(2_048, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if ok2 {
                    if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                        *slot = alt;
                    }
                    continue;
                }
                prop.undo(mark2);
            }
            if let Some(slot) = chosen_vals.get_mut(col.slot()) {
                *slot = nearest;
            }
        }
    }

    chosen_vals
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::{basis, node as lp_node, solver, structure};

    use crate::config;
    use crate::primal::dive;

    #[test]
    fn diving_driver_and_root_sprint_find_candidates() {
        let mut b = builder::Builder::new();
        let x = b.add_column(column::Column::binary().unwrap()).unwrap();
        let y = b.add_column(column::Column::binary().unwrap()).unwrap();
        b.add_row(row::Row::at_least(
            vec![(x, 1), (y, 1)],
            1,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let obj = b.objective(vec![(x, 2), (y, 3)]).unwrap();
        b.level(level::Level::new(
            obj,
            0,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = Arc::new(b.build());

        let mut nlp =
            lp_node::NodeLp::new(Arc::clone(&problem), solver::LpOptions::default()).unwrap();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let _ = nlp
            .solve_with_cancel(lp_node::NodeSolveRequest::default(), &mut clk, None)
            .unwrap();
        let parent_basis = nlp.save_basis(basis::WeightRetention::Keep);
        let store = structure::Structure::new();
        let cfg = config::EngineConfig::default();

        let mut frame = clk.push_frame(50_000);
        let dreq = dive::DiveRequest::new(
            &problem,
            &store,
            level::Id::new(0),
            dive::DiveStrategy::Coefficient,
            &[],
            &cfg.dive,
        );
        let d_out = dive::DivingDriver::new().run(&dreq, &mut nlp, Some(&parent_basis), &mut frame);
        assert!(matches!(d_out, dive::DiveOutcome::Candidate(_)));
        let _ = frame.finish();

        let mut rng = clock::DeterministicRng::new(1, 0, 0, clock::WorkerId::MAIN);
        let sreq = dive::RootSprintRequest::new(&problem, &store, level::Id::new(0), &cfg, 0);
        let s_out = dive::RootSprint::new().run(&sreq, &mut nlp, &mut clk, &mut rng);
        assert!(matches!(s_out, dive::DiveOutcome::Candidate(_)));
    }
}
