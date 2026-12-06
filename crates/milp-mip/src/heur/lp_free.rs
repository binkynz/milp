//! LP-free primal heuristics: lock-aware [`Rounding`], multi-start [`ShiftPropagate`],
//! weighted-violation [`FeasibilityJump`] / [`CutoffJump`], and [`Breakout`] repair.
//!
//! All passes operate purely over integer `i128` activities, [`milp_lp::propagation::activity::ActivityPropagator`],
//! and [`milp_lp::structure::Structure`] without solving LP relaxations inside their loops. Every
//! pass inspects only spent work via [`milp_core::clock::ClockFrame`], honors cooperative
//! [`std::sync::atomic::AtomicBool`] cancellation, and breaks ties by canonical column index.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.
//! - Bo Luteberget, Giorgio Sartor (2023). Feasibility jump: An LP-free Lagrangian MIP heuristic.
//!   Mathematical Programming Computation 15(2):365-388.

use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use milp_core::model::{column, level, problem, row};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::propagation;
use milp_lp::structure;

use crate::candidate;
use crate::config::types;

const JUMP_LARGEST_VIOL: i128 = 1_i128 << 96;
const JUMP_DEFAULT_WEIGHT_CAP: u64 = 1_u64 << 20;
const SHIFT_MAX_BACKTRACKS: usize = 16;
const BREAKOUT_MAX_IDLE: u32 = 16;

/// Result emitted by an LP-free primal heuristic.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LpFreeOutcome {
    /// Produced a pure-integer-feasible point ready for [`candidate::CandidateEvaluator`].
    Candidate(candidate::CandidatePoint),
    /// Stopped early because cooperative cancellation was signaled.
    Cancelled,
    /// Exhausted work frame or local minimum without a valid candidate.
    NoPoint,
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|flag| flag.load(AtomicOrdering::Acquire))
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

fn level_costs(problem: &problem::MipProblem, active_level: level::Id) -> Vec<i64> {
    let mut costs = vec![0_i64; problem.columns().len()];
    if let Some(lvl) = problem.objectives().level(active_level)
        && let Some(obj) = problem.objectives().objective(lvl.objective())
    {
        for &(col, coeff) in obj.terms() {
            if let Some(slot) = costs.get_mut(col.slot()) {
                *slot = coeff;
            }
        }
    }

    costs
}

fn round_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    let rounded = val.round();
    if rounded <= (lo as f64) {
        lo
    } else if rounded >= (hi as f64) {
        hi
    } else {
        (rounded as i64).clamp(lo, hi)
    }
}

/// Request parameters for [`Rounding::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct RoundingRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Level-filtered structural store.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// LP relaxation primal values.
    pub relaxed: &'a [f64],
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> RoundingRequest<'a> {
    /// Creates a [`RoundingRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        relaxed: &'a [f64],
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            bounds,
            relaxed,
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

/// Lock-aware and lazy-capability-aware LP relaxation rounding heuristic.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rounding;

impl Rounding {
    /// Creates a [`Rounding`] heuristic driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Rounds fractional integer columns of `req.relaxed` using structural locks (and honoring
    /// [`candidate::CandidateEvaluator::combined_lazy_locks`]) with [`propagation::activity::ActivityPropagator`].
    pub fn run(
        &self,
        req: &RoundingRequest<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> LpFreeOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let relaxed = req.relaxed;
        let cancel = req.cancel;
        let base_boxes = active_bounds_vec(problem, bounds);
        let costs = level_costs(problem, active_level);
        let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, &base_boxes);

        let mut int_cols: Vec<(f64, column::Id)> = Vec::new();
        for (col_id, col_def) in problem.columns().iter() {
            if col_def.integrality() != column::Integrality::Integer {
                continue;
            }
            let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                continue;
            };
            if b.is_fixed() {
                continue;
            }
            let lp_val = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            let frac = if lp_val.is_finite() {
                (lp_val - lp_val.round()).abs()
            } else {
                0.5
            };
            int_cols.push((frac, col_id));
        }

        int_cols.sort_by(|(fa, ca), (fb, cb)| fa.total_cmp(fb).then_with(|| ca.cmp(cb)));

        for (_, col_id) in int_cols {
            if frame.is_expired() || is_cancelled(cancel) {
                return if is_cancelled(cancel) {
                    LpFreeOutcome::Cancelled
                } else {
                    LpFreeOutcome::NoPoint
                };
            }
            let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
                continue;
            };
            let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
            let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
            if lo == hi {
                continue;
            }
            let lp_val = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            let floor_val = if lp_val.is_finite() {
                (lp_val.floor() as i64).clamp(lo, hi)
            } else {
                0_i64.clamp(lo, hi)
            };
            let ceil_val = if lp_val.is_finite() {
                (lp_val.ceil() as i64).clamp(lo, hi)
            } else {
                floor_val
            };

            let target = if floor_val == ceil_val {
                floor_val
            } else {
                let locks = structure_store.locks.counts(col_id, active_level, None);
                let lazy_locks =
                    candidate::CandidateEvaluator::combined_lazy_locks(problem, col_id);
                let (down_l, up_l) = match lazy_locks {
                    Some(ll) => (
                        locks.down.saturating_add(ll.down()),
                        locks.up.saturating_add(ll.up()),
                    ),
                    None => (locks.down, locks.up),
                };
                if down_l < up_l {
                    floor_val
                } else if up_l < down_l {
                    ceil_val
                } else {
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost > 0 {
                        floor_val
                    } else if cost < 0 {
                        ceil_val
                    } else {
                        round_f64_clamped(lp_val, lo, hi)
                    }
                }
            };

            let mark = prop.mark();
            let mut chosen = target;
            if prop.tighten(col_id, domain::Side::Lower, chosen)
                == propagation::activity::PropagationVerdict::Empty
                || prop.tighten(col_id, domain::Side::Upper, chosen)
                    == propagation::activity::PropagationVerdict::Empty
                || prop.propagate(4_096, frame.clock_mut())
                    == propagation::activity::PropagationVerdict::Empty
            {
                prop.undo(mark);
                let alt = if chosen == floor_val {
                    ceil_val
                } else {
                    floor_val
                };
                if alt == chosen {
                    return LpFreeOutcome::NoPoint;
                }
                chosen = alt;
                if prop.tighten(col_id, domain::Side::Lower, chosen)
                    == propagation::activity::PropagationVerdict::Empty
                    || prop.tighten(col_id, domain::Side::Upper, chosen)
                        == propagation::activity::PropagationVerdict::Empty
                    || prop.propagate(4_096, frame.clock_mut())
                        == propagation::activity::PropagationVerdict::Empty
                {
                    return LpFreeOutcome::NoPoint;
                }
            }
            frame.record(clock::CounterFamily::Polish, 1);
        }

        build_integral_outcome(problem, &prop)
    }
}

/// Multi-start shift-and-propagate constructive heuristic (`Standard` 4-start and `Extended`
/// 6-start plans with bounded backtracking and single-row repair shifts).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShiftPropagate;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftStartKind {
    LpNearest,
    Lock,
    LpFloor,
    Zero,
    LpConfidence,
    LpCeil,
}

impl ShiftStartKind {
    const fn is_protected(self) -> bool {
        matches!(self, Self::Lock | Self::LpFloor | Self::LpConfidence)
    }
}

impl ShiftPropagate {
    /// Creates a [`ShiftPropagate`] heuristic driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Executes `ShiftPropagate` from a [`ShiftRequest`] bounded by `frame`.
    pub fn run(&self, req: &ShiftRequest<'_>, frame: &mut clock::ClockFrame<'_>) -> LpFreeOutcome {
        let base_boxes = active_bounds_vec(req.problem, req.bounds);
        let costs = level_costs(req.problem, req.active_level);

        let plan: &[(ShiftStartKind, u32, usize)] = match req.start_set {
            types::RapidStartSet::Standard => &[
                (ShiftStartKind::LpNearest, 400, 0),
                (ShiftStartKind::Zero, 600, 4),
                (ShiftStartKind::LpConfidence, 400, 4),
                (ShiftStartKind::LpCeil, 1_000, 0),
            ],
            types::RapidStartSet::Extended => &[
                (ShiftStartKind::LpNearest, 250, 0),
                (ShiftStartKind::Lock, 250, 2),
                (ShiftStartKind::LpFloor, 250, 2),
                (ShiftStartKind::Zero, 250, 4),
                (ShiftStartKind::LpConfidence, 250, 4),
                (ShiftStartKind::LpCeil, 1_000, 0),
            ],
        };
        let slack_mult = match req.start_set {
            types::RapidStartSet::Standard => 2_usize,
            types::RapidStartSet::Extended => 4_usize,
        };
        let mut best_viols: Option<usize> = None;

        for &(kind, _, max_stack) in plan {
            if frame.is_expired() || is_cancelled(req.cancel) {
                break;
            }
            let init_vals = build_shift_start(
                req.problem,
                req.structure,
                req.active_level,
                &base_boxes,
                &costs,
                req.relaxed,
                kind,
            );
            let init_viols = count_violated_rows(req.problem, &init_vals);
            if let Some(best) = best_viols
                && best > 0
                && !kind.is_protected()
                && init_viols > best.saturating_mul(slack_mult)
            {
                continue;
            }
            best_viols = Some(best_viols.map_or(init_viols, |b| b.min(init_viols)));

            if let Some(pt) = self.run_single_start(
                req,
                &base_boxes,
                &costs,
                init_vals,
                (kind == ShiftStartKind::LpConfidence, max_stack),
                frame,
            ) {
                return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt));
            }
        }

        if is_cancelled(req.cancel) {
            LpFreeOutcome::Cancelled
        } else {
            LpFreeOutcome::NoPoint
        }
    }

    fn run_single_start(
        &self,
        req: &ShiftRequest<'_>,
        base_boxes: &[domain::Bounds],
        costs: &[i64],
        mut work_vals: Vec<i64>,
        (confidence_order, max_stack): (bool, usize),
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<point::Point> {
        let problem = req.problem;
        let relaxed = req.relaxed;
        let cancel = req.cancel;
        let mut prop = propagation::activity::ActivityPropagator::with_bounds(problem, base_boxes);
        struct StackFrame {
            col: column::Id,
            mark: propagation::activity::ActivityMark,
            prev_vals: Vec<i64>,
            remaining: Vec<i64>,
        }
        let mut stack: Vec<StackFrame> = Vec::new();
        let mut backtracks = 0_usize;

        loop {
            if frame.is_expired() || is_cancelled(cancel) {
                return None;
            }

            let chosen =
                select_shift_column(problem, &prop, &work_vals, relaxed, confidence_order, frame);
            let Some(col) = chosen else {
                if let LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(pt)) =
                    build_integral_outcome(problem, &prop)
                {
                    return Some(pt);
                }
                return None;
            };

            let (lo_ep, hi_ep) = prop.bounds(col)?;
            let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
            let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
            let cur = work_vals
                .get(col.slot())
                .copied()
                .unwrap_or(lo)
                .clamp(lo, hi);
            let lp_val = relaxed.get(col.slot()).copied().unwrap_or(cur as f64);

            let mut candidates = Vec::with_capacity(5);
            candidates.push(cur);
            if lp_val.is_finite() {
                candidates.push((lp_val.floor() as i64).clamp(lo, hi));
                candidates.push((lp_val.ceil() as i64).clamp(lo, hi));
            }
            candidates.push(lo);
            candidates.push(hi);
            candidates.sort_by(|&a, &b| {
                let da = (a - cur).abs();
                let db = (b - cur).abs();
                let ca = i128::from(costs.get(col.slot()).copied().unwrap_or(0))
                    .saturating_mul(i128::from(a - cur));
                let cb = i128::from(costs.get(col.slot()).copied().unwrap_or(0))
                    .saturating_mul(i128::from(b - cur));
                da.cmp(&db)
                    .then_with(|| ca.cmp(&cb))
                    .then_with(|| a.cmp(&b))
            });
            candidates.dedup();

            let mut fixed_ok = false;
            let mut idx = 0_usize;
            while let Some(&val) = candidates.get(idx) {
                idx = idx.saturating_add(1);
                let mark = prop.mark();
                let prev_vals = work_vals.clone();
                if let Some(slot) = work_vals.get_mut(col.slot()) {
                    *slot = val;
                }
                let ok = prop.tighten(col, domain::Side::Lower, val)
                    != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col, domain::Side::Upper, val)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(4_096, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if ok {
                    // Clamp propagated columns in work_vals.
                    for (c_id, _) in problem.columns().iter() {
                        if let Some((nl, nu)) = prop.bounds(c_id)
                            && let Some(slot) = work_vals.get_mut(c_id.slot())
                        {
                            let l = nl.finite().unwrap_or(-domain::BOUND_LIMIT);
                            let u = nu.finite().unwrap_or(domain::BOUND_LIMIT);
                            *slot = (*slot).clamp(l, u);
                        }
                    }
                    if idx < candidates.len() && stack.len() < max_stack {
                        stack.push(StackFrame {
                            col,
                            mark,
                            prev_vals,
                            remaining: candidates.get(idx..).unwrap_or(&[]).to_vec(),
                        });
                    }
                    fixed_ok = true;
                    break;
                }
                prop.undo(mark);
                work_vals = prev_vals;
            }

            if !fixed_ok {
                if backtracks >= SHIFT_MAX_BACKTRACKS {
                    return None;
                }
                let mut popped_ok = false;
                while let Some(top) = stack.pop() {
                    backtracks = backtracks.saturating_add(1);
                    prop.undo(top.mark);
                    work_vals = top.prev_vals;
                    if let Some(next_val) = top.remaining.first().copied() {
                        let rest = top.remaining.get(1..).unwrap_or(&[]).to_vec();
                        let mark2 = prop.mark();
                        let prev2 = work_vals.clone();
                        if let Some(slot) = work_vals.get_mut(top.col.slot()) {
                            *slot = next_val;
                        }
                        let ok = prop.tighten(top.col, domain::Side::Lower, next_val)
                            != propagation::activity::PropagationVerdict::Empty
                            && prop.tighten(top.col, domain::Side::Upper, next_val)
                                != propagation::activity::PropagationVerdict::Empty
                            && prop.propagate(4_096, frame.clock_mut())
                                != propagation::activity::PropagationVerdict::Empty;
                        if ok {
                            if !rest.is_empty() && stack.len() < max_stack {
                                stack.push(StackFrame {
                                    col: top.col,
                                    mark: mark2,
                                    prev_vals: prev2,
                                    remaining: rest,
                                });
                            }
                            popped_ok = true;
                            break;
                        }
                        prop.undo(mark2);
                        work_vals = prev2;
                    }
                    if backtracks >= SHIFT_MAX_BACKTRACKS {
                        return None;
                    }
                }
                if !popped_ok {
                    return None;
                }
            }
        }
    }
}

/// Request parameters for [`ShiftPropagate::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct ShiftRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Structural store supplying column locks.
    pub structure: &'a structure::Structure,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active variable bounds.
    pub bounds: &'a [domain::Bounds],
    /// LP relaxation reference values (or zeros if pre-LP).
    pub relaxed: &'a [f64],
    /// Standard or Extended multi-start plan.
    pub start_set: types::RapidStartSet,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> ShiftRequest<'a> {
    /// Creates a [`ShiftRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        structure: &'a structure::Structure,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        relaxed: &'a [f64],
        start_set: types::RapidStartSet,
    ) -> Self {
        Self {
            problem,
            structure,
            active_level,
            bounds,
            relaxed,
            start_set,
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

/// Walk focus mode for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WalkFocus {
    /// Sample uniformly from columns with positive score.
    Uniform,
    /// Bias sampling toward variables appearing in violated rows.
    #[default]
    ViolatedRow,
}

/// Parameters controlling [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JumpConfig {
    /// Number of candidate variables sampled per step (default `35`).
    pub sample: u32,
    /// Maximum work units spent without a 10% weighted-penalty reduction (default `64_000`).
    pub idle_limit: u64,
    /// Row weight threshold triggering halving (default `1 << 20`).
    pub weight_cap: u64,
    /// Sampling focus mode.
    pub focus: WalkFocus,
}

impl Default for JumpConfig {
    fn default() -> Self {
        Self {
            sample: 35,
            idle_limit: 64_000,
            weight_cap: JUMP_DEFAULT_WEIGHT_CAP,
            focus: WalkFocus::ViolatedRow,
        }
    }
}

impl JumpConfig {
    /// Creates default [`JumpConfig`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// Request parameters for [`FeasibilityJump`] and [`CutoffJump`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct JumpRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional linear objective cutoff `c^T x <= target_linear`.
    pub cutoff_linear: Option<i128>,
    /// Jump configuration parameters.
    pub config: JumpConfig,
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> JumpRequest<'a> {
    /// Creates a feasibility-jump request.
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
        config: JumpConfig,
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
            cutoff_linear: None,
            config,
            cancel: None,
        }
    }

    /// Attaches an optional objective cutoff `c^T x <= target_linear`.
    #[must_use]
    pub const fn with_cutoff(mut self, target_linear: i128) -> Self {
        self.cutoff_linear = Some(target_linear);
        self
    }

    /// Attaches a cancellation token.
    #[must_use]
    pub const fn with_cancel(mut self, cancel: Option<&'a AtomicBool>) -> Self {
        self.cancel = cancel;
        self
    }
}

/// LP-free weighted-violation random-walk feasibility heuristic (Luteberget & Sartor 2023).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FeasibilityJump;

impl FeasibilityJump {
    /// Creates a [`FeasibilityJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs weighted-violation local search from `req` using deterministic `rng`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> LpFreeOutcome {
        run_jump_walk(req, rng, frame)
    }
}

/// Objective-bounded feasibility jump targeting `c^T x <= target_linear` for incumbent polishing.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutoffJump;

impl CutoffJump {
    /// Creates a [`CutoffJump`] driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Runs cutoff-constrained local search from `req`.
    pub fn run(
        &self,
        req: &JumpRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> LpFreeOutcome {
        run_jump_walk(req, rng, frame)
    }
}

/// Request parameters for [`Breakout::run`].
#[non_exhaustive]
#[derive(Clone, Copy)]
pub struct BreakoutRequest<'a> {
    /// Working MIP problem.
    pub problem: &'a problem::MipProblem,
    /// Active lexicographic level.
    pub active_level: level::Id,
    /// Active column bounds.
    pub bounds: &'a [domain::Bounds],
    /// Initial integer assignment seed.
    pub seed_values: &'a [i64],
    /// Optional cooperative cancellation token.
    pub cancel: Option<&'a AtomicBool>,
}

impl<'a> BreakoutRequest<'a> {
    /// Creates a [`BreakoutRequest`].
    #[must_use]
    pub const fn new(
        problem: &'a problem::MipProblem,
        active_level: level::Id,
        bounds: &'a [domain::Bounds],
        seed_values: &'a [i64],
    ) -> Self {
        Self {
            problem,
            active_level,
            bounds,
            seed_values,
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

/// Weighted-violation breakout repair heuristic with greedy cover/gate opener selection.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Breakout;

impl Breakout {
    /// Creates a [`Breakout`] repair driver.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Attempts weighted-violation repair with up to `BREAKOUT_MAX_IDLE` non-improving rounds
    /// and a closing cost-reducing pass once zero violations are reached.
    pub fn run(
        &self,
        req: &BreakoutRequest<'_>,
        rng: &mut clock::DeterministicRng,
        frame: &mut clock::ClockFrame<'_>,
    ) -> LpFreeOutcome {
        let problem = req.problem;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let seed_values = req.seed_values;
        let cancel = req.cancel;
        let base_boxes = active_bounds_vec(problem, bounds);
        let costs = level_costs(problem, active_level);
        let mut values: Vec<i64> = base_boxes
            .iter()
            .enumerate()
            .map(|(i, b)| {
                seed_values
                    .get(i)
                    .copied()
                    .unwrap_or(0)
                    .clamp(b.lower(), b.upper())
            })
            .collect();

        // Zero forced columns of inactive/active indicators where needed, then run weighted repair.
        let mut weights = vec![1_u64; problem.rows().len()];
        let mut best_viols = count_violated_rows(problem, &values);
        let mut best_values = values.clone();
        let mut best_penalty: u128 = total_weighted_violation(problem, &values, &weights);
        let mut idle_rounds = 0_u32;

        while !frame.is_expired() && !is_cancelled(cancel) {
            if best_viols == 0 {
                // Closing pass: try improving objective without introducing row violations.
                for (col_id, col_def) in problem.columns().iter() {
                    if frame.is_expired() || is_cancelled(cancel) {
                        break;
                    }
                    if col_def.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    let cur = best_values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let step_target = if cost > 0 { b.lower() } else { b.upper() };
                    if step_target != cur {
                        if let Some(slot) = best_values.get_mut(col_id.slot()) {
                            *slot = step_target;
                        }
                        if count_violated_rows(problem, &best_values) > 0
                            && let Some(slot) = best_values.get_mut(col_id.slot())
                        {
                            *slot = cur;
                        }
                    }
                    frame.record(clock::CounterFamily::Polish, 1);
                }
                return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                    point::Point::new(best_values),
                ));
            }

            let mut improved_round = false;
            for (row_id, row_def) in problem.rows().iter() {
                if frame.is_expired() || is_cancelled(cancel) {
                    break;
                }
                let viol = row_violation(row_def, &values);
                if viol == 0 {
                    continue;
                }
                for &(col_id, coeff) in row_def.terms() {
                    if coeff == 0 {
                        continue;
                    }
                    let Some(col_def) = problem.columns().get(col_id) else {
                        continue;
                    };
                    if col_def.integrality() != column::Integrality::Integer {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    if b.is_fixed() {
                        continue;
                    }
                    let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let step = if row_activity(row_def, &values)
                        < i128::from(row_def.bounds().0.unwrap_or(i64::MIN))
                    {
                        if coeff > 0 { 1 } else { -1 }
                    } else if coeff > 0 {
                        -1
                    } else {
                        1
                    };
                    let cand_val = cur.saturating_add(step).clamp(b.lower(), b.upper());
                    if cand_val == cur {
                        continue;
                    }
                    let before_p = total_weighted_violation(problem, &values, &weights);
                    if let Some(slot) = values.get_mut(col_id.slot()) {
                        *slot = cand_val;
                    }
                    let after_p = total_weighted_violation(problem, &values, &weights);
                    frame.record(
                        clock::CounterFamily::Polish,
                        u64::try_from(row_def.terms().len()).unwrap_or(1),
                    );
                    if after_p < before_p {
                        improved_round = true;
                        let v_cnt = count_violated_rows(problem, &values);
                        if v_cnt < best_viols {
                            best_viols = v_cnt;
                            best_values = values.clone();
                        }
                    } else if let Some(slot) = values.get_mut(col_id.slot()) {
                        *slot = cur;
                    }
                }
                if !improved_round && let Some(w) = weights.get_mut(row_id.slot()) {
                    *w = w.saturating_add(1).min(JUMP_DEFAULT_WEIGHT_CAP);
                }
            }

            let cur_p = total_weighted_violation(problem, &values, &weights);
            if cur_p.saturating_mul(100) < best_penalty.saturating_mul(99) {
                best_penalty = cur_p;
                idle_rounds = 0;
            } else {
                idle_rounds = idle_rounds.saturating_add(1);
            }
            if idle_rounds >= BREAKOUT_MAX_IDLE {
                break;
            }
            if !improved_round {
                let _ = rng.next_u64();
            }
        }

        if is_cancelled(cancel) {
            return LpFreeOutcome::Cancelled;
        }
        if best_viols == 0 {
            LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(best_values),
            ))
        } else {
            LpFreeOutcome::NoPoint
        }
    }
}

fn run_jump_walk(
    req: &JumpRequest<'_>,
    rng: &mut clock::DeterministicRng,
    frame: &mut clock::ClockFrame<'_>,
) -> LpFreeOutcome {
    let problem = req.problem;
    let active_level = req.active_level;
    let bounds = req.bounds;
    let seed_values = req.seed_values;
    let cutoff_linear = req.cutoff_linear;
    let cfg = req.config;
    let cancel = req.cancel;
    let base_boxes = active_bounds_vec(problem, bounds);
    let costs = level_costs(problem, active_level);
    let mut values: Vec<i64> = base_boxes
        .iter()
        .enumerate()
        .map(|(i, b)| {
            seed_values
                .get(i)
                .copied()
                .unwrap_or(0)
                .clamp(b.lower(), b.upper())
        })
        .collect();

    let extra_cutoff_row = cutoff_linear.map(|rhs| {
        let terms = problem
            .objectives()
            .level(active_level)
            .and_then(|l| problem.objectives().objective(l.objective()))
            .map_or(&[][..], |o| o.terms());
        (terms, rhs)
    });

    let num_rows = problem
        .rows()
        .len()
        .saturating_add(usize::from(extra_cutoff_row.is_some()));
    let mut weights = vec![1_u64; num_rows];

    let int_cols: Vec<column::Id> = problem
        .columns()
        .iter()
        .filter(|(id, c)| {
            c.integrality() == column::Integrality::Integer
                && base_boxes.get(id.slot()).is_some_and(|b| !b.is_fixed())
        })
        .map(|(id, _)| id)
        .collect();

    if int_cols.is_empty() {
        if count_violated_with_cutoff(problem, &values, extra_cutoff_row) == 0 {
            return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(values),
            ));
        }
        return LpFreeOutcome::NoPoint;
    }

    let mut best_viols = count_violated_with_cutoff(problem, &values, extra_cutoff_row);
    let mut best_values = values.clone();
    let mut reference_penalty =
        weighted_viol_with_cutoff(problem, &values, &weights, extra_cutoff_row);
    let mut last_progress_spent = frame.elapsed_raw();

    while !frame.is_expired() && !is_cancelled(cancel) {
        if best_viols == 0 {
            // Phase II: zero-violation objective polish over integer columns with non-zero cost.
            for _pass in 0..2 {
                for &col_id in &int_cols {
                    if frame.is_expired() || is_cancelled(cancel) {
                        break;
                    }
                    let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                    if cost == 0 {
                        continue;
                    }
                    let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                        continue;
                    };
                    let cur = best_values.get(col_id.slot()).copied().unwrap_or(b.lower());
                    let cand = if cost > 0 { b.lower() } else { b.upper() };
                    if cand != cur {
                        if let Some(slot) = best_values.get_mut(col_id.slot()) {
                            *slot = cand;
                        }
                        if count_violated_with_cutoff(problem, &best_values, extra_cutoff_row) > 0
                            && let Some(slot) = best_values.get_mut(col_id.slot())
                        {
                            *slot = cur;
                        }
                    }
                    frame.record(clock::CounterFamily::Polish, 1);
                }
            }
            return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(best_values),
            ));
        }

        if frame.elapsed_raw().saturating_sub(last_progress_spent) >= cfg.idle_limit {
            break;
        }

        let sample_n = usize::try_from(cfg.sample.max(1)).unwrap_or(35);
        let cur_penalty = weighted_viol_with_cutoff(problem, &values, &weights, extra_cutoff_row);
        let mut best_move: Option<(column::Id, i64, u128)> = None;

        let mut cand_cols: BTreeSet<column::Id> = BTreeSet::new();
        if cfg.focus == WalkFocus::ViolatedRow {
            for (_, r_def) in problem.rows().iter() {
                if row_violation(r_def, &values) > 0 {
                    for &(col, _) in r_def.terms() {
                        if int_cols.binary_search(&col).is_ok() {
                            cand_cols.insert(col);
                            if cand_cols.len() >= sample_n {
                                break;
                            }
                        }
                    }
                }
                if cand_cols.len() >= sample_n {
                    break;
                }
            }
        }
        while cand_cols.len() < sample_n.min(int_cols.len()) {
            let pick_idx =
                usize::try_from(rng.next_bounded(u64::try_from(int_cols.len()).unwrap_or(1)))
                    .unwrap_or(0);
            if let Some(&col) = int_cols.get(pick_idx) {
                cand_cols.insert(col);
            } else {
                break;
            }
        }

        for col in cand_cols {
            let Some(b) = base_boxes.get(col.slot()).copied() else {
                continue;
            };
            let cur = values.get(col.slot()).copied().unwrap_or(b.lower());
            for trial in [
                cur.saturating_sub(1).clamp(b.lower(), b.upper()),
                cur.saturating_add(1).clamp(b.lower(), b.upper()),
                b.lower(),
                b.upper(),
            ] {
                if trial == cur {
                    continue;
                }
                if let Some(slot) = values.get_mut(col.slot()) {
                    *slot = trial;
                }
                let p = weighted_viol_with_cutoff(problem, &values, &weights, extra_cutoff_row);
                frame.record(clock::CounterFamily::Polish, 4);
                if p < cur_penalty {
                    let saving = cur_penalty - p;
                    let replace = match best_move {
                        None => true,
                        Some((bc, _, bs)) => saving > bs || (saving == bs && col < bc),
                    };
                    if replace {
                        best_move = Some((col, trial, saving));
                    }
                }
                if let Some(slot) = values.get_mut(col.slot()) {
                    *slot = cur;
                }
            }
        }

        if let Some((col, new_val, _)) = best_move {
            if let Some(slot) = values.get_mut(col.slot()) {
                *slot = new_val;
            }
            let viols = count_violated_with_cutoff(problem, &values, extra_cutoff_row);
            if viols < best_viols {
                best_viols = viols;
                best_values = values.clone();
            }
            let new_p = weighted_viol_with_cutoff(problem, &values, &weights, extra_cutoff_row);
            if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                reference_penalty = new_p;
                last_progress_spent = frame.elapsed_raw();
            }
        } else {
            // Escape local minimum by bumping weights on violated rows and nudging one column.
            let mut hit_cap = false;
            for (r_id, r_def) in problem.rows().iter() {
                if row_violation(r_def, &values) > 0
                    && let Some(w) = weights.get_mut(r_id.slot())
                {
                    *w = w.saturating_add(1);
                    if *w >= cfg.weight_cap.max(2) {
                        hit_cap = true;
                    }
                }
            }
            if let Some((terms, rhs)) = extra_cutoff_row
                && terms_activity(terms, &values) > rhs
                && let Some(w) = weights.last_mut()
            {
                *w = w.saturating_add(1);
                if *w >= cfg.weight_cap.max(2) {
                    hit_cap = true;
                }
            }
            if hit_cap {
                for w in &mut weights {
                    *w = w.div_ceil(2).max(1);
                }
            }
            let pick =
                usize::try_from(rng.next_bounded(u64::try_from(int_cols.len()).unwrap_or(1)))
                    .unwrap_or(0);
            if let Some(&col) = int_cols.get(pick)
                && let Some(b) = base_boxes.get(col.slot()).copied()
                && let Some(slot) = values.get_mut(col.slot())
            {
                let cur = *slot;
                let alt = if cur > b.lower() {
                    b.lower()
                } else {
                    b.upper()
                };
                *slot = alt;
            }
            frame.record(clock::CounterFamily::Polish, 4);
        }
    }

    if is_cancelled(cancel) {
        return LpFreeOutcome::Cancelled;
    }
    if best_viols == 0 {
        LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(best_values),
        ))
    } else {
        LpFreeOutcome::NoPoint
    }
}

fn build_shift_start(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    boxes: &[domain::Bounds],
    costs: &[i64],
    relaxed: &[f64],
    kind: ShiftStartKind,
) -> Vec<i64> {
    problem
        .columns()
        .iter()
        .map(|(col_id, _)| {
            let Some(b) = boxes.get(col_id.slot()).copied() else {
                return 0;
            };
            let lo = b.lower();
            let hi = b.upper();
            let v = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            match kind {
                ShiftStartKind::LpNearest | ShiftStartKind::LpConfidence => {
                    round_f64_clamped(v, lo, hi)
                }
                ShiftStartKind::Zero => 0_i64.clamp(lo, hi),
                ShiftStartKind::LpFloor => {
                    if v.is_finite() {
                        (v.floor() as i64).clamp(lo, hi)
                    } else {
                        0_i64.clamp(lo, hi)
                    }
                }
                ShiftStartKind::LpCeil => {
                    if v.is_finite() && (v - v.floor()) > 0.05 {
                        (v.ceil() as i64).clamp(lo, hi)
                    } else if v.is_finite() {
                        (v.floor() as i64).clamp(lo, hi)
                    } else {
                        0_i64.clamp(lo, hi)
                    }
                }
                ShiftStartKind::Lock => {
                    let locks = structure_store.locks.counts(col_id, active_level, None);
                    let wide = i128::from(hi) - i128::from(lo) > 1_000_000;
                    if locks.down < locks.up {
                        if wide && v.is_finite() {
                            (v.floor() as i64).clamp(lo, hi)
                        } else {
                            lo
                        }
                    } else if locks.up < locks.down {
                        if wide && v.is_finite() {
                            (v.ceil() as i64).clamp(lo, hi)
                        } else {
                            hi
                        }
                    } else {
                        let cost = costs.get(col_id.slot()).copied().unwrap_or(0);
                        if cost > 0 && !wide {
                            lo
                        } else if cost < 0 && !wide {
                            hi
                        } else {
                            round_f64_clamped(v, lo, hi)
                        }
                    }
                }
            }
        })
        .collect()
}

fn select_shift_column(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    values: &[i64],
    relaxed: &[f64],
    confidence_order: bool,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<column::Id> {
    let mut best: Option<(column::Id, f64, i128)> = None;
    for (col_id, col_def) in problem.columns().iter() {
        if col_def.integrality() != column::Integrality::Integer {
            continue;
        }
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if lo >= hi {
            continue;
        }
        frame.record(clock::CounterFamily::Polish, 1);
        let lp_v = relaxed
            .get(col_id.slot())
            .copied()
            .unwrap_or(values.get(col_id.slot()).copied().unwrap_or(0) as f64);
        let frac = if lp_v.is_finite() {
            (lp_v - lp_v.round()).abs()
        } else {
            0.5
        };
        let width = i128::from(hi) - i128::from(lo);
        let replace = match best {
            None => true,
            Some((bc, bf, bw)) => {
                if confidence_order {
                    match frac.total_cmp(&bf) {
                        Ordering::Less => true,
                        Ordering::Equal => width < bw || (width == bw && col_id < bc),
                        Ordering::Greater => false,
                    }
                } else {
                    match bf.total_cmp(&frac) {
                        Ordering::Less => true,
                        Ordering::Equal => width > bw || (width == bw && col_id < bc),
                        Ordering::Greater => false,
                    }
                }
            }
        };
        if replace {
            best = Some((col_id, frac, width));
        }
    }

    best.map(|(c, _, _)| c)
}

fn build_integral_outcome(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
) -> LpFreeOutcome {
    let mut vals = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            return LpFreeOutcome::NoPoint;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if col_def.integrality() == column::Integrality::Integer && lo != hi {
            return LpFreeOutcome::NoPoint;
        }
        vals.push(lo);
    }

    // Pure-integer rows must hold; mixed rows are delegated to CandidateEvaluator continuous completion.
    for (_, r_def) in problem.rows().iter() {
        let pure_int = r_def.terms().iter().all(|(col, _)| {
            problem
                .columns()
                .get(*col)
                .is_some_and(|d| d.integrality() == column::Integrality::Integer)
        });
        if pure_int && row_violation(r_def, &vals) > 0 {
            return LpFreeOutcome::NoPoint;
        }
    }

    LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
        point::Point::new(vals),
    ))
}

fn row_activity(r: &row::Row, values: &[i64]) -> i128 {
    terms_activity(r.terms(), values)
}

fn terms_activity(terms: &[(column::Id, i64)], values: &[i64]) -> i128 {
    let mut acc = 0_i128;
    for &(col, coeff) in terms {
        let v = values.get(col.slot()).copied().unwrap_or(0);
        acc = acc.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
    }
    acc
}

fn row_violation(r: &row::Row, values: &[i64]) -> i128 {
    let act = row_activity(r, values);
    let (lo, hi) = r.bounds();
    let mut viol = 0_i128;
    if let Some(l) = lo
        && act < i128::from(l)
    {
        viol = viol.saturating_add(i128::from(l) - act);
    }
    if let Some(h) = hi
        && act > i128::from(h)
    {
        viol = viol.saturating_add(act - i128::from(h));
    }

    viol
}

fn count_violated_rows(problem: &problem::MipProblem, values: &[i64]) -> usize {
    problem
        .rows()
        .iter()
        .filter(|(_, r)| row_violation(r, values) > 0)
        .count()
}

fn count_violated_with_cutoff(
    problem: &problem::MipProblem,
    values: &[i64],
    cutoff_row: Option<(&[(column::Id, i64)], i128)>,
) -> usize {
    let mut c = count_violated_rows(problem, values);
    if let Some((terms, rhs)) = cutoff_row
        && terms_activity(terms, values) > rhs
    {
        c = c.saturating_add(1);
    }

    c
}

fn total_weighted_violation(
    problem: &problem::MipProblem,
    values: &[i64],
    weights: &[u64],
) -> u128 {
    weighted_viol_with_cutoff(problem, values, weights, None)
}

fn weighted_viol_with_cutoff(
    problem: &problem::MipProblem,
    values: &[i64],
    weights: &[u64],
    cutoff_row: Option<(&[(column::Id, i64)], i128)>,
) -> u128 {
    let mut sum = 0_u128;
    for (r_id, r_def) in problem.rows().iter() {
        let v = row_violation(r_def, values).min(JUMP_LARGEST_VIOL);
        if v > 0 {
            let w = weights.get(r_id.slot()).copied().unwrap_or(1);
            sum = sum.saturating_add(u128::try_from(v).unwrap_or(0).saturating_mul(u128::from(w)));
        }
    }
    if let Some((terms, rhs)) = cutoff_row {
        let act = terms_activity(terms, values);
        if act > rhs {
            let v = (act - rhs).min(JUMP_LARGEST_VIOL);
            let w = weights.last().copied().unwrap_or(1);
            sum = sum.saturating_add(u128::try_from(v).unwrap_or(0).saturating_mul(u128::from(w)));
        }
    }

    sum
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure;

    use crate::config::types;
    use crate::heur::lp_free;

    #[test]
    fn rounding_shift_propagate_and_feasibility_jump_find_feasible_points() {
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
        let problem = b.build();

        let store = structure::Structure::new();
        let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut frame = clk.push_frame(100_000);

        let r_req =
            lp_free::RoundingRequest::new(&problem, &store, level::Id::new(0), &[], &[0.6, 0.4]);
        let r_out = lp_free::Rounding::new().run(&r_req, &mut frame);
        assert!(matches!(r_out, lp_free::LpFreeOutcome::Candidate(_)));

        let sp_req = lp_free::ShiftRequest::new(
            &problem,
            &store,
            level::Id::new(0),
            &[],
            &[0.5, 0.5],
            types::RapidStartSet::Extended,
        );
        let sp_out = lp_free::ShiftPropagate::new().run(&sp_req, &mut frame);
        assert!(matches!(sp_out, lp_free::LpFreeOutcome::Candidate(_)));

        let mut rng = clock::DeterministicRng::new(7, 0, 0, clock::WorkerId::MAIN);
        let j_req = lp_free::JumpRequest::new(
            &problem,
            level::Id::new(0),
            &[],
            &[0, 0],
            lp_free::JumpConfig::default(),
        );
        let j_out = lp_free::FeasibilityJump::new().run(&j_req, &mut rng, &mut frame);
        assert!(matches!(j_out, lp_free::LpFreeOutcome::Candidate(_)));

        let b_req = lp_free::BreakoutRequest::new(&problem, level::Id::new(0), &[], &[0, 0]);
        let b_out = lp_free::Breakout::new().run(&b_req, &mut rng, &mut frame);
        assert!(matches!(b_out, lp_free::LpFreeOutcome::Candidate(_)));
    }
}
