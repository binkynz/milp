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

use num_traits::ToPrimitive as _;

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
    val.round().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
}

fn floor_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    val.floor().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
}

fn ceil_f64_clamped(val: f64, lo: i64, hi: i64) -> i64 {
    if !val.is_finite() {
        return 0_i64.clamp(lo, hi);
    }
    val.ceil().to_i64().map_or_else(
        || if val.is_sign_negative() { lo } else { hi },
        |r| r.clamp(lo, hi),
    )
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

        let mut fallback_vals: Vec<i64> = problem
            .columns()
            .iter()
            .map(|(col_id, _)| {
                let b = base_boxes
                    .get(col_id.slot())
                    .copied()
                    .unwrap_or(domain::Bounds::ZERO);
                let rv = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
                round_f64_clamped(rv, b.lower(), b.upper())
            })
            .collect();
        let mut free_int_cols = Vec::with_capacity(int_cols.len());

        for &(_, col_id) in &int_cols {
            free_int_cols.push(col_id);
        }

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
                if let Some(slot) = fallback_vals.get_mut(col_id.slot()) {
                    *slot = lo;
                }
                continue;
            }
            let lp_val = relaxed.get(col_id.slot()).copied().unwrap_or(0.0);
            let floor_val = floor_f64_clamped(lp_val, lo, hi);
            let ceil_val = if lp_val.is_finite() {
                ceil_f64_clamped(lp_val, lo, hi)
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
                let mark_alt = prop.mark();
                let alt_ok = alt != chosen
                    && prop.tighten(col_id, domain::Side::Lower, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col_id, domain::Side::Upper, alt)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(4_096, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if alt_ok {
                    chosen = alt;
                } else {
                    prop.undo(mark_alt);
                }
            }
            if let Some(slot) = fallback_vals.get_mut(col_id.slot()) {
                *slot = chosen;
            }
            frame.record(clock::CounterFamily::Polish, 1);
        }

        if let LpFreeOutcome::Candidate(cand) = build_integral_outcome(problem, &prop) {
            return LpFreeOutcome::Candidate(cand);
        }
        if !frame.is_expired()
            && !is_cancelled(cancel)
            && sweep_coordinate_seed(
                problem,
                &base_boxes,
                &free_int_cols,
                &mut fallback_vals,
                frame,
                cancel,
            )
        {
            return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(fallback_vals),
            ));
        }

        LpFreeOutcome::NoPoint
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
            undo_len: usize,
            remaining: Vec<i64>,
        }
        let mut stack: Vec<StackFrame> = Vec::new();
        let mut undo_log: Vec<(usize, i64)> = Vec::new();
        let mut backtracks = 0_usize;

        let apply_val =
            |work_vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, slot: usize, next: i64| {
                if let Some(cell) = work_vals.get_mut(slot)
                    && *cell != next
                {
                    undo_log.push((slot, *cell));
                    *cell = next;
                }
            };
        let rollback_vals =
            |work_vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, target_len: usize| {
                while undo_log.len() > target_len {
                    if let Some((slot, old)) = undo_log.pop()
                        && let Some(cell) = work_vals.get_mut(slot)
                    {
                        *cell = old;
                    }
                }
            };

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
            let lp_val = relaxed
                .get(col.slot())
                .copied()
                .unwrap_or_else(|| cur.to_f64().unwrap_or(0.0));

            let mut candidates = Vec::with_capacity(5);
            candidates.push(cur);
            if lp_val.is_finite() {
                candidates.push(floor_f64_clamped(lp_val, lo, hi));
                candidates.push(ceil_f64_clamped(lp_val, lo, hi));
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
                let undo_len = undo_log.len();
                apply_val(&mut work_vals, &mut undo_log, col.slot(), val);
                let ok = prop.tighten(col, domain::Side::Lower, val)
                    != propagation::activity::PropagationVerdict::Empty
                    && prop.tighten(col, domain::Side::Upper, val)
                        != propagation::activity::PropagationVerdict::Empty
                    && prop.propagate(4_096, frame.clock_mut())
                        != propagation::activity::PropagationVerdict::Empty;
                if ok {
                    for event in prop.propagated_bounds() {
                        if let Some((nl, nu)) = prop.bounds(event.column)
                            && let Some(&cur_v) = work_vals.get(event.column.slot())
                        {
                            let l = nl.finite().unwrap_or(-domain::BOUND_LIMIT);
                            let u = nu.finite().unwrap_or(domain::BOUND_LIMIT);
                            let clamped = cur_v.clamp(l, u);
                            apply_val(&mut work_vals, &mut undo_log, event.column.slot(), clamped);
                        }
                    }
                    if idx < candidates.len() && stack.len() < max_stack {
                        stack.push(StackFrame {
                            col,
                            mark,
                            undo_len,
                            remaining: candidates.get(idx..).unwrap_or(&[]).to_vec(),
                        });
                    }
                    fixed_ok = true;
                    break;
                }
                prop.undo(mark);
                rollback_vals(&mut work_vals, &mut undo_log, undo_len);
            }

            if !fixed_ok {
                if backtracks >= SHIFT_MAX_BACKTRACKS {
                    return None;
                }
                let mut popped_ok = false;
                while let Some(top) = stack.pop() {
                    backtracks = backtracks.saturating_add(1);
                    prop.undo(top.mark);
                    rollback_vals(&mut work_vals, &mut undo_log, top.undo_len);
                    if let Some(next_val) = top.remaining.first().copied() {
                        let rest = top.remaining.get(1..).unwrap_or(&[]).to_vec();
                        let mark2 = prop.mark();
                        let undo_len2 = undo_log.len();
                        apply_val(&mut work_vals, &mut undo_log, top.col.slot(), next_val);
                        let ok = prop.tighten(top.col, domain::Side::Lower, next_val)
                            != propagation::activity::PropagationVerdict::Empty
                            && prop.tighten(top.col, domain::Side::Upper, next_val)
                                != propagation::activity::PropagationVerdict::Empty
                            && prop.propagate(4_096, frame.clock_mut())
                                != propagation::activity::PropagationVerdict::Empty;
                        if ok {
                            for event in prop.propagated_bounds() {
                                if let Some((nl, nu)) = prop.bounds(event.column)
                                    && let Some(&cur_v) = work_vals.get(event.column.slot())
                                {
                                    let l = nl.finite().unwrap_or(-domain::BOUND_LIMIT);
                                    let u = nu.finite().unwrap_or(domain::BOUND_LIMIT);
                                    let clamped = cur_v.clamp(l, u);
                                    apply_val(
                                        &mut work_vals,
                                        &mut undo_log,
                                        event.column.slot(),
                                        clamped,
                                    );
                                }
                            }
                            if !rest.is_empty() && stack.len() < max_stack {
                                stack.push(StackFrame {
                                    col: top.col,
                                    mark: mark2,
                                    undo_len: undo_len2,
                                    remaining: rest,
                                });
                            }
                            popped_ok = true;
                            break;
                        }
                        prop.undo(mark2);
                        rollback_vals(&mut work_vals, &mut undo_log, undo_len2);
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

        // Maintain incremental row activities and column-to-row adjacency for O(degree) move eval.
        let mut inc_rows = IncrementalRows::new(problem, &values, None);
        frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz.max(1));
        let mut best_viols = inc_rows.viol_count();
        let mut best_values = values.clone();
        let mut best_penalty: u128 = inc_rows.penalty();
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
                        let (new_viols, _, deg) =
                            inc_rows.eval_move(col_id.slot(), cur, step_target);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if new_viols == 0 {
                            inc_rows.apply_move(&mut best_values, col_id.slot(), step_target);
                        }
                    } else {
                        frame.record(clock::CounterFamily::Polish, 1);
                    }
                }
                return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                    point::Point::new(best_values),
                ));
            }

            let mut improved_round = false;
            for r_idx in 0..problem.rows().len() {
                if frame.is_expired() || is_cancelled(cancel) {
                    break;
                }
                let Some(r_id) = u32::try_from(r_idx).ok().map(row::Id::new) else {
                    continue;
                };
                let Some(row_def) = problem.rows().get(r_id) else {
                    continue;
                };
                if inc_rows.row_violation_at(r_idx) == 0 {
                    continue;
                }
                let r_act = inc_rows.activity_at(r_idx);
                let r_lo = inc_rows.lower_at(r_idx).unwrap_or(i128::MIN);
                for &(col_id, coeff) in row_def.terms() {
                    if frame.is_expired() || is_cancelled(cancel) {
                        break;
                    }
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
                    let step = if r_act < r_lo {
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
                    let before_p = inc_rows.penalty();
                    let (new_viols, after_p, deg) =
                        inc_rows.eval_move(col_id.slot(), cur, cand_val);
                    frame.record(clock::CounterFamily::Polish, deg.max(1));
                    if after_p < before_p {
                        inc_rows.apply_move(&mut values, col_id.slot(), cand_val);
                        improved_round = true;
                        if new_viols < best_viols {
                            best_viols = new_viols;
                            best_values = values.clone();
                        }
                    }
                }
            }
            if !improved_round {
                let bump_cost = inc_rows.bump_violated_weights(JUMP_DEFAULT_WEIGHT_CAP);
                frame.record(clock::CounterFamily::Scan, bump_cost.max(1));
            }

            let cur_p = inc_rows.penalty();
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

    let mut inc_rows = IncrementalRows::new(problem, &values, extra_cutoff_row);
    frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz.max(1));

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
        if inc_rows.viol_count() == 0 {
            return LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(values),
            ));
        }
        return LpFreeOutcome::NoPoint;
    }

    let mut best_viols = inc_rows.viol_count();
    let mut best_values = values.clone();
    let mut reference_penalty = inc_rows.penalty();
    let mut last_progress_spent = frame.elapsed_raw();
    let mut row_cursor = 0_usize;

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
                    let extreme = if cost > 0 { b.lower() } else { b.upper() };
                    let step = if cost > 0 {
                        cur.saturating_sub(1).clamp(b.lower(), b.upper())
                    } else {
                        cur.saturating_add(1).clamp(b.lower(), b.upper())
                    };
                    for cand in [extreme, step] {
                        if cand == cur {
                            frame.record(clock::CounterFamily::Polish, 1);
                            continue;
                        }
                        let (new_viols, _, deg) = inc_rows.eval_move(col_id.slot(), cur, cand);
                        frame.record(clock::CounterFamily::Polish, deg.max(1));
                        if new_viols == 0 {
                            inc_rows.apply_move(&mut best_values, col_id.slot(), cand);
                            break;
                        }
                    }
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
        let cur_penalty = inc_rows.penalty();
        let mut best_move: Option<(column::Id, i64, u128)> = None;

        let mut cand_cols: BTreeSet<column::Id> = BTreeSet::new();
        let row_count = problem.rows().len();
        if cfg.focus == WalkFocus::ViolatedRow && row_count > 0 {
            let per_row_cap = (sample_n / 4).clamp(4, 12);
            let mut started_at = row_cursor;
            for offset in 0..row_count {
                let r_idx = (row_cursor + offset) % row_count;
                if inc_rows.row_violation_at(r_idx) == 0 {
                    continue;
                }
                let mut added_here = 0_usize;
                if let Some(r_id) = u32::try_from(r_idx).ok().map(row::Id::new)
                    && let Some(r_def) = problem.rows().get(r_id)
                {
                    for &(col, _) in r_def.terms() {
                        if int_cols.binary_search(&col).is_ok() && cand_cols.insert(col) {
                            added_here = added_here.saturating_add(1);
                            if cand_cols.len() >= sample_n || added_here >= per_row_cap {
                                break;
                            }
                        }
                    }
                }
                started_at = (r_idx + 1) % row_count;
                if cand_cols.len() >= sample_n {
                    break;
                }
            }
            row_cursor = started_at;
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

        let mut trials = Vec::with_capacity(12);
        for col in cand_cols {
            if frame.is_expired() || is_cancelled(cancel) {
                break;
            }
            let Some(b) = base_boxes.get(col.slot()).copied() else {
                continue;
            };
            let cur = values.get(col.slot()).copied().unwrap_or(b.lower());
            collect_jump_trials(&inc_rows, col.slot(), cur, b, 12, &mut trials);
            for &trial in &trials {
                if trial == cur {
                    continue;
                }
                let (_, p, deg) = inc_rows.eval_move(col.slot(), cur, trial);
                frame.record(clock::CounterFamily::Polish, deg.max(1));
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
                if frame.is_expired() {
                    break;
                }
            }
        }

        if let Some((col, new_val, _)) = best_move {
            inc_rows.apply_move(&mut values, col.slot(), new_val);
            let viols = inc_rows.viol_count();
            if viols < best_viols {
                best_viols = viols;
                best_values = values.clone();
            }
            let new_p = inc_rows.penalty();
            if new_p.saturating_mul(10) <= reference_penalty.saturating_mul(9) {
                reference_penalty = new_p;
                last_progress_spent = frame.elapsed_raw();
            }
        } else {
            // Escape local minimum by bumping violated row weights and picking the best move
            // among integer columns appearing in one sampled violated row.
            let bump_cost = inc_rows.bump_violated_weights(cfg.weight_cap.max(2));
            let broken_rows: Vec<usize> = (0..row_count)
                .filter(|&r_idx| inc_rows.row_violation_at(r_idx) > 0)
                .collect();
            let mut best_escape: Option<(column::Id, i64, u128)> = None;
            if !broken_rows.is_empty() {
                let draw = usize::try_from(
                    rng.next_bounded(u64::try_from(broken_rows.len()).unwrap_or(1)),
                )
                .unwrap_or(0);
                if let Some(&r_idx) = broken_rows.get(draw)
                    && let Some(r_id) = u32::try_from(r_idx).ok().map(row::Id::new)
                    && let Some(r_def) = problem.rows().get(r_id)
                {
                    let mut row_cols: BTreeSet<column::Id> = BTreeSet::new();
                    for &(col, _) in r_def.terms() {
                        if int_cols.binary_search(&col).is_ok() {
                            row_cols.insert(col);
                        }
                    }
                    for col in row_cols {
                        if frame.is_expired() || is_cancelled(cancel) {
                            break;
                        }
                        let Some(b) = base_boxes.get(col.slot()).copied() else {
                            continue;
                        };
                        let cur = values.get(col.slot()).copied().unwrap_or(b.lower());
                        collect_jump_trials(&inc_rows, col.slot(), cur, b, 8, &mut trials);
                        for &trial in &trials {
                            if trial == cur {
                                continue;
                            }
                            let (_, p, deg) = inc_rows.eval_move(col.slot(), cur, trial);
                            frame.record(clock::CounterFamily::Polish, deg.max(1));
                            let replace = match best_escape {
                                None => true,
                                Some((bc, _, bp)) => p < bp || (p == bp && col < bc),
                            };
                            if replace {
                                best_escape = Some((col, trial, p));
                            }
                        }
                    }
                }
            }
            if let Some((col, alt, _)) = best_escape {
                inc_rows.apply_move(&mut values, col.slot(), alt);
                let viols = inc_rows.viol_count();
                if viols < best_viols {
                    best_viols = viols;
                    best_values = values.clone();
                }
            }
            frame.record(clock::CounterFamily::Polish, bump_cost.max(4));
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
                ShiftStartKind::LpFloor => floor_f64_clamped(v, lo, hi),
                ShiftStartKind::LpCeil => {
                    if v.is_finite() && (v - v.floor()) > 0.05 {
                        ceil_f64_clamped(v, lo, hi)
                    } else {
                        floor_f64_clamped(v, lo, hi)
                    }
                }
                ShiftStartKind::Lock => {
                    let locks = structure_store.locks.counts(col_id, active_level, None);
                    let wide = i128::from(hi) - i128::from(lo) > 1_000_000;
                    if locks.down < locks.up {
                        if wide && v.is_finite() {
                            floor_f64_clamped(v, lo, hi)
                        } else {
                            lo
                        }
                    } else if locks.up < locks.down {
                        if wide && v.is_finite() {
                            ceil_f64_clamped(v, lo, hi)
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
        let lp_v = relaxed.get(col_id.slot()).copied().unwrap_or_else(|| {
            values
                .get(col_id.slot())
                .copied()
                .unwrap_or(0)
                .to_f64()
                .unwrap_or(0.0)
        });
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

/// Chooses the lowest-violation starting integer vector among standard box endpoints
/// (`Zero`, `Lower`, `Upper`, `Cost`, `Lock`), breaking ties by lowest level objective and canonical
/// order (Berthold 2006).
#[must_use]
pub fn best_box_seed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
) -> Vec<i64> {
    let base_boxes = active_bounds_vec(problem, bounds);
    let costs = level_costs(problem, active_level);
    let mut best: Option<(usize, i128, Vec<i64>)> = None;

    for kind in [
        BoxSeedKind::Zero,
        BoxSeedKind::Lock,
        BoxSeedKind::Cost,
        BoxSeedKind::Lower,
        BoxSeedKind::Upper,
    ] {
        let candidate: Vec<i64> = problem
            .columns()
            .iter()
            .enumerate()
            .map(|(slot, (col_id, col_def))| {
                let b = base_boxes
                    .get(slot)
                    .copied()
                    .unwrap_or(domain::Bounds::ZERO);
                if col_def.integrality() != column::Integrality::Integer || b.is_fixed() {
                    return 0_i64.clamp(b.lower(), b.upper());
                }
                let c = costs.get(slot).copied().unwrap_or(0);
                let cost_end = if c < 0 { b.upper() } else { b.lower() };
                match kind {
                    BoxSeedKind::Zero => 0_i64.clamp(b.lower(), b.upper()),
                    BoxSeedKind::Lower => b.lower(),
                    BoxSeedKind::Upper => b.upper(),
                    BoxSeedKind::Cost => cost_end,
                    BoxSeedKind::Lock => {
                        let locks = structure_store.locks.counts(col_id, active_level, None);
                        if locks.down < locks.up {
                            b.lower()
                        } else if locks.up < locks.down {
                            b.upper()
                        } else {
                            cost_end
                        }
                    }
                }
            })
            .collect();
        let viols = count_violated_rows(problem, &candidate);
        let obj: i128 = candidate.iter().zip(&costs).fold(0_i128, |acc, (&v, &c)| {
            acc.saturating_add(i128::from(v).saturating_mul(i128::from(c)))
        });
        let replace = match &best {
            None => true,
            Some((bv, bo, _)) => viols < *bv || (viols == *bv && obj < *bo),
        };
        if replace {
            best = Some((viols, obj, candidate));
        }
    }

    best.map_or_else(
        || {
            base_boxes
                .iter()
                .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                .collect()
        },
        |(_, _, v)| v,
    )
}

/// Result of lock- and cost-guided constructive propagation ([`lock_fixing_detailed`]).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LockFixingOutcome {
    /// Complete feasible integral assignment.
    Candidate(candidate::CandidatePoint),
    /// Partial assignment when propagation stopped short of fixing every integer column.
    Partial {
        /// Lowest-violation full integer seed vector for fallback local search.
        seed: Vec<i64>,
        /// Subset of initially free integer columns that tightened to singletons on the trail.
        fixed: Vec<(column::Id, i64)>,
        /// Total initially free integer columns before fixing.
        free_integers: usize,
    },
}

/// Runs a fast LP-free lock-, constraint-, and objective-guided constructive propagation pass
/// with one-opt coordinate sweep (Berthold 2006; Gamrath et al. 2019), returning either a complete
/// feasible integral point or a partial propagated fixing set plus lowest-violation seed.
pub fn lock_fixing_detailed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> LockFixingOutcome {
    let base_boxes = active_bounds_vec(problem, bounds);
    let costs = level_costs(problem, active_level);
    let mut free_cols: Vec<column::Id> = Vec::new();
    let mut lock_ordered: Vec<(u64, column::Id)> = Vec::new();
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
        free_cols.push(col_id);
        let lc = structure_store.locks.counts(col_id, active_level, None);
        let total_locks = u64::from(lc.down).saturating_add(u64::from(lc.up));
        let score = total_locks
            .saturating_mul(4)
            .saturating_add(u64::from(lc.down.abs_diff(lc.up)));
        lock_ordered.push((score, col_id));
    }
    let free_integers = free_cols.len();
    lock_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));

    let mut unweighted_deg = vec![0_u64; problem.columns().len()];
    let mut row_deg = vec![0_u64; problem.columns().len()];
    let mut pull = vec![0_i128; problem.columns().len()];
    for (_, r_def) in problem.rows().iter() {
        let (lo_r, hi_r) = r_def.domain_range().bounds();
        let tight_wt: u64 = match (lo_r, hi_r) {
            (Some(l), Some(u)) if u.saturating_sub(l) <= 1 => 4,
            _ => 1,
        };
        let dir: i128 = match (lo_r, hi_r) {
            (Some(l), _) if l > 0 => 1,
            (_, Some(u)) if u < 0 => -1,
            _ => 0,
        };
        for &(col, coeff) in r_def.terms() {
            if let Some(slot) = unweighted_deg.get_mut(col.slot()) {
                *slot = slot.saturating_add(1);
            }
            if let Some(slot) = row_deg.get_mut(col.slot()) {
                *slot = slot.saturating_add(tight_wt);
            }
            if dir != 0
                && let Some(pslot) = pull.get_mut(col.slot())
            {
                *pslot = pslot.saturating_add(dir.saturating_mul(i128::from(coeff)));
            }
        }
    }

    let base_inputs = PropDiveInputs {
        problem,
        structure_store,
        active_level,
        base_boxes: &base_boxes,
        costs: &costs,
        pull: &[],
        free_cols: &free_cols,
        max_backtracks: 8,
    };

    let mut best_fixed: Vec<(column::Id, i64)> = Vec::new();
    let mut best_vals: Option<Vec<i64>> = None;
    let mut best_viols = usize::MAX;

    if let Some(cand) = try_prop_fixing_order(
        &base_inputs,
        &lock_ordered,
        &mut best_fixed,
        &mut best_vals,
        &mut best_viols,
        frame,
        cancel,
    ) {
        return LockFixingOutcome::Candidate(cand);
    }

    if !frame.is_expired() && !is_cancelled(cancel) && !free_cols.is_empty() {
        let mut constrained_ordered: Vec<(u64, column::Id)> = free_cols
            .iter()
            .map(|&col_id| {
                (
                    unweighted_deg.get(col_id.slot()).copied().unwrap_or(0),
                    col_id,
                )
            })
            .collect();
        constrained_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
        if let Some(cand) = try_prop_fixing_order(
            &base_inputs,
            &constrained_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    if !frame.is_expired() && !is_cancelled(cancel) && !free_cols.is_empty() {
        let has_nonzero_cost = free_cols
            .iter()
            .any(|col_id| costs.get(col_id.slot()).copied().unwrap_or(0) != 0);
        if has_nonzero_cost {
            let mut obj_ordered: Vec<(u64, column::Id)> = free_cols
                .iter()
                .map(|&col_id| {
                    let abs_c = costs
                        .get(col_id.slot())
                        .copied()
                        .unwrap_or(0)
                        .unsigned_abs();
                    (abs_c, col_id)
                })
                .collect();
            obj_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
            if let Some(cand) = try_prop_fixing_order(
                &base_inputs,
                &obj_ordered,
                &mut best_fixed,
                &mut best_vals,
                &mut best_viols,
                frame,
                cancel,
            ) {
                return LockFixingOutcome::Candidate(cand);
            }
        }
    }

    if !frame.is_expired() && !is_cancelled(cancel) && !free_cols.is_empty() {
        let tight_inputs = PropDiveInputs {
            pull: &pull,
            max_backtracks: 12,
            ..base_inputs
        };
        let mut tight_ordered: Vec<(u64, column::Id)> = free_cols
            .iter()
            .map(|&col_id| (row_deg.get(col_id.slot()).copied().unwrap_or(0), col_id))
            .collect();
        tight_ordered.sort_by(|(sa, ca), (sb, cb)| sb.cmp(sa).then_with(|| ca.cmp(cb)));
        if let Some(cand) = try_prop_fixing_order(
            &tight_inputs,
            &tight_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    let partial = best_vals.unwrap_or_else(|| {
        base_boxes
            .iter()
            .map(|b| 0_i64.clamp(b.lower(), b.upper()))
            .collect()
    });
    let mut seed = best_box_or_partial(problem, structure_store, active_level, bounds, partial);
    if !frame.is_expired()
        && !is_cancelled(cancel)
        && sweep_coordinate_seed(problem, &base_boxes, &free_cols, &mut seed, frame, cancel)
    {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(seed),
        ));
    }

    LockFixingOutcome::Partial {
        seed,
        fixed: best_fixed,
        free_integers,
    }
}

fn try_prop_fixing_order(
    inputs: &PropDiveInputs<'_>,
    ordered: &[(u64, column::Id)],
    best_fixed: &mut Vec<(column::Id, i64)>,
    best_vals: &mut Option<Vec<i64>>,
    best_viols: &mut usize,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Option<candidate::CandidatePoint> {
    let mut vals = Vec::new();
    let (cand, fixed) = run_prop_fixing_order(inputs, ordered, &mut vals, frame, cancel);
    if cand.is_some() {
        return cand;
    }
    if fixed.len() > best_fixed.len() {
        *best_fixed = fixed;
    }
    let viols = count_violated_rows(inputs.problem, &vals);
    if viols < *best_viols {
        *best_viols = viols;
        *best_vals = Some(vals);
    }

    None
}

#[derive(Clone, Copy)]
struct PropDiveInputs<'a> {
    problem: &'a problem::MipProblem,
    structure_store: &'a structure::Structure,
    active_level: level::Id,
    base_boxes: &'a [domain::Bounds],
    costs: &'a [i64],
    pull: &'a [i128],
    free_cols: &'a [column::Id],
    max_backtracks: u32,
}

fn run_prop_fixing_order(
    inputs: &PropDiveInputs<'_>,
    ordered: &[(u64, column::Id)],
    vals: &mut Vec<i64>,
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> (Option<candidate::CandidatePoint>, Vec<(column::Id, i64)>) {
    let mut prop =
        propagation::activity::ActivityPropagator::with_bounds(inputs.problem, inputs.base_boxes);
    *vals = inputs
        .base_boxes
        .iter()
        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
        .collect();
    let mut backtracks = 0_u32;

    for &(_, col_id) in ordered {
        if frame.is_expired() || is_cancelled(cancel) {
            break;
        }
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if lo == hi {
            if let Some(cell) = vals.get_mut(col_id.slot()) {
                *cell = lo;
            }
            continue;
        }
        let lc = inputs
            .structure_store
            .locks
            .counts(col_id, inputs.active_level, None);
        let c = inputs.costs.get(col_id.slot()).copied().unwrap_or(0);
        let p = inputs.pull.get(col_id.slot()).copied().unwrap_or(0);
        let pref = if lc.down < lc.up {
            lo
        } else if lc.up < lc.down {
            hi
        } else if c > 0 || (c == 0 && p < 0) {
            lo
        } else if c < 0 || (c == 0 && p > 0) {
            hi
        } else {
            0_i64.clamp(lo, hi)
        };
        let alt = if pref == lo { hi } else { lo };
        let mark = prop.mark();
        let ok = prop.tighten(col_id, domain::Side::Lower, pref)
            != propagation::activity::PropagationVerdict::Empty
            && prop.tighten(col_id, domain::Side::Upper, pref)
                != propagation::activity::PropagationVerdict::Empty
            && prop.propagate(2_048, frame.clock_mut())
                != propagation::activity::PropagationVerdict::Empty;
        if ok {
            if let Some(cell) = vals.get_mut(col_id.slot()) {
                *cell = pref;
            }
            continue;
        }
        prop.undo(mark);
        if backtracks < inputs.max_backtracks && alt != pref {
            backtracks = backtracks.saturating_add(1);
            let mark2 = prop.mark();
            let ok2 = prop.tighten(col_id, domain::Side::Lower, alt)
                != propagation::activity::PropagationVerdict::Empty
                && prop.tighten(col_id, domain::Side::Upper, alt)
                    != propagation::activity::PropagationVerdict::Empty
                && prop.propagate(2_048, frame.clock_mut())
                    != propagation::activity::PropagationVerdict::Empty;
            if ok2 {
                if let Some(cell) = vals.get_mut(col_id.slot()) {
                    *cell = alt;
                }
                continue;
            }
            prop.undo(mark2);
        }
        if let Some(cell) = vals.get_mut(col_id.slot()) {
            *cell = pref;
        }
    }

    if let LpFreeOutcome::Candidate(cand) = build_integral_outcome(inputs.problem, &prop) {
        return (Some(cand), Vec::new());
    }
    if count_violated_rows(inputs.problem, vals) == 0 {
        return (
            Some(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(vals.clone()),
            )),
            Vec::new(),
        );
    }

    let fixed: Vec<(column::Id, i64)> = inputs
        .free_cols
        .iter()
        .filter_map(|&col_id| {
            let (lo_ep, hi_ep) = prop.bounds(col_id)?;
            let lo = lo_ep.finite()?;
            let hi = hi_ep.finite()?;
            (lo == hi).then_some((col_id, lo))
        })
        .collect();

    (None, fixed)
}

fn sweep_coordinate_seed(
    problem: &problem::MipProblem,
    base_boxes: &[domain::Bounds],
    free_cols: &[column::Id],
    values: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let mut inc_rows = IncrementalRows::new(problem, values, None);
    frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz.max(1));
    if inc_rows.viol_count() == 0 {
        return true;
    }
    let mut trials = Vec::with_capacity(12);
    for _pass in 0..3 {
        let mut improved = false;
        for &col_id in free_cols {
            if frame.is_expired() || is_cancelled(cancel) || inc_rows.viol_count() == 0 {
                break;
            }
            let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                continue;
            };
            let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
            let mut best_cand = cur;
            let mut best_viols = inc_rows.viol_count();
            let mut best_pen = inc_rows.penalty();
            collect_jump_trials(&inc_rows, col_id.slot(), cur, b, 6, &mut trials);
            if !trials.contains(&0) {
                let z = 0_i64.clamp(b.lower(), b.upper());
                if z != cur && !trials.contains(&z) {
                    trials.push(z);
                }
            }
            for &cand in &trials {
                if cand == cur {
                    continue;
                }
                let (nv, np, deg) = inc_rows.eval_move(col_id.slot(), cur, cand);
                frame.record(clock::CounterFamily::Scan, deg.max(1));
                if nv < best_viols || (nv == best_viols && np < best_pen) {
                    best_viols = nv;
                    best_pen = np;
                    best_cand = cand;
                }
            }
            if best_cand != cur {
                inc_rows.apply_move(values, col_id.slot(), best_cand);
                improved = true;
            }
        }
        if !improved || inc_rows.viol_count() == 0 || frame.is_expired() || is_cancelled(cancel) {
            break;
        }
    }

    inc_rows.viol_count() == 0
}

pub(crate) fn projected_violation_score(
    problem: &problem::MipProblem,
    values: &[i64],
) -> (usize, u128) {
    let inc = IncrementalRows::new(problem, values, None);
    (inc.viol_count(), inc.penalty())
}

/// Runs a fast LP-free lock- and cost-guided constructive propagation pass (Gamrath et al. 2019),
/// returning either a feasible integral candidate or the lowest-violation starting assignment for
/// downstream walk repair.
pub fn lock_fixing_seed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<candidate::CandidatePoint, Vec<i64>> {
    match lock_fixing_detailed(
        problem,
        structure_store,
        active_level,
        bounds,
        frame,
        cancel,
    ) {
        LockFixingOutcome::Candidate(cand) => Ok(cand),
        LockFixingOutcome::Partial { seed, .. } => Err(seed),
    }
}

fn best_box_or_partial(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
    partial: Vec<i64>,
) -> Vec<i64> {
    let box_seed = best_box_seed(problem, structure_store, active_level, bounds);
    if count_violated_rows(problem, &partial) < count_violated_rows(problem, &box_seed) {
        partial
    } else {
        box_seed
    }
}

#[derive(Clone, Copy)]
enum BoxSeedKind {
    Zero,
    Lock,
    Cost,
    Lower,
    Upper,
}

fn collect_jump_trials(
    inc_rows: &IncrementalRows,
    slot: usize,
    cur: i64,
    bounds: domain::Bounds,
    limit: usize,
    out: &mut Vec<i64>,
) {
    out.clear();
    for cand in [
        cur.saturating_sub(1).clamp(bounds.lower(), bounds.upper()),
        cur.saturating_add(1).clamp(bounds.lower(), bounds.upper()),
        bounds.lower(),
        bounds.upper(),
    ] {
        if cand != cur && !out.contains(&cand) {
            out.push(cand);
        }
    }
    if bounds.upper() > bounds.lower().saturating_add(1) {
        inc_rows.push_critical_trials(slot, cur, bounds, out, limit);
    }
}

struct IncrementalRows {
    activities: Vec<i128>,
    bounds: Vec<(Option<i128>, Option<i128>)>,
    weights: Vec<u64>,
    col_rows: Vec<Vec<(usize, i64)>>,
    viol_count: usize,
    penalty: u128,
    setup_nnz: u64,
}

impl IncrementalRows {
    fn new(
        problem: &problem::MipProblem,
        values: &[i64],
        cutoff_row: Option<(&[(column::Id, i64)], i128)>,
    ) -> Self {
        let num_cols = problem.columns().len();
        let num_model_rows = problem.rows().len();
        let total_rows = num_model_rows.saturating_add(usize::from(cutoff_row.is_some()));
        let mut activities = Vec::with_capacity(total_rows);
        let mut bounds = Vec::with_capacity(total_rows);
        let mut col_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
        let mut setup_nnz = 0_u64;

        for (r_idx, (_, r_def)) in problem.rows().iter().enumerate() {
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            let mut cont_max: Option<i128> = Some(0);
            for &(col, coeff) in r_def.terms() {
                if coeff == 0 {
                    continue;
                }
                let is_int = problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if is_int {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, term_hi) =
                        continuous_term_range(i128::from(coeff), col_def.lower(), col_def.upper());
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                    cont_max = match (cont_max, term_hi) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let (lo, hi) = r_def.bounds();
            let eff_lo = match (lo, cont_max) {
                (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
                _ => None,
            };
            let eff_hi = match (hi, cont_min) {
                (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
                _ => None,
            };
            activities.push(act);
            bounds.push((eff_lo, eff_hi));
        }

        if let Some((terms, rhs)) = cutoff_row {
            let r_idx = num_model_rows;
            let mut act = 0_i128;
            let mut cont_min: Option<i128> = Some(0);
            for &(col, coeff) in terms {
                if coeff == 0 {
                    continue;
                }
                let is_int = problem
                    .columns()
                    .get(col)
                    .is_some_and(|c| c.integrality() == column::Integrality::Integer);
                if is_int {
                    let v = values.get(col.slot()).copied().unwrap_or(0);
                    act = act.saturating_add(i128::from(coeff).saturating_mul(i128::from(v)));
                    if let Some(adj) = col_rows.get_mut(col.slot()) {
                        adj.push((r_idx, coeff));
                    }
                } else if let Some(col_def) = problem.columns().get(col) {
                    let (term_lo, _) =
                        continuous_term_range(i128::from(coeff), col_def.lower(), col_def.upper());
                    cont_min = match (cont_min, term_lo) {
                        (Some(a), Some(b)) => a.checked_add(b),
                        _ => None,
                    };
                }
                setup_nnz = setup_nnz.saturating_add(1);
            }
            let eff_hi = cont_min.map(|cm| rhs.saturating_sub(cm));
            activities.push(act);
            bounds.push((None, eff_hi));
        }

        let weights = vec![1_u64; total_rows];
        let mut viol_count = 0_usize;
        let mut penalty = 0_u128;
        for (idx, (&act, &b)) in activities.iter().zip(bounds.iter()).enumerate() {
            let v = Self::viol_for(act, b);
            if v > 0 {
                viol_count = viol_count.saturating_add(1);
                let w = weights.get(idx).copied().unwrap_or(1);
                let capped = v.min(JUMP_LARGEST_VIOL);
                penalty = penalty.saturating_add(
                    u128::try_from(capped)
                        .unwrap_or(0)
                        .saturating_mul(u128::from(w)),
                );
            }
        }

        Self {
            activities,
            bounds,
            weights,
            col_rows,
            viol_count,
            penalty,
            setup_nnz,
        }
    }

    fn viol_for(act: i128, b: (Option<i128>, Option<i128>)) -> i128 {
        let mut viol = 0_i128;
        if let Some(lo) = b.0
            && act < lo
        {
            viol = viol.saturating_add(lo - act);
        }
        if let Some(hi) = b.1
            && act > hi
        {
            viol = viol.saturating_add(act - hi);
        }

        viol
    }

    fn viol_count(&self) -> usize {
        self.viol_count
    }

    fn penalty(&self) -> u128 {
        self.penalty
    }

    fn activity_at(&self, idx: usize) -> i128 {
        self.activities.get(idx).copied().unwrap_or(0)
    }

    fn lower_at(&self, idx: usize) -> Option<i128> {
        self.bounds.get(idx).and_then(|b| b.0)
    }

    fn row_violation_at(&self, idx: usize) -> i128 {
        let act = self.activities.get(idx).copied().unwrap_or(0);
        let b = self.bounds.get(idx).copied().unwrap_or((None, None));
        Self::viol_for(act, b)
    }

    fn eval_move(&self, col_slot: usize, cur: i64, cand: i64) -> (usize, u128, u64) {
        let Some(adj) = self.col_rows.get(col_slot) else {
            return (self.viol_count, self.penalty, 0);
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut next_viols = self.viol_count;
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let old_act = self.activities.get(r_idx).copied().unwrap_or(0);
            let b = self.bounds.get(r_idx).copied().unwrap_or((None, None));
            let w = u128::from(self.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                next_viols = next_viols.saturating_sub(1);
            } else if old_v == 0 && new_v > 0 {
                next_viols = next_viols.saturating_add(1);
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        let next_p = self
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
        let deg = u64::try_from(adj.len()).unwrap_or(1);

        (next_viols, next_p, deg)
    }

    fn apply_move(&mut self, values: &mut [i64], col_slot: usize, cand: i64) {
        let cur = values.get(col_slot).copied().unwrap_or(0);
        if cur == cand {
            return;
        }
        if let Some(slot) = values.get_mut(col_slot) {
            *slot = cand;
        }
        let Some(adj) = self.col_rows.get(col_slot) else {
            return;
        };
        let delta_x = i128::from(cand).saturating_sub(i128::from(cur));
        let mut removed_p = 0_u128;
        let mut added_p = 0_u128;

        for &(r_idx, coeff) in adj {
            let Some(act_slot) = self.activities.get_mut(r_idx) else {
                continue;
            };
            let old_act = *act_slot;
            let b = self.bounds.get(r_idx).copied().unwrap_or((None, None));
            let w = u128::from(self.weights.get(r_idx).copied().unwrap_or(1));
            let old_v = Self::viol_for(old_act, b);
            let new_act = old_act.saturating_add(i128::from(coeff).saturating_mul(delta_x));
            *act_slot = new_act;
            let new_v = Self::viol_for(new_act, b);
            if old_v > 0 && new_v == 0 {
                self.viol_count = self.viol_count.saturating_sub(1);
            } else if old_v == 0 && new_v > 0 {
                self.viol_count = self.viol_count.saturating_add(1);
            }
            if old_v > 0 {
                removed_p = removed_p.saturating_add(
                    u128::try_from(old_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
            if new_v > 0 {
                added_p = added_p.saturating_add(
                    u128::try_from(new_v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.penalty = self
            .penalty
            .saturating_sub(removed_p)
            .saturating_add(added_p);
    }

    fn bump_violated_weights(&mut self, weight_cap: u64) -> u64 {
        let mut hit_cap = false;
        for (r_idx, (&act, &b)) in self.activities.iter().zip(self.bounds.iter()).enumerate() {
            if Self::viol_for(act, b) > 0
                && let Some(w) = self.weights.get_mut(r_idx)
            {
                *w = w.saturating_add(1);
                if *w >= weight_cap {
                    hit_cap = true;
                }
            }
        }
        if hit_cap {
            for w in &mut self.weights {
                *w = w.div_ceil(2).max(1);
            }
        }
        let mut penalty = 0_u128;
        for (r_idx, (&act, &b)) in self.activities.iter().zip(self.bounds.iter()).enumerate() {
            let v = Self::viol_for(act, b);
            if v > 0 {
                let w = u128::from(self.weights.get(r_idx).copied().unwrap_or(1));
                penalty = penalty.saturating_add(
                    u128::try_from(v.min(JUMP_LARGEST_VIOL))
                        .unwrap_or(0)
                        .saturating_mul(w),
                );
            }
        }
        self.penalty = penalty;

        u64::try_from(self.activities.len()).unwrap_or(1)
    }

    fn push_critical_trials(
        &self,
        col_slot: usize,
        cur: i64,
        box_b: domain::Bounds,
        trials: &mut Vec<i64>,
        max_trials: usize,
    ) {
        let Some(adj) = self.col_rows.get(col_slot) else {
            return;
        };
        for &(r_idx, coeff) in adj {
            if trials.len() >= max_trials {
                break;
            }
            if coeff == 0 {
                continue;
            }
            let act = self.activities.get(r_idx).copied().unwrap_or(0);
            let (lo, hi) = self.bounds.get(r_idx).copied().unwrap_or((None, None));
            let c128 = i128::from(coeff);
            let abs_c = c128.abs();
            let mut delta_opt: Option<i128> = None;
            if let Some(l) = lo
                && act < l
            {
                let step = (l - act).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { step } else { -step });
            } else if let Some(h) = hi
                && act > h
            {
                let step = (act - h).saturating_add(abs_c - 1) / abs_c;
                delta_opt = Some(if c128 > 0 { -step } else { step });
            }
            if let Some(delta) = delta_opt
                && let Some(raw) = i128::from(cur).checked_add(delta)
            {
                let clamped = raw.clamp(i128::from(box_b.lower()), i128::from(box_b.upper()));
                if let Ok(cand) = i64::try_from(clamped)
                    && cand != cur
                    && !trials.contains(&cand)
                {
                    trials.push(cand);
                }
            }
        }
    }
}

pub(crate) fn continuous_term_range(
    coeff: i128,
    lower: column::Side,
    upper: column::Side,
) -> (Option<i128>, Option<i128>) {
    let lo_term = match lower {
        column::Side::Finite(v) => coeff.checked_mul(i128::from(v)),
        column::Side::Free => None,
    };
    let hi_term = match upper {
        column::Side::Finite(v) => coeff.checked_mul(i128::from(v)),
        column::Side::Free => None,
    };
    if coeff >= 0 {
        (lo_term, hi_term)
    } else {
        (hi_term, lo_term)
    }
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
