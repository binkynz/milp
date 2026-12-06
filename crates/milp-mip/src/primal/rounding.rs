//! LP-free constructive primal heuristics: lock-aware [`Rounding`], multi-start
//! [`ShiftPropagate`], constructive propagation dives ([`lock_fixing_detailed`],
//! [`lock_fixing_seed`]), and exact one-opt coordinate interval sweeps.
//!
//! # References
//!
//! - Timo Berthold (2006). Primal heuristics for mixed integer programs. Diploma thesis,
//!   Technische Universität Berlin.
//! - Timo Berthold, Gregor Hendel (2015). Shift-and-propagate. Journal of Heuristics 21(1):73-106.
//! - Gerald Gamrath, Timo Berthold, Stefan Heinz, Michael Winkler (2019). Structure-based
//!   primal heuristics for mixed integer programming. Annals of Operations Research.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::config::types;
use crate::node::candidate;
use crate::primal;

const SHIFT_MAX_BACKTRACKS: usize = 16;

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
    ) -> primal::LpFreeOutcome {
        let problem = req.problem;
        let structure_store = req.structure;
        let active_level = req.active_level;
        let bounds = req.bounds;
        let relaxed = req.relaxed;
        let cancel = req.cancel;
        let base_boxes = primal::active_bounds_vec(problem, bounds);
        let costs = primal::level_costs(problem, active_level);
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
                primal::round_f64_clamped(rv, b.lower(), b.upper())
            })
            .collect();
        let mut free_int_cols = Vec::with_capacity(int_cols.len());

        for &(_, col_id) in &int_cols {
            free_int_cols.push(col_id);
        }

        for (_, col_id) in int_cols {
            if frame.is_expired() || primal::is_cancelled(cancel) {
                return if primal::is_cancelled(cancel) {
                    primal::LpFreeOutcome::Cancelled
                } else {
                    primal::LpFreeOutcome::NoPoint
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
            let floor_val = primal::floor_f64_clamped(lp_val, lo, hi);
            let ceil_val = if lp_val.is_finite() {
                primal::ceil_f64_clamped(lp_val, lo, hi)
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
                        primal::round_f64_clamped(lp_val, lo, hi)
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

        if let primal::LpFreeOutcome::Candidate(cand) = build_integral_outcome(problem, &prop) {
            return primal::LpFreeOutcome::Candidate(cand);
        }
        if !frame.is_expired()
            && !primal::is_cancelled(cancel)
            && sweep_coordinate_seed(
                problem,
                &base_boxes,
                &free_int_cols,
                &mut fallback_vals,
                frame,
                cancel,
            )
        {
            return primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
                point::Point::new(fallback_vals),
            ));
        }

        primal::LpFreeOutcome::NoPoint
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
    pub fn run(
        &self,
        req: &ShiftRequest<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) -> primal::LpFreeOutcome {
        let base_boxes = primal::active_bounds_vec(req.problem, req.bounds);
        let costs = primal::level_costs(req.problem, req.active_level);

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
            if frame.is_expired() || primal::is_cancelled(req.cancel) {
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
            let init_viols = primal::count_violated_rows(req.problem, &init_vals);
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
                return primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(pt),
                );
            }
        }

        if primal::is_cancelled(req.cancel) {
            primal::LpFreeOutcome::Cancelled
        } else {
            primal::LpFreeOutcome::NoPoint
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
            if frame.is_expired() || primal::is_cancelled(cancel) {
                return None;
            }

            let chosen =
                select_shift_column(problem, &prop, &work_vals, relaxed, confidence_order, frame);
            let Some(col) = chosen else {
                if let primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(pt),
                ) = build_integral_outcome(problem, &prop)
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
                candidates.push(primal::floor_f64_clamped(lp_val, lo, hi));
                candidates.push(primal::ceil_f64_clamped(lp_val, lo, hi));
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
                    primal::round_f64_clamped(v, lo, hi)
                }
                ShiftStartKind::Zero => 0_i64.clamp(lo, hi),
                ShiftStartKind::LpFloor => primal::floor_f64_clamped(v, lo, hi),
                ShiftStartKind::LpCeil => {
                    if v.is_finite() && (v - v.floor()) > 0.05 {
                        primal::ceil_f64_clamped(v, lo, hi)
                    } else {
                        primal::floor_f64_clamped(v, lo, hi)
                    }
                }
                ShiftStartKind::Lock => {
                    let locks = structure_store.locks.counts(col_id, active_level, None);
                    let wide = i128::from(hi) - i128::from(lo) > 1_000_000;
                    if locks.down < locks.up {
                        if wide && v.is_finite() {
                            primal::floor_f64_clamped(v, lo, hi)
                        } else {
                            lo
                        }
                    } else if locks.up < locks.down {
                        if wide && v.is_finite() {
                            primal::ceil_f64_clamped(v, lo, hi)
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
                            primal::round_f64_clamped(v, lo, hi)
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
) -> primal::LpFreeOutcome {
    let mut vals = Vec::with_capacity(problem.columns().len());
    for (col_id, col_def) in problem.columns().iter() {
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            return primal::LpFreeOutcome::NoPoint;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if col_def.integrality() == column::Integrality::Integer && lo != hi {
            return primal::LpFreeOutcome::NoPoint;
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
        if pure_int && primal::row_violation(r_def, &vals) > 0 {
            return primal::LpFreeOutcome::NoPoint;
        }
    }

    primal::LpFreeOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
        point::Point::new(vals),
    ))
}

/// Chooses the lowest-violation starting integer vector among standard box endpoints
/// (`Zero`, `Lower`, `Upper`, `Cost`, `Lock`), breaking ties by lowest level objective and canonical
/// order (Berthold 2006).
#[must_use]
fn best_box_seed_with_viols(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
) -> (usize, Vec<i64>) {
    let base_boxes = primal::active_bounds_vec(problem, bounds);
    let costs = primal::level_costs(problem, active_level);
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
        let viols = primal::count_violated_rows(problem, &candidate);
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
            (
                usize::MAX,
                base_boxes
                    .iter()
                    .map(|b| 0_i64.clamp(b.lower(), b.upper()))
                    .collect(),
            )
        },
        |(v, _, pts)| (v, pts),
    )
}

/// Evaluates the five standard box-corner points (`Zero`, `Lock`, `Cost`, `Lower`, `Upper`) and
/// returns the point with fewest violated rows (breaking ties by objective value).
#[must_use]
pub fn best_box_seed(
    problem: &problem::MipProblem,
    structure_store: &structure::Structure,
    active_level: level::Id,
    bounds: &[domain::Bounds],
) -> Vec<i64> {
    best_box_seed_with_viols(problem, structure_store, active_level, bounds).1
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
    let mut base_boxes = primal::active_bounds_vec(problem, bounds);
    for (slot, (_, col_def)) in problem.columns().iter().enumerate() {
        if col_def.integrality() == column::Integrality::Integer {
            continue;
        }
        if let Some(b) = base_boxes.get_mut(slot) {
            let lo = match col_def.lower() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            let hi = match col_def.upper() {
                column::Side::Finite(v) => domain::Endpoint::Finite(v),
                column::Side::Free => domain::Endpoint::Free,
            };
            if let Ok(full_b) = domain::Bounds::steered(lo, hi) {
                let eff_lo = b.lower().max(full_b.lower());
                let eff_hi = b.upper().min(full_b.upper());
                if eff_lo <= eff_hi
                    && let Ok(merged) = domain::Bounds::steered(
                        domain::Endpoint::Finite(eff_lo),
                        domain::Endpoint::Finite(eff_hi),
                    )
                {
                    *b = merged;
                }
            }
        }
    }
    let costs = primal::level_costs(problem, active_level);

    // Check trivial box-corner seeds and exact 1-opt coordinate interval sweep first before heavy
    // propagation dives exhaust large-model frames.
    let (box_viols, box_seed) =
        best_box_seed_with_viols(problem, structure_store, active_level, &base_boxes);
    if box_viols == 0 {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(box_seed),
        ));
    }
    let nnz: u64 = problem
        .rows()
        .iter()
        .map(|(_, r)| u64::try_from(r.terms().len()).unwrap_or(0))
        .sum::<u64>()
        .max(1);
    let sweep_cap = nnz
        .saturating_mul(16)
        .saturating_mul(32)
        .div_ceil(1_024)
        .clamp(
            primal::LOCK_FIXING_WORK_FLOOR,
            primal::LOCK_FIXING_SWEEP_CAP,
        );
    let mut sweep_vals: Vec<i64> = base_boxes
        .iter()
        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
        .collect();
    let sweep_hit = if !frame.is_expired() && !primal::is_cancelled(cancel) {
        let mut sweep_frame = frame.clock_mut().push_frame(sweep_cap);
        exact_interval_sweep(
            problem,
            &base_boxes,
            &mut sweep_vals,
            &mut sweep_frame,
            cancel,
        )
    } else {
        false
    };
    if sweep_hit {
        return LockFixingOutcome::Candidate(candidate::CandidatePoint::ReducedIntegral(
            point::Point::new(sweep_vals),
        ));
    }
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
        pref_rule: PropPrefRule::LocksThenCost,
    };

    let per_dive_cap = nnz
        .saturating_mul(8)
        .saturating_mul(192)
        .div_ceil(1_024)
        .clamp(primal::LOCK_FIXING_WORK_FLOOR, primal::LOCK_FIXING_WORK_CAP);

    let mut best_fixed: Vec<(column::Id, i64)> = Vec::new();
    let mut best_vals: Option<Vec<i64>> = None;
    let mut best_viols = usize::MAX;

    {
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &base_inputs,
            &lock_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    if !frame.is_expired() && !primal::is_cancelled(cancel) && !free_cols.is_empty() {
        let constrained_inputs = PropDiveInputs {
            pref_rule: PropPrefRule::CostEnd,
            max_backtracks: 10,
            ..base_inputs
        };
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
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &constrained_inputs,
            &constrained_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
            cancel,
        ) {
            return LockFixingOutcome::Candidate(cand);
        }
    }

    if !frame.is_expired() && !primal::is_cancelled(cancel) && !free_cols.is_empty() {
        let obj_inputs = PropDiveInputs {
            pref_rule: PropPrefRule::CostEnd,
            max_backtracks: 10,
            ..base_inputs
        };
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
            let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
            if let Some(cand) = try_prop_fixing_order(
                &obj_inputs,
                &obj_ordered,
                &mut best_fixed,
                &mut best_vals,
                &mut best_viols,
                &mut dive_frame,
                cancel,
            ) {
                return LockFixingOutcome::Candidate(cand);
            }
        }
    }

    if !frame.is_expired() && !primal::is_cancelled(cancel) && !free_cols.is_empty() {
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
        let mut dive_frame = frame.clock_mut().push_frame(per_dive_cap);
        if let Some(cand) = try_prop_fixing_order(
            &tight_inputs,
            &tight_ordered,
            &mut best_fixed,
            &mut best_vals,
            &mut best_viols,
            &mut dive_frame,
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
        && !primal::is_cancelled(cancel)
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
    let viols = primal::count_violated_rows(inputs.problem, &vals);
    if viols < *best_viols {
        *best_viols = viols;
        *best_vals = Some(vals);
    }

    None
}

#[derive(Clone, Copy)]
enum PropPrefRule {
    LocksThenCost,
    CostEnd,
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
    pref_rule: PropPrefRule,
}

fn tighten_col_value(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col_id: column::Id,
    val: i64,
    clock: &mut clock::WorkClock,
) -> bool {
    prop.tighten(col_id, domain::Side::Lower, val)
        != propagation::activity::PropagationVerdict::Empty
        && prop.tighten(col_id, domain::Side::Upper, val)
            != propagation::activity::PropagationVerdict::Empty
        && prop.propagate(2_048, clock) != propagation::activity::PropagationVerdict::Empty
}

fn tighten_col_complement(
    prop: &mut propagation::activity::ActivityPropagator<'_>,
    col_id: column::Id,
    excluded: i64,
    prefer_lo: bool,
    clock: &mut clock::WorkClock,
) -> bool {
    let ok = if prefer_lo {
        excluded.checked_add(1).is_some_and(|next_lo| {
            prop.tighten(col_id, domain::Side::Lower, next_lo)
                != propagation::activity::PropagationVerdict::Empty
        })
    } else {
        excluded.checked_sub(1).is_some_and(|next_hi| {
            prop.tighten(col_id, domain::Side::Upper, next_hi)
                != propagation::activity::PropagationVerdict::Empty
        })
    };
    ok && prop.propagate(2_048, clock) != propagation::activity::PropagationVerdict::Empty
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
    let _ = prop.propagate(primal::PROP_DIVE_SWEEP_WORK, frame.clock_mut());
    *vals = inputs
        .base_boxes
        .iter()
        .map(|b| 0_i64.clamp(b.lower(), b.upper()))
        .collect();
    let mut backtracks = 0_u32;
    let mut stack: Vec<(usize, column::Id, i64, bool, _)> = Vec::new();
    let mut pos = 0_usize;

    while pos < ordered.len() {
        if frame.is_expired() || primal::is_cancelled(cancel) {
            break;
        }
        let Some(&(_, col_id)) = ordered.get(pos) else {
            break;
        };
        let Some((lo_ep, hi_ep)) = prop.bounds(col_id) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let lo = lo_ep.finite().unwrap_or(-domain::BOUND_LIMIT);
        let hi = hi_ep.finite().unwrap_or(domain::BOUND_LIMIT);
        if lo == hi {
            if let Some(cell) = vals.get_mut(col_id.slot()) {
                *cell = lo;
            }
            pos = pos.saturating_add(1);
            continue;
        }
        let c = inputs.costs.get(col_id.slot()).copied().unwrap_or(0);
        let p = inputs.pull.get(col_id.slot()).copied().unwrap_or(0);
        let pref = match inputs.pref_rule {
            PropPrefRule::CostEnd => {
                if c < 0 {
                    hi
                } else {
                    lo
                }
            }
            PropPrefRule::LocksThenCost => {
                let lc = inputs
                    .structure_store
                    .locks
                    .counts(col_id, inputs.active_level, None);
                if lc.down < lc.up {
                    lo
                } else if lc.up < lc.down {
                    hi
                } else if c > 0 || (c == 0 && p < 0) {
                    lo
                } else if c < 0 || (c == 0 && p > 0) {
                    hi
                } else {
                    0_i64.clamp(lo, hi)
                }
            }
        };
        let mark = prop.mark();
        if tighten_col_value(&mut prop, col_id, pref, frame.clock_mut()) {
            if let Some(cell) = vals.get_mut(col_id.slot()) {
                *cell = pref;
            }
            stack.push((pos, col_id, pref, pref == lo, mark));
            pos = pos.saturating_add(1);
            continue;
        }
        prop.undo(mark);
        if backtracks < inputs.max_backtracks {
            backtracks = backtracks.saturating_add(1);
            if tighten_col_complement(&mut prop, col_id, pref, pref == lo, frame.clock_mut()) {
                continue;
            }
            prop.undo(mark);
            let mut unwound = false;
            while let Some((prev_pos, prev_col, prev_val, prev_lo, prev_mark)) = stack.pop() {
                prop.undo(prev_mark);
                if frame.is_expired() || primal::is_cancelled(cancel) {
                    break;
                }
                if tighten_col_complement(&mut prop, prev_col, prev_val, prev_lo, frame.clock_mut())
                {
                    pos = prev_pos;
                    unwound = true;
                    break;
                }
                prop.undo(prev_mark);
            }
            if unwound {
                continue;
            }
            break;
        }
        if let Some(cell) = vals.get_mut(col_id.slot()) {
            *cell = pref;
        }
        pos = pos.saturating_add(1);
    }

    if let primal::LpFreeOutcome::Candidate(cand) = build_integral_outcome(inputs.problem, &prop) {
        return (Some(cand), Vec::new());
    }
    if primal::count_violated_rows(inputs.problem, vals) == 0 {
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

fn exact_row_shift_interval(
    activity: i128,
    bounds: (Option<i128>, Option<i128>),
    coeff: i128,
) -> Option<(Option<i128>, Option<i128>)> {
    if coeff == 0 {
        let holds =
            bounds.0.is_none_or(|lo| lo <= activity) && bounds.1.is_none_or(|hi| activity <= hi);
        return holds.then_some((None, None));
    }
    let below = |side: i128| side.checked_sub(activity);
    let (low, high) = if coeff > 0 {
        (
            bounds
                .0
                .map(|side| below(side).map(|gap| primal::exact_interval_ceil(gap, coeff))),
            bounds
                .1
                .map(|side| below(side).map(|gap| primal::exact_interval_floor(gap, coeff))),
        )
    } else {
        (
            bounds
                .1
                .map(|side| below(side).map(|gap| primal::exact_interval_ceil(gap, coeff))),
            bounds
                .0
                .map(|side| below(side).map(|gap| primal::exact_interval_floor(gap, coeff))),
        )
    };
    let start = match low {
        Some(Some(s)) => Some(s),
        Some(None) => return None,
        None => None,
    };
    let end = match high {
        Some(Some(e)) => Some(e),
        Some(None) => return None,
        None => None,
    };
    if let (Some(s), Some(e)) = (start, end)
        && s > e
    {
        return None;
    }

    Some((start, end))
}

fn best_column_interval_shift(
    adj: &[(usize, i64)],
    activities: &[Option<i128>],
    row_bounds: &[(Option<i128>, Option<i128>)],
    value: i64,
    bounds: domain::Bounds,
    first_sweep: bool,
) -> i128 {
    if bounds.lower() >= bounds.upper() {
        return 0;
    }
    let least = i128::from(bounds.lower()) - i128::from(value);
    let most = i128::from(bounds.upper()) - i128::from(value);
    let mut events: Vec<(i128, i64)> = Vec::new();
    for &(r_idx, coeff) in adj {
        let (Some(Some(act)), Some(&rb)) = (activities.get(r_idx), row_bounds.get(r_idx)) else {
            continue;
        };
        let Some((start_opt, end_opt)) = exact_row_shift_interval(*act, rb, i128::from(coeff))
        else {
            continue;
        };
        let start = start_opt.map_or(least, |s| s.max(least));
        let end = end_opt.map_or(most, |e| e.min(most));
        if start > end {
            continue;
        }
        events.push((start, 1));
        if end < most {
            events.push((end.saturating_add(1), -1));
        }
    }
    events.sort_unstable();

    let cur = i128::from(value);
    let mut best: Option<(i128, u64)> = None;
    let mut met = 0_i64;
    let mut at = least;
    let mut next = events.iter().peekable();
    loop {
        while let Some(&(shift, change)) = next.peek().copied() {
            if shift > at {
                break;
            }
            met = met.saturating_add(change);
            next.next();
        }
        let end = next
            .peek()
            .map_or(most, |&(shift, _)| (shift - 1).min(most));
        let count = u64::try_from(met.max(0)).unwrap_or(0);
        let nearest = (-cur).clamp(at, end);
        for cand_shift in [at, end, nearest, 0_i128] {
            if cand_shift < at || cand_shift > end {
                continue;
            }
            let replace = match best {
                None => true,
                Some((best_shift, best_met)) => {
                    if count != best_met {
                        count > best_met
                    } else {
                        let near = cur.saturating_add(cand_shift).saturating_abs();
                        let held = cur.saturating_add(best_shift).saturating_abs();
                        if near != held {
                            if first_sweep {
                                near < held
                            } else {
                                near > held
                            }
                        } else {
                            cand_shift < best_shift
                        }
                    }
                }
            };
            if replace {
                best = Some((cand_shift, count));
            }
        }
        if end >= most {
            break;
        }
        at = end.saturating_add(1);
    }

    best.map_or(0, |(shift, _)| shift)
}

/// Exact 1-opt column-shift sweep maximizing met row count over all columns (Berthold 2006).
fn exact_interval_sweep(
    problem: &problem::MipProblem,
    base_boxes: &[domain::Bounds],
    values: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let num_cols = problem.columns().len();
    let num_rows = problem.rows().len();
    let mut col_rows: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
    let mut activities: Vec<Option<i128>> = Vec::with_capacity(num_rows);
    let mut row_bounds: Vec<(Option<i128>, Option<i128>)> = Vec::with_capacity(num_rows);
    let mut row_met: Vec<bool> = Vec::with_capacity(num_rows);
    let mut broken = 0_usize;
    let mut setup_reads = 0_u64;

    for (r_idx, (_, r_def)) in problem.rows().iter().enumerate() {
        let mut act: Option<i128> = Some(0);
        for &(col, coeff) in r_def.terms() {
            if let Some(adj) = col_rows.get_mut(col.slot()) {
                adj.push((r_idx, coeff));
            }
            let v = values.get(col.slot()).copied().unwrap_or(0);
            act =
                act.and_then(|acc| acc.checked_add(i128::from(coeff).checked_mul(i128::from(v))?));
            setup_reads = setup_reads.saturating_add(1);
        }
        let (lo_r, hi_r) = r_def.bounds();
        let rb = (lo_r.map(i128::from), hi_r.map(i128::from));
        let met =
            act.is_some_and(|a| rb.0.is_none_or(|lo| a >= lo) && rb.1.is_none_or(|hi| a <= hi));
        if !met {
            broken = broken.saturating_add(1);
        }
        activities.push(act);
        row_bounds.push(rb);
        row_met.push(met);
        setup_reads = setup_reads.saturating_add(1);
    }
    frame.record(clock::CounterFamily::Scan, setup_reads.max(1));
    if broken == 0 {
        return true;
    }

    for sweep in 0_u32..5 {
        if frame.is_expired() || primal::is_cancelled(cancel) {
            break;
        }
        let started_broken = broken;
        for (col_slot, adj) in col_rows.iter().enumerate() {
            if broken == 0 || frame.is_expired() || primal::is_cancelled(cancel) {
                break;
            }
            let Some(&b) = base_boxes.get(col_slot) else {
                continue;
            };
            let cur = values.get(col_slot).copied().unwrap_or(0);
            let reads = u64::try_from(adj.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(2)
                .saturating_add(1);
            let shift =
                best_column_interval_shift(adj, &activities, &row_bounds, cur, b, sweep == 0);
            frame.record(clock::CounterFamily::Scan, reads);
            let Ok(moved) = i64::try_from(i128::from(cur).saturating_add(shift)) else {
                continue;
            };
            if shift == 0 || moved == cur {
                continue;
            }
            if let Some(cell) = values.get_mut(col_slot) {
                *cell = moved;
            }
            for &(r_idx, coeff) in adj {
                let (Some(act_slot), Some(&rb), Some(met_slot)) = (
                    activities.get_mut(r_idx),
                    row_bounds.get(r_idx),
                    row_met.get_mut(r_idx),
                ) else {
                    continue;
                };
                let was_met = *met_slot;
                *act_slot =
                    act_slot.and_then(|acc| acc.checked_add(i128::from(coeff).checked_mul(shift)?));
                let now_met = act_slot.is_some_and(|a| {
                    rb.0.is_none_or(|lo| a >= lo) && rb.1.is_none_or(|hi| a <= hi)
                });
                *met_slot = now_met;
                match (was_met, now_met) {
                    (true, false) => broken = broken.saturating_add(1),
                    (false, true) => broken = broken.saturating_sub(1),
                    (true, true) | (false, false) => {}
                }
            }
        }
        if broken == 0 || broken >= started_broken {
            break;
        }
    }

    broken == 0
}

fn sweep_coordinate_seed(
    problem: &problem::MipProblem,
    base_boxes: &[domain::Bounds],
    free_cols: &[column::Id],
    values: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
    cancel: Option<&AtomicBool>,
) -> bool {
    let mut inc_rows = primal::IncrementalRows::new(problem, values, None);
    frame.record(clock::CounterFamily::Scan, inc_rows.setup_nnz.max(1));
    if inc_rows.viol_count() == 0 {
        return true;
    }
    let mut trials = Vec::with_capacity(12);
    for _pass in 0..3 {
        let mut improved = false;
        for &col_id in free_cols {
            if frame.is_expired() || primal::is_cancelled(cancel) || inc_rows.viol_count() == 0 {
                break;
            }
            let Some(b) = base_boxes.get(col_id.slot()).copied() else {
                continue;
            };
            let cur = values.get(col_id.slot()).copied().unwrap_or(b.lower());
            let mut best_cand = cur;
            let mut best_viols = inc_rows.viol_count();
            let mut best_pen = inc_rows.penalty();
            primal::collect_jump_trials(&inc_rows, col_id.slot(), cur, b, 6, &mut trials);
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
        if !improved
            || inc_rows.viol_count() == 0
            || frame.is_expired()
            || primal::is_cancelled(cancel)
        {
            break;
        }
    }

    inc_rows.viol_count() == 0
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
    if primal::count_violated_rows(problem, &partial)
        < primal::count_violated_rows(problem, &box_seed)
    {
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

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::model::{builder, column, level, row};
    use milp_lp::structure;

    use crate::config::types;
    use crate::primal::{self, rounding};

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
            rounding::RoundingRequest::new(&problem, &store, level::Id::new(0), &[], &[0.6, 0.4]);
        let r_out = rounding::Rounding::new().run(&r_req, &mut frame);
        assert!(matches!(r_out, primal::LpFreeOutcome::Candidate(_)));

        let sp_req = rounding::ShiftRequest::new(
            &problem,
            &store,
            level::Id::new(0),
            &[],
            &[0.5, 0.5],
            types::RapidStartSet::Extended,
        );
        let sp_out = rounding::ShiftPropagate::new().run(&sp_req, &mut frame);
        assert!(matches!(sp_out, primal::LpFreeOutcome::Candidate(_)));
    }
}
