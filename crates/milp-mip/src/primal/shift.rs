//! Multi-start shift-and-propagate constructive heuristic.

use std::cmp::Ordering;
use std::sync::atomic::AtomicBool;

use num_traits::ToPrimitive as _;

use milp_core::model::{column, level, problem};
use milp_core::space::point;
use milp_core::{clock, domain};
use milp_lp::{propagation, structure};

use crate::config::types;
use crate::node::candidate;
use crate::primal::{self, rounding};

const SHIFT_MAX_BACKTRACKS: usize = 16;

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
            if frame.is_expired() || clock::CancelToken::flag_cancelled(req.cancel) {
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

            let column_order = if kind == ShiftStartKind::LpConfidence {
                ShiftColumnOrder::Confidence
            } else {
                ShiftColumnOrder::Standard
            };
            if let Some(pt) = self.run_single_start(
                req,
                &base_boxes,
                &costs,
                init_vals,
                (column_order, max_stack),
                frame,
            ) {
                return primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(pt),
                );
            }
        }

        if clock::CancelToken::flag_cancelled(req.cancel) {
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
        (column_order, max_stack): (ShiftColumnOrder, usize),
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
            if frame.is_expired() || clock::CancelToken::flag_cancelled(cancel) {
                return None;
            }

            let chosen =
                select_shift_column(problem, &prop, &work_vals, relaxed, column_order, frame);
            let Some(col) = chosen else {
                if let primal::LpFreeOutcome::Candidate(
                    candidate::CandidatePoint::ReducedIntegral(pt),
                ) = rounding::build_integral_outcome(problem, &prop)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftColumnOrder {
    Standard,
    Confidence,
}

fn select_shift_column(
    problem: &problem::MipProblem,
    prop: &propagation::activity::ActivityPropagator<'_>,
    values: &[i64],
    relaxed: &[f64],
    column_order: ShiftColumnOrder,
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
            Some((bc, bf, bw)) => match column_order {
                ShiftColumnOrder::Confidence => match frac.total_cmp(&bf) {
                    Ordering::Less => true,
                    Ordering::Equal => width < bw || (width == bw && col_id < bc),
                    Ordering::Greater => false,
                },
                ShiftColumnOrder::Standard => match bf.total_cmp(&frac) {
                    Ordering::Less => true,
                    Ordering::Equal => width > bw || (width == bw && col_id < bc),
                    Ordering::Greater => false,
                },
            },
        };
        if replace {
            best = Some((col_id, frac, width));
        }
    }

    best.map(|(c, _, _)| c)
}
