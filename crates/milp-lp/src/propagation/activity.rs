//! Exact `i128` row min/max activity maintenance and deterministic domain propagation.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::model::{column as model_col, problem, row as model_row};
use milp_core::{clock, domain};

use crate::propagation::{lists, row_activity};

/// Outcome of running activity-based bound propagation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PropagationVerdict {
    /// All active rows remain satisfiable over current column intervals.
    Holds,
    /// At least one variable interval became empty or a row activity range became infeasible.
    Empty,
}

/// Reversible checkpoint on [`ActivityPropagator`]'s trail.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivityMark {
    trail_len: usize,
}

#[derive(Clone, Copy)]
enum RowSide {
    AtMost,
    AtLeast,
}

/// Bound tightening event produced by [`ActivityPropagator::propagate`] with its causing row.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PropagatedBound {
    /// Tightened column identifier.
    pub column: model_col::Id,
    /// Tightened bound side.
    pub side: domain::Side,
    /// Tightened exact integer bound value.
    pub value: i64,
    /// Problem row that implied this tightening.
    pub row: model_row::Id,
}

impl PropagatedBound {
    /// Creates a [`PropagatedBound`] record.
    #[must_use]
    pub const fn new(
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        row: model_row::Id,
    ) -> Self {
        Self {
            column,
            side,
            value,
            row,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct TrailEntry {
    slot: usize,
    previous: row_activity::ColBox,
    event: Option<PropagatedBound>,
}

#[derive(Clone, Debug)]
struct ActivityState {
    watch: lists::WatchLists<(usize, i64)>,
    boxes: Vec<row_activity::ColBox>,
    activities: Vec<row_activity::RowActivity>,
    max_spreads: Vec<Option<i128>>,
    queue: BTreeSet<usize>,
    trail: Vec<TrailEntry>,
}

/// Deterministic `i128` activity propagator with variable-indexed watch lists over
/// [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ActivityPropagator<'p> {
    problem: &'p problem::MipProblem,
    state: ActivityState,
}

/// Owned reusable `i128` activity propagator holding an `Arc` handle to [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct OwnedActivityPropagator {
    problem: Arc<problem::MipProblem>,
    state: ActivityState,
}

impl OwnedActivityPropagator {
    /// Initializes an [`OwnedActivityPropagator`] over `problem` with an empty propagation queue.
    #[must_use]
    pub fn from_problem(problem: Arc<problem::MipProblem>) -> Self {
        let mut state =
            ActivityState::assemble(&problem, ActivityState::boxes_from_problem(&problem));
        state.queue.clear();

        Self { problem, state }
    }

    /// Schedules all rows in `problem` for an initial root fixpoint propagation sweep.
    pub fn enqueue_all(&mut self) {
        self.state.queue.extend(0..self.problem.rows().len());
    }

    /// Returns the currently active `(lower, upper)` endpoints for `column`.
    #[must_use]
    pub fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.state.bounds(column)
    }

    /// Returns all row-justified bound tightenings recorded since the last `mark` / `undo`.
    #[must_use]
    pub fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.state.propagated_bounds()
    }

    /// Captures a reversible [`ActivityMark`] on the bound trail.
    #[must_use]
    pub fn mark(&self) -> ActivityMark {
        self.state.mark()
    }

    /// Rewinds all bound tightenings made since `mark` and restores exact row activities.
    pub fn undo(&mut self, mark: ActivityMark) {
        self.state.undo(&self.problem, mark);
    }

    /// Tightens one side of `column` to `value` and schedules incident rows for propagation.
    pub fn tighten(
        &mut self,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
    ) -> PropagationVerdict {
        self.state
            .tighten_with_reason(&self.problem, column, side, value, None)
    }

    /// Runs deterministic fixpoint activity propagation up to `max_entries` scanned nonzeros.
    pub fn propagate(
        &mut self,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        self.state.propagate(&self.problem, max_entries, clock)
    }
}

impl<'p> ActivityPropagator<'p> {
    /// Initializes an [`ActivityPropagator`] over `problem`'s column bounds and rows.
    #[must_use]
    pub fn new(problem: &'p problem::MipProblem) -> Self {
        let boxes = ActivityState::boxes_from_problem(problem);

        Self {
            problem,
            state: ActivityState::assemble(problem, boxes),
        }
    }

    /// Initializes an [`ActivityPropagator`] over `problem` using explicit initial `bounds`.
    #[must_use]
    pub fn with_bounds(problem: &'p problem::MipProblem, bounds: &[domain::Bounds]) -> Self {
        let boxes: Vec<row_activity::ColBox> = problem
            .columns()
            .iter()
            .enumerate()
            .map(|(slot, (_, col))| {
                bounds.get(slot).copied().map_or_else(
                    || row_activity::ColBox::from_column(col),
                    |b| row_activity::ColBox::from_bounds(b, col.integrality()),
                )
            })
            .collect();

        Self {
            problem,
            state: ActivityState::assemble(problem, boxes),
        }
    }

    /// Returns the variable-indexed watch lists mapping column slots to `(row_slot, coeff)`.
    #[must_use]
    pub const fn watch_lists(&self) -> &lists::WatchLists<(usize, i64)> {
        &self.state.watch
    }

    /// Returns the current [`row_activity::RowActivity`] for row `row_slot`, if in range.
    #[must_use]
    pub fn row_activity(&self, row_slot: usize) -> Option<row_activity::RowActivity> {
        self.state.activities.get(row_slot).copied()
    }

    /// Returns the currently active `(lower, upper)` endpoints for `column`.
    #[must_use]
    pub fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.state.bounds(column)
    }

    /// Returns all row-justified bound tightenings recorded since initialization or the last `undo`,
    /// in chronological propagation order.
    #[must_use]
    pub fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.state.propagated_bounds()
    }

    /// Captures a reversible [`ActivityMark`] on the bound trail.
    #[must_use]
    pub fn mark(&self) -> ActivityMark {
        self.state.mark()
    }

    /// Rewinds all bound tightenings made since `mark` and restores exact row activities.
    pub fn undo(&mut self, mark: ActivityMark) {
        self.state.undo(self.problem, mark);
    }

    /// Tightens one side of `column` to `value` and schedules incident rows for propagation.
    pub fn tighten(
        &mut self,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
    ) -> PropagationVerdict {
        self.state
            .tighten_with_reason(self.problem, column, side, value, None)
    }

    /// Runs deterministic fixpoint activity propagation up to `max_entries` scanned nonzeros,
    /// recording work into `clock`.
    pub fn propagate(
        &mut self,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        self.state.propagate(self.problem, max_entries, clock)
    }
}

impl ActivityState {
    fn boxes_from_problem(problem: &problem::MipProblem) -> Vec<row_activity::ColBox> {
        problem
            .columns()
            .iter()
            .map(|(_, col)| row_activity::ColBox::from_column(col))
            .collect()
    }

    fn assemble(problem: &problem::MipProblem, boxes: Vec<row_activity::ColBox>) -> Self {
        let watch = lists::WatchLists::build(problem.columns().len(), || {
            problem.rows().iter().flat_map(|(r_id, row)| {
                row.terms()
                    .iter()
                    .map(move |&(col, coeff)| (col.slot(), (r_id.slot(), coeff)))
            })
        });
        let activities: Vec<row_activity::RowActivity> = problem
            .rows()
            .iter()
            .map(|(_, row)| row_activity::RowActivity::compute(row.terms(), &boxes))
            .collect();
        let max_spreads: Vec<Option<i128>> = problem
            .rows()
            .iter()
            .map(|(_, row)| {
                let mut best: Option<i128> = Some(0);
                for &(col, coeff) in row.terms() {
                    if coeff == 0 {
                        continue;
                    }
                    let &cbox = boxes.get(col.slot())?;
                    let (lo, hi) = row_activity::RowActivity::term_ends(coeff, cbox);
                    let (Some(lo), Some(hi)) = (lo, hi) else {
                        return None;
                    };
                    let spread = hi.checked_sub(lo)?;
                    if let Some(cur) = best {
                        best = Some(cur.max(spread));
                    }
                }
                best
            })
            .collect();
        let queue: BTreeSet<usize> = (0..problem.rows().len()).collect();

        Self {
            watch,
            boxes,
            activities,
            max_spreads,
            queue,
            trail: Vec::new(),
        }
    }

    fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.boxes.get(column.slot()).map(|b| (b.lower, b.upper))
    }

    fn propagated_bounds(&self) -> Vec<PropagatedBound> {
        self.trail.iter().filter_map(|e| e.event).collect()
    }

    fn mark(&self) -> ActivityMark {
        ActivityMark {
            trail_len: self.trail.len(),
        }
    }

    fn undo(&mut self, problem: &problem::MipProblem, mark: ActivityMark) {
        while self.trail.len() > mark.trail_len {
            let Some(entry) = self.trail.pop() else {
                break;
            };
            self.set_box(problem, entry.slot, entry.previous);
        }
        self.queue.clear();
    }

    fn tighten_with_reason(
        &mut self,
        problem: &problem::MipProblem,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
        reason: Option<model_row::Id>,
    ) -> PropagationVerdict {
        let Some(current) = self.boxes.get(column.slot()).copied() else {
            return PropagationVerdict::Holds;
        };
        if !domain::Bounds::admits(i128::from(value)) {
            return PropagationVerdict::Empty;
        }
        let next = match side {
            domain::Side::Lower => {
                if current.lower.finite().is_some_and(|lo| value <= lo) {
                    return PropagationVerdict::Holds;
                }
                if current.upper.finite().is_some_and(|hi| value > hi) {
                    return PropagationVerdict::Empty;
                }
                row_activity::ColBox {
                    lower: domain::Endpoint::Finite(value),
                    ..current
                }
            }
            domain::Side::Upper => {
                if current.upper.finite().is_some_and(|hi| value >= hi) {
                    return PropagationVerdict::Holds;
                }
                if current.lower.finite().is_some_and(|lo| value < lo) {
                    return PropagationVerdict::Empty;
                }
                row_activity::ColBox {
                    upper: domain::Endpoint::Finite(value),
                    ..current
                }
            }
        };

        let event = reason.map(|row| PropagatedBound::new(column, side, value, row));
        self.trail.push(TrailEntry {
            slot: column.slot(),
            previous: current,
            event,
        });
        self.set_box(problem, column.slot(), next);
        for &(row_slot, _) in self.watch.get(column.slot()) {
            self.queue.insert(row_slot);
        }

        PropagationVerdict::Holds
    }

    fn propagate(
        &mut self,
        problem: &problem::MipProblem,
        max_entries: u64,
        clock: &mut clock::WorkClock,
    ) -> PropagationVerdict {
        let mut scanned = 0_u64;
        while let Some(row_slot) = self.queue.pop_first() {
            if scanned >= max_entries {
                break;
            }
            let Some(row_id) = u32::try_from(row_slot).ok().map(model_row::Id::new) else {
                continue;
            };
            let Some(row) = problem.rows().get(row_id) else {
                continue;
            };
            let Some(act) = self.activities.get(row_slot).copied() else {
                continue;
            };
            if act.overflow_terms > 0 {
                continue;
            }
            let (row_lo, row_hi) = row.bounds();
            if act.free_min == 0 && row_hi.is_some_and(|u| act.min_finite > i128::from(u)) {
                return PropagationVerdict::Empty;
            }
            if act.free_max == 0 && row_lo.is_some_and(|l| act.max_finite < i128::from(l)) {
                return PropagationVerdict::Empty;
            }

            let max_sp = self.max_spreads.get(row_slot).copied().flatten();
            let check_hi = row_hi.filter(|&u| {
                act.free_min <= 1
                    && (act.free_max > 0 || act.max_finite > i128::from(u))
                    && (act.free_min > 0
                        || max_sp
                            .is_none_or(|ms| i128::from(u).saturating_sub(act.min_finite) < ms))
            });
            let check_lo = row_lo.filter(|&l| {
                act.free_max <= 1
                    && (act.free_min > 0 || act.min_finite < i128::from(l))
                    && (act.free_max > 0
                        || max_sp
                            .is_none_or(|ms| act.max_finite.saturating_sub(i128::from(l)) < ms))
            });
            if check_hi.is_none() && check_lo.is_none() {
                continue;
            }

            let term_count = u64::try_from(row.terms().len()).unwrap_or(u64::MAX);
            scanned = scanned.saturating_add(term_count);
            clock.record(clock::CounterFamily::Propagation, term_count);

            for &(col, coeff) in row.terms() {
                if coeff == 0 {
                    continue;
                }
                let Some(cbox) = self.boxes.get(col.slot()).copied() else {
                    continue;
                };
                let (term_lo, term_hi) = row_activity::RowActivity::term_ends(coeff, cbox);
                if let Some(hi) = check_hi {
                    let rest_min = match (act.free_min, term_lo) {
                        (0, Some(v)) => act.min_finite.checked_sub(v),
                        (1, None) => Some(act.min_finite),
                        _ => None,
                    };
                    if let Some(rm) = rest_min
                        && let Some(slack) = i128::from(hi).checked_sub(rm)
                        && self.apply_implied(
                            problem,
                            col,
                            coeff,
                            (slack, RowSide::AtMost),
                            cbox.integrality,
                            row_id,
                        ) == PropagationVerdict::Empty
                    {
                        return PropagationVerdict::Empty;
                    }
                }
                if let Some(lo) = check_lo {
                    let rest_max = match (act.free_max, term_hi) {
                        (0, Some(v)) => act.max_finite.checked_sub(v),
                        (1, None) => Some(act.max_finite),
                        _ => None,
                    };
                    if let Some(rm) = rest_max
                        && let Some(slack) = i128::from(lo).checked_sub(rm)
                        && self.apply_implied(
                            problem,
                            col,
                            coeff,
                            (slack, RowSide::AtLeast),
                            cbox.integrality,
                            row_id,
                        ) == PropagationVerdict::Empty
                    {
                        return PropagationVerdict::Empty;
                    }
                }
            }
        }

        PropagationVerdict::Holds
    }

    fn apply_implied(
        &mut self,
        problem: &problem::MipProblem,
        col: model_col::Id,
        coeff: i64,
        slack: (i128, RowSide),
        integrality: model_col::Integrality,
        row_id: model_row::Id,
    ) -> PropagationVerdict {
        let (rhs, row_side) = slack;
        let a = i128::from(coeff);
        let tighten_upper = match row_side {
            RowSide::AtMost => a > 0,
            RowSide::AtLeast => a < 0,
        };
        let abs_a = a.unsigned_abs();
        let Some(num) = (match (row_side, a > 0) {
            (RowSide::AtMost, true) | (RowSide::AtLeast, true) => Some(rhs),
            (RowSide::AtMost, false) | (RowSide::AtLeast, false) => rhs.checked_neg(),
        }) else {
            return PropagationVerdict::Holds;
        };
        let Ok(d) = i128::try_from(abs_a) else {
            return PropagationVerdict::Holds;
        };
        let round_up = tighten_upper ^ (integrality == model_col::Integrality::Integer);
        let q = num.div_euclid(d);
        let r = num.rem_euclid(d);
        let Some(implied_i128) = (if round_up && r > 0 {
            q.checked_add(1)
        } else {
            Some(q)
        }) else {
            return PropagationVerdict::Holds;
        };
        let Ok(bound) = i64::try_from(implied_i128) else {
            return PropagationVerdict::Holds;
        };
        if !domain::Bounds::admits(i128::from(bound)) {
            return PropagationVerdict::Holds;
        }
        let side = if tighten_upper {
            domain::Side::Upper
        } else {
            domain::Side::Lower
        };

        self.tighten_with_reason(problem, col, side, bound, Some(row_id))
    }

    fn set_box(&mut self, problem: &problem::MipProblem, slot: usize, next: row_activity::ColBox) {
        let Some(prev) = self.boxes.get(slot).copied() else {
            return;
        };
        if let Some(dst) = self.boxes.get_mut(slot) {
            *dst = next;
        }
        self.update_activities(problem, slot, prev, next);
    }

    fn update_activities(
        &mut self,
        problem: &problem::MipProblem,
        slot: usize,
        prev: row_activity::ColBox,
        next: row_activity::ColBox,
    ) {
        for &(row_slot, coeff) in self.watch.get(slot) {
            if let Some(act) = self.activities.get_mut(row_slot)
                && !act.update_term(coeff, prev, next)
                && let Some(row_id) = u32::try_from(row_slot).ok().map(model_row::Id::new)
                && let Some(row) = problem.rows().get(row_id)
            {
                *act = row_activity::RowActivity::compute(row.terms(), &self.boxes);
            }
        }
    }
}
