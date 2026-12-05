//! Exact `i128` row min/max activity maintenance and deterministic domain propagation.
//!
//! # References
//!
//! - A. L. Brearley, G. Mitra, H. P. Williams (1975). Analysis of mathematical programming
//!   problems prior to applying the simplex algorithm. Mathematical Programming 8(1):54-83.
//! - Tobias Achterberg (2007). Constraint Integer Programming. PhD thesis, Technische Universität
//!   Berlin. Published by Cuvillier, Göttingen, 2009.

use std::collections::BTreeSet;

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

#[derive(Clone, Copy, Debug)]
struct TrailEntry {
    slot: usize,
    previous: row_activity::ColBox,
}

/// Deterministic `i128` activity propagator with variable-indexed watch lists over
/// [`problem::MipProblem`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ActivityPropagator<'p> {
    problem: &'p problem::MipProblem,
    watch: lists::WatchLists<(usize, i64)>,
    boxes: Vec<row_activity::ColBox>,
    activities: Vec<row_activity::RowActivity>,
    queue: BTreeSet<usize>,
    trail: Vec<TrailEntry>,
}

impl<'p> ActivityPropagator<'p> {
    /// Initializes an [`ActivityPropagator`] over `problem`'s column bounds and rows.
    #[must_use]
    pub fn new(problem: &'p problem::MipProblem) -> Self {
        let boxes: Vec<row_activity::ColBox> = problem
            .columns()
            .iter()
            .map(|(_, col)| row_activity::ColBox::from_column(col))
            .collect();

        Self::assemble(problem, boxes)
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

        Self::assemble(problem, boxes)
    }

    fn assemble(problem: &'p problem::MipProblem, boxes: Vec<row_activity::ColBox>) -> Self {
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
        let queue: BTreeSet<usize> = (0..problem.rows().len()).collect();

        Self {
            problem,
            watch,
            boxes,
            activities,
            queue,
            trail: Vec::new(),
        }
    }

    /// Returns the variable-indexed watch lists mapping column slots to `(row_slot, coeff)`.
    #[must_use]
    pub const fn watch_lists(&self) -> &lists::WatchLists<(usize, i64)> {
        &self.watch
    }

    /// Returns the current [`row_activity::RowActivity`] for row `row_slot`, if in range.
    #[must_use]
    pub fn row_activity(&self, row_slot: usize) -> Option<row_activity::RowActivity> {
        self.activities.get(row_slot).copied()
    }

    /// Returns the currently active `(lower, upper)` endpoints for `column`.
    #[must_use]
    pub fn bounds(&self, column: model_col::Id) -> Option<(domain::Endpoint, domain::Endpoint)> {
        self.boxes.get(column.slot()).map(|b| (b.lower, b.upper))
    }

    /// Captures a reversible [`ActivityMark`] on the bound trail.
    #[must_use]
    pub fn mark(&self) -> ActivityMark {
        ActivityMark {
            trail_len: self.trail.len(),
        }
    }

    /// Rewinds all bound tightenings made since `mark` and restores exact row activities.
    pub fn undo(&mut self, mark: ActivityMark) {
        while self.trail.len() > mark.trail_len {
            let Some(entry) = self.trail.pop() else {
                break;
            };
            self.set_box(entry.slot, entry.previous);
        }
        self.queue.clear();
    }

    /// Tightens one side of `column` to `value` and schedules incident rows for propagation.
    pub fn tighten(
        &mut self,
        column: model_col::Id,
        side: domain::Side,
        value: i64,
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

        self.trail.push(TrailEntry {
            slot: column.slot(),
            previous: current,
        });
        self.set_box(column.slot(), next);
        for &(row_slot, _) in self.watch.get(column.slot()) {
            self.queue.insert(row_slot);
        }

        PropagationVerdict::Holds
    }

    /// Runs deterministic fixpoint activity propagation up to `max_entries` scanned nonzeros,
    /// recording work into `clock`.
    pub fn propagate(
        &mut self,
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
            let Some(row) = self.problem.rows().get(row_id) else {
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

            let check_hi = row_hi.filter(|_| act.free_min <= 1);
            let check_lo = row_lo.filter(|_| act.free_max <= 1);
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
                        && self.apply_implied(col, coeff, slack, RowSide::AtMost, cbox.integrality)
                            == PropagationVerdict::Empty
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
                        && self.apply_implied(col, coeff, slack, RowSide::AtLeast, cbox.integrality)
                            == PropagationVerdict::Empty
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
        col: model_col::Id,
        coeff: i64,
        rhs: i128,
        row_side: RowSide,
        integrality: model_col::Integrality,
    ) -> PropagationVerdict {
        // Upper row: coeff * x <= rhs; Lower row: coeff * x >= rhs.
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
        // Integer columns round inward to shrink the lattice; continuous columns must round
        // outward so no feasible non-integer value is ever cut off by integer `domain::Bounds`.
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

        self.tighten(col, side, bound)
    }

    fn set_box(&mut self, slot: usize, next: row_activity::ColBox) {
        let Some(prev) = self.boxes.get(slot).copied() else {
            return;
        };
        if let Some(dst) = self.boxes.get_mut(slot) {
            *dst = next;
        }
        for &(row_slot, coeff) in self.watch.get(slot) {
            if let Some(act) = self.activities.get_mut(row_slot)
                && !act.update_term(coeff, prev, next)
                && let Some(row_id) = u32::try_from(row_slot).ok().map(model_row::Id::new)
                && let Some(row) = self.problem.rows().get(row_id)
            {
                *act = row_activity::RowActivity::compute(row.terms(), &self.boxes);
            }
        }
    }
}
