//! Dense swap-remove index set and constraint evaluation stores backing
//! [`super::IncrementalRows`].

use milp_core::{clock, problem, util};
use milp_model::kernel::model;

use super::{RowFilterMode, range_exact_violation_i128, widened};

/// Dense `O(1)` insert/remove/contains index set over `0..universe`.
#[derive(Clone, Debug, Default)]
pub(crate) struct IndexedSet {
    items: Vec<usize>,
    pos: Vec<Option<usize>>,
}

impl IndexedSet {
    /// Creates an empty set able to track indices in `0..universe`.
    #[must_use]
    pub(crate) fn with_universe(universe: usize) -> Self {
        Self {
            items: Vec::new(),
            pos: vec![None; universe],
        }
    }

    /// Inserts `slot` in `O(1)` if absent and within universe bounds.
    pub(crate) fn insert(&mut self, slot: usize) {
        let Some(entry) = self.pos.get_mut(slot) else {
            return;
        };
        if entry.is_none() {
            *entry = Some(self.items.len());
            self.items.push(slot);
        }
    }

    /// Removes `slot` in `O(1)` via swap-remove if present.
    pub(crate) fn remove(&mut self, slot: usize) {
        let Some(idx) = self.pos.get(slot).copied().flatten() else {
            return;
        };
        if let Some(last) = self.items.last().copied() {
            if let Some(target) = self.items.get_mut(idx) {
                *target = last;
            }
            if let Some(last_pos) = self.pos.get_mut(last) {
                *last_pos = Some(idx);
            }
        }
        let _ = self.items.pop();
        if let Some(entry) = self.pos.get_mut(slot) {
            *entry = None;
        }
    }

    /// Sets membership of `slot` to `present` in `O(1)`.
    pub(crate) fn set(&mut self, slot: usize, present: bool) {
        if present {
            self.insert(slot);
        } else {
            self.remove(slot);
        }
    }

    /// Whether `slot` is present.
    #[must_use]
    pub(crate) fn contains(&self, slot: usize) -> bool {
        self.pos.get(slot).is_some_and(Option::is_some)
    }

    /// Returns the number of active elements.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns the dense slice of active indices.
    #[must_use]
    pub(crate) fn as_slice(&self) -> &[usize] {
        &self.items
    }
}

/// Inclusive activity bounds; `None` leaves a side open.
pub(super) type Bounds = (Option<i128>, Option<i128>);

/// Exact activity, overflow, range, and violated-set storage for linear rows.
#[derive(Clone, Debug)]
pub(crate) struct LinearEvalStore {
    /// Tracked rows; empty when all are.
    pub(crate) active: Vec<bool>,
    pub(crate) acts: Vec<i128>,
    pub(crate) overflowed: Vec<bool>,
    pub(crate) ranges: Vec<Bounds>,
    pub(crate) violated: IndexedSet,
}

impl LinearEvalStore {
    /// Evaluates the rows at `vals`. `None` when `frame` expires first.
    pub(super) fn build(
        km: &model::Model,
        vals: &[i64],
        mode: RowFilterMode,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let num_rows = km.num_linear();
        let is_filtered = mode == RowFilterMode::PureIntegerRows;
        let mut out = Self {
            active: vec![false; if is_filtered { num_rows } else { 0 }],
            acts: vec![0; num_rows],
            overflowed: vec![false; num_rows],
            ranges: Vec::with_capacity(num_rows),
            violated: IndexedSet::with_universe(num_rows),
        };
        // Dense per-row tables: activities, overflow flags, violated positions, and the
        // active filter when rows are restricted.
        let table_ops = num_rows
            .saturating_mul(3)
            .saturating_add(out.active.len())
            .max(1);
        frame.record(clock::CounterFamily::Scan, util::sat_u64(table_ops));

        for (slot, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.linear_terms(slot);
            frame.record(
                clock::CounterFamily::Scan,
                widened::row_eval_ops(terms.len()),
            );
            if is_filtered && !widened::terms_all_integer(km.columns(), terms) {
                out.ranges.push((None, None));
                continue;
            }
            if let Some(flag) = out.active.get_mut(slot) {
                *flag = true;
            }
            let eval = widened::eval_row(km, mode, row.range, terms, vals);
            out.ranges.push(eval.can_range);
            out.set(slot, eval.act, eval.overflowed);
        }

        Some(out)
    }

    /// Stores the activity of row `slot`; one that `overflowed` counts as violated.
    pub(super) fn set(&mut self, slot: usize, act: i128, overflowed: bool) {
        if let Some(stored) = self.acts.get_mut(slot) {
            *stored = act;
        }
        if let Some(flag) = self.overflowed.get_mut(slot) {
            *flag = overflowed;
        }
        let range = self.ranges.get(slot).copied().unwrap_or((None, None));
        self.violated.set(
            slot,
            overflowed || range_exact_violation_i128(range, act) > 0,
        );
    }
}

/// An indicator constraint at the current point.
#[derive(Clone, Copy, Debug)]
pub(super) struct IndicatorRow {
    pub(super) mode: problem::constraint::IndicatorMode,
    pub(super) lit_active: bool,
    /// Integer part of the payload activity, or `None` once it overflowed.
    pub(super) act: Option<i128>,
    pub(super) can_range: Bounds,
    pub(super) must_range: Option<Bounds>,
}

impl IndicatorRow {
    pub(super) fn new(ind: &model::IndicatorSpec, vals: &[i64], eval: &widened::RowEval) -> Self {
        let literal = vals.get(ind.literal.slot()).copied().unwrap_or(0);

        Self {
            mode: ind.mode,
            lit_active: ind.active_on.matches_i64(literal),
            act: (!eval.overflowed).then_some(eval.act),
            can_range: eval.can_range,
            must_range: eval.must_range,
        }
    }

    /// Whether the constraint is violated. An overflowed activity and unknown future
    /// [`problem::constraint::IndicatorMode`] variants fail closed as violated.
    pub(super) fn is_violated(&self) -> bool {
        let Some(act) = self.act else {
            return true;
        };
        let can_hold = range_exact_violation_i128(self.can_range, act) == 0;
        let must_hold = self
            .must_range
            .is_some_and(|range| range_exact_violation_i128(range, act) == 0);

        match self.mode {
            problem::constraint::IndicatorMode::If => self.lit_active && !can_hold,
            problem::constraint::IndicatorMode::OnlyIf => !self.lit_active && must_hold,
            problem::constraint::IndicatorMode::Iff => {
                (self.lit_active && !can_hold) || (!self.lit_active && must_hold)
            }
            _ => true,
        }
    }
}

/// Current state and violated set of the indicator constraints.
#[derive(Clone, Debug)]
pub(super) struct IndicatorEvalStore {
    /// `None` for constraints that are not tracked.
    pub(super) rows: Vec<Option<IndicatorRow>>,
    pub(super) violated: IndexedSet,
}

impl IndicatorEvalStore {
    /// Evaluates the constraints at `vals`. `None` when `frame` expires first.
    pub(super) fn build(
        km: &model::Model,
        vals: &[i64],
        mode: RowFilterMode,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let cols = km.columns();
        let mut out = Self {
            rows: vec![None; km.num_indicators()],
            violated: IndexedSet::with_universe(km.num_indicators()),
        };
        for (slot, ind) in km.indicators().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.indicator_terms(slot);
            frame.record(
                clock::CounterFamily::Scan,
                widened::row_eval_ops(terms.len().saturating_add(1)),
            );
            let is_tracked = mode != RowFilterMode::PureIntegerRows
                || (cols
                    .get(ind.literal.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
                    && widened::terms_all_integer(cols, terms));
            if is_tracked {
                let eval = widened::eval_row(km, mode, ind.range, terms, vals);
                out.set(slot, IndicatorRow::new(ind, vals, &eval));
            }
        }

        Some(out)
    }

    pub(super) fn get(&self, slot: usize) -> Option<IndicatorRow> {
        self.rows.get(slot).copied().flatten()
    }

    pub(super) fn set(&mut self, slot: usize, row: IndicatorRow) {
        self.violated.set(slot, row.is_violated());
        if let Some(stored) = self.rows.get_mut(slot) {
            *stored = Some(row);
        }
    }
}

/// Active one-count and violated-set storage for cardinality constraints.
#[derive(Clone, Debug)]
pub(super) struct CardEvalStore {
    pub(super) ones: Vec<i128>,
    pub(super) violated: IndexedSet,
}

impl CardEvalStore {
    /// Counts the constraints at `vals`. `None` when `frame` expires first.
    pub(super) fn build(
        km: &model::Model,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let mut out = Self {
            ones: vec![0; km.num_cardinalities()],
            violated: IndexedSet::with_universe(km.num_cardinalities()),
        };
        for (slot, card) in km.cardinalities().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let members = km.cardinality_columns(slot);
            frame.record(
                clock::CounterFamily::Scan,
                util::sat_u64(members.len().div_ceil(8).max(1)),
            );
            out.set(slot, card, widened::count_ones(members, vals));
        }

        Some(out)
    }

    pub(super) fn set(&mut self, slot: usize, card: &model::CardinalitySpec, ones: i128) {
        if let Some(stored) = self.ones.get_mut(slot) {
            *stored = ones;
        }
        self.violated
            .set(slot, widened::cardinality_excess(card, ones) > 0);
    }
}
