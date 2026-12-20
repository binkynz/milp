//! Metered sparse `O(deg)` exact activity and violation evaluator across
//! linear, native indicator, and cardinality constraints.
//!
//! Tracks active violated constraint indices in `O(1)` dense swap-remove lists
//! so local search and rounding heuristics never scan satisfied rows when
//! evaluating single-column perturbations.

use milp_core::{clock, domain, problem};
use milp_model::kernel::model;

/// Evaluates exact linear row violation at `i128` activity `act` (`0` if inside `range`).
#[must_use]
pub fn row_exact_violation_i128(range: domain::Range, act: i128) -> u128 {
    let (lo, hi) = range.bounds();

    range_exact_violation_i128((lo.map(i128::from), hi.map(i128::from)), act)
}

/// Evaluates exact `(lo, hi)` `i128` interval violation at `act` (`0` if inside `[lo, hi]`).
#[must_use]
pub fn range_exact_violation_i128(range: (Option<i128>, Option<i128>), act: i128) -> u128 {
    let (lo, hi) = range;
    if let Some(l) = lo
        && act < l
    {
        return l.abs_diff(act);
    }
    if let Some(u) = hi
        && act > u
    {
        return act.abs_diff(u);
    }

    0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowFilterMode {
    AllColumns,
    WidenedContinuous,
    PureIntegerRows,
}

/// Metered sparse `O(deg)` exact activity and violation tracker over linear,
/// indicator, and cardinality constraints in a [`model::Model`].
#[derive(Clone, Debug)]
pub struct IncrementalRows {
    mode: RowFilterMode,
    active_linear: Vec<bool>,
    acts: Vec<i128>,
    overflowed: Vec<bool>,
    ranges: Vec<(Option<i128>, Option<i128>)>,
    active_ind: Vec<bool>,
    ind_acts: Vec<i128>,
    ind_overflowed: Vec<bool>,
    ind_can_ranges: Vec<(Option<i128>, Option<i128>)>,
    ind_must_ranges: Vec<Option<(Option<i128>, Option<i128>)>>,
    ind_lit_active: Vec<bool>,
    card_ones: Vec<i128>,
    violated_linear: Vec<usize>,
    violated_linear_pos: Vec<Option<usize>>,
    violated_indicators: Vec<usize>,
    violated_ind_pos: Vec<Option<usize>>,
    violated_cards: Vec<usize>,
    violated_card_pos: Vec<Option<usize>>,
    has_active_constraints: bool,
}

impl IncrementalRows {
    /// Initializes exact activities for all linear, indicator, and cardinality
    /// constraints at `vals`, metering setup scans on `frame`. Returns `None` if
    /// `frame` expires mid-construction.
    #[must_use]
    pub fn from_model(
        km: &model::Model,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        Self::build_from_model(km, vals, RowFilterMode::AllColumns, frame)
    }

    /// Initializes integer-only linear and indicator payload activities at `vals`
    /// while widening each constraint's bounds by the exact min/max contribution
    /// interval of continuous columns, so MILP local search tracks true
    /// integer-projection feasibility before LP continuous completion.
    #[must_use]
    pub fn from_model_widened_continuous(
        km: &model::Model,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        Self::build_from_model(km, vals, RowFilterMode::WidenedContinuous, frame)
    }

    /// Initializes exact activities over pure-integer linear rows, integer-scoped
    /// indicators, and native cardinalities, skipping constraints that reference
    /// continuous columns so integer skeletons proceed to continuous LP completion.
    #[must_use]
    pub fn from_model_pure_integer(
        km: &model::Model,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        Self::build_from_model(km, vals, RowFilterMode::PureIntegerRows, frame)
    }

    fn build_from_model(
        km: &model::Model,
        vals: &[i64],
        mode: RowFilterMode,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let cols = km.columns();
        let num_lin = km.num_linear();
        let num_ind = km.num_indicators();
        let num_card = km.num_cardinalities();

        let mut active_linear = if mode == RowFilterMode::PureIntegerRows {
            vec![false; num_lin]
        } else {
            Vec::new()
        };
        let mut acts = vec![0_i128; num_lin];
        let mut overflowed = vec![false; num_lin];
        let mut ranges = Vec::with_capacity(num_lin);
        let mut violated_linear = Vec::new();
        let mut violated_linear_pos = vec![None; num_lin];
        let mut has_active_constraints = mode != RowFilterMode::PureIntegerRows || num_card > 0;
        // Dense per-row tables: activities, overflow flags, violated positions, and the
        // active filter when rows are restricted.
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(
                num_lin
                    .saturating_mul(3)
                    .saturating_add(active_linear.len())
                    .max(1),
            )
            .unwrap_or(u64::MAX),
        );

        for (slot, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.linear_terms(slot);
            frame.record(clock::CounterFamily::Scan, row_eval_ops(terms.len()));
            if mode == RowFilterMode::PureIntegerRows && !terms_all_integer(cols, terms) {
                ranges.push((None, None));
                continue;
            }
            has_active_constraints = true;
            if let Some(flag) = active_linear.get_mut(slot) {
                *flag = true;
            }
            let (eff_range, sum, ovf) = if mode == RowFilterMode::WidenedContinuous {
                let (widened, sum, ovf) = eval_widened_terms(km, row.range, terms, vals);
                (widened.can_range, sum, ovf)
            } else {
                let (lo, hi) = row.range.bounds();
                let (sum, ovf) = eval_terms_checked(terms, vals);
                ((lo.map(i128::from), hi.map(i128::from)), sum, ovf)
            };
            ranges.push(eff_range);
            if let Some(slot_ref) = acts.get_mut(slot) {
                *slot_ref = sum;
            }
            if let Some(ovf_ref) = overflowed.get_mut(slot) {
                *ovf_ref = ovf;
            }
            let viol = if ovf {
                1
            } else {
                range_exact_violation_i128(eff_range, sum)
            };
            if viol > 0 {
                if let Some(pos) = violated_linear_pos.get_mut(slot) {
                    *pos = Some(violated_linear.len());
                }
                violated_linear.push(slot);
            }
        }

        let mut active_ind = if mode == RowFilterMode::PureIntegerRows {
            vec![false; num_ind]
        } else {
            Vec::new()
        };
        let mut ind_acts = vec![0_i128; num_ind];
        let mut ind_overflowed = vec![false; num_ind];
        let mut ind_can_ranges = Vec::with_capacity(num_ind);
        let mut ind_must_ranges = Vec::with_capacity(num_ind);
        let mut ind_lit_active = vec![false; num_ind];
        let mut violated_indicators = Vec::new();
        let mut violated_ind_pos = vec![None; num_ind];
        for (slot, ind) in km.indicators().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.indicator_terms(slot);
            frame.record(
                clock::CounterFamily::Scan,
                row_eval_ops(terms.len().saturating_add(1)),
            );
            if mode == RowFilterMode::PureIntegerRows {
                let lit_int = cols
                    .get(ind.literal.slot())
                    .is_some_and(|c| c.integrality == problem::column::Integrality::Integer);
                if !lit_int || !terms_all_integer(cols, terms) {
                    ind_can_ranges.push((None, None));
                    ind_must_ranges.push(None);
                    continue;
                }
                has_active_constraints = true;
                if let Some(flag) = active_ind.get_mut(slot) {
                    *flag = true;
                }
            }
            let (widened, sum, ovf) = if mode == RowFilterMode::WidenedContinuous {
                eval_widened_terms(km, ind.range, terms, vals)
            } else {
                let (lo, hi) = ind.range.bounds();
                let exact = (lo.map(i128::from), hi.map(i128::from));
                let (sum, ovf) = eval_terms_checked(terms, vals);
                (
                    WidenedRangeInfo {
                        can_range: exact,
                        must_range: Some(exact),
                    },
                    sum,
                    ovf,
                )
            };
            ind_can_ranges.push(widened.can_range);
            ind_must_ranges.push(widened.must_range);
            if let Some(a) = ind_acts.get_mut(slot) {
                *a = sum;
            }
            if let Some(o) = ind_overflowed.get_mut(slot) {
                *o = ovf;
            }
            let lit_v = vals.get(ind.literal.slot()).copied().unwrap_or(0);
            let lit_active = ind.active_on.matches_i64(lit_v);
            if let Some(la) = ind_lit_active.get_mut(slot) {
                *la = lit_active;
            }
            if indicator_violated_at(
                ind.mode,
                lit_active,
                sum,
                ovf,
                widened.can_range,
                widened.must_range,
            ) {
                if let Some(pos) = violated_ind_pos.get_mut(slot) {
                    *pos = Some(violated_indicators.len());
                }
                violated_indicators.push(slot);
            }
        }

        let mut card_ones = vec![0_i128; num_card];
        let mut violated_cards = Vec::new();
        let mut violated_card_pos = vec![None; num_card];
        for (slot, card) in km.cardinalities().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let cols = km.cardinality_columns(slot);
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(cols.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let mut ones = 0_i128;
            for c in cols {
                ones = ones.saturating_add(i128::from(vals.get(c.slot()).copied().unwrap_or(0)));
            }
            if let Some(o) = card_ones.get_mut(slot) {
                *o = ones;
            }
            if Self::card_violated(card, ones) {
                if let Some(pos) = violated_card_pos.get_mut(slot) {
                    *pos = Some(violated_cards.len());
                }
                violated_cards.push(slot);
            }
        }

        Some(Self {
            mode,
            active_linear,
            acts,
            overflowed,
            ranges,
            active_ind,
            ind_acts,
            ind_overflowed,
            ind_can_ranges,
            ind_must_ranges,
            ind_lit_active,
            card_ones,
            violated_linear,
            violated_linear_pos,
            violated_indicators,
            violated_ind_pos,
            violated_cards,
            violated_card_pos,
            has_active_constraints,
        })
    }

    /// Returns `true` when at least one constraint is tracked under the active filter mode.
    #[must_use]
    pub fn has_active_constraints(&self) -> bool {
        self.has_active_constraints
    }

    /// Returns `true` when linear row `row_slot` is tracked under the active filter mode.
    #[must_use]
    pub fn is_linear_active(&self, row_slot: usize) -> bool {
        if self.mode != RowFilterMode::PureIntegerRows {
            return row_slot < self.acts.len();
        }

        self.active_linear.get(row_slot).copied().unwrap_or(false)
    }

    /// Returns `true` when indicator `ind_slot` is tracked under the active filter mode.
    #[must_use]
    pub fn is_indicator_active(&self, ind_slot: usize) -> bool {
        if self.mode != RowFilterMode::PureIntegerRows {
            return ind_slot < self.ind_acts.len();
        }

        self.active_ind.get(ind_slot).copied().unwrap_or(false)
    }

    /// Returns total violated constraints across linear, indicator, and cardinality rows.
    #[must_use]
    pub fn total_violated(&self) -> usize {
        self.violated_linear.len() + self.violated_indicators.len() + self.violated_cards.len()
    }

    /// Returns `true` when every tracked constraint holds without violation.
    #[must_use]
    pub fn is_all_satisfied(&self) -> bool {
        self.total_violated() == 0
    }

    /// Returns active violated linear row indices in `O(1)`.
    #[must_use]
    pub fn violated_linear_rows(&self) -> &[usize] {
        &self.violated_linear
    }

    /// Returns active violated indicator constraint indices in `O(1)`.
    #[must_use]
    pub fn violated_indicator_rows(&self) -> &[usize] {
        &self.violated_indicators
    }

    /// Returns active violated cardinality constraint indices in `O(1)`.
    #[must_use]
    pub fn violated_cardinality_rows(&self) -> &[usize] {
        &self.violated_cards
    }

    /// Returns linear row activity at `row_slot` if active and tracked without `i128` overflow.
    #[must_use]
    pub fn linear_activity(&self, row_slot: usize) -> Option<i128> {
        if !self.is_linear_active(row_slot)
            || self.overflowed.get(row_slot).copied().unwrap_or(true)
        {
            return None;
        }

        self.acts.get(row_slot).copied()
    }

    /// Returns the active `(lower, upper)` `i128` range bounds evaluated for linear row `row_slot`
    /// (widened by continuous variable intervals when constructed via
    /// [`Self::from_model_widened_continuous`]).
    #[must_use]
    pub fn linear_range(&self, row_slot: usize) -> (Option<i128>, Option<i128>) {
        self.ranges.get(row_slot).copied().unwrap_or((None, None))
    }

    /// Returns exact non-negative violation of linear row `row_slot`.
    #[must_use]
    pub fn linear_row_violation(&self, row_slot: usize) -> u128 {
        if !self.is_linear_active(row_slot) {
            return 0;
        }
        if self.overflowed.get(row_slot).copied().unwrap_or(true) {
            return 1;
        }
        let act = self.acts.get(row_slot).copied().unwrap_or(0);

        range_exact_violation_i128(self.linear_range(row_slot), act)
    }

    #[cfg(test)]
    pub(crate) fn mark_linear_overflowed_for_test(&mut self, row_slot: usize) {
        if let Some(o) = self.overflowed.get_mut(row_slot) {
            *o = true;
            Self::set_violated(
                &mut self.violated_linear,
                &mut self.violated_linear_pos,
                row_slot,
                true,
            );
        }
    }

    /// Updates column `col` from `old_val` to `new_val` (`vals[col]` already updated)
    /// in strictly `O(deg(col))` while charging `frame`.
    pub fn update_column(
        &mut self,
        km: &model::Model,
        col: usize,
        old_val: i64,
        new_val: i64,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if old_val == new_val {
            return;
        }
        let Some(spec) = km.columns().get(col) else {
            return;
        };
        if self.mode != RowFilterMode::AllColumns
            && spec.integrality == problem::column::Integrality::Continuous
        {
            return;
        }
        let delta = i128::from(new_val) - i128::from(old_val);
        let col_id = spec.id;

        let lin_entries = km.col_linear_entries(col_id);
        let lit_inds = km.literal_indicator_slots(col_id);
        let pay_inds = km.col_indicator_payload_entries(col_id);
        let cards = km.col_cardinality_slots(col_id);
        let touches = lin_entries
            .len()
            .saturating_add(lit_inds.len())
            .saturating_add(pay_inds.len())
            .saturating_add(cards.len())
            .max(1);
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(touches).unwrap_or(1),
        );

        let filter_active = self.mode == RowFilterMode::PureIntegerRows;
        let active_linear = self.active_linear.as_slice();
        for entry in lin_entries {
            let r = entry.row_slot;
            if filter_active && !active_linear.get(r).copied().unwrap_or(false) {
                continue;
            }
            let viol = if self.overflowed.get(r).copied().unwrap_or(false) {
                let row_terms = km.linear_terms(r);
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(row_terms.len().max(1)).unwrap_or(1),
                );
                let (exact, ovf) = if self.mode == RowFilterMode::WidenedContinuous {
                    eval_int_terms_checked(km, row_terms, vals)
                } else {
                    eval_terms_checked(row_terms, vals)
                };
                if let Some(a) = self.acts.get_mut(r) {
                    *a = exact;
                }
                if let Some(o) = self.overflowed.get_mut(r) {
                    *o = ovf;
                }
                ovf || range_exact_violation_i128(
                    self.ranges.get(r).copied().unwrap_or((None, None)),
                    exact,
                ) > 0
            } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(cur) = self.acts.get(r).copied()
                && let Some(next) = cur.checked_add(d_act)
            {
                if let Some(a) = self.acts.get_mut(r) {
                    *a = next;
                }
                range_exact_violation_i128(
                    self.ranges.get(r).copied().unwrap_or((None, None)),
                    next,
                ) > 0
            } else {
                if let Some(o) = self.overflowed.get_mut(r) {
                    *o = true;
                }
                true
            };

            Self::set_violated(
                &mut self.violated_linear,
                &mut self.violated_linear_pos,
                r,
                viol,
            );
        }

        for &ind_slot in lit_inds {
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let lit_active = ind.active_on.matches_i64(new_val);
                if let Some(la) = self.ind_lit_active.get_mut(ind_slot) {
                    *la = lit_active;
                }
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self.ind_overflowed.get(ind_slot).copied().unwrap_or(false);
                let can_range = self
                    .ind_can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.ind_must_ranges.get(ind_slot).copied().flatten();
                let viol =
                    indicator_violated_at(ind.mode, lit_active, act, ovf, can_range, must_range);
                Self::set_violated(
                    &mut self.violated_indicators,
                    &mut self.violated_ind_pos,
                    ind_slot,
                    viol,
                );
            }
        }

        for entry in pay_inds {
            let ind_slot = entry.row_slot;
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if self.ind_overflowed.get(ind_slot).copied().unwrap_or(false) {
                let ind_terms = km.indicator_terms(ind_slot);
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ind_terms.len().max(1)).unwrap_or(1),
                );
                let (exact, ovf) = if self.mode == RowFilterMode::WidenedContinuous {
                    eval_int_terms_checked(km, ind_terms, vals)
                } else {
                    eval_terms_checked(ind_terms, vals)
                };
                if let Some(a) = self.ind_acts.get_mut(ind_slot) {
                    *a = exact;
                }
                if let Some(o) = self.ind_overflowed.get_mut(ind_slot) {
                    *o = ovf;
                }
            } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(cur) = self.ind_acts.get(ind_slot).copied()
                && let Some(next) = cur.checked_add(d_act)
            {
                if let Some(a) = self.ind_acts.get_mut(ind_slot) {
                    *a = next;
                }
            } else if let Some(o) = self.ind_overflowed.get_mut(ind_slot) {
                *o = true;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let lit_active = self.ind_lit_active.get(ind_slot).copied().unwrap_or(false);
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self.ind_overflowed.get(ind_slot).copied().unwrap_or(false);
                let can_range = self
                    .ind_can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.ind_must_ranges.get(ind_slot).copied().flatten();
                let viol =
                    indicator_violated_at(ind.mode, lit_active, act, ovf, can_range, must_range);
                Self::set_violated(
                    &mut self.violated_indicators,
                    &mut self.violated_ind_pos,
                    ind_slot,
                    viol,
                );
            }
        }

        for &card_slot in cards {
            if let Some(o) = self.card_ones.get_mut(card_slot) {
                *o = o.saturating_add(delta);
            }
            if let Some(card) = km.cardinalities().get(card_slot) {
                let ones = self.card_ones.get(card_slot).copied().unwrap_or(0);
                let viol = Self::card_violated(card, ones);
                Self::set_violated(
                    &mut self.violated_cards,
                    &mut self.violated_card_pos,
                    card_slot,
                    viol,
                );
            }
        }
    }

    /// Evaluates net weighted violation delta (negative means strict improvement)
    /// if `col` moves from `old_val` to `new_val`, in strictly `O(deg(col))`.
    #[must_use]
    pub fn delta_weighted_violation(
        &self,
        km: &model::Model,
        col: usize,
        old_val: i64,
        new_val: i64,
        lin_weights: &[u64],
    ) -> i128 {
        if old_val == new_val {
            return 0;
        }
        let Some(spec) = km.columns().get(col) else {
            return 0;
        };
        if self.mode != RowFilterMode::AllColumns
            && spec.integrality == problem::column::Integrality::Continuous
        {
            return 0;
        }
        let delta = i128::from(new_val) - i128::from(old_val);
        let col_id = spec.id;
        let mut net: i128 = 0;

        let filter_active = self.mode == RowFilterMode::PureIntegerRows;
        let active_linear = self.active_linear.as_slice();
        let overflowed = self.overflowed.as_slice();
        let acts = self.acts.as_slice();
        let ranges = self.ranges.as_slice();

        for entry in km.col_linear_entries(col_id) {
            let r = entry.row_slot;
            if filter_active && !active_linear.get(r).copied().unwrap_or(false) {
                continue;
            }
            if overflowed.get(r).copied().unwrap_or(true) {
                continue;
            }
            let cur = acts.get(r).copied().unwrap_or(0);
            let range = ranges.get(r).copied().unwrap_or((None, None));
            let old_v = range_exact_violation_i128(range, cur);
            let new_v = if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(new_act) = cur.checked_add(d_act)
            {
                range_exact_violation_i128(range, new_act)
            } else {
                1
            };
            if new_v == old_v {
                continue;
            }
            let signed_diff = if new_v >= old_v {
                i128::try_from(new_v - old_v).unwrap_or(i128::MAX / 4)
            } else {
                -i128::try_from(old_v - new_v).unwrap_or(i128::MAX / 4)
            };
            let w = lin_weights.get(r).copied().unwrap_or(1);
            let weighted = if w == 1 {
                signed_diff
            } else {
                i128::from(w).saturating_mul(signed_diff)
            };
            net = net.saturating_add(weighted);
        }

        for &ind_slot in km.literal_indicator_slots(col_id) {
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self.ind_overflowed.get(ind_slot).copied().unwrap_or(false);
                let can_range = self
                    .ind_can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.ind_must_ranges.get(ind_slot).copied().flatten();
                let old_lit_active = ind.active_on.matches_i64(old_val);
                let new_lit_active = ind.active_on.matches_i64(new_val);
                let old_bad = i128::from(indicator_violated_at(
                    ind.mode,
                    old_lit_active,
                    act,
                    ovf,
                    can_range,
                    must_range,
                ));
                let new_bad = i128::from(indicator_violated_at(
                    ind.mode,
                    new_lit_active,
                    act,
                    ovf,
                    can_range,
                    must_range,
                ));
                net = net.saturating_add((new_bad - old_bad).saturating_mul(16));
            }
        }

        for entry in km.col_indicator_payload_entries(col_id) {
            let ind_slot = entry.row_slot;
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let lit_active = self.ind_lit_active.get(ind_slot).copied().unwrap_or(false);
                let old_act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let old_ovf = self.ind_overflowed.get(ind_slot).copied().unwrap_or(false);
                let (new_act, new_ovf) = if old_ovf {
                    (old_act, true)
                } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                    && let Some(next) = old_act.checked_add(d_act)
                {
                    (next, false)
                } else {
                    (old_act, true)
                };
                let can_range = self
                    .ind_can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.ind_must_ranges.get(ind_slot).copied().flatten();
                let old_bad = i128::from(indicator_violated_at(
                    ind.mode, lit_active, old_act, old_ovf, can_range, must_range,
                ));
                let new_bad = i128::from(indicator_violated_at(
                    ind.mode, lit_active, new_act, new_ovf, can_range, must_range,
                ));
                net = net.saturating_add((new_bad - old_bad).saturating_mul(16));
            }
        }

        for &card_slot in km.col_cardinality_slots(col_id) {
            if let Some(card) = km.cardinalities().get(card_slot) {
                let old_ones = self.card_ones.get(card_slot).copied().unwrap_or(0);
                let new_ones = old_ones.saturating_add(delta);
                let rhs = i128::from(card.rhs);
                let card_viol = |ones: i128| -> i128 {
                    match card.sense {
                        problem::constraint::CardinalitySense::AtMost => (ones - rhs).max(0),
                        problem::constraint::CardinalitySense::AtLeast => (rhs - ones).max(0),
                        problem::constraint::CardinalitySense::Equal => (ones - rhs).abs(),
                    }
                };
                net = net
                    .saturating_add((card_viol(new_ones) - card_viol(old_ones)).saturating_mul(16));
            }
        }

        net
    }

    /// Evaluates candidate objective delta in primary level 0 when `col` changes.
    #[must_use]
    pub fn delta_objective(obj_coeffs: &[i64], col: usize, old_val: i64, new_val: i64) -> i128 {
        let c = i128::from(obj_coeffs.get(col).copied().unwrap_or(0));

        c.saturating_mul(i128::from(new_val) - i128::from(old_val))
    }

    fn card_violated(card: &model::CardinalitySpec, ones: i128) -> bool {
        let rhs = i128::from(card.rhs);
        !match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        }
    }

    fn set_violated(
        list: &mut Vec<usize>,
        pos_map: &mut [Option<usize>],
        slot: usize,
        is_violated: bool,
    ) {
        let cur_pos = pos_map.get(slot).copied().flatten();
        if is_violated && cur_pos.is_none() {
            if let Some(p) = pos_map.get_mut(slot) {
                *p = Some(list.len());
            }
            list.push(slot);
        } else if !is_violated && let Some(idx) = cur_pos {
            if let Some(last) = list.last().copied() {
                if let Some(target) = list.get_mut(idx) {
                    *target = last;
                }
                if let Some(last_pos) = pos_map.get_mut(last) {
                    *last_pos = Some(idx);
                }
            }
            let _ = list.pop();
            if let Some(p) = pos_map.get_mut(slot) {
                *p = None;
            }
        }
    }
}

/// Scan ops for evaluating one row of `len` terms: the integrality/widening pass and the
/// exact activity pass at the base-row `len / 4` term rate, plus one op for the per-row
/// range build and violated-list bookkeeping.
fn row_eval_ops(len: usize) -> u64 {
    u64::try_from(len.div_ceil(4).saturating_add(1)).unwrap_or(u64::MAX)
}

/// Counts violated linear, indicator, and cardinality constraints using
/// continuous-interval widening, metered incrementally on `clock`.
///
/// Returns `None` if `clock.is_frame_expired()` triggers mid-scan.
#[must_use]
pub fn count_widened_row_violations(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> Option<usize> {
    let mut viols = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            return None;
        }
        let terms = km.linear_terms(r);
        clock.record(clock::CounterFamily::Scan, row_eval_ops(terms.len()));
        let (widened, sum, ovf) = eval_widened_terms(km, row.range, terms, vals);
        if ovf || range_exact_violation_i128(widened.can_range, sum) > 0 {
            viols = viols.saturating_add(1);
        }
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if clock.is_frame_expired() {
            return None;
        }
        let terms = km.indicator_terms(ind_slot);
        clock.record(
            clock::CounterFamily::Scan,
            row_eval_ops(terms.len().saturating_add(1)),
        );
        let (widened, sum, ovf) = eval_widened_terms(km, ind.range, terms, vals);
        let lit_v = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        let lit_active = ind.active_on.matches_i64(lit_v);
        if indicator_violated_at(
            ind.mode,
            lit_active,
            sum,
            ovf,
            widened.can_range,
            widened.must_range,
        ) {
            viols = viols.saturating_add(1);
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            return None;
        }
        let ccols = km.cardinality_columns(card_slot);
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(ccols.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let mut ones = 0_i128;
        for c in ccols {
            ones = ones.saturating_add(i128::from(vals.get(c.slot()).copied().unwrap_or(0)));
        }
        if IncrementalRows::card_violated(card, ones) {
            viols = viols.saturating_add(1);
        }
    }

    Some(viols)
}

fn terms_all_integer(cols: &[model::ColumnSpec], terms: &[model::CsrTerm]) -> bool {
    terms.iter().all(|t| {
        t.coeff == 0
            || cols
                .get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
    })
}

struct WidenedRangeInfo {
    can_range: (Option<i128>, Option<i128>),
    must_range: Option<(Option<i128>, Option<i128>)>,
}

fn indicator_violated_at(
    mode: problem::constraint::IndicatorMode,
    lit_active: bool,
    act: i128,
    ovf: bool,
    can_range: (Option<i128>, Option<i128>),
    must_range: Option<(Option<i128>, Option<i128>)>,
) -> bool {
    if ovf {
        return true;
    }
    let can_hold = range_exact_violation_i128(can_range, act) == 0;
    let must_hold = must_range.is_some_and(|mr| range_exact_violation_i128(mr, act) == 0);

    match mode {
        problem::constraint::IndicatorMode::If => lit_active && !can_hold,
        problem::constraint::IndicatorMode::OnlyIf => !lit_active && must_hold,
        problem::constraint::IndicatorMode::Iff => {
            (lit_active && !can_hold) || (!lit_active && must_hold)
        }
        _ => true,
    }
}

fn eval_widened_terms(
    km: &model::Model,
    range: domain::Range,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> (WidenedRangeInfo, i128, bool) {
    let cols = km.columns();
    let mut act = 0_i128;
    let mut cont_min: Option<i128> = Some(0);
    let mut cont_max: Option<i128> = Some(0);

    for term in terms {
        if term.coeff == 0 {
            continue;
        }
        let slot = term.column.slot();
        let Some(spec) = cols.get(slot) else {
            continue;
        };
        if spec.integrality == problem::column::Integrality::Integer {
            let v = vals.get(slot).copied().unwrap_or(0);
            if let Some(prod) = i128::from(term.coeff).checked_mul(i128::from(v))
                && let Some(next) = act.checked_add(prod)
            {
                act = next;
            } else {
                return (
                    WidenedRangeInfo {
                        can_range: (None, None),
                        must_range: None,
                    },
                    act,
                    true,
                );
            }
        } else {
            let c = i128::from(term.coeff);
            let endpoint_prod = |bound: domain::Endpoint| -> Option<i128> {
                match bound {
                    domain::Endpoint::Finite(v) => c.checked_mul(i128::from(v)),
                    domain::Endpoint::Free => None,
                }
            };
            let (t_lo, t_hi) = if c > 0 {
                (endpoint_prod(spec.lower), endpoint_prod(spec.upper))
            } else {
                (endpoint_prod(spec.upper), endpoint_prod(spec.lower))
            };
            cont_min = match (cont_min, t_lo) {
                (Some(a), Some(b)) => a.checked_add(b),
                _ => None,
            };
            cont_max = match (cont_max, t_hi) {
                (Some(a), Some(b)) => a.checked_add(b),
                _ => None,
            };
        }
    }

    let (lo, hi) = range.bounds();
    let eff_lo = match (lo, cont_max) {
        (Some(l), Some(cm)) => Some(i128::from(l).saturating_sub(cm)),
        _ => None,
    };
    let eff_hi = match (hi, cont_min) {
        (Some(h), Some(cm)) => Some(i128::from(h).saturating_sub(cm)),
        _ => None,
    };

    let must_lo = match (lo, cont_min) {
        (Some(l), Some(cm)) => Some(Some(i128::from(l).saturating_sub(cm))),
        (Some(_), None) => None,
        (None, _) => Some(None),
    };
    let must_hi = match (hi, cont_max) {
        (Some(h), Some(cm)) => Some(Some(i128::from(h).saturating_sub(cm))),
        (Some(_), None) => None,
        (None, _) => Some(None),
    };
    let must_range = match (must_lo, must_hi) {
        (Some(ml), Some(mh)) if !ml.zip(mh).is_some_and(|(a, b)| a > b) => Some((ml, mh)),
        _ => None,
    };

    (
        WidenedRangeInfo {
            can_range: (eff_lo, eff_hi),
            must_range,
        },
        act,
        false,
    )
}

fn eval_int_terms_checked(
    km: &model::Model,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> (i128, bool) {
    let cols = km.columns();
    let mut sum = 0_i128;
    for term in terms {
        if cols
            .get(term.column.slot())
            .is_some_and(|s| s.integrality != problem::column::Integrality::Integer)
        {
            continue;
        }
        let v = vals.get(term.column.slot()).copied().unwrap_or(0);
        if let Some(prod) = i128::from(term.coeff).checked_mul(i128::from(v))
            && let Some(next) = sum.checked_add(prod)
        {
            sum = next;
        } else {
            return (sum, true);
        }
    }

    (sum, false)
}

fn eval_terms_checked(terms: &[model::CsrTerm], vals: &[i64]) -> (i128, bool) {
    let mut sum = 0_i128;
    for term in terms {
        let v = vals.get(term.column.slot()).copied().unwrap_or(0);
        if let Some(prod) = i128::from(term.coeff).checked_mul(i128::from(v))
            && let Some(next) = sum.checked_add(prod)
        {
            sum = next;
        } else {
            return (sum, true);
        }
    }

    (sum, false)
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};
    use milp_model::kernel::model;

    #[test]
    fn widened_continuous_indicator_payload_avoids_false_rejection() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_indicator(
            x,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::If,
            [(y, 1_i64), (z, 1_i64)],
            problem::scalar::LinearRange::ge(5_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("if_ind");
        b.add_indicator(
            x,
            problem::constraint::ActiveOn::One,
            problem::constraint::IndicatorMode::Iff,
            [(z, 1_i64)],
            problem::scalar::LinearRange::ge(4_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("iff_ind");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(1_000));

        // Both x=1 (z=5 satisfies both) and x=0 (z=0 avoids iff_ind) are valid integer skeletons.
        let vals_active = [1_i64, 0_i64, 0_i64];
        let inc_active =
            super::IncrementalRows::from_model_widened_continuous(&km, &vals_active, &mut frame)
                .expect("built");
        assert!(inc_active.is_all_satisfied());

        let vals_inactive = [0_i64, 0_i64, 0_i64];
        let inc_inactive =
            super::IncrementalRows::from_model_widened_continuous(&km, &vals_inactive, &mut frame)
                .expect("built");
        assert!(inc_inactive.is_all_satisfied());

        let _ = frame.finish();
    }
}
