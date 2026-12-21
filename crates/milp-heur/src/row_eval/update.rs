//! Incremental `O(deg)` column update and violation-delta evaluation for [`super::IncrementalRows`].

use milp_core::{clock, problem};
use milp_model::kernel::model;

use super::widened;

impl super::IncrementalRows {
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
        if self.mode != super::RowFilterMode::AllColumns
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

        let filter_active = self.mode == super::RowFilterMode::PureIntegerRows;
        let active_linear = self.linear.active.as_slice();
        for entry in lin_entries {
            let r = entry.row_slot;
            if filter_active && !active_linear.get(r).copied().unwrap_or(false) {
                continue;
            }
            let viol = if self.linear.overflowed.get(r).copied().unwrap_or(false) {
                let row_terms = km.linear_terms(r);
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(row_terms.len().max(1)).unwrap_or(1),
                );
                let (exact, ovf) = if self.mode == super::RowFilterMode::WidenedContinuous {
                    widened::eval_int_terms_checked(km, row_terms, vals)
                } else {
                    widened::eval_terms_checked(row_terms, vals)
                };
                if let Some(a) = self.linear.acts.get_mut(r) {
                    *a = exact;
                }
                if let Some(o) = self.linear.overflowed.get_mut(r) {
                    *o = ovf;
                }
                ovf || super::range_exact_violation_i128(
                    self.linear.ranges.get(r).copied().unwrap_or((None, None)),
                    exact,
                ) > 0
            } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(cur) = self.linear.acts.get(r).copied()
                && let Some(next) = cur.checked_add(d_act)
            {
                if let Some(a) = self.linear.acts.get_mut(r) {
                    *a = next;
                }
                super::range_exact_violation_i128(
                    self.linear.ranges.get(r).copied().unwrap_or((None, None)),
                    next,
                ) > 0
            } else {
                if let Some(o) = self.linear.overflowed.get_mut(r) {
                    *o = true;
                }
                true
            };

            self.linear.violated.set(r, viol);
        }

        for &ind_slot in lit_inds {
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let lit_active = ind.active_on.matches_i64(new_val);
                if let Some(la) = self.indicators.lit_active.get_mut(ind_slot) {
                    *la = lit_active;
                }
                let act = self.indicators.acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self
                    .indicators
                    .overflowed
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
                let can_range = self
                    .indicators
                    .can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.indicators.must_ranges.get(ind_slot).copied().flatten();
                let viol = widened::indicator_violated_at(
                    ind.mode, lit_active, act, ovf, can_range, must_range,
                );
                self.indicators.violated.set(ind_slot, viol);
            }
        }

        for entry in pay_inds {
            let ind_slot = entry.row_slot;
            if !self.is_indicator_active(ind_slot) {
                continue;
            }
            if self
                .indicators
                .overflowed
                .get(ind_slot)
                .copied()
                .unwrap_or(false)
            {
                let ind_terms = km.indicator_terms(ind_slot);
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ind_terms.len().max(1)).unwrap_or(1),
                );
                let (exact, ovf) = if self.mode == super::RowFilterMode::WidenedContinuous {
                    widened::eval_int_terms_checked(km, ind_terms, vals)
                } else {
                    widened::eval_terms_checked(ind_terms, vals)
                };
                if let Some(a) = self.indicators.acts.get_mut(ind_slot) {
                    *a = exact;
                }
                if let Some(o) = self.indicators.overflowed.get_mut(ind_slot) {
                    *o = ovf;
                }
            } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(cur) = self.indicators.acts.get(ind_slot).copied()
                && let Some(next) = cur.checked_add(d_act)
            {
                if let Some(a) = self.indicators.acts.get_mut(ind_slot) {
                    *a = next;
                }
            } else if let Some(o) = self.indicators.overflowed.get_mut(ind_slot) {
                *o = true;
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let lit_active = self
                    .indicators
                    .lit_active
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
                let act = self.indicators.acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self
                    .indicators
                    .overflowed
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
                let can_range = self
                    .indicators
                    .can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.indicators.must_ranges.get(ind_slot).copied().flatten();
                let viol = widened::indicator_violated_at(
                    ind.mode, lit_active, act, ovf, can_range, must_range,
                );
                self.indicators.violated.set(ind_slot, viol);
            }
        }

        for &card_slot in cards {
            if let Some(o) = self.cards.ones.get_mut(card_slot) {
                *o = o.saturating_add(delta);
            }
            if let Some(card) = km.cardinalities().get(card_slot) {
                let ones = self.cards.ones.get(card_slot).copied().unwrap_or(0);
                let viol = Self::card_violated(card, ones);
                self.cards.violated.set(card_slot, viol);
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
        if self.mode != super::RowFilterMode::AllColumns
            && spec.integrality == problem::column::Integrality::Continuous
        {
            return 0;
        }
        let delta = i128::from(new_val) - i128::from(old_val);
        let col_id = spec.id;
        let mut net: i128 = 0;

        let filter_active = self.mode == super::RowFilterMode::PureIntegerRows;
        let active_linear = self.linear.active.as_slice();
        let overflowed = self.linear.overflowed.as_slice();
        let acts = self.linear.acts.as_slice();
        let ranges = self.linear.ranges.as_slice();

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
            let old_v = super::range_exact_violation_i128(range, cur);
            let new_v = if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(new_act) = cur.checked_add(d_act)
            {
                super::range_exact_violation_i128(range, new_act)
            } else {
                u128::MAX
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
                let act = self.indicators.acts.get(ind_slot).copied().unwrap_or(0);
                let ovf = self
                    .indicators
                    .overflowed
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
                let can_range = self
                    .indicators
                    .can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.indicators.must_ranges.get(ind_slot).copied().flatten();
                let old_lit_active = ind.active_on.matches_i64(old_val);
                let new_lit_active = ind.active_on.matches_i64(new_val);
                let old_bad = i128::from(widened::indicator_violated_at(
                    ind.mode,
                    old_lit_active,
                    act,
                    ovf,
                    can_range,
                    must_range,
                ));
                let new_bad = i128::from(widened::indicator_violated_at(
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
                let lit_active = self
                    .indicators
                    .lit_active
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
                let old_act = self.indicators.acts.get(ind_slot).copied().unwrap_or(0);
                let old_ovf = self
                    .indicators
                    .overflowed
                    .get(ind_slot)
                    .copied()
                    .unwrap_or(false);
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
                    .indicators
                    .can_ranges
                    .get(ind_slot)
                    .copied()
                    .unwrap_or((None, None));
                let must_range = self.indicators.must_ranges.get(ind_slot).copied().flatten();
                let old_bad = i128::from(widened::indicator_violated_at(
                    ind.mode, lit_active, old_act, old_ovf, can_range, must_range,
                ));
                let new_bad = i128::from(widened::indicator_violated_at(
                    ind.mode, lit_active, new_act, new_ovf, can_range, must_range,
                ));
                net = net.saturating_add((new_bad - old_bad).saturating_mul(16));
            }
        }

        for &card_slot in km.col_cardinality_slots(col_id) {
            if let Some(card) = km.cardinalities().get(card_slot) {
                let old_ones = self.cards.ones.get(card_slot).copied().unwrap_or(0);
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
}
