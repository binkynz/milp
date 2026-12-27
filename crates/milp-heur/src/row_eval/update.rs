//! Incremental `O(deg)` column update and violation-delta evaluation for [`super::IncrementalRows`].

use milp_core::{clock, problem, util};
use milp_model::kernel::model;

use super::{stores, widened};

/// Weight of one violated indicator or one unit of cardinality excess against a unit of linear
/// violation.
const LOGIC_WEIGHT: i128 = 16;

impl super::IncrementalRows {
    /// The column at slot `col` and its change of value, or `None` when no tracked row changes.
    fn tracked_move<'a>(
        &self,
        km: &'a model::Model,
        col: usize,
        old_val: i64,
        new_val: i64,
    ) -> Option<(&'a model::ColumnSpec, i128)> {
        let spec = km.columns().get(col)?;
        let is_tracked = self.mode == super::RowFilterMode::AllColumns
            || spec.integrality != problem::column::Integrality::Continuous;

        (old_val != new_val && is_tracked)
            .then(|| (spec, i128::from(new_val) - i128::from(old_val)))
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
        let Some((spec, delta)) = self.tracked_move(km, col, old_val, new_val) else {
            return;
        };
        let linear = km.col_linear_entries(spec.id);
        let literal = km.literal_indicator_slots(spec.id);
        let payload = km.col_indicator_payload_entries(spec.id);
        let cards = km.col_cardinality_slots(spec.id);
        let touches = linear
            .len()
            .saturating_add(literal.len())
            .saturating_add(payload.len())
            .saturating_add(cards.len())
            .max(1);
        frame.record(clock::CounterFamily::Polish, util::sat_u64(touches));

        for entry in linear {
            self.move_linear_row(km, entry, delta, vals, frame);
        }
        for &slot in literal {
            if let Some(ind) = km.indicators().get(slot)
                && let Some(mut row) = self.indicators.get(slot)
            {
                row.lit_active = ind.active_on.matches_i64(new_val);
                self.indicators.set(slot, row);
            }
        }
        for entry in payload {
            let slot = entry.row_slot;
            let Some(mut row) = self.indicators.get(slot) else {
                continue;
            };
            row.act = if let Some(act) = row.act {
                widened::moved_activity(act, entry.coeff, delta)
            } else {
                let (act, overflowed) = self.recompute(km, km.indicator_terms(slot), vals, frame);
                (!overflowed).then_some(act)
            };
            self.indicators.set(slot, row);
        }
        for &slot in cards {
            if let Some(card) = km.cardinalities().get(slot) {
                let ones = self.cards.ones.get(slot).copied().unwrap_or(0);
                self.cards.set(slot, card, ones.saturating_add(delta));
            }
        }
    }

    /// Moves the activity of one linear row, recomputing it when it had overflowed.
    fn move_linear_row(
        &mut self,
        km: &model::Model,
        entry: &model::ColRowEntry,
        delta: i128,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let slot = entry.row_slot;
        if !self.is_linear_active(slot) {
            return;
        }
        let (act, overflowed) = if self.linear.overflowed.get(slot).copied().unwrap_or(false) {
            self.recompute(km, km.linear_terms(slot), vals, frame)
        } else {
            let act = self.linear.acts.get(slot).copied().unwrap_or(0);
            widened::moved_activity(act, entry.coeff, delta)
                .map_or((act, true), |moved| (moved, false))
        };
        self.linear.set(slot, act, overflowed);
    }

    fn recompute(
        &self,
        km: &model::Model,
        terms: &[model::CsrTerm],
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> (i128, bool) {
        frame.record(
            clock::CounterFamily::Polish,
            util::sat_u64(terms.len().max(1)),
        );

        widened::eval_terms_checked(km, self.mode, terms, vals)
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
        let Some((spec, delta)) = self.tracked_move(km, col, old_val, new_val) else {
            return 0;
        };
        let mut linear = 0_i128;
        for entry in km.col_linear_entries(spec.id) {
            let weight = lin_weights.get(entry.row_slot).copied().unwrap_or(1);
            linear = linear.saturating_add(self.linear_change(entry, delta, weight));
        }
        let literal = km.literal_indicator_slots(spec.id).iter().map(|&slot| {
            let Some((ind, row)) = km.indicators().get(slot).zip(self.indicators.get(slot)) else {
                return 0;
            };
            let at = |val: i64| stores::IndicatorRow {
                lit_active: ind.active_on.matches_i64(val),
                ..row
            };
            indicator_change(&at(old_val), &at(new_val))
        });
        let payload = km.col_indicator_payload_entries(spec.id).iter().map(|e| {
            self.indicators.get(e.row_slot).map_or(0, |row| {
                let moved = stores::IndicatorRow {
                    act: row
                        .act
                        .and_then(|act| widened::moved_activity(act, e.coeff, delta)),
                    ..row
                };
                indicator_change(&row, &moved)
            })
        });
        let cards = km.col_cardinality_slots(spec.id).iter().map(|&slot| {
            km.cardinalities().get(slot).map_or(0, |card| {
                let ones = self.cards.ones.get(slot).copied().unwrap_or(0);
                let before = widened::cardinality_excess(card, ones);
                let after = widened::cardinality_excess(card, ones.saturating_add(delta));
                (after - before).saturating_mul(LOGIC_WEIGHT)
            })
        });

        literal
            .chain(payload)
            .chain(cards)
            .fold(linear, i128::saturating_add)
    }

    /// Whether column `col` is in a violated constraint. Without one, no move of the column makes
    /// [`Self::delta_weighted_violation`] negative.
    pub(crate) fn touches_violated(&self, km: &model::Model, col: problem::column::Id) -> bool {
        let (linear, logic) = (&self.linear.violated, &self.indicators.violated);

        (linear.len() > 0
            && km
                .col_linear_entries(col)
                .iter()
                .any(|entry| linear.contains(entry.row_slot)))
            || (logic.len() > 0
                && (km
                    .literal_indicator_slots(col)
                    .iter()
                    .any(|&slot| logic.contains(slot))
                    || km
                        .col_indicator_payload_entries(col)
                        .iter()
                        .any(|entry| logic.contains(entry.row_slot))))
            || (self.cards.violated.len() > 0
                && km
                    .col_cardinality_slots(col)
                    .iter()
                    .any(|&slot| self.cards.violated.contains(slot)))
    }

    /// Weighted change in the violation of one linear row; a row that has overflowed counts none.
    fn linear_change(&self, entry: &model::ColRowEntry, delta: i128, weight: u64) -> i128 {
        let Some(act) = self.linear_activity(entry.row_slot) else {
            return 0;
        };
        let range = self.linear_range(entry.row_slot);
        let before = super::range_exact_violation_i128(range, act);
        let after = widened::moved_activity(act, entry.coeff, delta).map_or(u128::MAX, |moved| {
            super::range_exact_violation_i128(range, moved)
        });
        if after == before {
            return 0;
        }
        let size = i128::try_from(after.abs_diff(before)).unwrap_or(i128::MAX / 4);
        let change = if after >= before { size } else { -size };
        if weight == 1 {
            return change;
        }

        i128::from(weight).saturating_mul(change)
    }
}

/// Weighted change in the violation of one indicator.
fn indicator_change(before: &stores::IndicatorRow, after: &stores::IndicatorRow) -> i128 {
    (i128::from(after.is_violated()) - i128::from(before.is_violated()))
        .saturating_mul(LOGIC_WEIGHT)
}
