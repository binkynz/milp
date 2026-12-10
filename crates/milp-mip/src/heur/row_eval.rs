//! Metered sparse `O(deg)` exact activity and violation evaluator across
//! linear, native indicator, and cardinality constraints.
//!
//! Tracks active violated constraint indices in `O(1)` dense swap-remove lists
//! so local search and rounding heuristics never scan satisfied rows when
//! evaluating single-column perturbations.

use milp_core::{clock, domain, problem};

use crate::kernel::model;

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

/// Metered sparse `O(deg)` exact activity and violation tracker over linear,
/// indicator, and cardinality constraints in a [`model::Model`].
#[derive(Clone, Debug)]
pub struct IncrementalRows {
    acts: Vec<i128>,
    overflowed: Vec<bool>,
    ranges: Vec<(Option<i128>, Option<i128>)>,
    ind_acts: Vec<i128>,
    card_ones: Vec<i128>,
    violated_linear: Vec<usize>,
    violated_linear_pos: Vec<Option<usize>>,
    violated_indicators: Vec<usize>,
    violated_ind_pos: Vec<Option<usize>>,
    violated_cards: Vec<usize>,
    violated_card_pos: Vec<Option<usize>>,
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
        Self::build_from_model(km, vals, false, frame)
    }

    /// Initializes integer-only linear activities at `vals` while widening each linear row's
    /// bounds by the exact min/max contribution interval of continuous columns, so MILP local
    /// search tracks true integer-projection feasibility before LP continuous completion.
    #[must_use]
    pub fn from_model_widened_continuous(
        km: &model::Model,
        vals: &[i64],
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        Self::build_from_model(km, vals, true, frame)
    }

    fn build_from_model(
        km: &model::Model,
        vals: &[i64],
        widen_continuous: bool,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let num_lin = km.num_linear();
        let num_ind = km.num_indicators();
        let num_card = km.num_cardinalities();

        let mut acts = vec![0_i128; num_lin];
        let mut overflowed = vec![false; num_lin];
        let mut ranges = Vec::with_capacity(num_lin);
        let mut violated_linear = Vec::new();
        let mut violated_linear_pos = vec![None; num_lin];

        for (slot, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.linear_terms(slot);
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let (eff_range, sum, ovf) = if widen_continuous {
                eval_widened_linear_row(km, row.range, terms, vals)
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

        let mut ind_acts = vec![0_i128; num_ind];
        let mut violated_indicators = Vec::new();
        let mut violated_ind_pos = vec![None; num_ind];
        for (slot, ind) in km.indicators().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.indicator_terms(slot);
            frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            let mut sum = 0_i128;
            for term in terms {
                let v = vals.get(term.column.slot()).copied().unwrap_or(0);
                sum = sum.saturating_add(i128::from(term.coeff).saturating_mul(i128::from(v)));
            }
            if let Some(a) = ind_acts.get_mut(slot) {
                *a = sum;
            }
            if Self::indicator_violated(ind, vals, sum) {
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
            acts,
            overflowed,
            ranges,
            ind_acts,
            card_ones,
            violated_linear,
            violated_linear_pos,
            violated_indicators,
            violated_ind_pos,
            violated_cards,
            violated_card_pos,
        })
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

    /// Returns linear row activity at `row_slot` if tracked without `i128` overflow.
    #[must_use]
    pub fn linear_activity(&self, row_slot: usize) -> Option<i128> {
        if self.overflowed.get(row_slot).copied().unwrap_or(true) {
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
        if self.overflowed.get(row_slot).copied().unwrap_or(true) {
            return 1;
        }
        let act = self.acts.get(row_slot).copied().unwrap_or(0);

        range_exact_violation_i128(self.linear_range(row_slot), act)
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

        for entry in lin_entries {
            let r = entry.row_slot;
            if self.overflowed.get(r).copied().unwrap_or(false) {
                let (exact, ovf) = eval_terms_checked(km.linear_terms(r), vals);
                if let Some(a) = self.acts.get_mut(r) {
                    *a = exact;
                }
                if let Some(o) = self.overflowed.get_mut(r) {
                    *o = ovf;
                }
            } else if let Some(d_act) = i128::from(entry.coeff).checked_mul(delta)
                && let Some(cur) = self.acts.get(r).copied()
                && let Some(next) = cur.checked_add(d_act)
            {
                if let Some(a) = self.acts.get_mut(r) {
                    *a = next;
                }
            } else if let Some(o) = self.overflowed.get_mut(r) {
                *o = true;
            }

            let viol = self.linear_row_violation(r) > 0;
            Self::set_violated(
                &mut self.violated_linear,
                &mut self.violated_linear_pos,
                r,
                viol,
            );
        }

        for &ind_slot in lit_inds {
            if let Some(ind) = km.indicators().get(ind_slot) {
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let viol = Self::indicator_violated(ind, vals, act);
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
            if let Some(a) = self.ind_acts.get_mut(ind_slot) {
                *a = a.saturating_add(i128::from(entry.coeff).saturating_mul(delta));
            }
            if let Some(ind) = km.indicators().get(ind_slot) {
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let viol = Self::indicator_violated(ind, vals, act);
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
        let delta = i128::from(new_val) - i128::from(old_val);
        let col_id = spec.id;
        let mut net: i128 = 0;

        for entry in km.col_linear_entries(col_id) {
            let r = entry.row_slot;
            let w = i128::from(lin_weights.get(r).copied().unwrap_or(1));
            let old_v = self.linear_row_violation(r);
            let new_act = self
                .acts
                .get(r)
                .copied()
                .unwrap_or(0)
                .saturating_add(i128::from(entry.coeff).saturating_mul(delta));
            let new_v = range_exact_violation_i128(self.linear_range(r), new_act);
            let signed_diff = if new_v >= old_v {
                i128::try_from(new_v - old_v).unwrap_or(i128::MAX / 4)
            } else {
                -i128::try_from(old_v - new_v).unwrap_or(i128::MAX / 4)
            };
            net = net.saturating_add(w.saturating_mul(signed_diff));
        }

        for &ind_slot in km.literal_indicator_slots(col_id) {
            if let Some(ind) = km.indicators().get(ind_slot) {
                let act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let old_lit_active = ind.active_on.matches_i64(old_val);
                let new_lit_active = ind.active_on.matches_i64(new_val);
                let payload_holds = ind.range.contains(act);
                let old_bad = i128::from(!match ind.mode {
                    problem::constraint::IndicatorMode::If => !old_lit_active || payload_holds,
                    problem::constraint::IndicatorMode::OnlyIf => !payload_holds || old_lit_active,
                    problem::constraint::IndicatorMode::Iff => old_lit_active == payload_holds,
                    _ => false,
                });
                let new_bad = i128::from(!match ind.mode {
                    problem::constraint::IndicatorMode::If => !new_lit_active || payload_holds,
                    problem::constraint::IndicatorMode::OnlyIf => !payload_holds || new_lit_active,
                    problem::constraint::IndicatorMode::Iff => new_lit_active == payload_holds,
                    _ => false,
                });
                net = net.saturating_add((new_bad - old_bad).saturating_mul(16));
            }
        }

        for entry in km.col_indicator_payload_entries(col_id) {
            let ind_slot = entry.row_slot;
            if let Some(ind) = km.indicators().get(ind_slot) {
                let old_act = self.ind_acts.get(ind_slot).copied().unwrap_or(0);
                let new_act = old_act.saturating_add(i128::from(entry.coeff).saturating_mul(delta));
                let payload_old = ind.range.contains(old_act);
                let payload_new = ind.range.contains(new_act);
                if payload_old != payload_new {
                    let old_bad = i128::from(!payload_old);
                    let new_bad = i128::from(!payload_new);
                    net = net.saturating_add((new_bad - old_bad).saturating_mul(16));
                }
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

    fn indicator_violated(ind: &model::IndicatorSpec, vals: &[i64], act: i128) -> bool {
        let lit_v = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        let lit_active = ind.active_on.matches_i64(lit_v);
        let payload_holds = ind.range.contains(act);

        !match ind.mode {
            problem::constraint::IndicatorMode::If => !lit_active || payload_holds,
            problem::constraint::IndicatorMode::OnlyIf => !payload_holds || lit_active,
            problem::constraint::IndicatorMode::Iff => lit_active == payload_holds,
            _ => false,
        }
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

fn eval_widened_linear_row(
    km: &model::Model,
    range: domain::Range,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> ((Option<i128>, Option<i128>), i128, bool) {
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
                return ((None, None), act, true);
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

    ((eff_lo, eff_hi), act, false)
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
