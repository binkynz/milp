//! Metered sparse `O(deg)` exact activity and violation evaluator across
//! linear, native indicator, and cardinality constraints.
//!
//! Tracks active violated constraint indices in `O(1)` dense swap-remove lists
//! so local search and rounding heuristics never scan satisfied rows when
//! evaluating single-column perturbations.

mod stores;
mod update;
mod widened;

use milp_core::{clock, problem};
use milp_model::kernel::model;

use self::stores::{CardEvalStore, IndexedSet, IndicatorEvalStore, LinearEvalStore};
pub use self::widened::count_widened_row_violations;
use self::widened::{
    WidenedRangeInfo, eval_terms_checked, eval_widened_terms, indicator_violated_at, row_eval_ops,
    terms_all_integer,
};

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
pub(crate) enum RowFilterMode {
    AllColumns,
    WidenedContinuous,
    PureIntegerRows,
}

/// Metered sparse `O(deg)` exact activity and violation tracker over linear,
/// indicator, and cardinality constraints in a [`model::Model`].
#[derive(Clone, Debug)]
pub struct IncrementalRows {
    mode: RowFilterMode,
    pub(crate) linear: LinearEvalStore,
    indicators: IndicatorEvalStore,
    cards: CardEvalStore,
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
        Self::from_model_with_mode(km, vals, RowFilterMode::AllColumns, frame)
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
        Self::from_model_with_mode(km, vals, RowFilterMode::WidenedContinuous, frame)
    }

    pub(crate) fn from_model_with_mode(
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
        let mut violated_linear = IndexedSet::with_universe(num_lin);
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
                violated_linear.insert(slot);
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
        let mut violated_indicators = IndexedSet::with_universe(num_ind);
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
                violated_indicators.insert(slot);
            }
        }

        let mut card_ones = vec![0_i128; num_card];
        let mut violated_cards = IndexedSet::with_universe(num_card);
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
                violated_cards.insert(slot);
            }
        }

        Some(Self {
            mode,
            linear: LinearEvalStore {
                active: active_linear,
                acts,
                overflowed,
                ranges,
                violated: violated_linear,
            },
            indicators: IndicatorEvalStore {
                active: active_ind,
                acts: ind_acts,
                overflowed: ind_overflowed,
                can_ranges: ind_can_ranges,
                must_ranges: ind_must_ranges,
                lit_active: ind_lit_active,
                violated: violated_indicators,
            },
            cards: CardEvalStore {
                ones: card_ones,
                violated: violated_cards,
            },
            has_active_constraints,
        })
    }

    /// Returns the active [`RowFilterMode`] used to initialize this tracker.
    #[must_use]
    pub(crate) const fn mode(&self) -> RowFilterMode {
        self.mode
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
            return row_slot < self.linear.acts.len();
        }

        self.linear.active.get(row_slot).copied().unwrap_or(false)
    }

    /// Returns `true` when indicator `ind_slot` is tracked under the active filter mode.
    #[must_use]
    pub fn is_indicator_active(&self, ind_slot: usize) -> bool {
        if self.mode != RowFilterMode::PureIntegerRows {
            return ind_slot < self.indicators.acts.len();
        }

        self.indicators
            .active
            .get(ind_slot)
            .copied()
            .unwrap_or(false)
    }

    /// Returns total violated constraints across linear, indicator, and cardinality rows.
    #[must_use]
    pub fn total_violated(&self) -> usize {
        self.linear.violated.len() + self.indicators.violated.len() + self.cards.violated.len()
    }

    /// Returns `true` when every tracked constraint holds without violation.
    #[must_use]
    pub fn is_all_satisfied(&self) -> bool {
        self.total_violated() == 0
    }

    /// Returns active violated linear row indices in `O(1)`.
    #[must_use]
    pub fn violated_linear_rows(&self) -> &[usize] {
        self.linear.violated.as_slice()
    }

    /// Returns active violated indicator constraint indices in `O(1)`.
    #[must_use]
    pub fn violated_indicator_rows(&self) -> &[usize] {
        self.indicators.violated.as_slice()
    }

    /// Returns active violated cardinality constraint indices in `O(1)`.
    #[must_use]
    pub fn violated_cardinality_rows(&self) -> &[usize] {
        self.cards.violated.as_slice()
    }

    /// Returns linear row activity at `row_slot` if active and tracked without `i128` overflow.
    #[must_use]
    pub fn linear_activity(&self, row_slot: usize) -> Option<i128> {
        if !self.is_linear_active(row_slot)
            || self
                .linear
                .overflowed
                .get(row_slot)
                .copied()
                .unwrap_or(true)
        {
            return None;
        }

        self.linear.acts.get(row_slot).copied()
    }

    /// Returns the active `(lower, upper)` `i128` range bounds evaluated for linear row `row_slot`
    /// (widened by continuous variable intervals when constructed via
    /// [`Self::from_model_widened_continuous`]).
    #[must_use]
    pub fn linear_range(&self, row_slot: usize) -> (Option<i128>, Option<i128>) {
        self.linear
            .ranges
            .get(row_slot)
            .copied()
            .unwrap_or((None, None))
    }

    /// Returns exact non-negative violation of linear row `row_slot`.
    #[must_use]
    pub fn linear_row_violation(&self, row_slot: usize) -> u128 {
        if !self.is_linear_active(row_slot) {
            return 0;
        }
        if self
            .linear
            .overflowed
            .get(row_slot)
            .copied()
            .unwrap_or(true)
        {
            return 1;
        }
        let act = self.linear.acts.get(row_slot).copied().unwrap_or(0);

        range_exact_violation_i128(self.linear_range(row_slot), act)
    }

    /// Evaluates candidate objective delta in primary level 0 when `col` changes.
    #[must_use]
    pub fn delta_objective(obj_coeffs: &[i64], col: usize, old_val: i64, new_val: i64) -> i128 {
        let c = i128::from(obj_coeffs.get(col).copied().unwrap_or(0));

        c.saturating_mul(i128::from(new_val) - i128::from(old_val))
    }

    pub(super) fn card_violated(card: &model::CardinalitySpec, ones: i128) -> bool {
        let rhs = i128::from(card.rhs);
        !match card.sense {
            problem::constraint::CardinalitySense::AtMost => ones <= rhs,
            problem::constraint::CardinalitySense::AtLeast => ones >= rhs,
            problem::constraint::CardinalitySense::Equal => ones == rhs,
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};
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

    #[test]
    fn indexed_set_supports_constant_time_insert_remove_and_iteration() {
        let mut set = super::stores::IndexedSet::with_universe(5);
        assert!(set.as_slice().is_empty());
        set.insert(1);
        set.insert(3);
        set.insert(1);
        assert_eq!(set.len(), 2);
        assert!(set.as_slice().contains(&1));
        assert!(set.as_slice().contains(&3));
        assert!(!set.as_slice().contains(&2));
        set.remove(1);
        assert!(!set.as_slice().contains(&1));
        assert_eq!(set.as_slice(), &[3]);
        set.set(4, true);
        set.set(3, false);
        assert_eq!(set.as_slice(), &[4]);
    }

    #[test]
    fn widened_initial_overflow_preserves_range_after_recovery() {
        let mut b = problem::builder::Builder::new();
        let x1 = b.add_integer(0, 1).unwrap();
        let coeff = 1_i64 << 40;
        b.add_linear_domain(
            vec![(x1, coeff)],
            domain::Range::AtLeast(1),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        let km = model::Model::from_problem(&b.build().unwrap()).unwrap();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

        let mut vals = vec![0_i64];
        let mut inc = super::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut frame)
            .expect("built");
        assert_eq!(inc.linear.ranges.first().copied(), Some((Some(1), None)));

        // Simulate recovery from overflowed activity: preserved range must still reject 0 < 1.
        if let Some(flag) = inc.linear.overflowed.first_mut() {
            *flag = true;
        }
        if let Some(act) = inc.linear.acts.first_mut() {
            *act = i128::MAX;
        }
        inc.linear.violated.insert(0);
        if let Some(v) = vals.first_mut() {
            *v = 0;
        }
        inc.update_column(&km, 0, i64::MAX, 0, &vals, &mut frame);
        assert!(!inc.is_all_satisfied());
        assert_eq!(inc.linear_row_violation(0), 1);
        let _ = frame.finish();
    }

    #[test]
    fn delta_weighted_violation_overflow_is_never_an_improvement() {
        let coeff = 1_i64 << 40;
        let mut b2 = problem::builder::Builder::new();
        let a1 = b2.add_integer(0, 1).unwrap();
        b2.add_linear_domain(
            vec![(a1, coeff)],
            domain::Range::AtMost(0),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .unwrap();
        let km2 = model::Model::from_problem(&b2.build().unwrap()).unwrap();
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
        let vals = [0_i64];
        let mut inc =
            super::IncrementalRows::from_model_widened_continuous(&km2, &vals, &mut frame)
                .expect("built");
        // Current activity = i128::MAX - 10 (positive violation); adding `coeff * 1` overflows i128.
        if let Some(act) = inc.linear.acts.first_mut() {
            *act = i128::MAX - 10;
        }
        if let Some(flag) = inc.linear.overflowed.first_mut() {
            *flag = false;
        }
        let w = [1_u64];
        let dv = inc.delta_weighted_violation(&km2, 0, 0, 1, &w);
        assert!(
            dv > 0,
            "moving into overflow must score strictly worse than non-overflowed violation (got {dv})"
        );
        let _ = frame.finish();
    }

    #[test]
    fn widened_genuine_i128_overflow_recovers_on_zeroing() {
        let x0 = problem::column::Id::new(0);
        let x1 = problem::column::Id::new(1);
        let x2 = problem::column::Id::new(2);
        let bnd = domain::Bounds::new(0_i64, domain::BOUND_LIMIT).unwrap();
        let cols = problem::column::Columns::new(vec![
            problem::column::Column::new(bnd, problem::column::Integrality::Integer),
            problem::column::Column::new(bnd, problem::column::Integrality::Integer),
            problem::column::Column::new(bnd, problem::column::Integrality::Integer),
        ]);
        let cons =
            problem::constraint::Constraints::new(vec![problem::constraint::Constraint::new(
                problem::constraint::ConstraintKind::Linear(
                    problem::constraint::LinearConstraint::new(
                        vec![(x0, i64::MAX), (x1, i64::MAX), (x2, i64::MAX)],
                        domain::Range::AtLeast(1),
                    ),
                ),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )]);
        let prob = problem::Problem::new(
            cols,
            cons,
            problem::objective::Objectives::default(),
            problem::metadata::TieOrder::default(),
            problem::metadata::PriorityOrder::default(),
            problem::metadata::Annotations::default(),
        );
        let km = model::Model::from_problem(&prob).expect("km");
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));

        // 3 * (i64::MAX * i64::MAX) overflows i128 inside from_model_widened_continuous.
        let mut vals = [i64::MAX, i64::MAX, i64::MAX];
        let mut inc = super::IncrementalRows::from_model_widened_continuous(&km, &vals, &mut frame)
            .expect("built");
        assert_eq!(inc.linear.overflowed.first().copied(), Some(true));
        assert!(inc.linear_activity(0).is_none());
        assert_eq!(inc.linear_row_violation(0), 1);

        // Zeroing all three variables must recover exact activity = 0 (still violating >= 1).
        vals[0] = 0;
        inc.update_column(&km, 0, i64::MAX, 0, &vals, &mut frame);
        vals[1] = 0;
        inc.update_column(&km, 1, i64::MAX, 0, &vals, &mut frame);
        vals[2] = 0;
        inc.update_column(&km, 2, i64::MAX, 0, &vals, &mut frame);
        assert_eq!(inc.linear.overflowed.first().copied(), Some(false));
        assert_eq!(inc.linear_activity(0), Some(0));
        assert_eq!(inc.linear_row_violation(0), 1);
        assert!(!inc.is_all_satisfied());
        let _ = frame.finish();
    }
}
