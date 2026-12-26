//! Exact `i128` linear row and cardinality activity accumulators, term spreads, and row reaches.

use milp_core::domain;
use milp_core::problem::column;

use crate::kernel::{model, trail};

/// Exact `i128` minimum/maximum row activity accumulator paired with free-term counts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowActivity {
    /// Sum of finite minimum-activity term contributions.
    pub min_finite: i128,
    /// Sum of finite maximum-activity term contributions.
    pub max_finite: i128,
    /// Number of terms contributing `-infinity` to minimum activity.
    pub free_min: u32,
    /// Number of terms contributing `+infinity` to maximum activity.
    pub free_max: u32,
    /// Number of terms whose `i128` product or sum overflowed.
    pub overflow_terms: u32,
}

/// Precomputed endpoints and overflow-safety flag for one column side transition.
#[derive(Clone, Copy, Debug)]
struct EndpointDelta {
    old: domain::Endpoint,
    new: domain::Endpoint,
    changed: bool,
    old_safe_i32: bool,
}

impl EndpointDelta {
    #[inline]
    fn new(old: domain::Endpoint, new: domain::Endpoint) -> Self {
        Self {
            old,
            new,
            changed: old != new,
            old_safe_i32: old.finite().is_some_and(|v| i32::try_from(v).is_ok()),
        }
    }
}

/// Compact precomputed endpoints and flags for a single column box transition.
///
/// Storing `i64` endpoints instead of `Option<i128>` keeps the delta small enough to stay in
/// registers across every incident row update.
#[derive(Clone, Copy, Debug)]
pub(super) struct ColumnDelta {
    lower: EndpointDelta,
    upper: EndpointDelta,
    pub(super) widened: bool,
    pub(super) old_is_one: bool,
    pub(super) new_is_one: bool,
    pub(super) old_can_be_one: bool,
    pub(super) new_can_be_one: bool,
}

impl ColumnDelta {
    #[inline]
    pub(super) fn new(old_box: trail::ColBox, new_box: trail::ColBox) -> Self {
        let lower_widened = match (new_box.lower, old_box.lower) {
            (domain::Endpoint::Free, domain::Endpoint::Finite(_)) => true,
            (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n < o,
            _ => false,
        };
        let upper_widened = match (new_box.upper, old_box.upper) {
            (domain::Endpoint::Free, domain::Endpoint::Finite(_)) => true,
            (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n > o,
            _ => false,
        };
        Self {
            lower: EndpointDelta::new(old_box.lower, new_box.lower),
            upper: EndpointDelta::new(old_box.upper, new_box.upper),
            widened: lower_widened || upper_widened,
            old_is_one: CardActivity::is_one(old_box),
            new_is_one: CardActivity::is_one(new_box),
            old_can_be_one: CardActivity::can_be_one(old_box),
            new_can_be_one: CardActivity::can_be_one(new_box),
        }
    }
}

/// Smallest accepted continuous tightening, as a divisor of the column width.
pub(super) const MIN_GAIN_DIVISOR: i128 = 1_024;

/// Slack below which a row side can still tighten a column, before scaling by its coefficient.
///
/// The derived bound leaves `slack / |a|` of the width, rounded down on an integer column and up
/// on a continuous one, and a continuous bound must also gain `1 / MIN_GAIN_DIVISOR` of the
/// width and at least one. So a side with slack `s` tightens the column exactly when
/// `s < |a| * steps + extra`.
#[derive(Clone, Copy, Debug)]
pub(super) struct BoxReach {
    /// `None` when the box is unbounded.
    steps: Option<i128>,
    extra: i128,
}

impl BoxReach {
    #[inline]
    pub(super) fn new(cbox: trail::ColBox) -> Self {
        let width = match (cbox.lower.finite(), cbox.upper.finite()) {
            (Some(lo), Some(hi)) => i128::from(hi).checked_sub(i128::from(lo)),
            _ => None,
        };
        match (width, cbox.integrality) {
            (Some(w), column::Integrality::Continuous) if w > 0 => {
                let min_gain = w.saturating_sub(1) / MIN_GAIN_DIVISOR;
                Self {
                    steps: w.checked_sub(min_gain.saturating_add(1)),
                    extra: 1,
                }
            }
            _ => Self {
                steps: width,
                extra: 0,
            },
        }
    }

    /// Reach of a term with coefficient `coeff`, saturating when unbounded or overflowing.
    #[inline]
    fn of_term(self, coeff: i64) -> i128 {
        if coeff == 0 {
            return 0;
        }
        self.steps
            .and_then(|steps| i128::from(coeff.unsigned_abs()).checked_mul(steps))
            .map_or(i128::MAX, |scaled| scaled.saturating_add(self.extra))
    }
}

/// Upper bound on the reach of every term of one linear row (see [`BoxReach`]).
///
/// The widest term is read from its current box, so fixing it lowers the bound without a row
/// scan; the other terms share one bound that only a scan lowers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RowReach {
    widest: Option<model::CsrTerm>,
    others: i128,
}

impl RowReach {
    /// A side whose slack is at least this tightens no term under `boxes`.
    #[inline]
    pub(super) fn max(self, boxes: &[trail::ColBox]) -> i128 {
        self.widest.map_or(self.others, |term| {
            let reach = boxes
                .get(term.column.slot())
                .map_or(i128::MAX, |&cbox| BoxReach::new(cbox).of_term(term.coeff));
            self.others.max(reach)
        })
    }

    /// Accounts for the term `coeff * col` widening to a box with `reach`.
    #[inline]
    pub(super) fn widen_term(&mut self, col: column::Id, coeff: i64, reach: BoxReach) {
        if self.widest.is_none_or(|term| term.column != col) {
            self.others = self.others.max(reach.of_term(coeff));
        }
    }
}

/// [`RowReach`] of a row being scanned.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct ReachScan {
    row: RowReach,
    widest_reach: i128,
}

impl ReachScan {
    #[inline]
    pub(super) fn add_term(&mut self, term: model::CsrTerm, reach: BoxReach) {
        let reach = reach.of_term(term.coeff);
        if reach > self.widest_reach {
            self.row.others = self.widest_reach;
            self.row.widest = Some(term);
            self.widest_reach = reach;
        } else {
            self.row.others = self.row.others.max(reach);
        }
    }

    #[inline]
    pub(super) const fn finish(self) -> RowReach {
        self.row
    }
}

impl RowActivity {
    /// Computes exact min/max activity over `terms` and active `boxes`.
    #[must_use]
    pub fn compute(terms: &[model::CsrTerm], boxes: &[trail::ColBox]) -> Self {
        let mut act = Self::default();
        for term in terms {
            let Some(&cbox) = boxes.get(term.column.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(term.coeff, cbox);
        }

        act
    }

    /// Computes exact min/max activity and the row reach in a single pass over `terms`.
    pub(super) fn compute_with_reach(
        terms: &[model::CsrTerm],
        boxes: &[trail::ColBox],
    ) -> (Self, RowReach) {
        let mut act = Self::default();
        let mut reach = ReachScan::default();
        for term in terms {
            // A term without a box counts as overflow, which already stops the row propagating.
            let Some(&cbox) = boxes.get(term.column.slot()) else {
                act.overflow_terms = act.overflow_terms.saturating_add(1);
                continue;
            };
            act.add_term(term.coeff, cbox);
            reach.add_term(*term, BoxReach::new(cbox));
        }

        (act, reach.finish())
    }

    #[inline]
    pub(super) fn term_ends(coeff: i64, cbox: trail::ColBox) -> (Option<i128>, Option<i128>) {
        if coeff == 0 {
            return (Some(0), Some(0));
        }
        let a = i128::from(coeff);
        let mul = |ep: domain::Endpoint| ep.finite().and_then(|v| a.checked_mul(i128::from(v)));
        if coeff > 0 {
            (mul(cbox.lower), mul(cbox.upper))
        } else {
            (mul(cbox.upper), mul(cbox.lower))
        }
    }

    #[inline]
    fn add_ends(&mut self, lo: Option<i128>, hi: Option<i128>) {
        match lo {
            Some(v) => match self.min_finite.checked_add(v) {
                Some(sum) => self.min_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_min = self.free_min.saturating_add(1),
        }
        match hi {
            Some(v) => match self.max_finite.checked_add(v) {
                Some(sum) => self.max_finite = sum,
                None => self.overflow_terms = self.overflow_terms.saturating_add(1),
            },
            None => self.free_max = self.free_max.saturating_add(1),
        }
    }

    pub(super) fn add_term(&mut self, coeff: i64, cbox: trail::ColBox) {
        let (lo, hi) = Self::term_ends(coeff, cbox);
        self.add_ends(lo, hi);
    }

    /// Incrementally updates activity in `O(1)` using precomputed column endpoints,
    /// returning `false` if a full recomputation is needed (e.g. overflow recovery).
    #[inline]
    pub(super) fn try_adjust_term_delta(&mut self, coeff: i64, delta: &ColumnDelta) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        if coeff == 0 {
            return true;
        }
        let a = i128::from(coeff);
        let coeff_safe_i32 = i32::try_from(coeff).is_ok();
        let (min_ep, max_ep) = if coeff > 0 {
            (delta.lower, delta.upper)
        } else {
            (delta.upper, delta.lower)
        };

        // Preserve exact `checked_sub(ov)` overflow recomputation when `min_finite`/`max_finite`
        // may sit near `i128` limits; only skip unchanged endpoints proven overflow-free.
        let skip_min = !min_ep.changed
            && (min_ep.old == domain::Endpoint::Free
                || min_ep.old == domain::Endpoint::Finite(0)
                || (coeff_safe_i32
                    && min_ep.old_safe_i32
                    && i64::try_from(self.min_finite).is_ok()));
        if !skip_min {
            let old_lo = min_ep
                .old
                .finite()
                .and_then(|v| a.checked_mul(i128::from(v)));
            let new_lo = if min_ep.changed {
                min_ep
                    .new
                    .finite()
                    .and_then(|v| a.checked_mul(i128::from(v)))
            } else {
                old_lo
            };
            if !Self::adjust_end(&mut self.min_finite, &mut self.free_min, old_lo, new_lo) {
                return false;
            }
        }
        let skip_max = !max_ep.changed
            && (max_ep.old == domain::Endpoint::Free
                || max_ep.old == domain::Endpoint::Finite(0)
                || (coeff_safe_i32
                    && max_ep.old_safe_i32
                    && i64::try_from(self.max_finite).is_ok()));
        if !skip_max {
            let old_hi = max_ep
                .old
                .finite()
                .and_then(|v| a.checked_mul(i128::from(v)));
            let new_hi = if max_ep.changed {
                max_ep
                    .new
                    .finite()
                    .and_then(|v| a.checked_mul(i128::from(v)))
            } else {
                old_hi
            };
            if !Self::adjust_end(&mut self.max_finite, &mut self.free_max, old_hi, new_hi) {
                return false;
            }
        }

        true
    }

    #[inline]
    fn adjust_end(
        finite_sum: &mut i128,
        free_count: &mut u32,
        old_val: Option<i128>,
        new_val: Option<i128>,
    ) -> bool {
        match (old_val, new_val) {
            (Some(ov), Some(nv)) => {
                let Some(next) = finite_sum.checked_sub(ov).and_then(|x| x.checked_add(nv)) else {
                    return false;
                };
                *finite_sum = next;
            }
            (None, Some(nv)) => {
                *free_count = free_count.saturating_sub(1);
                let Some(next) = finite_sum.checked_add(nv) else {
                    return false;
                };
                *finite_sum = next;
            }
            (Some(ov), None) => {
                *free_count = free_count.saturating_add(1);
                let Some(next) = finite_sum.checked_sub(ov) else {
                    return false;
                };
                *finite_sum = next;
            }
            (None, None) => {}
        }

        true
    }

    pub(super) fn is_infeasible(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && self.free_max == 0
            && self.max_finite < i128::from(min_req)
        {
            return true;
        }
        if let Some(max_req) = hi
            && self.free_min == 0
            && self.min_finite > i128::from(max_req)
        {
            return true;
        }

        false
    }

    pub(super) fn always_satisfied(self, range: domain::Range) -> bool {
        if self.overflow_terms > 0 {
            return false;
        }
        let (lo, hi) = range.bounds();
        if let Some(min_req) = lo
            && (self.free_min > 0 || self.min_finite < i128::from(min_req))
        {
            return false;
        }
        if let Some(max_req) = hi
            && (self.free_max > 0 || self.max_finite > i128::from(max_req))
        {
            return false;
        }

        true
    }

    #[inline]
    pub(super) fn residual_min_from_end(self, t_min: Option<i128>) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        match (self.free_min, t_min) {
            (0, Some(v)) => self.min_finite.checked_sub(v),
            (1, None) => Some(self.min_finite),
            _ => None,
        }
    }

    #[inline]
    pub(super) fn residual_max_from_end(self, t_max: Option<i128>) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        match (self.free_max, t_max) {
            (0, Some(v)) => self.max_finite.checked_sub(v),
            (1, None) => Some(self.max_finite),
            _ => None,
        }
    }

    pub(super) fn residual_min(self, term_coeff: i64, cbox: trail::ColBox) -> Option<i128> {
        if self.overflow_terms > 0 {
            return None;
        }
        let (t_min, _) = Self::term_ends(term_coeff, cbox);
        self.residual_min_from_end(t_min)
    }
}

/// Residual count summary for a native binary cardinality constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CardActivity {
    /// Count of member variables fixed to `1`.
    pub fixed_ones: u32,
    /// Count of member variables that can still take `1` (`upper >= 1`).
    pub max_possible_ones: u32,
}

impl CardActivity {
    pub(super) fn compute(cols: &[column::Id], boxes: &[trail::ColBox]) -> Self {
        let mut fixed_ones = 0_u32;
        let mut max_possible_ones = 0_u32;
        for &col in cols {
            if let Some(&cbox) = boxes.get(col.slot()) {
                if Self::is_one(cbox) {
                    fixed_ones = fixed_ones.saturating_add(1);
                }
                if Self::can_be_one(cbox) {
                    max_possible_ones = max_possible_ones.saturating_add(1);
                }
            }
        }

        Self {
            fixed_ones,
            max_possible_ones,
        }
    }

    pub(super) fn is_one(cbox: trail::ColBox) -> bool {
        matches!(cbox.lower, domain::Endpoint::Finite(v) if v >= 1)
    }

    pub(super) fn can_be_one(cbox: trail::ColBox) -> bool {
        !matches!(cbox.upper, domain::Endpoint::Finite(v) if v <= 0)
    }
}

/// `|coeff| * (upper - lower)` of one row term, `None` when unbounded or overflowing.
#[inline]
pub(super) fn term_spread(coeff: i64, cbox: trail::ColBox) -> Option<i128> {
    if coeff == 0 {
        return Some(0);
    }
    let width = i128::from(cbox.upper.finite()?).checked_sub(i128::from(cbox.lower.finite()?))?;
    i128::from(coeff).checked_abs()?.checked_mul(width)
}
