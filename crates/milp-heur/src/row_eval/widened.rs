//! Continuous-interval widening and checked term evaluation helpers.

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::model;

use super::stores;

/// Scan ops for evaluating one row of `len` terms: the integrality/widening pass and the
/// exact activity pass at the base-row `len / 4` term rate, plus one op for the per-row
/// range build and violated-list bookkeeping.
pub(super) fn row_eval_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(4).saturating_add(1))
}

/// Counts violated linear, indicator, and cardinality constraints using
/// continuous-interval widening, metered incrementally on `clock`.
///
/// An expired frame ends the scan as [`clock::Budgeted::Incomplete`] without a partial count,
/// since the rows seen so far bound the violations only from below.
pub fn count_widened_row_violations(
    km: &model::Model,
    vals: &[i64],
    clock: &mut clock::DetClock,
) -> clock::Budgeted<usize> {
    let mut viols = 0_usize;

    for (r, row) in km.linear_rows().iter().enumerate() {
        if clock.is_frame_expired() {
            return clock::Budgeted::Incomplete { partial: None };
        }
        let terms = km.linear_terms(r);
        clock.record(clock::CounterFamily::Scan, row_eval_ops(terms.len()));
        let eval = eval_widened_terms(km, row.range, terms, vals);
        if eval.overflowed || super::range_exact_violation_i128(eval.can_range, eval.act) > 0 {
            viols = viols.saturating_add(1);
        }
    }

    for (ind_slot, ind) in km.indicators().iter().enumerate() {
        if clock.is_frame_expired() {
            return clock::Budgeted::Incomplete { partial: None };
        }
        let terms = km.indicator_terms(ind_slot);
        clock.record(
            clock::CounterFamily::Scan,
            row_eval_ops(terms.len().saturating_add(1)),
        );
        let eval = eval_widened_terms(km, ind.range, terms, vals);
        if stores::IndicatorRow::new(ind, vals, &eval).is_violated() {
            viols = viols.saturating_add(1);
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            return clock::Budgeted::Incomplete { partial: None };
        }
        let members = km.cardinality_columns(card_slot);
        clock.record_scan(members.len().div_ceil(8).max(1));
        if cardinality_excess(card, count_ones(members, vals)) > 0 {
            viols = viols.saturating_add(1);
        }
    }

    clock::Budgeted::Complete(viols)
}

pub(super) fn terms_all_integer(cols: &[model::ColumnSpec], terms: &[model::CsrTerm]) -> bool {
    terms.iter().all(|t| {
        t.coeff == 0
            || cols
                .get(t.column.slot())
                .is_some_and(|c| c.integrality == problem::column::Integrality::Integer)
    })
}

/// Sum of the member values of a cardinality constraint.
pub(super) fn count_ones(members: &[problem::column::Id], vals: &[i64]) -> i128 {
    members.iter().fold(0_i128, |ones, c| {
        ones.saturating_add(i128::from(vals.get(c.slot()).copied().unwrap_or(0)))
    })
}

/// How far `ones` is from satisfying `card`.
pub(super) fn cardinality_excess(card: &model::CardinalitySpec, ones: i128) -> i128 {
    let over = ones.saturating_sub(i128::from(card.rhs));

    match card.sense {
        problem::constraint::CardinalitySense::AtMost => over.max(0),
        problem::constraint::CardinalitySense::AtLeast => over.saturating_neg().max(0),
        problem::constraint::CardinalitySense::Equal => over.saturating_abs(),
    }
}

/// Integer part of a row at a point, and the ranges it is held to.
pub(super) struct RowEval {
    /// Partial sum when it `overflowed`.
    pub(super) act: i128,
    pub(super) overflowed: bool,
    /// Integer activities that some values of the continuous columns complete to a held row.
    pub(super) can_range: stores::Bounds,
    /// Integer activities that all of them do, if any.
    pub(super) must_range: Option<stores::Bounds>,
}

/// Evaluates a row at `vals`, widened by its continuous columns if `mode` asks for that.
pub(super) fn eval_row(
    km: &model::Model,
    mode: super::RowFilterMode,
    range: domain::Range,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> RowEval {
    if mode == super::RowFilterMode::WidenedContinuous {
        return eval_widened_terms(km, range, terms, vals);
    }
    let (lo, hi) = range.bounds();
    let exact = (lo.map(i128::from), hi.map(i128::from));
    let (act, overflowed) = eval_terms_checked(km, mode, terms, vals);

    RowEval {
        act,
        overflowed,
        can_range: exact,
        must_range: Some(exact),
    }
}

/// Exact range of the continuous part of a row; `None` when a side is unbounded or overflows.
struct ContinuousSpan {
    min: Option<i128>,
    max: Option<i128>,
}

impl ContinuousSpan {
    fn add(&mut self, coeff: i64, spec: &model::ColumnSpec) {
        let at = |bound: domain::Endpoint| {
            let bound = i128::from(bound.finite()?);
            i128::from(coeff).checked_mul(bound)
        };
        let (lo, hi) = if coeff > 0 {
            (at(spec.lower), at(spec.upper))
        } else {
            (at(spec.upper), at(spec.lower))
        };
        let sum = |a: Option<i128>, b: Option<i128>| a?.checked_add(b?);
        self.min = sum(self.min, lo);
        self.max = sum(self.max, hi);
    }

    /// The `can_range` and `must_range` this part leaves for a row in `range`.
    fn widen(&self, range: domain::Range) -> (stores::Bounds, Option<stores::Bounds>) {
        let (lo, hi) = range.bounds();
        let open = Side::At(None);
        let can_lo = lo
            .zip(self.max)
            .map_or(open, |(l, part)| Side::lower(l, part));
        let can_hi = hi
            .zip(self.min)
            .map_or(open, |(h, part)| Side::upper(h, part));
        let can_range = match (can_lo, can_hi) {
            (Side::At(lo), Side::At(hi)) => (lo, hi),
            _ => (Some(i128::MAX), Some(i128::MIN)),
        };

        let must_lo = lo.map_or(open, |l| {
            self.min
                .map_or(Side::Unreachable, |part| Side::lower(l, part))
        });
        let must_hi = hi.map_or(open, |h| {
            self.max
                .map_or(Side::Unreachable, |part| Side::upper(h, part))
        });
        let must_range = match (must_lo, must_hi) {
            (Side::At(lo), Side::At(hi)) if !lo.zip(hi).is_some_and(|(l, h)| l > h) => {
                Some((lo, hi))
            }
            _ => None,
        };

        (can_range, must_range)
    }
}

/// One side of an activity range after moving a part of the row to the other side.
#[derive(Clone, Copy)]
enum Side {
    /// The bound, or `None` when every `i128` meets it.
    At(Option<i128>),
    /// No `i128` meets the bound.
    Unreachable,
}

impl Side {
    /// `bound - part` as a lower bound.
    fn lower(bound: i64, part: i128) -> Self {
        Self::shifted(bound, part, part < 0)
    }

    /// `bound - part` as an upper bound.
    fn upper(bound: i64, part: i128) -> Self {
        Self::shifted(bound, part, part > 0)
    }

    fn shifted(bound: i64, part: i128, overflow_excludes_all: bool) -> Self {
        match i128::from(bound).checked_sub(part) {
            None if overflow_excludes_all => Self::Unreachable,
            shifted => Self::At(shifted),
        }
    }
}

/// `act` after a column with `coeff` moves by `delta`, or `None` on overflow. `delta` is a value or
/// a difference of two, so its size is below `2^64` and the product always fits.
#[inline]
pub(super) fn moved_activity(act: i128, coeff: i64, delta: i128) -> Option<i128> {
    debug_assert!(delta.unsigned_abs() < 1_u128 << 64);

    act.checked_add(i128::from(coeff).wrapping_mul(delta))
}

fn eval_widened_terms(
    km: &model::Model,
    range: domain::Range,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> RowEval {
    let mut act = 0_i128;
    let mut overflowed = false;
    let mut continuous = ContinuousSpan {
        min: Some(0),
        max: Some(0),
    };
    for term in terms {
        let slot = term.column.slot();
        let Some(spec) = km.columns().get(slot).filter(|_| term.coeff != 0) else {
            continue;
        };
        if spec.integrality != problem::column::Integrality::Integer {
            continuous.add(term.coeff, spec);
        } else if !overflowed {
            let val = vals.get(slot).copied().unwrap_or(0);
            match moved_activity(act, term.coeff, i128::from(val)) {
                Some(next) => act = next,
                None => overflowed = true,
            }
        }
    }
    let (can_range, must_range) = continuous.widen(range);

    RowEval {
        act,
        overflowed,
        can_range,
        must_range,
    }
}

/// Exact activity of `terms` at `vals`, without the continuous columns if `mode` widens rows by
/// them. Returns the partial sum and `true` on overflow.
pub(super) fn eval_terms_checked(
    km: &model::Model,
    mode: super::RowFilterMode,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> (i128, bool) {
    let is_widened = mode == super::RowFilterMode::WidenedContinuous;
    let mut act = 0_i128;
    for term in terms {
        let slot = term.column.slot();
        if is_widened
            && km
                .columns()
                .get(slot)
                .is_some_and(|s| s.integrality != problem::column::Integrality::Integer)
        {
            continue;
        }
        let val = vals.get(slot).copied().unwrap_or(0);
        let Some(next) = moved_activity(act, term.coeff, i128::from(val)) else {
            return (act, true);
        };
        act = next;
    }

    (act, false)
}
