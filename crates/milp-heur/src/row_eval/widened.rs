//! Continuous-interval widening and checked term evaluation helpers.

use milp_core::{clock, domain, problem, util};
use milp_model::kernel::model;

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
        let (widened, sum, ovf) = eval_widened_terms(km, row.range, terms, vals);
        if ovf || super::range_exact_violation_i128(widened.can_range, sum) > 0 {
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
        let (widened, sum, ovf) = eval_widened_terms(km, ind.range, terms, vals);
        let lit_v = vals.get(ind.literal.slot()).copied().unwrap_or(0);
        let lit_active = ind.active_on.matches_i64(lit_v);
        if indicator_violated_at(
            ind.mode,
            lit_active,
            (!ovf).then_some(sum),
            widened.can_range,
            widened.must_range,
        ) {
            viols = viols.saturating_add(1);
        }
    }

    for (card_slot, card) in km.cardinalities().iter().enumerate() {
        if clock.is_frame_expired() {
            return clock::Budgeted::Incomplete { partial: None };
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
        if super::IncrementalRows::card_violated(card, ones) {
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

pub(super) struct WidenedRangeInfo {
    pub(super) can_range: (Option<i128>, Option<i128>),
    pub(super) must_range: Option<(Option<i128>, Option<i128>)>,
}

/// Returns whether an indicator constraint is violated for `lit_active` and integer-part
/// activity `act` (`None` on checked `i128` overflow, which fails closed as violated).
///
/// Unknown future [`problem::constraint::IndicatorMode`] variants fail closed as violated.
pub(super) fn indicator_violated_at(
    mode: problem::constraint::IndicatorMode,
    lit_active: bool,
    act: Option<i128>,
    can_range: (Option<i128>, Option<i128>),
    must_range: Option<(Option<i128>, Option<i128>)>,
) -> bool {
    let Some(act) = act else {
        return true;
    };
    let can_hold = super::range_exact_violation_i128(can_range, act) == 0;
    let must_hold = must_range.is_some_and(|mr| super::range_exact_violation_i128(mr, act) == 0);

    match mode {
        problem::constraint::IndicatorMode::If => lit_active && !can_hold,
        problem::constraint::IndicatorMode::OnlyIf => !lit_active && must_hold,
        problem::constraint::IndicatorMode::Iff => {
            (lit_active && !can_hold) || (!lit_active && must_hold)
        }
        // Fail closed for future `#[non_exhaustive]` variants.
        _ => true,
    }
}

pub(super) fn eval_widened_terms(
    km: &model::Model,
    range: domain::Range,
    terms: &[model::CsrTerm],
    vals: &[i64],
) -> (WidenedRangeInfo, i128, bool) {
    let cols = km.columns();
    let mut act = 0_i128;
    let mut int_ovf = false;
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
            if int_ovf {
                continue;
            }
            let v = vals.get(slot).copied().unwrap_or(0);
            if let Some(prod) = i128::from(term.coeff).checked_mul(i128::from(v))
                && let Some(next) = act.checked_add(prod)
            {
                act = next;
            } else {
                int_ovf = true;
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
    let mut can_unsat = false;
    let eff_lo = match (lo, cont_max) {
        (Some(l), Some(cm)) => {
            let l128 = i128::from(l);
            match l128.checked_sub(cm) {
                Some(v) => Some(v),
                None if cm < 0 => {
                    can_unsat = true;
                    Some(i128::MAX)
                }
                None => None,
            }
        }
        _ => None,
    };
    let eff_hi = match (hi, cont_min) {
        (Some(h), Some(cm)) => {
            let h128 = i128::from(h);
            match h128.checked_sub(cm) {
                Some(v) => Some(v),
                None if cm > 0 => {
                    can_unsat = true;
                    Some(i128::MIN)
                }
                None => None,
            }
        }
        _ => None,
    };
    let can_range = if can_unsat {
        (Some(i128::MAX), Some(i128::MIN))
    } else {
        (eff_lo, eff_hi)
    };

    let must_lo = match (lo, cont_min) {
        (Some(l), Some(cm)) => {
            let l128 = i128::from(l);
            match l128.checked_sub(cm) {
                Some(v) => Some(Some(v)),
                None if cm < 0 => None,
                None => Some(None),
            }
        }
        (Some(_), None) => None,
        (None, _) => Some(None),
    };
    let must_hi = match (hi, cont_max) {
        (Some(h), Some(cm)) => {
            let h128 = i128::from(h);
            match h128.checked_sub(cm) {
                Some(v) => Some(Some(v)),
                None if cm > 0 => None,
                None => Some(None),
            }
        }
        (Some(_), None) => None,
        (None, _) => Some(None),
    };
    let must_range = match (must_lo, must_hi) {
        (Some(ml), Some(mh)) if !ml.zip(mh).is_some_and(|(a, b)| a > b) => Some((ml, mh)),
        _ => None,
    };

    (
        WidenedRangeInfo {
            can_range,
            must_range,
        },
        act,
        int_ovf,
    )
}

pub(super) fn eval_int_terms_checked(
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

pub(super) fn eval_terms_checked(terms: &[model::CsrTerm], vals: &[i64]) -> (i128, bool) {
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
