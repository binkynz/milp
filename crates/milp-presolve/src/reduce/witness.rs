//! Implied-free pivot witness verification and cached row activity spans.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, domain};

use super as reduce;
use super::super::{math, working};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PivotRowIntegrality {
    AllInteger,
    HasContinuous,
}

pub(crate) fn pivot_implied_free_sides_from_rest_span(
    bounds: domain::Bounds,
    open: math::Open,
    a_k: i64,
    rhs_eq: i128,
    rest_span: math::Span,
    row_integrality: PivotRowIntegrality,
) -> (bool, bool) {
    if open.lower_open && open.upper_open {
        return (true, true);
    }
    let a = i128::from(a_k);
    if a == 0 {
        return (false, false);
    }
    let (num_min, num_max, open_min, open_max) = if a > 0 {
        (
            rhs_eq.checked_sub(rest_span.most),
            rhs_eq.checked_sub(rest_span.least),
            rest_span.open_most > 0,
            rest_span.open_least > 0,
        )
    } else {
        (
            rhs_eq.checked_sub(rest_span.least),
            rhs_eq.checked_sub(rest_span.most),
            rest_span.open_least > 0,
            rest_span.open_most > 0,
        )
    };
    let (Some(num_min), Some(num_max)) = (num_min, num_max) else {
        return (false, false);
    };

    let lo_ok = if open.lower_open {
        true
    } else if open_min {
        false
    } else if matches!(row_integrality, PivotRowIntegrality::AllInteger) {
        math::RowMath::ceil_div(num_min, a)
            .is_some_and(|imp_lo| imp_lo >= i128::from(bounds.lower()))
    } else {
        // For continuous pivots (or mixed integer/continuous rows), `num / a >= b.lower()` must
        // hold without integer rounding (`ceil_div` would falsely accept e.g. `-0.5 >= 0`).
        a.checked_mul(i128::from(bounds.lower()))
            .is_some_and(|prod_lo| {
                if a > 0 {
                    num_min >= prod_lo
                } else {
                    num_min <= prod_lo
                }
            })
    };

    let hi_ok = if open.upper_open {
        true
    } else if open_max {
        false
    } else if matches!(row_integrality, PivotRowIntegrality::AllInteger) {
        math::RowMath::floor_div(num_max, a)
            .is_some_and(|imp_hi| imp_hi <= i128::from(bounds.upper()))
    } else {
        a.checked_mul(i128::from(bounds.upper()))
            .is_some_and(|prod_hi| {
                if a > 0 {
                    num_max <= prod_hi
                } else {
                    num_max >= prod_hi
                }
            })
    };

    (lo_ok, hi_ok)
}

/// Workspace view for incident implied-free witness checks.
pub(crate) struct WitnessView<'a> {
    pub(crate) ws: &'a working::Working,
    pub(crate) row_spans: &'a mut reduce::spans::SpanCache,
    pub(crate) row_edits: &'a reduce::subst::edit::RowEdits,
}

pub(crate) fn has_incident_witnesses(
    ws: &working::Working,
    pivot_row_idx: usize,
    col_slot: u32,
    init_sides: (bool, bool),
    row_spans: &mut reduce::spans::SpanCache,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let empty_edits = reduce::subst::edit::RowEdits::rebuilding();
    has_incident_witnesses_with_edits(
        &mut WitnessView {
            ws,
            row_spans,
            row_edits: &empty_edits,
        },
        pivot_row_idx,
        col_slot,
        init_sides,
        cancel,
        clock,
    )
}

pub(crate) fn has_incident_witnesses_with_edits(
    view: &mut WitnessView<'_>,
    pivot_row_idx: usize,
    col_slot: u32,
    init_sides: (bool, bool),
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let ws = view.ws;
    let row_edits = view.row_edits;
    if init_sides.0 && init_sides.1 {
        return true;
    }
    let col_idx = col_slot as usize;
    let (Some(&bounds), Some(&open)) = (ws.cols.boxes.get(col_idx), ws.cols.opens.get(col_idx))
    else {
        return false;
    };
    let Some(inc) = ws.inc.row_inc.get(col_idx) else {
        return false;
    };

    for (pos, &w_idx) in inc.iter().enumerate() {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            return false;
        }
        if w_idx == pivot_row_idx {
            if pos.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
            }
            continue;
        }
        let Some(row) = ws.form.rows.get(w_idx) else {
            if pos.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
            }
            continue;
        };
        if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
            if pos.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
            }
            continue;
        }
        let coeff = row_edits.coeff(w_idx, &row.terms, col_slot);
        if coeff == 0 {
            if pos.is_multiple_of(8) {
                clock.record(clock::CounterFamily::Detection, 1);
            }
            continue;
        }

        // Each single witness row must close all missing sides alongside the pivot row's own
        // implied sides (`init_sides`), without combining one side from row A and one from row B.
        let pending = row_edits.pending_of(w_idx);
        let (mut lo_ok, mut hi_ok) = init_sides;
        let rest_opt = view
            .row_spans
            .span_with_pending(ws, w_idx, pending, clock)
            .and_then(|span| span.without_term(coeff, bounds, open));
        if let Some(rest_span) = rest_opt {
            if !lo_ok
                && row_implies_column_side_from_rest(
                    row,
                    coeff,
                    domain::Side::Lower,
                    bounds.lower(),
                    rest_span,
                )
            {
                lo_ok = true;
            }
            if !hi_ok
                && row_implies_column_side_from_rest(
                    row,
                    coeff,
                    domain::Side::Upper,
                    bounds.upper(),
                    rest_span,
                )
            {
                hi_ok = true;
            }
        } else {
            let scan_wu = u64::try_from(
                row.terms
                    .len()
                    .saturating_add(pending.len())
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1);
            if !lo_ok {
                clock.record(clock::CounterFamily::Detection, scan_wu);
                if row_implies_column_side_with_pending(
                    row,
                    pending,
                    col_slot,
                    domain::Side::Lower,
                    bounds.lower(),
                    &ws.cols.boxes,
                    &ws.cols.opens,
                ) {
                    lo_ok = true;
                }
            }
            if !hi_ok {
                clock.record(clock::CounterFamily::Detection, scan_wu);
                if row_implies_column_side_with_pending(
                    row,
                    pending,
                    col_slot,
                    domain::Side::Upper,
                    bounds.upper(),
                    &ws.cols.boxes,
                    &ws.cols.opens,
                ) {
                    hi_ok = true;
                }
            }
        }

        if lo_ok && hi_ok {
            return true;
        }
    }

    false
}

pub(crate) fn is_implied_free_with_witness(
    ws: &working::Working,
    formula: &working::Formula,
    bounds: domain::Bounds,
    open: math::Open,
    witness: Option<&working::WorkingRow>,
) -> bool {
    let mut lo_ok = open.lower_open;
    let mut hi_ok = open.upper_open;
    if lo_ok && hi_ok {
        return true;
    }
    let denom = i128::from(formula.denom);
    if let Some(span) = math::Span::over(&formula.terms, &ws.cols.boxes, &ws.cols.opens)
        && span.open() == (0, 0)
        && let (Some(num_min), Some(num_max)) = (
            formula.rhs.checked_add(span.least),
            formula.rhs.checked_add(span.most),
        )
    {
        if !lo_ok
            && i128::from(bounds.lower())
                .checked_mul(denom)
                .is_some_and(|scaled_lo| num_min >= scaled_lo)
        {
            lo_ok = true;
        }
        if !hi_ok
            && i128::from(bounds.upper())
                .checked_mul(denom)
                .is_some_and(|scaled_hi| num_max <= scaled_hi)
        {
            hi_ok = true;
        }
    }
    if lo_ok && hi_ok {
        return true;
    }
    let Some(row) = witness else {
        return false;
    };
    if !lo_ok
        && row_implies_column_side(
            row,
            formula.column,
            domain::Side::Lower,
            bounds.lower(),
            &ws.cols.boxes,
            &ws.cols.opens,
        )
    {
        lo_ok = true;
    }
    if !hi_ok
        && row_implies_column_side(
            row,
            formula.column,
            domain::Side::Upper,
            bounds.upper(),
            &ws.cols.boxes,
            &ws.cols.opens,
        )
    {
        hi_ok = true;
    }

    lo_ok && hi_ok
}

fn row_implies_column_side(
    row: &working::WorkingRow,
    col_slot: u32,
    side: domain::Side,
    bound: i64,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> bool {
    row_implies_column_side_with_pending(row, &[], col_slot, side, bound, boxes, opens)
}

fn row_implies_column_side_with_pending(
    row: &working::WorkingRow,
    pending: &[(u32, i64)],
    col_slot: u32,
    side: domain::Side,
    bound: i64,
    boxes: &[domain::Bounds],
    opens: &[math::Open],
) -> bool {
    if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
        return false;
    }
    let mut target_coeff: Option<i64> = None;
    let mut rest_min = 0_i128;
    let mut rest_max = 0_i128;
    let mut open_min = 0_usize;
    let mut open_max = 0_usize;

    for &(slot, coeff) in row.terms.iter().chain(pending.iter()) {
        if slot == col_slot {
            if target_coeff.is_some() || coeff == 0 {
                return false;
            }
            target_coeff = Some(coeff);
            continue;
        }
        if coeff == 0 {
            continue;
        }
        let Ok(idx) = usize::try_from(slot) else {
            return false;
        };
        let (Some(&b), Some(&o)) = (boxes.get(idx), opens.get(idx)) else {
            return false;
        };
        let a = i128::from(coeff);
        if coeff > 0 {
            if o.lower_open {
                open_min = open_min.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| rest_min.checked_add(v))
                else {
                    return false;
                };
                rest_min = next;
            }
            if o.upper_open {
                open_max = open_max.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| rest_max.checked_add(v))
                else {
                    return false;
                };
                rest_max = next;
            }
        } else {
            if o.upper_open {
                open_min = open_min.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.upper()))
                    .and_then(|v| rest_min.checked_add(v))
                else {
                    return false;
                };
                rest_min = next;
            }
            if o.lower_open {
                open_max = open_max.saturating_add(1);
            } else {
                let Some(next) = a
                    .checked_mul(i128::from(b.lower()))
                    .and_then(|v| rest_max.checked_add(v))
                else {
                    return false;
                };
                rest_max = next;
            }
        }
    }

    let Some(a_k) = target_coeff else {
        return false;
    };
    let rest_span = math::Span {
        least: rest_min,
        most: rest_max,
        open_least: open_min,
        open_most: open_max,
    };
    row_implies_column_side_from_rest(row, a_k, side, bound, rest_span)
}

fn row_implies_column_side_from_rest(
    row: &working::WorkingRow,
    coeff: i64,
    side: domain::Side,
    bound: i64,
    rest_span: math::Span,
) -> bool {
    if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
        return false;
    }
    if coeff == 0 {
        return false;
    }
    let a_k = i128::from(coeff);
    let bound_i = i128::from(bound);
    match side {
        domain::Side::Lower => {
            if a_k > 0 {
                rest_span.open_most == 0
                    && row.lower.is_some_and(|l| {
                        l.checked_sub(rest_span.most)
                            .zip(a_k.checked_mul(bound_i))
                            .is_some_and(|(lhs, rhs)| lhs >= rhs)
                    })
            } else {
                rest_span.open_least == 0
                    && row.upper.is_some_and(|u| {
                        rest_span
                            .least
                            .checked_sub(u)
                            .zip(
                                a_k.checked_neg()
                                    .and_then(|abs_a| abs_a.checked_mul(bound_i)),
                            )
                            .is_some_and(|(lhs, rhs)| lhs >= rhs)
                    })
            }
        }
        domain::Side::Upper => {
            if a_k > 0 {
                rest_span.open_least == 0
                    && row.upper.is_some_and(|u| {
                        u.checked_sub(rest_span.least)
                            .zip(a_k.checked_mul(bound_i))
                            .is_some_and(|(lhs, rhs)| lhs <= rhs)
                    })
            } else {
                rest_span.open_most == 0
                    && row.lower.is_some_and(|l| {
                        rest_span
                            .most
                            .checked_sub(l)
                            .zip(
                                a_k.checked_neg()
                                    .and_then(|abs_a| abs_a.checked_mul(bound_i)),
                            )
                            .is_some_and(|(lhs, rhs)| lhs <= rhs)
                    })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::{reduce, working};

    #[test]
    fn has_incident_witnesses_meters_cached_and_fallback_scans() {
        let tag = |i| problem::constraint::Origin::Model(problem::constraint::Tag::new(i));
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 10).expect("x");
        let y = b.add_integer(0, 10).expect("y");
        let mut fixed_cols = Vec::with_capacity(2_050);
        for _ in 0..2_050_usize {
            fixed_cols.push(
                b.add_integer(domain::BOUND_LIMIT, domain::BOUND_LIMIT)
                    .expect("fixed"),
            );
        }
        b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::Equal(5), tag(0))
            .expect("r0");
        b.add_linear_domain(vec![(x, 1)], domain::Range::AtLeast(0), tag(1))
            .expect("r1");
        b.objective(vec![(x, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        // Populate row 1 with enough large terms that `Span::over` overflows `i128`, exercising
        // the fallback `row_implies_column_side` scan and verifying `DetClock` metering.
        let mut overflow_terms = Vec::with_capacity(2_051);
        overflow_terms.push((0_u32, 1_i64));
        for i in 0..fixed_cols.len() {
            if let Ok(slot) = u32::try_from(i.saturating_add(2)) {
                overflow_terms.push((slot, i64::MAX));
            }
        }
        if let Some(row1) = ws.form.rows.get_mut(1) {
            row1.terms = overflow_terms;
            row1.lower = Some(0);
        }
        let mut row_spans = reduce::spans::SpanCache::pass_through();
        let before = clk.spent_sub_ticks();
        let found = super::has_incident_witnesses(
            &ws,
            0,
            0,
            (false, false),
            &mut row_spans,
            None,
            &mut clk,
        );
        assert!(!found);
        assert!(clk.spent_sub_ticks() > before);
    }
}
