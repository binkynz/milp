//! Implied-free pivot witness verification and cached row activity spans.
//!
//! # References
//!
//! - Tobias Achterberg, Robert E. Bixby, Zonghao Gu, Edward Rothberg, and Dieter
//!   Weninger (2020). Presolve reductions in mixed integer programming. INFORMS
//!   Journal on Computing 32(2):473-506.

use milp_core::{clock, domain};

use super::{math, reduce, working};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PivotRowIntegrality {
    AllInteger,
    HasContinuous,
}

pub(super) fn pivot_implied_free_sides_from_rest_span(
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

pub(super) fn has_incident_witnesses_metered(
    ws: &working::Working,
    pivot_row_idx: usize,
    col_slot: u32,
    init_sides: (bool, bool),
    row_span_cache: &mut Vec<Option<Option<math::Span>>>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> bool {
    let (mut lo_ok, mut hi_ok) = init_sides;
    if lo_ok && hi_ok {
        return true;
    }
    let col_idx = col_slot as usize;
    let (Some(&bounds), Some(&open)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx)) else {
        return false;
    };
    let Some(inc) = ws.row_inc.get(col_idx) else {
        return false;
    };

    let mut skipped_batch = 0_usize;
    for &w_idx in inc {
        if w_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.rows.get(w_idx) else {
            continue;
        };
        if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
            skipped_batch = skipped_batch.saturating_add(1);
            if skipped_batch >= 16 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
                skipped_batch = 0;
                if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
                    return false;
                }
            }
            continue;
        }
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            if skipped_batch > 0 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
            }
            return false;
        }

        let coeff = reduce::row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            skipped_batch = skipped_batch.saturating_add(1);
            continue;
        }
        clock.record(clock::CounterFamily::Detection, 1);

        let rest_opt = cached_row_span(ws, w_idx, row_span_cache, clock)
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
            // Span overflow fallback keeps the slower O(row_len) scan explicitly charged.
            clock.record(
                clock::CounterFamily::Detection,
                u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            if !lo_ok
                && row_implies_column_side(
                    row,
                    col_slot,
                    domain::Side::Lower,
                    bounds.lower(),
                    &ws.boxes,
                    &ws.opens,
                )
            {
                lo_ok = true;
            }
            if !hi_ok
                && row_implies_column_side(
                    row,
                    col_slot,
                    domain::Side::Upper,
                    bounds.upper(),
                    &ws.boxes,
                    &ws.opens,
                )
            {
                hi_ok = true;
            }
        }

        if lo_ok && hi_ok {
            if skipped_batch > 0 {
                clock.record(
                    clock::CounterFamily::Detection,
                    u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
                );
            }
            return true;
        }
    }

    if skipped_batch > 0 {
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(skipped_batch.div_ceil(8)).unwrap_or(1),
        );
    }
    false
}

pub(super) fn is_implied_free_with_witness(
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
    if let Some(span) = math::Span::over(&formula.terms, &ws.boxes, &ws.opens)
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
            &ws.boxes,
            &ws.opens,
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
            &ws.boxes,
            &ws.opens,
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
    if !row.live || row.guard != working::Guard::Open || row.shadow_of_indicator.is_some() {
        return false;
    }
    let mut target_coeff: Option<i64> = None;
    let mut rest_min = 0_i128;
    let mut rest_max = 0_i128;
    let mut open_min = 0_usize;
    let mut open_max = 0_usize;

    for &(slot, coeff) in &row.terms {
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

pub(super) fn cached_row_span(
    ws: &working::Working,
    r_idx: usize,
    cache: &mut Vec<Option<Option<math::Span>>>,
    clock: &mut clock::DetClock,
) -> Option<math::Span> {
    if r_idx >= cache.len() {
        cache.resize(ws.rows.len(), None);
    }
    if let Some(Some(span_opt)) = cache.get(r_idx).copied() {
        return span_opt;
    }
    let row = ws.rows.get(r_idx)?;
    clock.record(
        clock::CounterFamily::Detection,
        u64::try_from(row.terms.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let computed = math::Span::over(&row.terms, &ws.boxes, &ws.opens);
    if let Some(slot) = cache.get_mut(r_idx) {
        *slot = Some(computed);
    }
    computed
}
