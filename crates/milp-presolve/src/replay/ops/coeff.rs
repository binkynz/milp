//! Coefficient-tightening record replay helpers for linear rows and indicators.

use milp_core::{clock, domain, problem};

use super::super::super::{clique, indicator_shadow, math, working};
use super::is_open_linear_row;

struct TightenedRowPayload {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
    old_coeff: i64,
}

fn compute_tightened_coeff_bounds(
    ws: &working::Working,
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    col_slot: u32,
    new_coeff: i64,
) -> Option<TightenedRowPayload> {
    if lower.is_none() == upper.is_none() {
        return None;
    }
    let &(_, old_a) = terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
    if old_a == new_coeff || new_coeff == 0 || !domain::Coefficient::admits(i128::from(new_coeff)) {
        return None;
    }
    let col_idx = usize::try_from(col_slot).ok()?;
    if !math::RowMath::is_unit_span_integer(col_idx, &ws.cols.boxes, &ws.cols.opens, &ws.cols.kinds)
    {
        return None;
    }
    let col_box = ws.cols.boxes.get(col_idx)?;
    let l = i128::from(col_box.lower());
    let lp1 = l.checked_add(1)?;
    let (next_lo, next_hi) = match (lower, upper) {
        (None, Some(u)) => {
            let next_u = if old_a > 0 && new_coeff > 0 && new_coeff < old_a {
                let d = i128::from(old_a).checked_sub(i128::from(new_coeff))?;
                d.checked_mul(lp1).and_then(|s| u.checked_sub(s))
            } else if old_a < 0 && new_coeff < 0 && new_coeff > old_a {
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(l).and_then(|s| u.checked_add(s))
            } else {
                None
            };
            let nu = next_u.filter(|&v| math::side_fits(v))?;
            (None, Some(nu))
        }
        (Some(lo), None) => {
            let next_l = if old_a < 0 && new_coeff < 0 && new_coeff > old_a {
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(lp1).and_then(|s| lo.checked_add(s))
            } else if old_a > 0 && new_coeff > 0 && new_coeff < old_a {
                let d = i128::from(old_a).checked_sub(i128::from(new_coeff))?;
                d.checked_mul(l).and_then(|s| lo.checked_sub(s))
            } else {
                None
            };
            let nl = next_l.filter(|&v| math::side_fits(v))?;
            (Some(nl), None)
        }
        _ => return None,
    };

    let mut next_terms = Vec::with_capacity(terms.len());
    for &(s, c) in terms {
        if s == col_slot {
            next_terms.push((s, new_coeff));
        } else {
            next_terms.push((s, c));
        }
    }
    Some(TightenedRowPayload {
        terms: next_terms,
        lower: next_lo,
        upper: next_hi,
        old_coeff: old_a,
    })
}

fn matches_box_span_tighten(
    ws: &working::Working,
    terms: &[(u32, i64)],
    row_bounds: (Option<i128>, Option<i128>),
    col_slot: u32,
    old_coeff: i64,
    new_coeff: i64,
) -> bool {
    let Some(col_box) = ws.cols.boxes.get(col_slot as usize) else {
        return false;
    };
    let Some(span) = math::Span::over(terms, &ws.cols.boxes, &ws.cols.opens) else {
        return false;
    };
    math::RowMath::try_step_unit_span_tighten(row_bounds, span, col_box.lower(), old_coeff)
        .is_some_and(|step| step.new_coeff == new_coeff)
}

pub(in crate::replay) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    for attempt in 0..2 {
        let Some(row) = ws.form.rows.get(r_idx).cloned() else {
            return false;
        };
        if !is_open_linear_row(&row)
            || ws.cols.eliminated.get(col_slot as usize).copied() != Some(false)
        {
            return false;
        }
        let next = compute_tightened_coeff_bounds(
            ws, &row.terms, row.lower, row.upper, col_slot, new_coeff,
        );
        if let Some(next) = next
            && (matches_box_span_tighten(
                ws,
                &row.terms,
                (row.lower, row.upper),
                col_slot,
                next.old_coeff,
                new_coeff,
            ) || indicator_shadow::matches_indicator_big_m_tighten(
                ws, &row, col_slot, new_coeff,
            ) || clique::verify_row_coeff_tighten_with_cliques(
                ws, &row, col_slot, new_coeff, clock,
            ))
        {
            if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
                row_mut.lower = next.lower;
                row_mut.upper = next.upper;
            }
            ws.replace_row_terms(r_idx, next.terms);
            return true;
        }
        if attempt != 0 || !clique::drop_redundant_row_side(ws, r_idx, clock) {
            return false;
        }
    }
    false
}

pub(in crate::replay) fn replay_indicator_coefficient_tightened(
    ws: &mut working::Working,
    i_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    let Some(ind) = ws.form.indicators.get(i_idx).cloned() else {
        return false;
    };
    if !ind.live
        || !matches!(ind.mode, problem::constraint::IndicatorMode::If)
        || ws.cols.eliminated.get(col_slot as usize).copied() != Some(false)
    {
        return false;
    }
    let Some(next) =
        compute_tightened_coeff_bounds(ws, &ind.terms, ind.lower, ind.upper, col_slot, new_coeff)
    else {
        return false;
    };
    if !matches_box_span_tighten(
        ws,
        &ind.terms,
        (ind.lower, ind.upper),
        col_slot,
        next.old_coeff,
        new_coeff,
    ) {
        return false;
    }
    if let Some(ind_mut) = ws.form.indicators.get_mut(i_idx) {
        ind_mut.lower = next.lower;
        ind_mut.upper = next.upper;
    }
    ws.replace_indicator_terms(i_idx, next.terms);
    true
}
