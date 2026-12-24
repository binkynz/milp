//! Coefficient-tightening record replay helpers for linear rows and indicators.

use milp_core::{clock, domain, problem};

use super::super as replay;
use super::super::super::{clique, indicator_shadow, math, working};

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

fn try_apply_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    (lower, upper): (Option<i128>, Option<i128>),
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(mut row) = ws.form.rows.get(r_idx).cloned() else {
        return false;
    };
    row.lower = lower;
    row.upper = upper;
    let Some(next) =
        compute_tightened_coeff_bounds(ws, &row.terms, lower, upper, col_slot, new_coeff)
    else {
        return false;
    };
    if !matches_box_span_tighten(
        ws,
        &row.terms,
        (lower, upper),
        col_slot,
        next.old_coeff,
        new_coeff,
    ) && !indicator_shadow::matches_indicator_big_m_tighten(ws, &row, col_slot, new_coeff)
        && !clique::coeff::verify_row_coeff_tighten_with_cliques(
            ws, &row, col_slot, new_coeff, clock,
        )
    {
        return false;
    }
    if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
        row_mut.lower = next.lower;
        row_mut.upper = next.upper;
    }
    ws.replace_row_terms(r_idx, next.terms);
    true
}

pub(super) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let row_sides = |ws: &working::Working| {
        ws.form
            .rows
            .get(r_idx)
            .filter(|row| super::is_open_linear_row(row))
            .map(|row| (row.lower, row.upper))
    };
    if ws.cols.eliminated.get(col_slot as usize).copied() != Some(false) {
        return false;
    }
    let Some(sides) = row_sides(ws) else {
        return false;
    };
    if try_apply_coefficient_tightened(ws, r_idx, sides, col_slot, new_coeff, clock) {
        return true;
    }
    // Presolve drops a redundant side without logging it. Bounds tightened since then can make
    // both sides redundant, so the log does not say which one went: either drop is exact, and
    // only the side matching the recorded coefficient verifies.
    if let (Some(lo), Some(hi)) = sides
        && let Some(row) = ws.form.rows.get(r_idx)
        && math::Span::over(&row.terms, &ws.cols.boxes, &ws.cols.opens)
            .is_some_and(|span| span.always_satisfied(Some(lo), Some(hi)))
    {
        return [(Some(lo), None), (None, Some(hi))]
            .into_iter()
            .any(|one_sided| {
                try_apply_coefficient_tightened(ws, r_idx, one_sided, col_slot, new_coeff, clock)
            });
    }
    clique::coeff::drop_redundant_row_side(ws, r_idx, clock)
        && row_sides(ws).is_some_and(|dropped| {
            try_apply_coefficient_tightened(ws, r_idx, dropped, col_slot, new_coeff, clock)
        })
}

pub(super) fn replay_indicator_coefficient_tightened(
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

type ScaledPayload = (Vec<(u32, i64)>, Option<i128>, Option<i128>);

fn match_scaled_payload(
    terms: &[(u32, i64)],
    lower: Option<i128>,
    upper: Option<i128>,
    gcd: u64,
    ws: &working::Working,
) -> Option<ScaledPayload> {
    match math::RowMath::scale_row(
        terms,
        lower,
        upper,
        &ws.cols.boxes,
        &ws.cols.opens,
        &ws.cols.kinds,
    ) {
        math::ScaleResult::Scaled {
            terms,
            lower,
            upper,
            gcd: exact_g,
        } if exact_g == gcd => Some((terms, lower, upper)),
        _ => None,
    }
}

pub(in super::super) fn replay_row_scaled_step(
    ws: &mut working::Working,
    row: problem::constraint::Id,
    gcd: u64,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    if let Some(&r_idx) = ws
        .form
        .orig_row_map
        .get(row.slot())
        .and_then(|o| o.as_ref())
    {
        if !ws.form.rows.get(r_idx).is_some_and(|r| r.live) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
        let mut scaled = ws
            .form
            .rows
            .get(r_idx)
            .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        if scaled.is_none()
            && matches!(
                ws.fold_linear_row_in_place(r_idx),
                Some(working::BoundUpdate::Updated)
            )
        {
            scaled = ws
                .form
                .rows
                .get(r_idx)
                .and_then(|r| match_scaled_payload(&r.terms, r.lower, r.upper, gcd, ws));
        }
        let Some((terms, lower, upper)) = scaled else {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.form.rows.get_mut(r_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_row_terms(r_idx, terms);
        return Ok(());
    }

    if let Some(i_idx) = ws
        .form
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(row))
    {
        let Some((terms, lower, upper)) = ws
            .form
            .indicators
            .get(i_idx)
            .and_then(|ind| match_scaled_payload(&ind.terms, ind.lower, ind.upper, gcd, ws))
        else {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        };
        if let Some(dst) = ws.form.indicators.get_mut(i_idx) {
            dst.lower = lower;
            dst.upper = upper;
        }
        ws.replace_indicator_terms(i_idx, terms);
        return Ok(());
    }

    Err(replay::ReplayError::InvalidRecord { index: idx })
}
