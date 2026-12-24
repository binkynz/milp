//! Equality substitution replay handler with implied-free and witness verification.

use milp_core::{clock, problem};

use super::super as replay;
use super::super::super::{math, reduce, working};

fn try_apply_equality_substitution(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(col_idx) = usize::try_from(col_slot).ok() else {
        return false;
    };
    let Some(eq_snap) = ws
        .form
        .rows
        .get(r_idx)
        .and_then(|r| match (r.lower, r.upper) {
            (Some(lo), Some(hi)) if super::is_open_linear_row(r) && lo == hi => {
                let &(_, a_piv) = r.terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
                let row_integrality = if r.terms.iter().all(|&(s, c)| {
                    c == 0
                        || matches!(
                            ws.cols.kinds.get(s as usize),
                            Some(problem::column::Integrality::Integer)
                        )
                }) {
                    reduce::witness::PivotRowIntegrality::AllInteger
                } else {
                    reduce::witness::PivotRowIntegrality::HasContinuous
                };
                let rest_span = math::Span::over(&r.terms, &ws.cols.boxes, &ws.cols.opens)
                    .and_then(|sp| {
                        sp.without_term(
                            a_piv,
                            ws.cols.boxes.get(col_idx).copied()?,
                            ws.cols.opens.get(col_idx).copied()?,
                        )
                    });
                Some((lo, a_piv, row_integrality, rest_span))
            }
            _ => None,
        })
    else {
        return false;
    };
    let (eq_rhs, a_piv, row_integrality, rest_span) = eq_snap;
    let (Some(&bounds), Some(&open)) = (ws.cols.boxes.get(col_idx), ws.cols.opens.get(col_idx))
    else {
        return false;
    };
    let init_sides = rest_span.map_or((false, false), |rest_sp| {
        reduce::witness::pivot_implied_free_sides_from_rest_span(
            bounds,
            open,
            a_piv,
            eq_rhs,
            rest_sp,
            row_integrality,
        )
    });
    let mut row_spans = reduce::spans::SpanCache::pass_through();
    let implied_or_witness = (init_sides.0 && init_sides.1)
        || reduce::witness::has_incident_witnesses(
            ws,
            r_idx,
            col_slot,
            init_sides,
            &mut row_spans,
            None,
            clock,
        );
    if !implied_or_witness {
        return false;
    }
    let Some(formula) =
        super::build_row_formula_for_replay(ws, r_idx, col_slot, eq_rhs, expected_denom)
    else {
        return false;
    };
    let mut ignored = reduce::subst::edit::RowEdits::rebuilding();
    matches!(
        reduce::subst::apply::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            formula,
            reduce::subst::SubstitutionRecordKind::Equality,
            &mut ignored,
            clock,
        ),
        Ok(true)
    )
}

pub(in super::super) fn replay_equality_substitution(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Some(&r_idx) = ws
        .form
        .orig_row_map
        .get(row.slot())
        .and_then(|o| o.as_ref())
    else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    replay_equality_substitution_at_row(ws, column, r_idx, expected_denom, clock, idx)
}

pub(in super::super) fn replay_equality_substitution_at_row(
    ws: &mut working::Working,
    column: problem::column::Id,
    r_idx: usize,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !super::is_open_pivot_column(ws, col_slot as usize)
        || !ws
            .form
            .rows
            .get(r_idx)
            .is_some_and(super::is_open_linear_row)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if try_apply_equality_substitution(ws, r_idx, col_slot, expected_denom, clock) {
        return Ok(());
    }
    if matches!(
        ws.fold_linear_row_in_place(r_idx),
        Some(working::BoundUpdate::Updated)
    ) && try_apply_equality_substitution(ws, r_idx, col_slot, expected_denom, clock)
    {
        return Ok(());
    }
    Err(replay::ReplayError::InvalidRecord { index: idx })
}
