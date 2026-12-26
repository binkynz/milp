//! Per-record replay step helpers for linear bounds, probing aggregation, and structural updates.

use milp_core::{clock, domain, problem};

use super as replay;
use super::super::{clean, clique, record, working};

pub(super) fn parse_admitted_column_slot(
    ws: &working::Working,
    column: problem::column::Id,
    idx: usize,
) -> Result<u32, replay::ReplayError> {
    let Ok(slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if (slot as usize) >= ws.cols.boxes.len() {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    Ok(slot)
}

pub(super) fn resolve_row_ref(ws: &working::Working, r: record::RowRef) -> Option<usize> {
    match r {
        record::RowRef::Original(id) => ws.form.orig_row_map.get(id.slot()).and_then(|o| *o),
        record::RowRef::Synthetic(syn_id) => {
            ws.form.synthetic_row_map.get(syn_id as usize).copied()
        }
    }
}

pub(super) fn replay_bound_tightened_step(
    ws: &mut working::Working,
    (column, lower, upper, fixing): (
        problem::column::Id,
        Option<i64>,
        Option<i64>,
        record::Fixing,
    ),
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<Option<replay::ReplayReport>, replay::ReplayError> {
    let slot = parse_admitted_column_slot(ws, column, idx)?;
    if lower.is_none() && upper.is_none() {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if lower.is_some_and(|lo| !domain::Bounds::admits(i128::from(lo)))
        || upper.is_some_and(|hi| !domain::Bounds::admits(i128::from(hi)))
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if let (Some(lo), Some(hi)) = (lower, upper)
        && lo > hi
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let lo_infeasible = lower.is_some_and(|lo| {
        ws.tighten_bound(slot, domain::Side::Lower, lo, fixing, None)
            == working::BoundUpdate::Infeasible
    });
    let hi_infeasible = !lo_infeasible
        && upper.is_some_and(|hi| {
            ws.tighten_bound(slot, domain::Side::Upper, hi, fixing, None)
                == working::BoundUpdate::Infeasible
        });
    if lo_infeasible || hi_infeasible {
        if let Some(c) = contradiction
            && replay::contradiction::is_same_contradiction_column(c, column)
        {
            return Ok(Some(replay::ReplayReport {
                records_checked: idx.saturating_add(1),
                minimal_dependency: replay::extract_dependency(records, idx.saturating_add(1), c),
                contradiction_confirmed: true,
            }));
        }
        return Err(replay::ReplayError::InconsistentBound {
            index: idx,
            column: slot,
        });
    }
    Ok(None)
}

pub(super) fn replay_coefficient_tightened_step(
    ws: &mut working::Working,
    row: problem::constraint::Id,
    column: problem::column::Id,
    coeff: i64,
    cliques: Option<&clique::coeff::IndexedCliques>,
    idx: usize,
    clock: &mut clock::DetClock,
) -> Result<(), replay::ReplayError> {
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if let Some(&r_idx) = ws
        .form
        .orig_row_map
        .get(row.slot())
        .and_then(|o| o.as_ref())
    {
        if !replay::ops::replay_coefficient_tightened(ws, r_idx, col_slot, coeff, cliques, clock) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
    } else if let Some(i_idx) = ws
        .form
        .indicators
        .iter()
        .position(|ind| ind.live && ind.orig_id == Some(row))
    {
        if !replay::ops::replay_indicator_coefficient_tightened(ws, i_idx, col_slot, coeff) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
    } else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    Ok(())
}

pub(super) fn replay_synthetic_row_changed_step(
    ws: &mut working::Working,
    synthetic_row: u32,
    change: record::SyntheticRowChange,
    cliques: Option<&clique::coeff::IndexedCliques>,
    idx: usize,
    clock: &mut clock::DetClock,
) -> Result<(), replay::ReplayError> {
    let invalid = replay::ReplayError::InvalidRecord { index: idx };
    let Some(r_idx) = resolve_row_ref(ws, record::RowRef::Synthetic(synthetic_row)) else {
        return Err(invalid);
    };
    let applied = match change {
        record::SyntheticRowChange::Scaled { gcd } => {
            return replay::ops::coeff::replay_linear_row_scaled(ws, r_idx, gcd, idx);
        }
        record::SyntheticRowChange::CoefficientTightened { column, coeff } => {
            u32::try_from(column.slot()).is_ok_and(|slot| {
                replay::ops::replay_coefficient_tightened(ws, r_idx, slot, coeff, cliques, clock)
            })
        }
        record::SyntheticRowChange::Removed => ws.retire_row(r_idx),
    };
    if applied { Ok(()) } else { Err(invalid) }
}

/// Folds `row`, which must still hold a fixed column.
pub(super) fn replay_row_folded_step(
    ws: &mut working::Working,
    row: record::RowRef,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let invalid = replay::ReplayError::InvalidRecord { index: idx };
    let Some(r_idx) = resolve_row_ref(ws, row) else {
        return Err(invalid);
    };
    let has_fixed = ws.form.rows.get(r_idx).is_some_and(|r| {
        r.terms
            .iter()
            .any(|&(slot, coeff)| coeff != 0 && ws.fixed_value(slot).is_some())
    });
    match ws.fold_linear_row_in_place(r_idx) {
        Some(working::BoundUpdate::Updated) if has_fixed => Ok(()),
        _ => Err(invalid),
    }
}

pub(super) fn replay_synthetic_substituted_step(
    ws: &mut working::Working,
    column: problem::column::Id,
    synthetic_row: u32,
    kind: record::SyntheticSubstitutionKind,
    idx: usize,
    clock: &mut clock::DetClock,
) -> Result<(), replay::ReplayError> {
    let Some(r_idx) = ws
        .form
        .synthetic_row_map
        .get(synthetic_row as usize)
        .copied()
    else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    match kind {
        record::SyntheticSubstitutionKind::Equality => {
            replay::ops::replay_equality_substitution_at_row(
                ws,
                column,
                r_idx,
                Some(1),
                clock,
                idx,
            )?;
        }
        record::SyntheticSubstitutionKind::ScaledEquality { denom } => {
            if denom <= 1 {
                return Err(replay::ReplayError::InvalidRecord { index: idx });
            }
            replay::ops::replay_equality_substitution_at_row(
                ws,
                column,
                r_idx,
                Some(denom),
                clock,
                idx,
            )?;
        }
        record::SyntheticSubstitutionKind::SlackFold => {
            replay::ops::replay_slack_fold_at_row(ws, column, r_idx, clock, idx)?;
        }
        record::SyntheticSubstitutionKind::BoundSingleton => {
            replay::ops::replay_bound_substituted_at_row(ws, column, r_idx, clock, idx)?;
        }
    }
    Ok(())
}

pub(super) fn replay_binary_equivalent_step(
    ws: &mut working::Working,
    target: problem::column::Id,
    source: problem::column::Id,
    relation: record::Relation,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let t_slot = parse_admitted_column_slot(ws, target, idx)?;
    let s_slot = parse_admitted_column_slot(ws, source, idx)?;
    if t_slot == s_slot
        || !ws.is_binary(t_slot)
        || !ws.is_binary(s_slot)
        || ws.cols.eliminated.get(t_slot as usize).copied() != Some(false)
        || ws.cols.eliminated.get(s_slot as usize).copied() != Some(false)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (src_coeff, rhs_val) = match relation {
        record::Relation::Equal => (-1_i64, 0_i128),
        record::Relation::Complement => (1_i64, 1_i128),
    };
    let terms = if t_slot < s_slot {
        vec![(t_slot, 1), (s_slot, src_coeff)]
    } else {
        vec![(s_slot, src_coeff), (t_slot, 1)]
    };
    ws.push_linear_row(working::WorkingRow {
        terms,
        lower: Some(rhs_val),
        upper: Some(rhs_val),
        live: true,
        guard: working::Guard::Open,
        origin: problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        orig_id: None,
        shadow_of_indicator: None,
    });
    Ok(())
}

pub(super) fn replay_implied_integer_step(
    ws: &mut working::Working,
    column: problem::column::Id,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let slot = parse_admitted_column_slot(ws, column, idx)?;
    let col_idx = slot as usize;
    if ws.cols.eliminated.get(col_idx).copied() != Some(false)
        || !matches!(
            ws.cols.kinds.get(col_idx),
            Some(problem::column::Integrality::Continuous)
        )
        || !ws.inc.row_inc.get(col_idx).is_some_and(|inc| {
            inc.iter().any(|&r_idx| {
                ws.form
                    .rows
                    .get(r_idx)
                    .is_some_and(|row| clean::implied_integer_candidate(ws, row) == Some(slot))
            })
        })
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if let Some(kind) = ws.cols.kinds.get_mut(col_idx) {
        *kind = problem::column::Integrality::Integer;
        if let (Some(&b), Some(&o)) = (ws.cols.boxes.get(col_idx), ws.cols.opens.get(col_idx))
            && o.both_bounded()
            && b.lower() >= 0
            && b.upper() <= 1
        {
            ws.dirty.binary_dirty = true;
        }
        ws.mark_col_rows_dirty(slot);
    }
    Ok(())
}

pub(super) fn replay_probing_aggregated_step(
    ws: &mut working::Working,
    (column, binary, at_zero, at_one): (problem::column::Id, problem::column::Id, i64, i64),
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
    clock: &mut clock::DetClock,
) -> Result<Option<replay::ReplayReport>, replay::ReplayError> {
    let slot = parse_admitted_column_slot(ws, column, idx)?;
    let rep_slot = parse_admitted_column_slot(ws, binary, idx)?;
    if slot == rep_slot
        || !ws.is_binary(rep_slot)
        || ws.cols.eliminated.get(rep_slot as usize).copied() != Some(false)
        || at_zero == at_one
        || !domain::Bounds::admits(i128::from(at_zero))
        || !domain::Bounds::admits(i128::from(at_one))
        || !replay::ops::is_open_pivot_column(ws, slot as usize)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let Some(delta) = at_one.checked_sub(at_zero) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !domain::Coefficient::admits(i128::from(delta)) {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let lo = at_zero.min(at_one);
    let hi = at_zero.max(at_one);
    let (Some(&col_box), Some(&col_open)) = (
        ws.cols.boxes.get(slot as usize),
        ws.cols.opens.get(slot as usize),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if (!col_open.lower_open && lo < col_box.lower())
        || (!col_open.upper_open && hi > col_box.upper())
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if (!col_open.upper_open && lo > col_box.upper())
        || (!col_open.lower_open && hi < col_box.lower())
        || (!col_open.lower_open && !col_open.upper_open && col_box.lower() > col_box.upper())
    {
        if let Some(c) = contradiction
            && replay::contradiction::is_same_contradiction_column(c, column)
        {
            return Ok(Some(replay::ReplayReport {
                records_checked: idx.saturating_add(1),
                minimal_dependency: replay::extract_dependency(records, idx.saturating_add(1), c),
                contradiction_confirmed: true,
            }));
        }
        return Err(replay::ReplayError::InconsistentBound {
            index: idx,
            column: slot,
        });
    }
    if !ws.substitute_affine_column_with_objectives(
        slot,
        rep_slot,
        at_zero,
        delta,
        working::OpenGuardPolicy::EnforceOpen,
        clock,
    ) {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if ws.tighten_bound(slot, domain::Side::Lower, lo, record::Fixing::Probed, None)
        == working::BoundUpdate::Infeasible
        || ws.tighten_bound(slot, domain::Side::Upper, hi, record::Fixing::Probed, None)
            == working::BoundUpdate::Infeasible
    {
        return Err(replay::ReplayError::InconsistentBound {
            index: idx,
            column: slot,
        });
    }
    if let Some(elim) = ws.cols.eliminated.get_mut(slot as usize) {
        *elim = true;
    }
    Ok(None)
}

pub(super) fn replay_fix_column_step(
    ws: &mut working::Working,
    column: problem::column::Id,
    value: i64,
    (fixing, witness): (record::Fixing, Option<problem::constraint::Id>),
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<Option<replay::ReplayReport>, replay::ReplayError> {
    let slot = parse_admitted_column_slot(ws, column, idx)?;
    if !domain::Bounds::admits(i128::from(value)) {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    match ws.fix_column(slot, value, fixing, witness) {
        working::BoundUpdate::Infeasible => {
            if let Some(c) = contradiction
                && replay::contradiction::is_same_contradiction_column(c, column)
            {
                return Ok(Some(replay::ReplayReport {
                    records_checked: idx.saturating_add(1),
                    minimal_dependency: replay::extract_dependency(
                        records,
                        idx.saturating_add(1),
                        c,
                    ),
                    contradiction_confirmed: true,
                }));
            }
            Err(replay::ReplayError::InconsistentBound {
                index: idx,
                column: slot,
            })
        }
        working::BoundUpdate::Updated | working::BoundUpdate::Unchanged => Ok(None),
    }
}
