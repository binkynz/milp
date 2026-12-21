//! Record-level replay handlers and backward causal dependency extraction.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

mod coeff;
mod merge;

use std::collections::BTreeSet;

use milp_core::{clock, problem};

pub(super) use self::coeff::{
    replay_coefficient_tightened, replay_indicator_coefficient_tightened,
};
pub(super) use self::merge::replay_columns_merged;
use super as replay;
use super::super::{clique, record, reduce, working};

/// Extracts minimal backward slice of causal record indices leading up to contradiction `c`.
#[must_use]
pub fn extract_dependency(
    records: &[record::Record],
    limit_idx: usize,
    c: &record::Contradiction,
) -> Vec<usize> {
    let mut relevant_cols = BTreeSet::new();
    let mut relevant_cons = BTreeSet::new();
    let mut relevant_syn_rows = BTreeSet::new();

    match c {
        record::Contradiction::Column { column, row } => {
            relevant_cols.insert(column.slot());
            if let Some(r) = row {
                relevant_cons.insert(r.slot());
            }
        }
        record::Contradiction::Row { row, .. }
        | record::Contradiction::DisjunctiveCover { row, .. } => {
            relevant_cons.insert(row.slot());
        }
        record::Contradiction::Cardinality { constraint, .. } => {
            relevant_cons.insert(constraint.slot());
        }
        record::Contradiction::ProbeBothInfeasible {
            column,
            low_witness,
            high_witness,
        } => {
            relevant_cols.insert(column.slot());
            if let Some(w) = low_witness {
                relevant_cons.insert(w.slot());
            }
            if let Some(w) = high_witness {
                relevant_cons.insert(w.slot());
            }
        }
    }

    let bound = limit_idx.min(records.len());
    let mut rem_syn = u32::try_from(
        records
            .iter()
            .take(bound)
            .filter(|r| matches!(r, record::Record::BinaryEquivalent { .. }))
            .count(),
    )
    .unwrap_or(u32::MAX);
    let mut chosen = Vec::new();

    for idx in (0..bound).rev() {
        let Some(rec) = records.get(idx) else {
            continue;
        };
        let syn_id = if matches!(rec, record::Record::BinaryEquivalent { .. }) {
            rem_syn = rem_syn.saturating_sub(1);
            Some(rem_syn)
        } else {
            None
        };
        let touches = record_touches(
            rec,
            syn_id,
            &relevant_cols,
            &relevant_cons,
            &relevant_syn_rows,
        );
        if touches {
            chosen.push(idx);
            expand_record_dependencies(
                rec,
                &mut relevant_cols,
                &mut relevant_cons,
                &mut relevant_syn_rows,
            );
        }
    }
    chosen.reverse();

    chosen
}

fn row_ref_touches(r: &record::RowRef, cons: &BTreeSet<usize>, syn_rows: &BTreeSet<u32>) -> bool {
    match r {
        record::RowRef::Original(id) => cons.contains(&id.slot()),
        record::RowRef::Synthetic(syn) => syn_rows.contains(syn),
    }
}

fn insert_row_ref(r: &record::RowRef, cons: &mut BTreeSet<usize>, syn_rows: &mut BTreeSet<u32>) {
    match r {
        record::RowRef::Original(id) => {
            cons.insert(id.slot());
        }
        record::RowRef::Synthetic(syn) => {
            syn_rows.insert(*syn);
        }
    }
}

fn record_touches(
    rec: &record::Record,
    syn_id: Option<u32>,
    cols: &BTreeSet<usize>,
    cons: &BTreeSet<usize>,
    syn_rows: &BTreeSet<u32>,
) -> bool {
    match rec {
        record::Record::ColumnFixed {
            column, witness, ..
        } => cols.contains(&column.slot()) || witness.is_some_and(|w| cons.contains(&w.slot())),
        record::Record::BoundTightened { column, .. }
        | record::Record::ColumnDominated { column, .. }
        | record::Record::ImpliedInteger { column } => cols.contains(&column.slot()),
        record::Record::ColumnsMerged { into, absorbed } => {
            cols.contains(&into.slot()) || cols.contains(&absorbed.slot())
        }
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row }
        | record::Record::BoundSubstituted { column, row }
        | record::Record::CoefficientTightened { column, row, .. } => {
            cols.contains(&column.slot()) || cons.contains(&row.slot())
        }
        record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            ..
        } => cols.contains(&column.slot()) || syn_rows.contains(synthetic_row),
        record::Record::RowRemoved { row } | record::Record::RowScaled { row, .. } => {
            cons.contains(&row.slot())
        }
        record::Record::RowMerged { into, absorbed } => {
            cons.contains(&into.slot()) || cons.contains(&absorbed.slot())
        }
        record::Record::SyntheticRowMerged { into, absorbed } => {
            row_ref_touches(into, cons, syn_rows) || row_ref_touches(absorbed, cons, syn_rows)
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => cons.contains(&constraint.slot()),
        record::Record::ShadowMaterialized { indicator, .. } => cons.contains(&indicator.slot()),
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.contains(&target.slot())
                || cols.contains(&source.slot())
                || syn_id.is_some_and(|id| syn_rows.contains(&id))
        }
        record::Record::ProbingAggregated { column, binary, .. } => {
            cols.contains(&column.slot()) || cols.contains(&binary.slot())
        }
    }
}

fn expand_record_dependencies(
    rec: &record::Record,
    cols: &mut BTreeSet<usize>,
    cons: &mut BTreeSet<usize>,
    syn_rows: &mut BTreeSet<u32>,
) {
    match rec {
        record::Record::ColumnFixed {
            column, witness, ..
        } => {
            cols.insert(column.slot());
            if let Some(w) = witness {
                cons.insert(w.slot());
            }
        }
        record::Record::ColumnsMerged { into, absorbed } => {
            cols.insert(into.slot());
            cols.insert(absorbed.slot());
        }
        record::Record::Substituted { column, row }
        | record::Record::ScaledSubstituted { column, row, .. }
        | record::Record::SlackFolded { column, row }
        | record::Record::BoundSubstituted { column, row }
        | record::Record::CoefficientTightened { column, row, .. } => {
            cols.insert(column.slot());
            cons.insert(row.slot());
        }
        record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            ..
        } => {
            cols.insert(column.slot());
            syn_rows.insert(*synthetic_row);
        }
        record::Record::RowMerged { into, absorbed } => {
            cons.insert(into.slot());
            cons.insert(absorbed.slot());
        }
        record::Record::SyntheticRowMerged { into, absorbed } => {
            insert_row_ref(into, cons, syn_rows);
            insert_row_ref(absorbed, cons, syn_rows);
        }
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.insert(target.slot());
            cols.insert(source.slot());
        }
        record::Record::ProbingAggregated { column, binary, .. } => {
            cols.insert(column.slot());
            cols.insert(binary.slot());
        }
        record::Record::BoundTightened { column, .. }
        | record::Record::ColumnDominated { column, .. }
        | record::Record::ImpliedInteger { column } => {
            cols.insert(column.slot());
        }
        record::Record::RowRemoved { row } | record::Record::RowScaled { row, .. } => {
            cons.insert(row.slot());
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => {
            cons.insert(constraint.slot());
        }
        record::Record::ShadowMaterialized { indicator, .. } => {
            cons.insert(indicator.slot());
        }
    }
}

pub(super) fn replay_row_merged_step(
    ws: &mut working::Working,
    (k_idx, o_idx): (usize, usize),
    (into, absorbed): (record::RowRef, record::RowRef),
    records: &[record::Record],
    idx: usize,
    contradiction: Option<&record::Contradiction>,
) -> Result<Option<replay::ReplayReport>, replay::ReplayError> {
    let mut merge_res = reduce::replay_merge_parallel_rows(ws, k_idx, o_idx);
    if matches!(merge_res, Ok(false)) {
        let _ = ws.fold_linear_row_in_place(k_idx);
        let _ = ws.fold_linear_row_in_place(o_idx);
        merge_res = reduce::replay_merge_parallel_rows(ws, k_idx, o_idx);
    }
    match merge_res {
        Ok(true) => Ok(None),
        Ok(false) => Err(replay::ReplayError::InvalidRecord { index: idx }),
        Err(err_c) => {
            if let Some(c) = contradiction {
                if matches!(
                    c,
                    record::Contradiction::Row { row, .. }
                        if record::RowRef::Original(*row) == into
                            || record::RowRef::Original(*row) == absorbed
                ) {
                    return Ok(Some(replay::ReplayReport {
                        records_checked: idx.saturating_add(1),
                        minimal_dependency: extract_dependency(records, idx, c),
                        contradiction_confirmed: true,
                    }));
                }
                return Err(replay::ReplayError::UnconfirmedContradiction(c.clone()));
            }
            Err(replay::ReplayError::UnconfirmedContradiction(err_c))
        }
    }
}

pub(super) fn is_open_pivot_column(ws: &working::Working, col_idx: usize) -> bool {
    ws.cols.eliminated.get(col_idx).copied() == Some(false)
        && ws.cols.col_guards.get(col_idx).copied() == Some(working::Guard::Open)
        && !ws.cols.level_cols.get(col_idx).copied().unwrap_or(false)
        && !reduce::has_live_indicator_or_card(ws, col_idx)
}

pub(crate) fn is_open_linear_row(row: &working::WorkingRow) -> bool {
    row.live && row.guard == working::Guard::Open && row.shadow_of_indicator.is_none()
}

fn build_row_formula_for_replay(
    ws: &working::Working,
    r_idx: usize,
    col_slot: u32,
    rhs_val: i128,
    expected_denom: Option<i64>,
) -> Option<working::Formula> {
    let row = ws.form.rows.get(r_idx)?;
    if !is_open_linear_row(row) {
        return None;
    }
    let (_, a_piv) = row
        .terms
        .iter()
        .copied()
        .find(|&(s, c)| s == col_slot && c != 0)?;
    let pivot_kind = ws.cols.kinds.get(col_slot as usize).copied()?;
    let formula = reduce::build_formula(ws, col_slot, a_piv, rhs_val, &row.terms, pivot_kind)?;
    if expected_denom.is_some_and(|d| formula.denom != d) {
        return None;
    }
    Some(formula)
}

fn try_apply_equality_substitution(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
) -> bool {
    let eq_rhs = ws
        .form
        .rows
        .get(r_idx)
        .and_then(|r| match (r.lower, r.upper) {
            (Some(lo), Some(hi)) if is_open_linear_row(r) && lo == hi => Some(lo),
            _ => None,
        });
    let Some(formula) = eq_rhs
        .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, expected_denom))
    else {
        return false;
    };
    let mut ignored = Vec::new();
    matches!(
        reduce::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            formula,
            reduce::SubstitutionRecordKind::Equality,
            &mut ignored,
            clock,
        ),
        Ok(true)
    )
}

pub(super) fn replay_equality_substitution(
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

pub(super) fn replay_equality_substitution_at_row(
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
    if !is_open_pivot_column(ws, col_slot as usize)
        || !ws.form.rows.get(r_idx).is_some_and(is_open_linear_row)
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

fn try_apply_slack_fold(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> bool {
    let Some((a_piv, lower, upper)) = ws.form.rows.get(r_idx).and_then(|r| {
        if !is_open_linear_row(r) {
            return None;
        }
        let &(_, a_piv) = r.terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
        Some((a_piv, r.lower, r.upper))
    }) else {
        return false;
    };
    let Some((rhs, dir)) = reduce::fold_direction(a_piv, lower, upper) else {
        return false;
    };
    let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(col_slot);
    let cost_ok = match dir {
        reduce::FoldDirection::Increase => all_nonpos,
        reduce::FoldDirection::Decrease => all_nonneg,
    };
    if !cost_ok {
        return false;
    }
    let Some(inc) = ws.inc.row_inc.get(col_slot as usize) else {
        return false;
    };
    let mut other_rows = Vec::new();
    for &other_idx in inc {
        if other_idx == r_idx {
            continue;
        }
        let Some(other_row) = ws.form.rows.get(other_idx) else {
            continue;
        };
        if !other_row.live {
            continue;
        }
        let other_coeff = reduce::row_coeff(&other_row.terms, col_slot);
        if other_coeff == 0 {
            continue;
        }
        if !is_open_linear_row(other_row) || reduce::row_blocks_fold(other_row, other_coeff, dir) {
            return false;
        }
        if !other_rows.contains(&other_idx) {
            other_rows.push(other_idx);
        }
    }
    let Some(formula) = build_row_formula_for_replay(ws, r_idx, col_slot, rhs, None) else {
        return false;
    };
    let (Some(&bounds), Some(&open)) = (
        ws.cols.boxes.get(col_slot as usize),
        ws.cols.opens.get(col_slot as usize),
    ) else {
        return false;
    };
    let implied_free = reduce::is_implied_free_with_witness(ws, &formula, bounds, open, None)
        || other_rows.iter().any(|&w_idx| {
            reduce::is_implied_free_with_witness(
                ws,
                &formula,
                bounds,
                open,
                ws.form.rows.get(w_idx),
            )
        });
    if !implied_free {
        return false;
    }
    let mut ignored = Vec::new();
    matches!(
        reduce::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            formula,
            reduce::SubstitutionRecordKind::SlackFold,
            &mut ignored,
            clock,
        ),
        Ok(true)
    )
}

pub(super) fn replay_slack_fold(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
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
    replay_slack_fold_at_row(ws, column, r_idx, clock, idx)
}

fn drop_blocking_redundant_incident_sides(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(dir) = ws.form.rows.get(r_idx).and_then(|r| {
        if !is_open_linear_row(r) {
            return None;
        }
        let &(_, a_piv) = r.terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
        let (_, dir) = reduce::fold_direction(a_piv, r.lower, r.upper)?;
        Some(dir)
    }) else {
        return false;
    };
    let Some(inc) = ws.inc.row_inc.get(col_slot as usize).cloned() else {
        return false;
    };
    let mut dropped = false;
    for other_idx in inc {
        if other_idx == r_idx {
            continue;
        }
        let blocks_two_sided = ws.form.rows.get(other_idx).is_some_and(|other| {
            let other_coeff = reduce::row_coeff(&other.terms, col_slot);
            other_coeff != 0
                && is_open_linear_row(other)
                && other.lower.is_some()
                && other.upper.is_some()
                && reduce::row_blocks_fold(other, other_coeff, dir)
        });
        if blocks_two_sided && clique::drop_redundant_row_side(ws, other_idx, clock) {
            dropped = true;
        }
    }
    dropped
}

pub(super) fn replay_slack_fold_at_row(
    ws: &mut working::Working,
    column: problem::column::Id,
    r_idx: usize,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !is_open_pivot_column(ws, col_slot as usize)
        || !matches!(
            ws.cols.kinds.get(col_slot as usize),
            Some(problem::column::Integrality::Continuous)
        )
        || !ws.form.rows.get(r_idx).is_some_and(is_open_linear_row)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if try_apply_slack_fold(ws, r_idx, col_slot, clock)
        || (matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        ) && try_apply_slack_fold(ws, r_idx, col_slot, clock))
        || (clique::drop_redundant_row_side(ws, r_idx, clock)
            && try_apply_slack_fold(ws, r_idx, col_slot, clock))
        || (drop_blocking_redundant_incident_sides(ws, r_idx, col_slot, clock)
            && try_apply_slack_fold(ws, r_idx, col_slot, clock))
    {
        return Ok(());
    }
    Err(replay::ReplayError::InvalidRecord { index: idx })
}

struct BoundSubstSnap {
    terms: Vec<(u32, i64)>,
    rhs_eq: i128,
    formula: working::Formula,
}

fn try_apply_bound_substituted(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    clock: &mut clock::DetClock,
) -> bool {
    let retains_row = ws
        .cols
        .opens
        .get(col_slot as usize)
        .is_some_and(|o| !(o.lower_open && o.upper_open));
    if retains_row
        && (reduce::live_degree(ws, col_slot as usize, col_slot) > 1
            || !reduce::is_zero_cost(ws, col_slot))
    {
        return false;
    }
    let snap = ws.form.rows.get(r_idx).and_then(|r| {
        let (Some(lo), Some(hi)) = (r.lower, r.upper) else {
            return None;
        };
        if !is_open_linear_row(r) || lo != hi {
            return None;
        }
        let formula = build_row_formula_for_replay(ws, r_idx, col_slot, lo, None)?;
        Some(BoundSubstSnap {
            terms: r.terms.clone(),
            rhs_eq: lo,
            formula,
        })
    });
    let Some(BoundSubstSnap {
        terms,
        rhs_eq,
        formula,
    }) = snap
    else {
        return false;
    };
    matches!(
        reduce::apply_singleton_bound_substitution(ws, r_idx, None, &terms, rhs_eq, formula, clock),
        Ok(true)
    )
}

pub(super) fn replay_bound_substituted(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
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
    replay_bound_substituted_at_row(ws, column, r_idx, clock, idx)
}

pub(super) fn replay_bound_substituted_at_row(
    ws: &mut working::Working,
    column: problem::column::Id,
    r_idx: usize,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !is_open_pivot_column(ws, col_slot as usize)
        || !ws.form.rows.get(r_idx).is_some_and(is_open_linear_row)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if try_apply_bound_substituted(ws, r_idx, col_slot, clock) {
        return Ok(());
    }
    if matches!(
        ws.fold_linear_row_in_place(r_idx),
        Some(working::BoundUpdate::Updated)
    ) && try_apply_bound_substituted(ws, r_idx, col_slot, clock)
    {
        return Ok(());
    }
    Err(replay::ReplayError::InvalidRecord { index: idx })
}
