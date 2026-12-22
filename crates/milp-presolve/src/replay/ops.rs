//! Record-level replay handlers and backward causal dependency extraction.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

pub(super) mod coeff;
pub(super) mod equality;
pub(super) mod merge;

use std::collections::BTreeSet;

use milp_core::{clock, problem};

use super as replay;
use super::super::{clique, record, reduce, working};

pub(super) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    coeff::replay_coefficient_tightened(ws, r_idx, col_slot, new_coeff, clock)
}

pub(super) fn replay_indicator_coefficient_tightened(
    ws: &mut working::Working,
    i_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    coeff::replay_indicator_coefficient_tightened(ws, i_idx, col_slot, new_coeff)
}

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
        record::Contradiction::Row { row, .. } => {
            insert_row_ref(row, &mut relevant_cons, &mut relevant_syn_rows);
        }
        record::Contradiction::DisjunctiveCover { row, .. } => {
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
    let mut merge_res = reduce::parallel_rows::replay_merge_parallel_rows(ws, k_idx, o_idx);
    if matches!(merge_res, Ok(false)) {
        let _ = ws.fold_linear_row_in_place(k_idx);
        let _ = ws.fold_linear_row_in_place(o_idx);
        merge_res = reduce::parallel_rows::replay_merge_parallel_rows(ws, k_idx, o_idx);
    }
    match merge_res {
        Ok(true) => Ok(None),
        Ok(false) => Err(replay::ReplayError::InvalidRecord { index: idx }),
        Err(err_c) => {
            if let Some(c) = contradiction {
                let matched = match (c, &err_c) {
                    (
                        record::Contradiction::Row { row, least, most },
                        record::Contradiction::Row {
                            least: err_least,
                            most: err_most,
                            ..
                        },
                    ) => {
                        (*row == into || *row == absorbed)
                            && *least == *err_least
                            && *most == *err_most
                    }
                    _ => false,
                };
                if matched {
                    return Ok(Some(replay::ReplayReport {
                        records_checked: idx.saturating_add(1),
                        minimal_dependency: extract_dependency(records, idx.saturating_add(1), c),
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
    let formula =
        reduce::subst::build_formula(ws, col_slot, a_piv, rhs_val, &row.terms, pivot_kind)?;
    if expected_denom.is_some_and(|d| formula.denom != d) {
        return None;
    }
    Some(formula)
}

pub(super) fn replay_equality_substitution(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    equality::replay_equality_substitution(ws, column, row, expected_denom, clock, idx)
}

pub(super) fn replay_equality_substitution_at_row(
    ws: &mut working::Working,
    column: problem::column::Id,
    r_idx: usize,
    expected_denom: Option<i64>,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    equality::replay_equality_substitution_at_row(ws, column, r_idx, expected_denom, clock, idx)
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
    let Some((rhs, dir)) = reduce::subst::fold::fold_direction(a_piv, lower, upper) else {
        return false;
    };
    let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(col_slot);
    let cost_ok = match dir {
        reduce::subst::FoldDirection::Increase => all_nonpos,
        reduce::subst::FoldDirection::Decrease => all_nonneg,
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
        if !is_open_linear_row(other_row)
            || reduce::subst::fold::row_blocks_fold(other_row, other_coeff, dir)
        {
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
    let implied_free =
        reduce::witness::is_implied_free_with_witness(ws, &formula, bounds, open, None)
            || other_rows.iter().any(|&w_idx| {
                reduce::witness::is_implied_free_with_witness(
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
        reduce::subst::apply::apply_formula_substitution_tracking(
            ws,
            r_idx,
            None,
            formula,
            reduce::subst::SubstitutionRecordKind::SlackFold,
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
        let (_, dir) = reduce::subst::fold::fold_direction(a_piv, r.lower, r.upper)?;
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
                && reduce::subst::fold::row_blocks_fold(other, other_coeff, dir)
        });
        if blocks_two_sided && clique::coeff::drop_redundant_row_side(ws, other_idx, clock) {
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
        || (clique::coeff::drop_redundant_row_side(ws, r_idx, clock)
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
        && (reduce::subst::live_degree(ws, col_slot as usize, col_slot) > 1
            || !reduce::subst::is_zero_cost(ws, col_slot))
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
        reduce::subst::apply_singleton_bound_substitution(
            ws, r_idx, None, &terms, rhs_eq, formula, clock
        ),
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

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use milp_core::{clock, domain, problem};

    use crate::{record, working};

    fn test_clock() -> clock::DetClock {
        clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform())
    }

    fn tag(i: u32) -> problem::constraint::Origin {
        problem::constraint::Origin::Model(problem::constraint::Tag::new(i))
    }

    fn eval_row_holds(row: &working::WorkingRow, x: &[i64]) -> bool {
        let sum: i128 = row
            .terms
            .iter()
            .map(|&(s, c)| i128::from(c) * i128::from(x.get(s as usize).copied().expect("x")))
            .sum();
        row.lower.is_none_or(|lo| sum >= lo) && row.upper.is_none_or(|hi| sum <= hi)
    }

    fn ws_feasible(ws: &working::Working, x: &[i64]) -> bool {
        for (i, &val) in x.iter().enumerate() {
            if ws.cols.eliminated.get(i).copied().expect("eliminated") {
                continue;
            }
            let bx = ws.cols.boxes.get(i).copied().expect("box");
            if val < bx.lower() || val > bx.upper() {
                return false;
            }
        }
        ws.form
            .rows
            .iter()
            .filter(|r| r.live)
            .all(|r| eval_row_holds(r, x))
    }

    #[test]
    fn extract_dependency_traces_transitive_and_synthetic_records_respecting_limit() {
        let c0 = problem::column::Id::new(0);
        let c1 = problem::column::Id::new(1);
        let c2 = problem::column::Id::new(2);
        let c3 = problem::column::Id::new(3);
        let r0 = problem::constraint::Id::new(0);
        let r1 = problem::constraint::Id::new(1);
        let r2 = problem::constraint::Id::new(2);
        let r9 = problem::constraint::Id::new(9);

        let records = vec![
            // 0: unrelated fixing on c3
            record::Record::ColumnFixed {
                column: c3,
                value: 0,
                fixing: record::Fixing::SingletonRow,
                witness: Some(r9),
            },
            // 1: binary equiv creates synthetic row 0 tying c0 <-> c1
            record::Record::BinaryEquivalent {
                target: c0,
                source: c1,
                relation: record::Relation::Equal,
            },
            // 2: unrelated bound tighten
            record::Record::BoundTightened {
                column: c3,
                lower: Some(0),
                upper: Some(1),
                fixing: record::Fixing::Activity,
            },
            // 3: synthetic row merge connects r0 and synthetic row 0
            record::Record::SyntheticRowMerged {
                into: record::RowRef::Original(r0),
                absorbed: record::RowRef::Synthetic(0),
            },
            // 4: substitution links c2 with r0
            record::Record::Substituted {
                column: c2,
                row: r0,
            },
            // 5: row merge ties r1 into r0
            record::Record::RowMerged {
                into: r1,
                absorbed: r0,
            },
            // 6: post-limit record that must be excluded when limit_idx == 6
            record::Record::RowRemoved { row: r1 },
        ];

        let dep = super::extract_dependency(
            &records,
            6,
            &record::Contradiction::Row {
                row: record::RowRef::Original(r1),
                least: 5,
                most: 3,
            },
        );
        // Expected backward chain: 5 (r1,r0) -> 4 (c2,r0) -> 3 (r0,syn0) -> 1 (syn0,c0,c1).
        assert_eq!(dep, vec![1, 3, 4, 5]);

        // Clamping beyond len includes record 6 as well.
        let dep_all = super::extract_dependency(
            &records,
            99,
            &record::Contradiction::Row {
                row: record::RowRef::Original(r1),
                least: 5,
                most: 3,
            },
        );
        assert_eq!(dep_all, vec![1, 3, 4, 5, 6]);

        // ProbeBothInfeasible pulls column and both witness rows.
        let dep_probe = super::extract_dependency(
            &records,
            6,
            &record::Contradiction::ProbeBothInfeasible {
                column: c3,
                low_witness: Some(r2),
                high_witness: Some(r9),
            },
        );
        assert_eq!(dep_probe, vec![0, 2]);
    }

    #[test]
    fn replay_equality_substitution_and_rejections() {
        let mut b = problem::builder::Builder::new();
        // `x` is implied-free: for all y in [0, 3], x = 6 - 2y lies in [0, 6] inside [-6, 6].
        let x = b.add_integer(-6, 6).expect("x");
        let y = b.add_integer(0, 3).expect("y");
        let z = b.add_integer(0, 6).expect("z");
        let r_eq = b
            .add_linear_domain(vec![(x, 1), (y, 2)], domain::Range::Equal(6), tag(0))
            .expect("eq");
        let r_ineq = b
            .add_linear_domain(vec![(x, 1), (z, 1)], domain::Range::AtMost(5), tag(1))
            .expect("ineq");
        b.objective(vec![(x, 3), (y, 1), (z, 2)]).expect("obj");
        let prob = b.build().expect("prob");
        let mut clk = test_clock();

        // Wrong expected_denom rejected.
        let mut ws_bad_denom = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        assert!(
            super::replay_equality_substitution(&mut ws_bad_denom, x, r_eq, Some(2), &mut clk, 0)
                .is_err()
        );

        // Inequality row rejected.
        assert!(
            super::replay_equality_substitution(&mut ws_bad_denom, x, r_ineq, None, &mut clk, 1)
                .is_err()
        );

        // Column absent from equality row rejected.
        assert!(
            super::replay_equality_substitution(&mut ws_bad_denom, z, r_eq, None, &mut clk, 2)
                .is_err()
        );

        // Valid substitution eliminates x and preserves row feasibility on all (y, z) pairs.
        let ws_before = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let mut ws_after = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        super::replay_equality_substitution(&mut ws_after, x, r_eq, Some(1), &mut clk, 3)
            .expect("valid equality substitution");
        assert!(
            ws_after
                .cols
                .eliminated
                .get(x.slot())
                .copied()
                .expect("eliminated")
        );
        assert!(!ws_after.form.rows.get(r_eq.slot()).expect("r_eq").live);
        for yv in 0..=3_i64 {
            for zv in 0..=6_i64 {
                let xv = 6 - 2 * yv;
                let before_ok = ws_feasible(&ws_before, &[xv, yv, zv]);
                let after_ok = ws_feasible(&ws_after, &[xv, yv, zv]);
                assert_eq!(before_ok, after_ok, "mismatch at (x={xv}, y={yv}, z={zv})");
            }
        }
    }

    #[test]
    fn replay_slack_fold_bound_substituted_and_row_merged_round_trips() {
        // 1. Slack fold: min 0*s + y s.t. y + s <= 5, s >= 0 continuous, y in [0, 5] integer.
        {
            let mut b = problem::builder::Builder::new();
            let y = b.add_integer(0, 5).expect("y");
            let s = b.add_continuous(0, 5).expect("s");
            let r0 = b
                .add_linear_domain(vec![(y, 1), (s, 1)], domain::Range::AtMost(5), tag(0))
                .expect("r0");
            b.objective(vec![(y, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

            // Integer column `y` must be rejected by slack fold.
            assert!(super::replay_slack_fold(&mut ws, y, r0, &mut clk, 0).is_err());
            // Continuous implied-free slack `s` succeeds and eliminates `s`.
            super::replay_slack_fold(&mut ws, s, r0, &mut clk, 1).expect("slack fold ok");
            assert!(
                ws.cols
                    .eliminated
                    .get(s.slot())
                    .copied()
                    .expect("eliminated")
            );
        }

        // 2. Bound substitution: zero-cost degree-1 bounded `x in [1, 4]` in `x + y == 6`
        // eliminates `x` and leaves residual bounds `2 <= y <= 5`.
        {
            let mut b = problem::builder::Builder::new();
            let x = b.add_integer(1, 4).expect("x");
            let y = b.add_integer(0, 10).expect("y");
            let z = b.add_integer(0, 10).expect("z");
            let r_eq = b
                .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::Equal(6), tag(0))
                .expect("eq");
            let r_ineq = b
                .add_linear_domain(vec![(y, 2)], domain::Range::AtMost(6), tag(1))
                .expect("ineq");
            let r_deg = b
                .add_linear_domain(vec![(z, 1), (y, 1)], domain::Range::Equal(5), tag(2))
                .expect("deg_eq");
            let _r_deg2 = b
                .add_linear_domain(vec![(z, 1), (y, -1)], domain::Range::AtMost(3), tag(3))
                .expect("deg_ineq");
            b.objective(vec![(y, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            // Inequality row rejected.
            assert!(super::replay_bound_substituted(&mut ws, y, r_ineq, &mut clk, 0).is_err());
            // Non-zero-cost column `y` rejected.
            assert!(super::replay_bound_substituted(&mut ws, y, r_eq, &mut clk, 1).is_err());
            // Degree > 1 bounded column `z` rejected.
            assert!(super::replay_bound_substituted(&mut ws, z, r_deg, &mut clk, 2).is_err());
            // Valid bound substitution eliminates `x` and tightens residual row to `2 <= y <= 5`.
            super::replay_bound_substituted(&mut ws, x, r_eq, &mut clk, 3).expect("bound subst ok");
            assert!(
                ws.cols
                    .eliminated
                    .get(x.slot())
                    .copied()
                    .expect("eliminated")
            );
            let eq_row = ws.form.rows.get(r_eq.slot()).expect("r_eq");
            assert_eq!(eq_row.lower, Some(2));
            assert_eq!(eq_row.upper, Some(5));
        }

        // 3. Row merge: parallel feasible merge + infeasible contradiction confirmation.
        {
            let mut b = problem::builder::Builder::new();
            let x = b.add_integer(0, 5).expect("x");
            let y = b.add_integer(0, 5).expect("y");
            let r0 = b
                .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(4), tag(0))
                .expect("r0");
            let r1 = b
                .add_linear_domain(vec![(x, 2), (y, 2)], domain::Range::AtMost(6), tag(1))
                .expect("r1");
            let r2 = b
                .add_linear_domain(vec![(x, 1), (y, -1)], domain::Range::AtMost(2), tag(2))
                .expect("r2");
            let r3 = b
                .add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(5), tag(3))
                .expect("r3");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

            // Non-parallel rows rejected.
            assert!(
                super::replay_row_merged_step(
                    &mut ws,
                    (r0.slot(), r2.slot()),
                    (record::RowRef::Original(r0), record::RowRef::Original(r2)),
                    &[],
                    0,
                    None,
                )
                .is_err()
            );

            // Parallel merge tightens upper bound on r0 from 4 to 3.
            assert!(
                super::replay_row_merged_step(
                    &mut ws,
                    (r0.slot(), r1.slot()),
                    (record::RowRef::Original(r0), record::RowRef::Original(r1)),
                    &[],
                    1,
                    None,
                )
                .expect("parallel merge")
                .is_none()
            );
            assert_eq!(ws.form.rows.get(r0.slot()).expect("r0").upper, Some(3));
            assert!(!ws.form.rows.get(r1.slot()).expect("r1").live);

            // Infeasible parallel merge confirms matching Row contradiction, rejects mismatched one.
            let mut ws_bad = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            assert!(
                super::replay_row_merged_step(
                    &mut ws_bad,
                    (r0.slot(), r1.slot()),
                    (record::RowRef::Original(r0), record::RowRef::Original(r1)),
                    &[],
                    1,
                    None,
                )
                .expect("parallel merge")
                .is_none()
            );
            let wrong_c = record::Contradiction::Row {
                row: record::RowRef::Original(r2),
                least: 5,
                most: 3,
            };
            assert!(matches!(
                super::replay_row_merged_step(
                    &mut ws_bad,
                    (r0.slot(), r3.slot()),
                    (record::RowRef::Original(r0), record::RowRef::Original(r3)),
                    &[],
                    2,
                    Some(&wrong_c),
                ),
                Err(super::super::ReplayError::UnconfirmedContradiction(_))
            ));
            let ok_c = record::Contradiction::Row {
                row: record::RowRef::Original(r0),
                least: 5,
                most: 3,
            };
            let report = super::replay_row_merged_step(
                &mut ws,
                (r0.slot(), r3.slot()),
                (record::RowRef::Original(r0), record::RowRef::Original(r3)),
                &[],
                2,
                Some(&ok_c),
            )
            .expect("confirmed")
            .expect("report");
            assert!(report.contradiction_confirmed);
        }

        // 4. Coefficient tightening on a binary variable: 3*x + 2*y <= 3 -> 2*x + 2*y <= 2.
        {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            let r0 = b
                .add_linear_domain(vec![(x, 3), (y, 2)], domain::Range::AtMost(3), tag(0))
                .expect("r0");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

            // Invalid zero or unchanged coeff rejected.
            assert!(!super::coeff::replay_coefficient_tightened(
                &mut ws,
                r0.slot(),
                0,
                0,
                &mut clk
            ));
            assert!(!super::coeff::replay_coefficient_tightened(
                &mut ws,
                r0.slot(),
                0,
                3,
                &mut clk
            ));
            // Valid tightening reduces x coeff 3 -> 2 and rhs 3 -> 2.
            assert!(super::coeff::replay_coefficient_tightened(
                &mut ws,
                r0.slot(),
                0,
                2,
                &mut clk
            ));
            let r0_row = ws.form.rows.get(r0.slot()).expect("r0");
            assert_eq!(r0_row.upper, Some(2));
            assert_eq!(r0_row.terms.first().copied(), Some((0, 2)));
        }
    }

    proptest! {
        #![proptest_config(milp_testkit::proptest_config(32))]

        #[test]
        fn equality_substitution_preserves_integer_feasible_set(
            b_coeff in prop_oneof![-3_i64..=-1, 1_i64..=3],
            rhs in 0_i64..=8,
            (c_coeff, d_coeff) in prop_oneof![
                (prop_oneof![-3_i64..=-1, 1_i64..=3], -3_i64..=3),
                (Just(0_i64), prop_oneof![-3_i64..=-1, 1_i64..=3]),
            ],
            upper in 0_i64..=12,
        ) {
            let mut b = problem::builder::Builder::new();
            // Wide bounds on `x` guarantee `x = rhs - b_coeff * y` is implied-free for all y in [0, 4].
            let x = b.add_integer(-16, 24).expect("x");
            let y = b.add_integer(0, 4).expect("y");
            let r_eq = b
                .add_linear_domain(vec![(x, 1), (y, b_coeff)], domain::Range::Equal(rhs), tag(0))
                .expect("eq");
            let mut row_terms = Vec::new();
            if c_coeff != 0 {
                row_terms.push((x, c_coeff));
            }
            if d_coeff != 0 {
                row_terms.push((y, d_coeff));
            }
            b.add_linear_domain(row_terms, domain::Range::AtMost(upper), tag(1))
                .expect("ineq");
            b.objective(vec![(x, 1), (y, 1)]).expect("obj");
            let prob = b.build().expect("prob");
            let mut clk = test_clock();
            let ws_before = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
            let mut ws_after = working::Working::from_problem(&prob, None, &mut clk).expect("ws");

            let replay_res =
                super::replay_equality_substitution(&mut ws_after, x, r_eq, Some(1), &mut clk, 0);
            prop_assert!(
                replay_res.is_ok(),
                "expected equality substitution to succeed: {replay_res:?}"
            );
            for yv in 0..=4_i64 {
                let xv = rhs - b_coeff * yv;
                let before_ok = ws_feasible(&ws_before, &[xv, yv]);
                let after_ok = ws_feasible(&ws_after, &[xv, yv]);
                prop_assert_eq!(before_ok, after_ok, "mismatch at (x={}, y={})", xv, yv);
            }
        }
    }

    #[test]
    fn equality_substitution_rejects_unimplied_bounded_pivot_and_projects_doubleton_first() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_integer(0, 1).expect("x");
        let y = b.add_integer(0, 10).expect("y");
        let z = b.add_integer(0, 10).expect("z");
        let r0 = b
            .add_linear_domain(
                vec![(x, 1), (y, 1), (z, 1)],
                domain::Range::Equal(10),
                tag(1),
            )
            .expect("r0");
        b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtMost(10), tag(2))
            .expect("r1");
        b.objective(vec![(x, 1), (y, 1), (z, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        assert!(matches!(
            super::replay::verify_replay(
                &prob,
                &[record::Record::Substituted { column: x, row: r0 }],
                None,
                &mut clk,
            ),
            Err(super::replay::ReplayError::InvalidRecord { index: 0 })
        ));

        // Doubleton producer must emit companion bound tightening BEFORE Substituted/ScaledSubstituted.
        let mut b2 = problem::builder::Builder::new();
        let x_p = b2.add_continuous(0, 1).expect("x_p");
        let x_q = b2.add_integer(0, 1).expect("x_q");
        let eq = b2
            .add_linear_domain(vec![(x_p, 2), (x_q, 3)], domain::Range::Equal(3), tag(10))
            .expect("eq");
        b2.add_linear_domain(vec![(x_p, 1), (x_q, 1)], domain::Range::AtMost(10), tag(11))
            .expect("r1");
        b2.objective(vec![(x_q, 1)]).expect("obj");
        let prob2 = b2.build().expect("prob2");

        let mut clk2 = test_clock();
        let mut ws2 = working::Working::from_problem(&prob2, None, &mut clk2).expect("ws2");
        assert!(
            crate::aggregate::substitute_equalities_with_policy(
                &mut ws2,
                milp_core::space::Acceptance::Every,
                milp_model::policy::PerMille::const_clamped(200),
                milp_model::policy::PositiveU64::const_new(1_000_000),
                None,
                &mut clk2,
            )
            .expect("aggregate ok")
        );
        let fix_pos = ws2
            .log
            .records
            .iter()
            .position(|r| matches!(r, record::Record::ColumnFixed { column, value: 1, .. } if *column == x_q))
            .expect("companion fix");
        let sub_pos = ws2
            .log
            .records
            .iter()
            .position(|r| matches!(r, record::Record::ScaledSubstituted { column, row, .. } if *column == x_p && *row == eq))
            .expect("scaled sub");
        assert!(fix_pos < sub_pos);

        let mut rclk = test_clock();
        super::replay::verify_replay(&prob2, &ws2.log.records, None, &mut rclk).expect("replay ok");
    }

    #[test]
    fn synthetic_row_merge_conflict_confirms_and_includes_trigger_record() {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let y = b.add_binary().expect("y");
        b.objective(vec![(x, 1), (y, 1)]).expect("obj");
        let prob = b.build().expect("prob");

        let mut clk = test_clock();
        let mut ws = working::Working::from_problem(&prob, None, &mut clk).expect("ws");
        let r0 = ws.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(1),
            upper: Some(1),
            live: true,
            guard: working::Guard::Open,
            origin: tag(1),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let r1 = ws.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(0),
            upper: Some(0),
            live: true,
            guard: working::Guard::Open,
            origin: tag(2),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let recs = [record::Record::SyntheticRowMerged {
            into: record::RowRef::Synthetic(0),
            absorbed: record::RowRef::Synthetic(1),
        }];
        let witness = record::Contradiction::Row {
            row: record::RowRef::Synthetic(0),
            least: 1,
            most: 0,
        };
        let rep = super::replay_row_merged_step(
            &mut ws,
            (r0, r1),
            (record::RowRef::Synthetic(0), record::RowRef::Synthetic(1)),
            &recs,
            0,
            Some(&witness),
        )
        .expect("ok")
        .expect("must confirm synthetic merge conflict");
        assert!(rep.contradiction_confirmed);
        assert_eq!(rep.records_checked, 1);
        assert_eq!(rep.minimal_dependency, vec![0]);

        // Mismatched least/most on synthetic conflict must still be rejected.
        let mut ws2 = working::Working::from_problem(&prob, None, &mut clk).expect("ws2");
        let s0 = ws2.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(1),
            upper: Some(1),
            live: true,
            guard: working::Guard::Open,
            origin: tag(1),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let s1 = ws2.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(0),
            upper: Some(0),
            live: true,
            guard: working::Guard::Open,
            origin: tag(2),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let bad_witness = record::Contradiction::Row {
            row: record::RowRef::Synthetic(0),
            least: 9,
            most: 0,
        };
        assert!(matches!(
            super::replay_row_merged_step(
                &mut ws2,
                (s0, s1),
                (record::RowRef::Synthetic(0), record::RowRef::Synthetic(1),),
                &recs,
                0,
                Some(&bad_witness),
            ),
            Err(super::replay::ReplayError::UnconfirmedContradiction(_))
        ));

        // Original(Id::new(0)) must NOT masquerade as a synthetic-only row contradiction.
        let mut ws3 = working::Working::from_problem(&prob, None, &mut clk).expect("ws3");
        let t0 = ws3.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(1),
            upper: Some(1),
            live: true,
            guard: working::Guard::Open,
            origin: tag(1),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let t1 = ws3.push_linear_row(working::WorkingRow {
            terms: vec![(0, 1), (1, -1)],
            lower: Some(0),
            upper: Some(0),
            live: true,
            guard: working::Guard::Open,
            origin: tag(2),
            orig_id: None,
            shadow_of_indicator: None,
        });
        let orig_masquerade = record::Contradiction::Row {
            row: record::RowRef::Original(problem::constraint::Id::new(0)),
            least: 1,
            most: 0,
        };
        assert!(matches!(
            super::replay_row_merged_step(
                &mut ws3,
                (t0, t1),
                (record::RowRef::Synthetic(0), record::RowRef::Synthetic(1),),
                &recs,
                0,
                Some(&orig_masquerade),
            ),
            Err(super::replay::ReplayError::UnconfirmedContradiction(_))
        ));
    }
}
