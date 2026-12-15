//! Record-level replay handlers and backward causal dependency extraction.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

use std::collections::BTreeSet;

use milp_core::{clock, problem};

use super::{math, record, reduce, replay, working};

/// Extracts minimal backward slice of causal record indices leading up to contradiction `c`.
#[must_use]
pub fn extract_dependency(
    records: &[record::Record],
    limit_idx: usize,
    c: &record::Contradiction,
) -> Vec<usize> {
    let mut relevant_cols = BTreeSet::new();
    let mut relevant_cons = BTreeSet::new();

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
    let mut chosen = Vec::new();

    for idx in (0..bound).rev() {
        let Some(rec) = records.get(idx) else {
            continue;
        };
        let touches = record_touches(rec, &relevant_cols, &relevant_cons);
        if touches {
            chosen.push(idx);
            expand_record_dependencies(rec, &mut relevant_cols, &mut relevant_cons);
        }
    }
    chosen.reverse();

    chosen
}

fn record_touches(rec: &record::Record, cols: &BTreeSet<usize>, cons: &BTreeSet<usize>) -> bool {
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
        record::Record::RowRemoved { row } | record::Record::RowScaled { row, .. } => {
            cons.contains(&row.slot())
        }
        record::Record::RowMerged { into, absorbed } => {
            cons.contains(&into.slot()) || cons.contains(&absorbed.slot())
        }
        record::Record::IndicatorReduced { constraint }
        | record::Record::CardinalityReduced { constraint } => cons.contains(&constraint.slot()),
        record::Record::ShadowMaterialized { indicator, .. } => cons.contains(&indicator.slot()),
        record::Record::BinaryEquivalent { target, source, .. } => {
            cols.contains(&target.slot()) || cols.contains(&source.slot())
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
        record::Record::RowMerged { into, absorbed } => {
            cons.insert(into.slot());
            cons.insert(absorbed.slot());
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
    (into, absorbed): (problem::constraint::Id, problem::constraint::Id),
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
                    record::Contradiction::Row { row, .. } if *row == into || *row == absorbed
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

struct TightenedRowPayload {
    terms: Vec<(u32, i64)>,
    lower: Option<i128>,
    upper: Option<i128>,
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
    if old_a == new_coeff {
        return None;
    }
    let col_idx = col_slot as usize;
    let (Some(&col_box), Some(&col_open)) = (ws.boxes.get(col_idx), ws.opens.get(col_idx)) else {
        return None;
    };
    if col_open.lower_open {
        return None;
    }
    let l = i128::from(col_box.lower());
    let lp1 = l.checked_add(1)?;
    let (next_lo, next_hi) = match (lower, upper) {
        (None, Some(u)) => {
            let next_u = if old_a > 0 && new_coeff >= 0 && new_coeff < old_a {
                let d = i128::from(old_a).checked_sub(i128::from(new_coeff))?;
                d.checked_mul(lp1).and_then(|s| u.checked_sub(s))
            } else if old_a < 0 && new_coeff <= 0 && new_coeff > old_a {
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(l).and_then(|s| u.checked_add(s))
            } else {
                None
            };
            let nu = next_u.filter(|&v| math::side_fits(v))?;
            (None, Some(nu))
        }
        (Some(lo), None) => {
            let next_l = if old_a < 0 && new_coeff <= 0 && new_coeff > old_a {
                let d = i128::from(new_coeff).checked_sub(i128::from(old_a))?;
                d.checked_mul(lp1).and_then(|s| lo.checked_add(s))
            } else if old_a > 0 && new_coeff >= 0 && new_coeff < old_a {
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
            if new_coeff != 0 {
                next_terms.push((s, new_coeff));
            }
        } else {
            next_terms.push((s, c));
        }
    }
    Some(TightenedRowPayload {
        terms: next_terms,
        lower: next_lo,
        upper: next_hi,
    })
}

pub(super) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    let Some(row) = ws.rows.get(r_idx).cloned() else {
        return false;
    };
    if !row.live {
        return false;
    }
    let Some(next) =
        compute_tightened_coeff_bounds(ws, &row.terms, row.lower, row.upper, col_slot, new_coeff)
    else {
        return false;
    };
    if let Some(row_mut) = ws.rows.get_mut(r_idx) {
        row_mut.lower = next.lower;
        row_mut.upper = next.upper;
    }
    ws.replace_row_terms(r_idx, next.terms);
    true
}

pub(super) fn replay_indicator_coefficient_tightened(
    ws: &mut working::Working,
    i_idx: usize,
    col_slot: u32,
    new_coeff: i64,
) -> bool {
    let Some(ind) = ws.indicators.get(i_idx).cloned() else {
        return false;
    };
    if !ind.live {
        return false;
    }
    let Some(next) =
        compute_tightened_coeff_bounds(ws, &ind.terms, ind.lower, ind.upper, col_slot, new_coeff)
    else {
        return false;
    };
    if let Some(ind_mut) = ws.indicators.get_mut(i_idx) {
        ind_mut.lower = next.lower;
        ind_mut.upper = next.upper;
    }
    ws.replace_indicator_terms(i_idx, next.terms);
    true
}

fn build_row_formula_for_replay(
    ws: &working::Working,
    r_idx: usize,
    col_slot: u32,
    rhs_val: i128,
    expected_denom: Option<i64>,
) -> Option<working::Formula> {
    let row = ws.rows.get(r_idx)?;
    if !row.live {
        return None;
    }
    let (_, a_piv) = row
        .terms
        .iter()
        .copied()
        .find(|&(s, c)| s == col_slot && c != 0)?;
    let is_int = matches!(
        ws.kinds.get(col_slot as usize).copied(),
        Some(problem::column::Integrality::Integer)
    );
    let formula = reduce::build_formula(ws, col_slot, a_piv, rhs_val, &row.terms, is_int)?;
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
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let eq_rhs = |w: &working::Working| -> Option<i128> {
        let r = w.rows.get(r_idx)?;
        match (r.lower, r.upper) {
            (Some(lo), Some(hi)) if r.live && lo == hi => Some(lo),
            _ => None,
        }
    };
    let mut formula = eq_rhs(ws)
        .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, expected_denom));
    if formula.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        formula = eq_rhs(ws)
            .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, expected_denom));
    }
    let Some(f) = formula else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let mut ignored = Vec::new();
    match reduce::apply_formula_substitution_tracking(
        ws,
        r_idx,
        None,
        f,
        reduce::SubstitutionRecordKind::Equality,
        &mut ignored,
        clock,
    ) {
        Ok(true) => Ok(()),
        Ok(false) | Err(_) => Err(replay::ReplayError::InvalidRecord { index: idx }),
    }
}

pub(super) fn replay_slack_fold(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let side_rhs = |w: &working::Working| -> Option<i128> {
        let r = w.rows.get(r_idx)?;
        if !r.live {
            return None;
        }
        match (r.lower, r.upper) {
            (None, Some(hi)) => Some(hi),
            (Some(lo), None) => Some(lo),
            _ => None,
        }
    };
    let mut formula =
        side_rhs(ws).and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, None));
    if formula.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        formula = side_rhs(ws)
            .and_then(|rhs| build_row_formula_for_replay(ws, r_idx, col_slot, rhs, None));
    }
    let Some(f) = formula else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let mut ignored = Vec::new();
    match reduce::apply_formula_substitution_tracking(
        ws,
        r_idx,
        None,
        f,
        reduce::SubstitutionRecordKind::SlackFold,
        &mut ignored,
        clock,
    ) {
        Ok(true) => Ok(()),
        Ok(false) | Err(_) => Err(replay::ReplayError::InvalidRecord { index: idx }),
    }
}

struct BoundSubstSnap {
    terms: Vec<(u32, i64)>,
    rhs_eq: i128,
    formula: working::Formula,
}

pub(super) fn replay_bound_substituted(
    ws: &mut working::Working,
    column: problem::column::Id,
    row: problem::constraint::Id,
    clock: &mut clock::DetClock,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Ok(col_slot) = u32::try_from(column.slot()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let eq_snap = |w: &working::Working| -> Option<BoundSubstSnap> {
        let r = w.rows.get(r_idx)?;
        let (Some(lo), Some(hi)) = (r.lower, r.upper) else {
            return None;
        };
        if !r.live || lo != hi {
            return None;
        }
        let formula = build_row_formula_for_replay(w, r_idx, col_slot, lo, None)?;
        Some(BoundSubstSnap {
            terms: r.terms.clone(),
            rhs_eq: lo,
            formula,
        })
    };
    let mut snap = eq_snap(ws);
    if snap.is_none()
        && matches!(
            ws.fold_linear_row_in_place(r_idx),
            Some(working::BoundUpdate::Updated)
        )
    {
        snap = eq_snap(ws);
    }
    let Some(BoundSubstSnap {
        terms,
        rhs_eq,
        formula,
    }) = snap
    else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    match reduce::apply_singleton_bound_substitution(
        ws, r_idx, None, &terms, rhs_eq, formula, clock,
    ) {
        Ok(true) => Ok(()),
        Ok(false) | Err(_) => Err(replay::ReplayError::InvalidRecord { index: idx }),
    }
}
