//! Record-level replay handlers and backward causal dependency extraction.
//!
//! # References
//!
//! - Kevin K. H. Cheung, Ambros Gleixner, and Daniel E. Steffy (2017). Verifying
//!   integer programming results. Mathematical Programming Computation 9:263-294.

use std::collections::BTreeSet;

use milp_core::{clock, domain, problem};

use super::{
    clique, indicator_shadow, math, record, reduce, reduce_subst, reduce_witness, replay, working,
};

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
    if !math::RowMath::is_unit_span_integer(col_idx, &ws.boxes, &ws.opens, &ws.kinds) {
        return None;
    }
    let col_box = ws.boxes.get(col_idx)?;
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
    let Some(col_box) = ws.boxes.get(col_slot as usize) else {
        return false;
    };
    let Some(span) = math::Span::over(terms, &ws.boxes, &ws.opens) else {
        return false;
    };
    math::RowMath::try_step_unit_span_tighten(row_bounds, span, col_box.lower(), old_coeff)
        .is_some_and(|step| step.new_coeff == new_coeff)
}

pub(super) fn is_open_pivot_column(ws: &working::Working, col_idx: usize) -> bool {
    ws.eliminated.get(col_idx).copied() == Some(false)
        && ws.col_guards.get(col_idx).copied() == Some(working::Guard::Open)
        && !ws.level_cols.get(col_idx).copied().unwrap_or(false)
        && !reduce::has_live_indicator_or_card(ws, col_idx)
}

pub(super) fn is_open_linear_row(row: &working::WorkingRow) -> bool {
    row.live && row.guard == working::Guard::Open && row.shadow_of_indicator.is_none()
}

pub(super) fn replay_coefficient_tightened(
    ws: &mut working::Working,
    r_idx: usize,
    col_slot: u32,
    new_coeff: i64,
    clock: &mut clock::DetClock,
) -> bool {
    let Some(row) = ws.rows.get(r_idx).cloned() else {
        return false;
    };
    if !is_open_linear_row(&row) || ws.eliminated.get(col_slot as usize).copied() != Some(false) {
        return false;
    }
    let Some(next) =
        compute_tightened_coeff_bounds(ws, &row.terms, row.lower, row.upper, col_slot, new_coeff)
    else {
        return false;
    };
    let justified =
        matches_box_span_tighten(
            ws,
            &row.terms,
            (row.lower, row.upper),
            col_slot,
            next.old_coeff,
            new_coeff,
        ) || indicator_shadow::matches_indicator_big_m_tighten(ws, &row, col_slot, new_coeff)
            || clique::verify_row_coeff_tighten_with_cliques(ws, &row, col_slot, new_coeff, clock);
    if !justified {
        return false;
    }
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
    if !ind.live
        || !matches!(ind.mode, problem::constraint::IndicatorMode::If)
        || ws.eliminated.get(col_slot as usize).copied() != Some(false)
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
    if !is_open_linear_row(row) {
        return None;
    }
    let (_, a_piv) = row
        .terms
        .iter()
        .copied()
        .find(|&(s, c)| s == col_slot && c != 0)?;
    let pivot_kind = ws.kinds.get(col_slot as usize).copied()?;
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
    let eq_rhs = ws.rows.get(r_idx).and_then(|r| match (r.lower, r.upper) {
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
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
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
        || !ws.rows.get(r_idx).is_some_and(is_open_linear_row)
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
    let Some((a_piv, lower, upper)) = ws.rows.get(r_idx).and_then(|r| {
        if !is_open_linear_row(r) {
            return None;
        }
        let &(_, a_piv) = r.terms.iter().find(|&&(s, c)| s == col_slot && c != 0)?;
        Some((a_piv, r.lower, r.upper))
    }) else {
        return false;
    };
    let Some((rhs, dir)) = reduce_subst::fold_direction(a_piv, lower, upper) else {
        return false;
    };
    let (_, all_nonneg, all_nonpos) = ws.column_cost_sign(col_slot);
    let cost_ok = match dir {
        reduce_subst::FoldDirection::Increase => all_nonpos,
        reduce_subst::FoldDirection::Decrease => all_nonneg,
    };
    if !cost_ok {
        return false;
    }
    let Some(inc) = ws.row_inc.get(col_slot as usize) else {
        return false;
    };
    let mut other_rows = Vec::new();
    for &other_idx in inc {
        if other_idx == r_idx {
            continue;
        }
        let Some(other_row) = ws.rows.get(other_idx) else {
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
            || reduce_subst::row_blocks_fold(other_row, other_coeff, dir)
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
        ws.boxes.get(col_slot as usize),
        ws.opens.get(col_slot as usize),
    ) else {
        return false;
    };
    let implied_free =
        reduce_witness::is_implied_free_with_witness(ws, &formula, bounds, open, None)
            || other_rows.iter().any(|&w_idx| {
                reduce_witness::is_implied_free_with_witness(
                    ws,
                    &formula,
                    bounds,
                    open,
                    ws.rows.get(w_idx),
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
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    replay_slack_fold_at_row(ws, column, r_idx, clock, idx)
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
            ws.kinds.get(col_slot as usize),
            Some(problem::column::Integrality::Continuous)
        )
        || !ws.rows.get(r_idx).is_some_and(is_open_linear_row)
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    if try_apply_slack_fold(ws, r_idx, col_slot, clock) {
        return Ok(());
    }
    if matches!(
        ws.fold_linear_row_in_place(r_idx),
        Some(working::BoundUpdate::Updated)
    ) && try_apply_slack_fold(ws, r_idx, col_slot, clock)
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
        .opens
        .get(col_slot as usize)
        .is_some_and(|o| !(o.lower_open && o.upper_open));
    if retains_row
        && (reduce::live_degree(ws, col_slot as usize, col_slot) > 1
            || !reduce::is_zero_cost(ws, col_slot))
    {
        return false;
    }
    let snap = ws.rows.get(r_idx).and_then(|r| {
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
    let Some(&r_idx) = ws.orig_row_map.get(row.slot()).and_then(|o| o.as_ref()) else {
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
        || !ws.rows.get(r_idx).is_some_and(is_open_linear_row)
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

fn open_linear_row_profile(
    ws: &working::Working,
    col_idx: usize,
    col_slot: u32,
) -> Option<Vec<(usize, i64)>> {
    let inc = ws.row_inc.get(col_idx)?;
    let mut profile = Vec::new();
    for &r_idx in inc {
        let Some(row) = ws.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        let coeff = reduce::row_coeff(&row.terms, col_slot);
        if coeff == 0 {
            continue;
        }
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return None;
        }
        profile.push((r_idx, coeff));
    }
    if profile.is_empty() {
        return None;
    }
    profile.sort_unstable();
    profile.dedup();
    Some(profile)
}

pub(super) fn replay_columns_merged(
    ws: &mut working::Working,
    into: problem::column::Id,
    absorbed: problem::column::Id,
    idx: usize,
) -> Result<(), replay::ReplayError> {
    let into_idx = into.slot();
    let abs_idx = absorbed.slot();
    if into_idx == abs_idx {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Ok(into_slot), Ok(abs_slot)) = (u32::try_from(into_idx), u32::try_from(abs_idx)) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    for col_idx in [into_idx, abs_idx] {
        if !is_open_pivot_column(ws, col_idx) {
            return Err(replay::ReplayError::InvalidRecord { index: idx });
        }
    }
    let (Some(&b_into), Some(&o_into), Some(&k_into), Some(&b_abs), Some(&o_abs), Some(&k_abs)) = (
        ws.boxes.get(into_idx),
        ws.opens.get(into_idx),
        ws.kinds.get(into_idx),
        ws.boxes.get(abs_idx),
        ws.opens.get(abs_idx),
        ws.kinds.get(abs_idx),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !o_into.both_bounded()
        || !o_abs.both_bounded()
        || b_into.lower() >= b_into.upper()
        || b_abs.lower() >= b_abs.upper()
        || k_into != k_abs
    {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let same_objectives = ws.objectives.iter().all(|obj| {
        obj.terms.get(&into_slot).copied().unwrap_or(0)
            == obj.terms.get(&abs_slot).copied().unwrap_or(0)
    });
    if !same_objectives {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Some(into_prof), Some(abs_prof)) = (
        open_linear_row_profile(ws, into_idx, into_slot),
        open_linear_row_profile(ws, abs_idx, abs_slot),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if into_prof != abs_prof {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Some(nlo), Some(nhi)) = (
        i128::from(b_into.lower()).checked_add(i128::from(b_abs.lower())),
        i128::from(b_into.upper()).checked_add(i128::from(b_abs.upper())),
    ) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    if !domain::Bounds::admits(nlo) || !domain::Bounds::admits(nhi) {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    }
    let (Ok(lo64), Ok(hi64)) = (i64::try_from(nlo), i64::try_from(nhi)) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Ok(widened) = domain::Bounds::new(lo64, hi64) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    let Some(dst) = ws.boxes.get_mut(into_idx) else {
        return Err(replay::ReplayError::InvalidRecord { index: idx });
    };
    *dst = widened;
    ws.binary_dirty = true;
    ws.remove_column_from_rows(abs_slot);
    for obj in &mut ws.objectives {
        let _ = obj.terms.remove(&abs_slot);
    }
    if let Some(elim) = ws.eliminated.get_mut(abs_idx) {
        *elim = true;
    }

    Ok(())
}
