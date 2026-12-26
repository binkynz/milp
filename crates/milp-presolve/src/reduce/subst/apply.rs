//! Equality formula substitution term merging and workspace application.

use std::collections::BTreeMap;

use milp_core::{clock, domain, problem};

use crate::{math, record, working};

pub(super) fn apply_formula_substitution(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: super::SubstitutionRecordKind,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let mut ignored = super::edit::RowEdits::rebuilding();
    apply_formula_substitution_tracking(
        ws,
        pivot_row_idx,
        pivot_row_id,
        formula,
        record_kind,
        &mut ignored,
        clock,
    )
}

fn is_strictly_sorted_terms(terms: &[(u32, i64)]) -> bool {
    terms.windows(2).all(|w| match (w.first(), w.get(1)) {
        (Some(&(a, _)), Some(&(b, _))) => a < b,
        _ => true,
    })
}

fn push_scaled_term(out: &mut Vec<(u32, i64)>, slot: u32, val: i128) -> bool {
    if val == 0 {
        return true;
    }
    let Ok(c64) = i64::try_from(val) else {
        return false;
    };
    if !domain::Coefficient::admits(i128::from(c64)) {
        return false;
    }
    out.push((slot, c64));
    true
}

fn merge_substituted_terms(
    row_terms: &[(u32, i64)],
    pivot: u32,
    scale_row: i128,
    formula_terms: &[(u32, i64)],
    scale_form: i128,
) -> Option<Vec<(u32, i64)>> {
    if !is_strictly_sorted_terms(row_terms) || !is_strictly_sorted_terms(formula_terms) {
        let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
        for &(s, c) in row_terms {
            if s == pivot {
                continue;
            }
            acc.insert(s, i128::from(c).checked_mul(scale_row)?);
        }
        for &(fs, fc) in formula_terms {
            let add = i128::from(fc).checked_mul(scale_form)?;
            let entry = acc.entry(fs).or_insert(0);
            *entry = (*entry).checked_add(add)?;
        }
        let mut new_terms = Vec::with_capacity(acc.len());
        for (s, val) in acc {
            if !push_scaled_term(&mut new_terms, s, val) {
                return None;
            }
        }
        return Some(new_terms);
    }

    let mut new_terms = Vec::with_capacity(row_terms.len().saturating_add(formula_terms.len()));
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < row_terms.len() || j < formula_terms.len() {
        while let Some(&(rs, _)) = row_terms.get(i) {
            if rs == pivot {
                i = i.saturating_add(1);
            } else {
                break;
            }
        }
        match (row_terms.get(i), formula_terms.get(j)) {
            (Some(&(rs, rc)), Some(&(fs, fc))) => match rs.cmp(&fs) {
                std::cmp::Ordering::Less => {
                    let v = i128::from(rc).checked_mul(scale_row)?;
                    if !push_scaled_term(&mut new_terms, rs, v) {
                        return None;
                    }
                    i = i.saturating_add(1);
                }
                std::cmp::Ordering::Greater => {
                    let add = i128::from(fc).checked_mul(scale_form)?;
                    if !push_scaled_term(&mut new_terms, fs, add) {
                        return None;
                    }
                    j = j.saturating_add(1);
                }
                std::cmp::Ordering::Equal => {
                    let v = i128::from(rc).checked_mul(scale_row)?;
                    let add = i128::from(fc).checked_mul(scale_form)?;
                    let sum = v.checked_add(add)?;
                    if !push_scaled_term(&mut new_terms, rs, sum) {
                        return None;
                    }
                    i = i.saturating_add(1);
                    j = j.saturating_add(1);
                }
            },
            (Some(&(rs, rc)), None) => {
                let v = i128::from(rc).checked_mul(scale_row)?;
                if !push_scaled_term(&mut new_terms, rs, v) {
                    return None;
                }
                i = i.saturating_add(1);
            }
            (None, Some(&(fs, fc))) => {
                let add = i128::from(fc).checked_mul(scale_form)?;
                if !push_scaled_term(&mut new_terms, fs, add) {
                    return None;
                }
                j = j.saturating_add(1);
            }
            (None, None) => break,
        }
    }

    Some(new_terms)
}

/// New terms of one row holding the pivot.
enum RowChange {
    Edit(Vec<working::edit::TermEdit>),
    Rebuild(Vec<(u32, i64)>),
}

/// Planned substitution into one row.
struct RowRewrite {
    row: usize,
    change: RowChange,
    lower: Option<i128>,
    upper: Option<i128>,
}

/// Planned substitution into one objective: `factor * formula` and the constant it adds.
struct ObjectiveRewrite {
    objective: usize,
    factor: i128,
    constant: i128,
}

/// Some row or objective cannot take the formula, or the frame expired.
struct Unsubstitutable;

/// Pivot coefficient of row `r_idx`, counting its deferred insertions.
fn pivot_coeff(
    row_edits: &super::edit::RowEdits,
    r_idx: usize,
    terms: &[(u32, i64)],
    pivot: u32,
    searchable: bool,
) -> Option<i64> {
    if searchable {
        return Some(row_edits.coeff(r_idx, terms, pivot));
    }
    terms
        .iter()
        .chain(row_edits.pending_of(r_idx))
        .find(|&&(s, _)| s == pivot)
        .map(|t| t.1)
}

/// Multipliers of the row and the formula that cancel pivot coefficient `a_piv`.
fn cancelling_scales(a_piv: i128, denom: i128) -> (i128, i128) {
    if a_piv % denom == 0 {
        return (1, a_piv / denom);
    }
    let g = i128::try_from(milp_exact::integer::gcd_u128(
        denom.unsigned_abs(),
        a_piv.unsigned_abs(),
    ))
    .unwrap_or(1);
    (denom / g, a_piv / g)
}

/// Merges sorted `terms` and `pending`, dropping zeros.
fn merge_pending(terms: &[(u32, i64)], pending: &[(u32, i64)]) -> Vec<(u32, i64)> {
    let mut merged = Vec::with_capacity(terms.len().saturating_add(pending.len()));
    let (mut i, mut j) = (0_usize, 0_usize);
    loop {
        let next = match (terms.get(i), pending.get(j)) {
            (Some(&t), p) if p.is_none_or(|p| t.0 <= p.0) => {
                i = i.saturating_add(1);
                t
            }
            (_, Some(&p)) => {
                j = j.saturating_add(1);
                p
            }
            (_, None) => return merged,
        };
        if next.1 != 0 {
            merged.push(next);
        }
    }
}

/// `scale * side - shift`, when it fits a row side.
fn shift_side(
    side: Option<i128>,
    scale: i128,
    shift: i128,
) -> Result<Option<i128>, Unsubstitutable> {
    side.map(|v| {
        v.checked_mul(scale)
            .and_then(|scaled| scaled.checked_sub(shift))
            .filter(|&shifted| math::side_fits(shifted))
            .ok_or(Unsubstitutable)
    })
    .transpose()
}

/// Plans the new terms of row `r_idx`, whose pivot coefficient is `a_piv`.
fn plan_row_terms(
    (r_idx, terms): (usize, &[(u32, i64)]),
    formula: &working::Formula,
    (a_piv, scale_row, scale_form): (i64, i128, i128),
    row_edits: &super::edit::RowEdits,
    searchable: bool,
    clock: &mut clock::DetClock,
) -> Result<RowChange, Unsubstitutable> {
    let pivot = formula.column;
    let plan = if searchable && scale_row == 1 {
        row_edits.plan_for_row(r_idx, terms, (pivot, a_piv), &formula.terms, scale_form)
    } else {
        super::edit::EditPlan::Rebuild
    };
    match plan {
        super::edit::EditPlan::OutOfRange => Err(Unsubstitutable),
        super::edit::EditPlan::Edit(edits) => {
            let steps = super::edit::search_steps(terms.len());
            super::edit::record_eighths(clock, edits.len().saturating_mul(steps));
            Ok(RowChange::Edit(edits))
        }
        super::edit::EditPlan::Rebuild => {
            if searchable {
                let rebuild_len = terms.len().saturating_add(formula.terms.len());
                super::edit::record_eighths(clock, rebuild_len);
            }
            let pending = row_edits.pending_of(r_idx);
            let merged = if pending.is_empty() {
                merge_substituted_terms(terms, pivot, scale_row, &formula.terms, scale_form)
            } else {
                let combined = merge_pending(terms, pending);
                merge_substituted_terms(&combined, pivot, scale_row, &formula.terms, scale_form)
            };
            merged.map(RowChange::Rebuild).ok_or(Unsubstitutable)
        }
    }
}

/// Plans the substitution into row `r_idx`, or `None` when it does not hold the pivot.
fn plan_row_rewrite(
    ws: &working::Working,
    r_idx: usize,
    formula: &working::Formula,
    row_edits: &mut super::edit::RowEdits,
    clock: &mut clock::DetClock,
) -> Result<Option<RowRewrite>, Unsubstitutable> {
    let Some(row) = ws.form.rows.get(r_idx).filter(|row| row.live) else {
        return Ok(None);
    };
    if clock.is_frame_expired() {
        return Err(Unsubstitutable);
    }
    let searchable = row_edits.is_searchable(r_idx, &row.terms, formula.terms.len(), clock);
    super::edit::record_eighths(
        clock,
        if searchable {
            super::edit::search_steps(row.terms.len())
        } else {
            row.terms.len().saturating_add(formula.terms.len())
        },
    );
    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
        return Err(Unsubstitutable);
    }
    let found = pivot_coeff(row_edits, r_idx, &row.terms, formula.column, searchable);
    let Some(a_piv) = found.filter(|&a| a != 0) else {
        return Ok(None);
    };
    let (scale_row, scale_form) = cancelling_scales(i128::from(a_piv), i128::from(formula.denom));
    let change = plan_row_terms(
        (r_idx, &row.terms),
        formula,
        (a_piv, scale_row, scale_form),
        row_edits,
        searchable,
        clock,
    )?;
    let shift = formula.rhs.checked_mul(scale_form).ok_or(Unsubstitutable)?;
    Ok(Some(RowRewrite {
        row: r_idx,
        change,
        lower: shift_side(row.lower, scale_row, shift)?,
        upper: shift_side(row.upper, scale_row, shift)?,
    }))
}

/// Checks that `formula` keeps every coefficient of `obj` integral and in range.
fn plan_objective_rewrite(
    objective: usize,
    obj: &working::WorkingObjective,
    formula: &working::Formula,
) -> Result<Option<ObjectiveRewrite>, Unsubstitutable> {
    let c_piv = obj.coeff(formula.column);
    let denom = i128::from(formula.denom);
    if c_piv == 0 {
        return Ok(None);
    }
    if c_piv % denom != 0 {
        return Err(Unsubstitutable);
    }
    let factor = c_piv / denom;
    let constant = formula
        .rhs
        .checked_mul(factor)
        .filter(|&delta| obj.constant.checked_add(delta).is_some())
        .ok_or(Unsubstitutable)?;
    let fits = formula.terms.iter().all(|&(fs, fc)| {
        i128::from(fc)
            .checked_mul(factor)
            .and_then(|add| obj.coeff(fs).checked_add(add))
            .is_some_and(|next| next == 0 || domain::Coefficient::admits(next))
    });
    if !fits {
        return Err(Unsubstitutable);
    }
    Ok(Some(ObjectiveRewrite {
        objective,
        factor,
        constant,
    }))
}

/// Plans the substitution into every row but the pivot row, and into every objective.
fn plan_substitution(
    ws: &working::Working,
    pivot_row_idx: usize,
    formula: &working::Formula,
    row_edits: &mut super::edit::RowEdits,
    clock: &mut clock::DetClock,
) -> Result<(Vec<RowRewrite>, Vec<ObjectiveRewrite>), Unsubstitutable> {
    let inc_rows: &[usize] = ws
        .inc
        .row_inc
        .get(formula.column as usize)
        .map_or(&[], Vec::as_slice);
    let mut rows = Vec::new();
    for &r_idx in inc_rows {
        if r_idx != pivot_row_idx {
            rows.extend(plan_row_rewrite(ws, r_idx, formula, row_edits, clock)?);
        }
    }
    let mut objectives = Vec::new();
    for (o_idx, obj) in ws.form.objectives.iter().enumerate() {
        objectives.extend(plan_objective_rewrite(o_idx, obj, formula)?);
    }
    Ok((rows, objectives))
}

fn apply_objective_rewrite(
    ws: &mut working::Working,
    formula: &working::Formula,
    rewrite: &ObjectiveRewrite,
) {
    let Some(obj) = ws.form.objectives.get_mut(rewrite.objective) else {
        return;
    };
    obj.terms.remove(&formula.column);
    if let Some(next_const) = obj.constant.checked_add(rewrite.constant) {
        obj.constant = next_const;
    }
    for &(fs, fc) in &formula.terms {
        if let Some(add) = i128::from(fc).checked_mul(rewrite.factor) {
            let e = obj.terms.entry(fs).or_insert(0);
            if let Some(next_e) = e.checked_add(add) {
                *e = next_e;
            }
            if *e == 0 {
                obj.terms.remove(&fs);
            }
        }
    }
}

/// Logs the substitution under the original or synthetic name of the pivot row.
fn log_substitution(
    ws: &mut working::Working,
    (pivot_row_idx, pivot_row_id): (usize, Option<problem::constraint::Id>),
    formula: &working::Formula,
    record_kind: super::SubstitutionRecordKind,
) {
    let column = problem::column::Id::new(formula.column);
    let denom = formula.denom;
    let rec = if let Some(row) = pivot_row_id {
        match record_kind {
            super::SubstitutionRecordKind::Equality if denom > 1 => {
                record::Record::ScaledSubstituted { column, row, denom }
            }
            super::SubstitutionRecordKind::Equality => record::Record::Substituted { column, row },
            super::SubstitutionRecordKind::SlackFold => record::Record::SlackFolded { column, row },
            super::SubstitutionRecordKind::BoundSingleton => {
                record::Record::BoundSubstituted { column, row }
            }
        }
    } else if let Some(&synthetic_row) = ws.form.row_to_synthetic.get(&pivot_row_idx) {
        let kind = match record_kind {
            super::SubstitutionRecordKind::Equality if denom > 1 => {
                record::SyntheticSubstitutionKind::ScaledEquality { denom }
            }
            super::SubstitutionRecordKind::Equality => record::SyntheticSubstitutionKind::Equality,
            super::SubstitutionRecordKind::SlackFold => {
                record::SyntheticSubstitutionKind::SlackFold
            }
            super::SubstitutionRecordKind::BoundSingleton => {
                record::SyntheticSubstitutionKind::BoundSingleton
            }
        };
        record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            kind,
        }
    } else {
        return;
    };
    ws.log.records.push(rec);
}

/// Substitutes `formula` into every row and objective, or changes nothing and returns `false`.
/// Rewritten rows are logged in `row_edits`.
pub(crate) fn apply_formula_substitution_tracking(
    ws: &mut working::Working,
    pivot_row_idx: usize,
    pivot_row_id: Option<problem::constraint::Id>,
    formula: working::Formula,
    record_kind: super::SubstitutionRecordKind,
    row_edits: &mut super::edit::RowEdits,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    let Ok((rows, objectives)) = plan_substitution(ws, pivot_row_idx, &formula, row_edits, clock)
    else {
        return Ok(false);
    };
    for rewrite in rows {
        if let Some(row_mut) = ws.form.rows.get_mut(rewrite.row) {
            row_mut.lower = rewrite.lower;
            row_mut.upper = rewrite.upper;
        }
        match rewrite.change {
            RowChange::Edit(edits) => row_edits.apply(ws, rewrite.row, edits, clock),
            RowChange::Rebuild(terms) => {
                row_edits.log_rebuilt(ws, rewrite.row);
                ws.replace_row_terms(rewrite.row, terms);
            }
        }
    }
    for rewrite in &objectives {
        apply_objective_rewrite(ws, &formula, rewrite);
    }

    row_edits.log_changed(pivot_row_idx);
    if ws.retire_row(pivot_row_idx) {
        ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.cols.eliminated.get_mut(formula.column as usize) {
        *elim = true;
        ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
    }
    log_substitution(ws, (pivot_row_idx, pivot_row_id), &formula, record_kind);
    ws.xform.push_substitute(formula);

    Ok(true)
}
