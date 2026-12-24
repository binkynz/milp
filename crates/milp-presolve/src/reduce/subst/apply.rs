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
    let pivot = formula.column;
    let denom_i = i128::from(formula.denom);

    let inc_rows: &[usize] = ws
        .inc
        .row_inc
        .get(pivot as usize)
        .map_or(&[], Vec::as_slice);
    let mut pending_rewrites = Vec::new();
    for &r_idx in inc_rows {
        if r_idx == pivot_row_idx {
            continue;
        }
        let Some(row) = ws.form.rows.get(r_idx) else {
            continue;
        };
        if !row.live {
            continue;
        }
        if clock.is_frame_expired() {
            return Ok(false);
        }
        let rebuild_len = row.terms.len().saturating_add(formula.terms.len());
        let searchable = row_edits.is_searchable(r_idx, &row.terms, formula.terms.len(), clock);
        super::edit::record_eighths(
            clock,
            if searchable {
                super::edit::search_steps(row.terms.len())
            } else {
                rebuild_len
            },
        );
        if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
            return Ok(false);
        }
        let found = if searchable {
            Some(row_edits.coeff(r_idx, &row.terms, pivot))
        } else {
            let in_row = row.terms.iter().find(|&&(s, _)| s == pivot).map(|t| t.1);
            in_row.or_else(|| {
                let p = row_edits.pending_of(r_idx);
                (!p.is_empty())
                    .then(|| p.iter().find(|&&(s, _)| s == pivot).map(|t| t.1))
                    .flatten()
            })
        };
        let Some(a_piv) = found.filter(|&a| a != 0) else {
            continue;
        };
        let a_piv_i = i128::from(a_piv);
        let (scale_row, scale_form) = if a_piv_i % denom_i == 0 {
            (1_i128, a_piv_i / denom_i)
        } else {
            let g = i128::try_from(milp_exact::integer::gcd_u128(
                denom_i.unsigned_abs(),
                a_piv_i.unsigned_abs(),
            ))
            .unwrap_or(1);
            (denom_i / g, a_piv_i / g)
        };
        let plan = if searchable && scale_row == 1 {
            row_edits.plan_for_row(
                r_idx,
                &row.terms,
                (pivot, a_piv),
                &formula.terms,
                scale_form,
            )
        } else {
            super::edit::EditPlan::Rebuild
        };
        let change = match plan {
            super::edit::EditPlan::OutOfRange => return Ok(false),
            super::edit::EditPlan::Edit(edits) => {
                let steps = super::edit::search_steps(row.terms.len());
                super::edit::record_eighths(clock, edits.len().saturating_mul(steps));
                RowChange::Edit(edits)
            }
            super::edit::EditPlan::Rebuild => {
                if searchable {
                    super::edit::record_eighths(clock, rebuild_len);
                }
                let pending = row_edits.pending_of(r_idx);
                let terms_opt = if pending.is_empty() {
                    merge_substituted_terms(
                        &row.terms,
                        pivot,
                        scale_row,
                        &formula.terms,
                        scale_form,
                    )
                } else {
                    let mut combined =
                        Vec::with_capacity(row.terms.len().saturating_add(pending.len()));
                    let (mut i, mut j) = (0_usize, 0_usize);
                    while i < row.terms.len() || j < pending.len() {
                        match (row.terms.get(i), pending.get(j)) {
                            (Some(&(rs, rc)), Some(&(ps, pc))) => {
                                if rs <= ps {
                                    if rc != 0 {
                                        combined.push((rs, rc));
                                    }
                                    i = i.saturating_add(1);
                                } else {
                                    if pc != 0 {
                                        combined.push((ps, pc));
                                    }
                                    j = j.saturating_add(1);
                                }
                            }
                            (Some(&(rs, rc)), None) => {
                                if rc != 0 {
                                    combined.push((rs, rc));
                                }
                                i = i.saturating_add(1);
                            }
                            (None, Some(&(ps, pc))) => {
                                if pc != 0 {
                                    combined.push((ps, pc));
                                }
                                j = j.saturating_add(1);
                            }
                            (None, None) => break,
                        }
                    }
                    merge_substituted_terms(&combined, pivot, scale_row, &formula.terms, scale_form)
                };
                let Some(terms) = terms_opt else {
                    return Ok(false);
                };
                RowChange::Rebuild(terms)
            }
        };
        let Some(shift) = formula.rhs.checked_mul(scale_form) else {
            return Ok(false);
        };
        let new_lo = match row.lower {
            Some(l) => {
                let Some(scaled) = l.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nl) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nl) {
                    return Ok(false);
                }
                Some(nl)
            }
            None => None,
        };
        let new_hi = match row.upper {
            Some(u) => {
                let Some(scaled) = u.checked_mul(scale_row) else {
                    return Ok(false);
                };
                let Some(nu) = scaled.checked_sub(shift) else {
                    return Ok(false);
                };
                if !math::side_fits(nu) {
                    return Ok(false);
                }
                Some(nu)
            }
            None => None,
        };
        pending_rewrites.push((r_idx, change, new_lo, new_hi));
    }

    let mut pending_obj_updates: Vec<(usize, i128, i128)> = Vec::new();
    for (o_idx, obj) in ws.form.objectives.iter().enumerate() {
        if let Some(&c_piv) = obj.terms.get(&pivot)
            && c_piv != 0
        {
            if c_piv % denom_i != 0 {
                return Ok(false);
            }
            let factor = c_piv / denom_i;
            let Some(const_delta) = formula.rhs.checked_mul(factor) else {
                return Ok(false);
            };
            if obj.constant.checked_add(const_delta).is_none() {
                return Ok(false);
            }
            for &(fs, fc) in &formula.terms {
                let Some(add) = i128::from(fc).checked_mul(factor) else {
                    return Ok(false);
                };
                let cur = obj.terms.get(&fs).copied().unwrap_or(0);
                let Some(next_val) = cur.checked_add(add) else {
                    return Ok(false);
                };
                if next_val != 0 && !domain::Coefficient::admits(next_val) {
                    return Ok(false);
                }
            }
            pending_obj_updates.push((o_idx, factor, const_delta));
        }
    }

    for (r_idx, change, new_lo, new_hi) in pending_rewrites {
        if let Some(row_mut) = ws.form.rows.get_mut(r_idx) {
            row_mut.lower = new_lo;
            row_mut.upper = new_hi;
        }
        match change {
            RowChange::Edit(edits) => row_edits.apply(ws, r_idx, edits, clock),
            RowChange::Rebuild(terms) => {
                row_edits.log_rebuilt(ws, r_idx);
                ws.replace_row_terms(r_idx, terms);
            }
        }
    }
    for (o_idx, factor, const_delta) in pending_obj_updates {
        if let Some(obj) = ws.form.objectives.get_mut(o_idx) {
            let _ = obj.terms.remove(&pivot);
            if let Some(next_const) = obj.constant.checked_add(const_delta) {
                obj.constant = next_const;
            }
            for &(fs, fc) in &formula.terms {
                if let Some(add) = i128::from(fc).checked_mul(factor) {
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
    }

    row_edits.log_changed(pivot_row_idx);
    if ws.retire_row(pivot_row_idx) {
        ws.log.counts.rows_removed = ws.log.counts.rows_removed.saturating_add(1);
    }
    if let Some(elim) = ws.cols.eliminated.get_mut(pivot as usize) {
        *elim = true;
        ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
    }
    if let Some(id) = pivot_row_id {
        let column = problem::column::Id::new(pivot);
        match record_kind {
            super::SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    ws.log.records.push(record::Record::ScaledSubstituted {
                        column,
                        row: id,
                        denom: formula.denom,
                    });
                } else {
                    ws.log
                        .records
                        .push(record::Record::Substituted { column, row: id });
                }
            }
            super::SubstitutionRecordKind::SlackFold => {
                ws.log
                    .records
                    .push(record::Record::SlackFolded { column, row: id });
            }
            super::SubstitutionRecordKind::BoundSingleton => {
                ws.log
                    .records
                    .push(record::Record::BoundSubstituted { column, row: id });
            }
        }
    } else if let Some(&synthetic_row) = ws.form.row_to_synthetic.get(&pivot_row_idx) {
        let column = problem::column::Id::new(pivot);
        let kind = match record_kind {
            super::SubstitutionRecordKind::Equality => {
                if formula.denom > 1 {
                    record::SyntheticSubstitutionKind::ScaledEquality {
                        denom: formula.denom,
                    }
                } else {
                    record::SyntheticSubstitutionKind::Equality
                }
            }
            super::SubstitutionRecordKind::SlackFold => {
                record::SyntheticSubstitutionKind::SlackFold
            }
            super::SubstitutionRecordKind::BoundSingleton => {
                record::SyntheticSubstitutionKind::BoundSingleton
            }
        };
        ws.log.records.push(record::Record::SyntheticSubstituted {
            column,
            synthetic_row,
            kind,
        });
    }
    ws.xform.push_substitute(formula);

    Ok(true)
}
