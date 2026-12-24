//! Optimal-face domain fixing extraction, run-split inversion, and column tightening helpers.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{domain, problem};
use milp_presolve::{postsolve, record};

use crate::{self as search, merged_runs};

/// Collects the columns presolve fixed other than by dual reasoning.
///
/// Skips merged representatives: their fixed value is the sum of the run.
pub(super) fn collect_presolve_face_fixings(
    ps: &postsolve::Postsolve,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(fates) = ps.column_fates() else {
        return;
    };
    let mut dual_or_dominated = BTreeSet::new();
    for rec in ps.records() {
        match *rec {
            record::Record::ColumnFixed {
                column,
                fixing: record::Fixing::Dual,
                ..
            }
            | record::Record::ColumnDominated { column, .. } => {
                dual_or_dominated.insert(column.slot());
            }
            _ => {}
        }
    }
    let merged = merged_runs::representatives(ps, fates.len());
    for (slot, (fate, &is_merged)) in fates.iter().zip(&merged).enumerate() {
        if let postsolve::Fate::Fixed { value, fixing } = *fate
            && !is_merged
            && fixing != record::Fixing::Dual
            && !dual_or_dominated.contains(&slot)
            && let Ok(idx) = u32::try_from(slot)
        {
            let col = problem::column::Id::new(idx);
            out.push((col, domain::Side::Lower, value));
            out.push((col, domain::Side::Upper, value));
        }
    }
}

pub(super) fn map_reduced_fixing_to_parent(
    parent: &problem::Problem,
    postsolve_opt: Option<&postsolve::Postsolve>,
    red_col: problem::column::Id,
    side: domain::Side,
    val: i64,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(ps) = postsolve_opt else {
        out.push((red_col, side, val));
        return;
    };
    if ps.is_identity() {
        out.push((red_col, side, val));
        return;
    }
    if let Some(orig_col) = ps.unmerged_original_column(red_col) {
        out.push((orig_col, side, val));
        return;
    }
    if let Some(run) = ps.runs().iter().find(|r| r.reduced_rep == red_col) {
        invert_merged_run_fixing(parent, run, side, val, out);
    }
}

fn invert_merged_run_fixing(
    parent: &problem::Problem,
    run: &postsolve::RunSplit,
    side: domain::Side,
    val: i64,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let Some(rep_col) = parent.columns().get(run.orig_rep) else {
        return;
    };
    let (Some(rep_lo), Some(rep_hi)) = (rep_col.lower().finite(), rep_col.upper().finite()) else {
        return;
    };
    if rep_lo > rep_hi || rep_lo != run.orig_rep_lower || rep_hi != run.orig_rep_upper {
        return;
    }

    let mut run_members = Vec::with_capacity(run.members.len().saturating_add(1));
    run_members.push((run.orig_rep, rep_lo, rep_hi));
    let mut total_lower = i128::from(rep_lo);
    let mut total_upper = i128::from(rep_hi);
    for &(col_id, lower_hint, upper_hint) in &run.members {
        let Some(col) = parent.columns().get(col_id) else {
            return;
        };
        let (Some(lo), Some(hi)) = (col.lower().finite(), col.upper().finite()) else {
            return;
        };
        if lo > hi || lo != lower_hint || hi != upper_hint {
            return;
        }
        total_lower = match total_lower.checked_add(i128::from(lo)) {
            Some(sum) => sum,
            None => return,
        };
        total_upper = match total_upper.checked_add(i128::from(hi)) {
            Some(sum) => sum,
            None => return,
        };
        run_members.push((col_id, lo, hi));
    }

    match side {
        domain::Side::Upper => {
            let val128 = i128::from(val);
            if val128 < total_lower {
                return;
            }
            for (col_id, lo, hi) in run_members {
                let others_lo = total_lower.saturating_sub(i128::from(lo));
                let ub = val128.saturating_sub(others_lo);
                if ub < i128::from(hi)
                    && let Ok(ub_i64) = i64::try_from(ub)
                {
                    out.push((col_id, domain::Side::Upper, ub_i64));
                }
            }
        }
        domain::Side::Lower => {
            let val128 = i128::from(val);
            if val128 > total_upper {
                return;
            }
            for (col_id, lo, hi) in run_members {
                let others_hi = total_upper.saturating_sub(i128::from(hi));
                let lb = val128.saturating_sub(others_hi);
                if lb > i128::from(lo)
                    && let Ok(lb_i64) = i64::try_from(lb)
                {
                    out.push((col_id, domain::Side::Lower, lb_i64));
                }
            }
        }
    }
}

pub(super) fn collect_zero_row_face_fixings(
    prob: &problem::Problem,
    active_level: problem::objective::LevelId,
    out: &mut Vec<(problem::column::Id, domain::Side, i64)>,
) {
    let has_active_constraint = prob.constraints().iter().any(|(_, con)| match con.kind() {
        problem::constraint::ConstraintKind::Linear(lin) => lin.terms().iter().any(|&(c, a)| {
            a != 0
                && prob
                    .columns()
                    .get(c)
                    .is_some_and(|col| !col.finite().is_some_and(domain::Bounds::is_fixed))
        }),
        problem::constraint::ConstraintKind::Indicator(_) => true,
        problem::constraint::ConstraintKind::Cardinality(card) => !card.columns().is_empty(),
        _ => true,
    });
    if has_active_constraint {
        return;
    }

    let Some(lvl) = prob.objectives().level(active_level) else {
        return;
    };
    let Some(obj) = prob.objectives().objective(lvl.objective()) else {
        return;
    };

    for &(col_id, coeff) in obj.terms() {
        if coeff == 0 {
            continue;
        }
        let Some(col) = prob.columns().get(col_id) else {
            continue;
        };
        if col.finite().is_some_and(domain::Bounds::is_fixed) {
            continue;
        }
        if coeff > 0 {
            if let Some(lo) = col.lower().finite() {
                out.push((col_id, domain::Side::Upper, lo));
            }
        } else if let Some(hi) = col.upper().finite() {
            out.push((col_id, domain::Side::Lower, hi));
        }
    }
}

pub(super) fn canonicalize_face_fixings(
    prob: &problem::Problem,
    raw: Vec<(problem::column::Id, domain::Side, i64)>,
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut best: BTreeMap<(problem::column::Id, domain::Side), i64> = BTreeMap::new();
    for (col_id, side, val) in raw {
        let Some(col) = prob.columns().get(col_id) else {
            continue;
        };
        let redundant = match side {
            domain::Side::Lower => col.lower().finite().is_some_and(|lo| val <= lo),
            domain::Side::Upper => col.upper().finite().is_some_and(|hi| val >= hi),
        };
        if redundant {
            continue;
        }
        best.entry((col_id, side))
            .and_modify(|cur| {
                *cur = match side {
                    domain::Side::Lower => (*cur).max(val),
                    domain::Side::Upper => (*cur).min(val),
                };
            })
            .or_insert(val);
    }

    best.into_iter().map(|((c, s), v)| (c, s, v)).collect()
}

pub(super) fn apply_fixings_to_columns(
    cols: &mut [problem::column::Column],
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
) -> Result<bool, search::SearchError> {
    for &(col_id, side, value) in face_fixings {
        let Some(col) = cols.get_mut(col_id.slot()) else {
            continue;
        };
        if !tighten_column_side(col, side, value)? {
            return Ok(false);
        }
    }

    Ok(true)
}

pub(super) fn tighten_column_side(
    col: &mut problem::column::Column,
    side: domain::Side,
    value: i64,
) -> Result<bool, search::SearchError> {
    let mut lo = col.lower();
    let mut hi = col.upper();
    match side {
        domain::Side::Lower => {
            let next = lo.finite().map_or(value, |cur| cur.max(value));
            lo = problem::column::Side::Finite(next);
        }
        domain::Side::Upper => {
            let next = hi.finite().map_or(value, |cur| cur.min(value));
            hi = problem::column::Side::Finite(next);
        }
    }
    if let (problem::column::Side::Finite(l), problem::column::Side::Finite(u)) = (lo, hi)
        && l > u
    {
        return Ok(false);
    }
    *col = problem::column::Column::sided(lo, hi, col.integrality()).map_err(|err| {
        search::SearchError::Model {
            detail: err.to_string(),
        }
    })?;

    Ok(true)
}

pub(super) fn fixed_col_value(
    cols: &[problem::column::Column],
    col_id: problem::column::Id,
) -> Option<i64> {
    cols.get(col_id.slot())
        .and_then(|c| c.finite())
        .filter(|b| b.is_fixed())
        .map(domain::Bounds::lower)
}
