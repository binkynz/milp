//! Implied-free equality substitution and singleton bound substitution.

use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, row};

use crate::outcome;
use crate::postsolve::map;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::working;
use crate::working::{objective, row as working_row, strengthen, substitute};

const MAX_SUBSTITUTE_DEGREE: usize = 16;
const MAX_SUBSTITUTE_FILL: i64 = 12;
const MAX_SCALED_SUBSTITUTE_DEGREE: usize = 8;
const MAX_SCALED_SUBSTITUTE_FILL: i64 = 8;

/// Substitutes implied-free equality pivots and zero-cost column singletons out of the working
/// matrix and objectives.
pub(crate) fn run(
    working: &mut working::Working,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    for row_idx in 0..working.matrix.rows.len() {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(row_slot) = u32::try_from(row_idx) else {
            break;
        };
        let Some(listed) = working.matrix.rows.get(row_idx) else {
            continue;
        };
        if listed.liveness() != working_row::Liveness::Live
            || listed.guard() != working_row::Guard::Open
        {
            continue;
        }
        let (Some(lo), Some(hi)) = (listed.lower(), listed.upper()) else {
            continue;
        };
        if lo != hi || listed.terms().len() < 2 {
            continue;
        }
        let row_id = row::Id::new(row_slot);
        let terms = listed.terms().to_vec();
        working.charge(u64::try_from(terms.len()).unwrap_or(u64::MAX));

        if let Some((col_slot, formula, is_singleton_bound)) =
            select_pivot(working, row_id, &terms, lo)
        {
            let col_id = column::Id::new(col_slot);
            if is_singleton_bound {
                commit_singleton_bound(working, col_id, row_id, &terms, lo, formula, scheduler);
            } else {
                let (rec, max_deg, max_fill) = if formula.denom == 1 {
                    (
                        record::Record::Substituted {
                            column: col_id,
                            row: row_id,
                        },
                        MAX_SUBSTITUTE_DEGREE,
                        MAX_SUBSTITUTE_FILL,
                    )
                } else {
                    (
                        record::Record::ScaledSubstituted {
                            column: col_id,
                            row: row_id,
                            denom: formula.denom,
                        },
                        MAX_SCALED_SUBSTITUTE_DEGREE,
                        MAX_SCALED_SUBSTITUTE_FILL,
                    )
                };
                if working.commit_substitution(
                    col_id,
                    Some(row_id),
                    formula,
                    rec,
                    max_deg,
                    max_fill,
                ) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
            }
        }
    }

    Ok(true)
}

fn select_pivot(
    working: &working::Working,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
) -> Option<(u32, substitute::Formula, bool)> {
    let mut best_implied: Option<((bool, i64, usize, u32), substitute::Formula)> = None;
    let mut best_singleton: Option<((bool, i64, u32), substitute::Formula)> = None;
    for &(col_slot, a_k) in terms {
        if a_k == 0 {
            continue;
        }
        let Ok(col_idx) = usize::try_from(col_slot) else {
            continue;
        };
        if working.is_eliminated(col_slot)
            || working.is_merged_head(col_slot)
            || working.guards.protected.column(col_idx) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot))
        {
            continue;
        }
        let Some(formula) = substitute::SubMath::extract_equality_formula(
            terms,
            Some(rhs),
            Some(rhs),
            col_slot,
            &working.columns.kinds,
            substitute::Limits::Enforced,
        ) else {
            continue;
        };
        let (Some(&bounds), Some(&open)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
        ) else {
            continue;
        };
        let span_ok = substitute::SubMath::is_implied_free(
            &formula,
            bounds,
            open,
            &working.columns.boxes,
            &working.columns.opens,
        );
        let degree = working.live_column_degree(col_slot);
        if formula.denom > 1 && degree > MAX_SCALED_SUBSTITUTE_DEGREE {
            // Non-unit pivots exceeding degree limit can still qualify as singleton bound pivots.
        } else if span_ok {
            let key = (formula.denom > 1, formula.denom, degree, col_slot);
            if best_implied.as_ref().is_none_or(|(k, _)| key < *k) {
                best_implied = Some((key, formula));
            }
            continue;
        }
        let zero_cost = !working
            .matrix
            .objectives
            .iter()
            .any(|obj| obj.contains(col_slot));
        let singleton = degree == 1
            && working
                .matrix
                .by_column
                .get(col_idx)
                .is_some_and(|inc| inc.iter().any(|&(r, c)| r == row_id.get() && c != 0));
        if zero_cost && singleton {
            let key = (formula.denom > 1, formula.denom, col_slot);
            if best_singleton.as_ref().is_none_or(|(k, _)| key < *k) {
                best_singleton = Some((key, formula));
            }
        }
    }

    if let Some(((_, _, _, col_slot), formula)) = best_implied {
        return Some((col_slot, formula, false));
    }

    best_singleton.map(|((_, _, col_slot), formula)| (col_slot, formula, true))
}

fn commit_singleton_bound(
    working: &mut working::Working,
    col_id: column::Id,
    row_id: row::Id,
    terms: &[(u32, i64)],
    rhs: i128,
    formula: substitute::Formula,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
) {
    let Some(&bounds) = working.columns.boxes.get(col_id.slot()) else {
        return;
    };
    let Some(&open) = working.columns.opens.get(col_id.slot()) else {
        return;
    };
    let Some(a_k) = terms
        .iter()
        .find(|&&(slot, _)| slot == col_id.get())
        .map(|&(_, a)| i128::from(a))
    else {
        return;
    };
    // From `a_k x_k + sum a_j x_j = rhs` and `lo <= x_k <= hi`:
    // `rhs - a_k * hi <= sum a_j x_j <= rhs - a_k * lo` when `a_k > 0`, flipped for `a_k < 0`.
    let lo_term = (!open.is_lower_open())
        .then(|| a_k.checked_mul(i128::from(bounds.lower())))
        .flatten();
    let hi_term = (!open.is_upper_open())
        .then(|| a_k.checked_mul(i128::from(bounds.upper())))
        .flatten();
    let (new_lo, new_hi) = if a_k > 0 {
        (
            hi_term.and_then(|t| rhs.checked_sub(t)),
            lo_term.and_then(|t| rhs.checked_sub(t)),
        )
    } else {
        (
            lo_term.and_then(|t| rhs.checked_sub(t)),
            hi_term.and_then(|t| rhs.checked_sub(t)),
        )
    };
    if (!open.is_upper_open() && a_k > 0 && new_lo.is_none())
        || (!open.is_lower_open() && a_k > 0 && new_hi.is_none())
        || (!open.is_lower_open() && a_k < 0 && new_lo.is_none())
        || (!open.is_upper_open() && a_k < 0 && new_hi.is_none())
    {
        return;
    }
    if new_lo.is_some_and(|v| !strengthen::side_fits(v))
        || new_hi.is_some_and(|v| !strengthen::side_fits(v))
    {
        return;
    }
    if new_lo.is_none() && new_hi.is_none() {
        let rec = record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        };
        if working.commit_substitution(col_id, Some(row_id), formula, rec, 1, 0) {
            scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
        }
        return;
    }
    let sub_idx = working.matrix.substitutions.len();
    let remaining: Vec<(u32, i64)> = terms
        .iter()
        .copied()
        .filter(|&(slot, a)| slot != col_id.get() && a != 0)
        .collect();
    let _check_domain = domain::BOUND_LIMIT;
    working.rewrite_row(row_id, remaining, new_lo, new_hi);
    let sub_terms = working.expand_formula_terms(&formula.terms);
    working.matrix.substitutions.push(map::Substitution::new(
        col_id,
        formula.denom,
        formula.rhs,
        sub_terms,
    ));
    if let Some(meta) = working.columns.meta.get_mut(col_id.slot()) {
        meta.substituted = Some(sub_idx);
    }
    working
        .journal
        .log
        .records
        .push(record::Record::BoundSubstituted {
            column: col_id,
            row: row_id,
        });
    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
}
