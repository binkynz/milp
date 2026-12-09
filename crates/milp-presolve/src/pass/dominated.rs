//! Variable dominance detection and bound-fixing elimination.

use std::sync::atomic::AtomicBool;

use milp_core::model::column;
use milp_core::space::acceptor;

use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::settings;
use crate::working;
use crate::working::{objective, rewrite, row as working_row};

const MAX_DOMINATED_PAIRS_CHECKED: usize = 65_536;
const MAX_DOMINATED_PARTNERS_PER_COLUMN: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShiftDirection {
    DecreaseFirst,
    IncreaseFirst,
}

/// Eliminates dominated columns (honoring [`acceptor::Acceptance`] and protected columns) by
/// fixing dominated variables at their extreme feasible bound.
pub(crate) fn run(
    working: &mut working::Working,
    mode: settings::ColumnStageMode,
    acceptance: acceptor::Acceptance,
    scheduler: &mut scheduler::PresolveScheduler<'_>,
    cancel: Option<&AtomicBool>,
) -> Result<bool, outcome::Contradiction> {
    if mode == settings::ColumnStageMode::Off || acceptance == acceptor::Acceptance::Refusing {
        return Ok(true);
    }
    let num_cols = working.columns.boxes.len();
    let multi_obj = working.matrix.objectives.len() > 1;
    let mut pairs_checked = 0_usize;
    let mut partner_stamp = vec![0_u32; num_cols];
    let mut stamp = 0_u32;
    let mut partners: Vec<u32> = Vec::with_capacity(MAX_DOMINATED_PARTNERS_PER_COLUMN);

    for c_i in 0..num_cols {
        if scheduler::PresolveScheduler::flag_cancelled(cancel)
            || !scheduler.record_work(1).is_running()
        {
            return Ok(false);
        }
        let Ok(col_i) = u32::try_from(c_i) else {
            break;
        };
        if working.is_eliminated(col_i)
            || working.guards.protected.column(c_i) != protected::Guard::Open
            || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_i))
        {
            continue;
        }
        let (Some(&b_i), Some(&o_i), Some(&cost_i)) = (
            working.columns.boxes.get(c_i),
            working.columns.opens.get(c_i),
            working.columns.costs.get(c_i),
        ) else {
            continue;
        };
        if o_i.both_bounded() && b_i.is_fixed() {
            continue;
        }
        if !multi_obj {
            let Some((_, obj_i)) = cost_i.single_coeff() else {
                continue;
            };
            if working
                .matrix
                .objectives
                .first()
                .is_some_and(|obj| obj.coeff(col_i) != obj_i)
            {
                continue;
            }
        }
        if pairs_checked >= MAX_DOMINATED_PAIRS_CHECKED {
            return Ok(true);
        }
        // Collect candidate partner columns sharing at least one live row with `c_i`.
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            partner_stamp.fill(0);
            stamp = 1;
        }
        partners.clear();
        if let Some(inc_i) = working.matrix.by_column.get(c_i) {
            for &(row_slot, coeff_i) in inc_i {
                if coeff_i == 0 {
                    continue;
                }
                let Ok(r_idx) = usize::try_from(row_slot) else {
                    continue;
                };
                let Some(listed) = working.matrix.rows.get(r_idx) else {
                    continue;
                };
                if listed.liveness() != working_row::Liveness::Live {
                    continue;
                }
                for &(col_j, coeff_j) in listed.terms() {
                    if col_j != col_i
                        && coeff_j != 0
                        && let Ok(j_idx) = usize::try_from(col_j)
                        && let Some(slot) = partner_stamp.get_mut(j_idx)
                        && *slot != stamp
                    {
                        *slot = stamp;
                        partners.push(col_j);
                        if partners.len() >= MAX_DOMINATED_PARTNERS_PER_COLUMN {
                            break;
                        }
                    }
                }
                if partners.len() >= MAX_DOMINATED_PARTNERS_PER_COLUMN {
                    break;
                }
            }
        }
        partners.sort_unstable();
        for &col_j in &partners {
            if pairs_checked >= MAX_DOMINATED_PAIRS_CHECKED {
                return Ok(true);
            }
            pairs_checked = pairs_checked.saturating_add(1);
            let Ok(c_j) = usize::try_from(col_j) else {
                continue;
            };
            if working.is_eliminated(col_j)
                || working.guards.protected.column(c_j) != protected::Guard::Open
                || objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_j))
            {
                continue;
            }
            let (Some(&b_j), Some(&o_j), Some(&k_i), Some(&k_j), Some(&cost_j)) = (
                working.columns.boxes.get(c_j),
                working.columns.opens.get(c_j),
                working.columns.kinds.get(c_i),
                working.columns.kinds.get(c_j),
                working.columns.costs.get(c_j),
            ) else {
                continue;
            };
            if k_i == column::Integrality::Continuous && k_j == column::Integrality::Integer {
                // Increasing integer `j` cannot safely compensate for fractional continuous `i`.
                continue;
            }
            if !multi_obj {
                let Some((_, obj_j)) = cost_j.single_coeff() else {
                    continue;
                };
                if working
                    .matrix
                    .objectives
                    .first()
                    .is_some_and(|obj| obj.coeff(col_j) != obj_j)
                {
                    continue;
                }
            }
            if o_j.both_bounded() && b_j.is_fixed() {
                continue;
            }
            let dec_cost_ok = if !multi_obj {
                cost_j.single_coeff().map_or(0, |(_, c)| c)
                    <= cost_i.single_coeff().map_or(0, |(_, c)| c)
            } else if cost_i.is_zero() && cost_j.is_zero() {
                true
            } else {
                objective::dominates_cost_vector(
                    &working.matrix.objectives,
                    &working.guards.level_order,
                    col_j,
                    col_i,
                )
            };
            // Decreasing `i` (`x_i -> x_i - d`, `x_j -> x_j + d`): preserves or improves
            // objective vector and feasibility whenever `j` has an open upper bound.
            if !o_i.is_lower_open()
                && o_j.is_upper_open()
                && dec_cost_ok
                && shift_dominates(
                    &working.matrix.rows,
                    &working.matrix.by_column,
                    col_i,
                    col_j,
                    ShiftDirection::DecreaseFirst,
                )
            {
                if working.fix_column(col_i, b_i.lower(), record::Fixing::Dominated, None)
                    == rewrite::BoundUpdate::Updated
                {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
                break;
            }
            let inc_cost_ok = if !multi_obj {
                cost_i.single_coeff().map_or(0, |(_, c)| c)
                    <= cost_j.single_coeff().map_or(0, |(_, c)| c)
            } else if cost_i.is_zero() && cost_j.is_zero() {
                true
            } else {
                objective::dominates_cost_vector(
                    &working.matrix.objectives,
                    &working.guards.level_order,
                    col_i,
                    col_j,
                )
            };
            // Increasing `i` (`x_i -> x_i + d`, `x_j -> x_j - d`): preserves or improves
            // objective vector and feasibility whenever `j` has an open lower bound.
            if !o_i.is_upper_open()
                && o_j.is_lower_open()
                && inc_cost_ok
                && shift_dominates(
                    &working.matrix.rows,
                    &working.matrix.by_column,
                    col_i,
                    col_j,
                    ShiftDirection::IncreaseFirst,
                )
            {
                if working.fix_column(col_i, b_i.upper(), record::Fixing::Dominated, None)
                    == rewrite::BoundUpdate::Updated
                {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
                break;
            }
        }
    }

    Ok(true)
}

pub(crate) fn shift_dominates(
    rows_slice: &[working_row::Row],
    by_column: &[Vec<(u32, i64)>],
    col_i: u32,
    col_j: u32,
    direction: ShiftDirection,
) -> bool {
    let Ok(c_i) = usize::try_from(col_i) else {
        return false;
    };
    let Ok(c_j) = usize::try_from(col_j) else {
        return false;
    };
    let (Some(inc_i), Some(inc_j)) = (by_column.get(c_i), by_column.get(c_j)) else {
        return false;
    };
    // Merge sorted `(row_slot, coeff)` lists without `BTreeSet` allocation while reading live
    // coefficients from `listed.terms()` (which coefficient strengthening updates in place).
    let term_coeff = |terms: &[(u32, i64)], col_slot: u32| -> i64 {
        if terms.len() <= 16 {
            terms
                .iter()
                .find(|&&(c, _)| c == col_slot)
                .map_or(0_i64, |&(_, a)| a)
        } else {
            terms
                .binary_search_by_key(&col_slot, |&(c, _)| c)
                .ok()
                .and_then(|pos| terms.get(pos).map(|&(_, a)| a))
                .or_else(|| terms.iter().find(|&&(c, _)| c == col_slot).map(|&(_, a)| a))
                .unwrap_or(0_i64)
        }
    };
    let row_compat = |row_slot: u32| -> Result<bool, bool> {
        let Ok(r_idx) = usize::try_from(row_slot) else {
            return Err(false);
        };
        let Some(listed) = rows_slice.get(r_idx) else {
            return Ok(true);
        };
        if listed.liveness() != working_row::Liveness::Live {
            return Ok(true);
        }
        let terms = listed.terms();
        let a_i = term_coeff(terms, col_i);
        let a_j = term_coeff(terms, col_j);
        let delta = match direction {
            ShiftDirection::DecreaseFirst => i128::from(a_j).saturating_sub(i128::from(a_i)),
            ShiftDirection::IncreaseFirst => i128::from(a_i).saturating_sub(i128::from(a_j)),
        };
        let compatible = match (listed.lower(), listed.upper()) {
            (Some(_), Some(_)) => delta == 0,
            (None, Some(_)) => delta <= 0,
            (Some(_), None) => delta >= 0,
            (None, None) => true,
        };

        Ok(compatible)
    };
    let mut i = 0_usize;
    let mut j = 0_usize;
    while i < inc_i.len() || j < inc_j.len() {
        while let Some(&(_, a)) = inc_i.get(i) {
            if a != 0 {
                break;
            }
            i += 1;
        }
        while let Some(&(_, a)) = inc_j.get(j) {
            if a != 0 {
                break;
            }
            j += 1;
        }
        let row_slot = match (inc_i.get(i), inc_j.get(j)) {
            (Some(&(ri, _)), Some(&(rj, _))) => {
                if ri < rj {
                    i += 1;
                    ri
                } else if rj < ri {
                    j += 1;
                    rj
                } else {
                    i += 1;
                    j += 1;
                    ri
                }
            }
            (Some(&(ri, _)), None) => {
                i += 1;
                ri
            }
            (None, Some(&(rj, _))) => {
                j += 1;
                rj
            }
            (None, None) => break,
        };
        match row_compat(row_slot) {
            Ok(true) => {}
            Ok(false) | Err(_) => return false,
        }
    }

    true
}
