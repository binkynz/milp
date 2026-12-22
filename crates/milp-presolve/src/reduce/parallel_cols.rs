//! Parallel column signature grouping and merging.

use std::collections::{BTreeMap, BTreeSet};

use milp_core::{clock, domain, problem, space};

use crate::{record, working};

/// Merges identical/parallel unfixed integer or continuous columns (same integrality)
/// with compatible zero-based domains `[0, u]` and identical objective profiles across all levels.
pub(crate) fn merge_parallel_cols(
    ws: &mut working::Working,
    acceptance: space::Acceptance,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<bool, record::Contradiction> {
    if matches!(acceptance, space::Acceptance::Refusing)
        || clock::CancelToken::any_cancelled(cancel)
        || clock.is_frame_expired()
    {
        return Ok(false);
    }

    let n = ws.cols.boxes.len();
    type ColSignature = (bool, Vec<i128>, Vec<(usize, i64)>);
    let mut sig_groups: BTreeMap<ColSignature, Vec<u32>> = BTreeMap::new();
    let transpose_wu = u64::try_from(
        ws.total_live_nnz()
            .saturating_add(ws.form.rows.len())
            .div_ceil(8)
            .max(1),
    )
    .unwrap_or(1);
    clock.record(clock::CounterFamily::Detection, transpose_wu);
    if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
        return Ok(false);
    }
    let live_by_col = live_row_coefficients_by_column(ws, n);

    for idx in 0..n {
        if clock::CancelToken::any_cancelled(cancel) || clock.is_frame_expired() {
            break;
        }
        if idx.is_multiple_of(8) {
            clock.record(clock::CounterFamily::Detection, 1);
        }
        let Ok(slot) = u32::try_from(idx) else {
            break;
        };
        if ws.cols.eliminated.get(idx).copied().unwrap_or(true)
            || ws.cols.col_guards.get(idx).copied() == Some(working::Guard::Protected)
            || ws.cols.level_cols.get(idx).copied().unwrap_or(false)
            || super::has_live_indicator_or_card(ws, idx)
        {
            continue;
        }
        let (Some(&b), Some(&o), Some(&kind)) = (
            ws.cols.boxes.get(idx),
            ws.cols.opens.get(idx),
            ws.cols.kinds.get(idx),
        ) else {
            continue;
        };
        if !o.both_bounded() || b.lower() >= b.upper() {
            continue;
        }
        let is_int = matches!(kind, problem::column::Integrality::Integer);

        let mut row_profile = Vec::new();
        if let Some(inc) = ws.inc.row_inc.get(idx) {
            let col_entries = live_by_col.get(idx).map_or(&[][..], Vec::as_slice);
            for &r_idx in inc {
                if let Some(row) = ws.form.rows.get(r_idx)
                    && let Ok(pos) = col_entries.binary_search_by_key(&r_idx, |&(r, _)| r)
                    && let Some(&(_, coeff)) = col_entries.get(pos)
                {
                    if row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some() {
                        row_profile.clear();
                        break;
                    }
                    row_profile.push((r_idx, coeff));
                }
            }
        }
        if row_profile.is_empty() {
            continue;
        }
        row_profile.sort_unstable();
        clock.record(
            clock::CounterFamily::Detection,
            u64::try_from(row_profile.len()).unwrap_or(u64::MAX),
        );
        let obj_profile: Vec<i128> = ws
            .form
            .objectives
            .iter()
            .map(|o| o.terms.get(&slot).copied().unwrap_or(0))
            .collect();
        sig_groups
            .entry((is_int, obj_profile, row_profile))
            .or_default()
            .push(slot);
    }

    let mut progress = false;
    let mut invalidated_probe_cols = BTreeSet::new();
    for cols in sig_groups.into_values() {
        if cols.len() < 2 {
            continue;
        }
        let Some(&rep) = cols.first() else {
            continue;
        };
        let Some(&rep_box) = ws.cols.boxes.get(rep as usize) else {
            continue;
        };
        let mut combined_lo = i128::from(rep_box.lower());
        let mut combined_hi = i128::from(rep_box.upper());
        let mut absorbed_list = Vec::new();
        for &other in cols.iter().skip(1) {
            let Some(&other_box) = ws.cols.boxes.get(other as usize) else {
                continue;
            };
            let other_lo = other_box.lower();
            let other_hi = other_box.upper();
            let (Some(next_lo), Some(next_hi)) = (
                combined_lo.checked_add(i128::from(other_lo)),
                combined_hi.checked_add(i128::from(other_hi)),
            ) else {
                break;
            };
            if !domain::Bounds::admits(next_lo) || !domain::Bounds::admits(next_hi) {
                break;
            }
            let Ok(step_rep_lo) = i64::try_from(combined_lo) else {
                break;
            };
            combined_lo = next_lo;
            combined_hi = next_hi;
            absorbed_list.push((other, other_lo, other_hi, step_rep_lo));
        }
        if absorbed_list.is_empty() {
            continue;
        }
        let (Ok(rep_lo64), Ok(rep_hi64)) = (i64::try_from(combined_lo), i64::try_from(combined_hi))
        else {
            continue;
        };
        let Ok(new_rep_box) = domain::Bounds::new(rep_lo64, rep_hi64) else {
            continue;
        };
        if let Some(b) = ws.cols.boxes.get_mut(rep as usize) {
            *b = new_rep_box;
        }
        ws.dirty.binary_dirty = true;

        for (absorbed, absorbed_lower, absorbed_upper, rep_lower) in absorbed_list {
            // Remove absorbed column from all live linear rows & objectives cleanly (`rep` represents sum!).
            ws.remove_column_from_rows(absorbed);
            for obj in &mut ws.form.objectives {
                obj.terms.remove(&absorbed);
            }
            if let Some(elim) = ws.cols.eliminated.get_mut(absorbed as usize) {
                *elim = true;
                ws.log.counts.cols_removed = ws.log.counts.cols_removed.saturating_add(1);
            }
            let merge = working::ParallelMerge {
                absorbed,
                rep,
                absorbed_lower,
                absorbed_upper,
                rep_lower,
            };
            ws.xform.push_merge(merge);
            invalidated_probe_cols.insert(rep);
            invalidated_probe_cols.insert(absorbed);
            ws.log.records.push(record::Record::ColumnsMerged {
                into: problem::column::Id::new(rep),
                absorbed: problem::column::Id::new(absorbed),
            });
            progress = true;
        }
        ws.mark_col_rows_dirty(rep);
    }
    if !invalidated_probe_cols.is_empty() && !ws.log.probe_observations.is_empty() {
        ws.log
            .probe_observations
            .retain(|obs| !invalidated_probe_cols.contains(&obs.column));
        for obs in &mut ws.log.probe_observations {
            obs.implied
                .retain(|&(col, _, _)| !invalidated_probe_cols.contains(&col));
        }
        ws.log.probe_observations.retain(|obs| {
            !obs.implied.is_empty() || !matches!(obs.verdict, record::ProbeVerdict::Feasible)
        });
    }

    Ok(progress)
}

/// Transposes the live linear rows into per-column `(row, coefficient)` lists in one
/// non-truncating `O(nnz)` sweep.
pub(super) fn live_row_coefficients_by_column(
    ws: &working::Working,
    num_cols: usize,
) -> Vec<Vec<(usize, i64)>> {
    let mut by_col: Vec<Vec<(usize, i64)>> = vec![Vec::new(); num_cols];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if !row.live {
            continue;
        }
        for &(slot, coeff) in &row.terms {
            if let Ok(col) = usize::try_from(slot)
                && let Some(list) = by_col.get_mut(col)
                && list.last().map(|&(r, _)| r) != Some(r_idx)
            {
                list.push((r_idx, coeff));
            }
        }
    }
    by_col
}
