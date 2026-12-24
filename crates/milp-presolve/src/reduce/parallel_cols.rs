//! Parallel column signature grouping and merging.

use std::{cmp, collections::BTreeSet};

use milp_core::{clock, domain, problem, space, util};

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
    // Eligible columns by profile fingerprint: only columns sharing one are compared in full.
    let mut eligible: Vec<(u64, u32)> = Vec::new();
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

        let entries = live_by_col.column(idx);
        let blocked = entries.iter().any(|&(r_idx, _)| {
            ws.form.rows.get(r_idx).is_some_and(|row| {
                row.guard == working::Guard::Protected || row.shadow_of_indicator.is_some()
            })
        });
        if blocked || entries.is_empty() {
            continue;
        }
        clock.record(
            clock::CounterFamily::Detection,
            util::sat_u64(entries.len()),
        );
        eligible.push((fingerprint(is_int, entries), slot));
    }
    let sig_groups = parallel_groups(ws, &live_by_col, eligible);

    let mut progress = false;
    let mut invalidated_probe_cols = BTreeSet::new();
    let mut absorbed_slots = Vec::new();
    for cols in sig_groups {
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
            // Collect absorbed columns to strip from linear rows in one batch (`rep` represents sum).
            absorbed_slots.push(absorbed);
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
    if !absorbed_slots.is_empty() {
        ws.remove_columns_from_rows(&absorbed_slots);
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

/// Mixes a column's integrality and live row entries into one word.
fn fingerprint(is_int: bool, entries: &[(usize, i64)]) -> u64 {
    let mix = |acc: u64, word: u64| {
        (acc ^ word)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .rotate_left(29)
    };
    entries
        .iter()
        .fold(u64::from(is_int), |acc, &(row, coeff)| {
            mix(mix(acc, util::sat_u64(row)), coeff.cast_unsigned())
        })
}

/// Groups of two or more `eligible` columns with equal integrality, objective and row entries,
/// ordered by that profile, each in column order.
fn parallel_groups(
    ws: &working::Working,
    by_col: &LiveColumns,
    mut eligible: Vec<(u64, u32)>,
) -> Vec<Vec<u32>> {
    let is_int = |slot: u32| {
        ws.cols
            .kinds
            .get(slot as usize)
            .is_some_and(|k| matches!(k, problem::column::Integrality::Integer))
    };
    let objective = |slot: u32| {
        ws.form
            .objectives
            .iter()
            .map(move |o| o.terms.get(&slot).copied().unwrap_or(0))
    };
    let by_profile = |a: u32, b: u32| -> cmp::Ordering {
        is_int(a)
            .cmp(&is_int(b))
            .then_with(|| objective(a).cmp(objective(b)))
            .then_with(|| by_col.column(a as usize).cmp(by_col.column(b as usize)))
    };
    eligible.sort_unstable();
    let mut groups: Vec<Vec<u32>> = Vec::new();
    for alike in eligible.chunk_by(|a, b| a.0 == b.0) {
        if alike.len() < 2 {
            continue;
        }
        let mut slots: Vec<u32> = alike.iter().map(|&(_, slot)| slot).collect();
        slots.sort_by(|&a, &b| by_profile(a, b));
        groups.extend(
            slots
                .chunk_by(|&a, &b| by_profile(a, b).is_eq())
                .filter(|group| group.len() >= 2)
                .map(<[u32]>::to_vec),
        );
    }
    groups.sort_by(|a, b| match (a.first(), b.first()) {
        (Some(&a), Some(&b)) => by_profile(a, b),
        _ => cmp::Ordering::Equal,
    });

    groups
}

/// Live linear rows by column.
pub(super) struct LiveColumns {
    /// End of each column's range in `entries`; a range starts where the previous one ends.
    ends: Vec<usize>,
    entries: Vec<(usize, i64)>,
}

impl LiveColumns {
    /// `(row, coefficient)` entries of column `idx`, by row.
    pub(super) fn column(&self, idx: usize) -> &[(usize, i64)] {
        let start = idx
            .checked_sub(1)
            .and_then(|prev| self.ends.get(prev).copied())
            .unwrap_or(0);
        self.ends
            .get(idx)
            .and_then(|&end| self.entries.get(start..end))
            .unwrap_or_default()
    }
}

/// Transposes the live linear rows in two non-truncating `O(nnz)` sweeps.
pub(super) fn live_row_coefficients_by_column(
    ws: &working::Working,
    num_cols: usize,
) -> LiveColumns {
    let mut ends = vec![0_usize; num_cols];
    for_each_live_entry(ws, num_cols, |col, _| {
        if let Some(count) = ends.get_mut(col) {
            *count = count.saturating_add(1);
        }
    });
    let mut total = 0_usize;
    for slot in &mut ends {
        let count = std::mem::replace(slot, total);
        total = total.saturating_add(count);
    }
    // Every start advances to its column's end as the entries fall into place.
    let mut entries = vec![(0_usize, 0_i64); total];
    for_each_live_entry(ws, num_cols, |col, entry| {
        if let Some(at) = ends.get_mut(col)
            && let Some(dst) = entries.get_mut(*at)
        {
            *dst = entry;
            *at = at.saturating_add(1);
        }
    });

    LiveColumns { ends, entries }
}

/// Visits every live row's `(column, (row, coefficient))`, once per column and row.
fn for_each_live_entry(
    ws: &working::Working,
    num_cols: usize,
    mut visit: impl FnMut(usize, (usize, i64)),
) {
    let mut last_row = vec![usize::MAX; num_cols];
    for (r_idx, row) in ws.form.rows.iter().enumerate() {
        if !row.live {
            continue;
        }
        for &(slot, coeff) in &row.terms {
            let col = slot as usize;
            if let Some(last) = last_row.get_mut(col)
                && *last != r_idx
            {
                *last = r_idx;
                visit(col, (r_idx, coeff));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use proptest::prelude::*;

    use milp_core::{clock, domain, problem};

    use crate::working;

    type Profile = (bool, i128, Vec<(usize, i64)>);

    fn workspace(cols: &[(bool, i64)], rows: &[Vec<(usize, i64)>]) -> working::Working {
        let mut b = problem::builder::Builder::new();
        let mut objective = Vec::new();
        let mut ids = Vec::new();
        for &(is_int, cost) in cols {
            let id = if is_int {
                b.add_integer(0, 3).expect("integer")
            } else {
                b.add_continuous(0, 3).expect("continuous")
            };
            ids.push(id);
            objective.push((id, cost));
        }
        for (r_idx, row) in rows.iter().enumerate() {
            let terms = row
                .iter()
                .filter_map(|&(c, a)| ids.get(c).map(|&id| (id, a)))
                .collect();
            let tag = problem::constraint::Tag::new(u32::try_from(r_idx).expect("row"));
            b.add_linear_domain(
                terms,
                domain::Range::AtMost(9),
                problem::constraint::Origin::Model(tag),
            )
            .expect("row");
        }
        b.objective(objective).expect("objective");
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        working::Working::from_problem(&b.build().expect("problem"), None, &mut clk)
            .expect("workspace")
    }

    proptest! {
        /// Groups match an ordered map keyed by the full profile, even when all fingerprints
        /// collide.
        #[test]
        fn groups_match_a_map_over_full_profiles(
            cols in prop::collection::vec((any::<bool>(), 0..2_i64), 1..24),
            rows in prop::collection::vec(
                prop::collection::btree_map(0..24_usize, 1..=2_i64, 1..24), 1..5),
            collide in any::<bool>(),
        ) {
            let rows: Vec<Vec<(usize, i64)>> = rows
                .iter()
                .map(|row| row.iter().map(|(&c, &a)| (c, a)).filter(|t| t.0 < cols.len()).collect())
                .filter(|row: &Vec<_>| !row.is_empty())
                .collect();
            let ws = workspace(&cols, &rows);
            let by_col = super::live_row_coefficients_by_column(&ws, cols.len());
            let mut expected: BTreeMap<Profile, Vec<u32>> = BTreeMap::new();
            let mut eligible = Vec::new();
            for (slot, &(is_int, cost)) in (0_u32..).zip(&cols) {
                let entries = by_col.column(slot as usize);
                let mark = if collide { 0 } else { super::fingerprint(is_int, entries) };
                eligible.push((mark, slot));
                expected
                    .entry((is_int, i128::from(cost), entries.to_vec()))
                    .or_default()
                    .push(slot);
            }
            let expected: Vec<Vec<u32>> =
                expected.into_values().filter(|group| group.len() >= 2).collect();
            prop_assert_eq!(super::parallel_groups(&ws, &by_col, eligible), expected);
        }
    }
}
