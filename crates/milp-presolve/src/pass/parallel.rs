use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

use milp_core::domain;
use milp_core::model::{column, problem, row};
use milp_core::space::acceptor;

use crate::outcome;
use crate::protected;
use crate::record;
use crate::scheduler;
use crate::settings;
use crate::working;
use crate::working::{canonical, objective, row as working_row};

/// Merges non-negative parallel columns `[0, u_i]` sharing identical scaled supports and objective
/// costs, aggregating partner bounds into a single survivor column with exact tie-order tracking.
pub(crate) struct Parallel;

impl Parallel {
    pub(crate) fn run(
        working: &mut working::Working,
        problem: &problem::MipProblem,
        mode: settings::ColumnStageMode,
        acceptance: acceptor::Acceptance,
        scheduler: &mut scheduler::PresolveScheduler<'_>,
        cancel: Option<&AtomicBool>,
    ) -> Result<bool, outcome::Contradiction> {
        if mode == settings::ColumnStageMode::Off || acceptance == acceptor::Acceptance::Refusing {
            return Ok(true);
        }
        let tie_entries = Self::collect_tie_map(problem);
        let mut buckets: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
        for col_idx in 0..working.columns.boxes.len() {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Ok(col_slot) = u32::try_from(col_idx) else {
                break;
            };
            if !Self::eligible_column(working, col_slot, col_idx) {
                continue;
            }
            let sig = Self::column_signature(working, col_slot, col_idx);
            buckets.entry(sig).or_default().push(col_slot);
        }

        for (_, group) in buckets {
            if group.len() < 2 {
                continue;
            }
            let mut heads: Vec<u32> = Vec::new();
            for col_slot in group {
                if scheduler::PresolveScheduler::flag_cancelled(cancel)
                    || !scheduler.record_work(1).is_running()
                {
                    return Ok(false);
                }
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if !Self::eligible_column(working, col_slot, col_idx) {
                    continue;
                }
                let mut merged = false;
                for &head_slot in &heads {
                    let Ok(head_idx) = usize::try_from(head_slot) else {
                        continue;
                    };
                    if !Self::eligible_column(working, head_slot, head_idx) {
                        continue;
                    }
                    if !Self::columns_match(working, head_slot, col_slot) {
                        continue;
                    }
                    if Self::commit_pair(working, &tie_entries, col_slot, head_slot) {
                        scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    heads.push(col_slot);
                }
            }
        }

        Ok(true)
    }

    fn collect_tie_map(problem: &problem::MipProblem) -> BTreeMap<u32, Option<(u32, i64)>> {
        let mut map: BTreeMap<u32, Option<(u32, i64)>> = BTreeMap::new();
        for entry in problem.tie().entries() {
            let slot = entry.column().get();
            match map.get(&slot) {
                None => {
                    map.insert(slot, Some((entry.coordinate().get(), entry.scale())));
                }
                Some(_) => {
                    // Multiple tie entries on the same column disable merging for safety.
                    map.insert(slot, None);
                }
            }
        }

        map
    }

    fn eligible_column(working: &working::Working, col_slot: u32, col_idx: usize) -> bool {
        if working.is_eliminated(col_slot) {
            return false;
        }
        let guard = working.guards.protected.column(col_idx);
        if !matches!(guard, protected::Guard::Open | protected::Guard::Ranked) {
            return false;
        }
        if objective::touches_pinned(&working.matrix.objectives, column::Id::new(col_slot)) {
            return false;
        }
        let (Some(&bounds), Some(&open)) = (
            working.columns.boxes.get(col_idx),
            working.columns.opens.get(col_idx),
        ) else {
            return false;
        };
        if !open.both_bounded() || bounds.lower() != 0 || bounds.upper() <= 0 {
            return false;
        }
        // Check column has at least one live row occurrence.
        working.live_column_degree(col_slot) >= 1
    }

    fn column_signature(working: &working::Working, col_slot: u32, col_idx: usize) -> u64 {
        let mut key: Vec<(u32, i128)> = working
            .matrix
            .by_column
            .get(col_idx)
            .map(|inc| {
                inc.iter()
                    .filter_map(|&(r, a)| {
                        (a != 0
                            && usize::try_from(r)
                                .ok()
                                .and_then(|ri| working.matrix.rows.get(ri))
                                .is_some_and(|row_ref| {
                                    row_ref.liveness() == working_row::Liveness::Live
                                }))
                        .then_some((r, i128::from(a)))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let kind_tag = match working.columns.kinds.get(col_idx).copied() {
            Some(column::Integrality::Integer) => 1_i128,
            _ => 2_i128,
        };
        key.push((u32::MAX, kind_tag));
        for (obj_idx, obj) in working.matrix.objectives.iter().enumerate() {
            let tag = u32::MAX
                .saturating_sub(1)
                .saturating_sub(u32::try_from(obj_idx).unwrap_or(0));
            key.push((tag, i128::from(obj.coeff(col_slot))));
        }

        canonical::Canonical::hash_key(&key)
    }

    fn columns_match(working: &working::Working, head_slot: u32, col_slot: u32) -> bool {
        let (Some(h_idx), Some(c_idx)) = (
            usize::try_from(head_slot).ok(),
            usize::try_from(col_slot).ok(),
        ) else {
            return false;
        };
        if working.columns.kinds.get(h_idx) != working.columns.kinds.get(c_idx) {
            return false;
        }
        for obj in &working.matrix.objectives {
            if obj.coeff(head_slot) != obj.coeff(col_slot) {
                return false;
            }
        }
        let Some((inc_h, inc_c)) = working
            .matrix
            .by_column
            .get(h_idx)
            .zip(working.matrix.by_column.get(c_idx))
        else {
            return false;
        };
        let live_terms = |inc: &[(u32, i64)]| -> Vec<(u32, i64)> {
            inc.iter()
                .filter(|&&(r, a)| {
                    a != 0
                        && usize::try_from(r)
                            .ok()
                            .and_then(|ri| working.matrix.rows.get(ri))
                            .is_some_and(|listed| listed.liveness() == working_row::Liveness::Live)
                })
                .copied()
                .collect()
        };
        let t_h = live_terms(inc_h);
        let t_c = live_terms(inc_c);

        t_h == t_c
    }

    fn commit_pair(
        working: &mut working::Working,
        tie_entries: &BTreeMap<u32, Option<(u32, i64)>>,
        col_slot: u32,
        head_slot: u32,
    ) -> bool {
        let (Some(h_idx), Some(c_idx)) = (
            usize::try_from(head_slot).ok(),
            usize::try_from(col_slot).ok(),
        ) else {
            return false;
        };
        if working.guards.protected.column(c_idx) == protected::Guard::Ranked
            && tie_entries.get(&col_slot).copied().flatten().is_none()
        {
            return false;
        }
        if working.guards.protected.column(h_idx) == protected::Guard::Ranked
            && tie_entries.get(&head_slot).copied().flatten().is_none()
        {
            return false;
        }
        let (Some(&b_h), Some(&b_c)) = (
            working.columns.boxes.get(h_idx),
            working.columns.boxes.get(c_idx),
        ) else {
            return false;
        };
        let col_upper = b_c.upper();
        let Some(new_head_upper) = b_h.upper().checked_add(col_upper) else {
            return false;
        };
        if !domain::Bounds::admits(i128::from(new_head_upper)) {
            return false;
        }
        let Ok(next_head_bounds) = domain::Bounds::new(b_h.lower(), new_head_upper) else {
            return false;
        };
        if let Some(slot) = working.columns.boxes.get_mut(h_idx) {
            *slot = next_head_bounds;
        }
        // Drop absorbed column `col_slot` from all rows and objectives, recording `Merged`.
        let affected_rows: Vec<u32> = working
            .matrix
            .by_column
            .get(c_idx)
            .map(|inc| inc.iter().map(|&(r, _)| r).collect())
            .unwrap_or_default();
        for row_slot in affected_rows {
            let Ok(r_idx) = usize::try_from(row_slot) else {
                continue;
            };
            let Some(listed) = working.matrix.rows.get(r_idx) else {
                continue;
            };
            if listed.liveness() != working_row::Liveness::Live {
                continue;
            }
            let terms: Vec<(u32, i64)> = listed
                .terms()
                .iter()
                .copied()
                .filter(|&(c, _)| c != col_slot)
                .collect();
            let lo = listed.lower();
            let hi = listed.upper();
            working.rewrite_row(row::Id::new(row_slot), terms, lo, hi);
        }
        for obj in &mut working.matrix.objectives {
            obj.remove_col(col_slot);
        }
        if let Some(slot) = working.journal.merged_into.get_mut(c_idx) {
            *slot = Some((head_slot, col_upper));
        }
        let head_tie = tie_entries.get(&head_slot).copied().flatten();
        let col_tie = tie_entries.get(&col_slot).copied().flatten();
        let head_id = column::Id::new(head_slot);
        let col_id = column::Id::new(col_slot);
        if let Some((_, members)) = working
            .journal
            .runs
            .iter_mut()
            .find(|(h, _)| *h == head_slot)
        {
            members.push((col_id, col_upper, col_tie));
        } else {
            working.journal.runs.push((
                head_slot,
                vec![
                    (head_id, b_h.upper(), head_tie),
                    (col_id, col_upper, col_tie),
                ],
            ));
        }
        working.journal.records.push(record::Record::Merged {
            column: col_id,
            into: head_id,
            upper: col_upper,
        });
        working.mark_column_dirty(head_slot);

        true
    }
}
