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

/// Merges non-negative parallel columns `[0, u_i]` sharing identical scaled supports, objective
/// costs, and compatible tie-breaking entries, aggregating partner bounds into a single survivor
/// column with exact tie-order tracking.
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
        let tie_entries = Self::collect_tie_map(working, problem);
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
            if !Self::eligible_column(working, &tie_entries, col_slot, col_idx) {
                continue;
            }
            let sig = Self::column_signature(working, &tie_entries, col_slot, col_idx);
            buckets.entry(sig).or_default().push(col_slot);
        }

        let placed = Self::placed(working, &tie_entries);
        let mut classes: Vec<Vec<u32>> = Vec::new();
        for (_, group) in buckets {
            if group.len() < 2 {
                continue;
            }
            let mut remaining = group;
            let mut pair_scans = 0_usize;
            while let Some(seed) = remaining.first().copied() {
                if pair_scans >= 4_096 {
                    break;
                }
                let mut matched = vec![seed];
                let mut next_rem = Vec::new();
                for &col_slot in remaining.iter().skip(1) {
                    if scheduler::PresolveScheduler::flag_cancelled(cancel)
                        || !scheduler.record_work(1).is_running()
                    {
                        return Ok(false);
                    }
                    pair_scans = pair_scans.saturating_add(1);
                    if Self::columns_match(working, &tie_entries, seed, col_slot) {
                        matched.push(col_slot);
                    } else {
                        next_rem.push(col_slot);
                    }
                }
                if matched.len() >= 2 {
                    classes.push(matched);
                }
                remaining = next_rem;
            }
        }

        let mut runs_to_merge: Vec<Vec<u32>> = Vec::new();
        for class in classes {
            runs_to_merge.extend(Self::partition_runs(&tie_entries, &class, &placed));
        }
        runs_to_merge.sort();

        for run_cols in runs_to_merge {
            if scheduler::PresolveScheduler::flag_cancelled(cancel)
                || !scheduler.record_work(1).is_running()
            {
                return Ok(false);
            }
            let Some((&head_slot, partners)) = run_cols.split_first() else {
                continue;
            };
            let Ok(head_idx) = usize::try_from(head_slot) else {
                continue;
            };
            if !Self::eligible_column(working, &tie_entries, head_slot, head_idx) {
                continue;
            }
            for &col_slot in partners {
                let Ok(col_idx) = usize::try_from(col_slot) else {
                    continue;
                };
                if !Self::eligible_column(working, &tie_entries, col_slot, col_idx) {
                    continue;
                }
                if !Self::columns_match(working, &tie_entries, head_slot, col_slot) {
                    continue;
                }
                if Self::commit_pair(working, &tie_entries, col_slot, head_slot) {
                    scheduler.record_yield(scheduler::ReductionYield::Fix, 1);
                }
            }
        }

        Ok(true)
    }

    fn collect_tie_map(
        working: &working::Working,
        problem: &problem::MipProblem,
    ) -> Vec<Vec<(u32, i64)>> {
        let mut map = vec![Vec::new(); working.columns.boxes.len()];
        for entry in problem.tie().entries() {
            if let Some(bucket) = map.get_mut(entry.column().slot()) {
                bucket.push((entry.coordinate().get(), entry.scale()));
            }
        }

        map
    }

    fn single_tie(tie_entries: &[Vec<(u32, i64)>], col_idx: usize) -> Option<(u32, i64)> {
        match tie_entries.get(col_idx)?.as_slice() {
            &[pair] => Some(pair),
            _ => None,
        }
    }

    fn eligible_column(
        working: &working::Working,
        tie_entries: &[Vec<(u32, i64)>],
        col_slot: u32,
        col_idx: usize,
    ) -> bool {
        if working.is_eliminated(col_slot) {
            return false;
        }
        let guard = working.guards.protected.column(col_idx);
        if !matches!(guard, protected::Guard::Open | protected::Guard::Ranked) {
            return false;
        }
        let ties_len = tie_entries.get(col_idx).map_or(usize::MAX, Vec::len);
        if ties_len > 1 {
            return false;
        }
        if guard == protected::Guard::Ranked && ties_len != 1 {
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

    fn column_signature(
        working: &working::Working,
        tie_entries: &[Vec<(u32, i64)>],
        col_slot: u32,
        col_idx: usize,
    ) -> u64 {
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
        if let Some((_, scale)) = Self::single_tie(tie_entries, col_idx) {
            let tie_tag = u32::MAX
                .saturating_sub(2)
                .saturating_sub(u32::try_from(working.matrix.objectives.len()).unwrap_or(0));
            key.push((tie_tag, i128::from(scale)));
        }

        canonical::Canonical::hash_key(&key)
    }

    fn columns_match(
        working: &working::Working,
        tie_entries: &[Vec<(u32, i64)>],
        head_slot: u32,
        col_slot: u32,
    ) -> bool {
        let (Some(h_idx), Some(c_idx)) = (
            usize::try_from(head_slot).ok(),
            usize::try_from(col_slot).ok(),
        ) else {
            return false;
        };
        if working.columns.kinds.get(h_idx) != working.columns.kinds.get(c_idx) {
            return false;
        }
        let h_tie = tie_entries.get(h_idx).map(Vec::as_slice).unwrap_or(&[]);
        let c_tie = tie_entries.get(c_idx).map(Vec::as_slice).unwrap_or(&[]);
        if h_tie.len() != c_tie.len() {
            return false;
        }
        if let ([(_, h_scale)], [(_, c_scale)]) = (h_tie, c_tie)
            && h_scale != c_scale
        {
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

    fn placed(
        working: &working::Working,
        tie_entries: &[Vec<(u32, i64)>],
    ) -> BTreeMap<u32, (u32, bool)> {
        let mut placed: BTreeMap<u32, (u32, bool)> = BTreeMap::new();
        for (col_idx, (&bounds, &open)) in working
            .columns
            .boxes
            .iter()
            .zip(&working.columns.opens)
            .enumerate()
        {
            let zero = open.both_bounded() && bounds.lower() == 0 && bounds.upper() == 0;
            let is_open = !open.both_bounded() || bounds.lower() < bounds.upper();
            if let Some(ties) = tie_entries.get(col_idx) {
                for &(coordinate, _) in ties {
                    let entry = placed.entry(coordinate).or_insert((0, false));
                    entry.0 = entry.0.saturating_add(u32::from(!zero));
                    entry.1 |= is_open;
                }
            }
        }

        placed
    }

    fn partition_runs(
        tie_entries: &[Vec<(u32, i64)>],
        columns: &[u32],
        placed: &BTreeMap<u32, (u32, bool)>,
    ) -> Vec<Vec<u32>> {
        let mut at: Vec<(u32, i64, u32)> = columns
            .iter()
            .filter_map(|&slot| {
                let idx = usize::try_from(slot).ok()?;
                let (coordinate, scale) = Self::single_tie(tie_entries, idx)?;
                Some((coordinate, scale, slot))
            })
            .collect();
        if at.is_empty() {
            return vec![columns.to_vec()];
        }
        at.sort_unstable();
        let shared: Vec<Vec<u32>> = at
            .chunk_by(|one, other| one.0 == other.0)
            .filter(|group| group.len() > 1)
            .map(|group| group.iter().map(|&(_, _, slot)| slot).collect())
            .collect();
        let opened: Vec<u32> = placed
            .iter()
            .filter(|&(_, &(_, is_open))| is_open)
            .map(|(&coordinate, _)| coordinate)
            .collect();
        let lone: Vec<(usize, u32)> = at
            .chunk_by(|one, other| one.0 == other.0)
            .filter_map(|group| match group {
                &[(coordinate, scale, slot)] => {
                    let alone = placed
                        .get(&coordinate)
                        .is_some_and(|&(named, _)| named == 1);
                    let position = opened.binary_search(&coordinate).ok()?;
                    (alone && scale > 0).then_some((position, slot))
                }
                _ => None,
            })
            .collect();
        let across = lone
            .chunk_by(|left, right| left.0.saturating_add(1) == right.0)
            .filter(|run| run.len() > 1)
            .map(|run| run.iter().map(|&(_, slot)| slot).collect());

        shared.into_iter().chain(across).collect()
    }

    fn commit_pair(
        working: &mut working::Working,
        tie_entries: &[Vec<(u32, i64)>],
        col_slot: u32,
        head_slot: u32,
    ) -> bool {
        let (Some(h_idx), Some(c_idx)) = (
            usize::try_from(head_slot).ok(),
            usize::try_from(col_slot).ok(),
        ) else {
            return false;
        };
        let head_tie = Self::single_tie(tie_entries, h_idx);
        let col_tie = Self::single_tie(tie_entries, c_idx);
        if working.guards.protected.column(c_idx) == protected::Guard::Ranked && col_tie.is_none() {
            return false;
        }
        if working.guards.protected.column(h_idx) == protected::Guard::Ranked && head_tie.is_none()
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
        let head_id = column::Id::new(head_slot);
        let col_id = column::Id::new(col_slot);

        // If `col_slot` was itself a prior run head, absorb its entire run into `head_slot`.
        let prior_members = working
            .journal
            .runs
            .iter()
            .position(|(h, _)| *h == col_slot)
            .map(|pos| working.journal.runs.remove(pos).1);

        let added_members: Vec<(column::Id, i64, Option<(u32, i64)>)> = match prior_members {
            Some(members) => {
                for &(member_id, member_upper, _) in &members {
                    if let Some(slot) = working.journal.merged_into.get_mut(member_id.slot()) {
                        *slot = Some((head_slot, member_upper));
                    }
                }
                members
            }
            None => {
                if let Some(slot) = working.journal.merged_into.get_mut(c_idx) {
                    *slot = Some((head_slot, col_upper));
                }
                vec![(col_id, col_upper, col_tie)]
            }
        };

        if let Some((_, members)) = working
            .journal
            .runs
            .iter_mut()
            .find(|(h, _)| *h == head_slot)
        {
            members.extend(added_members);
            members.sort_by_key(|&(id, _, tie)| (tie.map(|(coord, _)| coord), id));
        } else {
            let mut members = Vec::with_capacity(1 + added_members.len());
            members.push((head_id, b_h.upper(), head_tie));
            members.extend(added_members);
            members.sort_by_key(|&(id, _, tie)| (tie.map(|(coord, _)| coord), id));
            working.journal.runs.push((head_slot, members));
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
