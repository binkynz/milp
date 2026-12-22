//! Metered DP helpers and reusable scratch buffers for GUB-partitioned knapsack cover lifting.

use milp_core::util;
use milp_model::kernel::structure;

use crate::families::knapsack;

pub(super) struct GubLiftWindow {
    pub(super) rhs: i128,
    pub(super) cap_cur: i128,
    pub(super) dp_len: usize,
    pub(super) dp_len_i128: i128,
    pub(super) has_f1: bool,
}

#[derive(Default)]
pub(super) struct DpScratch {
    pub(super) dp: Vec<Option<i128>>,
    pub(super) alt: Vec<Option<i128>>,
    pub(super) next: Vec<Option<i128>>,
}

impl DpScratch {
    pub(super) fn reset_main(&mut self, dp_len: usize) {
        reset_dp_table(&mut self.dp, dp_len);
    }
}

fn reset_dp_table(table: &mut Vec<Option<i128>>, dp_len: usize) {
    table.clear();
    table.resize(dp_len, None);
    if let Some(zero) = table.first_mut() {
        *zero = Some(0);
    }
}

pub(super) fn dp_scan_ops(len: usize) -> u64 {
    util::sat_u64(len.div_ceil(8).max(1))
}

pub(super) fn up_lift_group_items(
    dp: &[Option<i128>],
    window: &GubLiftWindow,
    items: &[(structure::BinaryLiteral, i128)],
    out: &mut Vec<(structure::BinaryLiteral, i128, i128)>,
) -> Option<bool> {
    let rhs_usize = usize::try_from(window.rhs).ok()?;
    let dp_prefix = dp.get(..=rhs_usize)?;
    let mut added = false;
    for &(lit, w) in items {
        let alpha = dp_up_lift_prefix(dp_prefix, window.rhs, window.cap_cur, w)?;
        if window.has_f1 && alpha >= window.dp_len_i128 {
            return None;
        }
        if alpha > 0 {
            out.push((lit, alpha, w));
            added = true;
        }
    }

    Some(added)
}

#[inline]
fn dp_up_lift_prefix(
    dp_prefix: &[Option<i128>],
    rhs: i128,
    cap_cur: i128,
    weight: i128,
) -> Option<i128> {
    if weight > cap_cur {
        return rhs.checked_add(1);
    }
    let rem = cap_cur.checked_sub(weight)?;
    let k_max = dp_prefix
        .iter()
        .rposition(|opt| opt.is_some_and(|dw| dw <= rem))?;
    let k_i128 = i128::try_from(k_max).ok()?;

    rhs.checked_sub(k_i128)
}

pub(super) fn rebuild_dp_without_group_into(
    dp_len: usize,
    exclude_g_idx: usize,
    lifted_by_group: &[Vec<(structure::BinaryLiteral, i128, i128)>],
    f1_lifted: &[(structure::BinaryLiteral, i128, i128)],
    out: &mut Vec<Option<i128>>,
    next_scratch: &mut Vec<Option<i128>>,
    work: &mut u64,
) {
    reset_dp_table(out, dp_len);
    for (h_idx, entries) in lifted_by_group.iter().enumerate() {
        if h_idx != exclude_g_idx && !entries.is_empty() {
            gub_dp_insert_with_scratch(out, entries, next_scratch, work);
        }
    }
    for &(_, beta, weight) in f1_lifted {
        if let Ok(step) = usize::try_from(beta) {
            knapsack::lift::dp_insert(out, step, weight);
            *work = work.saturating_add(dp_scan_ops(dp_len));
        }
    }
}

pub(super) fn gub_dp_insert_with_scratch(
    dp: &mut [Option<i128>],
    group_entries: &[(structure::BinaryLiteral, i128, i128)],
    next: &mut Vec<Option<i128>>,
    work: &mut u64,
) {
    let dp_len = dp.len();
    if let &[(_, alpha, weight)] = group_entries {
        let Ok(step) = usize::try_from(alpha) else {
            return;
        };
        if step == 0 || step >= dp_len {
            return;
        }
        *work = work.saturating_add(dp_scan_ops(dp_len - step));
        knapsack::lift::dp_insert(dp, step, weight);
        return;
    }

    next.clear();
    next.extend_from_slice(dp);
    let mut changed = false;
    for &(_, alpha, weight) in group_entries {
        let Ok(step) = usize::try_from(alpha) else {
            continue;
        };
        if step == 0 || step >= dp_len {
            continue;
        }
        *work = work.saturating_add(dp_scan_ops(dp_len - step));
        let Some((_, next_tail)) = next.split_at_mut_checked(step) else {
            continue;
        };
        for (&prev_opt, slot) in dp.iter().zip(next_tail.iter_mut()) {
            if let Some(prev) = prev_opt
                && let Some(cand_w) = prev.checked_add(weight)
                && slot.is_none_or(|old| cand_w < old)
            {
                *slot = Some(cand_w);
                changed = true;
            }
        }
    }
    if changed {
        dp.copy_from_slice(next);
    }
}
