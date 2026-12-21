//! Metered DP helpers for GUB-partitioned knapsack cover lifting.

use std::collections::BTreeMap;

use milp_model::kernel::structure;

use crate::families::knapsack;

pub(super) struct GubLiftWindow {
    pub(super) rhs: i128,
    pub(super) cap_cur: i128,
    pub(super) dp_len: usize,
    pub(super) dp_len_i128: i128,
    pub(super) has_f1: bool,
}

pub(super) fn dp_scan_ops(len: usize) -> u64 {
    u64::try_from(len.div_ceil(8).max(1)).unwrap_or(u64::MAX)
}

pub(super) fn up_lift_group_items(
    dp: &[Option<i128>],
    window: &GubLiftWindow,
    items: &[(structure::BinaryLiteral, i128)],
    out: &mut Vec<(structure::BinaryLiteral, i128, i128)>,
) -> Option<bool> {
    let mut added = false;
    for &(lit, w) in items {
        let alpha = knapsack::lift::dp_up_lift(dp, window.rhs, window.cap_cur, w)?;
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

pub(super) fn rebuild_dp_without_group(
    dp_len: usize,
    exclude_g_idx: usize,
    lifted_map: &BTreeMap<usize, Vec<(structure::BinaryLiteral, i128, i128)>>,
    f1_lifted: &[(structure::BinaryLiteral, i128, i128)],
    work: &mut u64,
) -> Vec<Option<i128>> {
    let mut dp_without_g: Vec<Option<i128>> = vec![None; dp_len];
    if let Some(zero) = dp_without_g.first_mut() {
        *zero = Some(0);
    }
    for (&h_idx, entries) in lifted_map {
        if h_idx != exclude_g_idx {
            gub_dp_insert(&mut dp_without_g, entries, work);
        }
    }
    for &(_, beta, weight) in f1_lifted {
        if let Ok(step) = usize::try_from(beta) {
            knapsack::lift::dp_insert(&mut dp_without_g, step, weight);
            *work = work.saturating_add(dp_scan_ops(dp_len));
        }
    }

    dp_without_g
}

pub(super) fn gub_dp_insert(
    dp: &mut [Option<i128>],
    group_entries: &[(structure::BinaryLiteral, i128, i128)],
    work: &mut u64,
) {
    let mut next = dp.to_vec();
    let mut changed = false;
    for &(_, alpha, weight) in group_entries {
        let Ok(step) = usize::try_from(alpha) else {
            continue;
        };
        if step == 0 || step >= dp.len() {
            continue;
        }
        *work = work.saturating_add(dp_scan_ops(dp.len() - step));
        for k in step..dp.len() {
            if let Some(prev) = dp.get(k - step).copied().flatten()
                && let Some(cand_w) = prev.checked_add(weight)
                && let Some(slot) = next.get_mut(k)
                && slot.is_none_or(|old| cand_w < old)
            {
                *slot = Some(cand_w);
                changed = true;
            }
        }
    }
    if changed {
        dp.copy_from_slice(&next);
    }
}
