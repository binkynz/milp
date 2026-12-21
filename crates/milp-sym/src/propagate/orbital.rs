//! Dynamic orbital fixing and setwise stabilizer tracking along a branch path.

use std::collections::BTreeSet;

use milp_core::clock;

use super::{BranchDecision, FixingOrigin, SymmetryFixing, fix_bound};
use crate::factors;

/// Applies dynamic orbital fixing along `branch_path` using the CSR stabilizer index.
#[must_use]
pub fn propagate_orbital_group(
    group: &factors::OrbitalGroup,
    bounds: &mut [(i64, i64)],
    branch_path: &[BranchDecision],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    propagate_orbital_group_masked(group, None, bounds, branch_path, fixings, clock)
}

pub(super) fn propagate_orbital_group_masked(
    group: &factors::OrbitalGroup,
    excluded_gens: Option<&[bool]>,
    bounds: &mut [(i64, i64)],
    branch_path: &[BranchDecision],
    fixings: &mut Vec<SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    if branch_path.is_empty() || group.generators.is_empty() {
        return true;
    }

    let num_gens = group.generators.len();
    let mut gen_active = vec![true; num_gens];
    if let Some(excl) = excluded_gens {
        for (gid, active) in gen_active.iter_mut().enumerate() {
            if excl.get(gid).copied().unwrap_or(false) {
                *active = false;
            }
        }
    }

    let branch_cols: BTreeSet<u32> = branch_path.iter().map(|step| step.column).collect();
    let mut init_scan_ops = 0_u64;
    for (gid, active) in gen_active.iter_mut().enumerate() {
        if !*active {
            continue;
        }
        let Some(moved) = group.moved_cols_for_gen(gid) else {
            continue;
        };
        init_scan_ops =
            init_scan_ops.saturating_add(u64::try_from(moved.len()).unwrap_or(u64::MAX));
        let bounds_ok = moved.iter().all(|&(src, dst)| {
            if branch_cols.contains(&src) || branch_cols.contains(&dst) {
                return true;
            }
            let (Some(b_src), Some(b_dst)) = (bounds.get(src as usize), bounds.get(dst as usize))
            else {
                return false;
            };
            b_src == b_dst
        });
        if !bounds_ok {
            *active = false;
        }
    }
    if init_scan_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, init_scan_ops);
    }

    let mut stabilized_set: Vec<Option<i64>> = vec![None; bounds.len()];
    let mut visited_cols = vec![false; bounds.len()];
    let mut queue = Vec::new();
    let mut newly_stabilized = Vec::new();
    let mut changed = false;

    for step in branch_path {
        newly_stabilized.clear();
        if step.sibling_explored {
            let target_val = step.branched_val;
            if let Some(&(lo, hi)) = bounds.get(step.column as usize) {
                if lo > hi {
                    return false;
                }
                if !fix_bound(
                    step.column,
                    target_val,
                    target_val,
                    FixingOrigin::DynamicOrbital,
                    bounds,
                    fixings,
                    &mut changed,
                ) {
                    return false;
                }
            }

            let mut scratch = OrbitFixScratch {
                gen_active: &gen_active,
                visited_cols: &mut visited_cols,
                queue: &mut queue,
                bounds,
                fixings,
                changed: &mut changed,
            };
            if !stabilize_and_fix_orbit(group, step.column, target_val, &mut scratch, clock) {
                return false;
            }
            for &member in &queue {
                let m_idx = member as usize;
                if !group.binary_cols.get(m_idx).copied().unwrap_or(false) {
                    continue;
                }
                if let Some(slot) = stabilized_set.get_mut(m_idx) {
                    if let Some(prev) = *slot
                        && prev != target_val
                    {
                        return false;
                    }
                    if slot.is_none() {
                        *slot = Some(target_val);
                        newly_stabilized.push(member);
                    }
                }
            }
        }

        // Update stabilizer generators for subsequent deeper decisions `t' > t`:
        // generator `g` remains in the setwise stabilizer of stabilized assignments iff
        // for every moved pair `(c, img)`, any stabilized column `c` only maps into a column
        // fixed to the same stabilized value (and non-branch-path columns preserve bounds).
        if let Some(slot) = stabilized_set.get_mut(step.column as usize) {
            if let Some(prev) = *slot
                && prev != step.branched_val
            {
                return false;
            }
            if slot.is_none() {
                *slot = Some(step.branched_val);
                newly_stabilized.push(step.column);
            }
        }

        let mask_ctx = StabilizerMaskCtx {
            group,
            stabilized_set: &stabilized_set,
            branch_cols: &branch_cols,
            bounds,
        };
        for &stab_col in &newly_stabilized {
            update_stabilizer_mask(&mask_ctx, stab_col, &mut gen_active, clock);
        }
    }

    true
}

struct OrbitFixScratch<'a> {
    gen_active: &'a [bool],
    visited_cols: &'a mut [bool],
    queue: &'a mut Vec<u32>,
    bounds: &'a mut [(i64, i64)],
    fixings: &'a mut Vec<SymmetryFixing>,
    changed: &'a mut bool,
}

fn stabilize_and_fix_orbit(
    group: &factors::OrbitalGroup,
    seed: u32,
    target_val: i64,
    scratch: &mut OrbitFixScratch<'_>,
    clock: &mut clock::DetClock,
) -> bool {
    scratch.queue.clear();
    let seed_idx = seed as usize;
    if seed_idx >= scratch.visited_cols.len() {
        return true;
    }
    for flag in scratch.visited_cols.iter_mut() {
        *flag = false;
    }
    if let Some(flag) = scratch.visited_cols.get_mut(seed_idx) {
        *flag = true;
    }
    scratch.queue.push(seed);

    let mut head = 0_usize;
    while let Some(&col) = scratch.queue.get(head) {
        head = head.saturating_add(1);
        let c_idx = col as usize;
        let Some(gen_slice) = group.gen_indices_for_col(c_idx) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(gen_slice.len()).unwrap_or(u64::MAX),
        );
        for &gid in gen_slice {
            if !scratch.gen_active.get(gid).copied().unwrap_or(false) {
                continue;
            }
            let Some(perm) = group.generators.get(gid) else {
                continue;
            };
            let img = perm.image_of(col);
            let img_idx = img as usize;
            if img_idx < scratch.visited_cols.len()
                && !scratch.visited_cols.get(img_idx).copied().unwrap_or(true)
            {
                if let Some(flag) = scratch.visited_cols.get_mut(img_idx) {
                    *flag = true;
                }
                scratch.queue.push(img);
            }
        }
    }

    for &member in scratch.queue.iter() {
        let m_idx = member as usize;
        if !group.binary_cols.get(m_idx).copied().unwrap_or(false) {
            continue;
        }
        if !fix_bound(
            member,
            target_val,
            target_val,
            FixingOrigin::DynamicOrbital,
            scratch.bounds,
            scratch.fixings,
            scratch.changed,
        ) {
            return false;
        }
    }

    true
}

struct StabilizerMaskCtx<'a> {
    group: &'a factors::OrbitalGroup,
    stabilized_set: &'a [Option<i64>],
    branch_cols: &'a BTreeSet<u32>,
    bounds: &'a [(i64, i64)],
}

fn update_stabilizer_mask(
    ctx: &StabilizerMaskCtx<'_>,
    col: u32,
    gen_active: &mut [bool],
    clock: &mut clock::DetClock,
) {
    let c_idx = col as usize;
    let Some(gen_slice) = ctx.group.gen_indices_for_col(c_idx) else {
        return;
    };
    clock.record(
        clock::CounterFamily::Propagation,
        u64::try_from(gen_slice.len()).unwrap_or(u64::MAX),
    );
    for &gid in gen_slice {
        if !gen_active.get(gid).copied().unwrap_or(false) {
            continue;
        }
        let Some(moved) = ctx.group.moved_cols_for_gen(gid) else {
            continue;
        };
        // Setwise stabilizer check over stabilized set and non-branch-path bounds: every
        // moved pair must map stabilized members to the same stabilized value and preserve
        // bounds on columns outside the branch path.
        let preserves = moved.iter().all(|&(src, dst)| {
            let val_src = ctx.stabilized_set.get(src as usize).copied().flatten();
            let val_dst = ctx.stabilized_set.get(dst as usize).copied().flatten();
            if val_src.is_some() || val_dst.is_some() {
                val_src == val_dst
            } else if !ctx.branch_cols.contains(&src) && !ctx.branch_cols.contains(&dst) {
                match (ctx.bounds.get(src as usize), ctx.bounds.get(dst as usize)) {
                    (Some(b_src), Some(b_dst)) => b_src == b_dst,
                    _ => false,
                }
            } else {
                true
            }
        });
        if !preserves && let Some(flag) = gen_active.get_mut(gid) {
            *flag = false;
        }
    }
}
