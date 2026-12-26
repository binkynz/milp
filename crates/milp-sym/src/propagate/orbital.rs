//! Dynamic orbital fixing and setwise stabilizer tracking along a branch path.

use milp_core::clock;

use crate::factors;

/// Applies dynamic orbital fixing along `branch_path` using the CSR stabilizer index.
#[must_use]
pub fn propagate_orbital_group(
    group: &factors::OrbitalGroup,
    bounds: &mut [(i64, i64)],
    branch_path: &[super::BranchDecision],
    fixings: &mut Vec<super::SymmetryFixing>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut scratch = super::OrbitalScratch::default();
    propagate_orbital_group_masked_with_scratch(
        group,
        None,
        bounds,
        branch_path,
        fixings,
        &mut scratch,
        clock,
    )
}

pub(super) fn propagate_orbital_group_masked_with_scratch(
    group: &factors::OrbitalGroup,
    excluded_gens: Option<&[bool]>,
    bounds: &mut [(i64, i64)],
    branch_path: &[super::BranchDecision],
    fixings: &mut Vec<super::SymmetryFixing>,
    scratch: &mut super::OrbitalScratch,
    clock: &mut clock::DetClock,
) -> bool {
    if branch_path.is_empty() || group.generators.is_empty() {
        return true;
    }

    let num_cols = bounds.len();
    prepare_orbital_scratch(
        group.generators.len(),
        excluded_gens,
        num_cols,
        branch_path.len(),
        scratch,
    );

    let (Some(branch_val_dense), Some(stabilized_set), Some(visited_stamp)) = (
        scratch.branch_val_dense.get_mut(..num_cols),
        scratch.stabilized_set.get_mut(..num_cols),
        scratch.visited_stamp.get_mut(..num_cols),
    ) else {
        return true;
    };

    init_branch_vals_and_active_gens(
        group,
        bounds,
        branch_path,
        branch_val_dense,
        &mut scratch.branch_val_dirty,
        &mut scratch.gen_active,
        clock,
    );

    let mut changed = false;

    for step in branch_path {
        scratch.newly_stabilized.clear();
        let step_is_binary = group
            .binary_cols
            .get(step.column.slot())
            .copied()
            .unwrap_or(false);
        if step.sibling_explored && step_is_binary {
            let mut step_ctx = ExploredStepCtx {
                gen_active: &scratch.gen_active,
                visited_stamp,
                visit_stamp: &mut scratch.visit_stamp,
                queue: &mut scratch.queue,
                stabilized_set,
                stabilized_dirty: &mut scratch.stabilized_dirty,
                newly_stabilized: &mut scratch.newly_stabilized,
                bounds,
                fixings,
                changed: &mut changed,
            };
            if !propagate_explored_branch_step(
                group,
                step.column,
                step.branched_val,
                &mut step_ctx,
                clock,
            ) {
                return false;
            }
        }

        // Update stabilizer generators for subsequent deeper decisions `t' > t`:
        // generator `g` remains in the setwise stabilizer of stabilized assignments iff
        // for every moved pair `(c, img)`, any stabilized column `c` only maps into a column
        // fixed to the same stabilized value (and non-branch-path columns preserve bounds).
        // Out-of-range branch columns are ignored safely rather than indexing past `bounds`
        // or `stabilized_set`.
        if !record_stabilized_member(
            step.column.get(),
            step.branched_val,
            stabilized_set,
            &mut scratch.stabilized_dirty,
            &mut scratch.newly_stabilized,
        ) {
            return false;
        }

        let mask_ctx = StabilizerMaskCtx {
            group,
            stabilized_set,
            branch_val_dense,
            bounds,
        };
        for &stab_col in &scratch.newly_stabilized {
            update_stabilizer_mask(&mask_ctx, stab_col, &mut scratch.gen_active, clock);
        }
    }

    true
}

struct ExploredStepCtx<'a> {
    gen_active: &'a [bool],
    visited_stamp: &'a mut [u32],
    visit_stamp: &'a mut u32,
    queue: &'a mut Vec<u32>,
    stabilized_set: &'a mut [Option<i64>],
    stabilized_dirty: &'a mut Vec<u32>,
    newly_stabilized: &'a mut Vec<u32>,
    bounds: &'a mut [(i64, i64)],
    fixings: &'a mut Vec<super::SymmetryFixing>,
    changed: &'a mut bool,
}

fn propagate_explored_branch_step(
    group: &factors::OrbitalGroup,
    column: milp_core::problem::column::Id,
    target_val: i64,
    ctx: &mut ExploredStepCtx<'_>,
    clock: &mut clock::DetClock,
) -> bool {
    if let Some(&(lo, hi)) = ctx.bounds.get(column.slot()) {
        if lo > hi {
            return false;
        }
        if !super::fix_bound(
            column.get(),
            target_val,
            target_val,
            super::FixingOrigin::DynamicOrbital,
            ctx.bounds,
            ctx.fixings,
            ctx.changed,
        ) {
            return false;
        }
    }

    let mut fix_ctx = OrbitFixCtx {
        gen_active: ctx.gen_active,
        visited_stamp: ctx.visited_stamp,
        visit_stamp: ctx.visit_stamp,
        queue: ctx.queue,
        bounds: ctx.bounds,
        fixings: ctx.fixings,
        changed: ctx.changed,
    };
    if !stabilize_and_fix_orbit(group, column.get(), target_val, &mut fix_ctx, clock) {
        return false;
    }
    for &member in ctx.queue.iter() {
        if !group
            .binary_cols
            .get(member as usize)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        if !record_stabilized_member(
            member,
            target_val,
            ctx.stabilized_set,
            ctx.stabilized_dirty,
            ctx.newly_stabilized,
        ) {
            return false;
        }
    }
    true
}

fn prepare_orbital_scratch(
    num_gens: usize,
    excluded_gens: Option<&[bool]>,
    num_cols: usize,
    branch_len: usize,
    scratch: &mut super::OrbitalScratch,
) {
    scratch.gen_active.clear();
    scratch.gen_active.resize(num_gens, true);
    if let Some(excl) = excluded_gens {
        for (active, &is_excl) in scratch.gen_active.iter_mut().zip(excl.iter()) {
            if is_excl {
                *active = false;
            }
        }
    }

    for col in scratch.branch_val_dirty.drain(..) {
        if let Some(slot) = scratch.branch_val_dense.get_mut(col as usize) {
            *slot = -1;
        }
    }
    if scratch.branch_val_dense.len() < num_cols {
        scratch.branch_val_dense.resize(num_cols, -1);
    }
    for col in scratch.stabilized_dirty.drain(..) {
        if let Some(slot) = scratch.stabilized_set.get_mut(col as usize) {
            *slot = None;
        }
    }
    if scratch.stabilized_set.len() < num_cols {
        scratch.stabilized_set.resize(num_cols, None);
    }
    if scratch.visited_stamp.len() < num_cols {
        scratch.visited_stamp.resize(num_cols, 0);
    }
    let path_steps = u32::try_from(branch_len).unwrap_or(u32::MAX);
    if scratch.visit_stamp.checked_add(path_steps).is_none() {
        scratch.visited_stamp.fill(0);
        scratch.visit_stamp = 0;
    }
}

fn init_branch_vals_and_active_gens(
    group: &factors::OrbitalGroup,
    bounds: &[(i64, i64)],
    branch_path: &[super::BranchDecision],
    branch_val_dense: &mut [i8],
    branch_val_dirty: &mut Vec<u32>,
    gen_active: &mut [bool],
    clock: &mut clock::DetClock,
) {
    for step in branch_path {
        let c_idx = step.column.slot();
        if group.binary_cols.get(c_idx).copied().unwrap_or(false)
            && (step.branched_val == 0 || step.branched_val == 1)
            && let Some(slot) = branch_val_dense.get_mut(c_idx)
            && *slot < 0
        {
            *slot = if step.branched_val == 0 { 0 } else { 1 };
            branch_val_dirty.push(step.column.get());
        }
    }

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
            match (
                pre_branch_bound(group, branch_val_dense, bounds, src),
                pre_branch_bound(group, branch_val_dense, bounds, dst),
            ) {
                (Some(b_src), Some(b_dst)) => b_src == b_dst,
                _ => false,
            }
        });
        if !bounds_ok {
            *active = false;
        }
    }
    if init_scan_ops > 0 {
        clock.record(clock::CounterFamily::Propagation, init_scan_ops);
    }
}

fn record_stabilized_member(
    col: u32,
    val: i64,
    stabilized_set: &mut [Option<i64>],
    stabilized_dirty: &mut Vec<u32>,
    newly_stabilized: &mut Vec<u32>,
) -> bool {
    if let Some(slot) = stabilized_set.get_mut(col as usize) {
        if let Some(prev) = *slot
            && prev != val
        {
            return false;
        }
        if slot.is_none() {
            *slot = Some(val);
            stabilized_dirty.push(col);
            newly_stabilized.push(col);
        }
    }
    true
}

struct OrbitFixCtx<'a> {
    gen_active: &'a [bool],
    visited_stamp: &'a mut [u32],
    visit_stamp: &'a mut u32,
    queue: &'a mut Vec<u32>,
    bounds: &'a mut [(i64, i64)],
    fixings: &'a mut Vec<super::SymmetryFixing>,
    changed: &'a mut bool,
}

fn stabilize_and_fix_orbit(
    group: &factors::OrbitalGroup,
    seed: u32,
    target_val: i64,
    ctx: &mut OrbitFixCtx<'_>,
    clock: &mut clock::DetClock,
) -> bool {
    ctx.queue.clear();
    let seed_idx = seed as usize;
    if seed_idx >= ctx.visited_stamp.len() {
        return true;
    }
    *ctx.visit_stamp = ctx.visit_stamp.wrapping_add(1);
    if *ctx.visit_stamp == 0 {
        ctx.visited_stamp.fill(0);
        *ctx.visit_stamp = 1;
    }
    let stamp = *ctx.visit_stamp;
    if let Some(slot) = ctx.visited_stamp.get_mut(seed_idx) {
        *slot = stamp;
    }
    ctx.queue.push(seed);

    let mut head = 0_usize;
    while let Some(&col) = ctx.queue.get(head) {
        head = head.saturating_add(1);
        let c_idx = col as usize;
        let Some((gen_slice, img_slice)) = group.gen_edges_for_col(c_idx) else {
            continue;
        };
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(gen_slice.len()).unwrap_or(u64::MAX),
        );
        for (&gid, &img) in gen_slice.iter().zip(img_slice.iter()) {
            if !ctx.gen_active.get(gid).copied().unwrap_or(false) {
                continue;
            }
            if let Some(slot) = ctx.visited_stamp.get_mut(img as usize)
                && *slot != stamp
            {
                *slot = stamp;
                ctx.queue.push(img);
            }
        }
    }

    ctx.fixings.reserve(ctx.queue.len());
    for &member in ctx.queue.iter() {
        let m_idx = member as usize;
        if !group.binary_cols.get(m_idx).copied().unwrap_or(false) {
            continue;
        }
        if !super::fix_bound(
            member,
            target_val,
            target_val,
            super::FixingOrigin::DynamicOrbital,
            ctx.bounds,
            ctx.fixings,
            ctx.changed,
        ) {
            return false;
        }
    }

    true
}

fn pre_branch_bound(
    group: &factors::OrbitalGroup,
    branch_val_dense: &[i8],
    bounds: &[(i64, i64)],
    col: u32,
) -> Option<(i64, i64)> {
    let cur = *bounds.get(col as usize)?;
    if cur.0 != cur.1 || (cur.0 != 0 && cur.0 != 1) {
        return Some(cur);
    }
    let c_idx = col as usize;
    if group.binary_cols.get(c_idx).copied().unwrap_or(false)
        && let Some(&bv) = branch_val_dense.get(c_idx)
        && i64::from(bv) == cur.0
    {
        return Some((0, 1));
    }

    Some(cur)
}

struct StabilizerMaskCtx<'a> {
    group: &'a factors::OrbitalGroup,
    stabilized_set: &'a [Option<i64>],
    branch_val_dense: &'a [i8],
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
        // Setwise stabilizer check over stabilized set and pre-branch bounds: every
        // moved pair must map stabilized members to the same stabilized value and preserve
        // pre-branch bounds (future binary branch columns only match `(0, 1)`).
        let preserves = moved.iter().all(|&(src, dst)| {
            let val_src = ctx.stabilized_set.get(src as usize).copied().flatten();
            let val_dst = ctx.stabilized_set.get(dst as usize).copied().flatten();
            if val_src.is_some() || val_dst.is_some() {
                val_src == val_dst
            } else {
                match (
                    pre_branch_bound(ctx.group, ctx.branch_val_dense, ctx.bounds, src),
                    pre_branch_bound(ctx.group, ctx.branch_val_dense, ctx.bounds, dst),
                ) {
                    (Some(b_src), Some(b_dst)) => b_src == b_dst,
                    _ => false,
                }
            }
        });
        if !preserves && let Some(flag) = gen_active.get_mut(gid) {
            *flag = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::{factors, verify};

    #[test]
    fn orbital_fixing_propagates_in_orbit_order_and_updates_stabilizer() {
        let mut builder = problem::builder::Builder::new();
        for _ in 0..4 {
            builder.add_binary().unwrap();
        }
        let prob = builder.build().unwrap();
        let gens = vec![
            verify::Permutation {
                support: vec![(0, 1), (1, 0)],
            },
            verify::Permutation {
                support: vec![(1, 2), (2, 1)],
            },
            verify::Permutation {
                support: vec![(2, 3), (3, 2)],
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let structure = factors::compile_structure(&prob, &gens, &mut clk);
        let group = structure.orbital_group.as_ref().unwrap();

        // Branch on column 0 with sibling explored: fixes the full orbit {0, 1, 2, 3} to 0.
        let mut bounds = vec![(0_i64, 1_i64); 4];
        let mut fixings = Vec::new();
        let path = [super::super::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds,
            &path,
            &mut fixings,
            &mut clk,
        ));
        assert_eq!(bounds, vec![(0, 0); 4]);
        assert!(fixings.iter().all(|f| {
            f.origin == super::super::FixingOrigin::DynamicOrbital
                && f.new_lower == 0
                && f.new_upper == 0
        }));
        let fixed_cols: Vec<u32> = fixings.iter().map(|f| f.column.get()).collect();
        assert_eq!(fixed_cols, vec![0, 1, 2, 3]);

        // Without sibling explored, branching on 0 stabilizes 0 without fixing others;
        // then branching on 1 with sibling explored fixes only the stabilized orbit {1, 2, 3}.
        let mut bounds2 = vec![(0_i64, 1_i64); 4];
        let mut fixings2 = Vec::new();
        let path2 = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: false,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(1),
                branched_val: 0,
                sibling_explored: true,
            },
        ];
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds2,
            &path2,
            &mut fixings2,
            &mut clk,
        ));
        assert_eq!(bounds2, vec![(0, 1), (0, 0), (0, 0), (0, 0)]);
        let fixed_cols2: Vec<u32> = fixings2.iter().map(|f| f.column.get()).collect();
        assert_eq!(fixed_cols2, vec![1, 2, 3]);
    }

    #[test]
    fn orbital_fixing_uses_true_bfs_order_on_non_monotone_chain_and_rejects_conflicts() {
        let mut builder = problem::builder::Builder::new();
        for _ in 0..4 {
            builder.add_binary().unwrap();
        }
        let prob = builder.build().unwrap();
        // Non-monotone chain: 0 <-> 3 <-> 1 <-> 2.
        let gens = vec![
            verify::Permutation {
                support: vec![(0, 3), (3, 0)],
            },
            verify::Permutation {
                support: vec![(1, 3), (3, 1)],
            },
            verify::Permutation {
                support: vec![(1, 2), (2, 1)],
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let structure = factors::compile_structure(&prob, &gens, &mut clk);
        let group = structure.orbital_group.as_ref().unwrap();

        // BFS from 0 traverses 0 -> 3 -> 1 -> 2, NOT sorted [0, 1, 2, 3].
        let mut bounds = vec![(0_i64, 1_i64); 4];
        let mut fixings = Vec::new();
        let path = [super::super::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds,
            &path,
            &mut fixings,
            &mut clk,
        ));
        assert_eq!(bounds, vec![(0, 0); 4]);
        let bfs_order: Vec<u32> = fixings.iter().map(|f| f.column.get()).collect();
        assert_eq!(bfs_order, vec![0, 3, 1, 2]);
        assert_ne!(bfs_order, vec![0, 1, 2, 3]);

        // Stabilizing 0 without sibling explored, then branching 3 with sibling explored,
        // fixes the remaining orbit in BFS order [3, 1, 2] without touching column 0.
        let mut bounds_stab = vec![(0_i64, 1_i64); 4];
        let mut fixings_stab = Vec::new();
        let path_stab = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: false,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(3),
                branched_val: 0,
                sibling_explored: true,
            },
        ];
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds_stab,
            &path_stab,
            &mut fixings_stab,
            &mut clk,
        ));
        assert_eq!(bounds_stab, vec![(0, 1), (0, 0), (0, 0), (0, 0)]);
        let stab_order: Vec<u32> = fixings_stab.iter().map(|f| f.column.get()).collect();
        assert_eq!(stab_order, vec![3, 1, 2]);

        // Conflicting stabilized value (sibling_explored = true against prior stabilized_set = Some(1)).
        let mut bounds_conflict = vec![(0_i64, 1_i64); 4];
        let mut fixings_conflict = Vec::new();
        let path_conflict = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: false,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 0,
                sibling_explored: true,
            },
        ];
        assert!(!super::propagate_orbital_group(
            group,
            &mut bounds_conflict,
            &path_conflict,
            &mut fixings_conflict,
            &mut clk,
        ));

        // Conflicting stabilized value (both steps sibling_explored = false).
        let mut bounds_conflict2 = vec![(0_i64, 1_i64); 4];
        let mut fixings_conflict2 = Vec::new();
        let path_conflict2 = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: false,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 0,
                sibling_explored: false,
            },
        ];
        assert!(!super::propagate_orbital_group(
            group,
            &mut bounds_conflict2,
            &path_conflict2,
            &mut fixings_conflict2,
            &mut clk,
        ));

        // Orbit-fixed conflict: step 0 fixes orbit {0, 3, 1, 2} to 1, step 1 demands 2 = 0.
        let mut bounds_conflict3 = vec![(0_i64, 1_i64); 4];
        let mut fixings_conflict3 = Vec::new();
        let path_conflict3 = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: true,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(2),
                branched_val: 0,
                sibling_explored: true,
            },
        ];
        assert!(!super::propagate_orbital_group(
            group,
            &mut bounds_conflict3,
            &path_conflict3,
            &mut fixings_conflict3,
            &mut clk,
        ));

        // Differing bounds on non-branch columns disable touching generators cleanly:
        // with col 3 fixed to (1, 1) and branching on col 2, both (0, 3) and (1, 3) are
        // disabled while (1, 2) remains active and fixes [2, 1] to 0.
        let mut bounds_asym = vec![(0, 1), (0, 1), (0, 1), (1, 1)];
        let mut fixings_asym = Vec::new();
        let path_asym = [super::super::BranchDecision {
            column: problem::column::Id::new(2),
            branched_val: 0,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds_asym,
            &path_asym,
            &mut fixings_asym,
            &mut clk,
        ));
        assert_eq!(bounds_asym, vec![(0, 1), (0, 0), (0, 0), (1, 1)]);
        let asym_fixed: Vec<u32> = fixings_asym.iter().map(|f| f.column.get()).collect();
        assert_eq!(asym_fixed, vec![2, 1]);
    }

    #[test]
    fn orbital_fixing_rejects_unequal_non_branch_pair_with_future_branch_col() {
        let mut builder = problem::builder::Builder::new();
        for _ in 0..4 {
            builder.add_binary().unwrap();
        }
        let prob = builder.build().unwrap();
        let gens = vec![verify::Permutation {
            support: vec![(0, 2), (1, 3), (2, 0), (3, 1)],
        }];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let structure = factors::compile_structure(&prob, &gens, &mut clk);
        let group = structure.orbital_group.as_ref().unwrap();

        // x3 is fixed to 0 while x1 is a future branch column (t' = 1 > t = 0) branched to 1.
        // Because (1, 3) does not preserve pre-branch bounds, g must be disabled at step 0
        // and must not fix x2 = 0.
        let path = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 0,
                sibling_explored: true,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(1),
                branched_val: 1,
                sibling_explored: false,
            },
        ];
        let mut bounds = vec![(0_i64, 0_i64), (1, 1), (0, 1), (0, 0)];
        let mut fixings = Vec::new();
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds,
            &path,
            &mut fixings,
            &mut clk,
        ));
        assert_eq!(bounds, vec![(0, 0), (1, 1), (0, 1), (0, 0)]);
        assert!(fixings.is_empty());

        // Even when x3 matches x1's branched bound (1, 1), x3 is not guaranteed to be (0, 1)
        // before step 0, so g must still be disabled.
        let mut bounds_eq_fixed = vec![(0_i64, 0_i64), (1, 1), (0, 1), (1, 1)];
        let mut fixings_eq_fixed = Vec::new();
        assert!(super::propagate_orbital_group(
            group,
            &mut bounds_eq_fixed,
            &path,
            &mut fixings_eq_fixed,
            &mut clk,
        ));
        assert_eq!(bounds_eq_fixed, vec![(0, 0), (1, 1), (0, 1), (1, 1)]);
        assert!(fixings_eq_fixed.is_empty());

        // Multi-level S_4 case where non-branched images remain (0, 1) still propagates
        // deeper orbital fixings.
        let s4_gens = vec![
            verify::Permutation {
                support: vec![(0, 1), (1, 0)],
            },
            verify::Permutation {
                support: vec![(1, 2), (2, 1)],
            },
            verify::Permutation {
                support: vec![(2, 3), (3, 2)],
            },
        ];
        let s4_structure = factors::compile_structure(&prob, &s4_gens, &mut clk);
        let s4_group = s4_structure.orbital_group.as_ref().unwrap();
        let mut s4_bounds = vec![(1_i64, 1_i64), (0, 0), (0, 1), (0, 1)];
        let mut s4_fixings = Vec::new();
        let s4_path = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 1,
                sibling_explored: false,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(1),
                branched_val: 0,
                sibling_explored: true,
            },
        ];
        assert!(super::propagate_orbital_group(
            s4_group,
            &mut s4_bounds,
            &s4_path,
            &mut s4_fixings,
            &mut clk,
        ));
        assert_eq!(s4_bounds, vec![(1, 1), (0, 0), (0, 0), (0, 0)]);

        // Non-binary column with sibling_explored = true must not be fixed by orbital propagation.
        let mut nb_builder = problem::builder::Builder::new();
        nb_builder.add_integer(0, 5).unwrap();
        nb_builder.add_integer(0, 5).unwrap();
        let nb_prob = nb_builder.build().unwrap();
        let nb_gens = vec![verify::Permutation {
            support: vec![(0, 1), (1, 0)],
        }];
        let nb_structure = factors::compile_structure(&nb_prob, &nb_gens, &mut clk);
        let nb_group = nb_structure.orbital_group.as_ref().unwrap();
        let mut nb_bounds = vec![(0_i64, 5_i64), (0, 5)];
        let mut nb_fixings = Vec::new();
        let nb_path = [super::super::BranchDecision {
            column: problem::column::Id::new(0),
            branched_val: 0,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group(
            nb_group,
            &mut nb_bounds,
            &nb_path,
            &mut nb_fixings,
            &mut clk,
        ));
        assert_eq!(nb_bounds, vec![(0, 5), (0, 5)]);
        assert!(nb_fixings.is_empty());
    }

    #[test]
    fn scratch_reuse_clamps_to_shrunk_bounds_and_handles_stamp_wrap() {
        let mut builder = problem::builder::Builder::new();
        for _ in 0..6 {
            builder.add_binary().unwrap();
        }
        let prob = builder.build().unwrap();
        // Two disjoint S_2/S_3 components: {0, 1, 2, 3} and {4, 5}.
        let gens = vec![
            verify::Permutation {
                support: vec![(0, 1), (1, 0)],
            },
            verify::Permutation {
                support: vec![(1, 2), (2, 1)],
            },
            verify::Permutation {
                support: vec![(2, 3), (3, 2)],
            },
            verify::Permutation {
                support: vec![(4, 5), (5, 4)],
            },
        ];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let structure = factors::compile_structure(&prob, &gens, &mut clk);
        let group = structure.orbital_group.as_ref().unwrap();
        let mut scratch = super::super::OrbitalScratch::default();

        // First call grows scratch buffers to 6 columns and marks columns 4 and 5 dirty.
        let mut bounds_long = vec![(0_i64, 1_i64); 6];
        let mut fixings_long = Vec::new();
        let path_long = [super::super::BranchDecision {
            column: problem::column::Id::new(4),
            branched_val: 1,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group_masked_with_scratch(
            group,
            None,
            &mut bounds_long,
            &path_long,
            &mut fixings_long,
            &mut scratch,
            &mut clk,
        ));
        assert_eq!(bounds_long.get(4..6), Some([(1, 1), (1, 1)].as_slice()));

        // Second call shrinks bounds to 4 columns with conflicting out-of-range steps on col 4:
        // must ignore col 4 completely, avoid charging BFS/stabilizer work for col 4, and not conflict.
        let mut bounds_short = vec![(0_i64, 1_i64); 4];
        let mut fixings_short = Vec::new();
        let path_oob = [
            super::super::BranchDecision {
                column: problem::column::Id::new(4),
                branched_val: 0,
                sibling_explored: true,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(4),
                branched_val: 1,
                sibling_explored: false,
            },
        ];
        let mut clk_short =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut clk_fresh =
            clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        assert!(super::propagate_orbital_group_masked_with_scratch(
            group,
            None,
            &mut bounds_short,
            &path_oob,
            &mut fixings_short,
            &mut scratch,
            &mut clk_short,
        ));
        let mut fresh_scratch = super::super::OrbitalScratch::default();
        let mut bounds_fresh = vec![(0_i64, 1_i64); 4];
        let mut fixings_fresh = Vec::new();
        assert!(super::propagate_orbital_group_masked_with_scratch(
            group,
            None,
            &mut bounds_fresh,
            &path_oob,
            &mut fixings_fresh,
            &mut fresh_scratch,
            &mut clk_fresh,
        ));
        assert!(fixings_short.is_empty());
        assert_eq!(bounds_short, vec![(0, 1); 4]);
        assert_eq!(
            clk_short.spent_ticks_f64().to_bits(),
            clk_fresh.spent_ticks_f64().to_bits()
        );

        // Third call wraps visit_stamp while bounds remain shrunk, then grows back to 6 columns
        // and verifies prior dirty entries on 4..6 were cleared and BFS works without stale stamps.
        scratch.visit_stamp = u32::MAX - 1;
        let mut bounds_wrap_short = vec![(0_i64, 1_i64); 4];
        let mut fixings_wrap_short = Vec::new();
        let path_wrap = [
            super::super::BranchDecision {
                column: problem::column::Id::new(0),
                branched_val: 0,
                sibling_explored: true,
            },
            super::super::BranchDecision {
                column: problem::column::Id::new(4),
                branched_val: 1,
                sibling_explored: true,
            },
        ];
        assert!(super::propagate_orbital_group_masked_with_scratch(
            group,
            None,
            &mut bounds_wrap_short,
            &path_wrap,
            &mut fixings_wrap_short,
            &mut scratch,
            &mut clk,
        ));
        assert_eq!(bounds_wrap_short, vec![(0, 0); 4]);

        let mut bounds_regrow = vec![(0_i64, 1_i64); 6];
        let mut fixings_regrow = Vec::new();
        let path_regrow = [super::super::BranchDecision {
            column: problem::column::Id::new(4),
            branched_val: 0,
            sibling_explored: true,
        }];
        assert!(super::propagate_orbital_group_masked_with_scratch(
            group,
            None,
            &mut bounds_regrow,
            &path_regrow,
            &mut fixings_regrow,
            &mut scratch,
            &mut clk,
        ));
        assert_eq!(bounds_regrow.get(4..6), Some([(0, 0), (0, 0)].as_slice()));
    }
}
