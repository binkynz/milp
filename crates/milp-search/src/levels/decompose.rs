//! Per-level policy resolution, initial component block building, and inter-level splitting.

use milp_core::{clock, domain, invariant, problem, util};
use milp_exact::number;
use milp_model::kernel::cert_policy;
use milp_model::policy;
use milp_presolve::component;

use super::project;
use crate::{self as search, holds};

pub(super) fn policy_for_level<'a>(
    base: &'a policy::MipPolicy,
    overrides: &'a [(problem::objective::LevelId, policy::MipPolicy)],
    level_id: problem::objective::LevelId,
) -> &'a policy::MipPolicy {
    overrides
        .iter()
        .find(|&&(id, _)| id == level_id)
        .map_or(base, |(_, pol)| pol)
}

pub(super) fn problem_nnz(prob: &problem::Problem) -> u64 {
    let mut nnz = 0_usize;
    for (_, row) in prob.constraints().linear() {
        nnz = nnz.saturating_add(row.terms().len());
    }
    for (_, ind) in prob.constraints().indicators() {
        nnz = nnz.saturating_add(ind.terms().len()).saturating_add(1);
    }
    for (_, card) in prob.constraints().cardinalities() {
        nnz = nnz.saturating_add(card.columns().len());
    }

    util::sat_u64(nnz.max(1))
}

pub(super) fn can_auto_split_from(
    problem: &problem::Problem,
    level_defs: &[(problem::objective::LevelId, problem::objective::Level)],
    mip_policy: &policy::MipPolicy,
    start_lvl: usize,
) -> bool {
    if mip_policy.search.epoch.component_decomposition.is_off()
        || !problem.families().is_empty()
        || cert_policy::CertificationPolicy::from_policy(mip_policy.cert).emit_vipr_certificate
        || mip_policy.presolve.enabled.is_off()
    {
        return false;
    }
    let num_levels = level_defs.len();
    for (idx, &(_, lvl)) in level_defs.iter().enumerate() {
        if idx < start_lvl {
            continue;
        }
        if idx + 1 < num_levels && !matches!(lvl.rule(), problem::objective::HoldRule::Exact) {
            return false;
        }
    }

    true
}

/// Returns `true` when a decomposition kept the whole problem as its only slice.
fn is_unchanged_single(
    slices: &[component::ProblemSlice],
    fixed: &[component::FixedColumn],
    num_cols: usize,
    num_cons: usize,
) -> bool {
    slices.len() == 1
        && fixed.is_empty()
        && slices.first().is_some_and(|s| {
            s.orig_cols.len() == num_cols && s.problem.constraints().len() == num_cons
        })
}

/// Fixed columns and constant level offsets that a decomposition took out of the blocks.
struct FoldedColumns {
    fixed_parent_cols: Vec<Option<i64>>,
    obj_offsets: Vec<i128>,
}

/// Bundles decomposed `blocks` with the preparation work spent on `prep_clk`.
fn ready_blocks(
    blocks: Vec<super::ActiveBlock>,
    folded: FoldedColumns,
    mip_policy: &policy::MipPolicy,
    prep_clk: &mut clock::DetClock,
) -> super::InitialBlocks {
    let delta = prep_clk.take_delta();
    let mut gc = clock::GlobalClock::new(mip_policy.execution.family_weights());
    gc.merge_deltas([delta]);
    super::InitialBlocks::Ready {
        blocks,
        fixed_parent_cols: folded.fixed_parent_cols,
        all_fixed_obj_offsets: folded.obj_offsets,
        prep_sub_ticks: gc.cumulative_sub_ticks(),
        prep_stats: gc.cumulative_stats(),
    }
}

/// Builds one block per slice, folding slices without constraints into `folded`.
fn blocks_from_slices(
    slices: Vec<component::ProblemSlice>,
    mip_policy: &policy::MipPolicy,
    warm_starts: &[Vec<number::Rational>],
    folded: &mut FoldedColumns,
) -> Result<Vec<super::ActiveBlock>, invariant::Error> {
    let mut blocks = Vec::new();
    for slice in slices {
        if project::try_fold_unconstrained_slice(
            &slice,
            0,
            None,
            &mut folded.fixed_parent_cols,
            &mut folded.obj_offsets,
        )? {
            continue;
        }
        let child_ws = project::project_warm_starts(warm_starts, &slice.orig_cols);
        blocks.push(super::ActiveBlock::new(
            Some(slice.orig_cols),
            holds::LexWorkingClone::new(slice.problem, mip_policy),
            child_ws,
            Vec::new(),
        ));
    }

    Ok(blocks)
}

/// Decomposes `problem` before its first level, or returns `None` when it stays whole.
fn decompose_initial(
    problem: &problem::Problem,
    num_levels: usize,
    mip_policy: &policy::MipPolicy,
    warm_starts: &[Vec<number::Rational>],
) -> Result<Option<super::InitialBlocks>, invariant::Error> {
    let n_orig = problem.columns().len();
    let mut prep_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let (blocks, folded) = match component::decompose_macro_problem(problem, &mut prep_clk) {
        component::ProblemDecomposition::Infeasible => {
            return Ok(Some(super::InitialBlocks::Infeasible));
        }
        component::ProblemDecomposition::Bypassed => return Ok(None),
        component::ProblemDecomposition::AllFixed {
            fixed,
            fixed_obj_offsets,
        } => {
            let mut folded = FoldedColumns {
                fixed_parent_cols: vec![None; n_orig],
                obj_offsets: fixed_obj_offsets,
            };
            project::record_fixed_columns(None, &fixed, &mut folded.fixed_parent_cols);
            (Vec::new(), folded)
        }
        component::ProblemDecomposition::Components {
            slices,
            fixed,
            fixed_obj_offsets: _,
        } => {
            if slices.is_empty()
                || is_unchanged_single(&slices, &fixed, n_orig, problem.constraints().len())
            {
                return Ok(None);
            }
            let mut folded = FoldedColumns {
                fixed_parent_cols: vec![None; n_orig],
                obj_offsets: vec![0_i128; num_levels],
            };
            project::record_fixed_columns(None, &fixed, &mut folded.fixed_parent_cols);
            let blocks = blocks_from_slices(slices, mip_policy, warm_starts, &mut folded)?;
            (blocks, folded)
        }
    };

    Ok(Some(ready_blocks(
        blocks,
        folded,
        mip_policy,
        &mut prep_clk,
    )))
}

pub(super) fn build_initial_blocks(
    problem: &problem::Problem,
    level_defs: &[(problem::objective::LevelId, problem::objective::Level)],
    mip_policy: &policy::MipPolicy,
    warm_starts: &[Vec<number::Rational>],
) -> Result<super::InitialBlocks, invariant::Error> {
    let num_levels = level_defs.len();
    if can_auto_split_from(problem, level_defs, mip_policy, 0)
        && let Some(decomposed) = decompose_initial(problem, num_levels, mip_policy, warm_starts)?
    {
        return Ok(decomposed);
    }

    let block = super::ActiveBlock::new(
        None,
        holds::LexWorkingClone::new(problem.clone(), mip_policy),
        warm_starts.to_vec(),
        Vec::new(),
    );

    Ok(super::InitialBlocks::Ready {
        blocks: vec![block],
        fixed_parent_cols: vec![None; problem.columns().len()],
        all_fixed_obj_offsets: vec![0; num_levels],
        prep_sub_ticks: 0,
        prep_stats: clock::UnweightedStats::default(),
    })
}

pub(super) struct SplitContext<'a> {
    pub(super) lvl_id: problem::objective::LevelId,
    pub(super) next_lvl_idx: usize,
    pub(super) exact_hold_satisfied: bool,
    pub(super) mip_policy: &'a policy::MipPolicy,
}

pub(super) enum SplitAction {
    Infeasible,
    Unsplit(Box<super::ActiveBlock>),
    Children(Vec<super::ActiveBlock>),
}

pub(super) fn try_split_block_after_level(
    block: super::ActiveBlock,
    split_ctx: &SplitContext<'_>,
    fixed_parent_cols: &mut [Option<i64>],
    all_fixed_obj_offsets: &mut [i128],
    trans_clk: &mut clock::DetClock,
) -> Result<SplitAction, invariant::Error> {
    match component::decompose_macro_problem(&block.working.base_problem, trans_clk) {
        component::ProblemDecomposition::Infeasible => Ok(SplitAction::Infeasible),
        component::ProblemDecomposition::AllFixed {
            fixed,
            fixed_obj_offsets,
        } => {
            project::record_fixed_columns(block.orig_col_map.as_ref(), &fixed, fixed_parent_cols);
            for (dst, add) in all_fixed_obj_offsets
                .iter_mut()
                .zip(fixed_obj_offsets.iter().copied())
            {
                *dst = dst.saturating_add(add);
            }
            Ok(SplitAction::Children(Vec::new()))
        }
        component::ProblemDecomposition::Components {
            slices,
            fixed,
            fixed_obj_offsets: _,
        } => split_into_components(
            block,
            slices,
            &fixed,
            split_ctx,
            fixed_parent_cols,
            all_fixed_obj_offsets,
        ),
        component::ProblemDecomposition::Bypassed => Ok(SplitAction::Unsplit(Box::new(block))),
    }
}

/// Replaces `block` by its component slices, writing the fixed columns and offsets back only when
/// the split goes ahead.
fn split_into_components(
    block: super::ActiveBlock,
    slices: Vec<component::ProblemSlice>,
    fixed: &[component::FixedColumn],
    split_ctx: &SplitContext<'_>,
    fixed_parent_cols: &mut [Option<i64>],
    all_fixed_obj_offsets: &mut [i128],
) -> Result<SplitAction, invariant::Error> {
    let base = &block.working.base_problem;
    if slices.is_empty()
        || is_unchanged_single(
            &slices,
            fixed,
            base.columns().len(),
            base.constraints().len(),
        )
    {
        return Ok(SplitAction::Unsplit(Box::new(block)));
    }

    let mut cand_fixed = fixed_parent_cols.to_vec();
    let mut cand_offsets = all_fixed_obj_offsets.to_vec();
    project::record_fixed_columns(block.orig_col_map.as_ref(), fixed, &mut cand_fixed);
    let cand_offsets_before_fold = cand_offsets.clone();
    let mut kept_slices = Vec::with_capacity(slices.len());
    for slice in slices {
        if !project::try_fold_unconstrained_slice(
            &slice,
            split_ctx.next_lvl_idx,
            block.orig_col_map.as_ref(),
            &mut cand_fixed,
            &mut cand_offsets,
        )? {
            kept_slices.push(slice);
        }
    }

    let children = if kept_slices.is_empty() {
        Vec::new()
    } else {
        let parent_holds = project::fold_parent_holds(
            &block.local_exact_holds,
            &cand_offsets_before_fold,
            &cand_offsets,
        )?;
        match <[component::ProblemSlice; 1]>::try_from(kept_slices) {
            Ok([slice]) => vec![only_child(&block, slice, &parent_holds, split_ctx)],
            Err(kept_slices) => {
                let Some(children) =
                    split_children(&block, kept_slices, fixed, &parent_holds, split_ctx)
                else {
                    return Ok(SplitAction::Unsplit(Box::new(block)));
                };
                children
            }
        }
    };
    fixed_parent_cols.copy_from_slice(&cand_fixed);
    all_fixed_obj_offsets.copy_from_slice(&cand_offsets);

    Ok(SplitAction::Children(children))
}

/// Builds the block of `slice`, a child of `parent`.
fn child_block(
    parent: &super::ActiveBlock,
    slice: component::ProblemSlice,
    child_inc: Option<search::IncumbentRecord>,
    child_ws: Vec<Vec<number::Rational>>,
    child_holds: Vec<(problem::objective::LevelId, number::Rational)>,
    mip_policy: &policy::MipPolicy,
) -> super::ActiveBlock {
    let composed_map =
        project::compose_orig_col_map(parent.orig_col_map.as_ref(), &slice.orig_cols);
    let mut working = holds::LexWorkingClone::new(slice.problem, mip_policy);
    working.carried_incumbent = child_inc;

    super::ActiveBlock::new(Some(composed_map), working, child_ws, child_holds)
}

/// Builds the only child `parent` keeps once its other columns are folded away.
fn only_child(
    parent: &super::ActiveBlock,
    slice: component::ProblemSlice,
    parent_holds: &[project::FoldedHold<'_>],
    split_ctx: &SplitContext<'_>,
) -> super::ActiveBlock {
    let child_holds = project::adjust_single_child_holds(parent_holds);
    let mut child_ws = project::project_warm_starts(&parent.warm_starts, &slice.orig_cols);
    let child_inc = project::project_incumbent_to_slice(
        &slice,
        parent.working.carried_incumbent.as_ref(),
        split_ctx.next_lvl_idx,
        &mut child_ws,
    );

    child_block(
        parent,
        slice,
        child_inc,
        child_ws,
        child_holds,
        split_ctx.mip_policy,
    )
}

/// Builds one child per slice, or `None` when the parent's incumbent or holds do not split.
fn split_children(
    parent: &super::ActiveBlock,
    kept_slices: Vec<component::ProblemSlice>,
    fixed: &[component::FixedColumn],
    parent_holds: &[project::FoldedHold<'_>],
    split_ctx: &SplitContext<'_>,
) -> Option<Vec<super::ActiveBlock>> {
    let parent_inc = parent.working.carried_incumbent.as_ref()?;
    let fixed_match = fixed.iter().all(|fc| {
        parent_inc
            .point
            .values
            .get(fc.column.slot())
            .and_then(number::Rational::as_i128)
            == Some(i128::from(fc.value))
    });
    if !fixed_match {
        return None;
    }

    let mut child_ws_list = Vec::with_capacity(kept_slices.len());
    let mut child_incs = Vec::with_capacity(kept_slices.len());
    for slice in &kept_slices {
        let mut child_ws = project::project_warm_starts(&parent.warm_starts, &slice.orig_cols);
        let child_inc = project::project_incumbent_to_slice(
            slice,
            Some(parent_inc),
            split_ctx.next_lvl_idx,
            &mut child_ws,
        )?;
        child_ws_list.push(child_ws);
        child_incs.push(child_inc);
    }

    let per_slice_holds = project::project_holds_to_slices(project::HoldProjectionInput {
        parent_prob: &parent.working.base_problem,
        parent_holds,
        kept_slices: &kept_slices,
        child_incs: &child_incs,
        current_lvl_id: split_ctx.lvl_id,
        exact_hold_satisfied: split_ctx.exact_hold_satisfied,
        last_reading: parent.last_reading.as_ref(),
    })?;

    let children = kept_slices
        .into_iter()
        .zip(child_incs)
        .zip(child_ws_list.into_iter().zip(per_slice_holds))
        .map(|((slice, child_inc), (child_ws, child_holds))| {
            child_block(
                parent,
                slice,
                Some(child_inc),
                child_ws,
                child_holds,
                split_ctx.mip_policy,
            )
        })
        .collect();

    Some(children)
}

pub(super) fn collect_split_face_fixings(
    base: &problem::Problem,
    current: &problem::Problem,
    face_fixings: &[(problem::column::Id, domain::Side, i64)],
) -> Vec<(problem::column::Id, domain::Side, i64)> {
    let mut out = face_fixings.to_vec();
    for (col_id, cur_col) in current.columns().iter() {
        let Some(base_col) = base.columns().get(col_id) else {
            continue;
        };
        if let Some(cur_lo) = cur_col.lower().finite()
            && base_col.lower().finite().is_none_or(|b_lo| cur_lo > b_lo)
        {
            out.push((col_id, domain::Side::Lower, cur_lo));
        }
        if let Some(cur_hi) = cur_col.upper().finite()
            && base_col.upper().finite().is_none_or(|b_hi| cur_hi < b_hi)
        {
            out.push((col_id, domain::Side::Upper, cur_hi));
        }
    }

    out
}
