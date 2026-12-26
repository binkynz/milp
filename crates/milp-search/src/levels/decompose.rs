//! Per-level policy resolution, initial component block building, and inter-level splitting.

use milp_core::{clock, domain, invariant, problem, util};
use milp_exact::number;
use milp_model::kernel::cert_policy;
use milp_model::policy;
use milp_presolve::component;

use super::project;
use crate::holds;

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

pub(super) fn build_initial_blocks(
    problem: &problem::Problem,
    level_defs: &[(problem::objective::LevelId, problem::objective::Level)],
    mip_policy: &policy::MipPolicy,
    warm_starts: &[Vec<number::Rational>],
) -> Result<super::InitialBlocks, invariant::Error> {
    let n_orig = problem.columns().len();
    let num_levels = level_defs.len();
    let mut fixed_parent_cols = vec![None; n_orig];
    let mut prep_clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());

    if can_auto_split_from(problem, level_defs, mip_policy, 0) {
        match component::decompose_macro_problem(problem, &mut prep_clk) {
            component::ProblemDecomposition::Infeasible => {
                return Ok(super::InitialBlocks::Infeasible);
            }
            component::ProblemDecomposition::AllFixed {
                fixed,
                fixed_obj_offsets,
            } => {
                for fc in fixed {
                    if let Some(dst) = fixed_parent_cols.get_mut(fc.column.slot()) {
                        *dst = Some(fc.value);
                    }
                }
                let delta = prep_clk.take_delta();
                let mut gc = clock::GlobalClock::new(mip_policy.execution.family_weights());
                gc.merge_deltas([delta]);
                return Ok(super::InitialBlocks::Ready {
                    blocks: Vec::new(),
                    fixed_parent_cols,
                    all_fixed_obj_offsets: fixed_obj_offsets,
                    prep_sub_ticks: gc.cumulative_sub_ticks(),
                    prep_stats: gc.cumulative_stats(),
                });
            }
            component::ProblemDecomposition::Components {
                slices,
                fixed,
                fixed_obj_offsets: _,
            } => {
                let unchanged_single = slices.len() == 1
                    && fixed.is_empty()
                    && slices.first().is_some_and(|s| {
                        s.orig_cols.len() == n_orig
                            && s.problem.constraints().len() == problem.constraints().len()
                    });
                if !unchanged_single && !slices.is_empty() {
                    let mut cand_fixed = fixed_parent_cols.clone();
                    for fc in fixed {
                        if let Some(dst) = cand_fixed.get_mut(fc.column.slot()) {
                            *dst = Some(fc.value);
                        }
                    }
                    let mut folded_offsets = vec![0_i128; num_levels];
                    let mut blocks = Vec::new();
                    for slice in slices {
                        if project::try_fold_unconstrained_slice(
                            &slice,
                            0,
                            None,
                            &mut cand_fixed,
                            &mut folded_offsets,
                        )? {
                            continue;
                        }
                        let child_ws = project::project_warm_starts(warm_starts, &slice.orig_cols);
                        blocks.push(super::ActiveBlock {
                            orig_col_map: Some(slice.orig_cols),
                            working: holds::LexWorkingClone::new(slice.problem, mip_policy),
                            warm_starts: child_ws,
                            local_exact_holds: Vec::new(),
                            last_postsolve: None,
                            last_reduced_costs: None,
                            last_reading: None,
                            cached_reduced: None,
                            resumable: None,
                            settled_optimal: false,
                        });
                    }
                    let delta = prep_clk.take_delta();
                    let mut gc = clock::GlobalClock::new(mip_policy.execution.family_weights());
                    gc.merge_deltas([delta]);
                    return Ok(super::InitialBlocks::Ready {
                        blocks,
                        fixed_parent_cols: cand_fixed,
                        all_fixed_obj_offsets: folded_offsets,
                        prep_sub_ticks: gc.cumulative_sub_ticks(),
                        prep_stats: gc.cumulative_stats(),
                    });
                }
            }
            component::ProblemDecomposition::Bypassed => {}
        }
    }

    let block = super::ActiveBlock {
        orig_col_map: None,
        working: holds::LexWorkingClone::new(problem.clone(), mip_policy),
        warm_starts: warm_starts.to_vec(),
        local_exact_holds: Vec::new(),
        last_postsolve: None,
        last_reduced_costs: None,
        last_reading: None,
        cached_reduced: None,
        resumable: None,
        settled_optimal: false,
    };

    Ok(super::InitialBlocks::Ready {
        blocks: vec![block],
        fixed_parent_cols,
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
    let parent_n_cols = block.working.base_problem.columns().len();
    let parent_n_cons = block.working.base_problem.constraints().len();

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
        } => {
            let unchanged_single = slices.len() == 1
                && fixed.is_empty()
                && slices.first().is_some_and(|s| {
                    s.orig_cols.len() == parent_n_cols
                        && s.problem.constraints().len() == parent_n_cons
                });
            if unchanged_single || slices.is_empty() {
                return Ok(SplitAction::Unsplit(Box::new(block)));
            }

            let mut cand_fixed = fixed_parent_cols.to_vec();
            let mut cand_offsets = all_fixed_obj_offsets.to_vec();
            project::record_fixed_columns(block.orig_col_map.as_ref(), &fixed, &mut cand_fixed);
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

            if kept_slices.is_empty() {
                fixed_parent_cols.copy_from_slice(&cand_fixed);
                all_fixed_obj_offsets.copy_from_slice(&cand_offsets);
                return Ok(SplitAction::Children(Vec::new()));
            }

            let parent_holds = project::fold_parent_holds(
                &block.local_exact_holds,
                &cand_offsets_before_fold,
                &cand_offsets,
            )?;

            if kept_slices.len() == 1 {
                let child_holds = project::adjust_single_child_holds(&parent_holds);
                let Some(slice) = kept_slices.into_iter().next() else {
                    return Ok(SplitAction::Unsplit(Box::new(block)));
                };
                let composed_map =
                    project::compose_orig_col_map(block.orig_col_map.as_ref(), &slice.orig_cols);
                let mut child_ws =
                    project::project_warm_starts(&block.warm_starts, &slice.orig_cols);
                let child_inc = project::project_incumbent_to_slice(
                    &slice,
                    block.working.carried_incumbent.as_ref(),
                    split_ctx.next_lvl_idx,
                    &mut child_ws,
                );
                let mut working = holds::LexWorkingClone::new(slice.problem, split_ctx.mip_policy);
                working.carried_incumbent = child_inc;

                fixed_parent_cols.copy_from_slice(&cand_fixed);
                all_fixed_obj_offsets.copy_from_slice(&cand_offsets);
                return Ok(SplitAction::Children(vec![super::ActiveBlock {
                    orig_col_map: Some(composed_map),
                    working,
                    warm_starts: child_ws,
                    local_exact_holds: child_holds,
                    last_postsolve: None,
                    last_reduced_costs: None,
                    last_reading: None,
                    cached_reduced: None,
                    resumable: None,
                    settled_optimal: false,
                }]));
            }

            let Some(parent_inc) = block.working.carried_incumbent.as_ref() else {
                return Ok(SplitAction::Unsplit(Box::new(block)));
            };
            let fixed_match = fixed.iter().all(|fc| {
                parent_inc
                    .point
                    .values
                    .get(fc.column.slot())
                    .and_then(number::Rational::as_i128)
                    == Some(i128::from(fc.value))
            });
            if !fixed_match {
                return Ok(SplitAction::Unsplit(Box::new(block)));
            }

            let mut child_ws_list = Vec::with_capacity(kept_slices.len());
            let mut child_incs = Vec::with_capacity(kept_slices.len());
            for slice in &kept_slices {
                let mut child_ws =
                    project::project_warm_starts(&block.warm_starts, &slice.orig_cols);
                let Some(child_inc) = project::project_incumbent_to_slice(
                    slice,
                    Some(parent_inc),
                    split_ctx.next_lvl_idx,
                    &mut child_ws,
                ) else {
                    return Ok(SplitAction::Unsplit(Box::new(block)));
                };
                child_ws_list.push(child_ws);
                child_incs.push(child_inc);
            }

            let Some(per_slice_holds) =
                project::project_holds_to_slices(project::HoldProjectionInput {
                    parent_prob: &block.working.base_problem,
                    parent_holds: &parent_holds,
                    kept_slices: &kept_slices,
                    child_incs: &child_incs,
                    current_lvl_id: split_ctx.lvl_id,
                    exact_hold_satisfied: split_ctx.exact_hold_satisfied,
                    last_reading: block.last_reading.as_ref(),
                })
            else {
                return Ok(SplitAction::Unsplit(Box::new(block)));
            };

            let mut out = Vec::with_capacity(kept_slices.len());
            for ((slice, child_inc), (child_ws, child_holds)) in kept_slices
                .into_iter()
                .zip(child_incs)
                .zip(child_ws_list.into_iter().zip(per_slice_holds))
            {
                let composed_map =
                    project::compose_orig_col_map(block.orig_col_map.as_ref(), &slice.orig_cols);
                let mut working = holds::LexWorkingClone::new(slice.problem, split_ctx.mip_policy);
                working.carried_incumbent = Some(child_inc);
                out.push(super::ActiveBlock {
                    orig_col_map: Some(composed_map),
                    working,
                    warm_starts: child_ws,
                    local_exact_holds: child_holds,
                    last_postsolve: None,
                    last_reduced_costs: None,
                    last_reading: None,
                    cached_reduced: None,
                    resumable: None,
                    settled_optimal: false,
                });
            }

            fixed_parent_cols.copy_from_slice(&cand_fixed);
            all_fixed_obj_offsets.copy_from_slice(&cand_offsets);
            Ok(SplitAction::Children(out))
        }
        component::ProblemDecomposition::Bypassed => Ok(SplitAction::Unsplit(Box::new(block))),
    }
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
