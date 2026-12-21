//! Inter-level block transition: hold projection, optimal-face fixing, and dynamic splitting.

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::{conflict, metrics};
use milp_model::policy;

use super::ActiveBlock;
use super::decompose::{
    SplitAction, SplitContext, can_auto_split_from, collect_split_face_fixings, policy_for_level,
    try_split_block_after_level,
};
use super::loop_step::LevelAccumulators;
use super::project::set_local_hold;
use super::reassemble::{map_fixings_to_working, merge_transition_clock};
use crate as search;
use crate::{coordinator, holds, holds_apply};

pub(super) struct TransitionContext<'a> {
    pub(super) problem: &'a problem::Problem,
    pub(super) level_defs: &'a [(problem::objective::LevelId, problem::objective::Level)],
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) level_overrides: &'a [(problem::objective::LevelId, policy::MipPolicy)],
    pub(super) lvl_idx: usize,
    pub(super) lvl_id: problem::objective::LevelId,
    pub(super) lvl_def: problem::objective::Level,
    pub(super) fixed_offset_here: i128,
    pub(super) level_all_optimal: bool,
    pub(super) kind: holds::HoldKind,
    pub(super) comb_inc: Option<&'a number::Rational>,
}

pub(super) struct TransitionTables<'a> {
    pub(super) blocks: Vec<ActiveBlock>,
    pub(super) fixed_parent_cols: &'a mut [Option<i64>],
    pub(super) all_fixed_obj_offsets: &'a mut [i128],
    pub(super) hold_table: &'a holds::HoldTable,
}

pub(super) struct TransitionOutcome {
    pub(super) blocks: Vec<ActiveBlock>,
    pub(super) pending_infeasible: bool,
    pub(super) trans_sub: u64,
}

pub(super) fn advance_blocks_to_next_level(
    tctx: &TransitionContext<'_>,
    tables: TransitionTables<'_>,
    acc: &mut LevelAccumulators,
) -> Result<TransitionOutcome, search::SearchError> {
    let TransitionTables {
        blocks,
        fixed_parent_cols,
        all_fixed_obj_offsets,
        hold_table,
    } = tables;
    if blocks.is_empty() {
        return Ok(TransitionOutcome {
            blocks,
            pending_infeasible: false,
            trans_sub: 0,
        });
    }

    let next_lvl_idx = tctx.lvl_idx + 1;
    let next_lvl_id = tctx.level_defs.get(next_lvl_idx).map_or(
        problem::objective::LevelId::new(u32::try_from(next_lvl_idx).unwrap_or(0)),
        |(id, _)| *id,
    );
    let next_level_policy = policy_for_level(tctx.mip_policy, tctx.level_overrides, next_lvl_id);
    let next_lex_pol = &next_level_policy.search.lex_hold;
    let installed_parent_lim = hold_table
        .exact_holds_for_component(0, next_lvl_idx)
        .into_iter()
        .find(|(id, _)| *id == tctx.lvl_id)
        .map(|(_, lim)| lim);
    let mut trans_clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        next_level_policy.execution.family_weights(),
    );
    let can_split_next = !hold_table.has_dropped()
        && can_auto_split_from(
            tctx.problem,
            tctx.level_defs,
            next_level_policy,
            next_lvl_idx,
        );
    let single_block_mode = blocks.len() == 1;
    let mut next_blocks = Vec::with_capacity(blocks.len());
    let mut pending_infeasible = false;

    for mut block in blocks {
        if let Some(resumable) = block.resumable.take() {
            resumable.extract_working_tables(&mut block.working, &mut block.cached_reduced);
        }
        let level_postsolve = block
            .cached_reduced
            .as_ref()
            .map(|cached| Arc::clone(&cached.ctx.problems.postsolve))
            .or_else(|| block.last_postsolve.clone());
        let postsolve_is_identity = level_postsolve.as_ref().is_none_or(|ps| ps.is_identity());
        block.cached_reduced = None;
        let next_limit = if single_block_mode {
            installed_parent_lim
                .as_ref()
                .map(|lim| lim - &number::Rational::from(tctx.fixed_offset_here))
        } else if !matches!(tctx.kind, holds::HoldKind::Dropped) && block.settled_optimal {
            block.last_reading.clone()
        } else {
            None
        };
        if let Some(ref block_lim) = next_limit {
            set_local_hold(&mut block.local_exact_holds, tctx.lvl_id, block_lim.clone());
        }

        let exact_hold_satisfied = tctx.level_all_optimal
            && !hold_table.has_dropped()
            && block.settled_optimal
            && if single_block_mode {
                matches!(tctx.lvl_def.rule(), problem::objective::HoldRule::Exact)
                    || matches!(
                        (&installed_parent_lim, tctx.comb_inc),
                        (Some(lim), Some(opt)) if lim <= opt
                    )
            } else {
                true
            };

        let face_fixings = if !hold_table.has_dropped()
            && let Some(ref reading) = block.last_reading
            && block.settled_optimal
        {
            holds_apply::extract_optimal_face_fixings(holds_apply::FaceExtractionInput {
                problem: &block.working.current_problem,
                active_level: tctx.lvl_id,
                exact_hold_satisfied,
                postsolve: block.last_postsolve.as_deref(),
                safe_rc: block.last_reduced_costs.as_ref(),
                incumbent: reading,
            })
        } else {
            Vec::new()
        };

        if !postsolve_is_identity {
            let ps_ref = level_postsolve.as_deref();
            if !ps_ref.is_some_and(coordinator::is_column_identity) {
                block.working.carried_basis = None;
            }
            block.working.carried_pseudocosts =
                block
                    .working
                    .carried_pseudocosts
                    .take()
                    .and_then(|pending| {
                        let ps = ps_ref?;
                        if ps.is_identity() {
                            Some(pending)
                        } else {
                            coordinator::remap_pending_pseudocosts(pending, |col| {
                                ps.unmerged_original_column(col)
                            })
                        }
                    });
            block.working.carried_fixings =
                map_fixings_to_working(&block.working.carried_fixings, ps_ref);
            block.working.carried_clauses =
                conflict::ConflictStore::from_policy(&next_level_policy.kernel);
            block.working.carried_cuts = pool::CutPool::with_capacity(
                usize::try_from(next_level_policy.cuts.pool_capacity.get()).unwrap_or(4_096),
            );
        }
        block
            .working
            .filter_for_next_level(next_lvl_id, hold_table, next_lex_pol);

        if can_split_next {
            // Apply ONLY face fixings and prior column tightenings onto the hold-free
            // `base_problem` before splitting so dense objective hold rows never couple
            // independent components; lower `local_exact_holds` onto children afterward.
            let split_fixings = collect_split_face_fixings(
                &block.working.base_problem,
                &block.working.current_problem,
                &face_fixings,
            );
            let base_ok = match holds_apply::apply_exact_holds_and_face_fixings(
                &block.working.base_problem,
                &[],
                &split_fixings,
                next_lvl_id,
                &mut trans_clk,
            )? {
                holds_apply::HoldApplyOutcome::Applied(rebuilt) => {
                    block.working.base_problem = *rebuilt;
                    true
                }
                holds_apply::HoldApplyOutcome::Infeasible => false,
            };
            if !base_ok {
                pending_infeasible = true;
                next_blocks.push(block);
                continue;
            }

            let split_ctx = SplitContext {
                lvl_id: tctx.lvl_id,
                next_lvl_idx,
                exact_hold_satisfied,
                mip_policy: next_level_policy,
            };
            match try_split_block_after_level(
                block,
                &split_ctx,
                fixed_parent_cols,
                all_fixed_obj_offsets,
                &mut trans_clk,
            ) {
                SplitAction::Infeasible => {
                    pending_infeasible = true;
                }
                SplitAction::Unsplit(mut unsplit_block) => {
                    let consistent = unsplit_block.working.tighten_holds_with_fixings(
                        &unsplit_block.local_exact_holds,
                        &face_fixings,
                        next_lvl_id,
                        next_lex_pol,
                        &mut trans_clk,
                    )?;
                    if !consistent {
                        pending_infeasible = true;
                    }
                    next_blocks.push(*unsplit_block);
                }
                SplitAction::Children(children) => {
                    for mut child in children {
                        let consistent = child.working.tighten_holds_with_fixings(
                            &child.local_exact_holds,
                            &[],
                            next_lvl_id,
                            next_lex_pol,
                            &mut trans_clk,
                        )?;
                        if !consistent {
                            pending_infeasible = true;
                        }
                        next_blocks.push(child);
                    }
                }
            }
        } else {
            if !face_fixings.is_empty() {
                match holds_apply::apply_exact_holds_and_face_fixings(
                    &block.working.base_problem,
                    &[],
                    &face_fixings,
                    next_lvl_id,
                    &mut trans_clk,
                )? {
                    holds_apply::HoldApplyOutcome::Applied(rebuilt) => {
                        block.working.base_problem = *rebuilt;
                    }
                    holds_apply::HoldApplyOutcome::Infeasible => {
                        pending_infeasible = true;
                        next_blocks.push(block);
                        continue;
                    }
                }
            }
            let consistent = block.working.tighten_holds_with_fixings(
                &block.local_exact_holds,
                &face_fixings,
                next_lvl_id,
                next_lex_pol,
                &mut trans_clk,
            )?;
            if !consistent {
                pending_infeasible = true;
            }
            next_blocks.push(block);
        }
    }

    let trans_sub = merge_transition_clock(
        next_level_policy,
        &mut acc.cumulative_sub_ticks,
        &mut acc.cumulative_stats,
        trans_clk.take_delta(),
    );
    if trans_sub > 0 {
        acc.total_metrics
            .record_phase(metrics::Phase::RestartLexHandoff, trans_sub);
    }

    Ok(TransitionOutcome {
        blocks: next_blocks,
        pending_infeasible,
        trans_sub,
    })
}

#[cfg(test)]
mod tests {
    use milp_core::problem::{builder, objective};
    use milp_core::{clock, domain, problem};
    use milp_exact::number;
    use milp_heur as heur;
    use milp_model::kernel::metrics;
    use milp_model::policy;

    use super::{ActiveBlock, LevelAccumulators, TransitionContext, TransitionTables};
    use crate::holds;

    #[test]
    fn non_split_base_problem_infeasible_sets_pending_infeasible() {
        // Base problem enforces x + y >= 2 (binary), while working current_problem omits that
        // constraint so only the base_problem check in the non-split branch detects infeasibility.
        let mut base_b = builder::Builder::new();
        let x = base_b.add_binary().expect("x");
        let y = base_b.add_binary().expect("y");
        base_b
            .add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtLeast(2),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("c0");
        let l0 = base_b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1), (y, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l0");
        let _l1 = base_b
            .add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("l1");
        let base_prob = base_b.build().expect("base_prob");

        let mut cur_b = builder::Builder::new();
        let cx = cur_b.add_binary().expect("cx");
        let cy = cur_b.add_binary().expect("cy");
        let cobj0 = cur_b.objective(vec![(cx, 1), (cy, 1)]).expect("cobj0");
        let _ = cur_b
            .level(objective::Level::new(
                cobj0,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Earlier,
            ))
            .expect("cl0");
        let cobj1 = cur_b.objective(vec![(cx, 1)]).expect("cobj1");
        let _ = cur_b
            .level(objective::Level::new(
                cobj1,
                0,
                None,
                objective::HoldRule::exact(),
                None,
                objective::Position::Last,
            ))
            .expect("cl1");
        let cur_prob = cur_b.build().expect("cur_prob");

        let mut mip = policy::MipPolicy::default();
        mip.search.lex_hold.persistent_working_clone = policy::Switch::On;
        mip.search.epoch.component_decomposition = policy::Switch::Off;

        let mut working = holds::LexWorkingClone::new(base_prob.clone(), &mip);
        working.current_problem = cur_prob;

        let block = ActiveBlock {
            orig_col_map: None,
            working,
            warm_starts: Vec::new(),
            local_exact_holds: vec![(l0, number::Rational::zero())],
            last_postsolve: None,
            last_reduced_costs: None,
            last_reading: Some(number::Rational::zero()),
            cached_reduced: None,
            resumable: None,
            settled_optimal: true,
        };

        let level_defs: Vec<_> = base_prob
            .objectives()
            .levels()
            .map(|(id, lvl)| (id, *lvl))
            .collect();
        let (_, lvl_def) = *level_defs.first().expect("l0 def");
        let mut hold_table = holds::HoldTable::new(level_defs.len(), 1);
        let reading = number::Rational::zero();
        let kind = hold_table
            .install_level(
                0,
                lvl_def.rule(),
                holds::Combination::Sum,
                true,
                &[Some(reading.clone())],
                &mip.search.lex_hold,
            )
            .expect("install hold");

        let mut fixed_parent_cols = vec![None; 2];
        let mut all_fixed_obj_offsets = vec![0_i128; 2];
        let mut acc = LevelAccumulators {
            cumulative_sub_ticks: 0,
            cumulative_stats: clock::UnweightedStats::new([0; clock::CounterFamily::COUNT]),
            total_metrics: metrics::Metrics::new(),
            total_heur: heur::scheduler::HeurScheduler::from_heur_policy(&mip.heur),
            final_ray: None,
            final_opt: None,
            final_vipr_status: crate::ViprStatus::NotRequested,
            #[cfg(feature = "vipr")]
            final_vipr_proof: None,
            #[cfg(feature = "vipr")]
            level_vipr_proofs: Vec::new(),
        };

        let out = super::advance_blocks_to_next_level(
            &TransitionContext {
                problem: &base_prob,
                level_defs: &level_defs,
                mip_policy: &mip,
                level_overrides: &[],
                lvl_idx: 0,
                lvl_id: l0,
                lvl_def,
                fixed_offset_here: 0,
                level_all_optimal: true,
                kind,
                comb_inc: Some(&reading),
            },
            TransitionTables {
                blocks: vec![block],
                fixed_parent_cols: &mut fixed_parent_cols,
                all_fixed_obj_offsets: &mut all_fixed_obj_offsets,
                hold_table: &hold_table,
            },
            &mut acc,
        )
        .expect("transition succeeds");

        assert!(
            out.pending_infeasible,
            "non-split branch must set pending_infeasible when base_problem + face_fixings is infeasible"
        );
        assert_eq!(out.blocks.len(), 1);
    }
}
