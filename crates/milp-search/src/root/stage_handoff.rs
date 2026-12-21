//! Stage 5 of Node 0: final root gap closure checks and frontier handoff to tree search.

use milp_core::{domain, problem, space};
use milp_cuts::pool;
use milp_model::policy;

use super::heur_pass;
use super::stage_cuts;
use crate as search;
use crate::branch::{reduced_costs, store, trail};

pub(super) fn run_stage_handoff(
    rctx: &super::RootStageCtx<'_>,
    rmut: &mut super::RootStageMut<'_>,
    entry: stage_cuts::Stage4Entry,
) -> Result<super::RootStageOutcome, search::SearchError> {
    let ctx = rctx.ctx;
    let mip_policy = rctx.mip_policy;
    let active_level = ctx.objective.active_level;

    let stage_cuts::Stage4Entry {
        before_lp_fixings,
        lowered,
        mut final_root_node,
        final_primals,
        root_basis,
        root_lb,
        root_rc_raw,
        zero_root_flags,
        mut suite_driver,
        warm_heur_basis: _,
        primary_lp_opt,
        resume: _,
    } = entry;

    if let Some(ref inc) = *rmut.best_incumbent
        && let Some(ref ray) = *rmut.candidate_ray
        && let Some(orig_ray) = heur_pass::try_certify_unbounded_at_incumbent(
            ctx,
            active_level,
            Some(ray),
            inc,
            rctx.held_levels,
            (mip_policy, rctx.cancel),
            (rmut.main_clk, rmut.global_clock),
        )
    {
        return Ok(super::RootStageOutcome::Unbounded {
            ray: Some(orig_ray),
            incumbent: Some(inc.clone()),
        });
    }

    // Check root gap closure after root heuristics without clearing wide-gap carried incumbents.
    if let (Some(lb), Some(inc)) = (&root_lb, rmut.best_incumbent.as_ref())
        && *lb >= inc.point.objective
        && !rctx.has_frac_lazy
    {
        return Ok(super::RootStageOutcome::Optimal {
            dual_bound: inc.point.objective.clone(),
            incumbent: inc.clone(),
            root_reduced_costs: heur_pass::build_safe_reduced_cost_table(
                ctx,
                root_rc_raw.as_ref(),
                rmut.fixings,
                &before_lp_fixings,
            ),
        });
    }

    let safe_rc_table = heur_pass::build_safe_reduced_cost_table(
        ctx,
        root_rc_raw.as_ref(),
        rmut.fixings,
        &before_lp_fixings,
    );

    final_root_node.bound.lower = root_lb.clone();
    final_root_node.payload.basis = root_basis.clone();
    for &(column, is_lower, value) in &before_lp_fixings {
        let side = if is_lower {
            domain::Side::Lower
        } else {
            domain::Side::Upper
        };
        final_root_node
            .payload
            .deltas
            .push(trail::PendingBoundDelta::new(
                column,
                side,
                value,
                trail::BoxOrigin::Exact,
            ));
    }
    let root_deltas: Vec<(problem::column::Id, domain::Side, i64)> = final_root_node
        .payload
        .deltas
        .iter()
        .map(|d| (d.column, d.side, d.value))
        .collect();
    if rmut.cut_pool.is_empty() && !before_lp_fixings.is_empty() {
        let promoted: Vec<reduced_costs::GlobalFixing> = before_lp_fixings
            .into_iter()
            .map(|(column, is_lower, value)| {
                let side = if is_lower {
                    domain::Side::Lower
                } else {
                    domain::Side::Upper
                };
                reduced_costs::GlobalFixing::new(column, side, value, ctx.objective.base_validity)
            })
            .collect();
        let _ = rmut.fixings.merge_fixings(&promoted);
    }

    let mut frontier = store::FrontierQueue::new(mip_policy.branch.node_selection);
    frontier.set_incumbent_present(if rmut.best_incumbent.is_some() {
        policy::Switch::On
    } else {
        policy::Switch::Off
    });
    frontier.push(final_root_node);

    let initial_worker0_lp = primary_lp_opt.map(|lp| {
        let worker_cuts: Vec<pool::WorkerCutRecord> = lp
            .active_dynamic_cut_refs()
            .into_iter()
            .flatten()
            .filter_map(|rref| {
                rmut.cut_pool.entry(rref).map(|entry| {
                    pool::WorkerCutRecord::active(pool::StampedRowRef::new(
                        entry.row_ref(),
                        entry.generation(),
                    ))
                })
            })
            .collect();
        (lp, worker_cuts)
    });

    let root_cuts: Vec<(pool::StampedRowRef, milp_model::kernel::cut::Cut)> = initial_worker0_lp
        .as_ref()
        .map(|(_, recs)| {
            recs.iter()
                .filter(|r| !r.deactivated)
                .filter_map(|r| {
                    rmut.cut_pool
                        .entry(r.stamped.row_ref)
                        .filter(|e| {
                            e.generation() == r.stamped.generation
                                && e.cut().validity().region() == space::validity::Region::Global
                        })
                        .map(|e| (r.stamped, e.cut().clone()))
                })
                .collect()
        })
        .unwrap_or_default();

    Ok(super::RootStageOutcome::ReadyForTree(Box::new(
        super::RootReadyState {
            model: super::types::RootModelState {
                lowered,
                root_basis,
                root_primals: final_primals,
                root_reduced_costs: safe_rc_table,
            },
            frontier,
            bounds: super::types::RootPrimalDual {
                best_dual_bound: root_lb,
                incumbent: rmut.best_incumbent.take(),
                verified_incumbents: std::mem::take(rmut.verified_incumbents),
                candidate_ray: rmut.candidate_ray.take(),
            },
            handoff: super::types::RootTreeHandoff {
                zero_root_flags,
                root_deltas,
                root_cuts,
                initial_worker0_lp,
            },
            completion: suite_driver.take_completion_account(),
        },
    )))
}
