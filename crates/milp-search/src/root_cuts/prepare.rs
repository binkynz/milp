//! Deferred purge cleanup and pre-separation LP primal solve for the root cut loop.

use milp_core::clock;
use milp_cuts::pool::select as pool_select;
use milp_model::lp_bridge::session;

use super::aging;
use super::phase;
use super::purge;
use crate as search;

pub(super) enum StepFlow {
    Continue,
    Break,
    Return(super::RootCutLoopOutcome),
}

pub(super) fn deferred_purge_step(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut Box<super::ResumableRootCutLoopState>,
) -> Result<StepFlow, search::SearchError> {
    if !(lctx
        .mip_policy
        .search
        .cut_loop
        .defer_purge_to_next_round
        .is_on()
        && matches!(
            state.sync_phase,
            phase::RootCutSyncPhase::PendingPurge { lp_work: 0 }
        ))
    {
        return Ok(StepFlow::Continue);
    }

    state.sync_phase = phase::RootCutSyncPhase::Steady;
    let (_, dyn_nnz_now, dyn_slots_now) = muts.lp.dynamic_cut_footprint();
    if dyn_slots_now > 0 {
        muts.det_clock.record_scan(dyn_slots_now);
    }
    let soft_nnz_cap = pool_select::active_cut_nnz_soft_cap(lctx.initial_nnz);
    let lp_age_override = if dyn_nnz_now >= soft_nnz_cap {
        Some(1_u32)
    } else {
        None
    };
    match purge_stale_cuts(lctx, muts, state, lp_age_override)? {
        None => {}
        Some(purge::PurgeResolveResult::StopOrClose(outcome)) => {
            return Ok(StepFlow::Return(outcome));
        }
        Some(purge::PurgeResolveResult::StopCutting) => return Ok(StepFlow::Break),
        Some(purge::PurgeResolveResult::Resolved { primals, lp_work }) => {
            let new_work = state
                .sync_phase
                .pending_purge_lp_work()
                .saturating_add(lp_work);
            if primals.is_some() {
                state.last_primals = primals;
            }
            state.sync_phase = if new_work > 0 {
                phase::RootCutSyncPhase::PendingPurge { lp_work: new_work }
            } else {
                phase::RootCutSyncPhase::Steady
            };
        }
    }

    Ok(StepFlow::Continue)
}

/// Deactivates stale cuts, ages the pool, and re-solves the LP when that dropped any row; `None`
/// when it kept them all.
pub(super) fn purge_stale_cuts(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    lp_age_override: Option<u32>,
) -> Result<Option<purge::PurgeResolveResult>, search::SearchError> {
    let deactivation = aging::deactivate_stale_cuts_and_age_pool(
        lctx.mip_policy,
        muts.lp,
        muts.cut_pool,
        &mut state.ledger,
        lp_age_override,
        muts.det_clock,
    )?;
    if deactivation.compacted {
        aging::reapply_trail_fixings_to_lp(&lctx.ctx.problems.problem, muts.root_trail, muts.lp)?;
        state
            .ledger
            .resync_after_compaction(muts.lp, muts.cut_pool, muts.det_clock);
    }
    if deactivation.dropped == 0 {
        return Ok(None);
    }

    state.last_primals = None;
    purge::resolve_after_purge(
        lctx.purge_env(),
        muts.lp,
        &mut state.root_node,
        (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
    )
    .map(Some)
}

/// Merges the pending work and returns the stop outcome once the budget is spent.
pub(super) fn stop_if_exhausted(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &super::ResumableRootCutLoopState,
) -> Option<super::RootCutLoopOutcome> {
    let clock::CheckOutcome::Stop(reason) = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    ) else {
        return None;
    };

    Some(super::RootCutLoopOutcome::Stopped {
        reason,
        best_dual_bound: state.root_node.bound.lower.clone(),
        state: None,
    })
}

pub(super) fn ensure_lp_primals_step(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
) -> Result<StepFlow, search::SearchError> {
    if state.last_primals.is_some() {
        return Ok(StepFlow::Continue);
    }

    if let Some(stopped) = stop_if_exhausted(lctx, muts, state) {
        return Ok(StepFlow::Return(stopped));
    }
    let (out, lp_delta) = purge::solve_root_lp(
        lctx.ctx,
        lctx.mip_policy,
        muts.lp,
        (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
    )?;
    if matches!(
        state.sync_phase,
        phase::RootCutSyncPhase::NeedsInitialReseed
    ) && lp_delta > 0
    {
        let anchor_lp = muts.lp.last_solve_anchor_sub_ticks(lp_delta);
        state
            .controller
            .seed_root_lp_work(anchor_lp.min(lctx.max_lp_seed).max(1));
        state.controller.anchor_total_work(anchor_lp);
        state.sync_phase = phase::RootCutSyncPhase::Steady;
    }
    let check = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    );
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            Ok(StepFlow::Return(super::RootCutLoopOutcome::Infeasible))
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => Ok(StepFlow::Break),
        session::LpOutcome::Cutoff { safe_bound } => {
            if let Some(outcome) = purge::handle_cutoff_outcome(
                lctx.ctx,
                &mut state.root_node,
                lctx.initial_incumbent,
                lctx.has_frac_lazy,
                safe_bound,
            ) {
                return Ok(StepFlow::Return(outcome));
            }
            Ok(StepFlow::Break)
        }
        session::LpOutcome::Optimal {
            safe_bound, primal, ..
        } => Ok(adopt_optimal(lctx, muts, state, safe_bound, primal, check)),
        session::LpOutcome::Unsolved { cause, bound } => {
            if state.last_primals.is_none() {
                state.last_primals = muts.lp.primal_iterate();
            }
            if let Some(outcome) =
                purge::handle_unsolved_outcome(lctx.ctx, &mut state.root_node, cause, bound, check)
            {
                return Ok(StepFlow::Return(outcome));
            }
            Ok(StepFlow::Break)
        }
    }
}

/// Takes over the bound, reduced costs, and point of an optimal root LP, ending the loop when the
/// incumbent is proven optimal or the budget is spent.
fn adopt_optimal(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
    safe_bound: Option<milp_simplex::bound::Safe>,
    primal: Vec<f64>,
    check: clock::CheckOutcome,
) -> StepFlow {
    if let Some(sb) = safe_bound {
        purge::raise_node_lower(lctx.ctx, &mut state.root_node, sb);
    }
    if let Some(rc) = muts.lp.take_reduced_costs() {
        state.best_reduced_costs = Some(rc);
    }
    purge::polish_root_lp_dual_bound(
        lctx.ctx,
        lctx.mip_policy,
        muts.lp,
        lctx.initial_incumbent.map(|i| &i.point.objective),
        &mut state.root_node.bound.lower,
        (muts.det_clock, muts.global_clock, muts.delta),
        lctx.cancel,
    );
    if let Some((incumbent, dual_bound)) =
        purge::closing_incumbent(&state.root_node, lctx.initial_incumbent, lctx.has_frac_lazy)
    {
        return StepFlow::Return(super::RootCutLoopOutcome::Optimal {
            incumbent,
            dual_bound,
            reduced_costs: state.best_reduced_costs.take().map(Box::new),
        });
    }
    state.last_primals = Some(primal);
    if let clock::CheckOutcome::Stop(reason) = check {
        return StepFlow::Return(super::RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound: state.root_node.bound.lower.clone(),
            state: None,
        });
    }

    StepFlow::Continue
}
