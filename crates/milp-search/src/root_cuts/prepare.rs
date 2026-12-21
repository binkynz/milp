//! Deferred purge cleanup and pre-separation LP primal solve for the root cut loop.

use milp_core::clock;
use milp_cuts::pool::select as pool_select;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;

use super::aging;
use super::phase;
use super::purge;
use crate as search;
use crate::branch::eval;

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

    let prob = &lctx.ctx.problems.problem;
    state.sync_phase = phase::RootCutSyncPhase::Steady;
    let (_, dyn_nnz_now, dyn_slots_now) = muts.lp.dynamic_cut_footprint();
    if dyn_slots_now > 0 {
        muts.det_clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(dyn_slots_now).unwrap_or(u64::MAX),
        );
    }
    let soft_nnz_cap = pool_select::active_cut_nnz_soft_cap(lctx.initial_nnz);
    let lp_age_override = if dyn_nnz_now >= soft_nnz_cap {
        Some(1_u32)
    } else {
        None
    };
    let (deactivated_in_lp, compacted) = aging::deactivate_stale_cuts_and_age_pool_with_age(
        lctx.mip_policy,
        muts.lp,
        muts.cut_pool,
        (
            &mut state.ledger.applied_dyn_rows,
            &mut state.ledger.applied_order,
            &mut state.ledger.slack_streaks,
        ),
        lp_age_override,
        muts.det_clock,
    )?;
    if compacted {
        aging::reapply_trail_fixings_to_lp(prob, muts.root_trail, muts.lp)?;
        state.sync_phase = phase::RootCutSyncPhase::PendingResyncAfterCompaction;
    }
    if deactivated_in_lp > 0 {
        state.last_primals = None;
        let prev_resync = matches!(
            state.sync_phase,
            phase::RootCutSyncPhase::PendingResyncAfterCompaction
        );
        match purge::resolve_after_purge(
            purge::PurgeResolveEnv {
                ctx: lctx.ctx,
                mip_policy: lctx.mip_policy,
                initial_incumbent: lctx.initial_incumbent,
                has_frac_lazy: lctx.has_frac_lazy,
            },
            muts.lp,
            &mut state.root_node,
            (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
        )? {
            purge::PurgeResolveResult::StopOrClose(super::RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound,
                ..
            }) => {
                return Ok(StepFlow::Return(super::RootCutLoopOutcome::Stopped {
                    reason,
                    best_dual_bound,
                    state: None,
                }));
            }
            purge::PurgeResolveResult::StopOrClose(outcome) => {
                return Ok(StepFlow::Return(outcome));
            }
            purge::PurgeResolveResult::StopCutting => return Ok(StepFlow::Break),
            purge::PurgeResolveResult::Resolved { primals, lp_work } => {
                let new_work = state
                    .sync_phase
                    .pending_purge_lp_work()
                    .saturating_add(lp_work);
                if primals.is_some() {
                    state.last_primals = primals;
                }
                if prev_resync {
                    aging::resync_ledger(muts.lp, muts.cut_pool, &mut state.ledger, muts.det_clock);
                }
                state.sync_phase = if new_work > 0 {
                    phase::RootCutSyncPhase::PendingPurge { lp_work: new_work }
                } else {
                    phase::RootCutSyncPhase::Steady
                };
            }
        }
    }

    Ok(StepFlow::Continue)
}

pub(super) fn ensure_lp_primals_step(
    lctx: &super::CutLoopCtx<'_>,
    muts: &mut super::CutLoopMut<'_>,
    state: &mut super::ResumableRootCutLoopState,
) -> Result<StepFlow, search::SearchError> {
    if state.last_primals.is_some() {
        return Ok(StepFlow::Continue);
    }

    let prob = &lctx.ctx.problems.problem;
    if let clock::CheckOutcome::Stop(reason) = purge::flush_clock_and_check(
        muts.det_clock,
        muts.global_clock,
        lctx.mip_policy,
        lctx.cancel,
    ) {
        let best_dual_bound = state.root_node.bound.lower.clone();
        return Ok(StepFlow::Return(super::RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound,
            state: None,
        }));
    }
    let t_init = muts.det_clock.spent_sub_ticks();
    let rem_init = search::remaining_work_sub_ticks(lctx.mip_policy, muts.global_clock);
    let req = purge::root_lp_request(lctx.mip_policy, prob.constraints().len(), None);
    let out = search::with_optional_stop_frame(muts.det_clock, rem_init, |active_clk| {
        muts.lp.solve(req, lctx.cancel, active_clk)
    })?;
    muts.delta.lp_solves = muts.delta.lp_solves.saturating_add(1);
    muts.delta.simplex_pivots = muts
        .delta
        .simplex_pivots
        .saturating_add(muts.lp.last_solve_pivots());
    let lp_delta = muts.det_clock.spent_sub_ticks().saturating_sub(t_init);
    muts.delta
        .add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    muts.delta.node_lp_sub_ticks = muts.delta.node_lp_sub_ticks.saturating_add(lp_delta);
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
        } => {
            if let Some(sb) = safe_bound {
                let lb = lctx.ctx.objective.bound_from_safe(sb.value());
                if state
                    .root_node
                    .bound
                    .lower
                    .as_ref()
                    .is_none_or(|old| lb > *old)
                {
                    state.root_node.bound.lower = Some(lb);
                }
            }
            if let Some(rc) = muts.lp.take_reduced_costs() {
                state.best_reduced_costs = Some(rc);
            }
            if eval::polish::should_polish_dual_bound(
                lctx.mip_policy.cert.mode,
                lctx.initial_incumbent.map(|i| &i.point.objective),
                state.root_node.bound.lower.as_ref(),
            ) {
                purge::polish_root_lp_dual_bound(
                    lctx.ctx,
                    lctx.mip_policy,
                    muts.lp,
                    lctx.initial_incumbent.map(|i| &i.point.objective),
                    &mut state.root_node.bound.lower,
                    (muts.det_clock, muts.global_clock, muts.delta),
                    lctx.cancel,
                );
            }
            if !lctx.has_frac_lazy
                && let Some(inc) = lctx.initial_incumbent
                && state
                    .root_node
                    .bound
                    .lower
                    .as_ref()
                    .is_some_and(|lb| *lb >= inc.point.objective)
            {
                return Ok(StepFlow::Return(super::RootCutLoopOutcome::Optimal {
                    incumbent: inc.clone(),
                    dual_bound: state
                        .root_node
                        .bound
                        .lower
                        .clone()
                        .unwrap_or_else(|| inc.point.objective.clone()),
                    reduced_costs: state.best_reduced_costs.take().map(Box::new),
                }));
            }
            state.last_primals = Some(primal);
            if matches!(
                state.sync_phase,
                phase::RootCutSyncPhase::PendingResyncAfterCompaction
            ) {
                state.sync_phase = phase::RootCutSyncPhase::Steady;
                aging::resync_ledger(muts.lp, muts.cut_pool, &mut state.ledger, muts.det_clock);
            }
            if let clock::CheckOutcome::Stop(reason) = check {
                let best_dual_bound = state.root_node.bound.lower.clone();
                return Ok(StepFlow::Return(super::RootCutLoopOutcome::Stopped {
                    reason,
                    best_dual_bound,
                    state: None,
                }));
            }
            Ok(StepFlow::Continue)
        }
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
