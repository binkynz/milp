//! End-of-root cut purge, re-solve transitions, and monotone root dual-bound polishing.

use std::collections::BTreeMap;

use milp_core::{clock, row_origin};
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::aging;
use crate as search;
use crate::branch::{eval, state, store, trail};

pub(super) enum ExitPurgeOutcome {
    Continue,
    EarlyReturn(super::RootCutLoopOutcome),
}

pub(super) fn purge_basic_and_slack_root_cuts_at_exit(
    env: PurgeResolveEnv<'_>,
    lp: &mut session::LpSession,
    root_trail: &trail::BranchTrail,
    cut_pool: &mut pool::CutPool,
    state: &mut super::ResumableRootCutLoopState,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<ExitPurgeOutcome, search::SearchError> {
    if state.ledger.applied_order.is_empty() {
        return Ok(ExitPurgeOutcome::Continue);
    }
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    let lp_age = env.mip_policy.cuts.tail_off.stagnation_rounds.get().max(4);
    let dyn_statuses: BTreeMap<basis::DynamicRowId, basis::BasisStatus> =
        lp.dynamic_row_statuses().into_iter().collect();
    det_clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            state
                .ledger
                .applied_order
                .len()
                .saturating_add(dyn_statuses.len()),
        )
        .unwrap_or(u64::MAX),
    );

    let mut purge_ids: Vec<(basis::DynamicRowId, row_origin::RowRef)> = Vec::new();
    let mut kept_order = Vec::with_capacity(state.ledger.applied_order.len());
    let mut all_basic_only = true;
    for &(mark, dyn_id, rref) in &state.ledger.applied_order {
        let status = dyn_statuses.get(&dyn_id).copied();
        let is_basic = status == Some(basis::BasisStatus::Basic);
        let is_stale = cut_pool.entry(rref).is_none()
            || state.ledger.slack_streaks.get(&rref).copied().unwrap_or(0) >= lp_age;
        if is_basic || is_stale {
            if !is_basic {
                all_basic_only = false;
            }
            purge_ids.push((dyn_id, rref));
        } else {
            kept_order.push((mark, dyn_id, rref));
        }
    }

    if purge_ids.is_empty() {
        return Ok(ExitPurgeOutcome::Continue);
    }

    let ids_only: Vec<basis::DynamicRowId> = purge_ids.iter().map(|&(id, _)| id).collect();
    let mark_before = lp.dynamic_cut_mark();
    lp.deactivate_dynamic_cuts(&ids_only)?;
    let compacted = lp.dynamic_cut_mark() < mark_before;
    state.ledger.applied_order = kept_order;
    for (dyn_id, rref) in purge_ids {
        state.ledger.applied_dyn_rows.remove(&dyn_id);
        state.ledger.slack_streaks.remove(&rref);
        cut_pool.mark_dormant(rref);
    }
    if compacted {
        aging::reapply_trail_fixings_to_lp(&env.ctx.problems.problem, root_trail, lp)?;
        aging::resync_ledger(lp, cut_pool, &mut state.ledger, det_clock);
    }

    if !all_basic_only || compacted || state.last_primals.is_none() {
        state.last_primals = None;
        match resolve_after_purge(
            env,
            lp,
            &mut state.root_node,
            (det_clock, global_clock, delta, cancel),
        )? {
            PurgeResolveResult::StopOrClose(outcome) => {
                return Ok(ExitPurgeOutcome::EarlyReturn(outcome));
            }
            PurgeResolveResult::StopCutting => {}
            PurgeResolveResult::Resolved { primals, .. } => {
                if primals.is_some() {
                    state.last_primals = primals;
                }
            }
        }
    }

    Ok(ExitPurgeOutcome::Continue)
}

pub(super) enum PurgeResolveResult {
    StopOrClose(super::RootCutLoopOutcome),
    StopCutting,
    Resolved {
        primals: Option<Vec<f64>>,
        lp_work: u64,
    },
}

pub(crate) fn root_lp_request(
    mip_policy: &policy::MipPolicy,
    min_rows: usize,
    remaining_sub_ticks: Option<u64>,
) -> session::LpRequest {
    let base = session::LpRequest::from_policy(&mip_policy.lp_bridge);
    let unlimited_cap = policy::DetBudget::from_sub_ticks(u64::MAX / 4).sub_ticks();
    let cap_ticks = mip_policy
        .search
        .budgets
        .root_stage_cap
        .map_or(unlimited_cap, |cap| {
            cap.sub_ticks().max(base.work.sub_ticks())
        });
    let final_sub = remaining_sub_ticks.map_or(cap_ticks, |rem| cap_ticks.min(rem));
    let row_pivots = u32::try_from(
        min_rows
            .saturating_mul(mip_policy.lp_bridge.pivot_factor.get() as usize)
            .saturating_add(mip_policy.lp_bridge.pivot_floor.get() as usize),
    )
    .unwrap_or(u32::MAX)
    .max(mip_policy.lp_bridge.max_node_pivots.get());

    let mut lp_pol = mip_policy.lp_bridge;
    lp_pol.max_node_pivots = policy::PositiveCount::const_new(row_pivots);
    lp_pol.node_work_cap = policy::DetBudget::from_sub_ticks(final_sub.max(1));
    session::LpRequest::from_policy(&lp_pol).with_reduced_costs(policy::Switch::On)
}

pub(super) fn flush_clock_and_check(
    det_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
) -> clock::CheckOutcome {
    let clk_delta = det_clock.take_delta();
    if clk_delta.sub_ticks() > 0 {
        global_clock.merge_deltas([clk_delta]);
    }
    search::check_budget(mip_policy, global_clock, cancel)
}

pub(super) fn handle_cutoff_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    initial_incumbent: Option<&search::IncumbentRecord>,
    has_frac_lazy: bool,
    safe_bound: milp_simplex::bound::Safe,
) -> Option<super::RootCutLoopOutcome> {
    let exact_lb = ctx.objective.bound_from_safe(safe_bound.value());
    if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
        node.bound.lower = Some(exact_lb);
    }
    if !has_frac_lazy
        && let Some(inc) = initial_incumbent
        && node
            .bound
            .lower
            .as_ref()
            .is_some_and(|b| *b >= inc.point.objective)
    {
        return Some(super::RootCutLoopOutcome::Optimal {
            incumbent: inc.clone(),
            dual_bound: node
                .bound
                .lower
                .clone()
                .unwrap_or_else(|| inc.point.objective.clone()),
            reduced_costs: None,
        });
    }

    None
}

pub(super) fn handle_unsolved_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    cause: milp_simplex::solve::Cause,
    bound: Option<milp_simplex::bound::Safe>,
    global_check: clock::CheckOutcome,
) -> Option<super::RootCutLoopOutcome> {
    if let Some(sb) = bound {
        let exact_lb = ctx.objective.bound_from_safe(sb.value());
        if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
            node.bound.lower = Some(exact_lb);
        }
    }
    if cause == milp_simplex::solve::Cause::Cancelled {
        return Some(super::RootCutLoopOutcome::Stopped {
            reason: clock::StopReason::Cancelled,
            best_dual_bound: node.bound.lower.clone(),
            state: None,
        });
    }
    if let clock::CheckOutcome::Stop(reason) = global_check {
        return Some(super::RootCutLoopOutcome::Stopped {
            reason,
            best_dual_bound: node.bound.lower.clone(),
            state: None,
        });
    }

    None
}

pub(super) struct PurgeResolveEnv<'a> {
    pub(super) ctx: &'a state::LevelContext,
    pub(super) mip_policy: &'a policy::MipPolicy,
    pub(super) initial_incumbent: Option<&'a search::IncumbentRecord>,
    pub(super) has_frac_lazy: bool,
}

pub(super) fn classify_purge_infeasible(verified: bool) -> PurgeResolveResult {
    if verified {
        PurgeResolveResult::StopOrClose(super::RootCutLoopOutcome::Infeasible)
    } else {
        PurgeResolveResult::StopCutting
    }
}

/// Never drops an LP outcome after purging cuts (`resolve_after_purge`); preserves infeasibility,
/// improved safe dual bounds, and deterministic stops cleanly.
pub(super) fn resolve_after_purge(
    env: PurgeResolveEnv<'_>,
    lp: &mut session::LpSession,
    node: &mut store::StoredNode,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<PurgeResolveResult, search::SearchError> {
    let PurgeResolveEnv {
        ctx,
        mip_policy,
        initial_incumbent,
        has_frac_lazy,
    } = env;
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    if let clock::CheckOutcome::Stop(reason) =
        flush_clock_and_check(det_clock, global_clock, mip_policy, cancel)
    {
        return Ok(PurgeResolveResult::StopOrClose(
            super::RootCutLoopOutcome::Stopped {
                reason,
                best_dual_bound: node.bound.lower.clone(),
                state: None,
            },
        ));
    }
    let t_before = det_clock.spent_sub_ticks();
    let req = root_lp_request(
        mip_policy,
        ctx.problems.problem.constraints().len(),
        search::remaining_work_sub_ticks(mip_policy, global_clock),
    );
    let outcome = lp.solve(req, cancel, det_clock)?;
    delta.lp_solves = delta.lp_solves.saturating_add(1);
    delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
    let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_before);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
    let check = flush_clock_and_check(det_clock, global_clock, mip_policy, cancel);

    match outcome {
        session::LpOutcome::Infeasible { verified, .. } => Ok(classify_purge_infeasible(verified)),
        session::LpOutcome::Cutoff { safe_bound } => {
            if let Some(res) =
                handle_cutoff_outcome(ctx, node, initial_incumbent, has_frac_lazy, safe_bound)
            {
                return Ok(PurgeResolveResult::StopOrClose(res));
            }
            Ok(PurgeResolveResult::StopCutting)
        }
        session::LpOutcome::Optimal {
            safe_bound, primal, ..
        } => {
            if let Some(sb) = safe_bound {
                let exact_lb = ctx.objective.bound_from_safe(sb.value());
                if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
                    node.bound.lower = Some(exact_lb);
                }
            }
            if eval::polish::should_polish_dual_bound(
                mip_policy.cert.mode,
                initial_incumbent.map(|i| &i.point.objective),
                node.bound.lower.as_ref(),
            ) {
                polish_root_lp_dual_bound(
                    ctx,
                    mip_policy,
                    lp,
                    initial_incumbent.map(|i| &i.point.objective),
                    &mut node.bound.lower,
                    (det_clock, global_clock, delta),
                    cancel,
                );
            }
            if !has_frac_lazy
                && let Some(inc) = initial_incumbent
                && node
                    .bound
                    .lower
                    .as_ref()
                    .is_some_and(|lb| *lb >= inc.point.objective)
            {
                return Ok(PurgeResolveResult::StopOrClose(
                    super::RootCutLoopOutcome::Optimal {
                        incumbent: inc.clone(),
                        dual_bound: node
                            .bound
                            .lower
                            .clone()
                            .unwrap_or_else(|| inc.point.objective.clone()),
                        reduced_costs: lp.take_reduced_costs().map(Box::new),
                    },
                ));
            }
            Ok(PurgeResolveResult::Resolved {
                primals: Some(primal),
                lp_work: lp_delta,
            })
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            if let Some(res) = handle_unsolved_outcome(ctx, node, cause, bound, check) {
                return Ok(PurgeResolveResult::StopOrClose(res));
            }
            Ok(PurgeResolveResult::StopCutting)
        }
    }
}

pub(crate) fn polish_root_lp_dual_bound(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    incumbent: Option<&number::Rational>,
    root_lb: &mut Option<number::Rational>,
    clock_ctx: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
    ),
    cancel: Option<&clock::CancelToken>,
) {
    if !eval::polish::should_polish_dual_bound(mip_policy.cert.mode, incumbent, root_lb.as_ref()) {
        return;
    }
    let (det_clock, global_clock, delta) = clock_ctx;
    let Some(frame_cap) = search::remaining_work_sub_ticks(mip_policy, global_clock)
        .map_or(Some(u64::MAX / 2), |rem| (rem > 0).then_some(rem))
    else {
        return;
    };
    let before = det_clock.spent_sub_ticks();
    let mut frame = det_clock.push_stop_frame_sub_ticks(frame_cap);
    let pol = eval::polish::polish_optimal_dual_bound(
        lp,
        eval::polish::DualPolishRequest {
            ctx,
            certified: mip_policy.cert.mode,
            incumbent,
            current_lb: root_lb.as_ref(),
            cancel,
        },
        frame.clock_mut(),
    );
    let _ = frame.finish();
    let spent = det_clock.spent_sub_ticks().saturating_sub(before);
    if spent > 0 {
        delta.add_phase_sub_ticks(metrics::Phase::RootLp, spent);
        delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(spent);
        let d = det_clock.take_delta();
        global_clock.merge_deltas([d]);
    }
    pol.apply_monotone(root_lb);
}
