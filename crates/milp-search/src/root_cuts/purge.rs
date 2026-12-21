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
    let rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let req = root_lp_request(mip_policy, ctx.problems.problem.constraints().len(), None);
    let outcome = search::with_optional_stop_frame(det_clock, rem, |active_clk| {
        lp.solve(req, cancel, active_clk)
    })?;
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_cuts::control as scheduler;
    use milp_cuts::pool;
    use milp_model::kernel::{cert_policy, metrics};
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use super::super::{phase, prepare, resolve_step};
    use crate::branch::{reduced_costs, state, store, trail};

    fn sample_cut_loop_fixture(
        work_limit: Option<u64>,
    ) -> (
        state::LevelContext,
        policy::MipPolicy,
        session::LpSession,
        trail::BranchTrail,
        pool::CutPool,
        reduced_costs::GlobalFixingTable,
        clock::GlobalClock,
        clock::DetClock,
        metrics::MetricsDelta,
        store::NodeAllocator,
        super::super::ResumableRootCutLoopState,
    ) {
        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).expect("x"))
            .expect("x");
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Integer).expect("y"))
            .expect("y");
        mb.add_linear_domain(
            vec![(x, 2), (y, 3)],
            domain::Range::AtLeast(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None);
        let mut mip = policy::MipPolicy::default();
        mip.execution.work_limit = work_limit.map(policy::DetBudget::from_sub_ticks);
        let lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let cut_pool = pool::CutPool::with_capacity(8);
        let fixings = reduced_costs::GlobalFixingTable::new();
        let global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let det_clock = clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let delta = metrics::MetricsDelta::new();
        let mut node_allocator = store::NodeAllocator::new(0, 1);
        let root_node = store::StoredNode::root(node_allocator.next_id(), 0);
        let st = super::super::ResumableRootCutLoopState {
            root_node,
            last_primals: None,
            controller: scheduler::CutLoopController::new(
                mip.cuts,
                scheduler::ContextMode::Root,
                1,
                2,
                1_000,
                None,
            ),
            counters: phase::RootCutCounters {
                max_rounds: 4,
                rounds_done: 0,
                applied_refs_total: 0,
                lazy_rounds_done: 0,
            },
            sync_phase: phase::RootCutSyncPhase::Steady,
            best_reduced_costs: None,
            ledger: phase::AppliedCutLedger::default(),
        };
        (
            ctx,
            mip,
            lp,
            root_trail,
            cut_pool,
            fixings,
            global_clock,
            det_clock,
            delta,
            node_allocator,
            st,
        )
    }

    #[test]
    fn root_cuts_lp_steps_prefix_determinism_and_zero_post_stop_work() {
        // 1) `ensure_lp_primals_step` with zero remaining budget performs zero LP work.
        let (
            ctx,
            mip,
            mut lp,
            mut root_trail,
            mut cut_pool,
            mut fixings,
            mut global_clock,
            mut det_clock,
            mut delta,
            mut node_allocator,
            mut st,
        ) = sample_cut_loop_fixture(Some(1));
        let mut seed_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        seed_clk.record(clock::CounterFamily::Scan, 1);
        global_clock.merge_deltas([seed_clk.take_delta()]);
        let lctx = super::super::CutLoopCtx {
            ctx: &ctx,
            mip_policy: &mip,
            cert_pol: cert_policy::CertificationPolicy::from_policy(mip.cert),
            initial_incumbent: None,
            exact_held: &[],
            has_frac_lazy: false,
            initial_nnz: 2,
            max_lp_seed: 100,
            cancel: None,
        };
        let mut muts = super::super::CutLoopMut {
            lp: &mut lp,
            root_trail: &mut root_trail,
            cut_pool: &mut cut_pool,
            fixings: &mut fixings,
            global_clock: &mut global_clock,
            det_clock: &mut det_clock,
            delta: &mut delta,
            node_allocator: &mut node_allocator,
        };
        let flow0 = prepare::ensure_lp_primals_step(&lctx, &mut muts, &mut st).expect("step0");
        assert!(matches!(
            flow0,
            prepare::StepFlow::Return(super::super::RootCutLoopOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                ..
            })
        ));
        assert_eq!(muts.delta.lp_solves, 0);
        assert_eq!(muts.det_clock.spent_sub_ticks(), 0);

        // 2) `L1 < L2 < Unlimited` prefix determinism across `ensure_lp_primals_step`,
        //    `resolve_after_cuts_step`, and `resolve_after_purge`.
        let run_step_suite = |limit: Option<u64>| {
            let (
                ctx,
                mip,
                mut lp,
                mut root_trail,
                mut cut_pool,
                mut fixings,
                mut global_clock,
                mut det_clock,
                mut delta,
                mut node_allocator,
                mut st,
            ) = sample_cut_loop_fixture(limit);
            let lctx = super::super::CutLoopCtx {
                ctx: &ctx,
                mip_policy: &mip,
                cert_pol: cert_policy::CertificationPolicy::from_policy(mip.cert),
                initial_incumbent: None,
                exact_held: &[],
                has_frac_lazy: false,
                initial_nnz: 2,
                max_lp_seed: 100,
                cancel: None,
            };
            let mut muts = super::super::CutLoopMut {
                lp: &mut lp,
                root_trail: &mut root_trail,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                node_allocator: &mut node_allocator,
            };
            let f1 = prepare::ensure_lp_primals_step(&lctx, &mut muts, &mut st).expect("f1");
            if !matches!(f1, prepare::StepFlow::Continue) {
                return (
                    false,
                    matches!(
                        f1,
                        prepare::StepFlow::Return(super::super::RootCutLoopOutcome::Stopped {
                            reason: clock::StopReason::WorkLimit,
                            ..
                        })
                    ),
                    None,
                    None,
                    muts.delta.lp_solves,
                    muts.delta.simplex_pivots,
                    muts.global_clock.cumulative_sub_ticks(),
                );
            }
            let f2 = resolve_step::resolve_after_cuts_step(&lctx, &mut muts, &mut st, 1, 2, 1)
                .expect("f2");
            assert!(matches!(f2, prepare::StepFlow::Continue));
            let f3 = super::resolve_after_purge(
                super::PurgeResolveEnv {
                    ctx: lctx.ctx,
                    mip_policy: lctx.mip_policy,
                    initial_incumbent: lctx.initial_incumbent,
                    has_frac_lazy: lctx.has_frac_lazy,
                },
                muts.lp,
                &mut st.root_node,
                (muts.det_clock, muts.global_clock, muts.delta, lctx.cancel),
            )
            .expect("f3");
            assert!(matches!(f3, super::PurgeResolveResult::Resolved { .. }));
            (
                true,
                false,
                st.last_primals.clone(),
                st.root_node.bound.lower.clone(),
                muts.delta.lp_solves,
                muts.delta.simplex_pivots,
                muts.global_clock.cumulative_sub_ticks(),
            )
        };

        let unlim = run_step_suite(None);
        assert!(unlim.0);
        let l2 = unlim.6.saturating_mul(2).max(1);
        let bounded = run_step_suite(Some(l2));
        assert_eq!(bounded, unlim);

        let tight = run_step_suite(Some(1));
        assert!(!tight.0);
        assert!(tight.1);
    }
}
