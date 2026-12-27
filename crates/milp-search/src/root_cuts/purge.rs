//! End-of-root cut purge, re-solve transitions, and monotone root dual-bound polishing.

use milp_core::clock;
use milp_cuts::pool;
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;
use milp_simplex::solve;

use super::aging;
use crate::branch::{eval, state, store, trail};
use crate::{self as search, clock_merge};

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
    if state.ledger.is_empty() {
        return Ok(ExitPurgeOutcome::Continue);
    }
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    let lp_age = env.mip_policy.cuts.tail_off.stagnation_rounds.get().max(4);
    let statuses = state.ledger.basis_statuses(lp, det_clock);
    let mut all_basic_only = true;
    let purged = state
        .ledger
        .deactivate_and_sync(lp, cut_pool, |row, pool| {
            let is_basic = statuses.get(&row.row_id).copied() == Some(basis::BasisStatus::Basic);
            let drop = is_basic || row.is_stale(pool, lp_age);
            all_basic_only &= is_basic || !drop;
            drop
        })?;
    if purged.dropped == 0 {
        return Ok(ExitPurgeOutcome::Continue);
    }
    if purged.compacted {
        aging::reapply_trail_fixings_to_lp(&env.ctx.problems.problem, root_trail, lp)?;
        state
            .ledger
            .resync_after_compaction(lp, cut_pool, det_clock);
    }

    if !all_basic_only || purged.compacted || state.last_primals.is_none() {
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
    clock_merge::merge_pending(det_clock, global_clock);
    search::check_budget(mip_policy, global_clock, cancel)
}

pub(super) fn handle_cutoff_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    initial_incumbent: Option<&search::IncumbentRecord>,
    has_frac_lazy: bool,
    safe_bound: milp_simplex::bound::Safe,
) -> Option<super::RootCutLoopOutcome> {
    raise_node_lower(ctx, node, safe_bound);
    let (incumbent, dual_bound) = closing_incumbent(node, initial_incumbent, has_frac_lazy)?;
    Some(super::RootCutLoopOutcome::Optimal {
        incumbent,
        dual_bound,
        reduced_costs: None,
    })
}

/// Raises the exact lower bound of `node` when the safe LP bound improves on it.
pub(super) fn raise_node_lower(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    safe_bound: milp_simplex::bound::Safe,
) {
    let exact_lb = ctx.objective.bound_from_safe(safe_bound.value());
    if node.bound.lower.as_ref().is_none_or(|old| exact_lb > *old) {
        node.bound.lower = Some(exact_lb);
    }
}

/// Returns the incumbent and the node bound that proves it optimal, if it does.
pub(super) fn closing_incumbent(
    node: &store::StoredNode,
    initial_incumbent: Option<&search::IncumbentRecord>,
    has_frac_lazy: bool,
) -> Option<(search::IncumbentRecord, number::Rational)> {
    if has_frac_lazy {
        return None;
    }
    let inc = initial_incumbent?;
    let lower = node.bound.lower.as_ref()?;
    (*lower >= inc.point.objective).then(|| (inc.clone(), lower.clone()))
}

pub(super) fn handle_unsolved_outcome(
    ctx: &state::LevelContext,
    node: &mut store::StoredNode,
    cause: solve::Cause,
    bound: Option<milp_simplex::bound::Safe>,
    global_check: clock::CheckOutcome,
) -> Option<super::RootCutLoopOutcome> {
    if let Some(sb) = bound {
        raise_node_lower(ctx, node, sb);
    }
    if cause == solve::Cause::Cancelled {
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
    let (outcome, lp_delta) = solve_root_lp(
        ctx,
        mip_policy,
        lp,
        (det_clock, global_clock, delta, cancel),
    )?;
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
                raise_node_lower(ctx, node, sb);
            }
            polish_root_lp_dual_bound(
                ctx,
                mip_policy,
                lp,
                initial_incumbent.map(|i| &i.point.objective),
                &mut node.bound.lower,
                (det_clock, global_clock, delta),
                cancel,
            );
            if let Some((incumbent, dual_bound)) =
                closing_incumbent(node, initial_incumbent, has_frac_lazy)
            {
                return Ok(PurgeResolveResult::StopOrClose(
                    super::RootCutLoopOutcome::Optimal {
                        incumbent,
                        dual_bound,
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

/// Solves the root LP within the remaining global work, charges the solve to `delta`, and returns
/// its outcome with the work it took. Merging the clocks is left to the caller.
pub(super) fn solve_root_lp(
    ctx: &state::LevelContext,
    mip_policy: &policy::MipPolicy,
    lp: &mut session::LpSession,
    clock_ctx: (
        &mut clock::DetClock,
        &clock::GlobalClock,
        &mut metrics::MetricsDelta,
        Option<&clock::CancelToken>,
    ),
) -> Result<(session::LpOutcome, u64), search::SearchError> {
    let (det_clock, global_clock, delta, cancel) = clock_ctx;
    let t_before = det_clock.spent_sub_ticks();
    let rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let req = root_lp_request(mip_policy, ctx.problems.problem.constraints().len(), None);
    let outcome = det_clock
        .run_with_stop(rem, clock::ZeroStop::FloorToOne, |active_clk| {
            solve_or_repair(lp, req, delta, cancel, active_clk)
        })
        .value?;
    let lp_work = det_clock.spent_sub_ticks().saturating_sub(t_before);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_work);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_work);

    Ok((outcome, lp_work))
}

/// Solves the LP, and once more from a strict pass when the vertex it reached failed only the final
/// reduced-cost check, counting every solve in `delta`.
///
/// Such a vertex is usually a pivot from optimal but leaves no iterate to separate, so without the
/// repair one rounding error would end the cut loop. A failed repair keeps the first outcome, whose
/// safe bound still holds.
fn solve_or_repair(
    lp: &mut session::LpSession,
    req: session::LpRequest,
    delta: &mut metrics::MetricsDelta,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<session::LpOutcome, session::SessionError> {
    let mut count = |lp: &session::LpSession| {
        delta.lp_solves = delta.lp_solves.saturating_add(1);
        delta.simplex_pivots = delta.simplex_pivots.saturating_add(lp.last_solve_pivots());
    };
    let first = lp.solve(req, cancel, clock)?;
    count(lp);
    if !failed_dual_check(&first) {
        return Ok(first);
    }

    // The base policy confirms the strict basis, which comes back unsettled.
    let _strict = lp.solve_warm_strict(req, cancel, clock)?;
    count(lp);
    let repaired = lp.solve(req, cancel, clock)?;
    count(lp);

    Ok(match repaired {
        session::LpOutcome::Unsolved { .. }
        | session::LpOutcome::Infeasible {
            verified: false, ..
        } => first,
        settled => settled,
    })
}

/// Whether the solve stopped because its final vertex failed the reduced-cost check.
const fn failed_dual_check(outcome: &session::LpOutcome) -> bool {
    matches!(
        outcome,
        session::LpOutcome::Unsolved {
            cause: solve::Cause::Numerical(solve::Trouble::Dual),
            ..
        }
    )
}

/// Polishes the root dual bound within the remaining global work when it can still close the gap.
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
        global_clock.absorb(det_clock);
    }
    pol.apply_monotone(root_lb);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_core::space::validity;
    use milp_cuts::control as scheduler;
    use milp_cuts::pool;
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use super::super::{ledger, phase, prepare, resolve_step};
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
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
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
                empty_opening_work: 0,
            },
            sync_phase: phase::RootCutSyncPhase::Steady,
            best_reduced_costs: None,
            ledger: ledger::RootCutLedger::default(),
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
        global_clock.absorb(&mut seed_clk);
        let lctx = super::super::CutLoopCtx {
            ctx: &ctx,
            mip_policy: &mip,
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

    #[test]
    fn deferred_purge_resyncs_ledger_after_compaction_even_on_early_exit() {
        let mut mb = builder::Builder::new();
        let n = 48_usize;
        let cols: Vec<_> = (0..n).map(|_| mb.add_binary().expect("x")).collect();
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            cols.iter().map(|&c| (c, 1)).collect::<Vec<_>>(),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = state::LevelContext::new(bundle, 0, None).unwrap();
        let mut mip = policy::MipPolicy::default();
        mip.search.cut_loop.defer_purge_to_next_round = policy::Switch::On;
        let mut lp = session::LpSession::from_problem(&prob, mip.lp_bridge).expect("lp");
        let mut root_trail = trail::BranchTrail::from_model(&ctx.problems.kernel_model);
        let mut cut_pool = pool::CutPool::with_capacity(n);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut node_allocator = store::NodeAllocator::new(0, 1);
        let root_node = store::StoredNode::root(node_allocator.next_id(), 0);
        let mut ledger_state = ledger::RootCutLedger::default();
        let proof = milp_model::kernel::cut_proof::CutProof::combined(
            validity::ValidityGuard::from_authorized(prob.validity(), false),
            milp_model::kernel::cut_proof::CombinedProof::new(
                Vec::new(),
                Vec::new(),
                1,
                milp_model::kernel::cut_proof::RoundMode::Exact,
            ),
        );
        let mut stale_ids = std::collections::BTreeSet::new();
        for (idx, &col) in cols.iter().enumerate() {
            let c = milp_model::kernel::cut::Cut::new(
                milp_model::kernel::cut::SeparatorSlot::Mir,
                vec![(col, 1)],
                1,
                proof.clone(),
            )
            .expect("cut");
            let stamped = cut_pool.insert(c).expect("insert");
            let row_id = lp
                .append_integer_row(&[(col, 1)], domain::Range::AtMost(1))
                .expect("append");
            lp.set_dynamic_cut_ref(row_id, stamped);
            cut_pool.mark_active(stamped.row_ref);
            ledger_state.track(row_id, stamped);
            if idx % 2 == 0 {
                stale_ids.insert(row_id);
            }
        }
        // Mark half of the rows evicted in the pool so deferred purge drops them and compacts.
        let evict_refs: Vec<_> = ledger_state
            .live_entries(&cut_pool)
            .into_iter()
            .filter_map(|(row_id, entry)| stale_ids.contains(&row_id).then_some(entry.row_ref()))
            .collect();
        for rref in evict_refs {
            assert!(cut_pool.remove(rref).is_some());
        }

        let mut st = Box::new(super::super::ResumableRootCutLoopState {
            root_node,
            last_primals: None,
            controller: scheduler::CutLoopController::new(
                mip.cuts,
                scheduler::ContextMode::Root,
                1,
                n,
                1_000,
                None,
            ),
            counters: phase::RootCutCounters {
                max_rounds: 4,
                rounds_done: 0,
                applied_refs_total: n,
                lazy_rounds_done: 0,
                empty_opening_work: 0,
            },
            sync_phase: phase::RootCutSyncPhase::PendingPurge { lp_work: 0 },
            best_reduced_costs: None,
            ledger: ledger_state,
        });
        let cancel = clock::CancelToken::new();
        cancel.cancel();
        let lctx = super::super::CutLoopCtx {
            ctx: &ctx,
            mip_policy: &mip,
            initial_incumbent: None,
            exact_held: &[],
            has_frac_lazy: false,
            initial_nnz: n,
            max_lp_seed: 100,
            cancel: Some(&cancel),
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

        let flow = prepare::deferred_purge_step(&lctx, &mut muts, &mut st).expect("deferred purge");
        assert!(matches!(
            flow,
            prepare::StepFlow::Return(super::super::RootCutLoopOutcome::Stopped {
                reason: clock::StopReason::Cancelled,
                ..
            })
        ));
        assert_eq!(st.ledger.len(), n / 2);
        let active = lp.active_dynamic_cut_rows();
        let live = st.ledger.live_entries(&cut_pool);
        assert_eq!(live.len(), n / 2);
        for (row_id, entry) in live {
            let lp_row = active
                .iter()
                .find(|r| r.row_id == row_id)
                .expect("compacted row id must match active LP row");
            assert_eq!(lp_row.terms, entry.cut().terms());
            assert_eq!(lp_row.range, domain::Range::AtMost(entry.cut().upper()));
        }
    }

    /// LP over four continuous columns that minimizes `costs`. Costs up to `2^37` next to costs of 1
    /// leave its final vertex outside the reduced-cost check, even after a strict pass.
    fn session_with_costs(costs: [i64; 4]) -> session::LpSession {
        let mut mb = builder::Builder::new();
        let [a, b, c, d] = [15_258_i64, 15_258, 1_953_125, 15_258].map(|upper| {
            mb.add_column(
                column::Column::bounded(0, upper, column::Integrality::Continuous).expect("column"),
            )
            .expect("column")
        });
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        mb.add_linear_domain(
            vec![
                (a, -1_992),
                (b, -374_162),
                (c, -1_673_464_629),
                (d, 4_782_807),
            ],
            domain::Range::AtMost(-222_674_401),
            origin,
        )
        .expect("mixed row");
        mb.add_linear_domain(vec![(c, 3)], domain::Range::AtMost(143_853_455), origin)
            .expect("capacity row");
        mb.add_level(
            objective::Sense::Minimize,
            [a, b, c, d].into_iter().zip(costs),
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("objective");

        session::LpSession::from_problem(
            &mb.build().expect("problem"),
            policy::MipPolicy::default().lp_bridge,
        )
        .expect("session")
    }

    fn solve_counted(
        lp: &mut session::LpSession,
        req: session::LpRequest,
    ) -> (session::LpOutcome, u64) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let mut delta = metrics::MetricsDelta::new();
        let outcome =
            super::solve_or_repair(lp, req, &mut delta, None, &mut clk).expect("no fault");
        (outcome, delta.lp_solves)
    }

    #[test]
    fn a_repair_that_fails_keeps_the_first_safe_bound() {
        let req = super::root_lp_request(&policy::MipPolicy::default(), 2, None);
        let costs = [4_294_967_296, -81_637, -1, 137_438_953_472];
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let first = session_with_costs(costs)
            .solve(req, None, &mut clk)
            .expect("no fault");
        assert!(super::failed_dual_check(&first), "{first:?}");
        let session::LpOutcome::Unsolved {
            bound: Some(first_bound),
            ..
        } = first
        else {
            panic!("expected a safe bound");
        };

        let (outcome, solves) = solve_counted(&mut session_with_costs(costs), req);
        let session::LpOutcome::Unsolved {
            bound: Some(kept), ..
        } = outcome
        else {
            panic!("expected the unsolved outcome, got {outcome:?}");
        };
        assert_eq!(kept.value(), first_bound.value());
        assert_eq!(solves, 3);
    }

    #[test]
    fn an_lp_that_solves_is_solved_once() {
        let req = super::root_lp_request(&policy::MipPolicy::default(), 2, None);
        let (outcome, solves) = solve_counted(&mut session_with_costs([4, -3, -1, 7]), req);
        assert!(matches!(outcome, session::LpOutcome::Optimal { .. }));
        assert_eq!(solves, 1);
    }
}
