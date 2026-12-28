//! Unit tests for the pass-2 resume of a paused presolved LP.

use milp_core::{clock, problem};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate::par_root::tests::fixtures;
use crate::root_cuts;

const BUDGET_STOP: session::LpOutcome = session::LpOutcome::Unsolved {
    cause: milp_simplex::solve::Cause::Budget,
    bound: None,
};

/// A root LP whose presolved LP is paused part way.
struct Paused {
    lp: session::LpSession,
    clk: clock::DetClock,
}

/// Outcome, metrics, and work of one pass 2.
struct Pass2 {
    solve: super::Pass2Solve,
    delta: metrics::MetricsDelta,
    spent: u64,
    still_pending: bool,
}

fn request(prob: &problem::Problem, cap: Option<u64>) -> session::LpRequest {
    let rows = prob.constraints().len();
    root_cuts::purge::root_lp_request(&policy::MipPolicy::default(), rows, cap)
}

/// Runs the warm start of `prob` with at most `work`; also returns the work of its LP presolve.
fn warm_start(prob: &problem::Problem, work: policy::DetBudget) -> (Paused, u64) {
    let mip_policy = policy::MipPolicy::default();
    let mut lp = session::LpSession::from_problem(prob, mip_policy.lp_bridge).expect("lp");
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let request = session::LpRequest {
        work,
        ..request(prob, None)
    };
    let warm = lp
        .presolve_warm_start(request, 0, None, &mut clk)
        .expect("warm start");

    (Paused { lp, clk }, warm.presolve_sub_ticks)
}

/// Pauses the presolved LP after `num` of `den` parts of its work.
fn pause_after(prob: &problem::Problem, num: u64, den: u64) -> Paused {
    let (full, presolve) = warm_start(prob, request(prob, None).work);
    let reduced = full.clk.spent_sub_ticks() - presolve;
    let work = policy::DetBudget::from_sub_ticks(presolve + (reduced * num / den).max(1));

    warm_start(prob, work).0
}

fn pass2(mut paused: Paused, request: session::LpRequest, rem: Option<u64>) -> Pass2 {
    let mut delta = metrics::MetricsDelta::new();
    let before = paused.clk.spent_sub_ticks();
    let solve = super::solve_pass2(
        &mut paused.lp,
        request,
        rem,
        None,
        &mut paused.clk,
        &mut delta,
    )
    .expect("pass 2");

    Pass2 {
        solve,
        delta,
        spent: paused.clk.spent_sub_ticks() - before,
        still_pending: paused.lp.has_pending_presolve_warm(),
    }
}

fn assert_same(a: &Pass2, b: &Pass2) {
    assert_eq!(a.solve.mode, b.solve.mode);
    assert_eq!(a.solve.outcome, b.solve.outcome);
    assert_eq!(a.delta.lp_solves, b.delta.lp_solves);
    assert_eq!(a.delta.simplex_pivots, b.delta.simplex_pivots);
    assert_eq!(a.spent, b.spent);
}

#[test]
fn opening_pass2_request_with_none_rem_is_prefix_deterministic_across_stop_limits() {
    let mip_policy = policy::MipPolicy::default();
    assert!(mip_policy.search.budgets.root_stage_cap.is_none());
    let prob = fixtures::coupled_blocks(8);
    let request = request(&prob, None);
    assert!(request.work.sub_ticks() >= u64::MAX / 4);
    let run = |rem| pass2(pause_after(&prob, 1, 2), request, rem);

    let free = run(None);
    assert!(!free.still_pending);
    let double = run(Some((free.spent * 2).max(1)));
    assert!(!double.still_pending);
    assert_same(&double, &free);

    let short = run(Some(1));
    assert!(!short.still_pending);
    assert_eq!(short.solve.outcome, BUDGET_STOP);
    assert_eq!(short.delta.lp_solves, 0);
}

#[test]
fn pass2_presolve_resume_reserves_tail_certifies_budget_stop_and_never_touches_expired_clock() {
    for blocks in [6_usize, 10, 14] {
        let prob = fixtures::coupled_blocks(blocks);
        let full = request(&prob, None);
        let num = (1..=3)
            .find(|&num| pause_after(&prob, num, 4).lp.has_pending_presolve_warm())
            .expect("the presolved LP must pause somewhere");
        let run = |request, rem| {
            let paused = pause_after(&prob, num, 4);
            assert!(paused.lp.has_pending_presolve_warm());
            let run = pass2(paused, request, rem);
            assert!(!run.still_pending);
            run
        };

        // Ample work settles the presolved LP and polishes the root LP.
        let settled = run(full, None);
        assert_eq!(settled.solve.mode, super::ResumeMode::ResumedActive);
        let session::LpOutcome::Optimal {
            safe_bound: Some(optimum),
            ..
        } = settled.solve.outcome
        else {
            panic!("blocks={blocks}: expected an optimal root LP");
        };
        let below_optimum = |bound: milp_exact::value::Value| {
            matches!(
                bound.compare(&optimum.value()),
                Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
            )
        };

        // The certification reserve costs nothing when the resume ends well within its work.
        let twice = session::LpRequest {
            work: policy::DetBudget::from_sub_ticks((settled.spent * 2).max(1)),
            ..full
        };
        assert_same(&run(twice, None), &settled);

        // A tight stop frame ends pass 2 before the root LP is touched, still certifying the
        // direct bound of the paused presolved iterate.
        let expired = run(request(&prob, Some(1)), Some(1));
        assert_eq!(expired.solve.outcome, BUDGET_STOP);
        assert_eq!(expired.delta.lp_solves, 0);
        match expired.solve.mode {
            super::ResumeMode::ResumedBudget(bound) => assert!(bound.is_none_or(below_optimum)),
            mode => assert_eq!(mode, super::ResumeMode::ResumedExpired),
        }

        // A pivot limit skips the polish and still certifies the lifted bound.
        let one_pivot = session::LpRequest {
            pivots: policy::PositiveCount::const_new(1),
            ..full
        };
        let limited = run(one_pivot, None);
        assert_eq!(limited.delta.lp_solves, 0);
        assert_eq!(limited.delta.simplex_pivots, 1);
        assert_eq!(limited.solve.outcome, BUDGET_STOP);
        assert!(limited.solve.steering_primals.is_some());
        let super::ResumeMode::ResumedBudget(Some(lifted)) = limited.solve.mode else {
            panic!("blocks={blocks}: got {:?}", limited.solve.mode);
        };
        assert!(below_optimum(lifted));

        // So does a work limit inside a stop frame, when the reserve is enough for it.
        let work_cap = (settled.spent / 2).max(16);
        let half = run(request(&prob, Some(work_cap)), Some(work_cap));
        assert_eq!(half.delta.lp_solves, 0);
        assert_eq!(half.solve.outcome, BUDGET_STOP);
        match half.solve.mode {
            super::ResumeMode::ResumedBudget(bound) => assert!(bound.is_none_or(below_optimum)),
            mode => assert_eq!(mode, super::ResumeMode::ResumedExpired),
        }

        // When `req.work` is unbounded and the outer stop frame expires mid-resume, pass 2 still
        // certifies the direct exact bound from the paused presolved iterate.
        assert!(full.work.sub_ticks() >= u64::MAX / 4);
        let expired_full = run(full, Some(work_cap));
        assert_eq!(expired_full.delta.lp_solves, 0);
        assert_eq!(expired_full.solve.outcome, BUDGET_STOP);
        assert!(expired_full.solve.steering_primals.is_some());
        let super::ResumeMode::ResumedBudget(Some(lifted)) = expired_full.solve.mode else {
            panic!(
                "blocks={blocks}: expected certified bound on expiry, got {:?}",
                expired_full.solve.mode
            );
        };
        assert!(below_optimum(lifted));
    }
}
