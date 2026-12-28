//! Runs that end in, or are shaped by, the sequential opening LP.

use std::sync::Arc;

use milp_core::problem::builder;
use milp_core::{clock, domain, exec, problem, proof};
use milp_cuts::pool;
use milp_heur::scheduler;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use super::fixtures;
use crate::branch::reduced_costs;
use crate::par_root::budgets;
use crate::{self as search, par_root};

#[test]
fn single_thread_par_root_records_the_pivots_of_the_opening_lp() {
    let ctx = fixtures::context(fixtures::covering_row(8, 7, |i| 2 + i % 3, |i| 3 + i % 5));
    let mip_policy = policy::MipPolicy::default();
    let run = fixtures::run_root(&ctx, &mip_policy, 1, None, &mut search::NullObserver);
    assert!(run.continues());
    assert!(run.delta.lp_solves >= 1);
    assert!(run.delta.simplex_pivots >= 1);
}

/// Blocks of one real and three binaries, with a singleton row and a parallel pair each so that
/// the root LP presolve finds reductions; also returns the sum of the objective.
fn reducible_blocks(n: usize) -> (problem::Problem, i64) {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                fixtures::add_real(&mut mb, 0, 10)
            } else {
                mb.add_binary().expect("x")
            }
        })
        .collect();
    for chunk in vars.chunks(4) {
        if let [c0, c1, c2, c3] = *chunk {
            fixtures::add_row(&mut mb, vec![(c0, 2)], domain::Range::AtMost(14));
            fixtures::add_row(
                &mut mb,
                vec![(c0, 1), (c1, 1), (c2, 1)],
                domain::Range::AtLeast(1),
            );
            fixtures::add_row(
                &mut mb,
                vec![(c1, 2), (c2, 2), (c3, 1)],
                domain::Range::AtLeast(1),
            );
        }
    }
    let need = i64::try_from(n / 3).expect("small");
    let all = vars.iter().map(|&v| (v, 1_i64)).collect();
    fixtures::add_row(&mut mb, all, domain::Range::AtLeast(need));
    let obj: Vec<_> = (0..).zip(&vars).map(|(i, &v)| (v, 2 + i % 7)).collect();
    let sum = obj.iter().map(|&(_, cost)| cost).sum();

    (fixtures::minimize(mb, obj), sum)
}

#[test]
fn par_root_preserves_l_vs_2l_prefix_determinism_with_presolve_warm_start_across_ladder() {
    for n in [8_usize, 16, 32] {
        let (prob, obj_sum) = reducible_blocks(n);
        let ctx = fixtures::context(prob);
        // Without an incumbent the opening LP is capped by a burst; with one it is not.
        for (with_inc, workers) in [(false, 1_u16), (true, 1), (false, 2)] {
            let case = format!("n={n} inc={with_inc} w={workers}");
            let run_with = |limit: Option<u64>| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
                let carried = with_inc.then(|| fixtures::all_ones(n, obj_sum));
                let mut events = fixtures::EventTimes::default();
                let run = fixtures::run_root(&ctx, &mip_policy, workers, carried, &mut events);
                (run, events)
            };

            let (free, free_events) = run_with(None);
            assert!(free.continues(), "{case}");
            let burst = budgets::ticks(if workers > 1 {
                budgets::ROUNDS_START_TICKS
            } else {
                budgets::SINGLE_THREAD_BURST_TICKS
            });
            assert!(policy::DetBudget::from_sub_ticks(free.work).sub_ticks() < burst);

            // Any limit the run fits in leaves it unchanged.
            for limit in [free.work.max(1), (free.work * 2).max(2)] {
                let (same, events) = run_with(Some(limit));
                assert_eq!(same.work, free.work, "{case}");
                assert_eq!(same.delta.lp_solves, free.delta.lp_solves, "{case}");
                assert_eq!(
                    same.delta.simplex_pivots, free.delta.simplex_pivots,
                    "{case}"
                );
                assert_eq!(events.bounds, free_events.bounds, "{case}");
            }

            // A limit that cuts the run short leaves a prefix of the run under twice that limit.
            assert!(free.work > 4);
            let half = policy::DetBudget::from_sub_ticks(free.work / 2).sub_ticks();
            let (short, short_events) = run_with(Some(half));
            let (long, long_events) = run_with(Some(half * 2));
            assert!(matches!(
                short.out,
                par_root::ParRootOutcome::Stopped { .. }
            ));
            assert!(short.work <= long.work, "{case}");
            assert!(short.delta.lp_solves <= free.delta.lp_solves, "{case}");
            assert!(long_events.bounds.starts_with(&short_events.bounds));
        }
    }
}

/// A path of covering rows next to one fixed column, which is too little for the LP presolve to
/// pay off; also returns the sum of the objective.
fn irreducible_path(n: usize) -> (problem::Problem, i64) {
    let mut mb = builder::Builder::new();
    let mut vars = vec![fixtures::add_real(&mut mb, 1, 1)];
    vars.extend((0..n).map(|_| mb.add_binary().expect("x")));
    for pair in vars.windows(2).skip(1) {
        if let [a, b] = *pair {
            fixtures::add_row(&mut mb, vec![(a, 2), (b, 3)], domain::Range::AtLeast(2));
        }
    }
    let obj: Vec<_> = (0..).zip(&vars).map(|(i, &v)| (v, 2 + i % 7)).collect();
    let sum = obj.iter().map(|&(_, cost)| cost).sum();

    (fixtures::minimize(mb, obj), sum)
}

#[test]
fn par_root_with_carried_incumbent_bounds_warm_start_and_certifies_stopped_dual_bound() {
    for n in [20_usize, 40, 80] {
        let (prob, obj_sum) = irreducible_path(n);
        let ctx = fixtures::context(prob);
        let run_with = |limit: Option<u64>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
            let carried = Some(fixtures::all_ones(n + 1, obj_sum));
            fixtures::run_root(&ctx, &mip_policy, 1, carried, &mut search::NullObserver)
        };

        let full = run_with(None);
        assert!(full.continues());

        // A limit inside the root LP must still leave a certified dual bound.
        let tight = run_with(Some((full.work * 2 / 3).max(1)));
        let bound = match tight.out {
            par_root::ParRootOutcome::Stopped {
                best_dual_bound, ..
            } => best_dual_bound,
            par_root::ParRootOutcome::ContinueToCuts(cont) => cont.safe_bound,
            _ => panic!("n={n}: the root LP is feasible and bounded"),
        };
        assert!(bound.is_some(), "n={n}");
    }
}

#[test]
fn par_root_pass1_work_limit_on_paused_presolved_lp_certifies_bound()
-> Result<(), Box<dyn std::error::Error>> {
    let (prob, _) = reducible_multi_pivot_lp(28, 280);
    let ctx = fixtures::context(prob);
    let mut mip_policy = make_policy();
    let rows = ctx.problems.problem.constraints().len();
    let burst = budgets::ticks(budgets::ROUNDS_START_TICKS);
    let warm_req = crate::root_cuts::purge::root_lp_request(&mip_policy, rows, Some(burst));
    let weights = mip_policy.execution.family_weights();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model)?);

    // Probe pass 1's exact warm-start request to place the work limit strictly inside the
    // reduced LP solve (after presolve, before `pause_for_steering`).
    let mut probe_lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    let mut probe_clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let probe =
        probe_lp.presolve_warm_start(warm_req, ctx.objective.active_slot, None, &mut probe_clk)?;
    assert_eq!(probe.status, session::PresolveWarmStatus::BudgetPaused);
    assert!(probe_lp.has_pending_presolve_warm());
    let warm_total = probe_clk.spent_sub_ticks();
    assert!(warm_total > probe.presolve_sub_ticks);
    let limit = probe.presolve_sub_ticks + (warm_total - probe.presolve_sub_ticks) / 2;

    let opt_policy = policy::MipPolicy::default();
    let opt_req = crate::root_cuts::purge::root_lp_request(&opt_policy, rows, None);
    let mut opt_lp = session::LpSession::from_lowered(lowered, opt_policy.lp_bridge);
    let mut opt_clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let session::LpOutcome::Optimal {
        safe_bound: Some(optimum),
        ..
    } = opt_lp.solve(opt_req, None, &mut opt_clk)?
    else {
        return Err("expected optimal reference root LP".into());
    };
    let optimum_bound = ctx.objective.bound_from_safe(optimum.value());

    mip_policy.execution.work_limit = Some(policy::DetBudget::from_sub_ticks(limit));
    let stopped = fixtures::run_root(&ctx, &mip_policy, 2, None, &mut search::NullObserver);
    let stopped_bound = match stopped.out {
        par_root::ParRootOutcome::Stopped {
            reason: clock::StopReason::WorkLimit,
            best_dual_bound: Some(bound),
            ..
        } => bound,
        par_root::ParRootOutcome::Stopped {
            reason,
            best_dual_bound,
            ..
        } => {
            return Err(format!(
                "expected WorkLimit stop with certified dual bound, got Stopped {{ reason: {reason:?}, best_dual_bound: {best_dual_bound:?} }}"
            )
            .into());
        }
        par_root::ParRootOutcome::Infeasible => {
            return Err("expected WorkLimit stop, got Infeasible".into());
        }
        par_root::ParRootOutcome::Unbounded { .. } => {
            return Err("expected WorkLimit stop, got Unbounded".into());
        }
        par_root::ParRootOutcome::ContinueToCuts(_) => {
            return Err("expected WorkLimit stop, got ContinueToCuts".into());
        }
    };
    assert!(!stopped.lp.has_pending_presolve_warm());
    assert_eq!(stopped.delta.lp_solves, 0);
    assert!(stopped.delta.simplex_pivots >= 1);
    assert!(stopped.delta.simplex_pivots < probe.red_pivots);
    assert!(stopped_bound <= optimum_bound);
    assert!(
        stopped.work > limit,
        "expected certification work past limit ({} <= {limit})",
        stopped.work
    );
    Ok(())
}

/// Continuous covering LP whose reduced core needs more pivots than `orig_rows + 1`, next to a
/// small reducible block so LP presolve shrinks the problem without solving it.
fn reducible_multi_pivot_lp(core_rows: usize, core_cols: usize) -> (problem::Problem, usize) {
    reducible_core_lp(core_rows, core_cols, false)
}

fn reducible_core_lp(
    core_rows: usize,
    core_cols: usize,
    equalities: bool,
) -> (problem::Problem, usize) {
    let mut mb = builder::Builder::new();
    let core: Vec<_> = (0..core_cols)
        .map(|_| fixtures::add_real(&mut mb, 0, 1))
        .collect();
    let mut obj: Vec<_> = core
        .iter()
        .enumerate()
        .map(|(j, &v)| {
            let modulus = if equalities { 251 } else { 29 };
            let stride = if equalities { 37 } else { 13 };
            (
                v,
                i64::try_from((j * stride + 7) % modulus + 1).expect("small"),
            )
        })
        .collect();
    for r in 0..core_rows {
        let mut terms = Vec::new();
        let mut total = 0_i64;
        for (j, &v) in core.iter().enumerate() {
            if (j * 7 + r * 3) % 5 < 3 {
                let coeff = i64::try_from((j * 11 + r * 5) % 9 + 1).expect("small");
                total += coeff;
                terms.push((v, coeff));
            }
        }
        let range = if equalities {
            domain::Range::Equal(total / 2)
        } else {
            domain::Range::AtLeast(total / 3)
        };
        fixtures::add_row(&mut mb, terms, range);
    }
    // Two reducible rows per block (singleton bound + implied-free equality) for >= 5% shrinkage.
    let reducible_blocks = 2_usize;
    for _ in 0..reducible_blocks {
        let x = fixtures::add_real(&mut mb, 0, 10);
        let free = fixtures::add_real(&mut mb, -50, 50);
        fixtures::add_row(&mut mb, vec![(x, 2)], domain::Range::AtMost(14));
        fixtures::add_row(&mut mb, vec![(free, 1), (x, 1)], domain::Range::Equal(8));
        obj.extend([(x, 4), (free, 1)]);
    }
    let total_cols = core_cols + reducible_blocks * 2;
    (fixtures::minimize(mb, obj), total_cols)
}

fn make_policy() -> policy::MipPolicy {
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.lp_bridge.pivot_factor = policy::PositiveCount::const_new(1);
    mip_policy.lp_bridge.pivot_floor = policy::PositiveCount::const_new(1);
    mip_policy.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(1);
    mip_policy.search.par_root.max_rounds = policy::PositiveCount::const_new(1);
    mip_policy
}

struct StageTrace {
    needs_pass2: bool,
    pending_after_pass1: bool,
    lp_solves_after_pass1: u64,
    pivots_after_pass1: u64,
    pass1_work: u64,
    pass1_lp: u64,
    pass2_work: Option<u64>,
    pass2_heur: Option<u64>,
    pass2_lp: Option<u64>,
    out: par_root::ParRootOutcome,
    lp: session::LpSession,
    delta: metrics::MetricsDelta,
    work: u64,
    events: fixtures::EventTimes,
}

fn run_staged(
    prob: problem::Problem,
    workers: u16,
    carried_incumbent: Option<search::IncumbentRecord>,
    work_limit: Option<u64>,
    stop_after_pass2: bool,
) -> StageTrace {
    let ctx = fixtures::context(prob);
    let mut mip_policy = make_policy();
    mip_policy.execution.work_limit = work_limit.map(policy::DetBudget::from_sub_ticks);

    let weights = mip_policy.execution.family_weights();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
    let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
    let mut global_clock = clock::GlobalClock::new(weights);
    let mut det_clock = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let mut delta = metrics::MetricsDelta::new();
    let mut cut_pool = pool::CutPool::with_capacity(16);
    let mut fixings = reduced_costs::GlobalFixingTable::new();
    let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    let mut heur_delta = scheduler::SchedulerDelta::new();
    let mut events = fixtures::EventTimes::default();
    let execution = exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("workers"));

    let request = par_root::ParRootRequest {
        ctx: &ctx,
        mip_policy: &mip_policy,
        execution: &execution,
        carried_incumbent,
        exact_held: &[],
        held_levels: proof::HeldLevels::AllEarlier,
        root_prop: None,
        cancel: None,
    };
    let mut targets = par_root::ParRootTargets {
        primary_lp: &mut lp,
        cut_pool: &mut cut_pool,
        fixings: &mut fixings,
        global_clock: &mut global_clock,
        det_clock: &mut det_clock,
        delta: &mut delta,
        heur_scheduler: &mut heur_scheduler,
        heur_delta: &mut heur_delta,
        observer: &mut events,
    };

    let par_root::OpeningStageOutcome::Ready(opening) =
        par_root::run_opening_stage(&request, &mut targets).expect("opening")
    else {
        panic!("expected opening stage to continue");
    };
    let needs_pass2 = opening.needs_pass2;
    let pending_after_pass1 = targets.primary_lp.has_pending_presolve_warm();
    let lp_solves_after_pass1 = targets.delta.lp_solves;
    let pivots_after_pass1 = targets.delta.simplex_pivots;
    let pass1_work = targets.global_clock.cumulative_sub_ticks();
    let pass1_lp = fixtures::phase_work(targets.delta, metrics::Phase::RootLp);

    let (mut pass2_work, mut pass2_heur, mut pass2_lp) = (None, None, None);
    let out = if stop_after_pass2 && needs_pass2 {
        match par_root::opening::run_opening_pass2(&request, &mut targets, None, opening.state)
            .expect("pass 2")
        {
            par_root::opening::OpeningOutcome::Done(out) => out,
            par_root::opening::OpeningOutcome::Continue(acc, _) => {
                par_root::ParRootOutcome::ContinueToCuts(acc.into_continuation())
            }
        }
    } else if needs_pass2 {
        match par_root::opening::run_opening_pass2(&request, &mut targets, None, opening.state)
            .expect("pass 2")
        {
            par_root::opening::OpeningOutcome::Done(out) => out,
            par_root::opening::OpeningOutcome::Continue(acc, _) => {
                pass2_work = Some(targets.global_clock.cumulative_sub_ticks());
                pass2_heur = Some(fixtures::phase_work(
                    targets.delta,
                    metrics::Phase::RootHeuristics,
                ));
                pass2_lp = Some(fixtures::phase_work(targets.delta, metrics::Phase::RootLp));
                if let clock::CheckOutcome::Stop(reason) =
                    search::check_budget(request.mip_policy, targets.global_clock, request.cancel)
                {
                    targets.primary_lp.discard_pending_presolve_warm();
                    acc.stopped(reason)
                } else {
                    targets.primary_lp.discard_pending_presolve_warm();
                    par_root::rounds::run_parallel_rounds(
                        &request,
                        &mut targets,
                        *acc,
                        usize::from(workers),
                    )
                    .expect("rounds")
                }
            }
        }
    } else {
        par_root::run_rounds_stage(&request, &mut targets, *opening, None).expect("rounds")
    };

    assert_eq!(targets.det_clock.take_delta().sub_ticks(), 0);
    let work = targets.global_clock.cumulative_sub_ticks();
    assert_eq!(work, targets.delta.phase_sub_ticks.iter().sum::<u64>());

    StageTrace {
        needs_pass2,
        pending_after_pass1,
        lp_solves_after_pass1,
        pivots_after_pass1,
        pass1_work,
        pass1_lp,
        pass2_work,
        pass2_heur,
        pass2_lp,
        out,
        lp,
        delta,
        work,
        events,
    }
}

#[test]
fn par_root_budget_paused_without_incumbent_preserves_pending_warm_for_pass2() {
    for (rows, cols) in [(28_usize, 280_usize), (36, 360)] {
        let (prob, _) = reducible_multi_pivot_lp(rows, cols);
        let run = run_staged(prob, 2, None, None, true);

        assert!(run.needs_pass2, "rows={rows} cols={cols}");
        assert!(
            run.pending_after_pass1,
            "rows={rows} cols={cols}: pass 1 must preserve the paused presolved LP for pass 2"
        );
        assert_eq!(run.lp_solves_after_pass1, 0, "rows={rows} cols={cols}");
        assert!(run.pivots_after_pass1 >= 1, "rows={rows} cols={cols}");

        // Asserted directly after pass 2, before any parallel round runs.
        assert!(matches!(
            run.out,
            par_root::ParRootOutcome::ContinueToCuts(_)
        ));
        assert!(
            !run.lp.has_pending_presolve_warm(),
            "rows={rows} cols={cols}"
        );
        assert!(
            run.lp.snapshot().carried_weights().is_some(),
            "rows={rows} cols={cols}: resuming a paused presolved LP must keep the edge weights"
        );
        assert!(fixtures::phase_work(&run.delta, metrics::Phase::RootLp) > 0);
        assert!(
            fixtures::phase_work(&run.delta, metrics::Phase::RootHeuristics) > 0,
            "rows={rows} cols={cols}: pass 2 must run steering before resuming"
        );
        assert!(
            run.delta.simplex_pivots > run.pivots_after_pass1,
            "rows={rows} cols={cols}: pass 2 did not resume ({} -> {}, lp_solves={})",
            run.pivots_after_pass1,
            run.delta.simplex_pivots,
            run.delta.lp_solves
        );
    }
}

#[test]
fn par_root_budget_paused_with_incumbent_settles_partial_basis_in_pass1() {
    for (rows, cols) in [(28_usize, 280_usize), (36, 360)] {
        let (prob, total_cols) = reducible_multi_pivot_lp(rows, cols);
        let carried = Some(fixtures::all_ones(total_cols, 1_000_000));
        let run = run_staged(prob, 2, carried, None, false);

        assert!(!run.needs_pass2, "rows={rows} cols={cols}");
        assert!(!run.pending_after_pass1, "rows={rows} cols={cols}");
        assert!(run.lp_solves_after_pass1 >= 1, "rows={rows} cols={cols}");
        assert!(run.pivots_after_pass1 >= 1, "rows={rows} cols={cols}");
        assert!(matches!(
            run.out,
            par_root::ParRootOutcome::ContinueToCuts(_)
        ));
        assert!(
            !run.lp.has_pending_presolve_warm(),
            "rows={rows} cols={cols}"
        );
        assert!(
            run.lp.snapshot().carried_weights().is_some(),
            "rows={rows} cols={cols}: the polish after a paused presolved LP must keep the edge weights"
        );
        assert!(fixtures::phase_work(&run.delta, metrics::Phase::RootLp) > 0);
        assert!(run.delta.lp_solves >= 1, "rows={rows} cols={cols}");
    }
}

#[test]
fn par_root_pass2_stop_before_resume_settles_partial_presolve_basis() {
    let (prob, _) = reducible_multi_pivot_lp(28, 280);
    let free = run_staged(prob.clone(), 2, None, None, true);
    assert!(free.pending_after_pass1);

    let stopped = run_staged(prob, 2, None, Some(free.pass1_work.max(1)), true);
    assert!(stopped.pending_after_pass1);
    assert!(matches!(
        stopped.out,
        par_root::ParRootOutcome::Stopped {
            reason: clock::StopReason::WorkLimit,
            ..
        }
    ));
    assert!(!stopped.lp.has_pending_presolve_warm());
    assert!(
        stopped.lp.snapshot().carried_weights().is_some(),
        "stopping before resume must settle the partial reduced-LP basis for checkpoints"
    );
}

#[test]
fn par_root_two_workers_preserves_l_vs_2l_prefix_determinism_across_pass2_resume() {
    let (prob, _) = reducible_core_lp(32, 640, true);
    let free = run_staged(prob.clone(), 2, None, None, false);
    assert!(free.needs_pass2);
    assert!(free.pending_after_pass1);
    assert!(matches!(
        free.out,
        par_root::ParRootOutcome::ContinueToCuts(_)
    ));

    let pass2_work = free.pass2_work.expect("pass 2 completed");
    let pass2_heur = free.pass2_heur.expect("pass 2 heur");
    let pass2_lp = free.pass2_lp.expect("pass 2 lp");
    assert!(pass2_heur > 0);
    assert!(pass2_lp > free.pass1_lp);
    assert!(
        free.work > pass2_work,
        "expected rounds after pass 2 ({pass2_work} vs {}, pivots {} -> {}, lp_solves={})",
        free.work,
        free.pivots_after_pass1,
        free.delta.simplex_pivots,
        free.delta.lp_solves
    );

    // Any limit that fits the whole run leaves it bit-identical.
    for limit in [free.work, free.work * 2] {
        let same = run_staged(prob.clone(), 2, None, Some(limit), false);
        assert_eq!(same.work, free.work);
        assert_eq!(same.delta.phase_sub_ticks, free.delta.phase_sub_ticks);
        assert_eq!(same.delta.simplex_pivots, free.delta.simplex_pivots);
        assert_eq!(same.delta.lp_solves, free.delta.lp_solves);
        assert_eq!(same.events.bounds, free.events.bounds);
        assert_eq!(same.events.incumbents, free.events.incumbents);
    }

    #[derive(Clone, Copy)]
    enum StopStage {
        Steering,
        Resume,
        AfterResume,
    }

    // (a) inside steering, (b) inside resume, and (c) after resume inside parallel rounds.
    let steered = free.pass1_work + pass2_heur;
    let limits = [
        (StopStage::Steering, free.pass1_work + pass2_heur / 2),
        (StopStage::Resume, steered + (pass2_work - steered) / 2),
        (
            StopStage::AfterResume,
            pass2_work + (free.work - pass2_work) / 2,
        ),
    ];
    for (stage, limit) in limits {
        let short = run_staged(prob.clone(), 2, None, Some(limit), false);
        let long = run_staged(prob.clone(), 2, None, Some(limit * 2), false);
        assert!(
            matches!(short.out, par_root::ParRootOutcome::Stopped { .. }),
            "limit={limit}"
        );
        assert!(short.work <= long.work, "limit={limit}");
        assert!(long.events.extends(&short.events), "limit={limit}");
        assert!(free.events.extends(&long.events), "limit={limit}");

        let short_heur = fixtures::phase_work(&short.delta, metrics::Phase::RootHeuristics);
        let short_lp = fixtures::phase_work(&short.delta, metrics::Phase::RootLp);
        match stage {
            StopStage::Steering => {
                assert!(short_heur < pass2_heur, "{short_heur} vs {pass2_heur}");
                assert_eq!(short_lp, free.pass1_lp);
            }
            StopStage::Resume => {
                assert_eq!(short_heur, pass2_heur);
                assert!(short_lp > free.pass1_lp, "{short_lp} vs {}", free.pass1_lp);
            }
            StopStage::AfterResume => {
                assert!(short_heur >= pass2_heur, "{short_heur} vs {pass2_heur}");
                assert!(short_lp >= pass2_lp, "{short_lp} vs {pass2_lp}");
            }
        }
    }
}
