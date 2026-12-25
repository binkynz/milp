//! Unit tests for the steering allowance and the paused opening LP that resumes after it.

use std::sync::Arc;

use milp_core::problem::{builder, column, constraint, objective};
use milp_core::{clock, domain, exec, problem, proof};
use milp_cuts::pool;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{metrics, propagation, trail};
use milp_model::lp_bridge::{direct, session};
use milp_model::policy;

use crate::branch::{reduced_costs, state};
use crate::{self as search, clock_merge, root_cuts};

const MARGIN_TICKS: u64 = 16;

fn sub_ticks(ticks: u64) -> u64 {
    policy::DetBudget::from_ticks(ticks).sub_ticks()
}

#[derive(Default)]
struct BoundTimes(Vec<u64>);

impl search::SearchObserver for BoundTimes {
    fn on_event(&mut self, event: &search::SearchEvent) {
        if let search::SearchEvent::DualBoundImproved {
            cumulative_sub_ticks,
            ..
        } = event
        {
            self.0.push(*cumulative_sub_ticks);
        }
    }
}

/// A covering LP that presolve shrinks but does not solve, next to binaries whose even weights
/// must reach an odd total: the relaxation is feasible and no heuristic can find a point.
fn fractional_only_problem(blocks: usize, binaries: usize) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let mut obj = Vec::new();
    let mut links = Vec::new();
    let add_row = |mb: &mut builder::Builder, lhs, range, tag| {
        mb.add_linear_domain(
            lhs,
            range,
            constraint::Origin::Model(constraint::Tag::new(tag)),
        )
        .expect("row");
    };
    for block in 0..blocks {
        let mut real = |lo, hi| {
            mb.add_column(
                column::Column::bounded(lo, hi, column::Integrality::Continuous).expect("column"),
            )
            .expect("column")
        };
        let (x, y, p1, p2) = (real(0, 10), real(0, 10), real(0, 4), real(0, 4));
        let free = real(-50, 50);
        add_row(&mut mb, vec![(x, 2)], domain::Range::AtMost(14), 0);
        add_row(&mut mb, vec![(free, 1), (x, 1)], domain::Range::Equal(8), 1);
        add_row(
            &mut mb,
            vec![(x, 1), (p1, 1), (p2, 1)],
            domain::Range::AtLeast(5),
            2,
        );
        add_row(
            &mut mb,
            vec![(y, 1), (p1, 2), (p2, 2)],
            domain::Range::AtLeast(7),
            3,
        );
        let weight = i64::try_from(block + 4).expect("small");
        obj.extend([(x, weight), (y, 5), (p1, 2), (p2, 2), (free, 1)]);
        links.push((x, y));
    }
    for pair in links.windows(2) {
        if let [(x0, y0), (x1, y1)] = *pair {
            add_row(
                &mut mb,
                vec![(x0, 1), (x1, 1)],
                domain::Range::AtLeast(5),
                4,
            );
            add_row(
                &mut mb,
                vec![(y0, 1), (y1, 1)],
                domain::Range::AtLeast(5),
                4,
            );
        }
    }
    let odd: Vec<_> = (0..binaries)
        .map(|i| {
            let weight = i64::try_from(2 * (i % 7 + 1)).expect("small");
            (mb.add_binary().expect("binary"), weight)
        })
        .collect();
    let half: i64 = odd.iter().map(|&(_, weight)| weight).sum::<i64>() / 2;
    obj.extend(odd.iter().map(|&(var, weight)| (var, weight % 5 + 1)));
    add_row(&mut mb, odd, domain::Range::Equal(half | 1), 5);
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("objective");

    mb.build().expect("problem")
}

fn context(prob: problem::Problem) -> Arc<state::LevelContext> {
    let bundle = state::ProblemBundle::unreduced(Arc::new(prob)).expect("bundle");
    Arc::new(state::LevelContext::new(bundle, 0, None).expect("context"))
}

fn phase(delta: &metrics::MetricsDelta, phase: metrics::Phase) -> u64 {
    delta
        .phase_sub_ticks
        .get(phase.index())
        .copied()
        .expect("phase")
}

/// Runs one steering episode after `lp_spent` sub-ticks of root LP work.
fn steer(ctx: &Arc<state::LevelContext>, lp_spent: u64) -> (u64, bool) {
    let (spent, found, _) = steer_with_rules(ctx, lp_spent, None);
    (spent, found)
}

/// Runs [`steer`] and also returns the scheduler that booked the work of every rule.
fn steer_with_rules(
    ctx: &Arc<state::LevelContext>,
    lp_spent: u64,
    root_prop: Option<&Arc<heur::RootPropagationSnapshot>>,
) -> (u64, bool, scheduler::HeurScheduler) {
    let mip_policy = policy::MipPolicy::default();
    let weights = mip_policy.execution.family_weights();
    let mut delta = metrics::MetricsDelta::new();
    let mut rules = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_spent);
    let found = super::run_single_thread_steering_heuristics(
        super::SteeringRequest {
            ctx,
            mip_policy: &mip_policy,
            steering_primals: None,
            pre_lp_seed: None,
            best_incumbent: None,
            exact_held: &[],
            root_prop,
            cancel: None,
        },
        (
            &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
            &mut clock::GlobalClock::new(weights),
            &mut delta,
            &mut rules,
            &mut scheduler::SchedulerDelta::new(),
            &mut search::NullObserver,
        ),
    )
    .expect("steering");

    (
        phase(&delta, metrics::Phase::RootHeuristics),
        found.is_some(),
        rules,
    )
}

struct Pass2Run {
    out: super::super::ParRootOutcome,
    delta: metrics::MetricsDelta,
    lp_before: u64,
    total: u64,
    bound_times: Vec<u64>,
    still_pending: bool,
}

/// Pauses the presolved root LP after `pause_sub_ticks`, then runs steering and the LP resume.
fn run_from_paused_lp(
    ctx: &Arc<state::LevelContext>,
    pause_sub_ticks: u64,
    work_limit: Option<u64>,
) -> Pass2Run {
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.execution.work_limit = work_limit.map(policy::DetBudget::from_sub_ticks);
    let weights = mip_policy.execution.family_weights();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
    let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
    let mut global_clock = clock::GlobalClock::new(weights);
    let mut det_clock = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let mut delta = metrics::MetricsDelta::new();
    let request = root_cuts::purge::root_lp_request(
        &mip_policy,
        ctx.problems.problem.constraints().len(),
        Some(pause_sub_ticks),
    );
    primary_lp
        .presolve_warm_start(request, ctx.objective.active_slot, None, &mut det_clock)
        .expect("warm start");
    assert!(primary_lp.has_pending_presolve_warm());
    clock_merge::charge_root_node_lp(&mut det_clock, &mut global_clock, &mut delta);
    let lp_before = phase(&delta, metrics::Phase::RootLp);

    let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("one"));
    let mut bound_times = BoundTimes::default();
    let steering_primals = primary_lp.primal_iterate();
    let out = super::super::run_rounds_stage(
        &super::super::ParRootRequest {
            ctx,
            mip_policy: &mip_policy,
            execution: &execution,
            carried_incumbent: None,
            exact_held: &[],
            held_levels: proof::HeldLevels::AllEarlier,
            root_prop: None,
            cancel: None,
        },
        &mut super::super::ParRootTargets {
            primary_lp: &mut primary_lp,
            cut_pool: &mut pool::CutPool::with_capacity(16),
            fixings: &mut reduced_costs::GlobalFixingTable::new(),
            global_clock: &mut global_clock,
            det_clock: &mut det_clock,
            delta: &mut delta,
            heur_scheduler: &mut scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur),
            heur_delta: &mut scheduler::SchedulerDelta::new(),
            observer: &mut bound_times,
        },
        super::super::OpeningStage {
            state: super::super::ParRootState {
                best_incumbent: None,
                best_safe_bound: None,
                best_basis: None,
                settled_primals: None,
                steering_primals,
                last_lp_outcome: None,
                best_reduced_costs: None,
                candidate_ray: None,
            },
            needs_pass2: true,
        },
        None,
    )
    .expect("pass 2");

    Pass2Run {
        out,
        lp_before,
        total: global_clock.cumulative_sub_ticks(),
        delta,
        bound_times: bound_times.0,
        still_pending: primary_lp.has_pending_presolve_warm(),
    }
}

/// Reduced LP work after which the warm start of `ctx` is about half done.
fn half_warm_start(ctx: &Arc<state::LevelContext>) -> u64 {
    let mip_policy = policy::MipPolicy::default();
    let lowered = Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
    let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
    let mut clk =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let rows = ctx.problems.problem.constraints().len();
    let request = root_cuts::purge::root_lp_request(&mip_policy, rows, None);
    let warm = lp
        .presolve_warm_start(request, ctx.objective.active_slot, None, &mut clk)
        .expect("warm start");

    warm.presolve_sub_ticks + (clk.spent_sub_ticks() - warm.presolve_sub_ticks) / 2
}

#[test]
fn steering_allowance_scales_with_lp_work_between_warmup_and_total_cap() {
    let warmup = sub_ticks(super::STEERING_WARMUP_TICKS);
    let total = sub_ticks(super::STEERING_TOTAL_CAP_TICKS);
    let allowance = super::steering_allowance_sub_ticks;
    assert_eq!(allowance(0), warmup);
    assert_eq!(allowance(warmup / super::STEERING_PER_LP_WORK), warmup);
    for lp_ticks in [1_024, 2_048, super::SINGLE_THREAD_LP_BURST_TICKS] {
        let lp_spent = sub_ticks(lp_ticks);
        assert_eq!(allowance(lp_spent), lp_spent * super::STEERING_PER_LP_WORK);
    }
    assert_eq!(allowance(total), total);
    assert_eq!(allowance(u64::MAX), total);
}

#[test]
fn pass_shares_split_one_allowance_and_scale_with_it() {
    let shares = super::STEERING_PASS_SHARES;
    assert_eq!(shares.iter().sum::<u64>(), 1_000);
    let share = super::steering_pass_share_sub_ticks;
    for per_mille in shares {
        let mut last = 0;
        for lp_ticks in [0, 256, 1_024, 2_560, 4_096, 16_384] {
            let allowance = super::steering_allowance_sub_ticks(sub_ticks(lp_ticks));
            let cap = share(u64::MAX, allowance, per_mille);
            assert!(cap >= last && cap <= allowance);
            assert_eq!(cap, allowance * per_mille / 1_000);
            assert_eq!(share(7, allowance, per_mille), 7);
            assert_eq!(share(0, allowance, per_mille), 0);
            last = cap;
        }
        assert_eq!(share(u64::MAX, 1, per_mille), 1);
        assert_eq!(share(u64::MAX, 0, per_mille), 1);
        assert_eq!(share(0, 0, per_mille), 0);
        assert_eq!(share(u64::MAX, 512, per_mille), 512 * per_mille / 1_000);
        assert_eq!(
            share(u64::MAX, u64::MAX, per_mille),
            u64::try_from((u128::from(u64::MAX) * u128::from(per_mille)) / 1_000).unwrap()
        );
    }
}

/// Exactly one binary per row and per column of a grid with one row too many.
fn pigeonhole_problem(holes: usize) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let cells: Vec<Vec<_>> = (0..=holes)
        .map(|_| (0..holes).map(|_| mb.add_binary().expect("x")).collect())
        .collect();
    let mut add_row = |terms, range| {
        mb.add_linear_domain(
            terms,
            range,
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
    };
    for row in &cells {
        add_row(
            row.iter().map(|&x| (x, 1)).collect(),
            domain::Range::Equal(1),
        );
    }
    for hole in 0..holes {
        let column = cells
            .iter()
            .filter_map(|row| row.get(hole))
            .map(|&x| (x, 1));
        add_row(column.collect::<Vec<_>>(), domain::Range::AtMost(1));
    }
    let obj: Vec<_> = cells.iter().flatten().map(|&x| (x, 1)).collect();
    mb.add_level(
        objective::Sense::Minimize,
        obj,
        0_i64,
        objective::HoldRule::exact(),
    )
    .expect("objective");

    mb.build().expect("problem")
}

#[test]
fn cliques_stop_at_their_share_and_leave_the_jump_its_own() {
    let ctx = context(pigeonhole_problem(128));
    let [
        clique_share,
        lp_jump_share,
        before_jump_share,
        _,
        seeded_jump_share,
        ..,
    ] = super::STEERING_PASS_SHARES;
    let clique_and_jump = |lp_spent| {
        let (_, found, rules) = steer_with_rules(&ctx, lp_spent, None);
        assert!(!found);
        [
            heur::RuleFamily::RapidClique,
            heur::RuleFamily::FeasibilityJump,
        ]
        .map(|rule| rules.account(rule).work_spent_sub_ticks)
    };
    let allowance = super::steering_allowance_sub_ticks(0);
    let share = allowance * clique_share / 1_000;
    let max_jump_share =
        allowance * (lp_jump_share + before_jump_share + seeded_jump_share) / 1_000;

    let [free_clique, _] = clique_and_jump(sub_ticks(super::STEERING_TOTAL_CAP_TICKS));
    let [clique, jump] = clique_and_jump(0);
    assert!(clique <= share + sub_ticks(MARGIN_TICKS));
    assert!(clique + sub_ticks(MARGIN_TICKS) < free_clique);
    assert!(jump > clique);
    assert!(jump <= max_jump_share + sub_ticks(3 * MARGIN_TICKS));
}

#[test]
fn steering_without_a_find_stops_at_the_lp_scaled_allowance() {
    let ctx = context(fractional_only_problem(4, 400));
    let (whole_episode, _) = steer(&ctx, sub_ticks(super::STEERING_TOTAL_CAP_TICKS));
    let mut last = 0;
    for lp_ticks in [0, 300] {
        let lp_spent = sub_ticks(lp_ticks);
        let (spent, found) = steer(&ctx, lp_spent);
        let allowance = super::steering_allowance_sub_ticks(lp_spent);
        assert!(allowance + sub_ticks(MARGIN_TICKS) < whole_episode);
        assert!(!found);
        assert!(
            spent <= allowance + sub_ticks(MARGIN_TICKS),
            "lp={lp_ticks} spent={spent} allowance={allowance}"
        );
        assert!(spent > last, "lp={lp_ticks} spent={spent} last={last}");
        last = spent;
    }
}

/// Propagates the root of `ctx` to its fixpoint.
fn settled_root(ctx: &Arc<state::LevelContext>) -> Arc<heur::RootPropagationSnapshot> {
    let km = &ctx.problems.kernel_model;
    let mut trail = trail::Trail::from_model(km);
    let mut prop = propagation::Propagation::new(Arc::clone(km));
    let weights = policy::MipPolicy::default().execution.family_weights();
    let settled = prop.propagate(
        &mut trail,
        &ctx.problems.structure,
        ctx.objective.active_level,
        None,
        &mut clock::DetClock::new(clock::WorkerId::MAIN, weights),
    );
    assert!(matches!(
        settled,
        propagation::PropagateOutcome::Consistent { .. }
    ));

    Arc::new(heur::RootPropagationSnapshot::new(
        trail,
        prop,
        ctx.objective.active_slot,
    ))
}

#[test]
fn a_settled_root_snapshot_lowers_setup_work_and_keeps_the_root_box() {
    let ctx = context(fractional_only_problem(40, 400));
    let km = &ctx.problems.kernel_model;
    let weights = policy::MipPolicy::default().execution.family_weights();
    let snapshot = settled_root(&ctx);
    assert_eq!(snapshot.trail().boxes(), settled_root(&ctx).trail().boxes());
    assert_ne!(
        snapshot.trail().boxes(),
        trail::Trail::from_model(km).boxes()
    );

    let setup = |slot, root_prop| super::rule_setup_sub_ticks(&weights, km, slot, root_prop);
    let fresh = setup(0, None);
    assert!(setup(0, Some(&snapshot)) < fresh);
    assert_eq!(setup(1, Some(&snapshot)), fresh);

    let lp_spent = sub_ticks(super::STEERING_TOTAL_CAP_TICKS);
    let (fresh_spent, fresh_found, _) = steer_with_rules(&ctx, lp_spent, None);
    let (shared_spent, shared_found, _) = steer_with_rules(&ctx, lp_spent, Some(&snapshot));
    assert_eq!(shared_found, fresh_found);
    assert!(
        shared_spent < fresh_spent,
        "shared={shared_spent} fresh={fresh_spent}"
    );
}

#[test]
fn steering_still_finds_points_of_small_models_without_lp_work() {
    let prob = milp_testkit::test_model! {
        vars: { a: bin, b: bin, c: bin, d: int(0, 5) },
        rows: [
            [(a, 2), (b, 3), (c, 4), (d, 1)] >= 6,
            [(a, 1), (b, 1), (c, 1)] <= 2,
        ],
        obj: min [(a, 3), (b, 4), (c, 6), (d, 2)],
    };
    let (spent, found) = steer(&context(prob), 0);
    assert!(found);
    assert!(spent > 0 && spent <= sub_ticks(super::STEERING_WARMUP_TICKS + MARGIN_TICKS));
}

#[test]
fn paused_lp_resumes_and_settles_after_steering_finds_nothing() {
    let ctx = context(fractional_only_problem(10, 400));
    let run = run_from_paused_lp(&ctx, half_warm_start(&ctx), None);
    let steering = phase(&run.delta, metrics::Phase::RootHeuristics);
    assert!(steering > 0);
    assert!(
        steering <= super::steering_allowance_sub_ticks(run.lp_before) + sub_ticks(MARGIN_TICKS)
    );
    assert!(phase(&run.delta, metrics::Phase::RootLp) > run.lp_before);
    assert!(!run.still_pending);
    let super::super::ParRootOutcome::ContinueToCuts(cont) = run.out else {
        panic!("the resumed LP should settle");
    };
    assert!(cont.incumbent.is_none());
    assert!(cont.primals.is_some());
    assert!(cont.safe_bound.is_some());
}

#[test]
fn steering_and_resume_keep_the_same_prefix_under_every_work_limit() {
    let ctx = context(fractional_only_problem(10, 400));
    let pause = half_warm_start(&ctx);
    let free = run_from_paused_lp(&ctx, pause, None);
    let steering = phase(&free.delta, metrics::Phase::RootHeuristics);
    for limit in [free.total, free.total * 2] {
        let same = run_from_paused_lp(&ctx, pause, Some(limit));
        assert_eq!(same.total, free.total);
        assert_eq!(same.delta.phase_sub_ticks, free.delta.phase_sub_ticks);
        assert_eq!(same.delta.simplex_pivots, free.delta.simplex_pivots);
        assert_eq!(same.bound_times, free.bound_times);
    }

    // Half way through steering, and half way through the resumed LP.
    let steered = free.lp_before + steering;
    for limit in [
        free.lp_before + steering / 2,
        steered + (free.total - steered) / 2,
    ] {
        let short = run_from_paused_lp(&ctx, pause, Some(limit));
        let long = run_from_paused_lp(&ctx, pause, Some(limit * 2));
        assert!(matches!(
            short.out,
            super::super::ParRootOutcome::Stopped { .. }
        ));
        assert!(long.bound_times.starts_with(&short.bound_times));
        assert!(free.bound_times.starts_with(&long.bound_times));
        let short_steering = phase(&short.delta, metrics::Phase::RootHeuristics);
        if limit > steered {
            assert_eq!(short_steering, steering);
        } else {
            assert!(short_steering < steering);
        }
    }
}
