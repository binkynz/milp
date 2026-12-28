//! Runs that reach, skip, or stop inside the parallel rounds.

use milp_core::problem::builder;
use milp_core::{clock, domain, problem};
use milp_exact::number;
use milp_model::kernel::metrics;
use milp_model::policy;

use super::fixtures;
use crate as search;
use crate::par_root;

fn two_binaries() -> problem::Problem {
    fixtures::covering_row(2, 3, |_| 2, |i| 1 + i)
}

/// Default policy without an opening LP ahead of the rounds.
fn rounds_only() -> policy::MipPolicy {
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
    mip_policy
}

#[test]
fn par_root_transfers_worker0_live_lp_when_cut_loop_settles() {
    let ctx = fixtures::context(two_binaries());
    let mut run = fixtures::run_root(&ctx, &rounds_only(), 2, None, &mut search::NullObserver);
    assert!(run.continues());
    assert!(
        run.lp.tableau(&ctx.problems.problem).is_some(),
        "the primary LP must inherit worker 0's factored session"
    );
}

#[test]
fn par_root_skips_parallel_rounds_when_initial_lp_already_settled() {
    let ctx = fixtures::context(two_binaries());
    let mut mip_policy = policy::MipPolicy::default();
    mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::On;
    mip_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(4));
    let run = fixtures::run_root(&ctx, &mip_policy, 4, None, &mut search::NullObserver);
    assert!(run.continues());
    assert_eq!(run.phase(metrics::Phase::RootHeuristics), 0);
    assert_eq!(run.phase(metrics::Phase::SubMip), 0);
}

#[test]
fn par_root_stamps_worker_incumbents_with_merged_worker_deltas_and_emits_dual_bound() {
    let ctx = fixtures::context(fixtures::covering_row(12, 15, |i| 2 + i % 5, |i| 3 + i % 7));
    let mut events = fixtures::EventTimes::default();
    let run = fixtures::run_root(&ctx, &rounds_only(), 2, None, &mut events);
    assert!(run.continues());
    assert!(!events.bounds.is_empty());
    if let Some(&stamp) = events.incumbents.last() {
        assert!(stamp > 0);
        assert_eq!(stamp, run.work);
    }
}

/// Equality rows over every sixth of 180 binaries.
fn cardinality_rows() -> problem::Problem {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..180).map(|_| mb.add_binary().expect("x")).collect();
    for row in 0..24_usize {
        let terms = (0..)
            .zip(&vars)
            .filter(|(i, _)| (i + row) % 6 == 0)
            .map(|(_, &v)| (v, 1))
            .collect();
        fixtures::add_row(&mut mb, terms, domain::Range::Equal(8));
    }
    let obj = (0..).zip(&vars).map(|(i, &v)| (v, 1 + i % 13)).collect();

    fixtures::minimize(mb, obj)
}

#[test]
fn par_root_four_workers_respect_per_worker_stop_frames_without_overrun() {
    let ctx = fixtures::context(cardinality_rows());
    let limit = policy::DetBudget::from_ticks(12);
    let run_with = |limit: Option<policy::DetBudget>| {
        let mut mip_policy = rounds_only();
        mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
        mip_policy.execution.work_limit = limit;
        let mut events = fixtures::EventTimes::default();
        let run = fixtures::run_root(&ctx, &mip_policy, 4, None, &mut events);
        (run, events)
    };
    let (short, short_events) = run_with(Some(limit));
    let (_, long_events) = run_with(Some(policy::DetBudget::from_ticks(24)));
    let (_, free_events) = run_with(None);

    assert!(matches!(
        short.out,
        par_root::ParRootOutcome::Stopped {
            reason: clock::StopReason::WorkLimit,
            ..
        }
    ));
    // One tick per worker for the operation that crosses the limit, never a whole limit each.
    let most = limit.sub_ticks() + clock::DetClock::work_units_to_sub_ticks(4_096);
    assert!(short.work <= most, "spent {} > {most}", short.work);
    assert!(long_events.extends(&short_events));
    assert!(free_events.extends(&long_events));
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Event {
    Incumbent(number::Rational, u64),
    Bound(u64),
}

#[derive(Default)]
struct Recorder(Vec<Event>);

impl search::SearchObserver for Recorder {
    fn on_event(&mut self, event: &search::SearchEvent) {
        match event {
            search::SearchEvent::IncumbentAccepted {
                objective,
                cumulative_sub_ticks,
                ..
            } => self
                .0
                .push(Event::Incumbent(objective.clone(), *cumulative_sub_ticks)),
            search::SearchEvent::DualBoundImproved {
                cumulative_sub_ticks,
                ..
            } => self.0.push(Event::Bound(*cumulative_sub_ticks)),
            _ => {}
        }
    }
}

/// Odd-cycle vertex cover: the dive workers of one round find successively better covers.
fn odd_cycle_cover(n: usize) -> problem::Problem {
    let mut mb = builder::Builder::new();
    let vars: Vec<_> = (0..n).map(|_| mb.add_binary().expect("x")).collect();
    for (&a, &b) in vars.iter().zip(vars.iter().cycle().skip(1)) {
        fixtures::add_row(&mut mb, vec![(a, 1), (b, 1)], domain::Range::AtLeast(1));
    }
    let obj = (0..)
        .zip(&vars)
        .map(|(i, &v)| (v, 3 + (i * 5) % 11))
        .collect();

    fixtures::minimize(mb, obj)
}

#[test]
fn par_root_round_keeps_points_ahead_of_a_stopped_worker_and_drops_the_rest() {
    let ctx = fixtures::context(odd_cycle_cover(31));
    let run = |limit: Option<u64>| {
        let mut mip_policy = rounds_only();
        mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
        mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
        let mut rec = Recorder::default();
        let run = fixtures::run_root(&ctx, &mip_policy, 4, None, &mut rec);
        let kept = match run.out {
            par_root::ParRootOutcome::Stopped { incumbent, .. } => {
                Some(incumbent.map(|i| i.point.objective))
            }
            _ => None,
        };
        (kept, run.work, rec.0)
    };

    let (stopped, total, all) = run(None);
    assert!(stopped.is_none());
    let stamps: Vec<u64> = all
        .iter()
        .filter_map(|e| match e {
            Event::Incumbent(_, at) => Some(*at),
            Event::Bound(_) => None,
        })
        .collect();
    let first = stamps.first().copied().expect("a worker finds a point");
    assert!(
        stamps.last().is_some_and(|&last| last > first) && first < total,
        "test needs points of two workers: {stamps:?} of {total}"
    );

    let (mut kept_before_stop, mut dropped_behind_stop) = (0_u32, 0_u32);
    for step in 1..=48_u64 {
        let limit = total * step / 48;
        let (out_l, work_l, ev_l) = run(Some(limit));
        let (_, _, ev_2l) = run(Some(limit * 2));
        assert!(
            ev_2l.starts_with(&ev_l) && all.starts_with(&ev_2l),
            "L={limit}: {ev_l:?} vs 2L {ev_2l:?} vs unlimited {all:?}"
        );
        if let Some(best) = out_l {
            let last = ev_l.iter().rev().find_map(|e| match e {
                Event::Incumbent(obj, _) => Some(obj.clone()),
                Event::Bound(_) => None,
            });
            assert_eq!(best, last, "L={limit}");
            // Everything stamped inside the limit is kept; nothing behind the stop is.
            let due = stamps.iter().filter(|&&at| at < limit).count();
            let got = ev_l
                .iter()
                .filter(|e| matches!(e, Event::Incumbent(..)))
                .count();
            assert_eq!(got, due, "L={limit} spent {work_l}: {ev_l:?} of {all:?}");
            kept_before_stop += u32::from(got > 0);
            dropped_behind_stop += u32::from(got < stamps.len());
        }
    }
    assert!(kept_before_stop > 0, "no limit kept a point before a stop");
    assert!(
        dropped_behind_stop > 0,
        "no limit dropped a trailing worker"
    );
}

/// Sparse equality rows over a sliding window of columns, met by a planted point, with
/// `LinearPresolve::Complete` so Pass 1 skips presolve warm-start and pauses in a cold race.
fn staircase_lp(rows: usize, cols: usize) -> problem::Problem {
    use std::collections::BTreeMap;

    const PER_ROW: usize = 12;
    const WINDOW: usize = 280;

    let mut mb = builder::Builder::new();
    let mut state = 12_345_u64;
    let mut draw = move |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    let columns: Vec<_> = (0..cols)
        .map(|_| {
            (
                fixtures::add_real(&mut mb, 0, 20),
                i64::try_from(draw(21)).expect("small"),
            )
        })
        .collect();
    for row in 0..rows {
        let start = row * cols / rows;
        let picked: BTreeMap<_, _> = (0..PER_ROW)
            .map(|_| {
                let at = (start + draw(WINDOW)) % cols;
                let &(id, value) = columns.get(at).expect("col");
                (id, (i64::try_from(1 + draw(9)).expect("small"), value))
            })
            .collect();
        let sum = picked.values().map(|&(coeff, value)| coeff * value).sum();
        fixtures::add_row(
            &mut mb,
            picked
                .into_iter()
                .map(|(id, (coeff, _))| (id, coeff))
                .collect(),
            domain::Range::Equal(sum),
        );
    }
    let obj = columns
        .iter()
        .map(|&(id, _)| (id, i64::try_from(10 + draw(90)).expect("small")))
        .collect();

    fixtures::minimize(mb, obj)
}

#[test]
fn par_root_preserves_paused_cold_race_across_pass1_to_cut_loop_handoff() {
    use std::sync::Arc;

    use milp_core::{exec, proof};
    use milp_cuts::pool;
    use milp_heur::scheduler;
    use milp_model::lp_bridge::{direct, session};

    use crate::branch::{reduced_costs, state};

    let prob = Arc::new(staircase_lp(1_050, 1_750));
    let bundle = state::ProblemBundle::unreduced(prob).expect("bundle");
    let ctx = Arc::new(
        state::LevelContext::new(bundle, 0, None)
            .expect("context")
            .with_linear_presolve(state::LinearPresolve::Complete),
    );

    // 3 workers with aux LP off and 1 dive worker schedules `[CutLoop, DiveWorker, CutLoop]`
    // so we also verify a secondary CutLoop worker does not clobber worker 0's paused race.
    for (workers, aux_off, dive_cap) in [(2_u16, false, 1_u16), (3, true, 1)] {
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.max_rounds = policy::PositiveCount::const_new(1);
        mip_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(4_096));
        if aux_off {
            mip_policy.search.par_root.aux_lp_enabled = policy::Switch::Off;
        }
        mip_policy.search.par_root.dive_max_workers = policy::WorkerCount::const_clamped(dive_cap);

        let weights = mip_policy.execution.family_weights();
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("lower"));
        let mut lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
        let mut global_clock = clock::GlobalClock::new(weights);
        let mut det_clock = clock::DetClock::new(clock::WorkerId::MAIN, weights);
        let mut delta = metrics::MetricsDelta::new();
        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut observer = search::NullObserver;
        let execution =
            exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("workers"));

        let request = par_root::ParRootRequest {
            ctx: &ctx,
            mip_policy: &mip_policy,
            execution: &execution,
            carried_incumbent: None,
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
            observer: &mut observer,
        };

        let par_root::OpeningStageOutcome::Ready(opening) =
            par_root::run_opening_stage(&request, &mut targets).expect("opening")
        else {
            panic!("workers={workers}: expected Pass 1 to pause unsolved");
        };
        assert!(!opening.needs_pass2, "workers={workers}");
        assert!(
            !targets.primary_lp.has_pending_presolve_warm(),
            "workers={workers}"
        );
        assert!(
            targets.primary_lp.has_paused_race(),
            "workers={workers}: Pass 1 must leave a paused cold race ({:?})",
            targets.primary_lp.race_report()
        );
        let pass1_report = targets
            .primary_lp
            .race_report()
            .unwrap_or_else(|| panic!("workers={workers}: Pass 1 race report"));
        assert!(
            pass1_report.factor_operations.is_some() && pass1_report.finish.is_none(),
            "workers={workers}: expected Pass 1 to pause with a live race ({pass1_report:?})"
        );

        let out =
            par_root::run_rounds_stage(&request, &mut targets, *opening, None).expect("rounds");
        assert!(
            matches!(out, par_root::ParRootOutcome::ContinueToCuts(_)),
            "workers={workers}"
        );
        let after_report = targets
            .primary_lp
            .race_report()
            .unwrap_or_else(|| panic!("workers={workers}: CutLoop discarded the paused race"));
        assert!(
            after_report.simplex_sub_ticks > pass1_report.simplex_sub_ticks,
            "workers={workers}: race did not advance ({} -> {})",
            pass1_report.simplex_sub_ticks,
            after_report.simplex_sub_ticks
        );
        assert!(
            after_report.finish.is_some() || targets.primary_lp.has_paused_race(),
            "workers={workers}: unsettled CutLoop must preserve the paused race ({after_report:?})"
        );
        assert!(
            after_report.finish.is_none() || after_report.barrier_sub_ticks > 0,
            "workers={workers}: finished CutLoop race should report barrier work ({after_report:?})"
        );
    }
}
