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
