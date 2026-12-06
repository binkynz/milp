//! Unit tests for deterministic clocks, frames, and RNG streams.

use std::collections::BTreeSet;

use crate::clock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decision {
    worker: clock::WorkerId,
    depth: usize,
    start_worker: u64,
    end_worker: u64,
    start_total: u64,
    end_total: u64,
}

fn simulate_prefix_run(
    workers_count: u16,
    root_limit: u64,
    max_depth: usize,
    seed: u64,
) -> Vec<Decision> {
    let weights = clock::FamilyWeights::uniform();
    let mut clocks: Vec<clock::WorkClock> = (0..workers_count)
        .map(|w| clock::WorkClock::new(clock::WorkerId::new(w), weights))
        .collect();
    let mut global = clock::GlobalClock::new(weights);
    let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);
    let mut decisions = Vec::new();
    let mut total_running = 0_u64;

    while global.check(Some(root_limit), None).is_continue() {
        for clock in &mut clocks {
            let worker = clock.worker();
            let start_total = total_running;
            let depth_budget = u64::try_from(max_depth).unwrap_or(1);
            let mut f1 = clock.push_frame(depth_budget);
            let start1 = f1.view().spent_raw();
            f1.record(clock::CounterFamily::Engine, 1);
            total_running = total_running.saturating_add(1);

            let do_nested = rng.next_bounded(2) == 1 && !f1.is_expired();
            if do_nested {
                let start2 = f1.view().spent_raw();
                let s2_total = total_running;
                let mut f2 = f1.push_frame(depth_budget.saturating_sub(1).max(1));
                f2.record(clock::CounterFamily::Node, 1);
                total_running = total_running.saturating_add(1);
                let elapsed2 = f2.finish();
                assert_eq!(elapsed2, 1);
                decisions.push(Decision {
                    worker,
                    depth: 2,
                    start_worker: start2,
                    end_worker: start2 + elapsed2,
                    start_total: s2_total,
                    end_total: total_running,
                });
            }

            let end1 = f1.view().spent_raw();
            let _ = f1.finish();
            decisions.push(Decision {
                worker,
                depth: 1,
                start_worker: start1,
                end_worker: end1,
                start_total,
                end_total: total_running,
            });
        }

        let deltas: Vec<clock::ClockDelta> = clocks
            .iter_mut()
            .map(clock::WorkClock::take_delta)
            .collect();
        global.merge_deltas(deltas);
    }

    decisions
}

#[test]
fn strict_prefix_invariance_holds_across_l_and_2l_including_l_equals_1() {
    for workers in [1_u16, 2, 3] {
        for limit in [1_u64, 2, 4, 7] {
            let run_l = simulate_prefix_run(workers, limit, 3, 0xCAFE_BABE);
            let run_2l = simulate_prefix_run(workers, limit * 2, 3, 0xCAFE_BABE);

            let prefix_l: Vec<Decision> = run_l
                .into_iter()
                .filter(|d| d.start_total < limit && d.end_total < limit)
                .collect();
            let prefix_2l: Vec<Decision> = run_2l
                .into_iter()
                .filter(|d| d.start_total < limit && d.end_total < limit)
                .collect();

            assert_eq!(
                prefix_l, prefix_2l,
                "prefix mismatch for workers={workers}, limit={limit}"
            );
        }
    }
}

#[test]
fn clock_frame_clamps_to_parent_deadline_and_restores_depth_on_finish_or_drop() {
    let mut clock = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
    assert_eq!(clock.frame_depth(), 0);
    assert!(!clock.is_frame_expired());

    {
        let mut outer = clock.push_frame(5);
        assert_eq!(outer.depth(), 1);
        outer.record(clock::CounterFamily::Scan, 2);
        assert!(!outer.is_expired());
        assert_eq!(outer.view().spent_raw(), 2);
        assert_eq!(outer.view().family_count(clock::CounterFamily::Scan), 2);
        assert_eq!(outer.view().spent_ticks(), clock::WorkTicks::from_raw(2));

        // Inner requests 10 units, but parent only has 3 units left (deadline = 5).
        {
            let mut inner = outer.push_frame(10);
            assert_eq!(inner.depth(), 2);
            inner.record(clock::CounterFamily::Cut, 2);
            assert!(!inner.is_expired());
            inner.record(clock::CounterFamily::Cut, 1);
            assert!(inner.is_expired());
            assert_eq!(inner.elapsed_raw(), 3);
            // Drop without finish() still restores stack depth.
        }

        assert_eq!(outer.depth(), 1);
        assert!(outer.is_expired());
        assert_eq!(outer.finish(), 5);
    }

    assert_eq!(clock.frame_depth(), 0);
    assert_eq!(clock.spent_raw(), 5);
}

#[test]
fn clock_stack_standalone_and_delta_merge_order_independence() {
    let stack = clock::ClockStack::new();
    assert_eq!(stack.depth(), 0);
    assert_eq!(stack.current_deadline(), None);
    assert!(!stack.is_expired(100));

    let weights = clock::FamilyWeights::default();
    let mut c0 = clock::WorkClock::new(clock::WorkerId::new(0), weights);
    let mut c1 = clock::WorkClock::new(clock::WorkerId::new(1), weights);
    let mut c2 = clock::WorkClock::new(clock::WorkerId::new(2), weights);

    c0.record(clock::CounterFamily::Engine, 64);
    c1.record(clock::CounterFamily::Propagation, 64);
    c2.record(clock::CounterFamily::Setup, 128);

    let d0 = c0.take_delta();
    let d1 = c1.take_delta();
    let d2 = c2.take_delta();

    let mut g_forward = clock::GlobalClock::new(weights);
    g_forward.merge_deltas([d0, d1, d2]);

    let mut g_reversed = clock::GlobalClock::new(weights);
    g_reversed.merge_deltas([d2, d0, d1]);

    assert_eq!(g_forward.total_raw(), g_reversed.total_raw());
    assert_eq!(g_forward.total_ticks(), g_reversed.total_ticks());
    assert_eq!(g_forward.stats(), g_reversed.stats());
    assert_eq!(g_forward.epoch(), 1);
    assert_eq!(g_forward.worker_raw(clock::WorkerId::new(1)), 12);
    assert_eq!(
        g_forward.check(Some(g_forward.total_raw()), None),
        clock::CheckOutcome::Stop(clock::StopReason::WorkLimit)
    );
    assert_eq!(
        g_forward.check(Some(g_forward.total_raw() + 1), None),
        clock::CheckOutcome::Continue
    );
}

#[test]
fn cancel_token_and_deterministic_rng_behave_deterministically() {
    let token = clock::CancelToken::new();
    let clone = token.clone();
    assert!(!token.is_cancelled());
    let g = clock::GlobalClock::new(clock::FamilyWeights::uniform());
    assert_eq!(g.check(None, Some(&token)), clock::CheckOutcome::Continue);

    clone.cancel();
    assert!(token.is_cancelled());
    assert_eq!(
        g.check(None, Some(&token)),
        clock::CheckOutcome::Stop(clock::StopReason::Cancelled)
    );

    let mut r1 = clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0));
    let mut r2 = clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0));
    let seq1: Vec<u64> = (0..16).map(|_| r1.next_u64()).collect();
    let seq2: Vec<u64> = (0..16).map(|_| r2.next_u64()).collect();
    assert_eq!(seq1, seq2);

    let distinct: BTreeSet<u64> = [
        clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(0)).next_u64(),
        clock::DeterministicRng::new(43, 1, 2, clock::WorkerId::new(0)).next_u64(),
        clock::DeterministicRng::new(42, 2, 2, clock::WorkerId::new(0)).next_u64(),
        clock::DeterministicRng::new(42, 1, 3, clock::WorkerId::new(0)).next_u64(),
        clock::DeterministicRng::new(42, 1, 2, clock::WorkerId::new(1)).next_u64(),
    ]
    .into_iter()
    .collect();
    assert_eq!(distinct.len(), 5);

    let mut r3 = clock::DeterministicRng::new(99, 0, 0, clock::WorkerId::MAIN);
    for _ in 0..32 {
        let f = r3.next_f64();
        assert!((0.0..1.0).contains(&f));
        assert!(r3.next_bounded(7) < 7);
    }
    assert_eq!(r3.next_bounded(0), 0);
    assert_eq!(r3.next_bounded(1), 0);

    let mut stats = clock::UnweightedStats::default();
    stats.record(clock::CounterFamily::Polish, 10);
    assert_eq!(stats.total(), 10);
    assert_eq!(clock::WorkTicks::new(2).raw_floor(), 2_048);
}
