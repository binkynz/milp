//! Unit tests for fixed-point `DetClock`, `QuantizedCap`, `DummyClockGuard`, nested
//! `ClockFrame`s, and strict prefix invariance.

use std::collections::BTreeSet;

use crate::clock::{self, frame};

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
    let weights = clock::FamilyWeights::unit_sub_ticks();
    let mut clocks: Vec<clock::DetClock> = (0..workers_count)
        .map(|w| clock::DetClock::new(clock::WorkerId::new(w), weights))
        .collect();
    let mut global = clock::GlobalClock::new(weights);
    let mut rng = clock::DeterministicRng::new(seed, 0, 0, clock::WorkerId::MAIN);
    let mut decisions = Vec::new();
    let mut total_running = 0_u64;

    while global.check(Some(root_limit), None).is_continue() {
        for clock in &mut clocks {
            let worker = clock.worker();
            let depth_budget = u64::try_from(max_depth).unwrap_or(1);
            let start_total = total_running;
            let mut f1 = clock.push_frame_sub_ticks(depth_budget);
            let start1 = f1.view().spent_sub_ticks();
            f1.record(clock::CounterFamily::Engine, 1);
            total_running = total_running.saturating_add(1);

            let do_nested = rng.next_bounded(2) == 1 && !f1.is_expired();
            if do_nested {
                let start2 = f1.view().spent_sub_ticks();
                let s2_total = total_running;
                let mut f2 = f1.push_frame_sub_ticks(depth_budget.saturating_sub(1).max(1));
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

            let end1 = f1.view().spent_sub_ticks();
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

        let deltas: Vec<clock::ClockDelta> =
            clocks.iter_mut().map(clock::DetClock::take_delta).collect();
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
fn sub_tick_shift_20_and_shift_increments_are_exact() {
    assert_eq!(clock::DetClock::SUB_TICK_SHIFT, 20);
    assert_eq!(clock::DetClock::SUB_TICKS_PER_TICK, 1_048_576);
    assert_eq!(clock::DetClock::WORK_UNIT_SHIFT, 10);
    assert_eq!(clock::DetClock::SUB_TICKS_PER_WORK_UNIT, 1_024);
    assert_eq!(clock::WorkTicks::TICK_SHIFT, 20);
    assert_eq!(clock::WorkTicks::UNITS_PER_TICK, 1_048_576);
    assert_eq!(
        clock::DetClock::sub_ticks_to_work_units(clock::DetClock::SUB_TICKS_PER_TICK),
        1_024
    );
    assert_eq!(clock::DetClock::work_units_to_sub_ticks(1), 1_024);
    assert_eq!(
        clock::DetClock::work_units_to_sub_ticks(500_000),
        512_000_000
    );
    assert_eq!(clock::DetClock::work_units_to_sub_ticks(u64::MAX), u64::MAX);

    let pivot_sub_ticks =
        u64::from(clock::FamilyWeights::default().rate(clock::CounterFamily::Engine))
            * clock::SIMPLEX_PIVOT_OPS;
    assert_eq!(pivot_sub_ticks, 91_136);
    assert_eq!(
        clock::DetClock::sub_ticks_to_work_units(pivot_sub_ticks),
        89
    );

    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    clk.tick(1, clock::DetClock::SUB_TICK_SHIFT);
    assert_eq!(clk.spent_sub_ticks(), 1_048_576);
    assert_eq!(clk.spent_ticks(), clock::WorkTicks::new(1));
    assert!((clk.spent_ticks_f64() - 1.0).abs() < f64::EPSILON);

    clk.tick(3, 19);
    assert_eq!(clk.spent_sub_ticks(), 1_048_576 + 3 * (1_u64 << 19));
    assert_eq!(clk.spent_ticks(), clock::WorkTicks::new(2));

    clk.charge_sub_ticks(1_u64 << 19);
    assert_eq!(clk.spent_ticks(), clock::WorkTicks::new(3));
    assert_eq!(clock::WorkTicks::new(2).sub_ticks_floor(), 2_097_152);
}

#[test]
fn quantized_cap_rounds_up_decimal_buckets_and_preserves_monotonicity() {
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(0),
        clock::QuantizedCap::ZERO
    );
    assert_eq!(clock::QuantizedCap::from_sub_ticks(99).sub_ticks(), 99);
    assert_eq!(clock::QuantizedCap::from_sub_ticks(100).sub_ticks(), 100);
    assert_eq!(clock::QuantizedCap::from_sub_ticks(101).sub_ticks(), 110);
    assert_eq!(clock::QuantizedCap::from_sub_ticks(999).sub_ticks(), 1_000);
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(1_001).sub_ticks(),
        1_100
    );
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(9_999).sub_ticks(),
        10_000
    );
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(10_001).sub_ticks(),
        11_000
    );
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(99_999).sub_ticks(),
        100_000
    );
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(100_001).sub_ticks(),
        110_000
    );

    assert_eq!(clock::QuantizedCap::from_ticks(123).ticks_floor(), 130);
    assert_eq!(clock::QuantizedCap::from_ticks(123).ticks_ceil(), 130);
    assert_eq!(
        clock::QuantizedCap::from_ticks_f64(f64::NAN),
        clock::QuantizedCap::ZERO
    );
    assert_eq!(
        clock::QuantizedCap::from_ticks_f64(-5.0),
        clock::QuantizedCap::ZERO
    );
    assert_eq!(
        clock::QuantizedCap::from_ticks_f64(f64::INFINITY),
        clock::QuantizedCap::UNBOUNDED
    );

    let samples = [
        0.0_f64,
        0.5,
        1.0,
        99.999_99,
        100.0,
        100.0 + 1e-12,
        123.4,
        999.0,
        1_000.0,
        12_345.6,
        100_000.0,
        1_000_001.2,
    ];
    for pair in samples.windows(2) {
        if let [a, b] = pair {
            assert!(
                clock::QuantizedCap::from_ticks_f64(*a) <= clock::QuantizedCap::from_ticks_f64(*b),
                "non-monotone quantized cap across {a} -> {b}"
            );
        }
    }
}

#[test]
fn dummy_clock_guard_isolates_probes_nesting_and_deltas() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );

    {
        let mut outer = clk.push_frame_sub_ticks(10);
        outer.record(clock::CounterFamily::Engine, 4);
        assert_eq!(outer.view().spent_sub_ticks(), 4);

        {
            let mut dummy = outer.enter_dummy();
            assert!(dummy.clock_mut().is_dummy());
            assert_eq!(dummy.clock_mut().dummy_depth(), 1);
            assert_eq!(dummy.view().spent_sub_ticks(), 0);

            {
                let mut probe_frame = dummy.clock_mut().push_frame_sub_ticks(3);
                probe_frame.record(clock::CounterFamily::Cut, 2);
                assert!(!probe_frame.is_expired());
                probe_frame.record(clock::CounterFamily::Cut, 2);
                assert!(probe_frame.is_expired());

                // Nested dummy scope restores inner dummy state.
                let mut inner_dummy = probe_frame.enter_dummy();
                assert_eq!(inner_dummy.clock_mut().dummy_depth(), 2);
                inner_dummy.clock_mut().charge_sub_ticks(50);
                assert_eq!(inner_dummy.finish(), 50);
                assert_eq!(probe_frame.view().spent_sub_ticks(), 4);
            }

            // Calling take_delta() during dummy mode emits zero delta.
            assert_eq!(
                dummy.clock_mut().take_delta(),
                clock::ClockDelta::zero(clock::WorkerId::MAIN)
            );
            assert_eq!(dummy.finish(), 4);
        }

        assert!(!outer.clock_mut().is_dummy());
        assert_eq!(outer.depth(), 1);
        assert_eq!(outer.view().spent_sub_ticks(), 4);
        assert_eq!(outer.view().family_count(clock::CounterFamily::Engine), 4);
        assert_eq!(outer.view().family_count(clock::CounterFamily::Cut), 0);
        assert!(!outer.is_expired());
        assert_eq!(outer.finish(), 4);
    }

    assert_eq!(clk.spent_sub_ticks(), 4);
    assert_eq!(clk.dummy_sub_ticks_total(), 54);
    assert_eq!(clk.take_delta().sub_ticks(), 4);
}

#[test]
fn clock_frame_clamps_to_parent_deadline_and_restores_depth_on_finish_or_drop() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    assert_eq!(clk.frame_depth(), 0);
    assert!(!clk.is_frame_expired());

    {
        let mut outer = clk.push_frame_sub_ticks(5);
        assert_eq!(outer.depth(), 1);
        outer.record(clock::CounterFamily::Scan, 2);
        assert!(!outer.is_expired());
        assert_eq!(outer.view().spent_sub_ticks(), 2);
        assert_eq!(outer.view().family_count(clock::CounterFamily::Scan), 2);
        assert_eq!(
            outer.view().spent_ticks(),
            clock::WorkTicks::from_sub_ticks(2)
        );

        // Inner requests 10 sub-ticks, but parent only has 3 sub-ticks left (deadline = 5).
        {
            let mut inner = outer.push_frame_sub_ticks(10);
            assert_eq!(inner.depth(), 2);
            inner.record(clock::CounterFamily::Cut, 2);
            assert!(!inner.is_expired());
            inner.record(clock::CounterFamily::Cut, 1);
            assert!(inner.is_expired());
            assert_eq!(inner.elapsed_sub_ticks(), 3);
        }

        assert_eq!(outer.depth(), 1);
        assert!(outer.is_expired());
        assert_eq!(outer.finish(), 5);
    }

    assert_eq!(clk.frame_depth(), 0);
    assert_eq!(clk.spent_sub_ticks(), 5);
}

#[test]
fn budget_remaining_ignores_stop_caps_across_nesting_ladder() {
    let weights = clock::FamilyWeights::default();
    for budget in [8_u64, 64, 512] {
        for stop_div in [1_u64, 2, 4] {
            let stop = (budget / stop_div).max(1);
            let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, weights);
            assert_eq!(clk.frame_budget_remaining_sub_ticks(), None);
            let mut outer = clk.push_frame_sub_ticks(budget);
            assert_eq!(outer.budget_remaining_sub_ticks(), Some(budget));
            {
                // A stop cap tightens expiry but never the visible budget.
                let mut stop_frame = outer.push_stop_frame_sub_ticks(stop);
                assert_eq!(stop_frame.budget_remaining_sub_ticks(), Some(budget));
                stop_frame.charge_sub_ticks(stop);
                assert!(stop_frame.is_expired());
                assert_eq!(
                    stop_frame.budget_remaining_sub_ticks(),
                    Some(budget.saturating_sub(stop))
                );
                {
                    let inner = stop_frame
                        .clock_mut()
                        .push_bounded_frame_sub_ticks(budget.saturating_mul(2), Some(1));
                    // The enclosing budget still binds; the child's larger budget cannot widen it.
                    assert_eq!(
                        inner.budget_remaining_sub_ticks(),
                        Some(budget.saturating_sub(stop))
                    );
                    assert!(inner.is_expired());
                }
            }
            let _ = outer.finish();
            assert_eq!(clk.frame_budget_remaining_sub_ticks(), None);
            {
                // A stop frame with no enclosing budget exposes no budget at all.
                let stop_only = clk.push_stop_frame_sub_ticks(stop);
                assert_eq!(stop_only.budget_remaining_sub_ticks(), None);
                assert!(!stop_only.is_expired());
            }
        }
    }
}

#[test]
fn global_clock_merges_order_independently_and_rolls_over_historical_offset() {
    let stack = clock::ClockStack::new();
    assert_eq!(stack.depth(), 0);
    assert_eq!(stack.current_deadline(), None);
    assert!(!stack.is_expired(100));

    let weights = clock::FamilyWeights::default();
    let mut c0 = clock::DetClock::new(clock::WorkerId::new(0), weights);
    let mut c1 = clock::DetClock::new(clock::WorkerId::new(1), weights);
    let mut c2 = clock::DetClock::new(clock::WorkerId::new(2), weights);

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

    assert_eq!(
        g_forward.cumulative_sub_ticks(),
        g_reversed.cumulative_sub_ticks()
    );
    assert_eq!(g_forward.total_ticks(), g_reversed.total_ticks());
    assert_eq!(g_forward.stats(), g_reversed.stats());
    assert_eq!(g_forward.epoch(), 1);
    assert_eq!(
        g_forward.worker_sub_ticks(clock::WorkerId::new(1)),
        64 * 192
    );
    assert_eq!(
        g_forward.check(Some(g_forward.cumulative_sub_ticks()), None),
        clock::CheckOutcome::Stop(clock::StopReason::WorkLimit)
    );
    assert_eq!(
        g_forward.check(Some(g_forward.cumulative_sub_ticks() + 1), None),
        clock::CheckOutcome::Continue
    );

    let phase0_total = g_forward.cumulative_sub_ticks();
    g_forward.roll_over();
    assert_eq!(g_forward.level_sub_ticks(), 0);
    assert_eq!(g_forward.historical_sub_ticks(), phase0_total);
    assert_eq!(g_forward.cumulative_sub_ticks(), phase0_total);

    let mut c0_next = clock::DetClock::new(clock::WorkerId::new(0), weights);
    c0_next.record(clock::CounterFamily::Engine, 10);
    g_forward.merge_deltas([c0_next.take_delta()]);
    assert_eq!(g_forward.level_sub_ticks(), 160);
    assert_eq!(g_forward.cumulative_sub_ticks(), phase0_total + 160);
    assert_eq!(
        g_forward
            .cumulative_stats()
            .get(clock::CounterFamily::Engine),
        74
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
}

#[test]
fn clock_and_nested_frames_saturate_cleanly_at_u64_max() {
    assert_eq!(
        clock::QuantizedCap::from_ticks(u64::MAX),
        clock::QuantizedCap::UNBOUNDED
    );
    assert_eq!(
        clock::QuantizedCap::from_sub_ticks(u64::MAX),
        clock::QuantizedCap::UNBOUNDED
    );

    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    clk.charge_sub_ticks(u64::MAX - 2);
    assert_eq!(clk.spent_sub_ticks(), u64::MAX - 2);

    {
        let mut outer = clk.push_frame_sub_ticks(10);
        assert!(!outer.is_expired());
        assert_eq!(outer.budget_remaining_sub_ticks(), Some(2));
        {
            let mut inner = outer.push_frame_sub_ticks(u64::MAX);
            assert!(!inner.is_expired());
            inner.tick(u64::MAX, 63);
            assert_eq!(inner.view().spent_sub_ticks(), u64::MAX);
            assert!(inner.is_expired());
            inner.tick(1, u32::MAX);
            assert_eq!(inner.view().spent_sub_ticks(), u64::MAX);
        }
        assert!(outer.is_expired());
        assert_eq!(outer.budget_remaining_sub_ticks(), Some(0));
    }

    // Zero-cap frame pushed at u64::MAX is immediately expired without overflow.
    let zero_frame = clk.push_frame_sub_ticks(0);
    assert!(zero_frame.is_expired());
    assert_eq!(zero_frame.finish(), 0);
}

#[test]
fn stop_remaining_includes_enclosing_stop_cap_while_budget_remaining_excludes_it() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );

    let mut stop = clk.push_stop_frame_sub_ticks(10);
    assert_eq!(stop.budget_remaining_sub_ticks(), None);
    assert_eq!(stop.stop_remaining_sub_ticks(), 10);

    {
        let mut inner = stop.push_frame_sub_ticks(100);
        assert_eq!(inner.budget_remaining_sub_ticks(), Some(100));
        assert_eq!(inner.stop_remaining_sub_ticks(), 10);

        inner.record(clock::CounterFamily::Engine, 6);
        assert_eq!(inner.budget_remaining_sub_ticks(), Some(94));
        assert_eq!(inner.stop_remaining_sub_ticks(), 4);
        assert!(!inner.is_expired());

        inner.record(clock::CounterFamily::Engine, 7);
        assert_eq!(inner.budget_remaining_sub_ticks(), Some(87));
        assert_eq!(inner.stop_remaining_sub_ticks(), 0);
        assert!(inner.is_expired());
    }

    assert_eq!(stop.stop_remaining_sub_ticks(), 0);
    assert!(stop.is_expired());
}

#[test]
fn record_scan_charges_like_a_scan_record() {
    let weights = clock::FamilyWeights::default();
    let mut scanned = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let mut recorded = scanned.clone();
    for len in [0_usize, 1, 37, usize::MAX] {
        scanned.record_scan(len);
        recorded.record(
            clock::CounterFamily::Scan,
            u64::try_from(len).unwrap_or(u64::MAX),
        );
        assert_eq!(scanned.spent_sub_ticks(), recorded.spent_sub_ticks());
        assert_eq!(scanned.stats(), recorded.stats());
    }
}

#[test]
fn absorb_matches_a_single_delta_merge_and_flushes_once() {
    let weights = clock::FamilyWeights::default();
    let mut absorbed = clock::GlobalClock::new(weights);
    let mut merged = clock::GlobalClock::new(weights);
    let mut clk = clock::DetClock::new(clock::WorkerId::new(3), weights);

    for ops in [5_u64, 0, 11] {
        clk.record(clock::CounterFamily::Cut, ops);
        let mut twin = clk.clone();
        let delta = twin.take_delta();
        merged.merge_deltas([delta]);

        assert_eq!(absorbed.absorb(&mut clk), delta.sub_ticks());
        assert_eq!(clk.unflushed_sub_ticks(), 0);
        assert_eq!(
            absorbed.cumulative_sub_ticks(),
            merged.cumulative_sub_ticks()
        );
        assert_eq!(absorbed.stats(), merged.stats());
        assert_eq!(absorbed.epoch(), merged.epoch());
        assert_eq!(
            absorbed.worker_sub_ticks(clk.worker()),
            clk.spent_sub_ticks()
        );
    }

    let before = absorbed.cumulative_sub_ticks();
    let mut probe = clk.enter_dummy();
    probe.clock_mut().record_scan(100);
    assert_eq!(absorbed.absorb(probe.clock_mut()), 0);
    assert_eq!(absorbed.cumulative_sub_ticks(), before);
}

#[test]
fn run_with_stop_bounds_expiry_only_and_restores_the_stack() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    for zero in [clock::ZeroStop::FloorToOne, clock::ZeroStop::AlreadyExpired] {
        let unbounded = clk.run_with_stop(None, zero, |inner| inner.frame_depth());
        assert_eq!((unbounded.value, unbounded.expired), (0, false));

        let seen = clk.run_with_stop(Some(2), zero, |inner| {
            inner.charge_sub_ticks(1);
            let early = inner.is_frame_expired();
            inner.charge_sub_ticks(1);
            (
                early,
                inner.is_frame_expired(),
                inner.frame_budget_remaining_sub_ticks(),
            )
        });
        assert_eq!(seen.value, (false, true, None));
        assert!(seen.expired);

        let short = clk.run_with_stop(Some(2), zero, |inner| inner.charge_sub_ticks(1));
        assert!(!short.expired);
        assert_eq!(clk.frame_depth(), 0);
    }
}

#[test]
fn run_with_stop_reads_a_zero_stop_as_asked() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );

    let floored = clk.run_with_stop(Some(0), clock::ZeroStop::FloorToOne, |inner| {
        let on_entry = inner.is_frame_expired();
        inner.charge_sub_ticks(1);
        on_entry
    });
    assert_eq!((floored.value, floored.expired), (false, true));

    let exact = clk.run_with_stop(Some(0), clock::ZeroStop::AlreadyExpired, |inner| {
        inner.is_frame_expired()
    });
    assert_eq!((exact.value, exact.expired), (true, true));
}

#[test]
fn effective_stop_remaining_reads_the_nearest_deadline_of_either_role() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    assert_eq!(clk.effective_stop_remaining_sub_ticks(), None);

    let mut budget = clk.push_frame_sub_ticks(10);
    assert_eq!(
        budget.clock_mut().effective_stop_remaining_sub_ticks(),
        Some(10)
    );
    let mut stop = budget.push_stop_frame_sub_ticks(4);
    stop.charge_sub_ticks(3);
    assert_eq!(
        stop.clock_mut().effective_stop_remaining_sub_ticks(),
        Some(1)
    );
    // The planning budget never shows the stop.
    assert_eq!(stop.budget_remaining_sub_ticks(), Some(7));
    stop.charge_sub_ticks(5);
    assert_eq!(
        stop.clock_mut().effective_stop_remaining_sub_ticks(),
        Some(0)
    );
    drop(stop);
    assert_eq!(
        budget.clock_mut().effective_stop_remaining_sub_ticks(),
        Some(2)
    );
}

#[test]
fn typed_frames_match_untyped_frames_across_nesting_ladder() {
    let weights = clock::FamilyWeights::unit_sub_ticks();
    let caps = [0_u64, 1, 7, 64, u64::MAX];
    for start in [0_u64, 5, u64::MAX - 3] {
        for outer_budget in caps {
            for stop in caps {
                for inner_budget in caps {
                    let mut typed = clock::DetClock::new(clock::WorkerId::MAIN, weights);
                    typed.charge_sub_ticks(start);
                    let mut untyped = typed.clone();

                    let mut outer = typed.push_budget_frame_sub_ticks(outer_budget, None);
                    let mut outer_ref = untyped.push_frame_sub_ticks(outer_budget);
                    let mut mid = outer.push_typed_stop_frame_sub_ticks(stop);
                    let mut mid_ref = outer_ref.push_stop_frame_sub_ticks(stop);
                    mid.charge_sub_ticks(3);
                    mid_ref.charge_sub_ticks(3);
                    assert_eq!(mid.is_expired(), mid_ref.is_expired());
                    assert_eq!(
                        mid.stop_remaining_sub_ticks(),
                        mid_ref.stop_remaining_sub_ticks()
                    );

                    let inner = mid.push_budget_frame_sub_ticks(inner_budget, Some(9));
                    let inner_ref = mid_ref
                        .clock_mut()
                        .push_bounded_frame_sub_ticks(inner_budget, Some(9));
                    assert_eq!(
                        Some(inner.budget_remaining_sub_ticks()),
                        inner_ref.budget_remaining_sub_ticks()
                    );
                    assert_eq!(
                        inner.stop_remaining_sub_ticks(),
                        inner_ref.stop_remaining_sub_ticks()
                    );
                    assert_eq!(inner.is_expired(), inner_ref.is_expired());
                    assert_eq!(inner.depth(), 3);
                    assert_eq!(inner.finish(), 0);

                    assert_eq!(mid.depth(), 2);
                    drop(mid);
                    assert_eq!(outer.depth(), 1);
                    let _ = outer.finish();
                    assert_eq!(typed.frame_depth(), 0);
                }
            }
        }
    }
}

#[test]
fn budget_frame_reports_its_budget_unaffected_by_stops() {
    let mut clk = clock::DetClock::new(
        clock::WorkerId::MAIN,
        clock::FamilyWeights::unit_sub_ticks(),
    );
    let mut budget = clk.push_budget_frame_sub_ticks(10, Some(4));
    assert_eq!(budget.budget_remaining_sub_ticks(), 10);
    assert_eq!(budget.stop_remaining_sub_ticks(), 4);

    budget.record(clock::CounterFamily::Engine, 4);
    assert!(budget.is_expired());
    assert_eq!(budget.budget_remaining_sub_ticks(), 6);
    assert_eq!(budget.stop_remaining_sub_ticks(), 0);

    // A wider child budget cannot exceed what the parent has left.
    let child = budget.push_budget_frame_sub_ticks(100, None);
    assert_eq!(child.budget_remaining_sub_ticks(), 6);
    drop(child);

    budget.tick(50, 0);
    assert_eq!(budget.budget_remaining_sub_ticks(), 0);
    assert_eq!(budget.elapsed_sub_ticks(), 54);
    assert_eq!(budget.finish(), 54);
}

#[test]
fn clock_stack_tracks_budget_and_stop_deadlines_separately() {
    let budget = |cap| frame::FrameCaps {
        budget_sub_ticks: Some(cap),
        stop_sub_ticks: None,
    };
    let stop = |cap| frame::FrameCaps {
        budget_sub_ticks: None,
        stop_sub_ticks: Some(cap),
    };
    let deadlines = |stack: &clock::ClockStack| {
        (
            stack.current_budget_deadline(),
            stack.current_stop_deadline(),
            stack.current_deadline(),
        )
    };

    let mut stack = clock::ClockStack::new();
    assert_eq!(deadlines(&stack), (None, None, None));
    stack.push(0, budget(50));
    assert_eq!(deadlines(&stack), (Some(50), None, Some(50)));
    stack.push(10, stop(20));
    assert_eq!(deadlines(&stack), (Some(50), Some(30), Some(30)));
    stack.push(12, stop(100));
    assert_eq!(deadlines(&stack), (Some(50), Some(30), Some(30)));
    stack.push(12, budget(5));
    assert_eq!(deadlines(&stack), (Some(17), Some(30), Some(17)));
    stack.truncate(2);
    assert_eq!(deadlines(&stack), (Some(50), Some(30), Some(30)));
}

#[test]
fn budgeted_keeps_how_the_computation_ended() {
    let outcomes = [
        (clock::Budgeted::Complete(3_u32), true, Some(3)),
        (
            clock::Budgeted::Incomplete { partial: Some(3) },
            false,
            Some(3),
        ),
        (clock::Budgeted::Incomplete { partial: None }, false, None),
        (
            clock::Budgeted::Cancelled { partial: Some(3) },
            false,
            Some(3),
        ),
        (clock::Budgeted::Cancelled { partial: None }, false, None),
    ];
    for (outcome, complete, partial) in outcomes {
        assert_eq!(outcome.is_complete(), complete, "{outcome:?}");
        assert_eq!(outcome.into_partial(), partial, "{outcome:?}");
        let mapped = outcome.map(|v| v * 2);
        assert_eq!(
            std::mem::discriminant(&mapped),
            std::mem::discriminant(&outcome),
            "map must not change how {outcome:?} ended"
        );
        assert_eq!(mapped.into_partial(), partial.map(|v| v * 2));
    }
}

/// A finished empty answer and an expired search without one stay distinguishable.
#[test]
fn budgeted_separates_a_proven_empty_answer_from_an_expired_search() {
    let proven_empty: clock::Budgeted<Option<u32>> = clock::Budgeted::Complete(None);
    let expired: clock::Budgeted<Option<u32>> = clock::Budgeted::Incomplete { partial: None };
    assert_ne!(proven_empty, expired);
    assert_eq!(proven_empty.into_partial(), Some(None));
    assert_eq!(expired.into_partial(), None);
}
