use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use milp_core::clock::{
    BudgetCap, CancelToken, CheckOutcome, ClockDelta, ClockStack, CounterFamily, DetClock,
    FamilyWeights, GlobalClock, Ops, ReservePolicy, RunControl, RunLimits, StopCap, StopKind,
    StopReason, UnweightedStats, Work, WorkMark,
};
use milp_core::coord::WorkerId;
use milp_core::exec::{self, Execution, SolveId, WorkerCount};
use proptest::prelude::*;

#[test]
fn work_units_and_ticks_are_exact_binary_shifts() {
    assert_eq!(Work::from_units(1).get(), 1_024);
    assert_eq!(Work::from_ticks(1).get(), 1_048_576);
    assert_eq!(Work::from_ticks(1).to_units(), 1_024);
    assert_eq!(
        Work::from_units(3).saturating_add(Work::from_units(2)),
        Work::from_units(5)
    );
    assert_eq!(
        Work::from_units(2).saturating_sub(Work::from_units(5)),
        Work::ZERO
    );

    let m0 = WorkMark::new(100);
    let m1 = m0.saturating_add(Work::new(50));
    assert_eq!(m1.saturating_since(m0), Work::new(50));
    assert_eq!(m0.saturating_since(m1), Work::ZERO);
}

#[test]
fn clock_guards_separate_budget_and_stop_and_isolate_dummy() {
    let weights = FamilyWeights::default();
    let mut stack = ClockStack::new();
    stack.charge(Work::new(10));

    {
        let mut stop = stack.push_stop(StopCap::new(Work::new(50)));
        let mut budget = stop.push_budget(BudgetCap::new(Work::new(100)));
        assert_eq!(budget.remaining(), Work::new(100));
        assert!(!budget.is_expired());
        budget.charge(Work::new(30));
        assert_eq!(budget.remaining(), Work::new(70));
        assert!(!budget.is_expired());

        let snapshot = budget.view().now();
        {
            let mut dummy = budget.enter_dummy();
            dummy.record(weights, CounterFamily::Cut, Ops::new(9));
            let mut inner = dummy.enter_dummy();
            inner.charge(Work::new(5_000));
            assert_eq!(inner.finish(), Work::new(5_000));
            assert_eq!(
                dummy.finish(),
                weights.price(CounterFamily::Cut, Ops::new(9))
            );
        }
        assert_eq!(budget.view().now(), snapshot);
        assert_eq!(budget.view().ops(CounterFamily::Cut), Ops::ZERO);

        budget.charge(Work::new(20));
        assert_eq!(budget.remaining(), Work::new(50));
        assert!(budget.is_expired());
    }

    assert!(!stack.is_expired());
    assert_eq!(stack.now(), WorkMark::new(60));
}

#[test]
fn global_clock_merges_in_canonical_worker_order_and_respects_cancel_hook() {
    let weights = FamilyWeights::default();
    let mut global = GlobalClock::new(weights);
    let d2 = ClockDelta::new(WorkerId::new(2), UnweightedStats::ZERO, Work::new(20));
    let d0 = ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(5));
    let d1 = ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(15));
    global.merge_deltas([d2, d0, d1]);
    assert_eq!(global.level_work(), Work::new(40));
    assert_eq!(global.epoch(), 1);
    assert_eq!(global.worker_work(WorkerId::new(1)), Work::new(15));

    global.roll_over();
    assert_eq!(global.historical_work(), Work::new(40));
    assert_eq!(global.level_work(), Work::ZERO);
    assert_eq!(global.total_work(), Work::new(40));

    let tripped = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&tripped);
    let token = CancelToken::with_hook(move || flag.load(Ordering::Acquire));
    assert!(token.has_hook());
    assert_eq!(
        global.check(Some(Work::new(100)), Some(&token)),
        CheckOutcome::Continue
    );
    tripped.store(true, Ordering::Release);
    assert_eq!(
        global.check(Some(Work::new(100)), Some(&token)),
        CheckOutcome::Stop(StopReason::Cancelled)
    );

    let det = DetClock::with_cancel(WorkerId::MAIN, weights, token);
    assert!(det.is_stopped());
}

#[test]
fn reserve_policy_preserves_split_invariant() {
    let policy = ReservePolicy::NEED.at_least_one_in(4).at_most_one_in(2);
    for total in [0_u64, 1, 2, 7, 100, u64::MAX] {
        for need in [0_u64, 1, 50, u64::MAX] {
            let (share, reserve) = policy.split(Work::new(total), Work::new(need));
            if total == 0 {
                assert_eq!((share, reserve), (Work::ZERO, Work::ZERO));
            } else {
                assert!(share >= Work::new(1));
                assert_eq!(share.saturating_add(reserve), Work::new(total));
            }
        }
    }
}

#[test]
fn inline_execution_runs_and_isolates_panics() {
    assert!(WorkerCount::new(0).is_err());
    assert!(WorkerCount::new(WorkerCount::MAX + 1).is_err());
    assert_eq!(WorkerCount::ONE.get(), 1);

    let exec = Execution::Inline;
    let out = exec
        .execute_epoch(SolveId::Caller(1), None, WorkerId::get)
        .unwrap();
    assert_eq!(out, vec![0]);

    let cancelled = CancelToken::new();
    cancelled.cancel();
    assert_eq!(
        exec.execute_epoch(SolveId::Caller(2), Some(&cancelled), WorkerId::get),
        Err(exec::Error::Cancelled {
            solve: SolveId::Caller(2)
        })
    );

    let panicked = exec.execute_epoch(SolveId::Caller(3), None, |_| -> u32 {
        panic!("boom");
    });
    assert_eq!(
        panicked,
        Err(exec::Error::WorkerPanicked {
            solve: SolveId::Caller(3),
            worker: Some(WorkerId::MAIN),
        })
    );
}

#[cfg(feature = "threads")]
#[test]
fn thread_pool_enforces_order_nesting_and_panic_isolation() {
    use milp_core::exec::{ThreadPool, ThreadPoolConfig};

    let four = WorkerCount::new(4).unwrap();
    let pool = ThreadPool::new(&ThreadPoolConfig::new(WorkerCount::new(2).unwrap())).unwrap();
    let exec = Execution::Pool {
        pool: pool.clone(),
        workers: four,
    };

    let ids = exec
        .execute_epoch(exec.next_solve_id(), None, WorkerId::get)
        .unwrap();
    assert_eq!(ids, vec![0, 1, 2, 3]);

    // Nested sub_executor must collapse to Inline inside worker tasks.
    let nested_exec = exec.clone();
    let nested_workers = exec
        .execute_epoch(exec.next_solve_id(), None, move |_| {
            nested_exec.sub_executor(four).workers().get()
        })
        .unwrap();
    assert_eq!(nested_workers, vec![1, 1, 1, 1]);

    // Panic in one solve leaves the pool usable for subsequent solves.
    let bad = exec.execute_epoch(exec.next_solve_id(), None, |w| -> u16 {
        assert_ne!(w.get(), 2, "isolated worker panic");
        w.get()
    });
    assert!(matches!(bad, Err(exec::Error::WorkerPanicked { .. })));

    let recovered = exec
        .execute_epoch(exec.next_solve_id(), None, WorkerId::get)
        .unwrap();
    assert_eq!(recovered, vec![0, 1, 2, 3]);

    // Dedicated mode with WorkerCount::ONE and > 1.
    let ded = Execution::Dedicated(WorkerCount::new(3).unwrap());
    assert_eq!(
        ded.execute_epoch(SolveId::Caller(9), None, WorkerId::get)
            .unwrap(),
        vec![0, 1, 2]
    );

    // execute_epoch_with shares one Arc<S> and provides explicit WorkerCtx.
    let shared = Arc::new(10_u16);
    let sums = exec
        .execute_epoch_with(exec.next_solve_id(), None, shared, |ctx, bias| {
            assert_eq!(ctx.inline_execution().workers(), WorkerCount::ONE);
            ctx.worker().get() + *bias
        })
        .unwrap();
    assert_eq!(sums, vec![10, 11, 12, 13]);
}

#[test]
fn run_control_budget_slice_and_absorb_delta_preserve_stats() {
    let weights = FamilyWeights::default();
    let mut clock = DetClock::new(WorkerId::MAIN, weights);
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let inner_res = ctrl.with_budget_slice(BudgetCap::new(Work::new(50)), |sub| {
        assert_eq!(sub.remaining_budget(), Some(Work::new(50)));
        sub.charge_ops_or_stop(CounterFamily::Scan, Ops::new(2))
    });
    assert_eq!(inner_res, Err(StopKind::WorkBudget));
    assert_eq!(ctrl.stop_reason(), None);
    assert_eq!(
        ctrl.clock().stack().stats().get(CounterFamily::Scan),
        Ops::new(2)
    );

    let mut worker_stats = UnweightedStats::ZERO;
    worker_stats.record(CounterFamily::Factorisation, Ops::new(3));
    let delta = ClockDelta::new(WorkerId::new(1), worker_stats, Work::new(24));
    ctrl.absorb_delta(delta);
    assert_eq!(
        ctrl.clock()
            .stack()
            .stats()
            .get(CounterFamily::Factorisation),
        Ops::new(3)
    );
    assert_eq!(ctrl.tallies().ops, 5);
}

proptest! {
    #[test]
    fn clock_delta_merge_is_order_independent(
        w0 in 0_u64..1_000_000,
        w1 in 0_u64..1_000_000,
        w2 in 0_u64..1_000_000,
    ) {
        let weights = FamilyWeights::default();
        let d0 = ClockDelta::new(WorkerId::new(0), UnweightedStats::ZERO, Work::new(w0));
        let d1 = ClockDelta::new(WorkerId::new(1), UnweightedStats::ZERO, Work::new(w1));
        let d2 = ClockDelta::new(WorkerId::new(2), UnweightedStats::ZERO, Work::new(w2));

        let mut g_a = GlobalClock::new(weights);
        let mut g_b = GlobalClock::new(weights);
        g_a.merge_deltas([d0, d1, d2]);
        g_b.merge_deltas([d2, d0, d1]);
        prop_assert_eq!(g_a.total_work(), g_b.total_work());
        prop_assert_eq!(g_a.worker_work(WorkerId::new(0)), g_b.worker_work(WorkerId::new(0)));
        prop_assert_eq!(g_a.worker_work(WorkerId::new(1)), g_b.worker_work(WorkerId::new(1)));
        prop_assert_eq!(g_a.worker_work(WorkerId::new(2)), g_b.worker_work(WorkerId::new(2)));
    }
}
