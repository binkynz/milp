use core::num::NonZeroU64;
use core::sync::atomic::{AtomicU64, Ordering};

use milp_core::clock::{
    BudgetCap, CancelToken, CounterFamily, DetClock, FamilyWeights, Ops, SIMPLEX_PIVOT_OPS, Work,
};
use milp_core::coord::WorkerId;

use super::{RunControl, StopCap, StopKind, Tallies};

fn make_clock(cancel: Option<CancelToken>) -> DetClock {
    let weights = FamilyWeights::default();
    match cancel {
        Some(token) => DetClock::with_cancel(WorkerId::new(0), weights, token),
        None => DetClock::new(WorkerId::new(0), weights),
    }
}

#[test]
fn records_pivots_and_tallies_deterministically() {
    let mut clock = make_clock(None);
    let mut control = RunControl::new(&mut clock);

    let mark = control.mark();
    control.record_iteration();
    let primal_work = control.record_primal_pivot();
    let dual_work = control.record_dual_pivot();
    let refact_work = control.record_refactorization(Ops::new(50));
    let update_work = control.record_update(Ops::new(10));
    let res_work = control.record_residual_check(Ops::new(5));
    let exact_work = control.record_exact_check(Ops::new(3));

    let expected_pivot = FamilyWeights::default().price(CounterFamily::Engine, SIMPLEX_PIVOT_OPS);
    let expected_exact = FamilyWeights::default().price(CounterFamily::Correction384, Ops::new(3));
    assert_eq!(primal_work, expected_pivot);
    assert_eq!(dual_work, expected_pivot);
    assert_eq!(exact_work, expected_exact);
    assert!(refact_work > Work::ZERO);
    assert!(update_work > Work::ZERO);
    assert!(res_work > Work::ZERO);
    assert_eq!(control.since(mark), control.elapsed());

    let tallies = control.finish();
    assert_eq!(tallies.iterations, 1);
    assert_eq!(tallies.primal_pivots, 1);
    assert_eq!(tallies.dual_pivots, 1);
    assert_eq!(tallies.total_pivots(), 2);
    assert_eq!(tallies.refactorizations, 1);
    assert_eq!(tallies.updates, 1);
    assert_eq!(tallies.residual_checks, 1);
    assert_eq!(tallies.exact_checks, 1);
}

#[test]
fn stop_cap_does_not_leak_into_budget_remaining() {
    let mut clock = make_clock(None);
    let mut control = RunControl::new(&mut clock)
        .with_budget(BudgetCap::new(Work::from_units(10)))
        .with_stop(StopCap::new(Work::from_units(3)));

    assert_eq!(control.budget_remaining(), Some(Work::from_units(10)));
    assert!(!control.is_stopped());

    control.charge(Work::from_units(3));
    assert_eq!(control.budget_remaining(), Some(Work::from_units(7)));
    assert_eq!(control.stop_reason(), Some(StopKind::WorkLimit));
    assert!(control.is_stopped());
}

#[test]
fn supports_multiple_cancel_tokens_and_work_ceiling() {
    let tok1 = CancelToken::new();
    let tok2 = CancelToken::new();
    let ceiling = AtomicU64::new(Work::from_units(5).get());
    let mut clock = make_clock(None);
    let mut control = RunControl::new(&mut clock)
        .with_cancel(&tok1)
        .with_cancel(&tok2)
        .with_work_ceiling(&ceiling);

    assert_eq!(control.stop_reason(), None);
    control.charge(Work::from_units(5));
    assert_eq!(control.stop_reason(), None);
    control.charge(Work::from_units(1));
    assert_eq!(control.stop_reason(), Some(StopKind::WorkLimit));

    ceiling.store(u64::MAX, Ordering::Relaxed);
    assert_eq!(control.stop_reason(), None);
    tok1.cancel();
    assert_eq!(control.stop_reason(), Some(StopKind::Cancelled));
}

#[test]
fn scope_subtracts_iterations_delegates_clock_stack_and_merges_on_err() {
    let mut clock = make_clock(None);
    let mut parent = RunControl::new(&mut clock)
        .with_budget(BudgetCap::new(Work::from_units(20)))
        .with_iteration_limit(Some(5));
    parent.record_iteration();
    parent.record_iteration();

    let res: Result<(), ()> = parent.scope(
        Some(BudgetCap::new(Work::from_units(4))),
        None,
        NonZeroU64::new(10),
        |child| {
            assert_eq!(child.budget_remaining(), Some(Work::from_units(4)));
            child.record_iteration();
            child.record_iteration();
            child.record_iteration();
            assert_eq!(child.stop_reason(), Some(StopKind::IterationLimit));
            child.charge(Work::from_units(4));
            assert_eq!(child.stop_reason(), Some(StopKind::BudgetLimit));
            Err(())
        },
    );
    assert_eq!(res, Err(()));
    assert_eq!(parent.budget_remaining(), Some(Work::from_units(16)));
    assert_eq!(parent.tallies().iterations, 5);
    assert_eq!(parent.stop_reason(), Some(StopKind::IterationLimit));
    assert_eq!(Tallies::ZERO.total_pivots(), 0);
}

#[test]
fn run_control_determinism_and_stop_precedence() {
    let mut clock = make_clock(None);
    let cancel = CancelToken::new();
    let mut control = RunControl::new(&mut clock)
        .with_budget(BudgetCap::new(Work::new(100)))
        .with_stop(StopCap::new(Work::new(500)))
        .with_cancel(&cancel)
        .with_iteration_limit(Some(2));

    assert_eq!(control.stop_reason(), None);
    control.record_iteration();
    control.record_iteration();
    assert_eq!(control.stop_reason(), Some(StopKind::IterationLimit));

    cancel.cancel();
    assert_eq!(control.stop_reason(), Some(StopKind::Cancelled));

    let mut c1 = make_clock(None);
    let mut c2 = make_clock(None);
    let mut r1 = RunControl::new(&mut c1);
    let mut r2 = RunControl::new(&mut c2);
    let _ = r1.record_refactorization(Ops::new(12));
    let _ = r1.record_update(Ops::new(5));
    let _ = r2.record_refactorization(Ops::new(12));
    let _ = r2.record_update(Ops::new(5));
    assert_eq!(r1.elapsed(), r2.elapsed());
    assert_eq!(r1.finish(), r2.finish());
}
