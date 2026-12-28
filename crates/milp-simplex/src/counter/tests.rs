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
    assert_eq!(primal_work, expected_pivot);
    assert_eq!(dual_work, expected_pivot);
    assert!(refact_work > Work::ZERO);
    assert!(update_work > Work::ZERO);
    assert!(res_work > Work::ZERO);
    assert!(exact_work > Work::ZERO);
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
fn budget_cancel_and_iteration_stops_report_distinct_reasons() {
    let token = CancelToken::new();
    let mut clock = make_clock(Some(token.clone()));
    let mut control = RunControl::new(&mut clock)
        .with_budget(BudgetCap::new(Work::from_units(5)))
        .with_iteration_limit(Some(2));

    control.record_iteration();
    assert_eq!(control.stop_reason(), None);
    control.record_iteration();
    assert_eq!(control.stop_reason(), Some(StopKind::IterationLimit));

    control.reset_tallies();
    control.charge(Work::from_units(5));
    assert_eq!(control.stop_reason(), Some(StopKind::BudgetLimit));

    token.cancel();
    assert_eq!(control.stop_reason(), Some(StopKind::Cancelled));
    assert!(control.is_cancelled());
}

#[test]
fn child_control_inherits_tighter_deadlines_and_merges_tallies() {
    let mut clock = make_clock(None);
    let mut parent = RunControl::new(&mut clock).with_budget(BudgetCap::new(Work::from_units(20)));
    parent.record_iteration();

    let child_tallies = {
        let mut child = parent.child(Some(BudgetCap::new(Work::from_units(4))), None);
        assert_eq!(child.budget_remaining(), Some(Work::from_units(4)));
        child.record_iteration();
        child.charge(Work::from_units(4));
        assert_eq!(child.stop_reason(), Some(StopKind::BudgetLimit));
        child.finish()
    };

    assert_eq!(parent.budget_remaining(), Some(Work::from_units(16)));
    assert_eq!(parent.stop_reason(), None);
    let mut merged = *parent.tallies();
    merged.merge(&child_tallies);
    assert_eq!(merged.iterations, 2);
    assert_eq!(Tallies::ZERO.total_pivots(), 0);
}
