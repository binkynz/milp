//! Unit tests for `types` (policy, slots, errors, and run control).

use std::sync::atomic::{AtomicU64, Ordering};

use milp_core::clock::{
    CancelToken, CounterFamily, Deadline, DetClock, FamilyWeights, Ops, Work, WorkMark,
};
use milp_core::coord::WorkerId;

use super::{
    Col, ColumnKind, EngineKind, Error, LpCol, LpRow, Policy, PresolveMode, PricingMode,
    RunControl, RunLimits, ScalingMode, SolveStrategy, Stage, StopKind, Tallies, classify_col,
    logical_col, structural_col,
};

fn make_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

#[test]
fn policy_defaults_and_valid_setters() {
    let base = Policy::new();
    assert_eq!(base.engine(), EngineKind::Auto);
    assert_eq!(base.strategy(), SolveStrategy::Simplex);
    assert_eq!(base.presolve(), PresolveMode::Standard);
    assert_eq!(base.scaling(), ScalingMode::Equilibrate);
    assert_eq!(base.pricing(), PricingMode::SteepestEdge);
    assert!(base.primal_tol() > 0.0 && base.primal_tol() < 1.0);
    assert!(base.dual_tol() > 0.0 && base.dual_tol() < 1.0);
    assert!(base.growth_limit() >= 1.0);
    assert!(base.min_edge_weight() > 0.0);

    let updated = base
        .with_primal_tol(1e-8)
        .and_then(|p| p.with_dual_tol(1e-8))
        .and_then(|p| p.with_pivot_tol(1e-10))
        .and_then(|p| p.with_zero_tol(1e-13))
        .and_then(|p| p.with_markowitz_tol(0.25))
        .and_then(|p| p.with_growth_limit(1e5))
        .and_then(|p| p.with_min_edge_weight(1e-5))
        .and_then(|p| p.with_scale_max_exp(20_i8))
        .map(|p| {
            p.with_scale_max_passes(4)
                .with_engine(EngineKind::Dual)
                .with_strategy(SolveStrategy::Auto)
                .with_presolve(PresolveMode::Off)
                .with_scaling(ScalingMode::Off)
                .with_pricing(PricingMode::Dantzig)
        });
    let Ok(updated) = updated else {
        panic!("valid policy setters must succeed");
    };
    assert_eq!(updated.engine(), EngineKind::Dual);
    assert_eq!(updated.strategy(), SolveStrategy::Auto);
    assert_eq!(updated.presolve(), PresolveMode::Off);
    assert_eq!(updated.scaling(), ScalingMode::Off);
    assert_eq!(updated.pricing(), PricingMode::Dantzig);
    assert_eq!(updated.scale_max_exp(), 20);
    assert_eq!(updated.scale_max_passes(), 4);
}

#[test]
fn policy_rejects_invalid_values() {
    let base = Policy::new();
    assert!(matches!(
        base.with_primal_tol(0.0),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_primal_tol(1.0),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_dual_tol(f64::NAN),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_pivot_tol(-1e-9),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_zero_tol(1.5),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_markowitz_tol(0.0),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_growth_limit(0.5),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_min_edge_weight(0.0),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_scale_max_exp(-1_i8),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_scale_max_exp(61_i8),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_refactor_max_updates(0),
        Err(Error::InvalidPolicy(_))
    ));
    assert!(matches!(
        base.with_refactor_growth_trigger(0.9),
        Err(Error::InvalidPolicy(_))
    ));
}

#[test]
fn slot_conversions_and_classification() {
    let c0 = LpCol::new(0);
    let c2 = LpCol::new(2);
    let r1 = LpRow::new(1);
    assert_eq!(structural_col(c0), Col::new(0));
    assert_eq!(structural_col(c2), Col::new(2));
    assert_eq!(logical_col(3, r1), Ok(Col::new(4)));
    assert_eq!(
        classify_col(3, 2, Col::new(2)),
        Some(ColumnKind::Structural(c2))
    );
    assert_eq!(
        classify_col(3, 2, Col::new(4)),
        Some(ColumnKind::Logical(r1))
    );
    assert_eq!(classify_col(3, 2, Col::new(5)), None);
    assert!(matches!(
        logical_col(usize::MAX, LpRow::new(1)),
        Err(Error::Capacity(_))
    ));
}

#[test]
fn run_control_iter_budget_stop_ceiling_cancel_and_cutoff() {
    // Iteration limit.
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(2));
    assert_eq!(ctrl.record_iteration(), Ok(()));
    assert_eq!(
        ctrl.record_iteration(),
        Err(Error::LimitReached(StopKind::IterLimit))
    );
    assert_eq!(ctrl.stop_reason(), Some(StopKind::IterLimit));

    // Planning budget deadline.
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_budget_deadline(Deadline::at(WorkMark::new(32))),
    );
    assert_eq!(ctrl.remaining_budget(), Some(Work::new(32)));
    assert!(!ctrl.charge_ops(CounterFamily::Engine, Ops::new(4)));
    assert_eq!(ctrl.stop_reason(), Some(StopKind::WorkBudget));

    // Hard stop deadline.
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_stop_deadline(Deadline::at(WorkMark::new(10))),
    );
    assert!(!ctrl.charge_ops(CounterFamily::Engine, Ops::new(2)));
    assert_eq!(ctrl.stop_reason(), Some(StopKind::WorkStop));

    // Atomic race ceiling.
    let ceiling = AtomicU64::new(16);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded()).with_ceiling(&ceiling);
    assert!(!ctrl.charge_ops(CounterFamily::Engine, Ops::new(2)));
    assert_eq!(ctrl.stop_reason(), Some(StopKind::RaceCeiling));
    ceiling.store(100, Ordering::Release);
    assert_eq!(ctrl.stop_reason(), Some(StopKind::RaceCeiling));

    // Cooperative cancel token.
    let token = CancelToken::new();
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded()).with_cancel(&token);
    assert!(!ctrl.is_stopped());
    token.cancel();
    assert!(ctrl.is_stopped());
    assert_eq!(ctrl.stop_reason(), Some(StopKind::Cancelled));

    // Objective cutoff (including signed zero normalization).
    let mut clock = make_clock();
    let Ok(limits) = RunLimits::unbounded().with_cutoff(10.0) else {
        panic!("finite cutoff must succeed");
    };
    let mut ctrl = RunControl::new(&mut clock, limits);
    assert_eq!(ctrl.check_min_cutoff(5.0), Ok(()));
    assert_eq!(
        ctrl.check_min_cutoff(10.0),
        Err(Error::LimitReached(StopKind::Cutoff))
    );
    assert_eq!(ctrl.stop_reason(), Some(StopKind::Cutoff));
    assert!(matches!(
        RunLimits::unbounded().with_cutoff(f64::INFINITY),
        Err(Error::InvalidPolicy(_))
    ));

    let mut clock = make_clock();
    let Ok(z_limits) = RunLimits::unbounded().with_cutoff(0.0) else {
        panic!("zero cutoff");
    };
    let mut ctrl = RunControl::new(&mut clock, z_limits);
    assert_eq!(
        ctrl.check_min_cutoff(-0.0),
        Err(Error::LimitReached(StopKind::Cutoff))
    );
    assert_eq!(ctrl.stop_reason(), Some(StopKind::Cutoff));
}

#[test]
fn tallies_merge_and_error_stage_display() {
    let mut a = Tallies {
        iterations: 3,
        refactorizations: 1,
        exact_solves: 2,
        ops: 100,
        work: Work::new(500),
    };
    let b = Tallies {
        iterations: 7,
        refactorizations: 4,
        exact_solves: 5,
        ops: 250,
        work: Work::new(900),
    };
    a.merge(&b);
    assert_eq!(a.iterations, 10);
    assert_eq!(a.refactorizations, 5);
    assert_eq!(a.exact_solves, 7);
    assert_eq!(a.ops, 350);
    assert_eq!(a.work, Work::new(1400));

    assert_eq!(Stage::Certification.to_string(), "certification");
    let err = Error::NumericalFailure {
        stage: Stage::Factorization,
    };
    assert!(err.to_string().contains("factorization"));
}
