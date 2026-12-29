//! Unit tests for session orchestration, dispatch, recovery, concurrency, cuts, and stopped bounds.

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::exec::{Execution, WorkerCount};

use super::dispatch::{AUTO_CONCURRENT_WORK, LpProfile, SimplexEngine, SolvePlan, plan};
use super::recovery::{RecoveryRung, RecoveryTracker, RecoveryTrigger};
use super::{LpOutcome, Session, solve};
use crate::cert::CertValue;
use crate::lp::{Model, WorkingView};
use crate::types::{
    EngineKind, Error, LpCol, Policy, RunControl, RunLimits, ScalingMode, SolveStrategy, Stage,
    StopKind,
};

fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).expect("valid interval")
}

fn small_lp() -> Model {
    // min -x - y  s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0 -> opt (4/3, 4/3), obj = -8/3
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
        .expect("r1");
    b.build().expect("model")
}

fn infeasible_lp() -> Model {
    // x + y <= 1, x + y >= 3, x, y >= 0
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), 1).expect("x");
    let y = b.add_var(iv(Some(0), None), 1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(3), None), &[(x, 1), (y, 1)])
        .expect("r1");
    b.build().expect("model")
}

fn unbounded_lp() -> Model {
    // min -x  s.t. x - y <= 1, x, y >= 0 -> ray (1, 1)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), 0).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, -1)])
        .expect("r0");
    b.build().expect("model")
}

fn run_control_unbounded(clock: &mut DetClock) -> RunControl<'_> {
    RunControl::new(clock, RunLimits::unbounded())
}

#[test]
fn dispatch_selects_expected_plans() {
    let w1 = WorkerCount::ONE;
    let w2 = WorkerCount::new(2).expect("w2");
    let auto_pol = Policy::new()
        .with_strategy(SolveStrategy::Auto)
        .with_engine(EngineKind::Auto);

    let small_cold = LpProfile {
        rows: 10,
        cols: 20,
        nnz: 40,
        warm_primal_feasible: None,
        has_cuts: false,
    };
    assert_eq!(
        plan(small_cold, &auto_pol, w1),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(
        plan(small_cold, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let large_cold = LpProfile {
        rows: 1_500,
        cols: 3_500,
        nnz: AUTO_CONCURRENT_WORK,
        warm_primal_feasible: None,
        has_cuts: false,
    };
    assert_eq!(
        plan(large_cold, &auto_pol, w1),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(plan(large_cold, &auto_pol, w2), SolvePlan::Concurrent);

    let large_cuts = LpProfile {
        has_cuts: true,
        ..large_cold
    };
    assert_eq!(
        plan(large_cuts, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let warm_feas = LpProfile {
        warm_primal_feasible: Some(true),
        ..large_cold
    };
    assert_eq!(
        plan(warm_feas, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Primal)
    );

    let warm_infeas = LpProfile {
        warm_primal_feasible: Some(false),
        ..large_cold
    };
    assert_eq!(
        plan(warm_infeas, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let force_primal = auto_pol.with_engine(EngineKind::Primal);
    assert_eq!(
        plan(large_cold, &force_primal, w2),
        SolvePlan::Single(SimplexEngine::Primal)
    );
}

#[test]
fn recovery_ladders_match_trigger_order() {
    let opt = RecoveryTrigger::OptimalCertFailed.ladder();
    assert!(matches!(opt.first(), Some(RecoveryRung::TightenDualTol(_))));

    let di = RecoveryTrigger::DualInfeasibleUncertified.ladder();
    assert_eq!(di.first(), Some(&RecoveryRung::AlternateSimplex));

    let brk = RecoveryTrigger::Breakdown(Stage::Solve).ladder();
    assert!(matches!(
        brk.first(),
        Some(RecoveryRung::EscalateMarkowitz(_))
    ));
}

#[test]
fn session_solves_optimal_infeasible_unbounded_and_empty() {
    let policy = Policy::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);

    let opt_model = small_lp();
    let out = solve(&opt_model, &policy, &Execution::Inline, &mut ctrl).expect("opt");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&opt_model))
        .expect("verify");
    let expected = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .expect("-8/3");
    assert_eq!(cert.objective(), &expected);

    let inf_model = infeasible_lp();
    let out = solve(&inf_model, &policy, &Execution::Inline, &mut ctrl).expect("inf");
    let LpOutcome::Infeasible(cert) = out else {
        panic!("expected Infeasible, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&inf_model))
        .expect("verify");

    let unb_model = unbounded_lp();
    let out = solve(&unb_model, &policy, &Execution::Inline, &mut ctrl).expect("unb");
    let LpOutcome::Unbounded(cert) = out else {
        panic!("expected Unbounded, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&unb_model))
        .expect("verify");

    // Empty row model (m == 0)
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let _ = b.add_var(iv(Some(2), Some(5)), 3).expect("x");
    let empty_rows = b.build().expect("m0");
    let out = solve(&empty_rows, &policy, &Execution::Inline, &mut ctrl).expect("m0 solve");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal for m=0, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&empty_rows))
        .expect("verify");
    assert_eq!(cert.objective(), &CertValue::from_i64(6));

    // Empty col model (n == 0), infeasible row
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let _ = b.add_row(iv(Some(1), Some(2))).expect("r0");
    let empty_cols = b.build().expect("n0");
    let out = solve(&empty_cols, &policy, &Execution::Inline, &mut ctrl).expect("n0 solve");
    let LpOutcome::Infeasible(cert) = out else {
        panic!("expected Infeasible for n=0, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&empty_cols))
        .expect("verify");
}

#[test]
fn session_add_deactivate_compact_rows_enforce_cuts() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);

    let root = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("root solve");
    assert_eq!(
        root.objective(),
        Some(
            &CertValue::from_i64(-8)
                .checked_div(&CertValue::from_i64(3))
                .expect("-8/3")
        )
    );

    let c1 = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("cut 1");
    let c2 = session
        .add_row(iv(None, Some(10)), &[(LpCol::new(0), 1)])
        .expect("cut 2");
    assert_eq!(session.active_cut_count(), 2);

    let cut_out = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("cut solve");
    assert_eq!(cut_out.objective(), Some(&CertValue::from_i64(-2)));

    assert!(session.deactivate_row(c1).expect("deactivate c1"));
    assert!(!session.deactivate_row(c1).expect("idempotent"));
    assert_eq!(session.active_cut_count(), 1);
    let remap = session.compact_rows();
    assert_eq!(remap.len(), 1);
    assert_eq!(remap.first().map(|p| p.0), Some(c2));

    let relaxed = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("relaxed solve");
    assert_eq!(
        relaxed.objective(),
        Some(
            &CertValue::from_i64(-8)
                .checked_div(&CertValue::from_i64(3))
                .expect("-8/3")
        )
    );
}

#[test]
fn session_fork_is_independent_and_preserves_parent() {
    let model = small_lp();
    let mut parent = Session::new(model, Policy::new()).expect("parent");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let root = parent.solve(&Execution::Inline, &mut ctrl).expect("root");
    let root_obj = root.objective().cloned().expect("obj");

    let mut child = parent.fork();
    let _ = child
        .tighten_col(LpCol::new(0), BoundSide::Upper, Endpoint::Finite(1))
        .expect("tighten child");
    let child_out = child.solve(&Execution::Inline, &mut ctrl).expect("child");
    assert_eq!(
        child_out.objective(),
        Some(
            &CertValue::from_i64(-5)
                .checked_div(&CertValue::from_i64(2))
                .expect("-5/2")
        )
    );

    let parent_again = parent
        .solve(&Execution::Inline, &mut ctrl)
        .expect("parent again");
    assert_eq!(parent_again.objective(), Some(&root_obj));
}

#[test]
fn stopped_dual_bound_is_never_invalid() {
    let model = infeasible_lp();
    let mut session = Session::new(model, Policy::new()).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    let out = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("stopped");
    let LpOutcome::Stopped {
        kind: StopKind::IterLimit,
        dual_bound,
        ..
    } = out
    else {
        panic!("expected Stopped(IterLimit), got {out:?}");
    };
    if let Some(b) = dual_bound {
        // Weak duality holds even for infeasible LPs (finite lower bound is vacuous).
        let _ = b;
    }

    // Optimal model stopped after 0 iterations must satisfy dual_bound <= -8/3 if present.
    let opt = small_lp();
    let mut opt_session = Session::new(opt, Policy::new()).expect("opt");
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl2 = RunControl::new(&mut clock2, RunLimits::unbounded().with_iter_limit(0));
    let expected_opt = CertValue::from_i64(-8)
        .checked_div(&CertValue::from_i64(3))
        .expect("-8/3");
    let out2 = opt_session
        .solve(&Execution::Inline, &mut ctrl2)
        .expect("opt stopped");
    match out2 {
        LpOutcome::Stopped { dual_bound, .. } => {
            if let Some(db) = dual_bound {
                assert!(
                    db <= expected_opt,
                    "invalid dual bound {db} > {expected_opt}"
                );
            }
        }
        LpOutcome::Optimal(cert) => assert_eq!(cert.objective(), &expected_opt),
        LpOutcome::Infeasible(_) | LpOutcome::Unbounded(_) | LpOutcome::DualInfeasible => {
            panic!("unexpected outcome: {out2:?}");
        }
    }
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_race_is_bitwise_deterministic_and_installs_winner_warm_state() {
    let model = small_lp();
    let workers = WorkerCount::new(2).expect("w2");
    let exec = Execution::Dedicated(workers);
    let policy = Policy::new().with_engine(EngineKind::Auto);

    let run_once = || -> (LpOutcome, milp_core::clock::Work, u64, u64, usize) {
        let mut session = Session::new(model.clone(), policy).expect("session");
        let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clock);
        let outcome = super::concurrent::solve_concurrent(&mut session, &exec, &mut ctrl)
            .expect("concurrent");
        let tallies = ctrl.into_tallies();
        let has_factor = usize::from(session.warm.basis().has_factor());
        (
            outcome,
            tallies.work,
            tallies.iterations,
            tallies.ops,
            has_factor,
        )
    };

    let r1 = run_once();
    let r2 = run_once();
    assert_eq!(r1.0, r2.0);
    assert_eq!(r1.1, r2.1);
    assert_eq!(r1.2, r2.2);
    assert_eq!(r1.3, r2.3);
    assert!(r1.0.is_certified_terminal());
    assert_eq!(
        r1.4, 1,
        "winning worker basis factor must be installed in parent"
    );
    assert_eq!(r2.4, 1);
}

#[test]
fn recovery_tracker_preserves_breakdown_over_dual_infeasible() {
    // Pure DualInfeasibleUncertified resolves to DualInfeasible.
    let pure_di = RecoveryTracker::new(RecoveryTrigger::DualInfeasibleUncertified);
    assert_eq!(pure_di.finalize(), Ok(LpOutcome::DualInfeasible));

    // Observing a breakdown after DualInfeasibleUncertified escalates to NumericalFailure.
    let mut di_then_brk = RecoveryTracker::new(RecoveryTrigger::DualInfeasibleUncertified);
    di_then_brk.note(&super::certify::CertResolution::Breakdown(
        Stage::Factorization,
    ));
    assert_eq!(
        di_then_brk.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Factorization
        })
    );

    // Observing DualInfeasibleUncertified after a breakdown must NOT mask the breakdown.
    let mut brk_then_di = RecoveryTracker::new(RecoveryTrigger::Breakdown(Stage::Solve));
    brk_then_di.note(&super::certify::CertResolution::DualInfeasibleUncertified);
    assert_eq!(
        brk_then_di.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    );

    // Exhausted OptimalCertFailed reports Certification breakdown honestly.
    let mut opt_fail = RecoveryTracker::new(RecoveryTrigger::OptimalCertFailed);
    opt_fail.note(&super::certify::CertResolution::OptimalCertFailed);
    assert_eq!(
        opt_fail.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Certification
        })
    );

    // Observing a second breakdown stage must preserve the earliest recorded stage.
    let mut multi_brk = RecoveryTracker::new(RecoveryTrigger::OptimalCertFailed);
    multi_brk.note(&super::certify::CertResolution::Breakdown(
        Stage::Factorization,
    ));
    multi_brk.note(&super::certify::CertResolution::Breakdown(
        Stage::Certification,
    ));
    assert_eq!(
        multi_brk.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Factorization
        })
    );

    // All three recovery ladders try TightenDualTol before UnscaledWarmPolish.
    for trigger in [
        RecoveryTrigger::OptimalCertFailed,
        RecoveryTrigger::DualInfeasibleUncertified,
        RecoveryTrigger::Breakdown(Stage::Solve),
    ] {
        let ladder = trigger.ladder();
        let tighten = ladder
            .iter()
            .position(|r| matches!(r, RecoveryRung::TightenDualTol(_)))
            .expect("TightenDualTol rung present");
        let unscaled = ladder
            .iter()
            .position(|r| matches!(r, RecoveryRung::UnscaledWarmPolish))
            .expect("UnscaledWarmPolish rung present");
        assert!(
            tighten < unscaled,
            "TightenDualTol must precede UnscaledWarmPolish for {trigger:?}"
        );
    }
}

#[test]
fn maximize_with_offset_stopped_dual_bound_is_sound() {
    // max 100 + x + y  s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0 -> opt 100 + 8/3 = 308/3
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    b.set_obj_offset(100).expect("offset");
    let x = b.add_var(iv(Some(0), None), 1).expect("x");
    let y = b.add_var(iv(Some(0), None), 1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
        .expect("r1");
    let model = b.build().expect("model");
    let expected_opt = CertValue::from_i64(308)
        .checked_div(&CertValue::from_i64(3))
        .expect("308/3");

    let mut session = Session::new(model, Policy::new()).expect("session");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    let out = session.solve(&Execution::Inline, &mut ctrl).expect("solve");
    match out {
        LpOutcome::Stopped {
            dual_bound: Some(db),
            ..
        } => {
            // For Maximize, a valid dual bound is an UPPER bound (>= opt).
            assert!(
                db >= expected_opt,
                "invalid maximize dual bound {db} < {expected_opt}"
            );
        }
        LpOutcome::Stopped {
            dual_bound: None, ..
        } => {}
        LpOutcome::Optimal(cert) => assert_eq!(cert.objective(), &expected_opt),
        LpOutcome::Infeasible(_) | LpOutcome::Unbounded(_) | LpOutcome::DualInfeasible => {
            panic!("unexpected outcome: {out:?}");
        }
    }
}

#[test]
fn try_exact_dual_bound_solves_transpose_on_nonsymmetric_basis() {
    // Non-symmetric 2x2 basis B = [[1, 3], [0, 1]], c_B = [2, 5]^T:
    // B^T y = c_B => y_0 = 2, 3*y_0 + y_1 = 5 => y_1 = -1.
    // (Wrong B y = c_B would give y_0 = -13, y_1 = 5.)
    // Check dual objective for min 2 x0 + 5 x1 s.t. x0 + 3 x1 >= 1, x1 >= 2, x0, x1 >= 0:
    // y = [2, -1] is dual-feasible? r1 has coeff -1 < 0 so check >= with y >= 0!
    // Use equality rows: x0 + 3 x1 == 1, x1 == 2 with free x0, x1 -> opt x1=2, x0=-5, obj = 0.
    // B^T y = [2, 5] => y = [2, -1] => dual obj = 2*1 + (-1)*2 = 0 (exact!).
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(None, None), 2).expect("x0");
    let x1 = b.add_var(iv(None, None), 5).expect("x1");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(x0, 1), (x1, 3)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(2), Some(2)), &[(x1, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let mut session = Session::new(model.clone(), policy).expect("session");
    // Swap logicals out for structural columns x0, x1 to form B = [[1, 3], [0, 1]].
    let mut part = session.warm.basis().partition().clone();
    let _ = part
        .swap(
            crate::types::Position::new(0),
            crate::types::structural_col(x0),
            crate::basis::Status::Fixed,
        )
        .expect("swap x0");
    let _ = part
        .swap(
            crate::types::Position::new(1),
            crate::types::structural_col(x1),
            crate::basis::Status::Fixed,
        )
        .expect("swap x1");
    session
        .warm
        .reset_from_partition(part, model.var_count(), model.row_count(), &policy)
        .expect("install partition");
    // Deliberately leave floating-point dual vector NaN so exact B^T y = c_B fallback must run.
    *session
        .warm
        .iterate_mut()
        .dual
        .get_mut(crate::types::LpRow::new(0))
        .expect("d0") = f64::NAN;

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded().with_iter_limit(0));
    assert_eq!(
        ctrl.record_iteration(),
        Err(Error::LimitReached(StopKind::IterLimit))
    );
    assert_eq!(ctrl.stop_reason(), Some(StopKind::IterLimit));

    let bound = super::certify_basis::try_exact_dual_bound(
        WorkingView::from_model(&model),
        session.problem.active_core().scaling(),
        session.warm.engine(),
        &mut ctrl,
    )
    .expect("try_exact_dual_bound");
    assert_eq!(bound, Some(CertValue::ZERO));
}

#[test]
fn probe_dual_restores_factor_and_state_on_stopped_infeasible_and_error() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");
    assert!(session.warm.basis().has_factor());
    let snap = session.basis_snapshot();
    let p0 = session
        .tableau_view()
        .unscaled_primal(LpCol::new(0))
        .expect("p0");

    // 1. Stopped probe (iter_limit = 0)
    let m = session.mark();
    let _ = session
        .tighten_col(LpCol::new(0), BoundSide::Upper, Endpoint::Finite(1))
        .expect("tighten");
    let mut stop_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut stop_ctrl = RunControl::new(&mut stop_clock, RunLimits::unbounded().with_iter_limit(0));
    let stopped = session.probe_dual(&mut stop_ctrl).expect("stopped probe");
    assert!(matches!(stopped, LpOutcome::Stopped { .. }));
    assert!(session.warm.basis().has_factor());
    assert_eq!(session.basis_snapshot(), snap);
    assert!(
        session
            .tableau_view()
            .unscaled_primal(LpCol::new(0))
            .expect("p0 after stop")
            .total_cmp(&p0)
            .is_eq()
    );
    session.undo(m);

    // 2. Infeasible probe (x >= 2, y >= 2 violates 2x + y <= 4)
    let m2 = session.mark();
    let _ = session
        .tighten_col(LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("x>=2");
    let _ = session
        .tighten_col(LpCol::new(1), BoundSide::Lower, Endpoint::Finite(2))
        .expect("y>=2");
    let inf = session.probe_dual(&mut ctrl).expect("inf probe");
    assert!(matches!(inf, LpOutcome::Infeasible(_)));
    assert!(session.warm.basis().has_factor());
    assert_eq!(session.basis_snapshot(), snap);
    assert!(
        session
            .tableau_view()
            .unscaled_primal(LpCol::new(0))
            .expect("p0 after inf")
            .total_cmp(&p0)
            .is_eq()
    );
    session.undo(m2);
}

#[test]
fn restore_basis_rejects_dimension_mismatch_atomically() {
    let model = small_lp();
    let mut session = Session::new(model, Policy::new()).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let _ = session.solve(&Execution::Inline, &mut ctrl).expect("root");
    let stale_snap = session.basis_snapshot();

    let _ = session
        .add_row(iv(None, Some(2)), &[(LpCol::new(0), 1), (LpCol::new(1), 1)])
        .expect("cut");
    let _ = session
        .solve(&Execution::Inline, &mut ctrl)
        .expect("cut solve");
    let active_snap = session.basis_snapshot();
    assert!(session.warm.basis().has_factor());

    let err = session.restore_basis(&stale_snap);
    assert_eq!(err, Err(Error::DimensionMismatch));
    assert_eq!(session.basis_snapshot(), active_snap);
    assert!(session.warm.basis().has_factor());
}

#[cfg(feature = "bigint")]
#[test]
fn session_certifies_with_bigint_escalation() {
    // 2x2 system with large coprime integer entries whose exact solution fits cleanly in
    // Rational while exercising bigint certification path cleanly.
    let big = 1_000_000_000_000_i64;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(Some(big + 1), Some(big + 1)), &[(x, big), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(big + 2), Some(big + 2)), &[(x, 1), (y, big + 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let out = solve(&model, &Policy::new(), &Execution::Inline, &mut ctrl).expect("solve");
    let LpOutcome::Optimal(cert) = out else {
        panic!("expected Optimal, got {out:?}");
    };
    cert.verify_against(WorkingView::from_model(&model))
        .expect("verify");
    assert_eq!(cert.objective(), &CertValue::from_i64(-2));
}

#[test]
fn barrier_strategy_certifies_optimal_infeasible_and_unbounded() {
    let barrier_pol = Policy::new()
        .with_strategy(SolveStrategy::Barrier)
        .with_engine(EngineKind::Auto);
    let exec = Execution::Inline;

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let opt = solve(&small_lp(), &barrier_pol, &exec, &mut ctrl).expect("opt");
    assert!(matches!(opt, LpOutcome::Optimal(_)));
    let expected = CertValue::from_value(
        milp_exact::value::Value::new(
            milp_exact::wide::Wide::from_i64(-8),
            milp_exact::wide::Wide::from_i64(3),
        )
        .expect("valid -8/3"),
    );
    assert_eq!(opt.objective(), Some(&expected));

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let inf = solve(&infeasible_lp(), &barrier_pol, &exec, &mut ctrl).expect("inf");
    assert!(matches!(inf, LpOutcome::Infeasible(_)));

    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let unb = solve(&unbounded_lp(), &barrier_pol, &exec, &mut ctrl).expect("unb");
    assert!(matches!(unb, LpOutcome::Unbounded(_)));
}

#[test]
fn solve_with_barrier_invalidates_stale_edge_weights() {
    let model = small_lp();
    let dual_pol = Policy::new()
        .with_strategy(SolveStrategy::Auto)
        .with_engine(EngineKind::Dual);
    let mut session = Session::new(model, dual_pol).expect("session");
    let exec = Execution::Inline;

    // Warm up session so dual/primal edge weights are initialized against a simplex basis.
    let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct1 = run_control_unbounded(&mut c1);
    let first = session.solve(&exec, &mut ct1).expect("first");
    assert!(matches!(first, LpOutcome::Optimal(_)));

    // Run barrier + crossover directly on the same session carrying stale initialized weights.
    let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct2 = run_control_unbounded(&mut c2);
    let second = session.solve_with_barrier(&mut ct2).expect("barrier");
    let expected = CertValue::from_value(
        milp_exact::value::Value::new(
            milp_exact::wide::Wide::from_i64(-8),
            milp_exact::wide::Wide::from_i64(3),
        )
        .expect("valid -8/3"),
    );
    assert_eq!(second.objective(), Some(&expected));
}

#[cfg(feature = "threads")]
#[test]
fn three_worker_concurrent_race_includes_barrier_and_is_deterministic() {
    let model = small_lp();
    let w3 = WorkerCount::new(3).expect("w3");
    let exec3 = Execution::Dedicated(w3);
    assert_eq!(super::concurrent::worker_roster(w3).len(), 3);
    let auto_pol = Policy::new()
        .with_strategy(SolveStrategy::Auto)
        .with_engine(EngineKind::Auto);
    let run = || {
        let mut s = Session::new(model.clone(), auto_pol).expect("session");
        let mut c = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ct = run_control_unbounded(&mut c);
        let res = super::concurrent::solve_concurrent(&mut s, &exec3, &mut ct).expect("race");
        (res, *ct.tallies())
    };
    let (r1, t1) = run();
    let (r2, t2) = run();
    assert_eq!(r1, r2);
    assert_eq!(t1, t2);
    assert!(matches!(r1, LpOutcome::Optimal(_)));
}

#[test]
fn worker_roster_always_pairs_dual_and_barrier_for_two_workers() {
    use super::dispatch::EngineChoice;

    let w1 = WorkerCount::ONE;
    let w2 = WorkerCount::new(2).expect("w2");
    let w3 = WorkerCount::new(3).expect("w3");

    assert_eq!(
        super::concurrent::worker_roster(w1),
        vec![EngineChoice::Dual]
    );
    assert_eq!(
        super::concurrent::worker_roster(w2),
        vec![EngineChoice::Dual, EngineChoice::Barrier]
    );
    assert_eq!(
        super::concurrent::worker_roster(w3),
        vec![
            EngineChoice::Dual,
            EngineChoice::Primal,
            EngineChoice::Barrier,
        ]
    );
}

#[test]
fn concurrent_dispatch_uses_continuous_matrix_work_trigger() {
    let w2 = WorkerCount::new(2).expect("w2");
    let auto_pol = Policy::new()
        .with_strategy(SolveStrategy::Auto)
        .with_engine(EngineKind::Auto);
    let make = |rows, cols, nnz| LpProfile {
        rows,
        cols,
        nnz,
        warm_primal_feasible: None,
        has_cuts: false,
    };
    // Just below threshold -> single-threaded.
    assert_eq!(
        plan(
            make(1_000, 2_000, AUTO_CONCURRENT_WORK - 3_001),
            &auto_pol,
            w2
        ),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    // Dense smaller LP below old 3000-dim cliff -> concurrent.
    assert_eq!(
        plan(make(1_441, 3_652, 43_167), &auto_pol, w2),
        SolvePlan::Concurrent
    );
    // Exact boundary -> concurrent.
    assert_eq!(
        plan(
            make(1_000, 2_000, AUTO_CONCURRENT_WORK - 3_000),
            &auto_pol,
            w2
        ),
        SolvePlan::Concurrent
    );
}

#[test]
fn barrier_crossover_certifies_grid_and_dense_column_lps() {
    let barrier_pol = Policy::new()
        .with_strategy(SolveStrategy::Barrier)
        .with_engine(EngineKind::Auto);
    let exec = Execution::Inline;

    // 1. Medium sparse grid LP (10x10 nodes, 180 edge constraints):
    //    min -sum x_u  s.t. x_u + x_v <= 2 on edges, 0 <= x_u <= 2 -> exact opt = -100.
    let side = 10;
    let dim = side * side;
    let mut g = Model::builder().with_sense(ObjSense::Minimize);
    let xs: Vec<_> = (0..dim)
        .map(|_| g.add_var(iv(Some(0), Some(2)), -1).expect("x"))
        .collect();
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[(*xs.get(u).expect("u"), 1), (*xs.get(u + 1).expect("r"), 1)],
                    )
                    .expect("h");
            }
            if r + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[
                            (*xs.get(u).expect("u"), 1),
                            (*xs.get(u + side).expect("d"), 1),
                        ],
                    )
                    .expect("v");
            }
        }
    }
    let grid = g.build().expect("grid");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let LpOutcome::Optimal(grid_cert) =
        solve(&grid, &barrier_pol, &exec, &mut ctrl).expect("grid barrier+crossover")
    else {
        panic!("expected Optimal certificate on grid LP");
    };
    grid_cert
        .verify_against(WorkingView::from_model(&grid))
        .expect("grid cert verify");
    assert_eq!(grid_cert.objective(), &CertValue::from_i64(-100));

    // 2. Dense-column LP (80 rows, 1 full dense linking column -> triggers DenseSplit + SMW):
    //    min -sum x_i - 2*d  s.t. x_i + x_{i-1} + d <= 5, 0 <= x_i, d <= 10 -> exact opt = -200.
    let rows = 80;
    let mut d = Model::builder().with_sense(ObjSense::Minimize);
    let mut vars = Vec::with_capacity(rows);
    for _ in 0..rows {
        vars.push(d.add_var(iv(Some(0), Some(10)), -1).expect("x"));
    }
    let dense = d.add_var(iv(Some(0), Some(10)), -2).expect("dense");
    for (i, &xi) in vars.iter().enumerate() {
        let mut entries = vec![(xi, 1), (dense, 1)];
        if let Some(prev) = i.checked_sub(1).and_then(|idx| vars.get(idx)) {
            entries.push((*prev, 1));
        }
        let _ = d
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let dense_model = d.build().expect("dense");
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl2 = run_control_unbounded(&mut clock2);
    let LpOutcome::Optimal(dense_cert) =
        solve(&dense_model, &barrier_pol, &exec, &mut ctrl2).expect("dense barrier+crossover")
    else {
        panic!("expected Optimal certificate on dense-column LP");
    };
    dense_cert
        .verify_against(WorkingView::from_model(&dense_model))
        .expect("dense cert verify");
    assert_eq!(dense_cert.objective(), &CertValue::from_i64(-200));
}

#[test]
fn recovery_ladders_include_dd_and_preserve_policy() {
    for trigger in [
        RecoveryTrigger::OptimalCertFailed,
        RecoveryTrigger::Breakdown(Stage::Solve),
    ] {
        let ladder = trigger.ladder();
        let dd_idx = ladder
            .iter()
            .position(|&r| r == RecoveryRung::EscalatePrecisionDd)
            .expect("EscalatePrecisionDd rung present");
        let polish_idx = ladder
            .iter()
            .position(|&r| r == RecoveryRung::UnscaledWarmPolish)
            .expect("UnscaledWarmPolish rung present");
        assert_eq!(
            dd_idx + 1,
            polish_idx,
            "EscalatePrecisionDd must precede UnscaledWarmPolish in {trigger:?}"
        );
    }

    // Exercising recovery preserves active policy and switches warm basis to Dd only after
    // prior rungs fail; on a solvable model, Dd solve keeps precision cleanly.
    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let scaling = crate::lp::Scaling::identity(model.var_count(), model.row_count()).expect("sc");
    let lp = crate::lp::ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut warm = super::warm::WarmEngine::logical(view, &policy).expect("warm");
    let mut ws = crate::simplex::SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let ctx = crate::simplex::SolveContext::new(&lp, view, &policy);
    let frame = super::recovery::ProblemFrame {
        ctx,
        scaling: &scaling,
    };
    let out = super::recovery::RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
        .run(super::recovery::RecoveryStart {
            engine: SimplexEngine::Dual,
            trigger: RecoveryTrigger::OptimalCertFailed,
        })
        .expect("recover");
    assert!(matches!(out, LpOutcome::Optimal(_)));
    assert_eq!(warm.basis().precision(), crate::basis::FactorPrecision::F64);
}

#[test]
fn recovery_dd_retention_across_rungs_and_cold_reset() {
    use crate::basis::FactorPrecision;

    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();

    // Helper building fresh WarmEngine + Scaling for either identity (limit 0) or equilibrated.
    let make_warm = |scaling: &crate::lp::Scaling, prec: FactorPrecision| {
        let mut warm = super::warm::WarmEngine::logical(view, &policy).expect("warm");
        warm.set_precision(prec);
        let lp = crate::lp::ScaledLp::materialize(view, scaling).expect("lp");
        (lp, warm)
    };

    // 1. EscalateMarkowitz propagates updated markowitz_tol and preserves FactorPrecision::Dd.
    let id_scaling =
        crate::lp::Scaling::identity(model.var_count(), model.row_count()).expect("id");
    let (id_lp, mut warm) = make_warm(&id_scaling, FactorPrecision::Dd);
    let escalated_pol = policy.with_markowitz_tol(0.5).expect("mtol");
    let mut ws = crate::simplex::SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    {
        let frame = super::recovery::ProblemFrame {
            ctx: crate::simplex::SolveContext::new(&id_lp, view, &escalated_pol),
            scaling: &id_scaling,
        };
        let res = super::recovery::RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_escalated_markowitz(SimplexEngine::Dual, &escalated_pol)
            .expect("markowitz");
        assert!(matches!(
            res,
            super::certify::CertResolution::Done(LpOutcome::Optimal(_))
        ));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert!(
        warm.basis()
            .factor_markowitz_tol()
            .expect("mtol")
            .total_cmp(&0.5)
            .is_ge()
    );

    // 2. snapshot / restore_basis retains precision via basis restore_snapshot.
    let snap = warm.basis_snapshot();
    warm.reset_factor_with_policy(&escalated_pol)
        .expect("reset factor");
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert_eq!(warm.basis_snapshot(), snap);

    // 3. UnscaledWarmPolish preserves FactorPrecision::Dd for both identity and scaled runs.
    let tight_pol = escalated_pol.with_dual_tol(1e-12).expect("dtol");
    {
        let frame = super::recovery::ProblemFrame {
            ctx: crate::simplex::SolveContext::new(&id_lp, view, &tight_pol),
            scaling: &id_scaling,
        };
        let res = super::recovery::RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_unscaled_polish(SimplexEngine::Dual, &tight_pol)
            .expect("polish id");
        assert!(matches!(
            res,
            super::certify::CertResolution::Done(LpOutcome::Optimal(_))
        ));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);

    // 4. ColdAlternateSimplex intentionally restarts from a fresh F64 logical basis.
    {
        let frame = super::recovery::ProblemFrame {
            ctx: crate::simplex::SolveContext::new(&id_lp, view, &policy),
            scaling: &id_scaling,
        };
        let res = super::recovery::RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_cold_alternate(SimplexEngine::Primal)
            .expect("cold");
        assert!(matches!(
            res,
            super::certify::CertResolution::Done(LpOutcome::Optimal(_))
        ));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::F64);
}

#[test]
fn recovery_scaled_unscaled_polish_retains_dd() {
    use crate::basis::FactorPrecision;

    // Scaled LP model where scaling.limit() > 0 exercises the restore_snapshot + refactorize path.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(4096)), &[(x, 2048), (y, 1024)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(None, Some(4096)), &[(x, 1024), (y, 2048)])
        .expect("r1");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();
    let tight_pol = policy
        .with_markowitz_tol(0.5)
        .expect("mtol")
        .with_dual_tol(1e-12)
        .expect("dtol");
    let eq_scaling = crate::lp::Scaling::equilibrate(view, 16, 4).expect("eq");
    assert!(eq_scaling.limit() > 0);
    let lp = crate::lp::ScaledLp::materialize(view, &eq_scaling).expect("lp");
    let mut warm = super::warm::WarmEngine::logical(view, &policy).expect("warm");
    warm.set_precision(FactorPrecision::Dd);
    let col_u32 = u32::try_from(model.col_count()).expect("col");
    let mut ws = crate::simplex::SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    {
        let frame = super::recovery::ProblemFrame {
            ctx: crate::simplex::SolveContext::new(&lp, view, &tight_pol),
            scaling: &eq_scaling,
        };
        let res = super::recovery::RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_unscaled_polish(SimplexEngine::Primal, &tight_pol)
            .expect("polish scaled");
        assert!(matches!(
            res,
            super::certify::CertResolution::Done(LpOutcome::Optimal(_))
        ));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert!(warm.basis().has_factor());
    assert!(
        warm.clone_dual_weights()
            .needs_init(model.row_count(), col_u32)
    );
}

#[test]
fn presolve_warm_fallback_respects_stop_and_basis_progress() {
    let mut b = Model::builder();
    let fx = b.add_var(iv(Some(2), Some(2)), 3).expect("fx");
    let x = b.add_var(iv(Some(0), Some(10)), 1).expect("x");
    let y = b.add_var(iv(Some(0), Some(10)), 2).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(12)), &[(fx, 1), (x, 1), (y, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(3), None), &[(x, 1), (y, 2)])
        .expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new();
    let exec = Execution::Inline;

    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let crate::presolve::PresolveResult::Reduced(red) =
        crate::presolve::presolve(&model, crate::presolve::Orientation::Primal, &mut ctrl)
            .expect("presolve")
    else {
        panic!("expected reduced LP");
    };
    let red_var_count = red.model.var_count();
    let mut child = Session::new(red.model.clone(), policy).expect("child");
    let logical_snap = child.basis_snapshot();

    let target = super::presolve_run::WarmFallbackTarget {
        orig_model: &model,
        policy: &policy,
        exec: &exec,
        post: &red.postsolve,
        red_var_count,
    };

    // Stop deadline triggers Stopped immediately.
    let mut c_stop = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_stop = RunControl::new(
        &mut c_stop,
        RunLimits::unbounded().with_stop_deadline(milp_core::clock::Deadline::at(
            milp_core::clock::WorkMark::new(0),
        )),
    );
    assert!(matches!(
        super::presolve_run::warm_fallback_or_stop(target, &logical_snap, true, &mut ctrl_stop)
            .expect("stopped fallback"),
        Some(LpOutcome::Stopped { .. })
    ));

    // Logical basis has no basic structural columns: require_progress skips fallback.
    let mut c_skip = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_skip = run_control_unbounded(&mut c_skip);
    assert!(
        super::presolve_run::warm_fallback_or_stop(target, &logical_snap, true, &mut ctrl_skip)
            .expect("skip fallback")
            .is_none()
    );

    // Without require_progress, even the logical basis proceeds to warm fallback.
    let mut c_force = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_force = run_control_unbounded(&mut c_force);
    assert!(matches!(
        super::presolve_run::warm_fallback_or_stop(target, &logical_snap, false, &mut ctrl_force)
            .expect("forced fallback"),
        Some(LpOutcome::Optimal(_))
    ));

    // After solving child, its snapshot has basic structural progress and warms the original LP.
    let mut c_solve = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_solve = run_control_unbounded(&mut c_solve);
    let _ = child
        .solve_unpresolved(&exec, &mut ctrl_solve)
        .expect("child solve");
    let solved_snap = child.basis_snapshot();
    let mut c_warm = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_warm = run_control_unbounded(&mut c_warm);
    assert!(matches!(
        super::presolve_run::warm_fallback_or_stop(target, &solved_snap, true, &mut ctrl_warm)
            .expect("progressed fallback"),
        Some(LpOutcome::Optimal(_))
    ));
}

#[test]
fn free_variable_unbounded_lp_certifies_all_modes() {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let unb_free = b.add_var(iv(None, None), -1).expect("free");
    let unb_x = b.add_var(iv(Some(0), None), -2).expect("x");
    let unb_y = b.add_var(iv(Some(0), None), 1).expect("y");
    let unb_box = b.add_var(iv(Some(1), Some(4)), -3).expect("box");
    let unb_hi = b.add_var(iv(None, Some(2)), 2).expect("hi");
    let _ = b
        .add_row_with_entries(
            iv(Some(2), Some(2)),
            &[(unb_free, 1), (unb_x, -1), (unb_y, 1)],
        )
        .expect("r0");
    let _ = b
        .add_row_with_entries(
            iv(Some(1), None),
            &[(unb_free, 1), (unb_x, 1), (unb_box, 1), (unb_hi, -1)],
        )
        .expect("r1");
    let model = b.build().expect("model");
    let exec = Execution::Inline;

    for (presolve, engine) in [
        (crate::types::PresolveMode::Off, EngineKind::Dual),
        (crate::types::PresolveMode::Off, EngineKind::Primal),
        (crate::types::PresolveMode::Off, EngineKind::Auto),
        (crate::types::PresolveMode::Standard, EngineKind::Auto),
    ] {
        let policy = Policy::new().with_presolve(presolve).with_engine(engine);
        let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clock);
        let out = solve(&model, &policy, &exec, &mut ctrl);
        assert!(
            matches!(out, Ok(LpOutcome::Unbounded(_))),
            "expected Unbounded for presolve={presolve:?}, engine={engine:?}, got {out:?}"
        );
    }

    // Warm handoff from Dual Phase-I exit into Primal must not freeze doubly-bounded box vars.
    let mut b2 = Model::builder().with_sense(ObjSense::Minimize);
    let z_free = b2.add_var(iv(None, None), -1).expect("z_free");
    let z_box = b2.add_var(iv(Some(0), Some(5)), -10).expect("z_box");
    let z_hi = b2.add_var(iv(None, Some(3)), 4).expect("z_hi");
    let _ = b2
        .add_row_with_entries(iv(Some(0), Some(0)), &[(z_free, 1), (z_hi, -1)])
        .expect("z_r0");
    let _ = b2
        .add_row_with_entries(iv(None, Some(6)), &[(z_box, 1)])
        .expect("z_r1");
    let m2 = b2.build().expect("m2");
    let policy = Policy::new().with_presolve(crate::types::PresolveMode::Off);
    let core = crate::lp::SharedLpCore::new(m2, &policy).expect("core");
    let view = WorkingView::from_model(core.model());
    let mut state = crate::simplex::EngineState::logical(view, &policy).expect("st");
    let row_count = state.basis.partition().row_count();
    let col_count = state.basis.partition().col_count();
    let col_u32 = state.basis.partition().col_count_u32();
    let mut dual_w = crate::simplex::EdgeWeightEngine::new(
        policy.pricing(),
        row_count,
        col_u32,
        policy.min_edge_weight_checked(),
    )
    .expect("dw");
    let mut primal_w = crate::simplex::EdgeWeightEngine::new(
        policy.pricing(),
        col_count,
        col_u32,
        policy.min_edge_weight_checked(),
    )
    .expect("pw");
    let mut ws = crate::simplex::SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let ctx = crate::simplex::SolveContext::new(core.scaled(), view, &policy);
    let d_out =
        crate::simplex::solve_dual(ctx, &mut state, &mut dual_w, &mut ws, &mut ctrl).expect("dual");
    assert!(matches!(
        d_out,
        crate::simplex::PhaseOutcome::DualInfeasible { .. }
    ));
    let box_col = crate::types::structural_col(z_box);
    let hi_col = crate::types::structural_col(z_hi);
    assert_ne!(
        state.basis.partition().status(box_col),
        Some(crate::basis::Status::Fixed),
        "non-fixed doubly-bounded column must not exit Phase-I as Status::Fixed"
    );
    assert_ne!(
        state.basis.partition().status(hi_col),
        Some(crate::basis::Status::AtLower),
        "(-inf, b] column must not exit Phase-I as Status::AtLower"
    );
    let p_out = crate::simplex::solve_primal(ctx, &mut state, &mut primal_w, &mut ws, &mut ctrl)
        .expect("primal_handoff");
    assert!(matches!(
        p_out,
        crate::simplex::PhaseOutcome::DualInfeasible { .. }
    ));
}

#[test]
fn ensure_materialized_and_restore_basis_sanitize_nonbasic_statuses() {
    use crate::basis::Status;
    use crate::types::structural_col;

    // min -x - y s.t. x >= 0, y in [0, 5], x + y <= 10 (y is bounded, x is lower-bounded only).
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), None), -1).expect("x");
    let y = b.add_var(iv(Some(0), Some(5)), -1).expect("y");
    let _ = b
        .add_row_with_entries(iv(None, Some(10)), &[(x, 1), (y, 1)])
        .expect("r0");
    let model = b.build().expect("model");
    let mut session = Session::new(model, Policy::new().with_scaling(ScalingMode::Off)).expect("s");

    // (a) undo() relaxing upper-bounded -> upper-unbounded: tighten x <= 3, set x AtUpper, undo.
    let m1 = session.mark();
    assert!(
        session
            .tighten_col(x, BoundSide::Upper, Endpoint::Finite(3))
            .expect("x <= 3")
    );
    let set_status = |sess: &mut Session, col: crate::types::Col, st: Status| {
        sess.problem
            .ensure_materialized(&mut sess.warm, &sess.policy)
            .expect("mat");
        let mut part = sess.warm.basis().partition().clone();
        part.set_nonbasic_status(col, st).expect("set status");
        sess.warm
            .restore_basis(sess.problem.active_lp(), &part.snapshot(), &sess.policy)
            .expect("install");
    };
    set_status(&mut session, structural_col(x), Status::AtUpper);
    let child_upper_snap = session.basis_snapshot();
    session.undo(m1);
    session
        .problem
        .ensure_materialized(&mut session.warm, &session.policy)
        .expect("mat undo1");
    assert_eq!(
        session.warm.basis().partition().status(structural_col(x)),
        Some(Status::AtLower)
    );

    // (b) undo() relaxing fixed -> ranged: tighten y to [2, 2], set y Fixed, undo.
    let m2 = session.mark();
    assert!(
        session
            .tighten_col(y, BoundSide::Lower, Endpoint::Finite(2))
            .expect("y >= 2")
    );
    assert!(
        session
            .tighten_col(y, BoundSide::Upper, Endpoint::Finite(2))
            .expect("y <= 2")
    );
    set_status(&mut session, structural_col(y), Status::Fixed);
    let child_fixed_snap = session.basis_snapshot();
    session.undo(m2);
    session
        .problem
        .ensure_materialized(&mut session.warm, &session.policy)
        .expect("mat undo2");
    assert_eq!(
        session.warm.basis().partition().status(structural_col(y)),
        Some(Status::AtLower)
    );

    // (c) Free -> bounded sanitization via ensure_materialized.
    let mut bf = Model::builder().with_sense(ObjSense::Minimize);
    let fx = bf.add_var(iv(None, None), 0).expect("fx");
    let _ = bf
        .add_row_with_entries(iv(None, Some(5)), &[(fx, 1)])
        .expect("rf");
    let mut sf = Session::new(
        bf.build().expect("mf"),
        Policy::new().with_scaling(ScalingMode::Off),
    )
    .expect("sf");
    let mf = sf.mark();
    set_status(&mut sf, structural_col(fx), Status::Free);
    assert!(
        sf.tighten_col(fx, BoundSide::Lower, Endpoint::Finite(1))
            .expect("fx >= 1")
    );
    assert!(
        sf.tighten_col(fx, BoundSide::Upper, Endpoint::Finite(4))
            .expect("fx <= 4")
    );
    sf.problem
        .ensure_materialized(&mut sf.warm, &sf.policy)
        .expect("mat f1");
    assert_eq!(
        sf.warm.basis().partition().status(structural_col(fx)),
        Some(Status::AtLower)
    );
    // Warm-start both Dual and Primal after sanitization.
    let mut cf = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrlf = run_control_unbounded(&mut cf);
    assert!(
        sf.solve_single(SimplexEngine::Dual, &mut ctrlf)
            .expect("dual after free->bounded")
            .is_certified_terminal()
    );
    assert!(
        sf.solve_single(SimplexEngine::Primal, &mut ctrlf)
            .expect("primal after free->bounded")
            .is_certified_terminal()
    );
    sf.undo(mf);
    sf.problem
        .ensure_materialized(&mut sf.warm, &sf.policy)
        .expect("mat f undo");

    // (d) restore_basis(&child_snap) on parent bounds sanitizes both AtUpper and Fixed,
    // and both Dual/Primal warm starts succeed afterward.
    session
        .restore_basis(&child_upper_snap)
        .expect("restore upper snap");
    assert_eq!(
        session.warm.basis().partition().status(structural_col(x)),
        Some(Status::AtLower)
    );
    session
        .restore_basis(&child_fixed_snap)
        .expect("restore fixed snap");
    assert_eq!(
        session.warm.basis().partition().status(structural_col(y)),
        Some(Status::AtLower)
    );
    let mut cw = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_warm = run_control_unbounded(&mut cw);
    assert!(
        session
            .solve_single(SimplexEngine::Dual, &mut ctrl_warm)
            .expect("dual after restore")
            .is_certified_terminal()
    );
    assert!(
        session
            .solve_single(SimplexEngine::Primal, &mut ctrl_warm)
            .expect("primal after restore")
            .is_certified_terminal()
    );

    // (e) migrate_partition sanitizes nonbasic statuses across cut rebuilds.
    let _ = session
        .add_row(iv(None, Some(8)), &[(x, 1)])
        .expect("add cut");
    session
        .problem
        .ensure_materialized(&mut session.warm, &session.policy)
        .expect("mat cut");
    session
        .warm
        .basis()
        .partition()
        .validate()
        .expect("migrated partition valid");
    let c_status = session.warm.basis().partition().status(structural_col(x));
    assert!(matches!(
        c_status,
        Some(Status::Basic(_) | Status::AtLower | Status::AtUpper)
    ));
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_respects_nonzero_parent_clock_relative_deadline_and_cancel() {
    use milp_core::clock::{CancelToken, Deadline, Work};

    let model = small_lp();
    let workers = WorkerCount::new(2).expect("w2");
    let exec = Execution::Dedicated(workers);
    let policy = Policy::new().with_engine(EngineKind::Auto);

    // Measure unbounded concurrent work as baseline.
    let mut base_session = Session::new(model.clone(), policy).expect("base");
    let mut base_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut base_ctrl = run_control_unbounded(&mut base_clock);
    let _ = super::concurrent::solve_concurrent(&mut base_session, &exec, &mut base_ctrl)
        .expect("base race");
    let full_work = base_ctrl.tallies().work;

    // 1. Non-zero parent clock with tight relative deadline stops within budget.
    let mut session = Session::new(model.clone(), policy).expect("s");
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    clock.charge(Work::new(100_000));
    let deadline = Deadline::at(clock.now().saturating_add(Work::new(1)));
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_stop_deadline(deadline),
    );
    let out = super::concurrent::solve_concurrent(&mut session, &exec, &mut ctrl).expect("race");
    assert!(
        matches!(
            out,
            LpOutcome::Stopped {
                kind: StopKind::WorkStop,
                ..
            }
        ),
        "expected Stopped(WorkStop), got {out:?}"
    );
    assert!(
        ctrl.tallies().work < full_work,
        "tight relative deadline must stop strictly before full solve work ({:?} vs {full_work:?})",
        ctrl.tallies().work
    );

    // 2. Non-zero parent clock with tight relative budget_deadline stops within budget.
    let mut session2 = Session::new(model.clone(), policy).expect("s2");
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    clock2.charge(Work::new(50_000));
    let budget = Deadline::at(clock2.now().saturating_add(Work::new(1)));
    let mut ctrl2 = RunControl::new(
        &mut clock2,
        RunLimits::unbounded().with_budget_deadline(budget),
    );
    let out2 = super::concurrent::solve_concurrent(&mut session2, &exec, &mut ctrl2).expect("b");
    assert!(
        matches!(
            out2,
            LpOutcome::Stopped {
                kind: StopKind::WorkBudget,
                ..
            }
        ),
        "expected Stopped(WorkBudget), got {out2:?}"
    );
    assert!(
        ctrl2.tallies().work < full_work,
        "tight relative budget must stop strictly before full solve work ({:?} vs {full_work:?})",
        ctrl2.tallies().work
    );

    // 3. Iter limit subtracts parent iterations already recorded.
    let mut session_it = Session::new(model.clone(), policy).expect("sit");
    let mut clock_it = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_it = RunControl::new(&mut clock_it, RunLimits::unbounded().with_iter_limit(2));
    assert!(ctrl_it.record_iteration().is_ok());
    let out_it =
        super::concurrent::solve_concurrent(&mut session_it, &exec, &mut ctrl_it).expect("iter");
    assert!(matches!(
        out_it,
        LpOutcome::Stopped {
            kind: StopKind::IterLimit,
            ..
        }
    ));
    assert!(ctrl_it.tallies().iterations <= 3);

    // 4. Extra cancel token attached via RunControl::with_cancel cancels concurrent race.
    let mut session3 = Session::new(model.clone(), policy).expect("s3");
    let mut clock3 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let extra_cancel = CancelToken::new();
    extra_cancel.cancel();
    let mut ctrl3 = RunControl::new(&mut clock3, RunLimits::unbounded()).with_cancel(&extra_cancel);
    let out3 =
        super::concurrent::solve_concurrent(&mut session3, &exec, &mut ctrl3).expect("cancel");
    assert!(matches!(
        out3,
        LpOutcome::Stopped {
            kind: StopKind::Cancelled,
            ..
        }
    ));

    // 5. Active ClockStack push_budget and push_stop frames bound concurrent execution.
    // Forgetting the RAII guard releases the exclusive borrow while leaving the frame pushed
    // inside the clock's stack Vec (freed when the clock drops).
    let mut session4 = Session::new(model.clone(), policy).expect("s4");
    let mut clock4 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    std::mem::forget(clock4.push_budget(milp_core::clock::BudgetCap::new(Work::new(1))));
    let mut ctrl4 = run_control_unbounded(&mut clock4);
    let out4 = super::concurrent::solve_concurrent(&mut session4, &exec, &mut ctrl4).expect("fb");
    assert!(matches!(
        out4,
        LpOutcome::Stopped {
            kind: StopKind::WorkBudget | StopKind::WorkStop,
            ..
        }
    ));

    let mut session5 = Session::new(model.clone(), policy).expect("s5");
    let mut clock5 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    std::mem::forget(clock5.push_stop(milp_core::clock::StopCap::new(Work::new(1))));
    let mut ctrl5 = run_control_unbounded(&mut clock5);
    let out5 = super::concurrent::solve_concurrent(&mut session5, &exec, &mut ctrl5).expect("fs");
    assert!(matches!(
        out5,
        LpOutcome::Stopped {
            kind: StopKind::WorkStop,
            ..
        }
    ));

    // 6. Combined clock cancel token + RunControl::with_cancel honors either source.
    let mut session6 = Session::new(model, policy).expect("s6");
    let clk_tok = CancelToken::new();
    let ctrl_tok = CancelToken::new();
    clk_tok.cancel();
    let mut clock6 = DetClock::with_cancel(WorkerId::MAIN, FamilyWeights::default(), clk_tok);
    let mut ctrl6 = RunControl::new(&mut clock6, RunLimits::unbounded()).with_cancel(&ctrl_tok);
    let out6 = super::concurrent::solve_concurrent(&mut session6, &exec, &mut ctrl6).expect("comb");
    assert!(matches!(
        out6,
        LpOutcome::Stopped {
            kind: StopKind::Cancelled,
            ..
        }
    ));
}

#[test]
fn reduce_reports_ceiling_invariance_and_invariant_ordering() {
    use milp_core::clock::{ClockDelta, UnweightedStats, Work};

    use super::concurrent::WorkerReport;
    use crate::types::Tallies;

    let model = small_lp();
    let weights = FamilyWeights::default();
    let w0 = WorkerId::new(0);
    let w1 = WorkerId::new(1);

    let make_cert = || {
        let mut s = Session::new(model.clone(), Policy::new()).expect("s");
        let mut c = DetClock::new(w0, weights);
        let mut ct = run_control_unbounded(&mut c);
        s.solve(&Execution::Inline, &mut ct).expect("solve")
    };
    let cert_out = make_cert();

    let run_reduce = |loser_work: u64, loser_result: Result<LpOutcome, Error>| {
        let mut s = Session::new(model.clone(), Policy::new()).expect("s");
        let mut c = DetClock::new(w0, weights);
        let mut ct = run_control_unbounded(&mut c);
        let reports = vec![
            WorkerReport {
                worker: w0,
                finish_work: 100,
                delta: ClockDelta::new(w0, UnweightedStats::ZERO, Work::new(100)),
                tallies: Tallies::default(),
                result: Ok(cert_out.clone()),
                warm: None,
            },
            WorkerReport {
                worker: w1,
                finish_work: loser_work,
                delta: ClockDelta::new(w1, UnweightedStats::ZERO, Work::new(loser_work)),
                tallies: Tallies::default(),
                result: loser_result,
                warm: None,
            },
        ];
        let res = super::concurrent::reduce_reports(&mut s, reports, weights, &mut ct);
        (res, ct.tallies().work)
    };

    let ceiling_stop = Ok(LpOutcome::Stopped {
        kind: StopKind::RaceCeiling,
        dual_bound: None,
        primal: None,
    });
    let (r_early, w_early) = run_reduce(80, ceiling_stop.clone());
    let (r_late, w_late) = run_reduce(120, ceiling_stop);
    let (r_lim, w_lim) = run_reduce(105, Err(Error::LimitReached(StopKind::RaceCeiling)));
    let (r_other_lim, w_other_lim) = run_reduce(80, Err(Error::LimitReached(StopKind::WorkStop)));
    assert!(matches!(r_early, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_late, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_lim, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_other_lim, Ok(LpOutcome::Optimal(_))));
    assert_eq!(w_early, Work::new(200));
    assert_eq!(w_late, Work::new(200));
    assert_eq!(w_lim, Work::new(200));
    assert_eq!(w_other_lim, Work::new(180));

    let inv_err = |msg: &'static str| {
        Err(Error::Invariant(Box::new(
            milp_core::invariant::Error::new(milp_core::invariant::Origin::Simplex, msg),
        )))
    };

    // Invariant strictly after win_work (100) must NOT override the certified winner.
    let (r_after, _) = run_reduce(101, inv_err("late"));
    assert!(matches!(r_after, Ok(LpOutcome::Optimal(_))));

    // Invariant at or before win_work (100) MUST override the certified winner without merging
    // sibling tallies from other racing workers.
    let (r_tie, _) = run_reduce(100, inv_err("tie"));
    assert_eq!(r_tie, inv_err("tie"));
    let (r_before, _) = run_reduce(50, inv_err("early"));
    assert_eq!(r_before, inv_err("early"));

    let mut s_inv = Session::new(model, Policy::new()).expect("s_inv");
    let mut clk_inv = DetClock::new(w0, weights);
    let mut ctrl_inv = run_control_unbounded(&mut clk_inv);
    let sib_t = Tallies {
        iterations: 77,
        ..Tallies::default()
    };
    let inv_t = Tallies {
        iterations: 3,
        ..Tallies::default()
    };
    let inv_reports = vec![
        WorkerReport {
            worker: w0,
            finish_work: 100,
            delta: ClockDelta::new(w0, UnweightedStats::ZERO, Work::new(100)),
            tallies: Tallies::default(),
            result: Ok(cert_out),
            warm: None,
        },
        WorkerReport {
            worker: w1,
            finish_work: 50,
            delta: ClockDelta::new(w1, UnweightedStats::ZERO, Work::new(50)),
            tallies: inv_t,
            result: inv_err("early"),
            warm: None,
        },
        WorkerReport {
            worker: WorkerId::new(2),
            finish_work: 105,
            delta: ClockDelta::new(WorkerId::new(2), UnweightedStats::ZERO, Work::new(105)),
            tallies: sib_t,
            result: Ok(LpOutcome::Stopped {
                kind: StopKind::RaceCeiling,
                dual_bound: None,
                primal: None,
            }),
            warm: None,
        },
    ];
    let res_inv =
        super::concurrent::reduce_reports(&mut s_inv, inv_reports, weights, &mut ctrl_inv);
    assert_eq!(res_inv, inv_err("early"));
    assert_eq!(ctrl_inv.tallies().iterations, 3);
}

#[test]
fn solve_basis_unbounded_probes_logical_entering_columns() {
    use crate::basis::{Partition, Status};
    use crate::types::{Position, structural_col};

    // Case 1: AtLower logical with upper == +inf (min -x s.t. x >= 0).
    let mut b1 = Model::builder().with_sense(ObjSense::Minimize);
    let x1 = b1.add_var(iv(None, None), -1).expect("x1");
    let _ = b1
        .add_row_with_entries(iv(Some(0), None), &[(x1, 1)])
        .expect("r0");
    let m1 = b1.build().expect("m1");
    let mut p1 = Partition::logical(1, 1).expect("p1");
    let _ = p1
        .swap(Position::new(0), structural_col(x1), Status::AtLower)
        .expect("swap");
    let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct1 = run_control_unbounded(&mut c1);
    let cert1 = super::certify_basis::solve_basis_unbounded(
        WorkingView::from_model(&m1),
        &p1,
        None,
        &mut ct1,
    )
    .expect("ok1")
    .expect("cert1");
    cert1
        .verify_against(WorkingView::from_model(&m1))
        .expect("verify1");

    // Case 2: AtUpper logical with lower == -inf (min x s.t. x <= 0).
    let mut b2 = Model::builder().with_sense(ObjSense::Minimize);
    let x2 = b2.add_var(iv(None, None), 1).expect("x2");
    let _ = b2
        .add_row_with_entries(iv(None, Some(0)), &[(x2, 1)])
        .expect("r0");
    let m2 = b2.build().expect("m2");
    let mut p2 = Partition::logical(1, 1).expect("p2");
    let _ = p2
        .swap(Position::new(0), structural_col(x2), Status::AtUpper)
        .expect("swap");
    let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct2 = run_control_unbounded(&mut c2);
    let cert2 = super::certify_basis::solve_basis_unbounded(
        WorkingView::from_model(&m2),
        &p2,
        None,
        &mut ct2,
    )
    .expect("ok2")
    .expect("cert2");
    cert2
        .verify_against(WorkingView::from_model(&m2))
        .expect("verify2");

    // Case 3: Free logical (min -x s.t. free row x).
    let mut b3 = Model::builder().with_sense(ObjSense::Minimize);
    let x3 = b3.add_var(iv(None, None), -1).expect("x3");
    let _ = b3
        .add_row_with_entries(iv(None, None), &[(x3, 1)])
        .expect("r0");
    let m3 = b3.build().expect("m3");
    let mut p3 = Partition::logical(1, 1).expect("p3");
    let _ = p3
        .swap(Position::new(0), structural_col(x3), Status::Free)
        .expect("swap");
    let mut c3 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct3 = run_control_unbounded(&mut c3);
    let cert3 = super::certify_basis::solve_basis_unbounded(
        WorkingView::from_model(&m3),
        &p3,
        None,
        &mut ct3,
    )
    .expect("ok3")
    .expect("cert3");
    cert3
        .verify_against(WorkingView::from_model(&m3))
        .expect("verify3");
}

#[test]
fn cold_start_runs_crash_basis_and_warm_start_skips_it() {
    let mut b = Model::builder();
    let x0 = b.add_var(iv(Some(0), None), 1).expect("x0");
    let x1 = b.add_var(iv(Some(0), None), 2).expect("x1");
    let _ = b
        .add_row_with_entries(iv(Some(3), Some(3)), &[(x0, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(7), Some(7)), &[(x0, 1), (x1, 1)])
        .expect("r1");
    let model = b.build().expect("model");
    let policy = Policy::new();
    let mut session = Session::new(model.clone(), policy).expect("session");

    // Before first solve, basis is all-logical.
    let before = session
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(before, 0);

    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let out = session.solve(&Execution::Inline, &mut ctrl).expect("solve");
    assert!(matches!(out, LpOutcome::Optimal(_)));
    let after = session
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(after, 2);

    // Warm start with restored all-logical basis must preserve that partition (no crash).
    let mut warm_session = Session::new(model.clone(), policy).expect("warm");
    let logical_snap = crate::basis::Partition::logical(2, 2)
        .expect("log")
        .snapshot();
    warm_session.restore_basis(&logical_snap).expect("restore");
    assert!(
        warm_session
            .warm
            .maybe_apply_crash(
                crate::session::dispatch::SimplexEngine::Dual,
                warm_session.problem.active_lp(),
                &policy,
                &mut ctrl,
            )
            .is_ok()
    );
    let still_logical = warm_session
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(still_logical, 0, "warm start must skip crash basis");
}

#[test]
fn auto_dualize_selects_and_certifies_tall_optimal_and_infeasible_lps() {
    use crate::presolve::{Orientation, select_orientation};
    use crate::types::{PresolveMode, SolveStrategy};

    // Tall canonical LP: 12 rows, 2 cols (rows >= 4 * cols) -> dualized for simplex.
    let mut b_opt = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b_opt.add_var(iv(Some(0), None), 3).expect("x0");
    let x1 = b_opt.add_var(iv(Some(0), None), 2).expect("x1");
    for k in 0..12_i64 {
        let _ = b_opt
            .add_row_with_entries(iv(Some(k + 1), None), &[(x0, 1), (x1, 1)])
            .expect("r");
    }
    let m_opt = b_opt.build().expect("m_opt");
    let p_simp = Policy::new().with_presolve(PresolveMode::Standard);
    assert_eq!(
        select_orientation(&m_opt, &p_simp).unwrap(),
        Orientation::Dualized
    );

    let mut c1 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct1 = run_control_unbounded(&mut c1);
    let out_opt = super::solve(&m_opt, &p_simp, &Execution::Inline, &mut ct1).expect("opt");
    let LpOutcome::Optimal(cert) = out_opt else {
        panic!("expected optimal, got {out_opt:?}");
    };
    cert.verify_against(WorkingView::from_model(&m_opt))
        .expect("cert verify");
    assert_eq!(cert.objective(), &crate::cert::CertValue::from_i64(24));

    // Tall infeasible canonical LP: x0 + x1 >= 10 and x0 + x1 <= 2 plus extra >= 0 rows.
    let mut b_inf = Model::builder().with_sense(ObjSense::Minimize);
    let y0 = b_inf.add_var(iv(Some(0), None), 1).expect("y0");
    let y1 = b_inf.add_var(iv(Some(0), None), 1).expect("y1");
    let _ = b_inf
        .add_row_with_entries(iv(Some(10), None), &[(y0, 1), (y1, 1)])
        .expect("r0");
    let _ = b_inf
        .add_row_with_entries(iv(None, Some(2)), &[(y0, 1), (y1, 1)])
        .expect("r1");
    for k in 0..10_i64 {
        let _ = b_inf
            .add_row_with_entries(iv(Some(0), None), &[(y0, 1), (y1, k + 1)])
            .expect("rk");
    }
    let m_inf = b_inf.build().expect("m_inf");
    assert_eq!(
        select_orientation(&m_inf, &p_simp).unwrap(),
        Orientation::Dualized
    );
    let mut c2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ct2 = run_control_unbounded(&mut c2);
    let out_inf = super::solve(&m_inf, &p_simp, &Execution::Inline, &mut ct2).expect("inf");
    let LpOutcome::Infeasible(farkas) = out_inf else {
        panic!("expected infeasible, got {out_inf:?}");
    };
    farkas
        .verify_against(WorkingView::from_model(&m_inf))
        .expect("farkas verify");

    // Barrier strategy uses normal-equation clique cost S(A^T A) < S(A A^T).
    let mut b_bar = Model::builder().with_sense(ObjSense::Minimize);
    let mut cols = Vec::new();
    for _ in 0..5 {
        cols.push(b_bar.add_var(iv(Some(0), None), 1).expect("col"));
    }
    // Each row has degree 2, while column 0 has degree 5 (dense linking column):
    // S(A^T A) = 5 * 1 = 5 < S(A A^T) = 5*4/2 + ... = 10.
    let hub = *cols.first().expect("hub");
    for &c in cols.iter().skip(1) {
        let _ = b_bar
            .add_row_with_entries(iv(Some(1), None), &[(hub, 1), (c, 1)])
            .expect("r");
    }
    let m_bar = b_bar.build().expect("m_bar");
    let p_bar = Policy::new()
        .with_strategy(SolveStrategy::Barrier)
        .with_presolve(PresolveMode::Standard);
    assert_eq!(
        select_orientation(&m_bar, &p_bar).unwrap(),
        Orientation::Dualized
    );
    assert_eq!(
        select_orientation(&m_bar, &p_simp).unwrap(),
        Orientation::Primal
    );
}
