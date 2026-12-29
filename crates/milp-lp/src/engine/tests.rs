//! Unit tests for rank-6 engine dispatch, warm-start hints, recovery ladders, crash basis, and
//! deterministic concurrent races.

#[cfg(feature = "threads")]
use milp_core::clock::{BudgetCap, StopCap, Work};
use milp_core::clock::{DetClock, FamilyWeights, RunControl, RunLimits, StopKind};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::exec::{Execution, WorkerCount};
use milp_core::invariant::{self, Origin};

use super::concurrent::{RaceRoster, WorkerReport};
use super::dispatch::{
    AUTO_CONCURRENT_WORK, EngineChoice, ExecutedEngine, FrozenProblem, LpProfile, SimplexEngine,
    SolvePlan, StartHint,
};
use super::recovery::{
    FallbackOutcome, ProblemFrame, RecoveryRung, RecoveryRunner, RecoveryStart, RecoveryTracker,
    RecoveryTrigger,
};
use super::warm::WarmEngine;
use crate::basis::{FactorPrecision, Partition};
use crate::cert::LpOutcome;
use crate::certify::CertResolution;
use crate::error::{Error, Stage};
use crate::lp::{Model, ScaledLp, Scaling, SharedLpCore, WorkingView};
use crate::policy::{Method, Policy, ScaleExp};
use crate::simplex::{SimplexWorkspace, SolveContext};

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

fn run_control_unbounded(clock: &mut DetClock) -> RunControl<'_> {
    RunControl::new(clock, RunLimits::unbounded())
}

#[test]
fn dispatch_selects_expected_plans() {
    let w1 = WorkerCount::ONE;
    let w2 = WorkerCount::new(2).expect("w2");
    let auto_pol = Policy::new().with_method(Method::Auto);

    let small_cold = LpProfile {
        rows: 10,
        cols: 20,
        nnz: 40,
        start_hint: StartHint::Cold,
        has_cuts: false,
    };
    assert_eq!(
        SolvePlan::select(small_cold, &auto_pol, w1),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(
        SolvePlan::select(small_cold, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let large_cold = LpProfile {
        rows: 1_500,
        cols: 3_500,
        nnz: AUTO_CONCURRENT_WORK,
        start_hint: StartHint::Cold,
        has_cuts: false,
    };
    assert_eq!(
        SolvePlan::select(large_cold, &auto_pol, w1),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(
        SolvePlan::select(large_cold, &auto_pol, w2),
        SolvePlan::Concurrent
    );

    let large_cuts = LpProfile {
        has_cuts: true,
        ..large_cold
    };
    assert_eq!(
        SolvePlan::select(large_cuts, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let warm_feas = LpProfile {
        start_hint: StartHint::WarmPrimalFeasible,
        ..large_cold
    };
    assert_eq!(
        SolvePlan::select(warm_feas, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Primal)
    );

    let warm_infeas = LpProfile {
        start_hint: StartHint::WarmPrimalInfeasible,
        ..large_cold
    };
    assert_eq!(
        SolvePlan::select(warm_infeas, &auto_pol, w2),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    let force_primal = auto_pol.with_method(Method::Primal);
    assert_eq!(
        SolvePlan::select(large_cold, &force_primal, w2),
        SolvePlan::Single(SimplexEngine::Primal)
    );
}

#[test]
fn start_hint_keeps_unfactored_warm_basis_warm() {
    let model = small_lp();
    let policy = Policy::new();
    let core = SharedLpCore::new(model.clone(), &policy).expect("core");
    let mut warm = WarmEngine::logical(WorkingView::from_model(&model), &policy).expect("warm");
    assert_eq!(
        warm.start_hint(core.scaled(), policy.primal_tol()),
        StartHint::Cold
    );

    // Restoring a snapshot installs an unfactored warm basis; it must NOT look Cold.
    let snap = Partition::logical(model.var_count(), model.row_count())
        .expect("logical")
        .snapshot();
    warm.restore_basis(core.scaled(), &snap).expect("restore");
    assert!(!warm.basis().has_factor());
    let hint = warm.start_hint(core.scaled(), policy.primal_tol());
    assert_eq!(hint, StartHint::WarmPrimalInfeasible);

    let profile = LpProfile {
        rows: 1_500,
        cols: 3_500,
        nnz: AUTO_CONCURRENT_WORK,
        start_hint: hint,
        has_cuts: false,
    };
    assert_eq!(
        SolvePlan::select(
            profile,
            &policy.with_method(Method::Barrier),
            WorkerCount::ONE
        ),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(
        SolvePlan::select(
            profile,
            &policy.with_method(Method::Auto),
            WorkerCount::new(2).expect("w2")
        ),
        SolvePlan::Single(SimplexEngine::Dual)
    );

    // Migrated cut partition also stays warm rather than Cold.
    let migrated = WarmEngine::from_partition_migrated(
        Partition::logical(model.var_count(), model.row_count()).expect("log"),
        model.var_count(),
        model.row_count(),
        &policy,
    )
    .expect("migrated");
    assert_eq!(
        migrated.start_hint(core.scaled(), policy.primal_tol()),
        StartHint::WarmPrimalInfeasible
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
fn recovery_tracker_preserves_breakdown_over_dual_infeasible() {
    // Exhausted DualInfeasibleUncertified returns NumericalFailure(Certification), never uncertified.
    let pure_di = RecoveryTracker::new(RecoveryTrigger::DualInfeasibleUncertified);
    assert_eq!(
        pure_di.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Certification
        })
    );

    // Initial Breakdown stage is preserved even when later rungs return DualInfeasible or CertFailed.
    let mut from_brk = RecoveryTracker::new(RecoveryTrigger::Breakdown(Stage::Factorization));
    from_brk.note(FallbackOutcome::DualInfeasible);
    from_brk.note(FallbackOutcome::CertFailed);
    assert_eq!(
        from_brk.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Factorization
        })
    );

    // Breakdown encountered mid-ladder is preserved even when a later rung returns DualInfeasible.
    let mut mid_brk = RecoveryTracker::new(RecoveryTrigger::OptimalCertFailed);
    mid_brk.note(FallbackOutcome::Breakdown(Stage::Solve));
    mid_brk.note(FallbackOutcome::DualInfeasible);
    assert_eq!(
        mid_brk.finalize(),
        Err(Error::NumericalFailure {
            stage: Stage::Solve
        })
    );

    // DualInfeasible ladder includes alternate simplex, tolerance tightening, and Markowitz escalation.
    let di_ladder = RecoveryTrigger::DualInfeasibleUncertified.ladder();
    assert!(di_ladder.contains(&RecoveryRung::AlternateSimplex));
    assert!(
        di_ladder
            .iter()
            .any(|r| matches!(r, RecoveryRung::TightenDualTol(_)))
    );
    assert!(
        di_ladder
            .iter()
            .any(|r| matches!(r, RecoveryRung::EscalateMarkowitz(_)))
    );
    assert!(di_ladder.contains(&RecoveryRung::UnscaledWarmPolish));
}

#[test]
fn recovery_runner_returns_alternate_engine_tag_for_dual_infeasible_trigger() {
    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("sc");
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut warm = WarmEngine::logical(view, &policy).expect("warm");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let frame = ProblemFrame {
        ctx: SolveContext::new(&lp, view, &policy),
        scaling: &scaling,
    };
    // DualInfeasibleUncertified starts with AlternateSimplex, so Dual -> Primal must report Primal.
    let solved = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
        .run(RecoveryStart {
            engine: SimplexEngine::Dual,
            trigger: RecoveryTrigger::DualInfeasibleUncertified,
        })
        .expect("recover");
    assert!(matches!(solved.outcome, LpOutcome::Optimal(_)));
    assert_eq!(solved.engine, ExecutedEngine::Primal);
}

#[test]
fn recovery_skips_unscaled_polish_when_scaling_is_identity() {
    // Use an identity-scaled LP and trigger recovery; since scaling.limit() == 0,
    // RecoveryRunner::run skips UnscaledWarmPolish (completing cleanly with zero extra polish
    // materialization).
    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("id");
    assert_eq!(scaling.limit(), 0);
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut warm = WarmEngine::logical(view, &policy).expect("warm");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let frame = ProblemFrame {
        ctx: SolveContext::new(&lp, view, &policy),
        scaling: &scaling,
    };
    let solved = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
        .run(RecoveryStart {
            engine: SimplexEngine::Dual,
            trigger: RecoveryTrigger::OptimalCertFailed,
        })
        .expect("recover");
    assert!(matches!(solved.outcome, LpOutcome::Optimal(_)));
    assert_eq!(solved.engine, ExecutedEngine::Dual);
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

    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("sc");
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let policy = Policy::new();
    let mut warm = WarmEngine::logical(view, &policy).expect("warm");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    let ctx = SolveContext::new(&lp, view, &policy);
    let frame = ProblemFrame {
        ctx,
        scaling: &scaling,
    };
    let solved = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
        .run(RecoveryStart {
            engine: SimplexEngine::Dual,
            trigger: RecoveryTrigger::OptimalCertFailed,
        })
        .expect("recover");
    assert!(matches!(solved.outcome, LpOutcome::Optimal(_)));
    assert_eq!(solved.engine, ExecutedEngine::Dual);
    assert_eq!(warm.basis().precision(), FactorPrecision::F64);
}

#[test]
fn recovery_dd_retention_across_rungs_and_cold_reset() {
    let model = small_lp();
    let view = WorkingView::from_model(&model);
    let policy = Policy::new();

    let make_warm = |scaling: &Scaling, prec: FactorPrecision| {
        let mut warm = WarmEngine::logical(view, &policy).expect("warm");
        warm.set_precision(prec);
        let lp = ScaledLp::materialize(view, scaling).expect("lp");
        (lp, warm)
    };

    let id_scaling = Scaling::identity(model.var_count(), model.row_count()).expect("id");
    let (id_lp, mut warm) = make_warm(&id_scaling, FactorPrecision::Dd);
    let escalated_pol = policy.with_markowitz_tol(0.5).expect("mtol");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    {
        let frame = ProblemFrame {
            ctx: SolveContext::new(&id_lp, view, &escalated_pol),
            scaling: &id_scaling,
        };
        let res = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_escalated_markowitz(SimplexEngine::Dual, &escalated_pol)
            .expect("markowitz");
        assert!(matches!(res, CertResolution::Done(LpOutcome::Optimal(_))));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert!(
        warm.basis()
            .factor_markowitz_tol()
            .expect("mtol")
            .total_cmp(&0.5)
            .is_ge()
    );

    let snap = warm.basis_snapshot();
    warm.reset_factor();
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert_eq!(warm.basis_snapshot(), snap);

    let tight_pol = escalated_pol.with_dual_tol(1e-12).expect("dtol");
    {
        let frame = ProblemFrame {
            ctx: SolveContext::new(&id_lp, view, &tight_pol),
            scaling: &id_scaling,
        };
        let res = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_unscaled_polish(SimplexEngine::Dual, &tight_pol)
            .expect("polish id");
        assert!(matches!(res, CertResolution::Done(LpOutcome::Optimal(_))));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);

    {
        let frame = ProblemFrame {
            ctx: SolveContext::new(&id_lp, view, &policy),
            scaling: &id_scaling,
        };
        let res = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_cold_alternate(SimplexEngine::Primal)
            .expect("cold");
        assert!(matches!(res, CertResolution::Done(LpOutcome::Optimal(_))));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::F64);
}

#[test]
fn recovery_scaled_unscaled_polish_retains_dd() {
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
    let eq_scaling = Scaling::equilibrate(
        view,
        ScaleExp::new(16).expect("exp"),
        std::num::NonZeroU32::new(4).expect("passes"),
    )
    .expect("eq");
    assert!(eq_scaling.limit() > 0);
    let lp = ScaledLp::materialize(view, &eq_scaling).expect("lp");
    let mut warm = WarmEngine::logical(view, &policy).expect("warm");
    warm.set_precision(FactorPrecision::Dd);
    let col_u32 = u32::try_from(model.col_count()).expect("col");
    let mut ws = SimplexWorkspace::new();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clock);
    {
        let frame = ProblemFrame {
            ctx: SolveContext::new(&lp, view, &tight_pol),
            scaling: &eq_scaling,
        };
        let res = RecoveryRunner::new(frame, &mut warm, &mut ws, &mut ctrl)
            .run_unscaled_polish(SimplexEngine::Primal, &tight_pol)
            .expect("polish scaled");
        assert!(matches!(res, CertResolution::Done(LpOutcome::Optimal(_))));
    }
    assert_eq!(warm.basis().precision(), FactorPrecision::Dd);
    assert!(warm.basis().has_factor());
    assert!(warm.dual_weights().needs_init(model.row_count(), col_u32));
}

#[test]
fn worker_roster_always_pairs_dual_and_barrier_for_two_workers() {
    let w1 = WorkerCount::ONE;
    let w2 = WorkerCount::new(2).expect("w2");
    let w3 = WorkerCount::new(3).expect("w3");

    assert_eq!(
        RaceRoster::for_workers(w1).as_slice(),
        &[EngineChoice::Dual]
    );
    assert_eq!(
        RaceRoster::for_workers(w2).as_slice(),
        &[EngineChoice::Dual, EngineChoice::Barrier]
    );
    assert_eq!(
        RaceRoster::for_workers(w3).as_slice(),
        &[
            EngineChoice::Dual,
            EngineChoice::Primal,
            EngineChoice::Barrier,
        ]
    );
}

#[test]
fn concurrent_dispatch_uses_continuous_matrix_work_trigger() {
    let w2 = WorkerCount::new(2).expect("w2");
    let auto_pol = Policy::new().with_method(Method::Auto);
    let make = |rows, cols, nnz| LpProfile {
        rows,
        cols,
        nnz,
        start_hint: StartHint::Cold,
        has_cuts: false,
    };
    assert_eq!(
        SolvePlan::select(
            make(1_000, 2_000, AUTO_CONCURRENT_WORK - 3_001),
            &auto_pol,
            w2
        ),
        SolvePlan::Single(SimplexEngine::Dual)
    );
    assert_eq!(
        SolvePlan::select(make(1_441, 3_652, 43_167), &auto_pol, w2),
        SolvePlan::Concurrent
    );
    assert_eq!(
        SolvePlan::select(
            make(1_000, 2_000, AUTO_CONCURRENT_WORK - 3_000),
            &auto_pol,
            w2
        ),
        SolvePlan::Concurrent
    );
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_race_is_bitwise_deterministic_and_installs_winner_warm_state() {
    let model = small_lp();
    let workers = WorkerCount::new(2).expect("w2");
    let exec = Execution::Dedicated(workers);
    let policy = Policy::new().with_method(Method::Auto);

    let run_once = || -> (LpOutcome, Work, u64, u64, usize) {
        let core = SharedLpCore::new(model.clone(), &policy).expect("core");
        let mut warm =
            WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm");
        let mut ws = SimplexWorkspace::new();
        let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ctrl = run_control_unbounded(&mut clock);
        let solved = WorkerReport::solve_concurrent(
            FrozenProblem::from_core(core),
            &mut warm,
            &mut ws,
            &policy,
            &exec,
            &mut ctrl,
        )
        .expect("concurrent");
        let tallies = ctrl.into_tallies();
        let has_factor = usize::from(warm.basis().has_factor());
        (
            solved.outcome,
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

#[cfg(feature = "threads")]
#[test]
fn three_worker_concurrent_race_includes_barrier_and_is_deterministic() {
    let model = small_lp();
    let w3 = WorkerCount::new(3).expect("w3");
    let exec3 = Execution::Dedicated(w3);
    assert_eq!(RaceRoster::for_workers(w3).as_slice().len(), 3);
    let auto_pol = Policy::new().with_method(Method::Auto);
    let run = || {
        let core = SharedLpCore::new(model.clone(), &auto_pol).expect("core");
        let mut warm =
            WarmEngine::logical(WorkingView::from_model(core.model()), &auto_pol).expect("warm");
        let mut ws = SimplexWorkspace::new();
        let mut c = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
        let mut ct = run_control_unbounded(&mut c);
        let res = WorkerReport::solve_concurrent(
            FrozenProblem::from_core(core),
            &mut warm,
            &mut ws,
            &auto_pol,
            &exec3,
            &mut ct,
        )
        .expect("race");
        (res.outcome, *ct.tallies())
    };
    let (r1, t1) = run();
    let (r2, t2) = run();
    assert_eq!(r1, r2);
    assert_eq!(t1, t2);
    assert!(matches!(r1, LpOutcome::Optimal(_)));
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_respects_nonzero_parent_clock_relative_deadline_and_cancel() {
    use milp_core::clock::{CancelToken, Deadline};

    let model = small_lp();
    let workers = WorkerCount::new(2).expect("w2");
    let exec = Execution::Dedicated(workers);
    let policy = Policy::new().with_method(Method::Auto);
    let make_runner = || {
        let core = SharedLpCore::new(model.clone(), &policy).expect("core");
        let warm =
            WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm");
        (
            FrozenProblem::from_core(core),
            warm,
            SimplexWorkspace::new(),
        )
    };

    let (fp, mut warm, mut ws) = make_runner();
    let mut base_clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut base_ctrl = run_control_unbounded(&mut base_clock);
    let _ = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut base_ctrl)
        .expect("base race");
    let full_work = base_ctrl.tallies().work;

    let (fp, mut warm, mut ws) = make_runner();
    let mut clock = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    clock.charge(Work::new(100_000));
    let deadline = Deadline::at(clock.now().saturating_add(Work::new(1)));
    let mut ctrl = RunControl::new(
        &mut clock,
        RunLimits::unbounded().with_stop_deadline(deadline),
    );
    let out = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl)
        .expect("race")
        .outcome;
    assert!(matches!(
        out,
        LpOutcome::Stopped {
            kind: StopKind::WorkStop,
            ..
        }
    ));
    assert!(ctrl.tallies().work < full_work);

    let (fp, mut warm, mut ws) = make_runner();
    let mut clock2 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    clock2.charge(Work::new(50_000));
    let budget = Deadline::at(clock2.now().saturating_add(Work::new(1)));
    let mut ctrl2 = RunControl::new(
        &mut clock2,
        RunLimits::unbounded().with_budget_deadline(budget),
    );
    let out2 = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl2)
        .expect("b")
        .outcome;
    assert!(matches!(
        out2,
        LpOutcome::Stopped {
            kind: StopKind::WorkBudget,
            ..
        }
    ));
    assert!(ctrl2.tallies().work < full_work);

    let (fp, mut warm, mut ws) = make_runner();
    let mut clock_it = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_it = RunControl::new(&mut clock_it, RunLimits::unbounded().with_iter_limit(2));
    assert!(ctrl_it.record_iteration().is_ok());
    let out_it =
        WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl_it)
            .expect("iter")
            .outcome;
    assert!(matches!(
        out_it,
        LpOutcome::Stopped {
            kind: StopKind::IterLimit,
            ..
        }
    ));
    assert!(ctrl_it.tallies().iterations <= 3);

    let (fp, mut warm, mut ws) = make_runner();
    let extra_cancel = CancelToken::new();
    extra_cancel.cancel();
    let mut clock3 = DetClock::with_cancel(WorkerId::MAIN, FamilyWeights::default(), extra_cancel);
    let mut ctrl3 = RunControl::new(&mut clock3, RunLimits::unbounded());
    let out3 = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl3)
        .expect("cancel")
        .outcome;
    assert!(matches!(
        out3,
        LpOutcome::Stopped {
            kind: StopKind::Cancelled,
            ..
        }
    ));

    let (fp, mut warm, mut ws) = make_runner();
    let mut clock4 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    std::mem::forget(clock4.push_budget(BudgetCap::new(Work::new(1))));
    let mut ctrl4 = run_control_unbounded(&mut clock4);
    let out4 = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl4)
        .expect("fb")
        .outcome;
    assert!(matches!(
        out4,
        LpOutcome::Stopped {
            kind: StopKind::WorkBudget | StopKind::WorkStop,
            ..
        }
    ));

    let (fp, mut warm, mut ws) = make_runner();
    let mut clock5 = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    std::mem::forget(clock5.push_stop(StopCap::new(Work::new(1))));
    let mut ctrl5 = run_control_unbounded(&mut clock5);
    let out5 = WorkerReport::solve_concurrent(fp, &mut warm, &mut ws, &policy, &exec, &mut ctrl5)
        .expect("fs")
        .outcome;
    assert!(matches!(
        out5,
        LpOutcome::Stopped {
            kind: StopKind::WorkStop,
            ..
        }
    ));
}

#[test]
fn reduce_reports_ceiling_invariance_and_invariant_ordering() {
    use milp_core::clock::{ClockDelta, Tallies, UnweightedStats, Work};

    let model = small_lp();
    let policy = Policy::new();
    let core = SharedLpCore::new(model.clone(), &policy).expect("core");
    let weights = FamilyWeights::default();
    let w0 = WorkerId::new(0);
    let w1 = WorkerId::new(1);

    let mut base_warm =
        WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm");
    let mut ws = SimplexWorkspace::new();
    let mut c = DetClock::new(w0, weights);
    let mut ct = run_control_unbounded(&mut c);
    let cert_out = super::Driver::solve(
        super::dispatch::ActiveRefs::from_core(&core),
        || FrozenProblem::from_core(std::sync::Arc::clone(&core)),
        &mut base_warm,
        &mut ws,
        super::SolveEnv {
            policy: &policy,
            exec: &Execution::Inline,
        },
        &mut ct,
    )
    .expect("solve")
    .outcome;

    let run_reduce = |loser_work: u64, loser_result: Result<LpOutcome, Error>| {
        let mut target_warm = base_warm.clone();
        let mut clk = DetClock::new(w0, weights);
        let mut ctrl = run_control_unbounded(&mut clk);
        let reports = vec![
            WorkerReport {
                worker: w0,
                finish_work: 100,
                delta: ClockDelta::new(w0, UnweightedStats::ZERO, Work::new(100)),
                tallies: Tallies::default(),
                engine: Some(ExecutedEngine::Dual),
                result: Ok(cert_out.clone()),
                warm: base_warm.clone(),
            },
            WorkerReport {
                worker: w1,
                finish_work: loser_work,
                delta: ClockDelta::new(w1, UnweightedStats::ZERO, Work::new(loser_work)),
                tallies: Tallies::default(),
                engine: Some(ExecutedEngine::Barrier),
                result: loser_result,
                warm: base_warm.clone(),
            },
        ];
        let res = WorkerReport::reduce_reports(&mut target_warm, reports, weights, &mut ctrl)
            .map(|s| s.outcome);
        (
            res,
            ctrl.tallies().work,
            ctrl.tallies().ops,
            ctrl.clock().view().stats().total().get(),
        )
    };

    let ceiling_stop = Ok(LpOutcome::Stopped {
        kind: StopKind::RaceCeiling,
        dual_bound: None,
        primal: None,
    });
    let (r_early, w_early, o_early, s_early) = run_reduce(80, ceiling_stop.clone());
    let (r_late, w_late, o_late, s_late) = run_reduce(120, ceiling_stop);
    let (r_lim, w_lim, o_lim, s_lim) =
        run_reduce(105, Err(Error::LimitReached(StopKind::RaceCeiling)));
    let (r_other_lim, w_other_lim, o_other_lim, s_other_lim) =
        run_reduce(80, Err(Error::LimitReached(StopKind::WorkStop)));
    assert!(matches!(r_early, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_late, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_lim, Ok(LpOutcome::Optimal(_))));
    assert!(matches!(r_other_lim, Ok(LpOutcome::Optimal(_))));
    assert_eq!(w_early, Work::new(200));
    assert_eq!(w_late, Work::new(200));
    assert_eq!(w_lim, Work::new(200));
    assert_eq!(w_other_lim, Work::new(180));
    assert_eq!(o_early, s_early);
    assert_eq!(o_late, s_late);
    assert_eq!(o_lim, s_lim);
    assert_eq!(o_other_lim, s_other_lim);

    let inv_err = |msg: &'static str| {
        Err(Error::Invariant(Box::new(invariant::Error::new(
            Origin::Simplex,
            msg,
        ))))
    };

    let (r_after, _, _, _) = run_reduce(101, inv_err("late"));
    assert!(matches!(r_after, Ok(LpOutcome::Optimal(_))));

    let (r_tie, _, _, _) = run_reduce(100, inv_err("tie"));
    assert_eq!(r_tie, inv_err("tie"));
    let (r_before, _, _, _) = run_reduce(50, inv_err("early"));
    assert_eq!(r_before, inv_err("early"));

    let mut target_inv = base_warm.clone();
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
            engine: Some(ExecutedEngine::Dual),
            result: Ok(cert_out),
            warm: base_warm.clone(),
        },
        WorkerReport {
            worker: w1,
            finish_work: 50,
            delta: ClockDelta::new(w1, UnweightedStats::ZERO, Work::new(50)),
            tallies: inv_t,
            engine: Some(ExecutedEngine::Barrier),
            result: inv_err("early"),
            warm: base_warm.clone(),
        },
        WorkerReport {
            worker: WorkerId::new(2),
            finish_work: 105,
            delta: ClockDelta::new(WorkerId::new(2), UnweightedStats::ZERO, Work::new(105)),
            tallies: sib_t,
            engine: Some(ExecutedEngine::Primal),
            result: Ok(LpOutcome::Stopped {
                kind: StopKind::RaceCeiling,
                dual_bound: None,
                primal: None,
            }),
            warm: base_warm,
        },
    ];
    let res_inv =
        WorkerReport::reduce_reports(&mut target_inv, inv_reports, weights, &mut ctrl_inv)
            .map(|s| s.outcome);
    assert_eq!(res_inv, inv_err("early"));
    assert_eq!(ctrl_inv.tallies().iterations, 3);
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
    let core = SharedLpCore::new(model.clone(), &policy).expect("core");
    let mut warm =
        WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm");

    let before = warm
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(before, 0);

    let mut ws = SimplexWorkspace::new();
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = run_control_unbounded(&mut clk);
    let out = super::Driver::solve(
        super::dispatch::ActiveRefs::from_core(&core),
        || FrozenProblem::from_core(std::sync::Arc::clone(&core)),
        &mut warm,
        &mut ws,
        super::SolveEnv {
            policy: &policy,
            exec: &Execution::Inline,
        },
        &mut ctrl,
    )
    .expect("solve")
    .outcome;
    assert!(matches!(out, LpOutcome::Optimal(_)));
    let after = warm
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(after, 2);

    let mut warm_restored =
        WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm2");
    let logical_snap = Partition::logical(2, 2).expect("log").snapshot();
    warm_restored
        .restore_basis(core.scaled(), &logical_snap)
        .expect("restore");
    warm_restored
        .maybe_apply_crash(SimplexEngine::Dual, core.scaled(), &mut ctrl)
        .expect("crash skip");
    let still_logical = warm_restored
        .basis_snapshot()
        .basic_cols()
        .iter()
        .filter(|(_, c)| c.index() < model.var_count())
        .count();
    assert_eq!(still_logical, 0, "warm start must skip crash basis");
}

#[test]
fn sound3_exec_errors_map_to_invariant_never_recoverable() {
    use milp_core::exec::{self, SolveId};

    let solve = SolveId::Caller(1);
    for err in [
        exec::Error::WorkerPanicked {
            solve,
            worker: Some(WorkerId::new(0)),
        },
        exec::Error::PoolShutDown,
        exec::Error::DuplicateSolve { solve },
    ] {
        let mapped = WorkerReport::map_exec_error(&err);
        assert!(
            matches!(mapped, Error::Invariant(_)),
            "expected Error::Invariant, got {mapped:?}"
        );
    }
}

#[test]
fn det1_absorb_merged_work_reconciles_tallies_and_clock_stats() {
    use milp_core::clock::{ClockDelta, CounterFamily, Ops, Tallies, UnweightedStats, Work};

    let model = small_lp();
    let policy = Policy::new();
    let core = SharedLpCore::new(model, &policy).expect("core");
    let weights = FamilyWeights::default();
    let w0 = WorkerId::new(0);
    let w1 = WorkerId::new(1);
    let mut warm =
        WarmEngine::logical(WorkingView::from_model(core.model()), &policy).expect("warm");
    let mut ws = SimplexWorkspace::new();
    let mut c = DetClock::new(w0, weights);
    let mut ct = run_control_unbounded(&mut c);
    let cert_out = super::Driver::solve(
        super::dispatch::ActiveRefs::from_core(&core),
        || FrozenProblem::from_core(std::sync::Arc::clone(&core)),
        &mut warm,
        &mut ws,
        super::SolveEnv {
            policy: &policy,
            exec: &Execution::Inline,
        },
        &mut ct,
    )
    .expect("solve")
    .outcome;
    let base_ops = ct.tallies().ops;
    let base_stats = ct.clock().view().stats().total().get();
    assert_eq!(base_ops, base_stats);

    let mut d0_counts = [Ops::ZERO; CounterFamily::COUNT];
    if let Some(slot) = d0_counts.get_mut(CounterFamily::Engine.index()) {
        *slot = Ops::new(11);
    }
    let d0_stats = UnweightedStats::new(d0_counts);
    let mut d1_counts = [Ops::ZERO; CounterFamily::COUNT];
    if let Some(slot) = d1_counts.get_mut(CounterFamily::Engine.index()) {
        *slot = Ops::new(29);
    }
    let d1_stats = UnweightedStats::new(d1_counts);
    let reports = vec![
        WorkerReport {
            worker: w0,
            finish_work: 100,
            delta: ClockDelta::new(w0, d0_stats, Work::new(100)),
            tallies: Tallies {
                ops: 999,
                iterations: 4,
                ..Tallies::default()
            },
            engine: Some(ExecutedEngine::Dual),
            result: Ok(cert_out),
            warm: warm.clone(),
        },
        WorkerReport {
            worker: w1,
            finish_work: 120,
            delta: ClockDelta::new(w1, d1_stats, Work::new(120)),
            tallies: Tallies {
                ops: 777,
                iterations: 8,
                ..Tallies::default()
            },
            engine: Some(ExecutedEngine::Barrier),
            result: Ok(LpOutcome::Stopped {
                kind: StopKind::RaceCeiling,
                dual_bound: None,
                primal: None,
            }),
            warm: warm.clone(),
        },
    ];
    let _ = WorkerReport::reduce_reports(&mut warm, reports, weights, &mut ct).expect("reduce");
    assert_eq!(
        ct.tallies().ops,
        ct.clock().view().stats().total().get(),
        "RunControl tallies.ops and DetClock view stats must stay consistent"
    );
}
