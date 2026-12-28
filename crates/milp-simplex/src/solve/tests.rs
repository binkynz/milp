use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::exec::Execution;
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use crate::counter::{RunControl, StopKind};
use crate::model::{Builder, Model};
use crate::outcome::LpOutcome;
use crate::policy::{EngineKind, PresolveMode, SimplexPolicy, SolveStrategy};
use crate::slot::LpCol;
use crate::solve;

fn fresh_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn nonneg() -> Interval<i64> {
    Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).unwrap()
}

fn free_interval() -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).unwrap()
}

fn at_least(lo: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Unbounded).unwrap()
}

fn at_most(hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Finite(hi)).unwrap()
}

fn ranged(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).unwrap()
}

fn fixed(val: i64) -> Interval<i64> {
    Interval::point(val)
}

fn rational(num: i64, den: i64) -> Value {
    Value::new(Wide::from_i64(num), Wide::from_i64(den)).unwrap()
}

fn add_constraint(builder: &mut Builder, bounds: Interval<i64>, terms: &[(LpCol, i64)]) {
    let row = builder.add_row(bounds).unwrap();
    for &(col, coeff) in terms {
        builder.add_entry(row, col, coeff).unwrap();
    }
}

fn all_strategies() -> [SolveStrategy; 5] {
    [
        SolveStrategy::Auto,
        SolveStrategy::Explicit(EngineKind::Dual),
        SolveStrategy::Explicit(EngineKind::Primal),
        SolveStrategy::Explicit(EngineKind::Sifting),
        SolveStrategy::Explicit(EngineKind::Barrier),
    ]
}

fn assert_all_strategies_agree(model: &Model, expected_obj: Value) {
    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for strategy in all_strategies() {
            let policy = SimplexPolicy::default()
                .with_strategy(strategy)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(model, policy, &Execution::Inline, &mut control).unwrap();
            match &outcome {
                LpOutcome::Optimal(cert) => {
                    cert.reverify(model).unwrap();
                    assert_eq!(
                        cert.objective(),
                        expected_obj,
                        "strategy={strategy:?} presolve={presolve:?}"
                    );
                }
                LpOutcome::Infeasible(_)
                | LpOutcome::Unbounded(_)
                | LpOutcome::DualInfeasible
                | LpOutcome::Stopped(_) => panic!(
                    "unexpected outcome {outcome:?} for strategy={strategy:?} presolve={presolve:?}"
                ),
            }
        }
    }
}

#[test]
fn certifies_fractional_non_dyadic_optima_across_all_strategies() {
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), 3).unwrap();
    let y = builder.add_var(nonneg(), 2).unwrap();
    add_constraint(&mut builder, at_least(1), &[(x, 7), (y, 2)]);
    add_constraint(&mut builder, at_least(1), &[(x, 2), (y, 11)]);
    let model = builder.build().unwrap();

    assert_all_strategies_agree(&model, rational(37, 73));
}

#[test]
fn certifies_maximize_with_offset_ranged_row_and_free_var() {
    let mut builder = Model::builder();
    builder.set_sense(ObjSense::Maximize);
    builder.set_obj_offset(10).unwrap();
    let x = builder.add_var(ranged(1, 4), 5).unwrap();
    let y = builder.add_var(free_interval(), -1).unwrap();
    add_constraint(&mut builder, ranged(2, 7), &[(x, 3), (y, 1)]);
    let model = builder.build().unwrap();

    assert_all_strategies_agree(&model, Value::from_i64(40));
}

#[test]
fn certifies_infeasible_models_including_free_variables() {
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), 1).unwrap();
    let y = builder.add_var(free_interval(), 0).unwrap();
    add_constraint(&mut builder, fixed(5), &[(x, 1), (y, 1)]);
    add_constraint(&mut builder, at_most(2), &[(x, 1), (y, 1)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for strategy in all_strategies() {
            let policy = SimplexPolicy::default()
                .with_strategy(strategy)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &Execution::Inline, &mut control).unwrap();
            let LpOutcome::Infeasible(cert) = outcome else {
                panic!("expected Infeasible for {strategy:?}/{presolve:?}, got {outcome:?}");
            };
            cert.reverify(&model).unwrap();
        }
    }
}

#[test]
fn certifies_unbounded_models_even_under_dual_and_auto() {
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), -2).unwrap();
    let y = builder.add_var(nonneg(), -1).unwrap();
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    add_constraint(&mut builder, at_least(2), &[(x, 1), (y, 2)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for strategy in all_strategies() {
            let policy = SimplexPolicy::default()
                .with_strategy(strategy)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &Execution::Inline, &mut control).unwrap();
            let LpOutcome::Unbounded(cert) = outcome else {
                panic!("expected Unbounded for {strategy:?}/{presolve:?}, got {outcome:?}");
            };
            cert.reverify(&model).unwrap();
            assert!(cert.obj_rate().is_negative());
        }
    }
}

#[test]
fn primal_and_dual_infeasible_model_proves_infeasible() {
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), -1).unwrap();
    let y = builder.add_var(nonneg(), -1).unwrap();
    add_constraint(&mut builder, at_least(2), &[(x, 1), (y, -1)]);
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for strategy in [
            SolveStrategy::Auto,
            SolveStrategy::Explicit(EngineKind::Dual),
            SolveStrategy::Explicit(EngineKind::Primal),
            SolveStrategy::Explicit(EngineKind::Barrier),
        ] {
            let policy = SimplexPolicy::default()
                .with_strategy(strategy)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &Execution::Inline, &mut control).unwrap();
            let LpOutcome::Infeasible(cert) = outcome else {
                panic!("expected Infeasible for {strategy:?}/{presolve:?}, got {outcome:?}");
            };
            cert.reverify(&model).unwrap();
        }
    }
}

#[test]
fn enforces_run_control_iteration_limit_and_work_cap() {
    let mut builder = Model::builder();
    let vars: Vec<LpCol> = (0_i64..6)
        .map(|i| builder.add_var(nonneg(), -(i + 1)).unwrap())
        .collect();
    for (k, pair) in vars.windows(2).enumerate() {
        let &[a, b] = pair else { continue };
        let lo = i64::try_from(k + 1).unwrap();
        if k == 0 {
            add_constraint(&mut builder, at_most(lo * 10), &[(a, 3), (b, 3)]);
        } else {
            let Some(&first) = vars.first() else { continue };
            add_constraint(
                &mut builder,
                at_most(lo * 10),
                &[(a, 2), (b, 3), (first, 1)],
            );
        }
    }
    let model = builder.build().unwrap();

    let dual = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_strategy(SolveStrategy::Explicit(EngineKind::Dual));
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(0));
    let outcome = solve(&model, dual, &Execution::Inline, &mut control).unwrap();
    assert!(matches!(
        outcome,
        LpOutcome::Stopped(StopKind::IterationLimit)
    ));

    let primal = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_strategy(SolveStrategy::Explicit(EngineKind::Primal));
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve(&model, primal, &Execution::Inline, &mut control).unwrap();
    let LpOutcome::Optimal(cert) = outcome else {
        panic!("expected Optimal, got {outcome:?}");
    };
    cert.reverify(&model).unwrap();
    assert!(control.tallies().refactorizations >= 1);

    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(0)));
    let outcome = solve(&model, primal, &Execution::Inline, &mut control).unwrap();
    assert!(matches!(outcome, LpOutcome::Stopped(StopKind::WorkLimit)));
}

#[test]
fn presolve_recovers_optimal_and_unbounded_with_substitutions() {
    let mut builder = Model::builder();
    let x0 = builder.add_var(nonneg(), 5).unwrap();
    let x1 = builder.add_var(nonneg(), 3).unwrap();
    let x2 = builder.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut builder, fixed(4), &[(x0, 2)]);
    add_constraint(&mut builder, at_least(6), &[(x0, 1), (x1, 2)]);
    add_constraint(&mut builder, at_least(5), &[(x1, 1), (x2, 1)]);
    let opt_model = builder.build().unwrap();

    let policy = SimplexPolicy::default().with_presolve(PresolveMode::Auto);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Optimal(cert) =
        solve(&opt_model, policy, &Execution::Inline, &mut control).unwrap()
    else {
        panic!("expected Optimal");
    };
    cert.reverify(&opt_model).unwrap();
    assert_eq!(cert.objective(), Value::from_i64(19));

    let mut ub = Model::builder();
    let a = ub.add_var(nonneg(), 1).unwrap();
    let b = ub.add_var(nonneg(), -4).unwrap();
    let c = ub.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut ub, fixed(2), &[(a, 1)]);
    add_constraint(&mut ub, at_least(3), &[(a, 1), (b, 1), (c, 1)]);
    let ub_model = ub.build().unwrap();

    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Unbounded(cert) =
        solve(&ub_model, policy, &Execution::Inline, &mut control).unwrap()
    else {
        panic!("expected Unbounded");
    };
    cert.reverify(&ub_model).unwrap();
    assert!(cert.obj_rate().is_negative());
}

#[test]
fn certify_handles_zero_nan_farkas_and_maximize_unbounded() {
    use milp_core::index::IndexVec;

    use crate::engine::bound::WorkingView;
    use crate::engine::scale::Scaling;
    use crate::engine::state::Basis;
    use crate::solve::certify::{Certifier, CertifyResult};

    let mut builder = Model::builder();
    builder.set_sense(ObjSense::Maximize);
    let x = builder.add_var(nonneg(), 3).unwrap();
    let y = builder.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_strategy(SolveStrategy::Auto);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Unbounded(cert) =
        solve(&model, policy, &Execution::Inline, &mut control).unwrap()
    else {
        panic!("expected Unbounded for Maximize problem");
    };
    cert.reverify(&model).unwrap();
    assert!(cert.obj_rate() > Value::ZERO);

    let view = WorkingView::from_model(&model);
    let _scaling = Scaling::compute(&view, policy.scaling());
    let basis = Basis::new_logical(view, policy.numerics()).unwrap();
    let certifier = Certifier::new(view);
    let mut bad_farkas: IndexVec<crate::slot::LpRow, f64> = IndexVec::new();
    bad_farkas.fill(model.row_count(), f64::NAN);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let res = certifier
        .certify_infeasible(basis.partition(), &bad_farkas, &mut control)
        .unwrap();
    assert!(matches!(res, CertifyResult::Failed));
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_race_is_deterministic_under_dedicated_and_pool() {
    use milp_core::exec::{ThreadPool, ThreadPoolConfig, WorkerCount};

    let mut builder = Model::builder();
    let size = 16_usize;
    let vars: Vec<LpCol> = (0..size)
        .map(|j| {
            let cost = i64::try_from((j * 7) % 11 + 2).unwrap();
            builder.add_var(nonneg(), cost).unwrap()
        })
        .collect();
    for i in 0..size {
        let entries = [
            (vars.get(i % size).copied().unwrap(), 4),
            (vars.get((i + 1) % size).copied().unwrap(), 2),
            (vars.get((i + 5) % size).copied().unwrap(), 1),
        ];
        let rhs = i64::try_from((i * 5) % 13 + 3).unwrap();
        add_constraint(&mut builder, at_least(rhs), &entries);
    }
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_strategy(SolveStrategy::Concurrent);

    let workers = WorkerCount::new(6).unwrap();
    let dedicated = Execution::Dedicated(workers);
    let pool = ThreadPool::new(&ThreadPoolConfig::new(workers)).unwrap();
    let pooled = Execution::Pool { pool, workers };

    let run_once = |exec: &Execution| {
        let mut clock = fresh_clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve(&model, policy, exec, &mut control).unwrap();
        let LpOutcome::Optimal(ref cert) = outcome else {
            panic!("expected Optimal, got {outcome:?}");
        };
        cert.reverify(&model).unwrap();
        (outcome, control.elapsed(), control.finish())
    };

    let first = run_once(&dedicated);
    for _ in 0..3 {
        assert_eq!(run_once(&dedicated), first);
        assert_eq!(run_once(&pooled), first);
    }
}

#[cfg(feature = "threads")]
#[test]
fn concurrent_race_propagates_det_clock_cancel_token() {
    use milp_core::clock::CancelToken;
    use milp_core::exec::WorkerCount;

    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut builder, at_least(1), &[(x, 1)]);
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_strategy(SolveStrategy::Concurrent);
    let exec = Execution::Dedicated(WorkerCount::new(2).unwrap());

    let cancel = CancelToken::new();
    let mut clock =
        DetClock::with_cancel(WorkerId::new(0), FamilyWeights::default(), cancel.clone());
    let mut control = RunControl::new(&mut clock);
    assert_eq!(control.cloned_cancels().len(), 1);
    cancel.cancel();
    let outcome = solve(&model, policy, &exec, &mut control).unwrap();
    assert_eq!(outcome, LpOutcome::Stopped(StopKind::Cancelled));
}
