use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_exact::value::Value;
use milp_exact::wide::Wide;

use crate::counter::{RunControl, StopKind};
use crate::model::{Builder, Model};
use crate::outcome::LpOutcome;
use crate::policy::{Method, PresolveMode, SimplexPolicy};
use crate::slot::Var;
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

fn add_constraint(builder: &mut Builder, bounds: Interval<i64>, terms: &[(Var, i64)]) {
    let row = builder.add_row(bounds).unwrap();
    for &(var, coeff) in terms {
        builder.add_entry(row, var, coeff).unwrap();
    }
}

fn assert_all_methods_agree(model: &Model, expected_obj: Value) {
    let methods = [
        Method::Auto,
        Method::Dual,
        Method::Primal,
        Method::Sifting,
        Method::Barrier,
    ];
    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for method in methods {
            let policy = SimplexPolicy::default()
                .with_method(method)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(model, policy, &mut control).unwrap();
            match &outcome {
                LpOutcome::Optimal(cert) => {
                    cert.reverify(model).unwrap();
                    assert_eq!(
                        cert.objective(),
                        expected_obj,
                        "method={method:?} presolve={presolve:?}"
                    );
                }
                LpOutcome::Infeasible(_)
                | LpOutcome::Unbounded(_)
                | LpOutcome::DualInfeasible
                | LpOutcome::Stopped(_) => panic!(
                    "unexpected outcome {outcome:?} for method={method:?} presolve={presolve:?}"
                ),
            }
        }
    }
}

#[test]
fn certifies_fractional_non_dyadic_optima_across_all_methods() {
    // min  3 x + 2 y
    // s.t. 7 x + 2 y >= 1
    //      2 x + 11 y >= 1
    //      x, y >= 0
    // Optimal basis intersection:
    //   x = 9 / 73, y = 5 / 73, obj = 37 / 73.
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), 3).unwrap();
    let y = builder.add_var(nonneg(), 2).unwrap();
    add_constraint(&mut builder, at_least(1), &[(x, 7), (y, 2)]);
    add_constraint(&mut builder, at_least(1), &[(x, 2), (y, 11)]);
    let model = builder.build().unwrap();

    assert_all_methods_agree(&model, rational(37, 73));
}

#[test]
fn certifies_maximize_with_offset_ranged_row_and_free_var() {
    // max  10 + 5 x - y
    // s.t.  2 <= 3 x + y <= 7
    //       1 <= x <= 4
    //       y free
    // With y = 2 - 3 x, obj = 10 + 5 x - (2 - 3 x) = 8 + 8 x, max at x = 4, y = -10, obj = 40.
    let mut builder = Model::builder();
    builder.set_sense(ObjSense::Maximize);
    builder.set_obj_offset(10).unwrap();
    let x = builder.add_var(ranged(1, 4), 5).unwrap();
    let y = builder.add_var(free_interval(), -1).unwrap();
    add_constraint(&mut builder, ranged(2, 7), &[(x, 3), (y, 1)]);
    let model = builder.build().unwrap();

    assert_all_methods_agree(&model, Value::from_i64(40));
}

#[test]
fn certifies_infeasible_models_including_free_variables() {
    // x + y = 5, x + y <= 2, y free -> infeasible via equality + upper bound.
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), 1).unwrap();
    let y = builder.add_var(free_interval(), 0).unwrap();
    add_constraint(&mut builder, fixed(5), &[(x, 1), (y, 1)]);
    add_constraint(&mut builder, at_most(2), &[(x, 1), (y, 1)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for method in [
            Method::Auto,
            Method::Dual,
            Method::Primal,
            Method::Sifting,
            Method::Barrier,
        ] {
            let policy = SimplexPolicy::default()
                .with_method(method)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &mut control).unwrap();
            let LpOutcome::Infeasible(cert) = outcome else {
                panic!("expected Infeasible for {method:?}/{presolve:?}, got {outcome:?}");
            };
            cert.reverify(&model).unwrap();
        }
    }
}

#[test]
fn certifies_unbounded_models_even_under_dual_and_auto() {
    // min -2 x - y
    // s.t. x - y <= 1
    //      x + 2 y >= 2
    //      x, y >= 0
    // Feasible at (0, 1); ray (1, 1) satisfies x-y=0<=0, x+2y=3>=0, obj rate = -3 < 0.
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), -2).unwrap();
    let y = builder.add_var(nonneg(), -1).unwrap();
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    add_constraint(&mut builder, at_least(2), &[(x, 1), (y, 2)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for method in [
            Method::Auto,
            Method::Dual,
            Method::Primal,
            Method::Sifting,
            Method::Barrier,
        ] {
            let policy = SimplexPolicy::default()
                .with_method(method)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &mut control).unwrap();
            let LpOutcome::Unbounded(cert) = outcome else {
                panic!("expected Unbounded for {method:?}/{presolve:?}, got {outcome:?}");
            };
            assert!(cert.obj_rate().is_negative());
        }
    }
}

#[test]
fn primal_and_dual_infeasible_model_proves_infeasible() {
    // min -x - y
    // s.t. x - y >= 2
    //      x - y <= 1
    //      x, y >= 0
    // Dual infeasible (unbounded cost direction) AND primal infeasible (contradictory rows).
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), -1).unwrap();
    let y = builder.add_var(nonneg(), -1).unwrap();
    add_constraint(&mut builder, at_least(2), &[(x, 1), (y, -1)]);
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    let model = builder.build().unwrap();

    for presolve in [PresolveMode::Off, PresolveMode::Auto] {
        for method in [Method::Auto, Method::Dual, Method::Primal, Method::Barrier] {
            let policy = SimplexPolicy::default()
                .with_method(method)
                .with_presolve(presolve);
            let mut clock = fresh_clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve(&model, policy, &mut control).unwrap();
            let LpOutcome::Infeasible(cert) = outcome else {
                panic!("expected Infeasible for {method:?}/{presolve:?}, got {outcome:?}");
            };
            cert.reverify(&model).unwrap();
        }
    }
}

#[test]
fn enforces_policy_max_iterations_and_merges_tallies() {
    let mut builder = Model::builder();
    let vars: Vec<Var> = (0_i64..6)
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

    let zero_cap = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_method(Method::Dual)
        .with_max_iterations(Some(0));
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve(&model, zero_cap, &mut control).unwrap();
    assert!(matches!(
        outcome,
        LpOutcome::Stopped(StopKind::IterationLimit)
    ));

    let uncapped = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_method(Method::Primal);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve(&model, uncapped, &mut control).unwrap();
    let LpOutcome::Optimal(cert) = outcome else {
        panic!("expected Optimal, got {outcome:?}");
    };
    cert.reverify(&model).unwrap();
    assert!(control.tallies().refactorizations >= 1);

    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(0)));
    let outcome = solve(&model, uncapped, &mut control).unwrap();
    assert!(matches!(outcome, LpOutcome::Stopped(StopKind::WorkLimit)));
}

#[test]
fn presolve_recovers_optimal_and_unbounded_with_substitutions() {
    // Variable x0 is fixed by a singleton equality, x1 is forced by activity bounds.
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
    let LpOutcome::Optimal(cert) = solve(&opt_model, policy, &mut control).unwrap() else {
        panic!("expected Optimal");
    };
    cert.reverify(&opt_model).unwrap();
    // x0 = 2 (forced by 2*x0 = 4), x1 >= 2, x1 + x2 >= 5 -> x1 = 2, x2 = 3 -> obj = 10 + 6 + 3 = 19.
    assert_eq!(cert.objective(), Value::from_i64(19));

    // Unbounded after fixing x0 = 2.
    let mut ub = Model::builder();
    let a = ub.add_var(nonneg(), 1).unwrap();
    let b = ub.add_var(nonneg(), -4).unwrap();
    let c = ub.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut ub, fixed(2), &[(a, 1)]);
    add_constraint(&mut ub, at_least(3), &[(a, 1), (b, 1), (c, 1)]);
    let ub_model = ub.build().unwrap();

    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Unbounded(cert) = solve(&ub_model, policy, &mut control).unwrap() else {
        panic!("expected Unbounded");
    };
    assert!(cert.obj_rate().is_negative());
}

#[test]
fn presolve_fallback_shares_single_max_iterations_budget() {
    // Primal and dual infeasible model causes Dual fallback into Primal, exercising
    // shared iteration accounting across PresolveMode::Auto and unpresolved retries.
    let mut builder = Model::builder();
    let x = builder.add_var(nonneg(), -1).unwrap();
    let y = builder.add_var(nonneg(), -1).unwrap();
    add_constraint(&mut builder, at_least(2), &[(x, 1), (y, -1)]);
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    let model = builder.build().unwrap();

    for cap in [0_u64, 1, 2] {
        let policy = SimplexPolicy::default()
            .with_presolve(PresolveMode::Auto)
            .with_method(Method::Dual)
            .with_max_iterations(Some(cap));
        let mut clock = fresh_clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve(&model, policy, &mut control).unwrap();
        assert!(
            control.tallies().iterations <= cap,
            "cap={cap}, got iterations={} outcome={outcome:?}",
            control.tallies().iterations
        );
    }
}

#[test]
fn exact_basis_charges_ops_and_respects_stop_cap() {
    use crate::basis::SimplexCore;
    use crate::solve::exact_lu::{ExactBasis, FactorOutcome};
    use crate::state::Status;

    // 2x2 invertible structural basis.
    let mut builder = Model::builder();
    let x0 = builder.add_var(nonneg(), 1).unwrap();
    let x1 = builder.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut builder, fixed(3), &[(x0, 2), (x1, 1)]);
    add_constraint(&mut builder, fixed(5), &[(x0, 1), (x1, 3)]);
    let model = builder.build().unwrap();
    let core = SimplexCore::new(&model, SimplexPolicy::default()).unwrap();
    let mut partition = core.state().partition().clone();
    let r0 = model.row_bounds().keys().next().unwrap();
    let r1 = model.row_bounds().keys().nth(1).unwrap();
    let l0 = crate::state::logical_col(2, r0).unwrap();
    let l1 = crate::state::logical_col(2, r1).unwrap();
    let p0 = partition.position_of(l0).unwrap();
    let p1 = partition.position_of(l1).unwrap();
    partition
        .pivot(p0, crate::state::structural_col(x0), Status::AtLower)
        .unwrap();
    partition
        .pivot(p1, crate::state::structural_col(x1), Status::AtLower)
        .unwrap();

    // Stopped immediately on zero work cap.
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(0)));
    let stopped = ExactBasis::factor(&model, &partition, &mut control).unwrap();
    assert!(matches!(
        stopped,
        FactorOutcome::Stopped(StopKind::WorkLimit)
    ));

    // Factored with exact ops recorded.
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let factored = ExactBasis::factor(&model, &partition, &mut control).unwrap();
    assert!(matches!(factored, FactorOutcome::Factored(_)));
    assert!(control.tallies().exact_checks >= 1);
}

#[test]
fn certify_handles_zero_nan_farkas_and_maximize_unbounded() {
    use milp_core::index::IndexVec;

    use crate::basis::SimplexCore;
    use crate::solve::certify::{Certifier, CertifyResult};

    let mut builder = Model::builder();
    builder.set_sense(ObjSense::Maximize);
    let x = builder.add_var(nonneg(), 3).unwrap();
    let y = builder.add_var(nonneg(), 1).unwrap();
    add_constraint(&mut builder, at_most(1), &[(x, 1), (y, -1)]);
    let model = builder.build().unwrap();

    let policy = SimplexPolicy::default()
        .with_presolve(PresolveMode::Off)
        .with_method(Method::Auto);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let LpOutcome::Unbounded(cert) = solve(&model, policy, &mut control).unwrap() else {
        panic!("expected Unbounded for Maximize problem");
    };
    assert!(cert.obj_rate() > Value::ZERO);

    // Zero / NaN Farkas vectors fail cleanly without panicking.
    let core = SimplexCore::new(&model, policy).unwrap();
    let certifier = Certifier::new(&model);
    let mut bad_farkas: IndexVec<crate::slot::Row, f64> = IndexVec::new();
    bad_farkas.fill(model.row_count(), f64::NAN);
    let mut clock = fresh_clock();
    let mut control = RunControl::new(&mut clock);
    let res = certifier
        .certify_infeasible(&core, &bad_farkas, &mut control)
        .unwrap();
    assert!(matches!(res, CertifyResult::Failed));
}
