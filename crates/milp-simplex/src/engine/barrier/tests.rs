use milp_core::clock::{StopCap, Work};
use milp_core::domain::ObjSense;
use milp_core::index::IndexVec;
use milp_core::units::{FiniteF64, Peak};
use proptest::prelude::*;

use super::cholesky::NormalFactor;
use super::fixtures::{
    FREE, NONNEG, dual_bound, feasible_model, model, objective, span, transport, unlimited_clock,
};
use super::ordering::Elimination;
use super::standard::{Conversion, StandardForm, StdCol, StdRow};
use super::{BarrierOutcome, BarrierPoint, solve_barrier};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::error::Error;
use crate::model::Model;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{LpCol, LpRow};

fn solve(model: &Model) -> BarrierOutcome {
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let numerics = policy.numerics();
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    solve_barrier(view, &scaling, numerics, &mut control).expect("barrier")
}

/// Asserts convergence, small unscaled residuals, and the expected objective.
fn assert_optimal(model: &Model, expected: f64) -> BarrierPoint {
    let outcome = solve(model);
    let BarrierOutcome::Optimal(point) = outcome else {
        panic!("expected optimal, got {outcome:?}");
    };
    let accuracy = point
        .accuracy(WorkingView::from_model(model))
        .expect("accuracy");
    assert!(accuracy.primal <= 1e-7, "{accuracy:?}");
    assert!(accuracy.dual <= 1e-7, "{accuracy:?}");
    let value = objective(model, &point.primal);
    assert!(
        (value - expected).abs() <= 1e-6 * (1.0 + expected.abs()),
        "objective {value} vs {expected}"
    );
    point
}

#[test]
fn maximize_with_inequalities() {
    // Vertex (2, 6) with row duals (0, 3/2, 1) in maximization units.
    let lp = model(
        ObjSense::Maximize,
        &[(NONNEG, 3), (NONNEG, 5)],
        &[
            ((None, Some(4)), &[1, 0]),
            ((None, Some(12)), &[0, 2]),
            ((None, Some(18)), &[3, 2]),
        ],
    );
    let point = assert_optimal(&lp, 36.0);
    let expect_primal = [2.0, 6.0];
    for (value, want) in point.primal.as_slice().iter().zip(expect_primal) {
        assert!((value - want).abs() < 1e-5, "{point:?}");
    }
    for (value, want) in point.dual.as_slice().iter().zip([0.0, -1.5, -1.0]) {
        assert!((value - want).abs() < 1e-5, "{point:?}");
    }
    for value in point.reduced_costs.as_slice() {
        assert!(value.abs() < 1e-5, "{point:?}");
    }
}

#[test]
fn equality_range_free_and_mirrored_columns() {
    let equality = model(
        ObjSense::Minimize,
        &[(NONNEG, 2), (NONNEG, 3), (NONNEG, 1)],
        &[
            ((Some(10), Some(10)), &[1, 1, 1]),
            ((Some(4), Some(4)), &[1, -1, 0]),
        ],
    );
    assert_optimal(&equality, 14.0);

    let range = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 2)],
        &[((Some(3), Some(8)), &[1, 1])],
    );
    assert_optimal(&range, 3.0);
    let range_top = model(
        ObjSense::Maximize,
        &[(NONNEG, 1), (NONNEG, 2)],
        &[((Some(3), Some(8)), &[1, 1])],
    );
    assert_optimal(&range_top, 16.0);

    let free = model(
        ObjSense::Minimize,
        &[(FREE, 1), (FREE, 1)],
        &[
            ((Some(-5), None), &[1, 0]),
            ((Some(-7), None), &[1, 2]),
            ((None, Some(100)), &[1, 1]),
        ],
    );
    assert_optimal(&free, -6.0);

    let mirrored = model(
        ObjSense::Maximize,
        &[((None, Some(-3)), 2), ((None, Some(9)), 1)],
        &[((None, Some(2)), &[1, 1])],
    );
    assert_optimal(&mirrored, -1.0);
}

#[test]
fn zero_upper_bound_is_not_treated_as_missing() {
    let capped = model(
        ObjSense::Maximize,
        &[((Some(-4), Some(0)), 5), ((Some(0), Some(3)), 1)],
        &[((None, Some(100)), &[1, 1])],
    );
    assert_optimal(&capped, 3.0);
    let upper_only = model(
        ObjSense::Maximize,
        &[((None, Some(0)), 5), (NONNEG, 1)],
        &[((None, Some(0)), &[1, 1])],
    );
    assert_optimal(&upper_only, 0.0);
}

#[test]
fn boxed_fixed_and_rowless_models() {
    let boxed = model(
        ObjSense::Minimize,
        &[((Some(-2), Some(5)), -3), ((Some(1), Some(4)), 2)],
        &[],
    );
    assert_optimal(&boxed, -13.0);

    let fixed = model(
        ObjSense::Minimize,
        &[((Some(3), Some(3)), 7), ((Some(2), Some(2)), 1)],
        &[((Some(0), Some(5)), &[1, 1])],
    );
    assert_optimal(&fixed, 23.0);

    let partly_fixed = model(
        ObjSense::Minimize,
        &[((Some(3), Some(3)), 0), (NONNEG, 1)],
        &[((Some(10), None), &[2, 1]), (FREE, &[1, 1])],
    );
    assert_optimal(&partly_fixed, 4.0);
}

#[test]
fn rank_deficient_rows_converge() {
    let lp = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 2), (NONNEG, 3)],
        &[
            ((Some(6), Some(6)), &[1, 1, 1]),
            ((Some(12), Some(12)), &[2, 2, 2]),
            ((Some(2), Some(2)), &[0, 1, -1]),
            ((Some(8), Some(8)), &[1, 2, 0]),
        ],
    );
    assert_optimal(&lp, 8.0);
}

#[test]
fn badly_scaled_model_converges() {
    let lp = model(
        ObjSense::Minimize,
        &[(NONNEG, 1_000_000), (NONNEG, 3)],
        &[
            ((Some(2_000_000), None), &[1_000_000, 1]),
            ((None, Some(500_000)), &[0, 1]),
        ],
    );
    // Cost per unit of the first row is 1 for x0 and 3 for x1.
    assert_optimal(&lp, 2_000_000.0);
}

#[test]
fn infeasible_and_unbounded_models_are_classified() {
    let conflict = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[((None, Some(1)), &[1, 1]), ((Some(3), None), &[1, 1])],
    );
    assert!(matches!(solve(&conflict), BarrierOutcome::PrimalInfeasible));

    let constant = model(
        ObjSense::Minimize,
        &[((Some(1), Some(1)), 1)],
        &[((Some(2), None), &[1])],
    );
    assert!(matches!(solve(&constant), BarrierOutcome::PrimalInfeasible));

    let zero_cost = model(
        ObjSense::Minimize,
        &[((Some(0), Some(2)), 0)],
        &[((Some(5), None), &[1])],
    );
    assert!(matches!(
        solve(&zero_cost),
        BarrierOutcome::PrimalInfeasible
    ));

    let unbounded = model(
        ObjSense::Maximize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[((None, Some(1)), &[1, -1])],
    );
    assert!(matches!(solve(&unbounded), BarrierOutcome::DualInfeasible));

    let rowless = model(ObjSense::Minimize, &[(FREE, 1)], &[]);
    assert!(matches!(solve(&rowless), BarrierOutcome::DualInfeasible));
}

#[test]
fn contradictory_equalities_on_one_free_column_are_infeasible() {
    for first in [-3_i64, -2, 1, 3] {
        for second in [-3_i64, -1, 2, 3] {
            for cost in [0, 1] {
                let lp = model(
                    ObjSense::Minimize,
                    &[(FREE, cost)],
                    &[
                        ((Some(-5), Some(-5)), &[first]),
                        ((Some(3), Some(3)), &[second]),
                    ],
                );
                let is_consistent = -5 * second == 3 * first;
                let outcome = solve(&lp);
                assert_eq!(
                    matches!(outcome, BarrierOutcome::PrimalInfeasible),
                    !is_consistent,
                    "{first} {second} {cost}: {outcome:?}"
                );
            }
        }
    }
}

#[test]
fn cooperative_stops_at_every_scale() {
    let lp = transport(6);
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(&lp);
    let scaling = Scaling::compute(&view, policy.scaling());
    let numerics = policy.numerics();

    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
    let outcome = solve_barrier(view, &scaling, numerics, &mut control).expect("barrier");
    assert!(matches!(
        outcome,
        BarrierOutcome::Stopped(StopKind::WorkLimit)
    ));

    for limit in [0, 1, 3] {
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
        let outcome = solve_barrier(view, &scaling, numerics, &mut control).expect("barrier");
        assert!(matches!(
            outcome,
            BarrierOutcome::Stopped(StopKind::IterationLimit)
        ));
        assert_eq!(control.tallies().iterations, limit);
    }
}

#[test]
fn repeated_solves_charge_identical_work() {
    let lp = transport(5);
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(&lp);
    let scaling = Scaling::compute(&view, policy.scaling());
    let numerics = policy.numerics();
    let run = || {
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve_barrier(view, &scaling, numerics, &mut control).expect("solve");
        (control.elapsed(), format!("{outcome:?}"))
    };
    let first = run();
    assert!(first.0 > Work::new(0));
    assert_eq!(first, run());
}

fn with_standard_form<R>(model: &Model, f: impl FnOnce(StandardForm<'_>) -> R) -> R {
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(&view, ScalingMode::Off);
    let numerics = policy.numerics();
    match StandardForm::convert(view, &scaling, numerics).expect("convert") {
        Conversion::Ready(form) => f(*form),
        Conversion::Infeasible => panic!("unexpected infeasible conversion"),
    }
}

/// Equality rows `x[i] + x[hub] = 1`-style arrow: natural order fills in completely.
fn arrow(size: usize) -> Model {
    let mut builder = Model::builder();
    let rows: Vec<LpRow> = (0..size)
        .map(|_| builder.add_row(span((Some(1), Some(1)))).expect("row"))
        .collect();
    let (&hub, spokes) = rows.split_first().expect("rows");
    builder
        .add_col_with_entries(span(NONNEG), 1, &[(hub, 1)])
        .expect("hub");
    for &row in spokes {
        builder
            .add_col_with_entries(span(NONNEG), 1, &[(hub, 1), (row, 2)])
            .expect("spoke");
    }
    builder.build().expect("model")
}

/// Rows of a `side x side` grid coupled by one column per grid edge.
fn grid(side: usize) -> Model {
    let mut builder = Model::builder();
    let rows: Vec<LpRow> = (0..side * side)
        .map(|_| builder.add_row(span((Some(1), Some(1)))).expect("row"))
        .collect();
    for (at, &row) in rows.iter().enumerate() {
        builder
            .add_col_with_entries(span(NONNEG), 1, &[(row, 1)])
            .expect("node");
        for next in [(at % side + 1 < side).then_some(at + 1), Some(at + side)] {
            if let Some(&other) = next.and_then(|next| rows.get(next)) {
                builder
                    .add_col_with_entries(span(NONNEG), 1, &[(row, 1), (other, -1)])
                    .expect("edge");
            }
        }
    }
    builder.build().expect("model")
}

fn min_degree(form: &StandardForm<'_>) -> Elimination {
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    Elimination::minimum_degree(form.matrix(), &mut control)
        .expect("order")
        .continue_value()
        .expect("unlimited")
}

fn analyzed(form: &StandardForm<'_>, order: Elimination) -> NormalFactor {
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    NormalFactor::analyze(form, order, &mut control)
        .expect("analyze")
        .continue_value()
        .expect("unlimited")
}

fn factor_residual(
    form: &StandardForm<'_>,
    order: Elimination,
    weights: &IndexVec<StdCol, f64>,
) -> f64 {
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let mut factor = analyzed(form, order);
    assert!(
        factor
            .factorize(form, weights, 1e-15, &mut control)
            .expect("factorize")
            .is_none()
    );
    let x = factor
        .solve(form, weights, form.rhs(), &mut control)
        .expect("solve");
    // Measure against the unshifted matrix `A D A^T`.
    let mut image = form.mul_transpose(&x).expect("transpose");
    for (col, slot) in image.iter_mut() {
        *slot *= *weights.get_checked(col).expect("weight");
    }
    let mut rest = form.mul(&image).expect("mul");
    assert!(rest.axpy(-1.0, form.rhs()).is_ok());
    rest.norm_inf() / (1.0 + form.rhs().norm_inf())
}

#[test]
fn minimum_degree_reduces_fill_and_solves_accurately() {
    for lp in [arrow(40), grid(9)] {
        with_standard_form(&lp, |form| {
            let natural = Elimination::natural(form.row_count()).expect("natural");
            let ordered = min_degree(&form);
            for (step, &row) in ordered.steps().iter() {
                assert_eq!(ordered.ranks().get(row), Some(&step));
            }
            let mut seen: Vec<StdRow> = ordered.steps().as_slice().to_vec();
            seen.sort();
            assert_eq!(seen, natural.steps().as_slice());

            let natural_fill = analyzed(&form, natural.clone()).fill();
            let ordered_fill = analyzed(&form, ordered.clone()).fill();
            assert!(
                ordered_fill < natural_fill,
                "{ordered_fill} vs {natural_fill}"
            );

            let weights: IndexVec<StdCol, f64> = IndexVec::try_from_iter(
                [0.1, 1.0, 40.0].into_iter().cycle().take(form.col_count()),
            )
            .expect("weights");
            assert!(factor_residual(&form, natural, &weights) < 1e-10);
            assert!(factor_residual(&form, ordered, &weights) < 1e-10);
        });
    }
    with_standard_form(&arrow(40), |arrow_form| {
        let order = min_degree(&arrow_form);
        let fill = analyzed(&arrow_form, order).fill();
        assert_eq!(fill, 39);
    });
}

#[test]
fn factorization_handles_long_elimination_chains() {
    let size = 20_000;
    let mut builder = Model::builder();
    let rows: Vec<LpRow> = (0..size)
        .map(|_| builder.add_row(span((Some(1), Some(1)))).expect("row"))
        .collect();
    for (&left, &right) in rows.iter().zip(rows.iter().skip(1)) {
        builder
            .add_col_with_entries(span(NONNEG), 1, &[(left, 1), (right, 1)])
            .expect("link");
    }
    let &first = rows.first().expect("rows");
    builder
        .add_col_with_entries(span(NONNEG), 1, &[(first, 1)])
        .expect("anchor");
    let model = builder.build().expect("model");
    with_standard_form(&model, |form| {
        let weights = IndexVec::constant(form.col_count(), 1.0);
        let natural = Elimination::natural(size).expect("natural");
        // The elimination tree is a path of depth `size`; a recursive walk would overflow.
        assert!(factor_residual(&form, natural, &weights) < 1e-6);
    });
}

#[test]
fn mismatched_lengths_are_reported() {
    with_standard_form(&arrow(5), |form| {
        let short: IndexVec<StdCol, f64> = IndexVec::constant(form.col_count() - 1, 1.0);
        let long: IndexVec<StdRow, f64> = IndexVec::constant(form.row_count() + 1, 1.0);
        assert_eq!(form.mul(&short).err(), Some(Error::DimensionMismatch));
        assert_eq!(
            form.mul_transpose(&long).err(),
            Some(Error::DimensionMismatch)
        );
        assert!(long.dot(form.rhs()).is_none());
        assert!(long.clone().axpy(1.0, form.rhs()).is_err());
        assert!(long.get_checked(StdRow::new(99)).is_err());
    });
}

#[test]
fn larger_degenerate_transport_converges() {
    let lp = transport(12);
    let outcome = solve(&lp);
    let BarrierOutcome::Optimal(point) = outcome else {
        panic!("expected optimal, got {outcome:?}");
    };
    let accuracy = point
        .accuracy(WorkingView::from_model(&lp))
        .expect("accuracy");
    assert!(accuracy.primal <= 1e-7 && accuracy.dual <= 1e-7);
    // All rows are equalities with right-hand side one, so the dual objective is `sum y`.
    let dual_obj: f64 = point.dual.as_slice().iter().sum();
    assert!((objective(&lp, &point.primal) - dual_obj).abs() < 1e-5);
}

#[test]
fn peak_keeps_nan_of_either_sign() {
    for nan in [f64::NAN, -f64::NAN] {
        let mut peak = Peak::ZERO;
        peak.raise(1.0);
        peak.raise(nan);
        peak.raise(f64::INFINITY);
        assert!(peak.get().is_nan());
    }
}

#[test]
fn accuracy_exposes_non_finite_points() {
    // Sign checks skip boxed columns, and no row sees the free column at the end.
    let lp = model(
        ObjSense::Minimize,
        &[((Some(0), Some(4)), 1), (FREE, 0), (NONNEG, 1), (FREE, 0)],
        &[((Some(2), Some(2)), &[1, 1, 1, 0]), (FREE, &[1, 0, 1, 0])],
    );
    let good = BarrierPoint {
        primal: IndexVec::try_from_iter([0.0, 2.0, 0.0, 0.0]).expect("primal"),
        dual: IndexVec::try_from_iter([0.0, 0.0]).expect("dual"),
        reduced_costs: IndexVec::try_from_iter([1.0, 0.0, 1.0, 0.0]).expect("reduced_costs"),
    };
    let accuracy = good
        .accuracy(WorkingView::from_model(&lp))
        .expect("accuracy");
    assert!(accuracy.primal <= 0.0 && accuracy.dual <= 0.0);
    for bad in [f64::NAN, -f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for var in (0..4).map(LpCol::new) {
            let mut point = good.clone();
            *point.primal.get_checked_mut(var).expect("var") = bad;
            let accuracy = point
                .accuracy(WorkingView::from_model(&lp))
                .expect("accuracy");
            assert!(!accuracy.primal.is_finite(), "{var:?} {bad}: {accuracy:?}");

            let mut point = good.clone();
            *point.reduced_costs.get_checked_mut(var).expect("var") = bad;
            let accuracy = point
                .accuracy(WorkingView::from_model(&lp))
                .expect("accuracy");
            assert!(!accuracy.dual.is_finite(), "{var:?} {bad}: {accuracy:?}");
        }
        for row in (0..2).map(LpRow::new) {
            let mut point = good.clone();
            *point.dual.get_checked_mut(row).expect("row") = bad;
            let accuracy = point
                .accuracy(WorkingView::from_model(&lp))
                .expect("accuracy");
            assert!(!accuracy.dual.is_finite(), "{row:?} {bad}: {accuracy:?}");
        }
    }
}

#[test]
fn factorization_rejects_unusable_pivots() {
    // A single row, so no later pivot can catch what this one lets through.
    with_standard_form(&arrow(1), |form| {
        // The tiny weight gives a positive pivot whose reciprocal overflows.
        for weight in [0.0, 1e-320, f64::NAN, -f64::NAN, f64::INFINITY] {
            let mut factor = analyzed(&form, min_degree(&form));
            let mut clock = unlimited_clock();
            let mut control = RunControl::new(&mut clock);
            let weights = IndexVec::constant(form.col_count(), weight);
            let result = factor.factorize(&form, &weights, 1e-15, &mut control);
            assert!(
                matches!(result, Err(Error::NumericalFailure { .. })),
                "{weight}: {result:?}"
            );
        }
    });
}

#[test]
fn ordering_and_analysis_poll_for_stops() {
    with_standard_form(&grid(9), |form| {
        let order = min_degree(&form);
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
        let ordered = Elimination::minimum_degree(form.matrix(), &mut control).expect("order");
        assert_eq!(ordered.break_value(), Some(StopKind::WorkLimit));

        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
        let analysis = NormalFactor::analyze(&form, order, &mut control).expect("analyze");
        assert_eq!(analysis.break_value(), Some(StopKind::WorkLimit));
    });
}

#[test]
fn constant_rows_use_the_policy_tolerance() {
    // The fixed column misses the row bound by a relative 1e-4.
    let lp = model(
        ObjSense::Minimize,
        &[((Some(10_000), Some(10_000)), 1)],
        &[((Some(10_001), None), &[1])],
    );
    let view = WorkingView::from_model(&lp);
    let scaling = Scaling::compute(&view, ScalingMode::Off);
    let check_tol = |tol: f64| {
        let tol = FiniteF64::new(tol).expect("finite");
        let policy = SimplexPolicy::builder()
            .primal_tol(tol)
            .build()
            .expect("policy");
        let numerics = policy.numerics();
        matches!(
            StandardForm::convert(view, &scaling, numerics).expect("convert"),
            Conversion::Infeasible
        )
    };
    assert!(check_tol(1e-6));
    assert!(!check_tol(1e-3));
}

proptest! {
    #[test]
    fn random_feasible_models_reach_a_small_gap(lp in feasible_model()) {
        let outcome = solve(&lp);
        let BarrierOutcome::Optimal(point) = outcome else {
            return Err(TestCaseError::fail(format!("expected optimal, got {outcome:?}")));
        };
        let accuracy = point.accuracy(WorkingView::from_model(&lp)).expect("accuracy");
        prop_assert!(accuracy.primal <= 1e-7 && accuracy.dual <= 1e-7);
        let sign = f64::from(lp.sense().sign());
        let primal_obj = sign * objective(&lp, &point.primal);
        let gap = (primal_obj - dual_bound(&lp, &point.dual, &point.reduced_costs)).abs();
        prop_assert!(gap <= 1e-5 * (1.0 + primal_obj.abs()), "gap {}", gap);
    }
}
