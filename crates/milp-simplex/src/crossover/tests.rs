use milp_core::clock::{StopCap, Work};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use proptest::prelude::*;

use super::ratio::Rule;
use super::{CrossoverEngine, crossover};
use crate::barrier::fixtures::{
    FREE, NONNEG, any_model, dual_bound, feasible_model, model, objective, objective_scale,
    sparse_model, transport, unlimited_clock,
};
use crate::barrier::{BarrierOutcome, BarrierPoint, solve_barrier};
use crate::basis::SimplexCore;
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{Row, Var};
use crate::state::{Status, logical_col, structural_col};
use crate::vector::Table;

const TOL: f64 = 1e-6;

fn interior_point(model: &Model) -> BarrierPoint {
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_barrier(model, &SimplexPolicy::default(), &mut control).expect("barrier");
    match outcome {
        BarrierOutcome::Optimal(point) => point,
        other @ (BarrierOutcome::PrimalInfeasible
        | BarrierOutcome::DualInfeasible
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::NumericalLimit) => panic!("expected optimal barrier, got {other:?}"),
    }
}

/// Point with every primal at `value` and zero duals, usually far from any solution.
fn flat_point(model: &Model, value: f64) -> BarrierPoint {
    let reduced_costs = IndexVec::try_from_iter(
        model
            .bounds()
            .keys()
            .map(|var| i64_to_f64(model.min_obj_coeff(var).expect("cost"))),
    )
    .expect("reduced_costs");
    BarrierPoint {
        primal: IndexVec::constant(model.var_count(), value),
        dual: IndexVec::constant(model.row_count(), 0.0),
        reduced_costs,
    }
}

fn run(model: &Model, point: &BarrierPoint) -> (PhaseOutcome, SimplexCore) {
    let mut core = SimplexCore::new(model, SimplexPolicy::default()).expect("core");
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = crossover(model, point, &mut core, &mut control).expect("crossover");
    core.state().verify_dimensions().expect("dimensions");
    core.state().partition().verify().expect("partition");
    (outcome, core)
}

fn unscaled_primal(model: &Model, core: &SimplexCore) -> IndexVec<Var, f64> {
    IndexVec::try_from_iter(model.bounds().keys().map(|var| {
        let value = core.state().primal().at(structural_col(var)).expect("x");
        core.scaling().unscale_primal(var, value)
    }))
    .expect("primal")
}

/// Checks the basis, all residuals, and the duality gap; returns the objective value.
fn check_optimal(model: &Model, core: &SimplexCore) -> Result<f64, String> {
    let state = core.state();
    if core.max_primal_residual(model) > TOL || core.max_dual_residual(model) > TOL {
        return Err("basis residual too large".to_owned());
    }
    for (col, &status) in state.partition().col_status().iter() {
        let value = state.primal().at(col).expect("value");
        let cost = state.reduced_costs().at(col).expect("cost");
        let (lower, upper) = state
            .scaled_col_bounds(col, core.scaling())
            .expect("bounds");
        if lower.is_some_and(|bound| value < bound - TOL)
            || upper.is_some_and(|bound| value > bound + TOL)
        {
            return Err(format!("{col:?} = {value} outside bounds"));
        }
        if status.dual_violation(cost, TOL) > 0.0 {
            return Err(format!("{col:?} has reduced cost {cost} at {status:?}"));
        }
        let is_on = |bound: Option<f64>| bound.is_some_and(|bound| (value - bound).abs() <= 0.0);
        let rests = match status {
            Status::AtLower => is_on(lower),
            Status::AtUpper => is_on(upper),
            Status::Fixed => is_on(lower) && is_on(upper),
            Status::SuperBasic => lower.is_none() && upper.is_none(),
            Status::Basic { .. } => true,
        };
        if !rests {
            return Err(format!("{col:?} = {value} does not rest at {status:?}"));
        }
    }
    let primal = unscaled_primal(model, core);
    let dual: IndexVec<Row, f64> = IndexVec::try_from_iter(
        state
            .dual()
            .iter()
            .map(|(row, &value)| core.scaling().unscale_dual(row, value)),
    )
    .expect("dual");
    let reduced_costs: IndexVec<Var, f64> =
        IndexVec::try_from_iter(model.bounds().keys().map(|var| {
            let value = state.reduced_costs().at(structural_col(var)).expect("rc");
            // Reduced costs scale like objective coefficients.
            milp_exact::dyadic::mul_pow2(value, -core.scaling().col_exp(var))
        }))
        .expect("reduced_costs");
    let value = objective(model, &primal);
    let min_value = f64::from(model.sense().sign()) * value;
    let gap = (min_value - dual_bound(model, &dual, &reduced_costs)).abs();
    if gap > 10.0 * TOL * (1.0 + min_value.abs()) {
        return Err(format!("gap {gap} at objective {min_value}"));
    }
    Ok(value)
}

/// Contribution `min coef * x` over `interval`, or an error on an unbounded side.
fn min_term(coef: f64, interval: &Interval<i64>) -> Result<f64, String> {
    let side = if coef > 0.0 {
        interval.lower()
    } else {
        interval.upper()
    };
    match side {
        &Endpoint::Finite(bound) => Ok(coef * i64_to_f64(bound)),
        Endpoint::Unbounded if coef.abs() <= TOL => Ok(0.0),
        Endpoint::Unbounded => Err(format!("multiplier {coef} uses a missing bound")),
    }
}

/// Checks that `farkas` proves the bounds of `model` contradictory.
fn check_farkas(model: &Model, farkas: &IndexVec<Row, f64>) -> Result<(), String> {
    let mut margin = 0.0;
    for (row, interval) in model.row_bounds().iter() {
        margin += min_term(farkas.at(row).expect("row"), interval)?;
    }
    for (var, interval) in model.bounds().iter() {
        let (rows, coeffs) = model.col(var).expect("col");
        let coef: f64 = rows
            .iter()
            .zip(coeffs)
            .map(|(&row, &coeff)| -i64_to_f64(coeff) * farkas.at(row).expect("row"))
            .sum();
        margin += min_term(coef, interval)?;
    }
    if margin > TOL {
        Ok(())
    } else {
        Err(format!("margin {margin}"))
    }
}

/// Checks that `ray` improves forever within the recession cone of `model`.
fn check_ray(model: &Model, ray: &IndexVec<Var, f64>) -> Result<(), String> {
    let escapes = |value: f64, interval: &Interval<i64>| {
        (interval.lower().is_finite() && value < -TOL)
            || (interval.upper().is_finite() && value > TOL)
    };
    for (var, interval) in model.bounds().iter() {
        if escapes(ray.at(var).expect("ray"), interval) {
            return Err(format!("{var:?} leaves its bounds"));
        }
    }
    for (row, interval) in model.row_bounds().iter() {
        let (vars, coeffs) = model.row(row).expect("row");
        let rate: f64 = vars
            .iter()
            .zip(coeffs)
            .map(|(&var, &coeff)| i64_to_f64(coeff) * ray.at(var).expect("ray"))
            .sum();
        if escapes(rate, interval) {
            return Err(format!("{row:?} leaves its bounds"));
        }
    }
    let rate = f64::from(model.sense().sign()) * objective(model, ray);
    if rate < -TOL {
        Ok(())
    } else {
        Err(format!("objective rate {rate}"))
    }
}

/// Verifies whichever proof `outcome` carries.
fn check_outcome(model: &Model, outcome: &PhaseOutcome, core: &SimplexCore) -> Result<(), String> {
    match outcome {
        PhaseOutcome::Optimal => check_optimal(model, core).map(|_| ()),
        PhaseOutcome::PrimalInfeasible { farkas } => check_farkas(model, farkas),
        PhaseOutcome::DualInfeasible { ray } => check_ray(model, ray),
        PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => Err(format!("{outcome:?}")),
    }
}

fn assert_crosses_to(model: &Model, expected: f64) -> SimplexCore {
    let (outcome, core) = run(model, &interior_point(model));
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let value = check_optimal(model, &core).expect("optimal basis");
    assert!((value - expected).abs() <= TOL, "{value} vs {expected}");
    core
}

#[test]
fn vertex_solution_is_recovered_exactly() {
    let lp = model(
        ObjSense::Maximize,
        &[(NONNEG, 3), (NONNEG, 5)],
        &[
            ((None, Some(4)), &[1, 0]),
            ((None, Some(12)), &[0, 2]),
            ((None, Some(18)), &[3, 2]),
        ],
    );
    let core = assert_crosses_to(&lp, 36.0);
    let primal = unscaled_primal(&lp, &core);
    assert!((primal.at(Var::new(0)).expect("x0") - 2.0).abs() < 1e-12);
    assert!((primal.at(Var::new(1)).expect("x1") - 6.0).abs() < 1e-12);
}

#[test]
fn degenerate_optimal_face_reaches_a_vertex() {
    // Every point with `x + y = 4` is optimal, so the barrier point is interior.
    let lp = model(
        ObjSense::Maximize,
        &[((Some(0), Some(3)), 1), ((Some(0), Some(3)), 1)],
        &[
            ((None, Some(4)), &[1, 1]),
            ((None, Some(8)), &[2, 2]),
            ((None, Some(100)), &[1, -1]),
        ],
    );
    let point = interior_point(&lp);
    let x = point.primal.at(Var::new(0)).expect("x");
    assert!(x > 1.1 && x < 2.9, "{x}");
    let _ = assert_crosses_to(&lp, 4.0);
}

#[test]
fn bounded_free_fixed_and_rowless_models() {
    let boxed = model(
        ObjSense::Minimize,
        &[((Some(-2), Some(5)), -3), ((Some(1), Some(4)), 2)],
        &[],
    );
    let _ = assert_crosses_to(&boxed, -13.0);

    let mixed = model(
        ObjSense::Minimize,
        &[
            (FREE, 1),
            (FREE, 1),
            ((Some(2), Some(2)), 4),
            ((None, Some(0)), -1),
        ],
        &[
            ((Some(-5), None), &[1, 0, 0, 0]),
            ((Some(-7), Some(50)), &[1, 2, 0, 0]),
            ((Some(2), Some(2)), &[0, 0, 1, 0]),
        ],
    );
    let _ = assert_crosses_to(&mixed, 2.0);

    let unused_free = model(
        ObjSense::Minimize,
        &[(FREE, 0), (NONNEG, 1)],
        &[((Some(3), None), &[0, 1])],
    );
    let _ = assert_crosses_to(&unused_free, 3.0);
}

#[test]
fn rank_deficient_equalities_keep_a_valid_basis() {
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
    let _ = assert_crosses_to(&lp, 8.0);
}

#[test]
fn transport_point_needs_no_cleanup_pivots() {
    let lp = transport(10);
    let point = interior_point(&lp);
    let (outcome, core) = run(&lp, &point);
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let value = check_optimal(&lp, &core).expect("optimal basis");
    assert!((value - objective(&lp, &point.primal)).abs() < 1e-5);
    // Vertices of this polytope are permutation matrices.
    for value in unscaled_primal(&lp, &core).as_slice() {
        assert!(value.abs() < 1e-9 || (value - 1.0).abs() < 1e-9, "{value}");
    }

    // Both pushes stay on the optimal face, so the cleanup only confirms the basis.
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = CrossoverEngine::new(&lp, &mut core).expect("engine");
    engine.load_point(&point, &mut control).expect("load");
    assert_eq!(engine.push(&mut control), Ok(None));
    let pushed = *control.tallies();
    assert!(pushed.primal_pivots > 0 && pushed.dual_pivots > 0);
    let outcome = engine.clean_up(&mut control).expect("cleanup");
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    assert_eq!(control.tallies().primal_pivots, pushed.primal_pivots);
}

#[test]
fn working_bounds_come_from_the_core() {
    let lp = model(
        ObjSense::Maximize,
        &[((Some(0), Some(10)), 1)],
        &[((None, Some(20)), &[1])],
    );
    let point = interior_point(&lp);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let tightened = Interval::new(Endpoint::Finite(0), Endpoint::Finite(4)).expect("interval");
    *core
        .state_mut()
        .bounds_mut()
        .at_mut(Var::new(0))
        .expect("bounds") = tightened;
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = crossover(&lp, &point, &mut core, &mut control).expect("crossover");
    assert!(matches!(outcome, PhaseOutcome::Optimal));
    let primal = unscaled_primal(&lp, &core);
    assert!((primal.at(Var::new(0)).expect("x") - 4.0).abs() < 1e-12);
}

#[test]
fn terminal_rays_are_unscaled_proofs() {
    let infeasible = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[
            ((None, Some(1)), &[100, 1]),
            ((Some(3), None), &[1000, 1]),
            ((Some(20), None), &[1, 1]),
        ],
    );
    let (outcome, core) = run(&infeasible, &flat_point(&infeasible, 0.5));
    assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
    check_outcome(&infeasible, &outcome, &core).expect("farkas");

    let unbounded = model(
        ObjSense::Maximize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[((None, Some(1)), &[64, -1])],
    );
    let (outcome, core) = run(&unbounded, &flat_point(&unbounded, 0.5));
    assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
    check_outcome(&unbounded, &outcome, &core).expect("ray");
}

#[test]
fn cooperative_stops_leave_a_valid_partition() {
    let lp = transport(6);
    let point = interior_point(&lp);
    for limit in 0..4 {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
        let outcome = crossover(&lp, &point, &mut core, &mut control).expect("crossover");
        assert!(matches!(
            outcome,
            PhaseOutcome::Stopped(StopKind::IterationLimit)
        ));
        core.state().partition().verify().expect("partition");
    }
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
    let outcome = crossover(&lp, &point, &mut core, &mut control).expect("crossover");
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::WorkLimit)
    ));
    core.state().partition().verify().expect("partition");
}

#[test]
fn malformed_points_are_rejected() {
    let lp = transport(3);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let mut point = flat_point(&lp, 0.0);
    point.primal = IndexVec::constant(lp.var_count() + 1, 0.0);
    assert_eq!(
        crossover(&lp, &point, &mut core, &mut control).err(),
        Some(Error::DimensionMismatch)
    );
    let outcome =
        crossover(&lp, &flat_point(&lp, f64::NAN), &mut core, &mut control).expect("crossover");
    assert!(matches!(outcome, PhaseOutcome::NumericalLimit));
}

/// Loads `point` into an unscaled engine for `lp` and passes it to `check`.
fn with_loaded(
    lp: &Model,
    point: &BarrierPoint,
    check: impl FnOnce(&mut CrossoverEngine<'_>, &mut RunControl<'_>),
) {
    let policy = SimplexPolicy::default().with_scaling(ScalingMode::Off);
    let mut core = SimplexCore::new(lp, policy).expect("core");
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = CrossoverEngine::new(lp, &mut core).expect("engine");
    engine.load_point(point, &mut control).expect("load");
    check(&mut engine, &mut control);
}

#[test]
fn pinned_basic_inside_its_bound_blocks_without_a_reverse_step() {
    // The row activity 5e-4 is held at its lower bound 0 by its dual, and `x` moves it away.
    let lp = model(
        ObjSense::Minimize,
        &[((Some(0), Some(1)), 0), ((Some(-1), Some(1)), 0)],
        &[((Some(0), Some(100)), &[1, 1])],
    );
    let point = BarrierPoint {
        primal: IndexVec::try_from_iter([0.9, -0.8995]).expect("primal"),
        dual: IndexVec::try_from_iter([1.0]).expect("dual"),
        reduced_costs: IndexVec::try_from_iter([0.0, 0.0]).expect("reduced_costs"),
    };
    with_loaded(&lp, &point, |engine, control| {
        let col = structural_col(Var::new(0));
        let logical = logical_col(lp.var_count(), Row::new(0)).expect("logical");
        assert_eq!(engine.status(col), Ok(Status::SuperBasic));
        assert!(engine.value(logical).expect("activity") > 1e-4);

        engine.load_image(col, control).expect("image");
        let blocker = engine
            .find_blocker(1.0, Rule::Face)
            .expect("ratio test")
            .expect("blocker");
        assert!(blocker.step.abs() <= 0.0, "{blocker:?}");
        assert_eq!(blocker.status, Status::AtLower);

        engine.push_primal_col(col, control).expect("push");
        assert!(engine.value(col).expect("value") >= 0.9);
        assert_eq!(engine.status(logical), Ok(Status::AtLower));
        assert_eq!(control.tallies().primal_pivots, 1);
    });
    let (outcome, core) = run(&lp, &point);
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    check_optimal(&lp, &core).expect("optimal basis");
}

#[test]
fn basic_slightly_past_its_bound_blocks_at_zero() {
    let lp = model(
        ObjSense::Minimize,
        &[((Some(0), Some(10)), 0)],
        &[((None, Some(5)), &[1])],
    );
    with_loaded(&lp, &flat_point(&lp, 5.0 + 1e-10), |engine, control| {
        let col = structural_col(Var::new(0));
        engine.load_image(col, control).expect("image");
        for rule in [Rule::Face, Rule::Stable, Rule::LowestIndex] {
            let blocker = engine
                .find_blocker(1.0, rule)
                .expect("ratio test")
                .expect("blocker");
            assert!(blocker.step.abs() <= 0.0, "{rule:?}: {blocker:?}");
        }
    });
}

#[test]
fn wrong_signed_reduced_cost_blocks_the_dual_push_at_zero() {
    let lp = model(
        ObjSense::Minimize,
        &[(NONNEG, 1)],
        &[((Some(0), None), &[1])],
    );
    with_loaded(&lp, &flat_point(&lp, 0.0), |engine, _| {
        let col = structural_col(Var::new(0));
        assert_eq!(engine.status(col), Ok(Status::AtLower));
        for (cost, expected) in [(-0.5, 0.0), (0.5, 0.5)] {
            *engine.reduced.at_mut(col).expect("cost") = cost;
            let blocker = engine
                .find_dual_blocker(&[(col, 1.0)], 1.0)
                .expect("ratio test")
                .expect("blocker");
            assert!((blocker.ratio - expected).abs() <= 0.0, "{blocker:?}");
        }
    });
}

#[test]
fn surviving_bounded_superbasic_is_not_optimal() {
    let bounded = model(
        ObjSense::Minimize,
        &[((Some(0), Some(10)), 0)],
        &[((None, Some(20)), &[1])],
    );
    // Skipping the push leaves the interior variable in place with a zero reduced cost.
    with_loaded(&bounded, &flat_point(&bounded, 5.0), |engine, control| {
        let outcome = engine.clean_up(control).expect("cleanup");
        assert!(
            matches!(outcome, PhaseOutcome::NumericalLimit),
            "{outcome:?}"
        );
    });
    let free = model(
        ObjSense::Minimize,
        &[(FREE, 0)],
        &[((None, Some(20)), &[1])],
    );
    with_loaded(&free, &flat_point(&free, 5.0), |engine, control| {
        let outcome = engine.clean_up(control).expect("cleanup");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    });
}

proptest! {
    #[test]
    fn feasible_models_cross_to_an_optimal_basis(lp in feasible_model()) {
        let point = interior_point(&lp);
        let (outcome, core) = run(&lp, &point);
        prop_assert!(matches!(outcome, PhaseOutcome::Optimal), "{:?}", outcome);
        let value = check_optimal(&lp, &core).map_err(TestCaseError::fail)?;
        let expected = objective(&lp, &point.primal);
        let scale = objective_scale(&lp, &point.primal);
        prop_assert!((value - expected).abs() <= 1e-5 * scale);
    }

    #[test]
    fn sparse_models_cross_to_an_optimal_basis(lp in sparse_model()) {
        let point = interior_point(&lp);
        let (outcome, core) = run(&lp, &point);
        prop_assert!(matches!(outcome, PhaseOutcome::Optimal), "{:?}", outcome);
        let value = check_optimal(&lp, &core).map_err(TestCaseError::fail)?;
        let expected = objective(&lp, &point.primal);
        let scale = objective_scale(&lp, &point.primal);
        prop_assert!((value - expected).abs() <= 1e-5 * scale);
    }

    /// Crossover from an arbitrary point proves its own outcome, which then has to agree
    /// with the barrier classification.
    #[test]
    fn arbitrary_models_and_points_are_classified(
        lp in any_model(),
        start in -8.0_f64..8.0,
    ) {
        let (outcome, core) = run(&lp, &flat_point(&lp, start));
        check_outcome(&lp, &outcome, &core).map_err(TestCaseError::fail)?;

        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock);
        let barrier = solve_barrier(&lp, &SimplexPolicy::default(), &mut control)
            .expect("barrier");
        let agrees = match (&barrier, &outcome) {
            (BarrierOutcome::Optimal(_), PhaseOutcome::Optimal)
            | (BarrierOutcome::PrimalInfeasible, PhaseOutcome::PrimalInfeasible { .. })
            // Models that are infeasible on both sides admit either proof.
            | (
                BarrierOutcome::DualInfeasible,
                PhaseOutcome::DualInfeasible { .. } | PhaseOutcome::PrimalInfeasible { .. },
            ) => true,
            _ => false,
        };
        prop_assert!(agrees, "barrier {:?} vs {:?}", barrier, outcome);
        if let BarrierOutcome::Optimal(point) = &barrier {
            let (crossed, crossed_core) = run(&lp, point);
            prop_assert!(matches!(crossed, PhaseOutcome::Optimal), "{:?}", crossed);
            check_optimal(&lp, &crossed_core).map_err(TestCaseError::fail)?;
        }
    }
}
