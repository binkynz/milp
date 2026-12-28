use milp_core::clock::{StopCap, Work};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;
use proptest::prelude::*;

use super::{Pusher, crossover};
use crate::counter::{RunControl, StopKind};
use crate::engine::barrier::fixtures::{
    FREE, NONNEG, any_model, dual_bound, feasible_model, model, objective, objective_scale,
    sparse_model, transport, unlimited_clock,
};
use crate::engine::barrier::{BarrierOutcome, BarrierPoint, solve_barrier};
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::kernel::SolveEnv;
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, Iterate, ScaledCosts, SimplexWorkspace, Status, logical_col, structural_col,
};
use crate::error::Error;
use crate::model::Model;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{LpCol, LpRow};

const TOL: f64 = 1e-6;

struct Bundle {
    scaling: Scaling,
    lp: ScaledLp,
    costs: ScaledCosts,
    basis: Basis,
    iterate: Iterate,
    ws: SimplexWorkspace,
}

impl Bundle {
    fn new(model: &Model, policy: &SimplexPolicy) -> Bundle {
        let view = WorkingView::from_model(model);
        let scaling = Scaling::compute(&view, policy.scaling());
        let lp = ScaledLp::from_view(view, &scaling, policy.numerics()).expect("lp");
        let costs = ScaledCosts::from_model(model, &scaling).expect("costs");
        let basis = Basis::new_logical(view, policy.numerics()).expect("basis");
        let iterate = Iterate::initialize(view, &scaling, basis.partition(), &costs).expect("it");
        let ws = SimplexWorkspace::for_model(model).expect("ws");
        Bundle {
            scaling,
            lp,
            costs,
            basis,
            iterate,
            ws,
        }
    }
}

fn interior_point(model: &Model) -> BarrierPoint {
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_barrier(view, &scaling, policy.numerics(), &mut control).expect("barrier");
    match outcome {
        BarrierOutcome::Optimal(point) => point,
        other @ (BarrierOutcome::PrimalInfeasible
        | BarrierOutcome::DualInfeasible
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::NumericalLimit) => panic!("expected optimal barrier, got {other:?}"),
    }
}

fn flat_point(model: &Model, value: f64) -> BarrierPoint {
    let reduced_costs = IndexVec::try_from_iter(
        model
            .bounds()
            .keys()
            .map(|col| i64_to_f64(model.min_obj_coeff(col).expect("cost"))),
    )
    .expect("reduced_costs");
    BarrierPoint {
        primal: IndexVec::constant(model.var_count(), value),
        dual: IndexVec::constant(model.row_count(), 0.0),
        reduced_costs,
    }
}

fn run(model: &Model, point: &BarrierPoint) -> (PhaseOutcome, Bundle) {
    let policy = SimplexPolicy::default();
    let mut b = Bundle::new(model, &policy);
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    let mut state = EngineState {
        basis: std::mem::replace(
            &mut b.basis,
            Basis::new_logical(WorkingView::from_model(model), policy.numerics()).expect("b"),
        ),
        iterate: std::mem::replace(
            &mut b.iterate,
            Iterate {
                primal: IndexVec::new(),
                dual: IndexVec::new(),
                reduced_costs: IndexVec::new(),
            },
        ),
    };
    let env = SolveEnv::new(
        WorkingView::from_model(model),
        &b.scaling,
        &b.lp,
        policy.numerics(),
        policy.pricing(),
        &b.costs,
    );
    let outcome = crossover(env, point, &mut state, &mut b.ws, &mut control).expect("crossover");
    b.basis = state.basis;
    b.iterate = state.iterate;
    b.basis.partition().verify().expect("partition");
    (outcome, b)
}

fn unscaled_primal(model: &Model, b: &Bundle) -> IndexVec<LpCol, f64> {
    IndexVec::try_from_iter(model.bounds().keys().map(|col| {
        let value = *b.iterate.primal.get(structural_col(col)).expect("x");
        b.scaling.unscale_primal(col, value).expect("unscale")
    }))
    .expect("primal")
}

fn check_optimal(model: &Model, b: &Bundle) -> Result<f64, String> {
    let view = WorkingView::from_model(model);
    if b.iterate.max_primal_residual(model, &b.scaling) > TOL {
        return Err("primal residual too large".to_owned());
    }
    for (col, &status) in b.basis.partition().col_status().iter() {
        let value = *b.iterate.primal.get(col).expect("value");
        let cost = *b.iterate.reduced_costs.get(col).expect("cost");
        let (lower, upper) = view.scaled_col_bounds(col, &b.scaling).expect("bounds");
        if lower.is_some_and(|bound| value < bound - TOL)
            || upper.is_some_and(|bound| value > bound + TOL)
        {
            return Err(format!("{col:?} = {value} outside bounds"));
        }
        if status.dual_violation(cost, TOL) > 0.0 {
            return Err(format!("{col:?} has reduced cost {cost} at {status:?}"));
        }
    }
    let primal = unscaled_primal(model, b);
    let dual: IndexVec<LpRow, f64> = IndexVec::try_from_iter(
        b.iterate
            .dual
            .iter()
            .map(|(row, &value)| b.scaling.unscale_dual(row, value).expect("unscale")),
    )
    .expect("dual");
    let reduced_costs: IndexVec<LpCol, f64> =
        IndexVec::try_from_iter(model.bounds().keys().map(|col| {
            let value = *b
                .iterate
                .reduced_costs
                .get(structural_col(col))
                .expect("rc");
            milp_exact::dyadic::mul_pow2(value, -b.scaling.col_exp(col).expect("exp"))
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

fn check_farkas(model: &Model, farkas: &IndexVec<LpRow, f64>) -> Result<(), String> {
    let mut margin = 0.0;
    for (row, interval) in model.row_bounds().iter() {
        margin += min_term(*farkas.get(row).expect("row"), interval)?;
    }
    for (col, interval) in model.bounds().iter() {
        let (rows, coeffs) = model.col(col).expect("col");
        let coef: f64 = rows
            .iter()
            .zip(coeffs)
            .map(|(&row, &coeff)| -i64_to_f64(coeff) * *farkas.get(row).expect("row"))
            .sum();
        margin += min_term(coef, interval)?;
    }
    if margin > TOL {
        Ok(())
    } else {
        Err(format!("margin {margin}"))
    }
}

fn check_ray(model: &Model, ray: &IndexVec<LpCol, f64>) -> Result<(), String> {
    let escapes = |value: f64, interval: &Interval<i64>| {
        (interval.lower().is_finite() && value < -TOL)
            || (interval.upper().is_finite() && value > TOL)
    };
    for (col, interval) in model.bounds().iter() {
        if escapes(*ray.get(col).expect("ray"), interval) {
            return Err(format!("{col:?} leaves its bounds"));
        }
    }
    for (row, interval) in model.row_bounds().iter() {
        let (cols, coeffs) = model.row(row).expect("row");
        let rate: f64 = cols
            .iter()
            .zip(coeffs)
            .map(|(&col, &coeff)| i64_to_f64(coeff) * *ray.get(col).expect("ray"))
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

fn check_outcome(model: &Model, outcome: &PhaseOutcome, b: &Bundle) -> Result<(), String> {
    match outcome {
        PhaseOutcome::Optimal => check_optimal(model, b).map(|_| ()),
        PhaseOutcome::PrimalInfeasible { farkas } => check_farkas(model, farkas),
        PhaseOutcome::DualInfeasible { ray } => check_ray(model, ray),
        PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => Err(format!("{outcome:?}")),
    }
}

fn assert_crosses_to(model: &Model, expected: f64) -> Bundle {
    let (outcome, b) = run(model, &interior_point(model));
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let value = check_optimal(model, &b).expect("optimal basis");
    assert!((value - expected).abs() <= TOL, "{value} vs {expected}");
    b
}

#[test]
fn vertex_degenerate_bounded_and_rank_deficient_models() {
    let lp = model(
        ObjSense::Maximize,
        &[(NONNEG, 3), (NONNEG, 5)],
        &[
            ((None, Some(4)), &[1, 0]),
            ((None, Some(12)), &[0, 2]),
            ((None, Some(18)), &[3, 2]),
        ],
    );
    let b = assert_crosses_to(&lp, 36.0);
    let primal = unscaled_primal(&lp, &b);
    assert!((primal.get(LpCol::new(0)).expect("x0") - 2.0).abs() < 1e-12);
    assert!((primal.get(LpCol::new(1)).expect("x1") - 6.0).abs() < 1e-12);

    let deg = model(
        ObjSense::Maximize,
        &[((Some(0), Some(3)), 1), ((Some(0), Some(3)), 1)],
        &[
            ((None, Some(4)), &[1, 1]),
            ((None, Some(8)), &[2, 2]),
            ((None, Some(100)), &[1, -1]),
        ],
    );
    let _ = assert_crosses_to(&deg, 4.0);

    let boxed = model(
        ObjSense::Minimize,
        &[((Some(-2), Some(5)), -3), ((Some(1), Some(4)), 2)],
        &[],
    );
    let _ = assert_crosses_to(&boxed, -13.0);

    let rank_def = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 2), (NONNEG, 3)],
        &[
            ((Some(6), Some(6)), &[1, 1, 1]),
            ((Some(12), Some(12)), &[2, 2, 2]),
            ((Some(2), Some(2)), &[0, 1, -1]),
            ((Some(8), Some(8)), &[1, 2, 0]),
        ],
    );
    let _ = assert_crosses_to(&rank_def, 8.0);
}

#[test]
fn transport_crosses_and_terminal_rays_are_unscaled() {
    let lp = transport(10);
    let point = interior_point(&lp);
    let (outcome, b) = run(&lp, &point);
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let value = check_optimal(&lp, &b).expect("optimal");
    assert!((value - objective(&lp, &point.primal)).abs() < 1e-5);

    let infeasible = model(
        ObjSense::Minimize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[
            ((None, Some(1)), &[100, 1]),
            ((Some(3), None), &[1000, 1]),
            ((Some(20), None), &[1, 1]),
        ],
    );
    let (outcome, b) = run(&infeasible, &flat_point(&infeasible, 0.5));
    assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
    check_outcome(&infeasible, &outcome, &b).expect("farkas");

    let unbounded = model(
        ObjSense::Maximize,
        &[(NONNEG, 1), (NONNEG, 1)],
        &[((None, Some(1)), &[64, -1])],
    );
    let (outcome, b) = run(&unbounded, &flat_point(&unbounded, 0.5));
    assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
    check_outcome(&unbounded, &outcome, &b).expect("ray");
}

#[test]
fn cooperative_stops_and_malformed_points() {
    let lp = transport(6);
    let point = interior_point(&lp);
    let policy = SimplexPolicy::default();
    for limit in 0..4 {
        let mut b = Bundle::new(&lp, &policy);
        let mut state = EngineState {
            basis: b.basis,
            iterate: b.iterate,
        };
        let env = SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        );
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
        let outcome =
            crossover(env, &point, &mut state, &mut b.ws, &mut control).expect("crossover");
        assert!(matches!(
            outcome,
            PhaseOutcome::Stopped(StopKind::IterationLimit)
        ));
        state.basis.partition().verify().expect("partition");
    }

    let mut b = Bundle::new(&lp, &policy);
    let mut state = EngineState {
        basis: b.basis,
        iterate: b.iterate,
    };
    let env = SolveEnv::new(
        WorkingView::from_model(&lp),
        &b.scaling,
        &b.lp,
        policy.numerics(),
        policy.pricing(),
        &b.costs,
    );
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
    let outcome = crossover(env, &point, &mut state, &mut b.ws, &mut control).expect("crossover");
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::WorkLimit)
    ));

    let mut bad = flat_point(&lp, 0.0);
    bad.primal = IndexVec::constant(lp.var_count() + 1, 0.0);
    let mut b = Bundle::new(&lp, &policy);
    let mut state = EngineState {
        basis: b.basis,
        iterate: b.iterate,
    };
    let env = SolveEnv::new(
        WorkingView::from_model(&lp),
        &b.scaling,
        &b.lp,
        policy.numerics(),
        policy.pricing(),
        &b.costs,
    );
    assert_eq!(
        crossover(
            env,
            &bad,
            &mut state,
            &mut b.ws,
            &mut RunControl::new(&mut unlimited_clock()),
        )
        .err(),
        Some(Error::DimensionMismatch)
    );
}

#[test]
fn pinned_basic_and_wrong_signed_dual_blocker_checks() {
    let lp = model(
        ObjSense::Minimize,
        &[((Some(0), Some(1)), 0), ((Some(-1), Some(1)), 0)],
        &[((Some(0), Some(100)), &[1, 1])],
    );
    let point = BarrierPoint {
        primal: IndexVec::try_from_iter([0.9, -0.8995]).expect("primal"),
        dual: IndexVec::try_from_iter([1.0]).expect("dual"),
        reduced_costs: IndexVec::try_from_iter([0.0, 0.0]).expect("rc"),
    };
    let unscaled = SimplexPolicy::default().with_scaling(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &unscaled);
    let mut clock = unlimited_clock();
    let mut control = RunControl::new(&mut clock);
    {
        let mut engine = Pusher {
            view: WorkingView::from_model(&lp),
            scaling: &b.scaling,
            lp: &b.lp,
            numerics: unscaled.numerics(),
            basis: &mut b.basis,
            iterate: &mut b.iterate,
            ws: &mut b.ws,
        };
        engine.load_point(&point, &mut control).expect("load");
        let col = structural_col(LpCol::new(0));
        let logical = logical_col(lp.var_count(), LpRow::new(0)).expect("logical");
        assert_eq!(engine.status(col), Ok(Status::SuperBasic));
        engine.load_image(col, &mut control).expect("image");
        let blocker = engine
            .find_face_blocker(1.0)
            .expect("ratio")
            .expect("blocker");
        assert!(blocker.step.abs() <= 0.0);
        assert_eq!(blocker.status, Status::AtLower);
        engine.push_primal_col(col, &mut control).expect("push");
        assert_eq!(engine.status(logical), Ok(Status::AtLower));
    }

    let dual_lp = model(
        ObjSense::Minimize,
        &[(NONNEG, 1)],
        &[((Some(0), None), &[1])],
    );
    let mut b = Bundle::new(&dual_lp, &unscaled);
    let mut engine = Pusher {
        view: WorkingView::from_model(&dual_lp),
        scaling: &b.scaling,
        lp: &b.lp,
        numerics: unscaled.numerics(),
        basis: &mut b.basis,
        iterate: &mut b.iterate,
        ws: &mut b.ws,
    };
    engine
        .load_point(&flat_point(&dual_lp, 0.0), &mut control)
        .expect("load");
    let col = structural_col(LpCol::new(0));
    for (cost, expected) in [(-0.5, 0.0), (0.5, 0.5)] {
        *engine.iterate.reduced_costs.get_mut(col).expect("rc") = cost;
        let blocker = engine
            .find_dual_blocker(&[(col, 1.0)], 1.0)
            .expect("ratio")
            .expect("blocker");
        assert!((blocker.ratio - expected).abs() <= 0.0, "{blocker:?}");
    }

    let _ = FREE;
}

proptest! {
    #[test]
    fn feasible_models_cross_to_an_optimal_basis(lp in feasible_model()) {
        let point = interior_point(&lp);
        let (outcome, b) = run(&lp, &point);
        prop_assert!(matches!(outcome, PhaseOutcome::Optimal), "{:?}", outcome);
        let value = check_optimal(&lp, &b).map_err(TestCaseError::fail)?;
        let expected = objective(&lp, &point.primal);
        let scale = objective_scale(&lp, &point.primal);
        prop_assert!((value - expected).abs() <= 1e-5 * scale);
    }

    #[test]
    fn sparse_models_cross_to_an_optimal_basis(lp in sparse_model()) {
        let point = interior_point(&lp);
        let (outcome, b) = run(&lp, &point);
        prop_assert!(matches!(outcome, PhaseOutcome::Optimal), "{:?}", outcome);
        let value = check_optimal(&lp, &b).map_err(TestCaseError::fail)?;
        let expected = objective(&lp, &point.primal);
        let scale = objective_scale(&lp, &point.primal);
        prop_assert!((value - expected).abs() <= 1e-5 * scale);
    }

    #[test]
    fn arbitrary_models_and_points_are_classified(lp in any_model(), start in -8.0_f64..8.0) {
        let (outcome, b) = run(&lp, &flat_point(&lp, start));
        check_outcome(&lp, &outcome, &b).map_err(TestCaseError::fail)?;
        let policy = SimplexPolicy::default();
        let view = WorkingView::from_model(&lp);
        let scaling = Scaling::compute(&view, policy.scaling());
        let mut clock = unlimited_clock();
        let mut control = RunControl::new(&mut clock);
        let barrier = solve_barrier(view, &scaling, policy.numerics(), &mut control)
            .expect("barrier");
        let agrees = match (&barrier, &outcome) {
            (BarrierOutcome::Optimal(_), PhaseOutcome::Optimal)
            | (BarrierOutcome::PrimalInfeasible, PhaseOutcome::PrimalInfeasible { .. })
            | (
                BarrierOutcome::DualInfeasible,
                PhaseOutcome::DualInfeasible { .. } | PhaseOutcome::PrimalInfeasible { .. },
            ) => true,
            (BarrierOutcome::PrimalInfeasible, PhaseOutcome::DualInfeasible { .. }) => {
                // Both primal and dual infeasible models admit either proof; confirm via primal Phase I.
                let mut pb = Bundle::new(&lp, &policy);
                let mut pstate = EngineState {
                    basis: pb.basis,
                    iterate: pb.iterate,
                };
                let penv = SolveEnv::new(
                    view,
                    &pb.scaling,
                    &pb.lp,
                    policy.numerics(),
                    policy.pricing(),
                    &pb.costs,
                );
                let mut pclock = unlimited_clock();
                let mut pctrl = RunControl::new(&mut pclock);
                matches!(
                    crate::engine::primal::solve_primal(penv, &mut pstate, &mut pb.ws, &mut pctrl)
                        .expect("primal"),
                    PhaseOutcome::PrimalInfeasible { .. }
                )
            }
            _ => false,
        };
        prop_assert!(agrees, "barrier {:?} vs {:?}", barrier, outcome);
        if let BarrierOutcome::Optimal(point) = &barrier {
            let (crossed, crossed_b) = run(&lp, point);
            prop_assert!(matches!(crossed, PhaseOutcome::Optimal), "{:?}", crossed);
            check_optimal(&lp, &crossed_b).map_err(TestCaseError::fail)?;
        }
    }
}
