use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{IndexVec, Key};
use milp_core::rng::DeterministicRng;
use milp_core::units::GeOneF64;
use milp_core::util::{f64_to_u64_saturating, i64_to_f64, u64_to_f64};
use milp_exact::value::Value;
use proptest::prelude::*;

use super::ratio::{Candidate, RatioTest};
use super::weights::DualWeights;
use super::{Engine, Step, solve_dual};
use crate::cert::{
    FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_objective,
};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::{BoundOverlay, ScaledLp, WorkingView};
use crate::engine::kernel::SolveEnv;
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, EvalEnv, Iterate, ScaledCosts, SimplexWorkspace, Status, structural_col,
};
use crate::error::{Error, Stage};
use crate::model::Model;
use crate::policy::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use crate::slot::{Col, LpCol, LpRow, Position};

const PRICING_MODES: [PricingMode; 3] = [
    PricingMode::Dantzig,
    PricingMode::SteepestEdge,
    PricingMode::Devex,
];

fn at_least(lo: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Unbounded).expect("lower")
}

fn at_most(hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Finite(hi)).expect("upper")
}

fn between(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("range")
}

fn model(
    sense: ObjSense,
    cols: &[(Interval<i64>, i64)],
    rows: &[(Interval<i64>, &[i64])],
) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let handles: Vec<LpCol> = cols
        .iter()
        .map(|&(bounds, cost)| builder.add_var(bounds, cost).expect("col"))
        .collect();
    for &(bounds, coeffs) in rows {
        let entries: Vec<(LpCol, i64)> = handles
            .iter()
            .copied()
            .zip(coeffs.iter().copied())
            .collect();
        let _ = builder.add_row_with_entries(bounds, &entries).expect("row");
    }
    builder.build().expect("model")
}

fn clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn rational(value: f64) -> Value {
    crate::solve::test_reconstruct_f64(value, 1_000_000_000, 1e-12).expect("rational")
}

struct Bundle {
    scaling: Scaling,
    lp: ScaledLp,
    costs: ScaledCosts,
    state: EngineState,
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
            state: EngineState { basis, iterate },
            ws,
        }
    }

    fn run(
        &mut self,
        model: &Model,
        policy: &SimplexPolicy,
        control: &mut RunControl<'_>,
    ) -> PhaseOutcome {
        solve_dual(
            SolveEnv::new(
                WorkingView::from_model(model),
                &self.scaling,
                &self.lp,
                policy.numerics(),
                policy.pricing(),
                &self.costs,
            ),
            &mut self.state,
            &mut self.ws,
            control,
        )
        .expect("solve_dual")
    }
}

fn exact_primal(model: &Model, b: &Bundle) -> IndexVec<LpCol, Value> {
    IndexVec::try_from_iter(model.bounds().keys().map(|col| {
        let scaled = *b.state.iterate.primal.get(structural_col(col)).expect("x");
        rational(b.scaling.unscale_primal(col, scaled).expect("unscale"))
    }))
    .expect("primal")
}

fn exact_dual(b: &Bundle) -> IndexVec<LpRow, Value> {
    IndexVec::try_from_iter(
        b.state
            .iterate
            .dual
            .iter()
            .map(|(row, &y)| rational(b.scaling.unscale_dual(row, y).expect("unscale"))),
    )
    .expect("dual")
}

fn float_objective(model: &Model, b: &Bundle) -> f64 {
    model
        .obj()
        .iter()
        .map(|(col, &cost)| {
            let x = *b.state.iterate.primal.get(structural_col(col)).expect("x");
            i64_to_f64(cost) * b.scaling.unscale_primal(col, x).expect("unscale")
        })
        .sum()
}

fn certify_optimal(model: &Model, b: &Bundle) -> Value {
    OptimalityCertificate::verify(model, exact_primal(model, b), exact_dual(b))
        .expect("optimality certificate")
        .objective()
        .as_value()
        .expect("small")
}

fn exact_ray<K: Key>(ray: &IndexVec<K, f64>) -> Vec<(K, Value)> {
    let largest = ray.norm_inf();
    assert!(largest > 0.0, "ray must be nonzero");
    ray.iter()
        .map(|(key, &v)| (key, rational(v / largest)))
        .collect()
}

fn assert_recession_ray(model: &Model, ray: &IndexVec<LpCol, f64>) {
    let cone = |bounds: &Interval<i64>| {
        let side = |end: &Endpoint<i64>| match end {
            Endpoint::Finite(_) => Endpoint::Finite(0),
            Endpoint::Unbounded => Endpoint::Unbounded,
        };
        Interval::new(side(bounds.lower()), side(bounds.upper())).expect("cone")
    };
    let mut builder = Model::builder().with_sense(model.sense());
    for (col, bounds) in model.bounds().iter() {
        let cost = model.obj_coeff(col).expect("cost");
        let _ = builder.add_var(cone(bounds), cost).expect("col");
    }
    for (row, bounds) in model.row_bounds().iter() {
        let (cols, coeffs) = model.row(row).expect("row");
        let entries: Vec<(LpCol, i64)> = cols.iter().copied().zip(coeffs.iter().copied()).collect();
        let _ = builder
            .add_row_with_entries(cone(bounds), &entries)
            .expect("row");
    }
    let recession = builder.build().expect("recession cone");
    let origin: IndexVec<LpCol, Value> =
        IndexVec::try_from_iter(model.bounds().keys().map(|_| Value::ZERO)).expect("origin");
    let _ = UnboundedRayCertificate::verify(&recession, &origin, &exact_ray(ray))
        .expect("improving recession ray");
}

fn solve_certified(model: &Model, policy: SimplexPolicy) -> (PhaseOutcome, Bundle) {
    let mut bundle = Bundle::new(model, &policy);
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = bundle.run(model, &policy, &mut control);
    certify(model, &bundle, &outcome);
    (outcome, bundle)
}

fn certify(model: &Model, b: &Bundle, outcome: &PhaseOutcome) {
    b.state
        .basis
        .partition()
        .verify()
        .expect("partition bijection");
    match outcome {
        PhaseOutcome::Optimal => {
            let _ = certify_optimal(model, b);
        }
        PhaseOutcome::PrimalInfeasible { farkas } => {
            let _ = FarkasCertificate::verify(model, &exact_ray(farkas)).expect("farkas");
        }
        PhaseOutcome::DualInfeasible { ray } => assert_recession_ray(model, ray),
        PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => {
            panic!("expected a terminal status, got {outcome:?}")
        }
    }
}

fn assert_optimal(model: &Model, objective: i64) {
    for pricing in PRICING_MODES {
        for scaling in [ScalingMode::Off, ScalingMode::Equilibrate] {
            let policy = SimplexPolicy::default()
                .with_pricing(pricing)
                .with_scaling(scaling);
            let (outcome, bundle) = solve_certified(model, policy);
            assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
            let primal = exact_primal(model, &bundle);
            assert_eq!(
                exact_objective(model, &primal).expect("objective"),
                Value::from_i64(objective)
            );
        }
    }
}

fn covering_model(size: usize) -> Model {
    let mut builder = Model::builder();
    let vars: Vec<LpCol> = (0..size)
        .map(|j| {
            let cost = i64::try_from(j * 7 % 11 + 3).expect("cost");
            builder.add_var(at_least(0), cost).expect("col")
        })
        .collect();
    for i in 0..size {
        let entries: Vec<(LpCol, i64)> = [(0, 5), (1, 2), (5, 1)]
            .iter()
            .map(|&(offset, coeff)| (*vars.get((i + offset) % size).expect("col"), coeff))
            .collect();
        let rhs = i64::try_from(i * 5 % 13 + 4).expect("rhs");
        let _ = builder
            .add_row_with_entries(at_least(rhs), &entries)
            .expect("row");
    }
    builder.build().expect("model")
}

#[test]
fn minimize_and_maximize_agree() {
    let rows: [(Interval<i64>, &[i64]); 2] = [(at_least(3), &[1, 1]), (at_least(4), &[1, 3])];
    let minimize = model(
        ObjSense::Minimize,
        &[(at_least(0), 2), (at_least(0), 4)],
        &rows,
    );
    assert_optimal(&minimize, 7);
    let maximize = model(
        ObjSense::Maximize,
        &[(at_least(0), -2), (at_least(0), -4)],
        &rows,
    );
    assert_optimal(&maximize, -7);
}

#[test]
fn equality_range_free_and_bounded_columns() {
    let mixed = model(
        ObjSense::Minimize,
        &[
            (Interval::unbounded(), 1),
            (between(0, 4), -2),
            (between(1, 6), 2),
        ],
        &[
            (Interval::point(3), &[1, 1, 1]),
            (between(-2, 1), &[0, 1, -1]),
        ],
    );
    assert_optimal(&mixed, -6);
}

#[test]
fn boxed_columns_flip_to_their_cheap_bound() {
    let boxed = model(
        ObjSense::Maximize,
        &[(between(0, 5), 3), (between(-2, 4), 2), (between(1, 3), -1)],
        &[(at_most(6), &[1, 1, 1])],
    );
    assert_optimal(&boxed, 14);
}

#[test]
fn beale_cycling_instance_terminates() {
    let beale = model(
        ObjSense::Minimize,
        &[
            (at_least(0), -75),
            (at_least(0), 15_000),
            (at_least(0), -2),
            (at_least(0), 600),
        ],
        &[
            (at_most(0), &[25, -6000, -4, 900]),
            (at_most(0), &[50, -9000, -2, 300]),
            (at_most(1), &[0, 0, 1, 0]),
        ],
    );
    assert_optimal(&beale, -5);
}

#[test]
fn large_sibling_cost_does_not_hide_dual_infeasibility() {
    let cols = [(at_least(0), -1), (at_least(0), 100_000_000)];
    let capped = model(ObjSense::Minimize, &cols, &[(at_most(10), &[1, 1])]);
    assert_optimal(&capped, -10);

    let open = model(ObjSense::Minimize, &cols, &[(at_least(10), &[1, 1])]);
    let (outcome, _) = solve_certified(&open, SimplexPolicy::default());
    let PhaseOutcome::DualInfeasible { ray } = outcome else {
        panic!("expected dual infeasible, got {outcome:?}");
    };
    let base: IndexVec<LpCol, Value> =
        IndexVec::try_from_iter([10, 0].into_iter().map(Value::from_i64)).expect("base");
    let cert = UnboundedRayCertificate::verify(&open, &base, &exact_ray(&ray)).expect("ray");
    assert!(cert.obj_rate() < Value::ZERO);
}

#[test]
fn maximize_ray_improves_in_the_original_sense() {
    let open = model(
        ObjSense::Maximize,
        &[(at_least(0), 2), (at_most(5), 1)],
        &[(at_most(4), &[1, -3]), (at_least(-7), &[1, 2])],
    );
    let (bounded, _) = solve_certified(&open, SimplexPolicy::default());
    assert!(matches!(bounded, PhaseOutcome::Optimal), "{bounded:?}");

    let open = model(
        ObjSense::Maximize,
        &[(at_least(0), 2), (at_least(0), 1)],
        &[(at_most(4), &[1, -3])],
    );
    let (outcome, _) = solve_certified(&open, SimplexPolicy::default());
    assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
}

#[test]
fn infeasible_rows_yield_farkas_multipliers() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let cost = match sense {
            ObjSense::Minimize => 1,
            ObjSense::Maximize => -1,
        };
        let conflict = model(
            sense,
            &[(at_least(0), cost), (at_least(0), cost)],
            &[(at_most(1), &[1, 1]), (at_least(3), &[1, 1])],
        );
        let (outcome, _) = solve_certified(&conflict, SimplexPolicy::default());
        assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
    }
}

#[test]
fn models_without_rows_and_empty_rows() {
    let boxed = model(
        ObjSense::Minimize,
        &[(between(-3, 4), 2), (between(-1, 9), -1), (at_least(2), 0)],
        &[],
    );
    assert_optimal(&boxed, -15);

    let open = model(
        ObjSense::Maximize,
        &[(between(0, 1), 5), (Interval::unbounded(), -1)],
        &[],
    );
    let (outcome, _) = solve_certified(&open, SimplexPolicy::default());
    assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));

    let cols = [(between(0, 3), 1)];
    let slack = model(ObjSense::Minimize, &cols, &[(between(-1, 1), &[0])]);
    assert_optimal(&slack, 0);

    for bounds in [at_least(1), at_most(-1)] {
        let impossible = model(ObjSense::Minimize, &cols, &[(bounds, &[0])]);
        let (outcome, _) = solve_certified(&impossible, SimplexPolicy::default());
        assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
    }
}

#[test]
fn work_and_iteration_limits_stop_cleanly_and_resume() {
    let covering = covering_model(20);
    let policy = SimplexPolicy::default();
    for limit in 0..4 {
        let mut bundle = Bundle::new(&covering, &policy);
        let mut clock = clock();
        let outcome = {
            let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
            let outcome = bundle.run(&covering, &policy, &mut control);
            assert_eq!(control.tallies().iterations, limit);
            outcome
        };
        assert!(matches!(
            outcome,
            PhaseOutcome::Stopped(StopKind::IterationLimit)
        ));
        bundle.state.basis.partition().verify().expect("bijection");

        let outcome = bundle.run(&covering, &policy, &mut RunControl::new(&mut clock));
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");

        let mut direct = Bundle::new(&covering, &policy);
        let _ = direct.run(&covering, &policy, &mut RunControl::new(&mut clock));
        let gap = float_objective(&covering, &bundle) - float_objective(&covering, &direct);
        assert!(gap.abs() < 1e-7, "resumed objective differs by {gap}");
    }

    let mut bundle = Bundle::new(&covering, &policy);
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
    let outcome = bundle.run(&covering, &policy, &mut control);
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::WorkLimit)
    ));
}

#[test]
fn identical_inputs_follow_identical_paths() {
    let lp = covering_model(25);
    let policy = SimplexPolicy::default();
    let run = || {
        let mut bundle = Bundle::new(&lp, &policy);
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let _ = bundle.run(&lp, &policy, &mut control);
        let primal: Vec<String> = bundle
            .state
            .iterate
            .primal
            .iter()
            .map(|(_, x)| format!("{x:e}"))
            .collect();
        (
            bundle.state.basis.partition().clone(),
            primal,
            *control.tallies(),
            control.elapsed(),
        )
    };
    assert_eq!(run(), run());
}

#[test]
fn ratio_test_harris_bland_and_non_finite_guards() {
    let make = |items: &[(f64, f64, Option<f64>)]| {
        let mut ratio = RatioTest::default();
        for (idx, &(rc_mag, oriented, width)) in items.iter().enumerate() {
            ratio.push(Candidate::new(
                Col::new(u32::try_from(idx).expect("col")),
                rc_mag,
                oriented,
                1e-7,
                width,
            ));
        }
        ratio
    };

    // Long step flips boxed columns while remaining slope stays positive.
    let mut ratio = make(&[
        (1.0, 2.0, Some(2.0)),
        (2.0, -1.0, Some(3.0)),
        (9.0, 3.0, Some(5.0)),
        (40.0, 4.0, None),
    ]);
    assert_eq!(
        ratio
            .select(false, 10.0, 1e-7)
            .expect("ok")
            .expect("cand")
            .col
            .get(),
        2
    );
    let flipped: Vec<u32> = ratio.flips().iter().map(|c| c.col.get()).collect();
    assert_eq!(flipped, [0, 1]);

    // Harris picks larger pivot among near ties; Bland picks minimum ratio.
    let mut ratio = make(&[(1e-9, 1e-3, None), (2e-9, 5.0, None), (3.0, 100.0, None)]);
    assert_eq!(
        ratio
            .select(false, 1.0, 1e-7)
            .expect("ok")
            .expect("cand")
            .col
            .get(),
        1
    );
    let mut ratio = make(&[(4.0, 2.0, None), (2.0, 1.0, Some(1.0)), (0.0, 0.1, None)]);
    assert_eq!(
        ratio
            .select(true, 1.0, 1e-7)
            .expect("ok")
            .expect("cand")
            .col
            .get(),
        2
    );
    assert!(ratio.flips().is_empty());

    // Unreachable rows report margin; non-finite entries fail cleanly.
    let mut ratio = make(&[(1.0, 1.0, Some(2.0)), (1.0, -1.0, Some(3.0))]);
    assert!(ratio.select(false, 6.0, 1e-7).expect("ok").is_none());
    assert!((ratio.margin(6.0) - 1.0).abs() < 1e-12);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut ratio = make(&[(1.0, bad, None)]);
        assert_eq!(
            ratio.select(false, 1.0, 1e-7).err(),
            Some(Error::NumericalFailure {
                stage: Stage::DualRatioTest,
            })
        );
    }

    // Boxed column inside the winning Harris bucket (with ratio <= entering.ratio()) must flip.
    let mut ratio = RatioTest::default();
    ratio.push(Candidate::new(Col::new(0), 1.0, 1.0, 1e-7, Some(1.0)));
    ratio.push(Candidate::new(
        Col::new(1),
        10.0 + 1e-7,
        10.0,
        1e-7,
        Some(1.0),
    ));
    let entering = ratio
        .select(false, 5.0, 1e-7)
        .expect("ok")
        .expect("entering");
    assert_eq!(entering.col, Col::new(1));
    assert_eq!(
        ratio.flips().iter().map(|c| c.col).collect::<Vec<_>>(),
        vec![Col::new(0)]
    );

    // Bland tie-breaking chooses the smallest column index within the ratio tie window
    // rather than sorting strictly by (ratio, col).
    let mut ratio = RatioTest::default();
    ratio.push(Candidate::new(Col::new(5), 1.0 + 1e-15, 1.0, 1e-7, None));
    ratio.push(Candidate::new(Col::new(2), 1.0 + 2e-15, 1.0, 1e-7, None));
    ratio.push(Candidate::new(Col::new(9), 1.0, 1.0, 1e-7, None));
    let entering = ratio
        .select(true, 1.0, 1e-7)
        .expect("ok")
        .expect("entering");
    assert_eq!(entering.col, Col::new(2));
    assert!(ratio.flips().is_empty());
}

#[test]
fn dual_weights_request_reset_on_drift_and_overflow() {
    let lp = covering_model(6);
    let policy = SimplexPolicy::default().with_pricing(PricingMode::SteepestEdge);
    let bundle = Bundle::new(&lp, &policy);
    let mut weights = DualWeights::new(PricingMode::SteepestEdge, 6, 12, 1e-4);
    let mut alpha = milp_core::sparse::Scattered::new(6);
    alpha.set(Position::new(0), 1.0).expect("alpha");
    let mut rho = milp_core::sparse::Scattered::new(6);
    // Non-finite or sub-floor ||rho||^2 must request reset.
    rho.set(LpRow::new(0), 0.0).expect("rho");
    let row_vals = milp_core::sparse::Scattered::new(12);
    let status = weights
        .update(
            &bundle.lp,
            bundle.state.basis.partition(),
            super::weights::DualPivot {
                leaving: Position::new(0),
                leaving_col: Col::new(6),
                alpha: &alpha,
                rho: &rho,
                row_vals: &row_vals,
            },
        )
        .expect("update");
    assert_eq!(status, crate::engine::kernel::WeightUpdate::ResetRequired);
    assert!((weights.weight(Position::new(0)) - 1.0).abs() < 1e-12);

    // Overflowing leaving pivot update must request reset instead of clamping to floor.
    rho.set(LpRow::new(0), 1.0).expect("rho");
    alpha.set(Position::new(0), 1e-200).expect("alpha");
    let status = weights
        .update(
            &bundle.lp,
            bundle.state.basis.partition(),
            super::weights::DualPivot {
                leaving: Position::new(0),
                leaving_col: Col::new(6),
                alpha: &alpha,
                rho: &rho,
                row_vals: &row_vals,
            },
        )
        .expect("update");
    assert_eq!(status, crate::engine::kernel::WeightUpdate::ResetRequired);
    assert!(weights.weight(Position::new(0)).is_finite());
    assert!((weights.weight(Position::new(0)) - 1.0).abs() < 1e-12);
}

#[test]
fn boxed_columns_that_cannot_reach_a_row_are_infeasible() {
    let short = model(
        ObjSense::Minimize,
        &[(between(0, 2), 1), (between(0, 3), -1)],
        &[(at_least(20), &[3, 4])],
    );
    let (outcome, _) = solve_certified(&short, SimplexPolicy::default());
    assert!(
        matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
        "{outcome:?}"
    );
}

#[test]
fn infinite_pivot_row_entries_are_rejected() {
    for bland in [false, true] {
        for oriented in [f64::INFINITY, f64::NEG_INFINITY] {
            let mut ratio = RatioTest::default();
            ratio.push(Candidate::new(Col::new(0), 1.0, 1.0, 1e-7, None));
            ratio.push(Candidate::new(Col::new(1), 1.0, oriented, 1e-7, None));
            assert!(matches!(
                ratio.select(bland, 1.0, 1e-7),
                Err(Error::NumericalFailure {
                    stage: Stage::DualRatioTest,
                })
            ));
        }
    }

    let lp = covering_model(7);
    let policy = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &policy);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        None,
        &mut control,
    )
    .expect("engine");
    let mut flip = super::FlipScratch {
        rhs: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
        sol: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
        infeasible_rows: milp_core::index::Worklist::new(
            u32::try_from(lp.row_count()).expect("rows"),
        ),
    };
    let mut work = super::DualWork {
        ws: &mut b.ws,
        flip: &mut flip,
    };
    let _ = engine.start(&mut work).expect("start");
    let leaving = engine
        .select_leaving(&mut work)
        .expect("finite")
        .expect("violated");
    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        work.ws.tableau.row_vals.clear();
        work.ws
            .tableau
            .row_vals
            .set(Col::new(0), value)
            .expect("column");
        assert!(matches!(
            engine.collect_candidates(leaving, &work),
            Err(Error::NumericalFailure {
                stage: Stage::DualPriceRow,
            })
        ));
    }
}

#[test]
fn disagreeing_pivots_are_rejected_on_a_fresh_factorization() {
    let lp = covering_model(7);
    let policy = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &policy);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        None,
        &mut control,
    )
    .expect("engine");
    let mut flip = super::FlipScratch {
        rhs: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
        sol: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
        infeasible_rows: milp_core::index::Worklist::new(
            u32::try_from(lp.row_count()).expect("rows"),
        ),
    };
    let mut work = super::DualWork {
        ws: &mut b.ws,
        flip: &mut flip,
    };
    let _ = engine.start(&mut work).expect("start");
    assert_eq!(engine.state.basis.eta_count(), Some(0));

    let leaving = engine
        .select_leaving(&mut work)
        .expect("finite")
        .expect("violated");
    work.ws.tableau.unit.clear();
    work.ws
        .tableau
        .unit
        .set(leaving.position, 1.0)
        .expect("position");
    engine
        .state
        .basis
        .btran_sparse_with(
            &work.ws.tableau.unit,
            &mut work.ws.tableau.rho,
            &mut work.ws.tableau.work,
            engine.env.numerics.zero_tol().get(),
            &mut work.ws.factor.dfs,
        )
        .expect("btran");
    engine.price_row(&mut work).expect("price");
    engine
        .collect_candidates(leaving, &work)
        .expect("candidates");
    let entering = engine
        .flip
        .ratio
        .select(false, leaving.excess.abs(), leaving.tol)
        .expect("finite")
        .expect("entering");
    let priced = work.ws.tableau.row_vals.get(entering.col).expect("entry");
    assert!(
        engine
            .solve_entering(leaving, entering, &mut work)
            .expect("solve")
            .is_some()
    );

    for wrong in [
        -priced,
        4.5 * priced,
        priced / 4.5,
        priced * (1.0 + 1e-6),
        priced.signum() * f64::INFINITY,
        f64::NAN,
    ] {
        work.ws
            .tableau
            .row_vals
            .set(entering.col, wrong)
            .expect("column");
        assert!(
            engine
                .solve_entering(leaving, entering, &mut work)
                .expect("solve")
                .is_none(),
            "accepted {wrong} against {priced}"
        );
    }
}

#[test]
fn refresh_drops_shifts_when_the_basis_turns_singular() {
    // Column 1 is empty, so any basis holding it is singular.
    let lp = model(
        ObjSense::Minimize,
        &[(at_least(0), 1), (at_least(0), 1)],
        &[(at_least(2), &[1, 0])],
    );
    let policy = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &policy);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let outcome = {
        let mut engine = Engine::new(
            SolveEnv::new(
                WorkingView::from_model(&lp),
                &b.scaling,
                &b.lp,
                policy.numerics(),
                policy.pricing(),
                &b.costs,
            ),
            &mut b.state,
            None,
            &mut control,
        )
        .expect("engine");
        let mut flip = super::FlipScratch {
            rhs: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
            sol: milp_core::sparse::Scattered::new(u32::try_from(lp.row_count()).expect("rows")),
            infeasible_rows: milp_core::index::Worklist::new(
                u32::try_from(lp.row_count()).expect("rows"),
            ),
        };
        let mut work = super::DualWork {
            ws: &mut b.ws,
            flip: &mut flip,
        };
        let _ = engine.start(&mut work).expect("start");
        let leaving = engine
            .select_leaving(&mut work)
            .expect("finite")
            .expect("violated");
        engine.perturb().expect("perturb");
        let mut part = engine.state.basis.partition().clone();
        part.pivot(leaving.position, Col::new(1), Status::AtLower)
            .expect("pivot");
        engine.state.basis = Basis::from_partition(part, policy.numerics());
        engine.state.basis.invalidate_factor();
        engine.refresh(&mut work).expect("refresh");
        assert!(!engine.is_dirty());

        engine.state.basis.invalidate_factor();
        assert!(engine.is_dirty());
        engine.run(&mut work).expect("solve")
    };
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let _ = certify_optimal(&lp, &b);
}

/// Dense pseudo-random model that needs many pivots and mixes every bound kind.
fn medium_model(seed: u64) -> Model {
    let mut rng = DeterministicRng::new(seed);
    let mut draw = |lo: i64, hi: i64| {
        let span = u64::try_from(hi - lo + 1).expect("span");
        lo + i64::try_from(rng.next_bounded(span)).expect("draw")
    };
    let mut builder = Model::builder();
    let cols = draw(5, 40);
    let rows = draw(5, 30);
    let bounds = |kind: i64, lo: i64, len: i64| match kind {
        0..=3 => at_least(lo),
        4 => at_most(lo),
        5..=7 => between(lo, lo + len),
        8 => Interval::point(lo),
        _ => Interval::unbounded(),
    };
    let vars: Vec<LpCol> = (0..cols)
        .map(|_| {
            let range = bounds(draw(0, 9), draw(-5, 5), draw(1, 20));
            builder.add_var(range, draw(-3, 12)).expect("var")
        })
        .collect();
    for _ in 0..rows {
        let entries: Vec<(LpCol, i64)> = vars
            .iter()
            .map(|&var| (var, if draw(0, 3) == 0 { draw(-9, 9) } else { 0 }))
            .collect();
        let range = bounds(draw(0, 9), draw(-30, 30), draw(1, 40));
        let _ = builder.add_row_with_entries(range, &entries).expect("row");
    }
    builder.build().expect("model")
}

fn assert_tables_match(left: &Iterate, right: &Iterate) {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-7 * (1.0 + a.abs());
    for (col, &x) in left.primal.iter() {
        let other = *right.primal.get(col).expect("x");
        assert!(close(x, other), "primal {col:?}: {x} vs {other}");
    }
    for (col, &rc) in left.reduced_costs.iter() {
        let other = *right.reduced_costs.get(col).expect("rc");
        assert!(close(rc, other), "reduced cost {col:?}: {rc} vs {other}");
    }
    for (row, &y) in left.dual.iter() {
        let other = *right.dual.get(row).expect("y");
        assert!(close(y, other), "dual {row:?}: {y} vs {other}");
    }
}

#[test]
fn devex_weights_track_the_reference_framework() {
    let size = 12_u32;
    let mut rng = DeterministicRng::new(7);
    let mut builder = Model::builder();
    for _ in 0..size * size {
        let cost = i64::try_from(rng.next_bounded(5)).expect("cost") + 1;
        let _ = builder.add_var(at_least(0), cost).expect("var");
    }
    for i in 0..size {
        let row: Vec<(LpCol, i64)> = (0..size).map(|j| (LpCol::new(i * size + j), 1)).collect();
        let col: Vec<(LpCol, i64)> = (0..size).map(|j| (LpCol::new(j * size + i), 1)).collect();
        for entries in [row, col] {
            let _ = builder
                .add_row_with_entries(at_least(1), &entries)
                .expect("row");
        }
    }
    let assignment = builder.build().expect("model");
    let policy = SimplexPolicy::default().with_pricing(PricingMode::Devex);
    let mut b = Bundle::new(&assignment, &policy);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&assignment),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        None,
        &mut control,
    )
    .expect("engine");
    let mut flip = super::FlipScratch {
        rhs: milp_core::sparse::Scattered::new(
            u32::try_from(assignment.row_count()).expect("rows"),
        ),
        sol: milp_core::sparse::Scattered::new(
            u32::try_from(assignment.row_count()).expect("rows"),
        ),
        infeasible_rows: milp_core::index::Worklist::new(
            u32::try_from(assignment.row_count()).expect("rows"),
        ),
    };
    let mut work = super::DualWork {
        ws: &mut b.ws,
        flip: &mut flip,
    };
    let _ = engine.start(&mut work).expect("start");
    let mut grew = false;
    for _ in 0..20 {
        if !matches!(
            engine.iterate_once(&mut work),
            Ok(super::iterate::Iteration::Pivoted)
        ) {
            break;
        }
        // Every tableau entry is 0 or +-1, so only the exact framework norm exceeds one.
        grew |= engine
            .state
            .basis
            .partition()
            .basic_cols()
            .keys()
            .any(|pos| engine.weights.weight(pos) > 1.5);
    }
    assert!(grew, "weights never left their initial value");
}

#[test]
fn dual_weights_initialize_and_repair_slots() {
    let lp = covering_model(6);
    let policy = SimplexPolicy::default().with_pricing(PricingMode::SteepestEdge);
    let bundle = Bundle::new(&lp, &policy);
    let mut weights = DualWeights::new(PricingMode::SteepestEdge, 6, 12, 1e-4);
    weights
        .reset(&bundle.lp, bundle.state.basis.partition())
        .expect("reset");
    assert!((weights.weight(Position::new(0)) - 1.0).abs() < 1e-12);
    weights
        .repair_slots(
            &bundle.lp,
            bundle.state.basis.partition(),
            &[(Position::new(0), Col::new(0), Status::AtLower)],
        )
        .expect("repair");
    assert!((weights.weight(Position::new(0)) - 1.0).abs() < 1e-12);
}

#[test]
fn start_resets_steepest_edge_weights_on_unfactored_non_logical_basis() {
    let lp = model(
        ObjSense::Minimize,
        &[(at_least(0), 1)],
        &[(at_least(4), &[2])],
    );
    let policy = SimplexPolicy::default()
        .with_pricing(PricingMode::SteepestEdge)
        .with_scaling(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &policy);
    let mut part = b.state.basis.partition().clone();
    part.pivot(Position::new(0), Col::new(0), Status::AtLower)
        .expect("pivot");
    b.state.basis = Basis::from_partition(part, policy.numerics());
    assert!(!b.state.basis.has_factor());
    assert!(!b.state.basis.partition().is_all_logical());

    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        None,
        &mut control,
    )
    .expect("engine");
    let mut flip = super::FlipScratch {
        rhs: milp_core::sparse::Scattered::new(1),
        sol: milp_core::sparse::Scattered::new(1),
        infeasible_rows: milp_core::index::Worklist::new(1),
    };
    let mut work = super::DualWork {
        ws: &mut b.ws,
        flip: &mut flip,
    };
    let _ = engine.start(&mut work).expect("start");
    // B = [2] has Cauchy-Schwarz lower bound 1/||a||^2 = 0.25, floored at 1.0 in O(nnz) init.
    let w = engine.weights.weight(Position::new(0));
    assert!((w - 1.0).abs() < 1e-12, "expected 1.0, got {w}");
}

#[test]
fn collect_candidates_uses_column_local_cancellation_check() {
    let lp = model(
        ObjSense::Minimize,
        &[(between(0, 10), 1), (between(0, 10), 1)],
        &[(at_least(1), &[0, 1]), (at_least(1), &[1, 1])],
    );
    let policy = SimplexPolicy::default().with_scaling(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &policy);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        None,
        &mut control,
    )
    .expect("engine");
    let mut flip = super::FlipScratch {
        rhs: milp_core::sparse::Scattered::new(2),
        sol: milp_core::sparse::Scattered::new(2),
        infeasible_rows: milp_core::index::Worklist::new(2),
    };
    let mut work = super::DualWork {
        ws: &mut b.ws,
        flip: &mut flip,
    };
    let _ = engine.start(&mut work).expect("start");

    let leaving = super::iterate::LeavingRow {
        position: Position::new(0),
        col: Col::new(2),
        bound: 1.0,
        excess: 1.0,
        tol: 1e-7,
    };

    // Case 1: uncancelled pivot candidate below global speck_zero = 1e-12 * 1e13 = 10.0 is kept,
    // while cancelled column 1 (sum_abs = 1e13 + 1.0, zero_tol * sum_abs ~= 10.0) is dropped.
    work.ws.tableau.rho.clear();
    work.ws.tableau.rho.set(LpRow::new(0), 1e13).expect("rho0");
    work.ws.tableau.rho.set(LpRow::new(1), 1.0).expect("rho1");
    work.ws.tableau.row_vals.clear();
    work.ws.tableau.row_vals.set(Col::new(0), 1.0).expect("rv0");
    work.ws.tableau.row_vals.set(Col::new(1), 1.0).expect("rv1");
    engine
        .collect_candidates(leaving, &work)
        .expect("candidates");
    let chosen = engine
        .flip
        .ratio
        .select(false, 1.0, 1e-7)
        .expect("select")
        .expect("candidate");
    assert_eq!(chosen.col, Col::new(0));
    assert!(engine.flip.ratio.flips().is_empty());

    // Case 2: uncancelled tiny boxed slack (1e-9 <= pivot_tol) below global speck_zero is absorbed
    // (1e-9 * 10 = 1e-8), while cancelled column 1 is ignored.
    work.ws.tableau.rho.clear();
    work.ws.tableau.rho.set(LpRow::new(0), 1e13).expect("rho0");
    work.ws.tableau.rho.set(LpRow::new(1), 1e-9).expect("rho1");
    work.ws.tableau.row_vals.clear();
    work.ws
        .tableau
        .row_vals
        .set(Col::new(0), 1e-9)
        .expect("rv0");
    work.ws
        .tableau
        .row_vals
        .set(Col::new(1), 1e-9)
        .expect("rv1");
    engine
        .collect_candidates(leaving, &work)
        .expect("candidates");
    assert!(
        engine
            .flip
            .ratio
            .select(false, 1e-7, 1e-7)
            .expect("select")
            .is_none()
    );
    let margin = engine.flip.ratio.margin(1e-7);
    assert!(
        (margin - 9e-8).abs() < 1e-15,
        "expected margin 9e-8, got {margin}"
    );
}

fn wide_model(seed: u64, largest: f64) -> Model {
    let mut rng = DeterministicRng::new(seed);
    let draw = |rng: &mut DeterministicRng| {
        let exponent = u64_to_f64(rng.next_bounded(10)) / 9.0;
        let magnitude = f64_to_u64_saturating(largest.powf(exponent));
        let value = i64::try_from(rng.next_bounded(magnitude + 1)).expect("value");
        if rng.next_bounded(3) == 0 {
            -value
        } else {
            value
        }
    };
    let mut builder = Model::builder();
    let cols = 5 + rng.next_bounded(25);
    let rows = 5 + rng.next_bounded(20);
    let mut vars = Vec::new();
    for _ in 0..cols {
        let lo = draw(&mut rng).min(0);
        let bounds = match rng.next_bounded(3) {
            0 => at_least(lo),
            1 => between(lo, lo + draw(&mut rng).abs() + 1),
            _ => between(0, 1),
        };
        let cost = draw(&mut rng).abs();
        let discount = if rng.next_bounded(9) == 0 { 50 } else { 0 };
        vars.push(builder.add_var(bounds, cost - discount).expect("col"));
    }
    for _ in 0..rows {
        let mut entries = Vec::new();
        for &col in &vars {
            if rng.next_bounded(3) == 0 {
                entries.push((col, draw(&mut rng)));
            }
        }
        let rhs = draw(&mut rng);
        let bounds = if rng.next_bounded(2) == 0 {
            at_least(rhs)
        } else {
            at_most(rhs.abs())
        };
        let _ = builder.add_row_with_entries(bounds, &entries).expect("row");
    }
    builder.build().expect("model")
}

#[test]
fn tiny_unbounded_pivots_and_large_activities_behave_safely() {
    for seed in [208, 903, 1454, 2326, 2540, 4946] {
        let lp = wide_model(seed, 1e9);
        for pricing in PRICING_MODES {
            let policy = SimplexPolicy::default().with_pricing(pricing);
            let mut bundle = Bundle::new(&lp, &policy);
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = bundle.run(&lp, &policy, &mut control);
            assert!(
                matches!(
                    outcome,
                    PhaseOutcome::Optimal | PhaseOutcome::NumericalLimit
                ),
                "seed {seed}: {outcome:?}"
            );
        }
    }

    let lp = wide_model(28, 1e6);
    for pricing in PRICING_MODES {
        let policy = SimplexPolicy::default().with_pricing(pricing);
        let mut bundle = Bundle::new(&lp, &policy);
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = bundle.run(&lp, &policy, &mut control);
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    }
}

fn arbitrary_bounds() -> impl Strategy<Value = Interval<i64>> {
    prop_oneof![
        3 => (-4_i64..=4).prop_map(at_least),
        2 => (-4_i64..=4).prop_map(at_most),
        3 => (-4_i64..=4, 0_i64..=6).prop_map(|(lo, len)| between(lo, lo + len)),
        1 => Just(Interval::unbounded()),
    ]
}

type RandomLp = (
    Vec<(Interval<i64>, i64)>,
    Vec<(Interval<i64>, Vec<i64>)>,
    bool,
);

fn arbitrary_lp() -> impl Strategy<Value = RandomLp> {
    (1_usize..=6, 0_usize..=5).prop_flat_map(|(cols, rows)| {
        let coeff = prop_oneof![2 => Just(0_i64), 3 => -5_i64..=5];
        (
            prop::collection::vec((arbitrary_bounds(), -5_i64..=5), cols),
            prop::collection::vec(
                (arbitrary_bounds(), prop::collection::vec(coeff, cols)),
                rows,
            ),
            any::<bool>(),
        )
    })
}

fn build((cols, rows, maximize): &RandomLp) -> Model {
    let sense = if *maximize {
        ObjSense::Maximize
    } else {
        ObjSense::Minimize
    };
    let rows: Vec<(Interval<i64>, &[i64])> =
        rows.iter().map(|(b, line)| (*b, line.as_slice())).collect();
    model(sense, cols, &rows)
}

proptest! {
    #[test]
    fn incremental_state_matches_full_recompute(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let policy = SimplexPolicy::default();
        let mut b = Bundle::new(&lp, &policy);
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let mut engine = Engine::new(SolveEnv::new(WorkingView::from_model(&lp), &b.scaling, &b.lp, policy.numerics(), policy.pricing(), &b.costs), &mut b.state, None, &mut control)
        .expect("engine");
        let mut flip = super::FlipScratch {
            rhs: milp_core::sparse::Scattered::new(
                u32::try_from(lp.row_count()).expect("rows"),
            ),
            sol: milp_core::sparse::Scattered::new(
                u32::try_from(lp.row_count()).expect("rows"),
            ),
            infeasible_rows: milp_core::index::Worklist::new(
                u32::try_from(lp.row_count()).expect("rows"),
            ),
        };
        let mut work = super::DualWork {
            ws: &mut b.ws,
            flip: &mut flip,
        };
        let _ = engine.start(&mut work).expect("start");
        for _ in 0..12 {
            // Shifted costs differ from what a plain recompute sees.
            if !matches!(
                engine.iterate_once(&mut work),
                Ok(super::iterate::Iteration::Pivoted)
            ) || engine.progress.is_shifted()
            {
                break;
            }
            let mut fresh_basis = engine.state.basis.clone();
            let mut fresh_iterate = engine.state.iterate.clone();
            let mut fresh_workspace = work.ws.clone();
            let env = EvalEnv::new(engine.env.view, engine.env.scaling, engine.env.lp, engine.env.numerics);
            let mut check_clock = clock();
            let mut check_ctrl = RunControl::new(&mut check_clock);
            fresh_basis
                .refactorize_scaled(engine.env.lp, engine.env.numerics, &mut check_ctrl)
                .expect("factor");
            fresh_iterate
                .recompute_duals(env, engine.env.costs, &fresh_basis, &mut fresh_workspace, &mut check_ctrl)
                .expect("duals");
            fresh_iterate
                .recompute_primal_basic(env, &fresh_basis, &mut fresh_workspace, &mut check_ctrl)
                .expect("primals");
            assert_tables_match(&engine.state.iterate, &fresh_iterate);
        }
    }

    #[test]
    fn perturbed_state_survives_refresh_and_clears(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let policy = SimplexPolicy::default();
        let mut b = Bundle::new(&lp, &policy);
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let outcome = {
            let mut engine = Engine::new(SolveEnv::new(WorkingView::from_model(&lp), &b.scaling, &b.lp, policy.numerics(), policy.pricing(), &b.costs), &mut b.state, None, &mut control)
            .expect("engine");
            let mut flip = super::FlipScratch {
                rhs: milp_core::sparse::Scattered::new(
                    u32::try_from(lp.row_count()).expect("rows"),
                ),
                sol: milp_core::sparse::Scattered::new(
                    u32::try_from(lp.row_count()).expect("rows"),
                ),
                infeasible_rows: milp_core::index::Worklist::new(
                    u32::try_from(lp.row_count()).expect("rows"),
                ),
            };
            let mut work = super::DualWork {
                ws: &mut b.ws,
                flip: &mut flip,
            };
            let _ = engine.start(&mut work).expect("start");
            engine.perturb().expect("perturb");
            for _ in 0..6 {
                if !matches!(
                    engine.iterate_once(&mut work),
                    Ok(super::iterate::Iteration::Pivoted)
                ) {
                    break;
                }
            }
            let before = engine.state.iterate.clone();
            engine.refresh(&mut work).expect("refresh");
            assert_tables_match(&before, &engine.state.iterate);
            engine.run(&mut work).expect("solve")
        };
        prop_assert!(!matches!(outcome, PhaseOutcome::NumericalLimit));
        let mut fresh_iterate = b.state.iterate.clone();
        let mut fresh_workspace = b.ws.clone();
        let env = EvalEnv::new(WorkingView::from_model(&lp), &b.scaling, &b.lp, policy.numerics());
        fresh_iterate
            .recompute_duals(env, &b.costs, &b.state.basis, &mut fresh_workspace, &mut control)
            .expect("duals");
        assert_tables_match(&b.state.iterate, &fresh_iterate);
    }

    #[test]
    fn bland_and_recovery_paths_reach_the_same_status(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let policy = SimplexPolicy::default();
        let (expected, objective) = {
            let mut b = Bundle::new(&lp, &policy);
            let mut c = clock();
            let mut control = RunControl::new(&mut c);
            let outcome = b.run(&lp, &policy, &mut control);
            (outcome, float_objective(&lp, &b))
        };
        for force_bland in [true, false] {
            let mut b = Bundle::new(&lp, &policy);
            let mut c = clock();
            let mut control = RunControl::new(&mut c);
            let outcome = {
                let mut engine = Engine::new(SolveEnv::new(WorkingView::from_model(&lp), &b.scaling, &b.lp, policy.numerics(), policy.pricing(), &b.costs), &mut b.state, None, &mut control)
                .expect("engine");
                if force_bland {
                    engine.progress.force_bland();
                }
                let mut flip = super::FlipScratch {
                    rhs: milp_core::sparse::Scattered::new(
                        u32::try_from(lp.row_count()).expect("rows"),
                    ),
                    sol: milp_core::sparse::Scattered::new(
                        u32::try_from(lp.row_count()).expect("rows"),
                    ),
                    infeasible_rows: milp_core::index::Worklist::new(
                        u32::try_from(lp.row_count()).expect("rows"),
                    ),
                };
                let mut work = super::DualWork {
                    ws: &mut b.ws,
                    flip: &mut flip,
                };
                let mut step = engine.start(&mut work).expect("start");
                let mut steps = 0_u32;
                loop {
                    if let Step::Finish(outcome) = step {
                        break engine.finish(outcome, &mut work).expect("finish");
                    }
                    prop_assert!(!matches!(step, Step::Breakdown));
                    steps += 1;
                    prop_assert!(steps < 20_000, "no termination");
                    if force_bland {
                        engine.progress.force_bland();
                    }
                    // Step 4 recovers from a dirty state, step 5 from a clean one.
                    step = if !force_bland && (steps == 4 || steps == 5) {
                        engine.recover(&mut work).expect("recover")
                    } else {
                        engine.advance(&mut work).expect("advance")
                    };
                }
            };
            prop_assert_eq!(
                std::mem::discriminant(&outcome),
                std::mem::discriminant(&expected)
            );
            if matches!(outcome, PhaseOutcome::Optimal) {
                let gap = float_objective(&lp, &b) - objective;
                prop_assert!(gap.abs() <= 1e-5 * (1.0 + objective.abs()));
            }
        }
    }

    #[test]
    fn medium_models_agree_across_pricing_rules(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let mut results = Vec::new();
        for pricing in PRICING_MODES {
            let policy = SimplexPolicy::default().with_pricing(pricing);
            let mut b = Bundle::new(&lp, &policy);
            let mut c = clock();
            let mut control = RunControl::new(&mut c);
            let outcome = b.run(&lp, &policy, &mut control);
            let objective = match outcome {
                PhaseOutcome::Optimal => float_objective(&lp, &b),
                PhaseOutcome::PrimalInfeasible { .. } => f64::INFINITY,
                PhaseOutcome::DualInfeasible { .. } => f64::NEG_INFINITY,
                PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => {
                    panic!("unexpected {outcome:?}")
                }
            };
            results.push(objective);
        }
        let first = *results.first().expect("result");
        let agree = results.iter().all(|&other| {
            first.total_cmp(&other).is_eq() || (first - other).abs() <= 1e-5 * (1.0 + first.abs())
        });
        prop_assert!(agree, "{results:?}");
    }

    #[test]
    fn warm_starts_after_bound_changes_stay_certified(
        lp in arbitrary_lp(),
        changes in prop::collection::vec((any::<prop::sample::Index>(), arbitrary_bounds()), 1..4),
    ) {
        let base = build(&lp);
        let policy = SimplexPolicy::default();
        let mut b = Bundle::new(&base, &policy);
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let first = b.run(&base, &policy, &mut control);
        certify(&base, &b, &first);

        let mut changed_spec = lp.clone();
        let mut overlay = BoundOverlay::new();
        for (index, bounds) in changes {
            let at = index.index(changed_spec.0.len());
            let current = changed_spec.0.get(at).expect("col").0;
            let next_lo = match (*current.lower(), *bounds.lower()) {
                (Endpoint::Finite(a), Endpoint::Finite(b)) => Endpoint::Finite(a.max(b)),
                (Endpoint::Unbounded, other) | (other, Endpoint::Unbounded) => other,
            };
            let next_hi = match (*current.upper(), *bounds.upper()) {
                (Endpoint::Finite(a), Endpoint::Finite(b)) => Endpoint::Finite(a.min(b)),
                (Endpoint::Unbounded, other) | (other, Endpoint::Unbounded) => other,
            };
            let Ok(tightened) = Interval::new(next_lo, next_hi) else {
                continue;
            };
            changed_spec.0.get_mut(at).expect("col").0 = tightened;
            let var = LpCol::new(u32::try_from(at).expect("var"));
            let _ = overlay
                .tighten_col(&base, var, milp_core::domain::BoundSide::Lower, next_lo)
                .expect("tighten lo");
            let _ = overlay
                .tighten_col(&base, var, milp_core::domain::BoundSide::Upper, next_hi)
                .expect("tighten hi");
        }
        let changed = build(&changed_spec);
        let view = WorkingView::from_bounds(&base, &overlay);
        let warm_lp = ScaledLp::from_view(view, &b.scaling, policy.numerics()).expect("warm lp");
        let second = solve_dual(
            SolveEnv::new(view, &b.scaling, &warm_lp, policy.numerics(), policy.pricing(), &b.costs),
            &mut b.state,
            &mut b.ws,
            &mut control,
        )
        .expect("warm solve");
        certify(&changed, &b, &second);
    }

    #[test]
    fn random_models_end_in_a_certified_status(lp in arbitrary_lp(), max_etas in 1_u32..=4) {
        let lp = build(&lp);
        let limits = RefactorLimits::new(
            core::num::NonZeroU32::new(max_etas).expect("nz"),
            GeOneF64::new(8.0).expect("fill"),
        );
        let mut statuses = Vec::new();
        for pricing in PRICING_MODES {
            let policy = SimplexPolicy::default()
                .with_pricing(pricing)
                .with_refactor(limits);
            let (outcome, _) = solve_certified(&lp, policy);
            statuses.push(std::mem::discriminant(&outcome));
        }
        prop_assert!(statuses.iter().all(|status| Some(status) == statuses.first()));
    }
}
