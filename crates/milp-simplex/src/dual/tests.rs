use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::rng::DeterministicRng;
use milp_core::units::FiniteF64;
use milp_core::util::{f64_to_u64_saturating, i64_to_f64, u64_to_f64};
use milp_exact::value::Value;
use milp_exact::wide::Wide;
use proptest::prelude::*;

use super::iterate::Iteration;
use super::ratio::{Candidate, RatioRule, RatioTest};
use super::{DualEngine, Step, solve_dual};
use crate::basis::SimplexCore;
use crate::cert::{
    FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate, exact_objective,
};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::policy::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use crate::slot::{Col, Row, Var};
use crate::state::{Status, structural_col};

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

/// Builds a model from `(bounds, cost)` columns and `(bounds, dense coefficients)` rows.
fn model(
    sense: ObjSense,
    cols: &[(Interval<i64>, i64)],
    rows: &[(Interval<i64>, &[i64])],
) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let vars: Vec<Var> = cols
        .iter()
        .map(|&(bounds, cost)| builder.add_var(bounds, cost).expect("var"))
        .collect();
    for &(bounds, coeffs) in rows {
        let entries: Vec<(Var, i64)> = vars.iter().copied().zip(coeffs.iter().copied()).collect();
        let _ = builder.add_row_with_entries(bounds, &entries).expect("row");
    }
    builder.build().expect("model")
}

fn clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

/// Recovers the nearby small-denominator rational of a basic solution coordinate.
fn rational(value: f64) -> Value {
    let mut numer = (1_i64, 0_i64);
    let mut denom = (0_i64, 1_i64);
    let mut rest = value;
    for _ in 0..24 {
        let whole = rest.floor();
        #[expect(clippy::cast_possible_truncation, reason = "small test coordinates")]
        let digit = whole as i64;
        numer = (digit * numer.0 + numer.1, numer.0);
        denom = (digit * denom.0 + denom.1, denom.0);
        let approx = i64_to_f64(numer.0) / i64_to_f64(denom.0);
        if (approx - value).abs() <= 1e-12 * (1.0 + value.abs()) {
            break;
        }
        rest = 1.0 / (rest - whole);
    }
    Value::new(Wide::from_i64(numer.0), Wide::from_i64(denom.0)).expect("rational")
}

fn exact_primal(model: &Model, core: &SimplexCore) -> IndexVec<Var, Value> {
    model
        .bounds()
        .keys()
        .map(|var| {
            let scaled = core.state().primal().get(structural_col(var));
            rational(core.scaling().unscale_primal(var, *scaled.expect("x")))
        })
        .collect()
}

fn exact_dual(core: &SimplexCore) -> IndexVec<Row, Value> {
    let dual = core.state().dual();
    dual.iter()
        .map(|(row, &y)| rational(core.scaling().unscale_dual(row, y)))
        .collect()
}

fn float_objective(model: &Model, core: &SimplexCore) -> f64 {
    let primal = core.state().primal();
    model
        .obj()
        .iter()
        .map(|(var, &cost)| {
            let x = *primal.get(structural_col(var)).expect("x");
            i64_to_f64(cost) * core.scaling().unscale_primal(var, x)
        })
        .sum()
}

fn certify_optimal(model: &Model, core: &SimplexCore) -> Value {
    OptimalityCertificate::verify(model, exact_primal(model, core), exact_dual(core))
        .expect("optimality certificate")
        .objective()
}

/// Normalizes a ray by its largest entry so its coordinates become small rationals.
fn exact_ray<K: milp_core::index::Key>(ray: &IndexVec<K, f64>) -> Vec<(K, Value)> {
    let largest = ray.iter().fold(0.0_f64, |acc, (_, v)| acc.max(v.abs()));
    assert!(largest > 0.0, "ray must be nonzero");
    ray.iter()
        .map(|(key, &v)| (key, rational(v / largest)))
        .collect()
}

/// Checks exactly that `ray` is an improving recession direction, feasible model or not.
fn assert_recession_ray(model: &Model, ray: &IndexVec<Var, f64>) {
    let cone = |bounds: &Interval<i64>| {
        let side = |end: &Endpoint<i64>| match end {
            Endpoint::Finite(_) => Endpoint::Finite(0),
            Endpoint::Unbounded => Endpoint::Unbounded,
        };
        Interval::new(side(bounds.lower()), side(bounds.upper())).expect("cone")
    };
    let mut builder = Model::builder().with_sense(model.sense());
    for (var, bounds) in model.bounds().iter() {
        let cost = model.obj_coeff(var).expect("cost");
        let _ = builder.add_var(cone(bounds), cost).expect("var");
    }
    for (row, bounds) in model.row_bounds().iter() {
        let (vars, coeffs) = model.row(row).expect("row");
        let entries: Vec<(Var, i64)> = vars.iter().copied().zip(coeffs.iter().copied()).collect();
        let _ = builder
            .add_row_with_entries(cone(bounds), &entries)
            .expect("row");
    }
    let recession = builder.build().expect("recession cone");
    let origin: IndexVec<Var, Value> = model.bounds().keys().map(|_| Value::ZERO).collect();
    let _ = UnboundedRayCertificate::verify(&recession, &origin, &exact_ray(ray))
        .expect("improving recession ray");
}

/// Solves from scratch and certifies whichever terminal status is returned.
fn solve_certified(model: &Model, policy: SimplexPolicy) -> (PhaseOutcome, SimplexCore) {
    let mut core = SimplexCore::new(model, policy).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_dual(model, &mut core, &mut control).expect("solve");
    certify(model, &core, &outcome);
    (outcome, core)
}

fn certify(model: &Model, core: &SimplexCore, outcome: &PhaseOutcome) {
    core.state().verify_dimensions().expect("consistent state");
    match outcome {
        PhaseOutcome::Optimal => {
            let _ = certify_optimal(model, core);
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
            let (outcome, core) = solve_certified(model, policy);
            assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
            let primal = exact_primal(model, &core);
            assert_eq!(
                exact_objective(model, &primal).expect("objective"),
                Value::from_i64(objective)
            );
        }
    }
}

/// Covering LP whose all-logical start is dual feasible and violates every row.
fn covering_model(size: usize) -> Model {
    let mut builder = Model::builder();
    let vars: Vec<Var> = (0..size)
        .map(|j| {
            let cost = i64::try_from(j * 7 % 11 + 3).expect("cost");
            builder.add_var(at_least(0), cost).expect("var")
        })
        .collect();
    for i in 0..size {
        let entries: Vec<(Var, i64)> = [(0, 5), (1, 2), (5, 1)]
            .iter()
            .map(|&(offset, coeff)| (*vars.get((i + offset) % size).expect("var"), coeff))
            .collect();
        let rhs = i64::try_from(i * 5 % 13 + 4).expect("rhs");
        let _ = builder
            .add_row_with_entries(at_least(rhs), &entries)
            .expect("row");
    }
    builder.build().expect("model")
}

#[test]
fn incremental_updates_replace_per_pivot_recomputes() {
    let model = covering_model(30);
    for pricing in PRICING_MODES {
        let policy = SimplexPolicy::default().with_pricing(pricing);
        let mut core = SimplexCore::new(&model, policy).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve_dual(&model, &mut core, &mut control).expect("solve");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        let tallies = control.tallies();
        assert!(tallies.dual_pivots >= 15, "{tallies:?}");
        assert!(
            core.recompute_count() <= tallies.refactorizations * 2 + 6,
            "{} recomputes, {tallies:?}",
            core.recompute_count()
        );
    }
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
    // Free x0 = 3 - x1 - x2, so the objective is 3 - 3 x1 + x2 over -2 <= x1 - x2 <= 1.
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
    let base: IndexVec<Var, Value> = [10, 0].into_iter().map(Value::from_i64).collect();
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
    assert!(
        matches!(outcome, PhaseOutcome::DualInfeasible { .. }),
        "{outcome:?}"
    );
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
        assert!(
            matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
            "{outcome:?}"
        );
    }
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
fn models_without_rows() {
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
    assert!(
        matches!(outcome, PhaseOutcome::DualInfeasible { .. }),
        "{outcome:?}"
    );
}

#[test]
fn rows_without_entries() {
    let cols = [(between(0, 3), 1)];
    let slack = model(ObjSense::Minimize, &cols, &[(between(-1, 1), &[0])]);
    assert_optimal(&slack, 0);

    for bounds in [at_least(1), at_most(-1)] {
        let impossible = model(ObjSense::Minimize, &cols, &[(bounds, &[0])]);
        let (outcome, _) = solve_certified(&impossible, SimplexPolicy::default());
        assert!(
            matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
            "{outcome:?}"
        );
    }
}

#[test]
fn working_state_bounds_override_model_bounds() {
    let rows: [(Interval<i64>, &[i64]); 1] = [(at_most(10), &[1, 1])];
    let original = model(
        ObjSense::Maximize,
        &[(between(0, 10), 3), (between(0, 10), 1)],
        &rows,
    );
    let mut core = SimplexCore::new(&original, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_dual(&original, &mut core, &mut control).expect("solve");
    assert!(matches!(outcome, PhaseOutcome::Optimal));
    assert_eq!(certify_optimal(&original, &core), Value::from_i64(30));

    *core
        .state_mut()
        .bounds_mut()
        .get_mut(Var::new(0))
        .expect("x0") = between(0, 4);
    *core
        .state_mut()
        .row_bounds_mut()
        .get_mut(Row::new(0))
        .expect("r0") = at_most(9);
    let outcome = solve_dual(&original, &mut core, &mut control).expect("warm solve");
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let tightened = model(
        ObjSense::Maximize,
        &[(between(0, 4), 3), (between(0, 10), 1)],
        &[(at_most(9), &[1, 1])],
    );
    assert_eq!(certify_optimal(&tightened, &core), Value::from_i64(17));
}

#[test]
fn work_and_iteration_limits_stop_with_a_clean_resumable_state() {
    let covering = covering_model(20);
    // Negative costs start dual infeasible, so this one stops inside box Phase I.
    let boxed_phase = {
        let cols: Vec<(Interval<i64>, i64)> = (1..=8).map(|j| (at_least(0), -j)).collect();
        let coeffs: Vec<Vec<i64>> = (0..8)
            .map(|i| {
                (0..8)
                    .map(|j| if i == j { 3 } else { (i + j) % 3 })
                    .collect()
            })
            .collect();
        let rows: Vec<(Interval<i64>, &[i64])> = coeffs
            .iter()
            .map(|line| (at_most(12), line.as_slice()))
            .collect();
        model(ObjSense::Minimize, &cols, &rows)
    };
    for lp in [&covering, &boxed_phase] {
        for limit in 0..4 {
            let mut core = SimplexCore::new(lp, SimplexPolicy::default()).expect("core");
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
            let outcome = solve_dual(lp, &mut core, &mut control).expect("solve");
            assert!(
                matches!(outcome, PhaseOutcome::Stopped(StopKind::IterationLimit)),
                "{outcome:?}"
            );
            assert_eq!(control.tallies().iterations, limit);
            assert_nonbasic_at_original_bounds(&core);
            assert!(core.max_primal_residual(lp) < 1e-9);
            if limit > 0 {
                assert!(core.max_dual_residual(lp) < 1e-9);
            }

            let mut resumed = RunControl::new(&mut clock);
            let outcome = solve_dual(lp, &mut core, &mut resumed).expect("resume");
            assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
            // These bases have determinants too large for rational recovery.
            let mut direct = SimplexCore::new(lp, SimplexPolicy::default()).expect("core");
            let mut control = RunControl::new(&mut clock);
            let _ = solve_dual(lp, &mut direct, &mut control).expect("direct");
            let gap = float_objective(lp, &core) - float_objective(lp, &direct);
            assert!(gap.abs() < 1e-7, "resumed objective differs by {gap}");
        }

        let mut core = SimplexCore::new(lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
        let outcome = solve_dual(lp, &mut core, &mut control).expect("solve");
        assert!(
            matches!(outcome, PhaseOutcome::Stopped(StopKind::WorkLimit)),
            "{outcome:?}"
        );
        assert_nonbasic_at_original_bounds(&core);
    }
}

fn assert_nonbasic_at_original_bounds(core: &SimplexCore) {
    let state = core.state();
    for (col, status) in state.partition().col_status().iter() {
        if status.is_basic() {
            continue;
        }
        let (lower, upper) = state.scaled_col_bounds(col, core.scaling()).expect("col");
        let x = *state.primal().get(col).expect("x");
        let rests = match (lower, upper) {
            (None, None) => x.abs() < 1e-12,
            _ => [lower, upper]
                .iter()
                .flatten()
                .any(|b| (b - x).abs() < 1e-12),
        };
        assert!(rests, "column {col:?} rests at {x} in {status:?}");
    }
}

#[test]
fn identical_inputs_follow_identical_paths() {
    let lp = covering_model(25);
    let run = || {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let _ = solve_dual(&lp, &mut core, &mut control).expect("solve");
        let basis = core.state().partition().clone();
        let primal: Vec<String> = core
            .state()
            .primal()
            .iter()
            .map(|(_, x)| format!("{x:e}"))
            .collect();
        (basis, primal, *control.tallies(), control.elapsed())
    };
    assert_eq!(run(), run());
}

fn ratio_test(candidates: &[(f64, f64, Option<f64>)]) -> RatioTest {
    let mut ratio = RatioTest::default();
    for (idx, &(rc_mag, oriented, width)) in candidates.iter().enumerate() {
        let col = Col::new(u32::try_from(idx).expect("col"));
        ratio.push(Candidate::new(col, rc_mag, oriented, 1e-7, width));
    }
    ratio
}

fn flipped(ratio: &RatioTest) -> Vec<u32> {
    ratio.flips().iter().map(|cand| cand.col.get()).collect()
}

#[test]
fn filter_valid_flips_compares_reduced_costs_not_ratios() {
    // With dual step 2, a column flips iff rc_mag <= 2 |oriented| + 1e-7.
    let mut ratio = ratio_test(&[
        (1.0, 1.0, Some(1.0)),
        (2.5, 1.0, Some(1.0)),
        (6.0, -3.0, Some(1.0)),
        // Within tolerance in reduced-cost units, though its ratio is 2.5.
        (2.5e-8, 1e-8, Some(1.0)),
        // Beyond tolerance, though its ratio exceeds the step by only 1e-6.
        (2_000.001, 1_000.0, Some(1.0)),
        (0.5, 1.0, None),
    ]);
    ratio.filter_valid_flips(2.0);
    assert_eq!(flipped(&ratio), [0, 2, 3]);
}

#[test]
fn long_step_flips_boxed_columns_while_the_slope_stays_positive() {
    // Excess 10 loses 4 at column 0, 3 at column 1, and all of it at column 2.
    let mut ratio = ratio_test(&[
        (1.0, 2.0, Some(2.0)),
        (2.0, -1.0, Some(3.0)),
        (9.0, 3.0, Some(5.0)),
        (40.0, 4.0, None),
    ]);
    let entering = ratio.select(RatioRule::HarrisFlip, 10.0, 1e-7);
    assert_eq!(entering.expect("finite").expect("entering").col.get(), 2);
    assert_eq!(flipped(&ratio), [0, 1]);
}

#[test]
fn harris_prefers_the_larger_pivot_among_near_ties() {
    let near_ties = [(1e-9, 1e-3, None), (2e-9, 5.0, None), (3.0, 100.0, None)];
    let mut ratio = ratio_test(&near_ties);
    let entering = ratio.select(RatioRule::HarrisFlip, 1.0, 1e-7);
    assert_eq!(entering.expect("finite").expect("entering").col.get(), 1);

    // Bland takes the exact minimum ratio and breaks ties by column.
    let mut ratio = ratio_test(&[(4.0, 2.0, None), (2.0, 1.0, Some(1.0)), (0.0, 0.1, None)]);
    let entering = ratio.select(RatioRule::Bland, 1.0, 1e-7);
    assert_eq!(entering.expect("finite").expect("entering").col.get(), 2);
    let mut ratio = ratio_test(&[(4.0, 2.0, None), (2.0, 1.0, Some(1.0))]);
    let entering = ratio.select(RatioRule::Bland, 1.0, 1e-7);
    assert_eq!(entering.expect("finite").expect("entering").col.get(), 0);
    assert!(ratio.flips().is_empty());
}

#[test]
fn ratio_test_reports_unreachable_rows_and_rejects_non_finite_input() {
    let mut ratio = ratio_test(&[(1.0, 1.0, Some(2.0)), (1.0, -1.0, Some(3.0))]);
    let blocked = ratio.select(RatioRule::HarrisFlip, 6.0, 1e-7);
    assert!(blocked.expect("finite").is_none());
    assert!((ratio.margin(6.0) - 1.0).abs() < 1e-12);

    let mut ratio = ratio_test(&[(f64::NAN, 1.0, None)]);
    assert!(matches!(
        ratio.select(RatioRule::HarrisFlip, 1.0, 1e-7),
        Err(Error::NumericalFailure { .. })
    ));
}

#[test]
fn infinite_pivot_row_entries_are_rejected() {
    for rule in [RatioRule::HarrisFlip, RatioRule::Bland] {
        for oriented in [f64::INFINITY, f64::NEG_INFINITY] {
            let mut ratio = ratio_test(&[(1.0, 1.0, None), (1.0, oriented, None)]);
            assert!(matches!(
                ratio.select(rule, 1.0, 1e-7),
                Err(Error::NumericalFailure {
                    stage: "dual_ratio_test"
                })
            ));
        }
    }

    let model = covering_model(7);
    let mut core = SimplexCore::new(&model, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = DualEngine::new(&model, &mut core, &mut control).expect("engine");
    let _ = engine.start().expect("start");
    let leaving = engine.select_leaving().expect("finite").expect("violated");
    // One sign blocks the dual step and the other does not; both are failures.
    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
        engine.row_vals.clear();
        engine.row_vals.set(Col::new(0), value).expect("column");
        assert!(matches!(
            engine.collect_candidates(leaving),
            Err(Error::NumericalFailure {
                stage: "dual_price_row"
            })
        ));
    }
}

#[test]
fn disagreeing_pivots_are_rejected_on_a_fresh_factorization() {
    let model = covering_model(7);
    let mut core = SimplexCore::new(&model, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = DualEngine::new(&model, &mut core, &mut control).expect("engine");
    let _ = engine.start().expect("start");
    assert_eq!(engine.core.factor().expect("factor").eta_count(), 0);

    let leaving = engine.select_leaving().expect("finite").expect("violated");
    engine.unit.set(leaving.position, 1.0).expect("position");
    engine
        .core
        .solve_btran_sparse(&engine.unit, &mut engine.rho, &mut engine.work)
        .expect("btran");
    engine.price_row().expect("price");
    engine.collect_candidates(leaving).expect("candidates");
    let entering = engine
        .ratio
        .select(RatioRule::HarrisFlip, leaving.excess.abs(), leaving.tol)
        .expect("finite")
        .expect("entering");
    let priced = engine.row_vals.get(entering.col).expect("entry");
    assert!(engine.solve_entering(leaving, entering).expect("solve"));

    for wrong in [
        -priced,
        4.5 * priced,
        priced / 4.5,
        priced * (1.0 + 1e-6),
        priced.signum() * f64::INFINITY,
        f64::NAN,
    ] {
        engine.row_vals.set(entering.col, wrong).expect("column");
        assert!(
            !engine.solve_entering(leaving, entering).expect("solve"),
            "accepted {wrong} against {priced}"
        );
    }
}

#[test]
fn refresh_drops_shifts_when_the_basis_turns_singular() {
    // Column 1 is empty, so any basis holding it is singular.
    let model = model(
        ObjSense::Minimize,
        &[(at_least(0), 1), (at_least(0), 1)],
        &[(at_least(2), &[1, 0])],
    );
    let mut core = SimplexCore::new(&model, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = DualEngine::new(&model, &mut core, &mut control).expect("engine");
    let _ = engine.start().expect("start");
    let leaving = engine.select_leaving().expect("finite").expect("violated");
    engine.perturb().expect("perturb");
    engine
        .core
        .state_mut()
        .partition_mut()
        .pivot(leaving.position, Col::new(1), Status::AtLower)
        .expect("pivot");
    engine.core.invalidate_factor();
    engine.refresh().expect("refresh");
    assert_eq!(engine.progress.logical_resets, 1);
    assert!(!engine.is_dirty());

    engine.core.invalidate_factor();
    assert!(engine.is_dirty());
    let outcome = engine.run().expect("solve");
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    let _ = certify_optimal(&model, &core);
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
    let vars: Vec<Var> = (0..cols)
        .map(|_| {
            let range = bounds(draw(0, 9), draw(-5, 5), draw(1, 20));
            builder.add_var(range, draw(-3, 12)).expect("var")
        })
        .collect();
    for _ in 0..rows {
        let entries: Vec<(Var, i64)> = vars
            .iter()
            .map(|&var| (var, if draw(0, 3) == 0 { draw(-9, 9) } else { 0 }))
            .collect();
        let range = bounds(draw(0, 9), draw(-30, 30), draw(1, 40));
        let _ = builder.add_row_with_entries(range, &entries).expect("row");
    }
    builder.build().expect("model")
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
        let row: Vec<(Var, i64)> = (0..size).map(|j| (Var::new(i * size + j), 1)).collect();
        let col: Vec<(Var, i64)> = (0..size).map(|j| (Var::new(j * size + i), 1)).collect();
        for entries in [row, col] {
            let _ = builder
                .add_row_with_entries(at_least(1), &entries)
                .expect("row");
        }
    }
    let assignment = builder.build().expect("model");
    let policy = SimplexPolicy::default().with_pricing(PricingMode::Devex);
    let mut core = SimplexCore::new(&assignment, policy).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = DualEngine::new(&assignment, &mut core, &mut control).expect("engine");
    let _ = engine.start().expect("start");
    let mut grew = false;
    for _ in 0..20 {
        if !matches!(engine.iterate(), Ok(Iteration::Pivoted)) {
            break;
        }
        // Every tableau entry is 0 or +-1, so only the exact framework norm exceeds one.
        grew |= engine
            .core
            .state()
            .partition()
            .basic_cols()
            .keys()
            .any(|pos| engine.core.weights().weight(pos) > 1.5);
    }
    assert!(grew, "weights never left their initial value");
}

/// Badly scaled model whose entries, costs, and bounds spread over `1..=largest`.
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
        vars.push(builder.add_var(bounds, cost - discount).expect("var"));
    }
    for _ in 0..rows {
        let mut entries = Vec::new();
        for &var in &vars {
            if rng.next_bounded(3) == 0 {
                entries.push((var, draw(&mut rng)));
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
fn tiny_unbounded_pivots_void_an_infeasibility_claim() {
    // Each model is feasible, but only through a tableau entry below the pivot tolerance.
    for seed in [208, 903, 1454, 2326, 2540, 4946] {
        let lp = wide_model(seed, 1e9);
        for pricing in PRICING_MODES {
            let policy = SimplexPolicy::default().with_pricing(pricing);
            let mut core = SimplexCore::new(&lp, policy).expect("core");
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve_dual(&lp, &mut core, &mut control).expect("solve");
            assert!(
                matches!(
                    outcome,
                    PhaseOutcome::Optimal | PhaseOutcome::NumericalLimit
                ),
                "seed {seed}: {outcome:?}"
            );
        }
    }
}

#[test]
fn optimality_check_allows_for_roundoff_of_large_activities() {
    let lp = wide_model(28, 1e6);
    for pricing in PRICING_MODES {
        let policy = SimplexPolicy::default().with_pricing(pricing);
        let mut core = SimplexCore::new(&lp, policy).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve_dual(&lp, &mut core, &mut control).expect("solve");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    }
}

fn assert_tables_match(left: &SimplexCore, right: &SimplexCore) {
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-7 * (1.0 + a.abs());
    for (col, &x) in left.state().primal().iter() {
        let other = *right.state().primal().get(col).expect("x");
        assert!(close(x, other), "primal {col:?}: {x} vs {other}");
    }
    for (col, &rc) in left.state().reduced_costs().iter() {
        let other = *right.state().reduced_costs().get(col).expect("rc");
        assert!(close(rc, other), "reduced cost {col:?}: {rc} vs {other}");
    }
    for (row, &y) in left.state().dual().iter() {
        let other = *right.state().dual().get(row).expect("y");
        assert!(close(y, other), "dual {row:?}: {y} vs {other}");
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
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = DualEngine::new(&lp, &mut core, &mut control).expect("engine");
        let _ = engine.start().expect("start");
        for _ in 0..12 {
            // Shifted costs differ from what a plain recompute sees.
            if !matches!(engine.iterate(), Ok(Iteration::Pivoted)) || engine.progress.shifted {
                break;
            }
            let mut fresh = engine.core.clone();
            fresh.refactorize(&lp, engine.control).expect("factor");
            fresh.recompute_duals(&lp, engine.control).expect("duals");
            fresh.recompute_primal_basic(&lp, engine.control).expect("primals");
            assert_tables_match(engine.core, &fresh);
        }
    }

    #[test]
    fn perturbed_state_survives_refresh_and_clears(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = DualEngine::new(&lp, &mut core, &mut control).expect("engine");
        let _ = engine.start().expect("start");
        engine.perturb().expect("perturb");
        for _ in 0..6 {
            if !matches!(engine.iterate(), Ok(Iteration::Pivoted)) {
                break;
            }
        }
        let before = engine.core.clone();
        engine.refresh().expect("refresh");
        assert_tables_match(&before, engine.core);
        let outcome = engine.run().expect("solve");
        prop_assert!(!matches!(outcome, PhaseOutcome::NumericalLimit));
        let mut fresh = core.clone();
        fresh.recompute_duals(&lp, &mut control).expect("duals");
        assert_tables_match(&core, &fresh);
    }

    #[test]
    fn bland_and_recovery_paths_reach_the_same_status(seed in any::<u64>()) {
        let lp = medium_model(seed);
        let (expected, objective) = {
            let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve_dual(&lp, &mut core, &mut control).expect("solve");
            (outcome, float_objective(&lp, &core))
        };
        for force_bland in [true, false] {
            let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let mut engine = DualEngine::new(&lp, &mut core, &mut control).expect("engine");
            let mut step = engine.start().expect("start");
            let mut steps = 0_u32;
            let outcome = loop {
                if let Step::Finish(outcome) = step {
                    break engine.finish(outcome).expect("finish");
                }
                prop_assert!(!matches!(step, Step::Breakdown));
                steps += 1;
                prop_assert!(steps < 20_000, "no termination");
                if force_bland {
                    engine.progress.rule = RatioRule::Bland;
                }
                // Step 4 recovers from a dirty state, step 5 from a clean one.
                step = if !force_bland && (steps == 4 || steps == 5) {
                    engine.recover().expect("recover")
                } else {
                    engine.advance().expect("advance")
                };
            };
            prop_assert_eq!(
                std::mem::discriminant(&outcome),
                std::mem::discriminant(&expected)
            );
            if matches!(outcome, PhaseOutcome::Optimal) {
                let gap = float_objective(&lp, &core) - objective;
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
            let mut core = SimplexCore::new(&lp, policy).expect("core");
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = solve_dual(&lp, &mut core, &mut control).expect("solve");
            let objective = match outcome {
                PhaseOutcome::Optimal => float_objective(&lp, &core),
                PhaseOutcome::PrimalInfeasible { .. } => f64::INFINITY,
                PhaseOutcome::DualInfeasible { .. } => f64::NEG_INFINITY,
                PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => {
                    panic!("unexpected {outcome:?}")
                }
            };
            let tallies = control.tallies();
            prop_assert!(core.recompute_count() <= tallies.refactorizations * 2 + 6);
            results.push(objective);
        }
        let first = *results.first().expect("result");
        let agree = results.iter().all(|&other| {
            first.total_cmp(&other).is_eq() || (first - other).abs() <= 1e-5 * (1.0 + first.abs())
        });
        prop_assert!(agree, "{results:?}");
    }

    #[test]
    fn random_models_end_in_a_certified_status(lp in arbitrary_lp(), max_etas in 1_u32..=4) {
        let lp = build(&lp);
        let limits = RefactorLimits {
            max_etas,
            max_fill_ratio: FiniteF64::new(8.0).expect("fill"),
        };
        let mut statuses = Vec::new();
        for pricing in PRICING_MODES {
            let policy = SimplexPolicy::default()
                .with_pricing(pricing)
                .with_refactor(limits)
                .expect("policy");
            let (outcome, _) = solve_certified(&lp, policy);
            statuses.push(std::mem::discriminant(&outcome));
        }
        prop_assert!(statuses.iter().all(|status| Some(status) == statuses.first()));
    }

    #[test]
    fn warm_starts_after_bound_changes_stay_certified(
        lp in arbitrary_lp(),
        changes in prop::collection::vec((any::<prop::sample::Index>(), arbitrary_bounds()), 1..4),
    ) {
        let base = build(&lp);
        let mut core = SimplexCore::new(&base, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let first = solve_dual(&base, &mut core, &mut control).expect("solve");
        certify(&base, &core, &first);

        let mut changed = lp.clone();
        for (index, bounds) in changes {
            let at = index.index(changed.0.len());
            changed.0.get_mut(at).expect("col").0 = bounds;
            let var = Var::new(u32::try_from(at).expect("var"));
            *core.state_mut().bounds_mut().get_mut(var).expect("var") = bounds;
        }
        let changed = build(&changed);
        let second = solve_dual(&changed, &mut core, &mut control).expect("warm solve");
        certify(&changed, &core, &second);
    }
}
