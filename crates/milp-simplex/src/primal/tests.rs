use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::{BitSet, IndexVec};
use milp_core::rng::DeterministicRng;
use milp_core::sparse::Scattered;
use milp_core::units::FiniteF64;
use milp_core::util::i64_to_f64;
use proptest::prelude::*;

use super::bounds::WorkBounds;
use super::ratio::StepChoice;
use super::weights::{ColWeights, Exchange};
use super::{
    EnteringCol, MAX_PERTURB_ROUNDS, MAX_SINGULAR_RETRIES, Phase, PrimalEngine, STALL_BLAND,
    STALL_PERTURB, solve_primal,
};
use crate::basis::{DEFAULT_DEVEX_RESET_PERIOD, SimplexCore};
use crate::counter::{RunControl, StopKind, Tallies};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::policy::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use crate::slot::{Col, Position, Row, Var};
use crate::state::{Status, logical_col, structural_col};

const MODES: [PricingMode; 3] = [
    PricingMode::Dantzig,
    PricingMode::Devex,
    PricingMode::SteepestEdge,
];

/// `(lower, upper)` with `None` for an unbounded side.
type Range = (Option<i64>, Option<i64>);

fn interval((lower, upper): Range) -> Interval<i64> {
    Interval::new(
        lower.map_or(Endpoint::Unbounded, Endpoint::Finite),
        upper.map_or(Endpoint::Unbounded, Endpoint::Finite),
    )
    .expect("interval")
}

/// Builds a model from `(range, objective)` columns and `(range, dense coeffs)` rows.
fn model(sense: ObjSense, cols: &[(Range, i64)], rows: &[(Range, &[i64])]) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let vars: Vec<Var> = cols
        .iter()
        .map(|&(range, obj)| builder.add_var(interval(range), obj).expect("var"))
        .collect();
    for &(range, coeffs) in rows {
        assert_eq!(coeffs.len(), vars.len());
        let entries: Vec<(Var, i64)> = vars.iter().copied().zip(coeffs.iter().copied()).collect();
        builder
            .add_row_with_entries(interval(range), &entries)
            .expect("row");
    }
    builder.build().expect("model")
}

fn policy(mode: PricingMode) -> SimplexPolicy {
    SimplexPolicy::default().with_pricing(mode)
}

fn clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn run(model: &Model, policy: SimplexPolicy) -> (PhaseOutcome, SimplexCore, Tallies) {
    let mut core = SimplexCore::new(model, policy).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_primal(model, &mut core, &mut control).expect("solve");
    (outcome, core, control.finish())
}

/// Unscaled structural primal values.
fn point(model: &Model, core: &SimplexCore) -> IndexVec<Var, f64> {
    let mut x = IndexVec::new();
    for var in model.bounds().keys() {
        let scaled = *core.state().primal().get(structural_col(var)).expect("x");
        x.push(core.scaling().unscale_primal(var, scaled))
            .expect("push");
    }
    x
}

fn dot(vars: &[Var], coeffs: &[i64], x: &IndexVec<Var, f64>) -> f64 {
    vars.iter()
        .zip(coeffs)
        .map(|(&var, &coeff)| i64_to_f64(coeff) * x.get(var).expect("x"))
        .sum()
}

fn objective(model: &Model, x: &IndexVec<Var, f64>) -> f64 {
    model
        .obj()
        .iter()
        .map(|(var, &c)| i64_to_f64(c) * x.get(var).expect("x"))
        .sum()
}

/// `min value * z` over `z` in `range`, treating rounding-sized multipliers as zero.
fn support(value: f64, range: &Interval<i64>) -> f64 {
    let end = if value > 1e-9 {
        range.lower()
    } else if value < -1e-9 {
        range.upper()
    } else {
        return 0.0;
    };
    end.as_finite()
        .map_or(f64::NEG_INFINITY, |&v| value * i64_to_f64(v))
}

/// Lower bound on `c^T x` implied by `y`: the Lagrangian dual with `r = c - A^T y`.
fn dual_bound(model: &Model, y: &IndexVec<Row, f64>, with_costs: bool) -> f64 {
    let mut total = 0.0;
    for (row, range) in model.row_bounds().iter() {
        total += support(*y.get(row).expect("y"), range);
    }
    for (var, range) in model.bounds().iter() {
        let (rows, coeffs) = model.col(var).expect("col");
        let mut r = if with_costs {
            i64_to_f64(model.min_obj_coeff(var).expect("cost"))
        } else {
            0.0
        };
        for (row, &coeff) in rows.iter().zip(coeffs) {
            r -= i64_to_f64(coeff) * y.get(*row).expect("y");
        }
        total += support(r, range);
    }
    total
}

fn holds(range: &Interval<i64>, value: f64) -> bool {
    let above = range
        .lower()
        .as_finite()
        .is_none_or(|&lo| value >= i64_to_f64(lo) - 1e-5);
    let below = range
        .upper()
        .as_finite()
        .is_none_or(|&hi| value <= i64_to_f64(hi) + 1e-5);
    above && below
}

/// Proves `outcome` from the original model data and returns the optimal objective.
fn certify(model: &Model, outcome: &PhaseOutcome, core: &SimplexCore) -> Option<f64> {
    match outcome {
        PhaseOutcome::Optimal => {
            let x = point(model, core);
            for (var, range) in model.bounds().iter() {
                assert!(holds(range, *x.get(var).expect("x")), "{var:?} infeasible");
            }
            for (row, range) in model.row_bounds().iter() {
                let (vars, coeffs) = model.row(row).expect("row");
                assert!(holds(range, dot(vars, coeffs, &x)), "{row:?} infeasible");
            }
            let mut y = IndexVec::new();
            for (row, &scaled) in core.state().dual().iter() {
                y.push(core.scaling().unscale_dual(row, scaled))
                    .expect("push");
            }
            let value = objective(model, &x);
            let min_value = match model.sense() {
                ObjSense::Minimize => value,
                ObjSense::Maximize => -value,
            };
            let gap = (min_value - dual_bound(model, &y, true)).abs();
            assert!(gap <= 1e-5 * (1.0 + value.abs()), "gap {gap}");
            Some(value)
        }
        PhaseOutcome::PrimalInfeasible { farkas } => {
            let margin = dual_bound(model, farkas, false);
            assert!(margin > 1e-9, "margin {margin}");
            None
        }
        PhaseOutcome::DualInfeasible { ray } => {
            let recedes = |range: &Interval<i64>, slope: f64| {
                (slope <= 1e-9 || range.upper().is_unbounded())
                    && (slope >= -1e-9 || range.lower().is_unbounded())
            };
            for (var, range) in model.bounds().iter() {
                assert!(recedes(range, *ray.get(var).expect("ray")));
            }
            for (row, range) in model.row_bounds().iter() {
                let (vars, coeffs) = model.row(row).expect("row");
                assert!(recedes(range, dot(vars, coeffs, ray)));
            }
            let slope = objective(model, ray);
            match model.sense() {
                ObjSense::Minimize => assert!(slope < 0.0),
                ObjSense::Maximize => assert!(slope > 0.0),
            }
            None
        }
        PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => {
            panic!("unexpected outcome {outcome:?}")
        }
    }
}

fn assert_optimal(model: &Model, expected: f64) {
    for mode in MODES {
        let (outcome, core, _) = run(model, policy(mode));
        let value = certify(model, &outcome, &core)
            .unwrap_or_else(|| panic!("{mode:?} returned {outcome:?}"));
        assert!((value - expected).abs() < 1e-6, "{mode:?}: {value}");
    }
}

/// Pseudo-random LP mixing `<=`, `>=`, and range rows over boxed columns.
fn mixed_lp(rows: usize, cols: usize, with_cover_rows: bool) -> Model {
    let mut rng = DeterministicRng::new(11);
    let mut draw = |upper: u64| i64::try_from(rng.next_bounded(upper)).expect("small");
    let columns: Vec<(Range, i64)> = (0..cols)
        .map(|idx| {
            let upper = if idx % 3 == 0 { 2 } else { 40 };
            ((Some(0), Some(upper)), 1 + draw(30))
        })
        .collect();
    let dense: Vec<(Range, Vec<i64>)> = (0..rows)
        .map(|idx| {
            let coeffs = (0..cols)
                .map(|_| if draw(3) == 0 { 0 } else { 1 + draw(9) })
                .collect();
            let range = match idx % 4 {
                0 if with_cover_rows => (Some(30 + draw(20)), None),
                1 if with_cover_rows => (Some(20), Some(150 + draw(50))),
                _ => (None, Some(150 + draw(100))),
            };
            (range, coeffs)
        })
        .collect();
    let views: Vec<(Range, &[i64])> = dense.iter().map(|(r, c)| (*r, c.as_slice())).collect();
    model(ObjSense::Maximize, &columns, &views)
}

/// Steps an engine to its outcome, calling `check` before every iteration.
fn drive(
    model: &Model,
    policy: SimplexPolicy,
    mut check: impl FnMut(&PrimalEngine<'_, '_>),
) -> PhaseOutcome {
    let mut core = SimplexCore::new(model, policy).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(model, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    loop {
        check(&engine);
        if let Some(outcome) = engine.advance().expect("advance") {
            return outcome;
        }
    }
}

#[test]
fn textbook_optimum_in_both_senses() {
    let rows: [(Range, &[i64]); 3] = [
        ((None, Some(4)), &[1, 0]),
        ((None, Some(12)), &[0, 2]),
        ((None, Some(18)), &[3, 2]),
    ];
    let free_above = (Some(0), None);
    let max = model(
        ObjSense::Maximize,
        &[(free_above, 3), (free_above, 5)],
        &rows,
    );
    assert_optimal(&max, 36.0);
    let min = model(
        ObjSense::Minimize,
        &[(free_above, -3), (free_above, -5)],
        &rows,
    );
    assert_optimal(&min, -36.0);
}

#[test]
fn equality_range_free_and_boxed_columns() {
    // x free, y in [0, 3], z <= 5: x + y + z = 4, 1 <= x - y <= 6.
    let lp = model(
        ObjSense::Minimize,
        &[
            ((None, None), 2),
            ((Some(0), Some(3)), -1),
            ((None, Some(5)), 1),
        ],
        &[
            ((Some(4), Some(4)), &[1, 1, 1]),
            ((Some(1), Some(6)), &[1, -1, 0]),
        ],
    );
    // Substituting z = 4 - x - y gives x - 2y + 4 with x >= 1 + y, so y = 3, x = 4.
    assert_optimal(&lp, 2.0);
}

#[test]
fn phase_one_reaches_feasibility_from_violated_rows() {
    let lp = model(
        ObjSense::Minimize,
        &[((Some(0), None), 2), ((Some(0), None), 3)],
        &[((Some(10), None), &[1, 1]), ((Some(12), None), &[1, 2])],
    );
    assert_optimal(&lp, 22.0);
}

#[test]
fn infeasible_rows_yield_farkas_ray() {
    let lp = model(
        ObjSense::Maximize,
        &[((Some(0), None), 7), ((Some(0), None), -4)],
        &[((None, Some(1)), &[2, 1]), ((Some(3), None), &[1, 1])],
    );
    for mode in MODES {
        let (outcome, core, _) = run(&lp, policy(mode));
        assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
        certify(&lp, &outcome, &core);
    }
}

#[test]
fn unbounded_model_yields_improving_ray() {
    for sense in [ObjSense::Maximize, ObjSense::Minimize] {
        let cost = match sense {
            ObjSense::Maximize => 1,
            ObjSense::Minimize => -1,
        };
        let lp = model(
            sense,
            &[((Some(0), None), cost), ((Some(0), None), 0)],
            &[((None, Some(8)), &[4, -16])],
        );
        for mode in MODES {
            let (outcome, core, _) = run(&lp, policy(mode));
            assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
            certify(&lp, &outcome, &core);
        }
    }
}

#[test]
fn models_without_rows() {
    let boxed = model(
        ObjSense::Maximize,
        &[((Some(-2), Some(5)), 3), ((Some(-2), Some(5)), -1)],
        &[],
    );
    assert_optimal(&boxed, 17.0);
    let open = model(ObjSense::Maximize, &[((Some(0), None), 1)], &[]);
    let (outcome, core, _) = run(&open, SimplexPolicy::default());
    assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
    certify(&open, &outcome, &core);
}

#[test]
fn rows_without_entries() {
    let cols = [((Some(0), Some(4)), 1)];
    let slack = model(ObjSense::Maximize, &cols, &[((Some(-1), Some(1)), &[0])]);
    assert_optimal(&slack, 4.0);
    let violated = model(ObjSense::Maximize, &cols, &[((Some(2), None), &[0])]);
    for mode in MODES {
        let (outcome, core, _) = run(&violated, policy(mode));
        assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
        certify(&violated, &outcome, &core);
    }
}

#[test]
fn working_bounds_come_from_core_state() {
    let lp = model(
        ObjSense::Maximize,
        &[((Some(0), Some(9)), 1), ((Some(0), Some(9)), 1)],
        &[((None, Some(12)), &[1, 1])],
    );
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut solve = |core: &mut SimplexCore| {
        let outcome = solve_primal(&lp, core, &mut control).expect("solve");
        assert!(matches!(outcome, PhaseOutcome::Optimal));
        objective(&lp, &point(&lp, core))
    };
    assert!((solve(&mut core) - 12.0).abs() < 1e-9);

    // Warm restart after tightening a column onto one value and shrinking the row.
    *core
        .state_mut()
        .bounds_mut()
        .get_mut(Var::new(0))
        .expect("x0") = Interval::point(2);
    assert!((solve(&mut core) - 11.0).abs() < 1e-9);
    *core
        .state_mut()
        .row_bounds_mut()
        .get_mut(Row::new(0))
        .expect("r0") = interval((None, Some(5)));
    assert!((solve(&mut core) - 5.0).abs() < 1e-9);

    // Relaxing again leaves no column at a bound that no longer exists.
    *core
        .state_mut()
        .bounds_mut()
        .get_mut(Var::new(0))
        .expect("x0") = interval((None, Some(9)));
    assert!((solve(&mut core) - 5.0).abs() < 1e-9);
    assert!(core.state().verify_dimensions().is_ok());
}

/// Beale's cycling example, scaled to integers.
fn beale() -> Model {
    let open = (Some(0), None);
    model(
        ObjSense::Minimize,
        &[(open, -75), (open, 15_000), (open, -2), (open, 600)],
        &[
            ((None, Some(0)), &[25, -6_000, -4, 900]),
            ((None, Some(0)), &[25, -4_500, -1, 150]),
            ((None, Some(1)), &[0, 0, 1, 0]),
        ],
    )
}

#[test]
fn cycling_model_terminates() {
    assert_optimal(&beale(), -5.0);
    for mode in MODES {
        let unscaled = policy(mode).with_scaling(ScalingMode::Off);
        let (outcome, core, _) = run(&beale(), unscaled);
        let value = certify(&beale(), &outcome, &core).expect("optimal");
        assert!((value + 5.0).abs() < 1e-6);
    }
}

#[test]
fn bland_rule_alone_terminates() {
    let lp = beale();
    let mut core = SimplexCore::new(&lp, policy(PricingMode::Dantzig)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    engine.loop_state.perturb_rounds = MAX_PERTURB_ROUNDS;
    for _ in 0..100 {
        engine.loop_state.is_bland = true;
        if let Some(outcome) = engine.advance().expect("advance") {
            let value = certify(&lp, &outcome, &core).expect("optimal");
            assert!((value + 5.0).abs() < 1e-6);
            return;
        }
    }
    panic!("no termination under the lowest-index rule");
}

#[test]
fn perturbation_is_removed_before_the_outcome() {
    let lp = mixed_lp(12, 24, true);
    let (_, reference, _) = run(&lp, SimplexPolicy::default());
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    engine.perturb().expect("perturb");
    assert!(engine.bounds.is_perturbed());
    let outcome = loop {
        if let Some(outcome) = engine.advance().expect("advance") {
            break outcome;
        }
    };
    assert!(!engine.bounds.is_modified());
    let value = certify(&lp, &outcome, &core).expect("optimal");
    assert!((value - objective(&lp, &point(&lp, &reference))).abs() < 1e-6);
}

#[test]
fn updates_are_incremental_across_pivots_and_flips() {
    let lp = mixed_lp(20, 60, true);
    for mode in MODES {
        let (outcome, core, tallies) = run(&lp, policy(mode));
        certify(&lp, &outcome, &core).expect("optimal");
        let flips = tallies.iterations - tallies.primal_pivots;
        assert!(tallies.primal_pivots >= 15, "{mode:?}: {tallies:?}");
        assert!(flips >= 1, "{mode:?}: {tallies:?}");
        let allowed = tallies.refactorizations * 2 + 6;
        assert!(core.recompute_count() <= allowed);
        // Phase I dual recomputations are only visible as residual checks.
        assert!(tallies.residual_checks <= allowed);
        assert!(tallies.residual_checks < tallies.iterations);
    }
}

#[test]
fn bound_flips_never_recompute() {
    // Loose rows leave every column free to run to its upper bound.
    let cols = [((Some(0), Some(3)), 1); 12];
    let lp = model(
        ObjSense::Maximize,
        &cols,
        &[((None, Some(100)), &[1; 12]), ((None, Some(200)), &[2; 12])],
    );
    for mode in MODES {
        let (outcome, core, tallies) = run(&lp, policy(mode));
        let value = certify(&lp, &outcome, &core).expect("optimal");
        assert!((value - 36.0).abs() < 1e-9);
        assert_eq!((tallies.iterations, tallies.primal_pivots), (12, 0));
        // One evaluation at the start and one before the outcome.
        assert_eq!(core.recompute_count(), 4);
    }
}

/// Assignment LP: every vertex is primal degenerate.
fn assignment_lp(size: usize) -> Model {
    let mut rng = DeterministicRng::new(5);
    let cols: Vec<(Range, i64)> = (0..size * size)
        .map(|_| {
            let cost = i64::try_from(rng.next_bounded(50)).expect("small");
            ((Some(0), None), cost)
        })
        .collect();
    let dense: Vec<Vec<i64>> = (0..2 * size)
        .map(|line| {
            (0..size * size)
                .map(|cell| {
                    let hit = if line < size {
                        cell / size == line
                    } else {
                        cell % size == line - size
                    };
                    i64::from(hit)
                })
                .collect()
        })
        .collect();
    let rows: Vec<(Range, &[i64])> = dense
        .iter()
        .map(|coeffs| ((Some(1), Some(1)), coeffs.as_slice()))
        .collect();
    model(ObjSense::Minimize, &cols, &rows)
}

#[test]
fn degenerate_assignment_agrees_across_pricing_rules() {
    let lp = assignment_lp(14);
    let values = MODES.map(|mode| {
        let (outcome, core, tallies) = run(&lp, policy(mode));
        assert!(core.recompute_count() <= tallies.refactorizations * 2 + 6);
        certify(&lp, &outcome, &core).expect("optimal")
    });
    for value in values {
        assert!((value - value.round()).abs() < 1e-6);
        assert!((value - values[0]).abs() < 1e-6);
    }
}

#[test]
fn incremental_values_match_recomputation() {
    let (mut phase_one, mut phase_two) = (0_u32, 0_u32);
    for (lp, mode) in [mixed_lp(20, 60, true), assignment_lp(10)]
        .iter()
        .flat_map(|lp| MODES.map(|mode| (lp, mode)))
    {
        drive(lp, policy(mode), |engine| {
            assert!(engine.core.max_primal_residual(lp) < 1e-8);
            let mut fresh = engine.core.clone();
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let mut check = PrimalEngine::new(lp, &mut fresh, &mut control).expect("engine");
            check.bounds.clone_from(&engine.bounds);
            check.rebuild().expect("rebuild");
            // Once the violations are gone the Phase I duals are abandoned.
            if engine.phase != check.phase {
                assert_eq!(engine.infeasible_count, 0);
                return;
            }
            match engine.phase {
                Phase::Phase1 => phase_one += 1,
                Phase::Phase2 => phase_two += 1,
            }
            assert_eq!(engine.infeasible_count, check.infeasible_count);
            let (old, new) = (engine.core.state(), check.core.state());
            for (col, status) in new.partition().col_status().iter() {
                let dx = old.primal().get(col).expect("x") - new.primal().get(col).expect("x");
                assert!(dx.abs() < 1e-8, "{col:?} primal drift {dx}");
                if status.is_nonbasic() {
                    let drift = old.reduced_costs().get(col).expect("rc")
                        - new.reduced_costs().get(col).expect("rc");
                    assert!(drift.abs() < 1e-8, "{col:?} dual drift {drift}");
                }
            }
            for (row, y) in new.dual().iter() {
                assert!((old.dual().get(row).expect("y") - y).abs() < 1e-8);
            }
        });
    }
    assert!(phase_one >= 30 && phase_two >= 30);
}

/// Dense `B^-1 a_j`.
fn transformed(model: &Model, core: &SimplexCore, col: Col) -> IndexVec<Position, f64> {
    let column = core.extract_col(model, col).expect("column");
    core.solve_ftran(&column).expect("ftran")
}

#[test]
fn steepest_edge_weights_stay_exact() {
    for lp in [
        mixed_lp(20, 60, true),
        mixed_lp(15, 30, false),
        assignment_lp(8),
    ] {
        let mut deepest = 0;
        drive(&lp, policy(PricingMode::SteepestEdge), |engine| {
            deepest = deepest.max(engine.control.tallies().primal_pivots);
            for (col, status) in engine.core.state().partition().col_status().iter() {
                if status.is_basic() {
                    continue;
                }
                let alpha = transformed(&lp, engine.core, col);
                let exact = 1.0 + alpha.iter().map(|(_, a)| a * a).sum::<f64>();
                let stored = engine.col_weights.weight(col).expect("weight");
                assert!(
                    (stored - exact).abs() <= 1e-8 * exact,
                    "{col:?} after {deepest} pivots: {stored} vs {exact}"
                );
            }
        });
        assert!(deepest >= 8, "only {deepest} pivots");
    }
}

/// Copies the Devex state, failing for other rules.
fn devex(weights: &ColWeights) -> (IndexVec<Col, f64>, BitSet<Col>, u32) {
    let ColWeights::Devex {
        weights,
        framework,
        updates,
    } = weights
    else {
        panic!("not Devex");
    };
    (weights.clone(), framework.clone(), *updates)
}

#[test]
fn devex_updates_follow_the_pivot_row_and_reset() {
    let lp = mixed_lp(30, 80, true);
    let mut previous: Option<(SimplexCore, ColWeights)> = None;
    let (mut raised, mut resets) = (0_u32, 0_u32);
    drive(&lp, policy(PricingMode::Devex), |engine| {
        let partition = engine.core.state().partition();
        let last = previous.replace((engine.core.clone(), engine.col_weights.clone()));
        let Some((old_core, old_weights)) = last else {
            return;
        };
        let old_partition = old_core.state().partition();
        let exchange = partition
            .basic_cols()
            .iter()
            .find_map(|(pos, &col)| (old_partition.basic_col(pos) != Some(col)).then_some(pos));
        let (weights, framework, updates) = devex(&engine.col_weights);
        let (old, old_framework, old_updates) = devex(&old_weights);
        let Some(pos) = exchange else {
            assert_eq!(updates, old_updates);
            return;
        };
        if updates == 0 {
            resets += 1;
            for (col, status) in partition.col_status().iter() {
                assert_eq!(framework.contains(col), status.is_nonbasic());
                assert!((weights.get(col).expect("w") - 1.0).abs() < 1e-15);
            }
            return;
        }
        assert_eq!(updates, old_updates + 1);
        let entering = partition.basic_col(pos).expect("entering");
        let leaving = old_partition.basic_col(pos).expect("leaving");
        let alpha_q = transformed(&lp, &old_core, entering);
        let pivot = *alpha_q.get(pos).expect("pivot");
        let mut reference = f64::from(u8::from(old_framework.contains(entering)));
        for (slot, alpha) in alpha_q.iter() {
            if old_framework.contains(old_partition.basic_col(slot).expect("basic")) {
                reference += alpha * alpha;
            }
        }
        let reference = milp_core::util::f64_max(reference, 1e-4);
        for (col, status) in old_partition.col_status().iter() {
            if status.is_basic() || col == entering {
                continue;
            }
            let ratio = transformed(&lp, &old_core, col).get(pos).expect("a") / pivot;
            let before = *old.get(col).expect("w");
            let expected = milp_core::util::f64_max(before, ratio * ratio * reference);
            raised += u32::from(expected > before);
            let stored = *weights.get(col).expect("w");
            assert!((stored - expected).abs() <= 1e-7 * expected);
        }
        let expected = milp_core::util::f64_max(reference / (pivot * pivot), 1.0);
        let stored = *weights.get(leaving).expect("w");
        assert!((stored - expected).abs() <= 1e-7 * expected);
    });
    assert!(raised > 20, "only {raised} weights grew");
    assert!(resets > 0, "framework never reset");
}

#[test]
fn devex_reset_is_due_by_age_or_growth() {
    let mut weights = ColWeights::new(PricingMode::Devex, 3);
    let mut row: Scattered<Col> = Scattered::new(3);
    row.set(Col::new(0), 2.0).expect("a0");
    row.set(Col::new(1), 6.0).expect("a1");
    let mut exchange = Exchange {
        entering: Col::new(0),
        leaving: Col::new(2),
        alpha: 2.0,
    };
    for update in 1..=DEFAULT_DEVEX_RESET_PERIOD {
        let due = weights
            .update_devex(exchange, 1.0, &row, 1e-4)
            .expect("update");
        assert_eq!(due, update == DEFAULT_DEVEX_RESET_PERIOD);
    }
    assert!((weights.weight(Col::new(1)).expect("w1") - 9.0).abs() < 1e-12);

    let mut weights = ColWeights::new(PricingMode::Devex, 3);
    exchange.alpha = 1e-4;
    assert!(
        weights
            .update_devex(exchange, 1.0, &row, 1e-4)
            .expect("update")
    );
}

#[test]
fn dantzig_allocates_no_edge_storage() {
    let lp = beale();
    let mut core = SimplexCore::new(&lp, policy(PricingMode::Dantzig)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    assert!(matches!(engine.col_weights, ColWeights::Dantzig));
    assert!(engine.edge_rho.is_empty() && engine.edge_dots.is_empty());
}

#[test]
fn entering_column_never_passes_its_opposite_bound() {
    let lp = model(
        ObjSense::Maximize,
        &[((Some(0), Some(3)), 1)],
        &[((None, Some(3)), &[1])],
    );
    let unscaled = SimplexPolicy::default().with_scaling(ScalingMode::Off);
    let mut core = SimplexCore::new(&lp, unscaled).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    let slack = logical_col(1, Row::new(0)).expect("slack");
    let entering = engine.select_entering().expect("price").expect("entering");
    engine.transform_entering(entering.col).expect("ftran");

    // The row blocks at 3 + 2e-8, inside the relaxed limit but beyond the width.
    engine
        .bounds
        .shift(slack, BoundSide::Upper, 3.0 + 2e-8)
        .expect("shift");
    let StepChoice::Flip { travel } = engine.ratio_test(entering).expect("ratio") else {
        panic!("expected a bound flip");
    };
    assert!((travel - 3.0).abs() < 1e-15);

    // A row blocking clearly earlier still pivots.
    engine
        .bounds
        .shift(slack, BoundSide::Upper, 2.0)
        .expect("shift");
    let StepChoice::Pivot(blocking) = engine.ratio_test(entering).expect("ratio") else {
        panic!("expected a pivot");
    };
    assert!((blocking.step - 2.0).abs() < 1e-15);

    let (outcome, core, tallies) = run(&lp, unscaled);
    assert!(matches!(outcome, PhaseOutcome::Optimal));
    assert_eq!(tallies.primal_pivots, 0);
    let x = structural_col(Var::new(0));
    assert_eq!(core.state().partition().status(x), Some(Status::AtUpper));
    assert!((core.state().primal().get(x).expect("x") - 3.0).abs() < 1e-15);
}

#[test]
fn non_finite_reduced_cost_is_an_error() {
    let lp = beale();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
        engine.start().expect("start");
        engine.core.state_mut().reduced_costs_mut().fill(7, 1.0);
        *engine
            .core
            .state_mut()
            .reduced_costs_mut()
            .get_mut(Col::new(3))
            .expect("rc") = bad;
        assert_eq!(
            engine.advance().expect_err("must fail"),
            Error::NumericalFailure {
                stage: "primal_rc_nan"
            }
        );
    }
}

#[test]
fn violation_signs_respect_the_tolerance() {
    let lp = model(ObjSense::Minimize, &[((Some(1), Some(4)), 0)], &[]);
    let core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut bounds = WorkBounds::default();
    bounds.load(&core).expect("load");
    let col = Col::new(0);
    for (x, sign) in [(0.5, -1.0), (1.0 - 1e-9, 0.0), (4.0, 0.0), (4.5, 1.0)] {
        let found: f64 = bounds.violation_sign(col, x, 1e-7).expect("sign");
        assert!((found - sign).abs() < 1e-15);
    }
}

#[test]
fn limits_stop_the_solve() {
    let lp = mixed_lp(20, 60, true);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock_a = clock();
    let mut control = RunControl::new(&mut clock_a).with_iteration_limit(Some(3));
    let outcome = solve_primal(&lp, &mut core, &mut control).expect("solve");
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::IterationLimit)
    ));
    assert_eq!(control.tallies().iterations, 3);
    assert!(core.state().verify_dimensions().is_ok());

    let capped = SimplexPolicy::default().with_max_iterations(Some(2));
    let (outcome, _, tallies) = run(&lp, capped);
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::IterationLimit)
    ));
    assert_eq!(tallies.iterations, 2);

    // A zero cap stops before any factorization.
    let capped = SimplexPolicy::default().with_max_iterations(Some(0));
    let (outcome, _, tallies) = run(&lp, capped);
    assert!(matches!(
        outcome,
        PhaseOutcome::Stopped(StopKind::IterationLimit)
    ));
    assert_eq!((tallies.iterations, tallies.refactorizations), (0, 0));

    for cap in [0, 1] {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock_b = clock();
        let mut control = RunControl::new(&mut clock_b).with_stop(StopCap::new(Work::new(cap)));
        let outcome = solve_primal(&lp, &mut core, &mut control).expect("solve");
        assert!(matches!(
            outcome,
            PhaseOutcome::Stopped(StopKind::WorkLimit)
        ));
        assert_eq!(control.tallies().iterations, 0);
    }
}

#[test]
fn frequent_refactorization_reaches_the_same_optimum() {
    let lp = mixed_lp(20, 60, true);
    let (outcome, core, _) = run(&lp, SimplexPolicy::default());
    let expected = certify(&lp, &outcome, &core).expect("optimal");
    let limits = RefactorLimits {
        max_etas: 2,
        max_fill_ratio: FiniteF64::new(1.5).expect("ratio"),
    };
    let eager = SimplexPolicy::default()
        .with_refactor(limits)
        .expect("policy");
    let (outcome, core, tallies) = run(&lp, eager);
    let value = certify(&lp, &outcome, &core).expect("optimal");
    assert!((value - expected).abs() < 1e-6);
    assert!(core.recompute_count() <= tallies.refactorizations * 2 + 6);
}

#[test]
fn restart_resets_basis_weights_and_counters() {
    let lp = mixed_lp(12, 24, true);
    for mode in MODES {
        let (outcome, core, _) = run(&lp, policy(mode));
        let expected = certify(&lp, &outcome, &core).expect("optimal");
        let mut core = SimplexCore::new(&lp, policy(mode)).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
        engine.start().expect("start");
        for _ in 0..4 {
            assert!(engine.advance().expect("advance").is_none());
        }
        engine.restart_from_logical().expect("restart");
        assert_eq!(engine.loop_state.singular_retries, 1);
        for (_, &col) in engine.core.state().partition().basic_cols().iter() {
            assert!(col.index() >= lp.var_count());
        }
        for var in lp.bounds().keys() {
            let col = structural_col(var);
            let expected = match mode {
                PricingMode::Dantzig | PricingMode::Devex => 1.0,
                PricingMode::SteepestEdge => {
                    let alpha = transformed(&lp, engine.core, col);
                    1.0 + alpha.iter().map(|(_, a)| a * a).sum::<f64>()
                }
            };
            let weight = engine.col_weights.weight(col).expect("weight");
            assert!((weight - expected).abs() <= 1e-12 * expected);
        }
        let outcome = engine.run().expect("run");
        let value = certify(&lp, &outcome, &core).expect("optimal");
        assert!((value - expected).abs() < 1e-6);
    }
}

#[test]
fn singular_warm_basis_restarts_from_logicals() {
    // Columns 0 and 1 are parallel, so a basis holding both is singular.
    let open = (Some(0), None);
    let lp = model(
        ObjSense::Maximize,
        &[(open, 1), (open, 1)],
        &[((None, Some(4)), &[1, 1]), ((None, Some(8)), &[2, 2])],
    );
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    for idx in 0..2 {
        core.state_mut()
            .partition_mut()
            .pivot(Position::new(idx), Col::new(idx), Status::AtUpper)
            .expect("swap");
    }
    let mut exhausted = core.clone();
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_primal(&lp, &mut core, &mut control).expect("solve");
    let value = certify(&lp, &outcome, &core).expect("optimal");
    assert!((value - 4.0).abs() < 1e-9);

    // With no restarts left the same breakdown is reported, not retried.
    let mut engine = PrimalEngine::new(&lp, &mut exhausted, &mut control).expect("engine");
    engine.loop_state.singular_retries = MAX_SINGULAR_RETRIES;
    assert!(matches!(engine.run(), Ok(PhaseOutcome::NumericalLimit)));
}

#[test]
fn stalling_triggers_perturbation_then_bland() {
    let lp = beale();
    for (stall, perturbed, bland) in [
        (0, false, false),
        (STALL_PERTURB - 1, true, false),
        (STALL_BLAND - 1, false, true),
    ] {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
        engine.start().expect("start");
        // The first step of this model is degenerate.
        engine.loop_state.stall_count = stall;
        assert!(engine.advance().expect("advance").is_none());
        assert_eq!(engine.bounds.is_perturbed(), perturbed);
        assert_eq!(engine.loop_state.is_bland, bland);
    }
}

/// Degenerate at the origin, with a free column and rows unbounded below.
///
/// Maximizes `2f + y` over `f <= y`, `2y <= 3f`, and `f + y <= 10`: 15 at `f = y = 5`.
fn free_degenerate() -> Model {
    model(
        ObjSense::Maximize,
        &[((None, None), 2), ((Some(0), None), 1)],
        &[
            ((None, Some(0)), &[1, -1]),
            ((None, Some(0)), &[-3, 2]),
            ((None, Some(10)), &[1, 1]),
        ],
    )
}

#[test]
fn stall_perturbation_keeps_unbounded_sides() {
    let lp = free_degenerate();
    let unscaled = policy(PricingMode::Dantzig).with_scaling(ScalingMode::Off);
    let mut core = SimplexCore::new(&lp, unscaled).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    engine.loop_state.stall_count = STALL_PERTURB - 1;
    // The free column enters on a zero step and is basic when the bounds are widened.
    assert!(engine.advance().expect("advance").is_none());
    assert!(engine.bounds.is_perturbed());
    let state = engine.core.state();
    assert!(state.partition().is_basic(structural_col(Var::new(0))));
    assert_eq!((engine.phase, engine.infeasible_count), (Phase::Phase2, 0));
    for (col, x) in state.primal().iter() {
        assert!(x.is_finite());
        assert!(state.reduced_costs().get(col).expect("rc").is_finite());
        let exact = state.col_bounds(col).expect("bounds");
        let lower = engine.bounds.endpoint(col, BoundSide::Lower).expect("lo");
        let upper = engine.bounds.endpoint(col, BoundSide::Upper).expect("up");
        assert!(!lower.is_nan() && !upper.is_nan());
        assert_eq!(lower.is_finite(), exact.lower().is_finite());
        assert_eq!(upper.is_finite(), exact.upper().is_finite());
    }
    let outcome = engine.run().expect("run");
    let value = certify(&lp, &outcome, &core).expect("optimal");
    assert!((value - 15.0).abs() < 1e-6);
}

#[test]
fn shifted_bound_allows_perturbation_and_is_cleared_before_the_outcome() {
    let lp = free_degenerate();
    let slack = logical_col(lp.var_count(), Row::new(2)).expect("slack");
    for stall in [0, STALL_PERTURB - 1] {
        let unscaled = SimplexPolicy::default().with_scaling(ScalingMode::Off);
        let mut core = SimplexCore::new(&lp, unscaled).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
        engine.start().expect("start");
        assert!(engine.is_fresh());
        // Large enough to change the optimum if it survived.
        engine
            .bounds
            .shift(slack, BoundSide::Upper, 10.5)
            .expect("shift");
        assert!(engine.bounds.is_modified() && !engine.bounds.is_perturbed());
        assert!(!engine.is_fresh());
        engine.loop_state.stall_count = stall;
        assert!(engine.advance().expect("advance").is_none());
        assert_eq!(engine.bounds.is_perturbed(), stall > 0);
        let outcome = loop {
            if let Some(outcome) = engine.advance().expect("advance") {
                break outcome;
            }
        };
        assert!(!engine.bounds.is_modified());
        let value = certify(&lp, &outcome, &core).expect("optimal");
        assert!((value - 15.0).abs() < 1e-6);
    }
}

#[test]
fn underflowing_pivot_square_keeps_weights_finite() {
    let mut row: Scattered<Col> = Scattered::new(3);
    row.set(Col::new(0), 1e-200).expect("a0");
    row.set(Col::new(1), 1.0).expect("a1");
    let mut dots: Scattered<Col> = Scattered::new(3);
    dots.set(Col::new(1), 1.0).expect("dot");
    let exchange = Exchange {
        entering: Col::new(0),
        leaving: Col::new(2),
        alpha: 1e-200,
    };
    let mut edge = ColWeights::new(PricingMode::SteepestEdge, 3);
    edge.update_steepest_edge(exchange, 1.0, &row, &dots, 1e-4)
        .expect("update");
    for idx in 0..3 {
        assert!(edge.weight(Col::new(idx)).expect("weight").is_finite());
    }
    let mut devex = ColWeights::new(PricingMode::Devex, 3);
    let due = devex
        .update_devex(exchange, 1.0, &row, 1e-4)
        .expect("update");
    assert!(due);
    assert!(devex.weight(Col::new(2)).expect("weight").is_finite());
}

#[test]
fn overflowing_score_stays_eligible() {
    let lp = beale();
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    let col = Col::new(1);
    *engine
        .core
        .state_mut()
        .reduced_costs_mut()
        .get_mut(col)
        .expect("rc") = -1e200;
    let entering = engine.select_entering().expect("price").expect("entering");
    assert_eq!(entering.col, col);
}

#[test]
fn unreliable_pivot_is_refused_without_side_effects() {
    let lp = beale();
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = PrimalEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.start().expect("start");
    let entering = engine.select_entering().expect("price").expect("entering");
    engine.transform_entering(entering.col).expect("ftran");
    let StepChoice::Pivot(blocking) = engine.ratio_test(entering).expect("ratio") else {
        panic!("expected a pivot");
    };
    let before = engine.core.state().partition().clone();
    let alpha = engine.alpha_col.get(blocking.pos).expect("alpha");
    engine
        .alpha_col
        .set(blocking.pos, alpha * 1.5)
        .expect("corrupt");
    engine.pivot(entering, blocking).expect("refused");
    assert_eq!(engine.core.state().partition(), &before);
    assert_eq!(engine.control.tallies().primal_pivots, 0);
    assert!(engine.rejected.contains(entering.col));
    // A rejected column blocks any claim of optimality.
    assert!(matches!(
        engine.conclude(),
        Ok(PhaseOutcome::NumericalLimit)
    ));
}

#[test]
fn repeated_solves_are_identical() {
    let lp = mixed_lp(20, 60, true);
    for mode in MODES {
        let (_, first, tallies) = run(&lp, policy(mode));
        let (_, second, again) = run(&lp, policy(mode));
        assert_eq!(tallies, again);
        assert_eq!(first.state().partition(), second.state().partition());
        for (col, x) in first.state().primal().iter() {
            let other = second.state().primal().get(col).expect("x");
            assert!(x.total_cmp(other).is_eq());
        }
    }
}

#[test]
fn entering_direction_selects_the_target_side() {
    let mut entering = EnteringCol {
        col: Col::new(0),
        sign: 1.0,
        rc: -1.0,
    };
    assert_eq!(entering.target_side(), BoundSide::Upper);
    entering.sign = -1.0;
    assert_eq!(entering.target_side(), BoundSide::Lower);
}

fn any_range() -> impl Strategy<Value = Range> {
    (0_u8..6, -6_i64..6, 0_i64..9).prop_map(|(kind, lo, width)| match kind {
        0 => (Some(lo), None),
        1 => (None, Some(lo)),
        2 => (None, None),
        3 => (Some(lo), Some(lo)),
        _ => (Some(lo), Some(lo + width)),
    })
}

fn any_model() -> impl Strategy<Value = Model> {
    (1_usize..7, 0_usize..7).prop_flat_map(|(cols, rows)| {
        (
            any::<bool>(),
            prop::collection::vec((any_range(), -5_i64..6), cols),
            prop::collection::vec((any_range(), prop::collection::vec(-4_i64..5, cols)), rows),
        )
            .prop_map(|(maximize, cols, rows)| {
                let sense = if maximize {
                    ObjSense::Maximize
                } else {
                    ObjSense::Minimize
                };
                let views: Vec<(Range, &[i64])> =
                    rows.iter().map(|(r, c)| (*r, c.as_slice())).collect();
                model(sense, &cols, &views)
            })
    })
}

proptest! {
    #[test]
    fn outcomes_are_certified_and_agree_across_pricing_rules(lp in any_model()) {
        let mut objectives = Vec::new();
        let mut infeasible = 0;
        for mode in MODES {
            for scaling in [ScalingMode::Off, ScalingMode::Equilibrate] {
                let (outcome, core, _) = run(&lp, policy(mode).with_scaling(scaling));
                prop_assert!(core.state().verify_dimensions().is_ok());
                objectives.extend(certify(&lp, &outcome, &core));
                infeasible += u32::from(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
            }
        }
        // Every rule reaches the same kind of outcome with the same value.
        prop_assert!(objectives.is_empty() || objectives.len() == 6);
        prop_assert!(infeasible == 0 || infeasible == 6);
        if let Some(first) = objectives.first() {
            for value in &objectives {
                prop_assert!((value - first).abs() <= 1e-5 * (1.0 + first.abs()));
            }
        }
    }
}
