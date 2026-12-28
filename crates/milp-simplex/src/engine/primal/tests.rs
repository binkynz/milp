use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::rng::DeterministicRng;
use milp_core::sparse::Scattered;
use milp_core::units::GeOneF64;
use milp_core::util::i64_to_f64;
use proptest::prelude::*;

use super::ratio::StepChoice;
use super::weights::{ColWeights, Exchange};
use super::{Engine, EnteringCol, Phase, solve_primal};
use crate::counter::{RunControl, StopKind, Tallies};
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::kernel::{
    DEFAULT_DEVEX_RESET_PERIOD, SolveEnv, WeightUpdate, WorkingOverlay, extract_col_sparse,
};
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, Iterate, ScaledCosts, SimplexWorkspace, Status, logical_col, structural_col,
};
use crate::model::Model;
use crate::policy::{PricingMode, RefactorLimits, ScalingMode, SimplexPolicy};
use crate::slot::{Col, LpCol, LpRow, Position};

const MODES: [PricingMode; 3] = [
    PricingMode::Dantzig,
    PricingMode::Devex,
    PricingMode::SteepestEdge,
];

type Range = (Option<i64>, Option<i64>);

fn interval((lower, upper): Range) -> Interval<i64> {
    Interval::new(
        lower.map_or(Endpoint::Unbounded, Endpoint::Finite),
        upper.map_or(Endpoint::Unbounded, Endpoint::Finite),
    )
    .expect("interval")
}

fn model(sense: ObjSense, cols: &[(Range, i64)], rows: &[(Range, &[i64])]) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let handles: Vec<LpCol> = cols
        .iter()
        .map(|&(range, obj)| builder.add_var(interval(range), obj).expect("col"))
        .collect();
    for &(range, coeffs) in rows {
        let entries: Vec<(LpCol, i64)> = handles
            .iter()
            .copied()
            .zip(coeffs.iter().copied())
            .collect();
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
}

fn run(model: &Model, policy: SimplexPolicy) -> (PhaseOutcome, Bundle, Tallies) {
    let mut b = Bundle::new(model, &policy);
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_primal(
        SolveEnv::new(
            WorkingView::from_model(model),
            &b.scaling,
            &b.lp,
            policy.numerics(),
            policy.pricing(),
            &b.costs,
        ),
        &mut b.state,
        &mut b.ws,
        &mut control,
    )
    .expect("solve");
    (outcome, b, control.finish())
}

fn point(model: &Model, b: &Bundle) -> IndexVec<LpCol, f64> {
    IndexVec::try_from_iter(model.bounds().keys().map(|col| {
        let scaled = *b.state.iterate.primal.get(structural_col(col)).expect("x");
        b.scaling.unscale_primal(col, scaled).expect("unscale")
    }))
    .expect("point")
}

fn dot(cols: &[LpCol], coeffs: &[i64], x: &IndexVec<LpCol, f64>) -> f64 {
    cols.iter()
        .zip(coeffs)
        .map(|(&col, &coeff)| i64_to_f64(coeff) * x.get(col).expect("x"))
        .sum()
}

fn objective(model: &Model, x: &IndexVec<LpCol, f64>) -> f64 {
    model
        .obj()
        .iter()
        .map(|(col, &c)| i64_to_f64(c) * x.get(col).expect("x"))
        .sum()
}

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

fn dual_bound(model: &Model, y: &IndexVec<LpRow, f64>, with_costs: bool) -> f64 {
    let mut total = 0.0;
    for (row, range) in model.row_bounds().iter() {
        total += support(*y.get(row).expect("y"), range);
    }
    for (col, range) in model.bounds().iter() {
        let (rows, coeffs) = model.col(col).expect("col");
        let mut r = if with_costs {
            i64_to_f64(model.min_obj_coeff(col).expect("cost"))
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

fn certify(model: &Model, outcome: &PhaseOutcome, b: &Bundle) -> Option<f64> {
    match outcome {
        PhaseOutcome::Optimal => {
            let x = point(model, b);
            for (col, range) in model.bounds().iter() {
                assert!(holds(range, *x.get(col).expect("x")), "{col:?} infeasible");
            }
            for (row, range) in model.row_bounds().iter() {
                let (cols, coeffs) = model.row(row).expect("row");
                assert!(holds(range, dot(cols, coeffs, &x)), "{row:?} infeasible");
            }
            let y: IndexVec<LpRow, f64> = IndexVec::try_from_iter(
                b.state
                    .iterate
                    .dual
                    .iter()
                    .map(|(row, &s)| b.scaling.unscale_dual(row, s).expect("unscale")),
            )
            .expect("y");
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
            for (col, range) in model.bounds().iter() {
                assert!(recedes(range, *ray.get(col).expect("ray")));
            }
            for (row, range) in model.row_bounds().iter() {
                let (cols, coeffs) = model.row(row).expect("row");
                assert!(recedes(range, dot(cols, coeffs, ray)));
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
        let (outcome, bundle, _) = run(model, policy(mode));
        let value = certify(model, &outcome, &bundle)
            .unwrap_or_else(|| panic!("{mode:?} returned {outcome:?}"));
        assert!((value - expected).abs() < 1e-6, "{mode:?}: {value}");
    }
}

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
fn textbook_optimum_and_mixed_bounds() {
    let rows: [(Range, &[i64]); 3] = [
        ((None, Some(4)), &[1, 0]),
        ((None, Some(12)), &[0, 2]),
        ((None, Some(18)), &[3, 2]),
    ];
    let free_above = (Some(0), None);
    assert_optimal(
        &model(
            ObjSense::Maximize,
            &[(free_above, 3), (free_above, 5)],
            &rows,
        ),
        36.0,
    );
    assert_optimal(
        &model(
            ObjSense::Minimize,
            &[(free_above, -3), (free_above, -5)],
            &rows,
        ),
        -36.0,
    );

    let mixed = model(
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
    assert_optimal(&mixed, 2.0);
}

#[test]
fn phase_one_infeasible_unbounded_and_edge_models() {
    let p1 = model(
        ObjSense::Minimize,
        &[((Some(0), None), 2), ((Some(0), None), 3)],
        &[((Some(10), None), &[1, 1]), ((Some(12), None), &[1, 2])],
    );
    assert_optimal(&p1, 22.0);

    let inf = model(
        ObjSense::Maximize,
        &[((Some(0), None), 7), ((Some(0), None), -4)],
        &[((None, Some(1)), &[2, 1]), ((Some(3), None), &[1, 1])],
    );
    for mode in MODES {
        let (outcome, bundle, _) = run(&inf, policy(mode));
        assert!(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
        certify(&inf, &outcome, &bundle);
    }

    for sense in [ObjSense::Maximize, ObjSense::Minimize] {
        let cost = match sense {
            ObjSense::Maximize => 1,
            ObjSense::Minimize => -1,
        };
        let unb = model(
            sense,
            &[((Some(0), None), cost), ((Some(0), None), 0)],
            &[((None, Some(8)), &[4, -16])],
        );
        for mode in MODES {
            let (outcome, bundle, _) = run(&unb, policy(mode));
            assert!(matches!(outcome, PhaseOutcome::DualInfeasible { .. }));
            certify(&unb, &outcome, &bundle);
        }
    }

    assert_optimal(
        &model(
            ObjSense::Maximize,
            &[((Some(-2), Some(5)), 3), ((Some(-2), Some(5)), -1)],
            &[],
        ),
        17.0,
    );
    assert_optimal(
        &model(
            ObjSense::Maximize,
            &[((Some(0), Some(4)), 1)],
            &[((Some(-1), Some(1)), &[0])],
        ),
        4.0,
    );
}

#[test]
fn cycling_and_singular_warm_basis_recover() {
    assert_optimal(&beale(), -5.0);
    for mode in MODES {
        let unscaled = policy(mode).with_scaling(ScalingMode::Off);
        let (outcome, bundle, _) = run(&beale(), unscaled);
        let value = certify(&beale(), &outcome, &bundle).expect("optimal");
        assert!((value + 5.0).abs() < 1e-6);
    }

    // Singular warm basis triggers refactorize_or_repair and reaches optimum.
    let open = (Some(0), None);
    let lp = model(
        ObjSense::Maximize,
        &[(open, 1), (open, 1)],
        &[((None, Some(4)), &[1, 1]), ((None, Some(8)), &[2, 2])],
    );
    let p = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &p);
    let mut part = b.state.basis.partition().clone();
    for idx in 0..2 {
        part.pivot(Position::new(idx), Col::new(idx), Status::AtUpper)
            .expect("swap");
    }
    b.state.basis = Basis::from_partition(part, p.numerics());
    let exhausted_basis = b.state.basis.clone();
    let exhausted_iterate = b.state.iterate.clone();
    let mut exhausted_ws = b.ws.clone();
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_primal(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            p.numerics(),
            p.pricing(),
            &b.costs,
        ),
        &mut b.state,
        &mut b.ws,
        &mut control,
    )
    .expect("solve");
    let value = certify(&lp, &outcome, &b).expect("optimal");
    assert!((value - 4.0).abs() < 1e-9);

    // With no retries left the same breakdown is reported, not retried.
    let mut exhausted_state = EngineState {
        basis: exhausted_basis,
        iterate: exhausted_iterate,
    };
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            p.numerics(),
            p.pricing(),
            &b.costs,
        ),
        &mut exhausted_state,
        &mut control,
    )
    .expect("engine");
    for _ in 0..3 {
        assert!(engine.progress.begin_retry());
    }
    assert!(matches!(
        engine.run(&mut exhausted_ws),
        Ok(PhaseOutcome::NumericalLimit)
    ));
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

fn drive(lp: &Model, p: SimplexPolicy, mut check: impl FnMut(&Engine<'_, '_>)) -> PhaseOutcome {
    let mut b = Bundle::new(lp, &p);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(lp),
            &b.scaling,
            &b.lp,
            p.numerics(),
            p.pricing(),
            &b.costs,
        ),
        &mut b.state,
        &mut control,
    )
    .expect("engine");
    engine.start(&mut b.ws).expect("start");
    loop {
        check(&engine);
        if let Some(outcome) = engine.advance(&mut b.ws).expect("advance") {
            return outcome;
        }
    }
}

fn transformed(
    lp: &Model,
    scaling: &Scaling,
    basis: &Basis,
    numerics: &crate::policy::Numerics,
    col: Col,
) -> IndexVec<Position, f64> {
    let mut spike = Scattered::new(u32::try_from(lp.row_count()).expect("rows"));
    extract_col_sparse(lp, scaling, col, &mut spike).expect("column");
    let mut alpha = Scattered::new(u32::try_from(lp.row_count()).expect("rows"));
    let mut work = IndexVec::constant(lp.row_count(), 0.0);
    let mut dfs = crate::engine::factor::DfsScratch::default();
    basis
        .ftran_sparse_with(
            &spike,
            &mut alpha,
            &mut work,
            numerics.zero_tol().get(),
            &mut dfs,
        )
        .expect("ftran");
    let mut out = IndexVec::constant(lp.row_count(), 0.0);
    for &pos in alpha.touched() {
        *out.get_mut(pos).expect("pos") = alpha.get(pos).expect("val");
    }
    out
}

#[test]
fn degenerate_assignment_agrees_across_pricing_rules() {
    let lp = assignment_lp(14);
    let values = MODES.map(|mode| {
        let (outcome, bundle, _) = run(&lp, policy(mode));
        certify(&lp, &outcome, &bundle).expect("optimal")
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
            assert!(
                engine
                    .state
                    .iterate
                    .max_primal_residual(lp, engine.env.scaling)
                    < 1e-8
            );
            let fresh_basis = engine.state.basis.clone();
            let fresh_iterate = engine.state.iterate.clone();
            let mut fresh_ws = SimplexWorkspace::for_model(lp).expect("ws");
            let mut c = clock();
            let mut control = RunControl::new(&mut c);
            let mut fresh_state = EngineState {
                basis: fresh_basis,
                iterate: fresh_iterate,
            };
            let mut check = Engine::new(
                SolveEnv::new(
                    engine.env.view,
                    engine.env.scaling,
                    engine.env.lp,
                    engine.env.numerics,
                    mode,
                    engine.env.costs,
                ),
                &mut fresh_state,
                &mut control,
            )
            .expect("engine");
            check.scratch.overlay.clone_from(&engine.scratch.overlay);
            check.rebuild(&mut fresh_ws).expect("rebuild");
            // Once the violations are gone the Phase I duals are abandoned.
            if engine.objective.phase != check.objective.phase {
                assert_eq!(engine.objective.infeasible_count(), 0);
                return;
            }
            match engine.objective.phase {
                Phase::Phase1 { .. } => phase_one += 1,
                Phase::Phase2 => phase_two += 1,
            }
            assert_eq!(
                engine.objective.infeasible_count(),
                check.objective.infeasible_count()
            );
            for (col, status) in check.state.basis.partition().col_status().iter() {
                let dx = engine.state.iterate.primal.get(col).expect("x")
                    - check.state.iterate.primal.get(col).expect("x");
                assert!(dx.abs() < 1e-8, "{col:?} primal drift {dx}");
                if status.is_nonbasic() {
                    let drift = engine.state.iterate.reduced_costs.get(col).expect("rc")
                        - check.state.iterate.reduced_costs.get(col).expect("rc");
                    assert!(drift.abs() < 1e-8, "{col:?} dual drift {drift}");
                }
            }
            for (row, y) in check.state.iterate.dual.iter() {
                assert!((engine.state.iterate.dual.get(row).expect("y") - y).abs() < 1e-8);
            }
        });
    }
    assert!(phase_one >= 30 && phase_two >= 30);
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
            for (col, status) in engine.state.basis.partition().col_status().iter() {
                if status.is_basic() {
                    continue;
                }
                let alpha = transformed(
                    &lp,
                    engine.env.scaling,
                    &engine.state.basis,
                    engine.env.numerics,
                    col,
                );
                let exact = 1.0 + alpha.iter().map(|(_, a)| a * a).sum::<f64>();
                let stored = engine.weights.weight(col);
                assert!(
                    (stored - exact).abs() <= 1e-8 * exact,
                    "{col:?} after {deepest} pivots: {stored} vs {exact}"
                );
            }
        });
        assert!(deepest >= 8, "only {deepest} pivots");
    }
}

#[test]
fn devex_updates_follow_the_pivot_row_and_reset() {
    let lp = mixed_lp(30, 80, true);
    let mut previous: Option<(Basis, ColWeights)> = None;
    let (mut raised, mut resets) = (0_u32, 0_u32);
    drive(&lp, policy(PricingMode::Devex), |engine| {
        let partition = engine.state.basis.partition();
        let last = previous.replace((engine.state.basis.clone(), engine.weights.clone()));
        let Some((old_basis, old_weights)) = last else {
            return;
        };
        let old_partition = old_basis.partition();
        let exchange = partition
            .basic_cols()
            .iter()
            .find_map(|(pos, &col)| (old_partition.basic_col(pos) != Some(col)).then_some(pos));
        let ColWeights::Devex {
            weights,
            framework,
            updates,
        } = &engine.weights
        else {
            panic!("expected devex weights");
        };
        let ColWeights::Devex {
            weights: old,
            framework: old_framework,
            updates: old_updates,
        } = &old_weights
        else {
            panic!("expected devex weights");
        };
        let Some(pos) = exchange else {
            assert_eq!(updates, old_updates);
            return;
        };
        if *updates == 0 {
            resets += 1;
            for (col, status) in partition.col_status().iter() {
                assert_eq!(framework.contains(col), status.is_nonbasic());
                assert!((weights.get(col) - 1.0).abs() < 1e-15);
            }
            return;
        }
        assert_eq!(*updates, old_updates + 1);
        let entering = partition.basic_col(pos).expect("entering");
        let leaving = old_partition.basic_col(pos).expect("leaving");
        let alpha_q = transformed(
            &lp,
            engine.env.scaling,
            &old_basis,
            engine.env.numerics,
            entering,
        );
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
            let ratio = *transformed(
                &lp,
                engine.env.scaling,
                &old_basis,
                engine.env.numerics,
                col,
            )
            .get(pos)
            .expect("a")
                / pivot;
            let before = old.get(col);
            let expected = milp_core::util::f64_max(before, ratio * ratio * reference);
            raised += u32::from(expected > before);
            let stored = weights.get(col);
            assert!((stored - expected).abs() <= 1e-7 * expected);
        }
        let expected = milp_core::util::f64_max(reference / (pivot * pivot), 1.0);
        let stored = weights.get(leaving);
        assert!((stored - expected).abs() <= 1e-7 * expected);
    });
    assert!(raised > 20, "only {raised} weights grew");
    assert!(resets == 0 || DEFAULT_DEVEX_RESET_PERIOD <= 500);
}

#[test]
fn stall_perturbation_keeps_unbounded_sides() {
    let lp = free_degenerate();
    let unscaled = policy(PricingMode::Dantzig).with_scaling(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &unscaled);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let outcome = {
        let mut engine = Engine::new(
            SolveEnv::new(
                WorkingView::from_model(&lp),
                &b.scaling,
                &b.lp,
                unscaled.numerics(),
                unscaled.pricing(),
                &b.costs,
            ),
            &mut b.state,
            &mut control,
        )
        .expect("engine");
        engine.start(&mut b.ws).expect("start");
        for _ in 0..29 {
            engine.progress.record_pivot(0.0, 1e-12);
        }
        assert!(engine.advance(&mut b.ws).expect("advance").is_none());
        assert!(engine.scratch.overlay.is_perturbed());
        assert!(
            engine
                .state
                .basis
                .partition()
                .is_basic(structural_col(LpCol::new(0)))
        );
        assert_eq!(
            (engine.objective.phase, engine.objective.infeasible_count()),
            (Phase::Phase2, 0)
        );
        for (col, x) in engine.state.iterate.primal.iter() {
            assert!(x.is_finite());
            assert!(
                engine
                    .state
                    .iterate
                    .reduced_costs
                    .get(col)
                    .expect("rc")
                    .is_finite()
            );
            let exact = engine.env.view.ext_col_bounds(col).expect("bounds");
            let lower = engine
                .scratch
                .overlay
                .endpoint(engine.env.lp, col, BoundSide::Lower)
                .expect("lo");
            let upper = engine
                .scratch
                .overlay
                .endpoint(engine.env.lp, col, BoundSide::Upper)
                .expect("up");
            assert!(!lower.is_nan() && !upper.is_nan());
            assert_eq!(lower.is_finite(), exact.lower().is_finite());
            assert_eq!(upper.is_finite(), exact.upper().is_finite());
        }
        engine.run(&mut b.ws).expect("run")
    };
    let value = certify(&lp, &outcome, &b).expect("optimal");
    assert!((value - 15.0).abs() < 1e-6);
}

#[test]
fn shifted_bound_allows_perturbation_and_is_cleared_before_the_outcome() {
    let lp = free_degenerate();
    let slack = logical_col(lp.var_count(), LpRow::new(2)).expect("slack");
    for stall in [0_u32, 29] {
        let unscaled = SimplexPolicy::default().with_scaling(ScalingMode::Off);
        let mut b = Bundle::new(&lp, &unscaled);
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let outcome = {
            let mut engine = Engine::new(
                SolveEnv::new(
                    WorkingView::from_model(&lp),
                    &b.scaling,
                    &b.lp,
                    unscaled.numerics(),
                    unscaled.pricing(),
                    &b.costs,
                ),
                &mut b.state,
                &mut control,
            )
            .expect("engine");
            engine.start(&mut b.ws).expect("start");
            assert!(engine.is_fresh());
            engine
                .scratch
                .overlay
                .shift(engine.env.lp, slack, BoundSide::Upper, 10.5)
                .expect("shift");
            assert!(engine.scratch.overlay.is_modified() && !engine.scratch.overlay.is_perturbed());
            assert!(!engine.is_fresh());
            for _ in 0..stall {
                engine.progress.record_pivot(0.0, 1e-12);
            }
            assert!(engine.advance(&mut b.ws).expect("advance").is_none());
            assert_eq!(engine.scratch.overlay.is_perturbed(), stall > 0);
            let outcome = loop {
                if let Some(outcome) = engine.advance(&mut b.ws).expect("advance") {
                    break outcome;
                }
            };
            assert!(!engine.scratch.overlay.is_modified());
            outcome
        };
        let value = certify(&lp, &outcome, &b).expect("optimal");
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
        leaving: Col::new(2),
        alpha: 1e-200,
    };
    let mut edge = ColWeights::new(PricingMode::SteepestEdge, 3, 3, 1e-4);
    if let ColWeights::SteepestEdge { edge_dots, .. } = &mut edge {
        *edge_dots = dots;
    }
    let status = edge
        .update_steepest_edge(exchange, 1.0, &row)
        .expect("update");
    assert_eq!(status, WeightUpdate::ResetRequired);
    for idx in 0..3 {
        assert!(edge.weight(Col::new(idx)).is_finite());
    }
    let mut devex = ColWeights::new(PricingMode::Devex, 3, 3, 1e-4);
    let due = devex.update_devex(exchange, 1.0, &row).expect("update");
    assert_eq!(due, WeightUpdate::ResetRequired);
    assert!(devex.weight(Col::new(2)).is_finite());
}

#[test]
fn overflowing_score_stays_eligible() {
    let lp = beale();
    let p = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &p);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            p.numerics(),
            p.pricing(),
            &b.costs,
        ),
        &mut b.state,
        &mut control,
    )
    .expect("engine");
    engine.start(&mut b.ws).expect("start");
    let col = Col::new(1);
    *engine.state.iterate.reduced_costs.get_mut(col).expect("rc") = -1e200;
    let entering = engine.select_entering().expect("price").expect("entering");
    assert_eq!(entering.col, col);
}

#[test]
fn unreliable_pivot_is_refused_without_side_effects() {
    let lp = beale();
    let p = SimplexPolicy::default();
    let mut b = Bundle::new(&lp, &p);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let mut engine = Engine::new(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            p.numerics(),
            p.pricing(),
            &b.costs,
        ),
        &mut b.state,
        &mut control,
    )
    .expect("engine");
    engine.start(&mut b.ws).expect("start");
    let entering = engine.select_entering().expect("price").expect("entering");
    engine
        .transform_entering(entering.col, &mut b.ws)
        .expect("ftran");
    let StepChoice::Pivot(blocking) = engine.ratio_test(entering, &b.ws).expect("ratio") else {
        panic!("expected a pivot");
    };
    let before = engine.state.basis.partition().clone();
    let alpha = b.ws.tableau.alpha.get(blocking.pos).expect("alpha");
    b.ws.tableau
        .alpha
        .set(blocking.pos, alpha * 1.5)
        .expect("corrupt");
    engine
        .pivot(entering, blocking, &mut b.ws)
        .expect("refused");
    assert_eq!(engine.state.basis.partition(), &before);
    assert_eq!(engine.control.tallies().primal_pivots, 0);
    assert!(engine.scratch.rejected.contains(entering.col));
    // A rejected column blocks any claim of optimality.
    assert!(matches!(
        engine.conclude(),
        Ok(PhaseOutcome::NumericalLimit)
    ));
}

#[test]
fn weights_overlay_limits_and_determinism() {
    let lp = mixed_lp(20, 60, true);
    for mode in MODES {
        let (_, first, tallies) = run(&lp, policy(mode));
        let (_, second, again) = run(&lp, policy(mode));
        assert_eq!(tallies, again);
        assert_eq!(
            first.state.basis.partition(),
            second.state.basis.partition()
        );
    }

    let p = SimplexPolicy::default().with_refactor(RefactorLimits::new(
        core::num::NonZeroU32::new(2).expect("nz"),
        GeOneF64::new(1.5).expect("fill"),
    ));
    let (outcome, b, _) = run(&lp, p);
    let _ = certify(&lp, &outcome, &b).expect("optimal");

    // Lazy WorkingOverlay violation signs.
    let box_lp = model(ObjSense::Minimize, &[((Some(1), Some(4)), 0)], &[]);
    let view = WorkingView::from_model(&box_lp);
    let scaling = Scaling::compute(&view, ScalingMode::Off);
    let scaled_lp = ScaledLp::from_view(view, &scaling, SimplexPolicy::default().numerics())
        .expect("scaled lp");
    let overlay = WorkingOverlay::new();
    let col = Col::new(0);
    for (x, sign) in [(0.5, -1.0), (1.0 - 1e-9, 0.0), (4.0, 0.0), (4.5, 1.0)] {
        let found = overlay
            .violation_sign(&scaled_lp, col, x, 1e-7)
            .expect("sign");
        assert!((found - sign).abs() < 1e-15);
    }

    // Devex reset due by age or growth.
    let mut weights = ColWeights::new(PricingMode::Devex, 3, 3, 1e-4);
    let mut row: Scattered<Col> = Scattered::new(3);
    row.set(Col::new(0), 2.0).expect("a0");
    row.set(Col::new(1), 6.0).expect("a1");
    let mut exchange = Exchange {
        leaving: Col::new(2),
        alpha: 2.0,
    };
    for update in 1..=DEFAULT_DEVEX_RESET_PERIOD {
        let due = weights.update_devex(exchange, 1.0, &row).expect("update");
        assert_eq!(
            due,
            if update == DEFAULT_DEVEX_RESET_PERIOD {
                WeightUpdate::ResetRequired
            } else {
                WeightUpdate::Ok
            }
        );
    }
    assert!((weights.weight(Col::new(1)) - 9.0).abs() < 1e-12);
    exchange.alpha = 1e-4;
    assert_eq!(
        weights.update_devex(exchange, 1.0, &row).expect("update"),
        WeightUpdate::ResetRequired
    );

    // Cooperative limits.
    let mut b = Bundle::new(&lp, &SimplexPolicy::default());
    let mut clock = clock();
    let (stopped, iters) = {
        let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(3));
        let stopped = solve_primal(
            SolveEnv::new(
                WorkingView::from_model(&lp),
                &b.scaling,
                &b.lp,
                SimplexPolicy::default().numerics(),
                PricingMode::SteepestEdge,
                &b.costs,
            ),
            &mut b.state,
            &mut b.ws,
            &mut control,
        )
        .expect("solve");
        (stopped, control.tallies().iterations)
    };
    assert!(matches!(
        stopped,
        PhaseOutcome::Stopped(StopKind::IterationLimit)
    ));
    assert_eq!(iters, 3);

    let mut b = Bundle::new(&lp, &SimplexPolicy::default());
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(0)));
    let stopped = solve_primal(
        SolveEnv::new(
            WorkingView::from_model(&lp),
            &b.scaling,
            &b.lp,
            SimplexPolicy::default().numerics(),
            PricingMode::SteepestEdge,
            &b.costs,
        ),
        &mut b.state,
        &mut b.ws,
        &mut control,
    )
    .expect("solve");
    assert!(matches!(
        stopped,
        PhaseOutcome::Stopped(StopKind::WorkLimit)
    ));

    let mut entering = EnteringCol {
        col: Col::new(0),
        sign: 1.0,
        rc: -1.0,
    };
    assert_eq!(entering.target_side(), BoundSide::Upper);
    entering.sign = -1.0;
    assert_eq!(entering.target_side(), BoundSide::Lower);

    // Ensure Position import stays verified.
    assert_eq!(Position::new(0).index(), 0);
    assert!(Status::AtLower.is_nonbasic());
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
                let (outcome, b, _) = run(&lp, policy(mode).with_scaling(scaling));
                prop_assert!(b.state.basis.partition().verify().is_ok());
                objectives.extend(certify(&lp, &outcome, &b));
                infeasible += u32::from(matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }));
            }
        }
        prop_assert!(objectives.is_empty() || objectives.len() == 6);
        prop_assert!(infeasible == 0 || infeasible == 6);
        if let Some(first) = objectives.first() {
            for value in &objectives {
                prop_assert!((value - first).abs() <= 1e-5 * (1.0 + first.abs()));
            }
        }
    }
}
