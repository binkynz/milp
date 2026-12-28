use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{IndexVec, Key};
use milp_core::rng::DeterministicRng;
use milp_core::util::i64_to_f64;
use milp_exact::value::Value;
use proptest::prelude::*;

use super::{ScanMeter, pricing, solve_sifting};
use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::dual::solve_dual;
use crate::engine::kernel::SolveEnv;
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, Iterate, ScaledCosts, SimplexWorkspace, structural_col,
};
use crate::error::Error;
use crate::model::Model;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{LpCol, LpRow};

const SCALING_MODES: [ScalingMode; 2] = [ScalingMode::Off, ScalingMode::Equilibrate];

type Column = (Interval<i64>, i64, Vec<i64>);

fn at_least(lo: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Unbounded).expect("lower")
}

fn at_most(hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Finite(hi)).expect("upper")
}

fn between(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("range")
}

fn model(sense: ObjSense, rows: &[Interval<i64>], cols: &[Column]) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let rows: Vec<LpRow> = rows
        .iter()
        .map(|&bounds| builder.add_row(bounds).expect("row"))
        .collect();
    for (bounds, cost, coeffs) in cols {
        let entries: Vec<(LpRow, i64)> = rows.iter().copied().zip(coeffs.iter().copied()).collect();
        let _ = builder
            .add_col_with_entries(*bounds, *cost, &entries)
            .expect("column");
    }
    builder.build().expect("model")
}

fn policy(scaling: ScalingMode) -> SimplexPolicy {
    SimplexPolicy::default().with_scaling(scaling)
}

fn clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn col(idx: usize) -> LpCol {
    LpCol::new(u32::try_from(idx).expect("col"))
}

fn rational(value: f64) -> Value {
    crate::solve::test_reconstruct_f64(value, 1_000_000_000, 1e-12).expect("rational")
}

fn exact_ray<K: Key>(ray: &IndexVec<K, f64>) -> Vec<(K, Value)> {
    assert!(ray.iter().any(|(_, v)| *v != 0.0), "ray must be nonzero");
    ray.iter().map(|(key, &v)| (key, rational(v))).collect()
}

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

    fn run_sifting(
        &mut self,
        model: &Model,
        policy: &SimplexPolicy,
        control: &mut RunControl<'_>,
    ) -> PhaseOutcome {
        let mut state = EngineState {
            basis: std::mem::replace(
                &mut self.basis,
                Basis::new_logical(WorkingView::from_model(model), policy.numerics()).expect("b"),
            ),
            iterate: std::mem::replace(
                &mut self.iterate,
                Iterate {
                    primal: IndexVec::new(),
                    dual: IndexVec::new(),
                    reduced_costs: IndexVec::new(),
                },
            ),
        };
        let env = SolveEnv::new(
            WorkingView::from_model(model),
            &self.scaling,
            &self.lp,
            policy.numerics(),
            policy.pricing(),
            &self.costs,
        );
        let out = solve_sifting(env, &mut state, &mut self.ws, control).expect("sifting");
        self.basis = state.basis;
        self.iterate = state.iterate;
        out
    }

    fn run_dual(
        &mut self,
        model: &Model,
        policy: &SimplexPolicy,
        control: &mut RunControl<'_>,
    ) -> PhaseOutcome {
        let mut state = EngineState {
            basis: std::mem::replace(
                &mut self.basis,
                Basis::new_logical(WorkingView::from_model(model), policy.numerics()).expect("b"),
            ),
            iterate: std::mem::replace(
                &mut self.iterate,
                Iterate {
                    primal: IndexVec::new(),
                    dual: IndexVec::new(),
                    reduced_costs: IndexVec::new(),
                },
            ),
        };
        let env = SolveEnv::new(
            WorkingView::from_model(model),
            &self.scaling,
            &self.lp,
            policy.numerics(),
            policy.pricing(),
            &self.costs,
        );
        let out = solve_dual(env, &mut state, &mut self.ws, control).expect("dual");
        self.basis = state.basis;
        self.iterate = state.iterate;
        out
    }
}

fn certify_optimal(model: &Model, b: &Bundle) -> Value {
    let primal = IndexVec::try_from_iter(model.bounds().keys().map(|c| {
        let scaled = *b.iterate.primal.get(structural_col(c)).expect("x");
        rational(b.scaling.unscale_primal(c, scaled).expect("unscale"))
    }))
    .expect("primal");
    let dual = IndexVec::try_from_iter(
        b.iterate
            .dual
            .iter()
            .map(|(row, &y)| rational(b.scaling.unscale_dual(row, y).expect("unscale"))),
    )
    .expect("dual");
    OptimalityCertificate::verify(model, primal, dual)
        .expect("optimality certificate")
        .objective()
        .as_value()
        .expect("small")
}

fn certify_ray(model: &Model, ray: &IndexVec<LpCol, f64>) {
    let cone = |bounds: &Interval<i64>| {
        let side = |end: &Endpoint<i64>| end.map(|_| 0);
        Interval::new(side(bounds.lower()), side(bounds.upper())).expect("cone")
    };
    let mut builder = Model::builder().with_sense(model.sense());
    for (_, bounds) in model.row_bounds().iter() {
        let _ = builder.add_row(cone(bounds)).expect("row");
    }
    for (c, bounds) in model.bounds().iter() {
        let (rows, coeffs) = model.col(c).expect("column");
        let entries: Vec<(LpRow, i64)> = rows.iter().copied().zip(coeffs.iter().copied()).collect();
        let cost = model.obj_coeff(c).expect("cost");
        let _ = builder
            .add_col_with_entries(cone(bounds), cost, &entries)
            .expect("column");
    }
    let recession = builder.build().expect("recession cone");
    let origin: IndexVec<LpCol, Value> =
        IndexVec::try_from_iter(model.bounds().keys().map(|_| Value::ZERO)).expect("origin");
    let _ = UnboundedRayCertificate::verify(&recession, &origin, &exact_ray(ray)).expect("ray");
}

fn certify(model: &Model, b: &Bundle, outcome: &PhaseOutcome) {
    b.basis.partition().verify().expect("bijection");
    match outcome {
        PhaseOutcome::Optimal => {
            let _ = certify_optimal(model, b);
        }
        PhaseOutcome::PrimalInfeasible { farkas } => {
            let _ = FarkasCertificate::verify(model, &exact_ray(farkas)).expect("farkas");
        }
        PhaseOutcome::DualInfeasible { ray } => certify_ray(model, ray),
        PhaseOutcome::Stopped(_) | PhaseOutcome::NumericalLimit => {
            panic!("expected a terminal status, got {outcome:?}")
        }
    }
}

fn hidden_optimum(sense: ObjSense) -> Model {
    let sign = match sense {
        ObjSense::Minimize => 1,
        ObjSense::Maximize => -1,
    };
    let mut cols: Vec<Column> = (0..30)
        .map(|j| {
            let coeffs = if j % 2 == 0 { vec![1, 0] } else { vec![0, 1] };
            (at_least(0), sign * 2, coeffs)
        })
        .collect();
    cols.push((at_least(0), sign * 9, vec![4, 4]));
    cols.push((at_least(0), sign * 10, vec![3, 5]));
    model(sense, &[at_least(16), at_least(24)], &cols)
}

fn hidden_feasibility(reach: i64) -> Model {
    let mut cols: Vec<Column> = (0..30).map(|_| (between(0, 1), 1, vec![1, 0])).collect();
    cols.push((between(0, reach), 100, vec![1, 0]));
    cols.push((between(0, reach), 100, vec![0, 1]));
    model(
        ObjSense::Minimize,
        &[Interval::point(40), at_least(5)],
        &cols,
    )
}

fn covering(seed: u64, row_count: usize, var_count: usize) -> Model {
    let mut rng = DeterministicRng::new(seed);
    let mut draw = |hi: u64| i64::try_from(rng.next_bounded(hi)).expect("draw");
    let rows: Vec<Interval<i64>> = (0..row_count).map(|_| at_least(20 + draw(50))).collect();
    let cols: Vec<Column> = (0..var_count)
        .map(|_| {
            let strength = 1 + draw(12);
            let coeffs = (0..row_count)
                .map(|_| if draw(3) == 0 { strength + draw(4) } else { 0 })
                .collect();
            (at_least(0), 3 * strength + draw(9), coeffs)
        })
        .collect();
    model(ObjSense::Minimize, &rows, &cols)
}

fn objective(model: &Model, b: &Bundle) -> f64 {
    model.obj().iter().fold(0.0, |acc, (c, &cost)| {
        let x = *b.iterate.primal.get(structural_col(c)).expect("x");
        acc + i64_to_f64(cost) * b.scaling.unscale_primal(c, x).expect("unscale")
    })
}

#[test]
fn optimal_farkas_and_unbounded_columns_outside_seed_are_handled() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let lp = hidden_optimum(sense);
        for scaling in SCALING_MODES {
            let p = policy(scaling);
            let mut b = Bundle::new(&lp, &p);
            let mut clock = clock();
            let mut control = RunControl::new(&mut clock);
            let outcome = b.run_sifting(&lp, &p, &mut control);
            assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
            let expected = match sense {
                ObjSense::Minimize => 49,
                ObjSense::Maximize => -49,
            };
            assert_eq!(certify_optimal(&lp, &b), Value::from_i64(expected));
        }
    }

    let feas = hidden_feasibility(50);
    let infeas = hidden_feasibility(4);
    for scaling in SCALING_MODES {
        let p = policy(scaling);
        let mut b = Bundle::new(&feas, &p);
        let outcome = b.run_sifting(&feas, &p, &mut RunControl::new(&mut clock()));
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert_eq!(certify_optimal(&feas, &b), Value::from_i64(30 + 1000 + 500));

        let mut b2 = Bundle::new(&infeas, &p);
        let outcome2 = b2.run_sifting(&infeas, &p, &mut RunControl::new(&mut clock()));
        assert!(matches!(outcome2, PhaseOutcome::PrimalInfeasible { .. }));
        certify(&infeas, &b2, &outcome2);
    }

    for (sense, sign) in [(ObjSense::Minimize, 1), (ObjSense::Maximize, -1)] {
        let mut cols: Vec<Column> = (0..20)
            .map(|_| (between(0, 3), sign * -9, vec![1, 1]))
            .collect();
        cols.push((at_least(0), sign * -2, vec![1, 0]));
        cols.push((at_least(0), sign, vec![-1, 0]));
        let lp = model(sense, &[at_most(10), at_most(90)], &cols);
        for scaling in SCALING_MODES {
            let p = policy(scaling);
            let mut b = Bundle::new(&lp, &p);
            let outcome = b.run_sifting(&lp, &p, &mut RunControl::new(&mut clock()));
            let PhaseOutcome::DualInfeasible { ray } = outcome else {
                panic!("expected DualInfeasible, got {outcome:?}");
            };
            assert!(*ray.get(col(20)).expect("entry") > 0.0);
            assert!(*ray.get(col(21)).expect("entry") > 0.0);
        }
    }
}

#[test]
fn wide_purge_narrow_limits_and_determinism() {
    let p = SimplexPolicy::default();
    let wide = covering(23, 16, 1500);
    let mut b = Bundle::new(&wide, &p);
    let outcome = b.run_sifting(&wide, &p, &mut RunControl::new(&mut clock()));
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");

    let mut direct = Bundle::new(&wide, &p);
    let _ = direct.run_dual(&wide, &p, &mut RunControl::new(&mut clock()));
    let gap = objective(&wide, &b) - objective(&wide, &direct);
    assert!(gap.abs() < 1e-6, "objectives differ by {gap}");

    let narrow = model(
        ObjSense::Minimize,
        &[at_least(3), at_least(4)],
        &[(at_least(0), 2, vec![1, 1]), (at_least(0), 4, vec![1, 3])],
    );
    let mut nb = Bundle::new(&narrow, &p);
    let no = nb.run_sifting(&narrow, &p, &mut RunControl::new(&mut clock()));
    assert!(matches!(no, PhaseOutcome::Optimal));
    assert_eq!(certify_optimal(&narrow, &nb), Value::from_i64(7));

    // Stop caps propagate cleanly.
    let small = covering(5, 8, 200);
    let mut sb = Bundle::new(&small, &p);
    let mut c = clock();
    let mut control = RunControl::new(&mut c).with_stop(StopCap::new(Work::new(1)));
    let stopped = sb.run_sifting(&small, &p, &mut control);
    assert!(matches!(
        stopped,
        PhaseOutcome::Stopped(StopKind::WorkLimit)
    ));

    // Determinism.
    let run_once = || {
        let mut db = Bundle::new(&small, &p);
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let _ = db.run_sifting(&small, &p, &mut control);
        (
            db.basis.partition().clone(),
            *control.tallies(),
            control.elapsed(),
        )
    };
    assert_eq!(run_once(), run_once());
}

#[test]
fn canceling_large_terms_do_not_mask_a_violation() {
    const LARGE: i64 = 100_000_000;
    let mut cols: Vec<Column> = (0..10).map(|_| (at_least(0), -5, vec![1, 1])).collect();
    cols.push((at_least(0), -1, vec![LARGE, -LARGE]));
    let lp = model(ObjSense::Minimize, &[at_most(9), at_most(9)], &cols);
    let p = policy(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &p);
    let mut active = milp_core::index::BitSet::new(u32::try_from(lp.var_count()).expect("vars"));
    for idx in 0..10 {
        let _ = active.insert(col(idx));
    }
    *b.iterate
        .reduced_costs
        .get_mut(structural_col(col(10)))
        .expect("rc") = -1.0;
    let mut priced = Vec::new();
    let mut meter = ScanMeter(0);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let env = SolveEnv::new(
        WorkingView::from_model(&lp),
        &b.scaling,
        &b.lp,
        p.numerics(),
        p.pricing(),
        &b.costs,
    );
    let state = EngineState {
        basis: b.basis,
        iterate: b.iterate,
    };
    let mut batch = pricing::PriceBatch {
        limit: 8,
        out: &mut priced,
        pending_ops: &mut meter,
    };
    let stop =
        pricing::price_inactive(env, &state, &active, &mut batch, &mut control).expect("price");
    assert!(stop.is_none());
    let hidden = priced.iter().find(|cand| cand.col == col(10));
    let score = hidden.expect("violated column").score;
    assert!((score - 1.0).abs() < 1e-12, "{score}");
}

#[test]
fn a_ray_with_a_tiny_unbounded_entry_is_not_a_proof() {
    let mut cols: Vec<Column> = (0..10)
        .map(|_| (between(0, 1), 1, vec![100_000_000]))
        .collect();
    cols.push((at_least(0), 100, vec![1]));
    let lp = model(ObjSense::Minimize, &[at_least(2_000_000_000)], &cols);
    let p = policy(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &p);
    let mut active = milp_core::index::BitSet::new(u32::try_from(lp.var_count()).expect("vars"));
    for idx in 0..10 {
        let _ = active.insert(col(idx));
    }
    // Below unnormalized pricing tolerance on col(10), yet strictly positive.
    let mut farkas: IndexVec<LpRow, f64> = IndexVec::constant(lp.row_count(), 1e-8);
    farkas.as_mut_slice().fill(1e-8);
    let mut priced = Vec::new();
    let mut meter = ScanMeter(0);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let env = SolveEnv::new(
        WorkingView::from_model(&lp),
        &b.scaling,
        &b.lp,
        p.numerics(),
        p.pricing(),
        &b.costs,
    );
    let state = EngineState {
        basis: b.basis,
        iterate: b.iterate,
    };
    let mut batch = pricing::PriceBatch {
        limit: 8,
        out: &mut priced,
        pending_ops: &mut meter,
    };
    let stop =
        pricing::price_farkas_inactive(env, &state, &farkas, &active, &mut batch, &mut control)
            .expect("farkas price");
    assert!(stop.is_none());
    // Normalized Farkas pricing detects the violation on the unbounded column.
    assert!(priced.iter().any(|cand| cand.col == col(10)));

    b.basis = state.basis;
    b.iterate = state.iterate;
    let outcome = b.run_sifting(&lp, &p, &mut RunControl::new(&mut clock()));
    assert!(
        !matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
        "{outcome:?}"
    );
    assert_eq!(b.basis.partition().row_count(), lp.row_count());
    assert_eq!(
        b.basis.partition().col_count(),
        lp.var_count() + lp.row_count()
    );
}

#[test]
fn a_ray_whose_large_bounds_cancel_is_not_a_proof() {
    const LARGE: i64 = 8_000_000_000_000_000_000;
    const STRONG: i64 = 100_080_000_000_000;
    // Feasible at (LARGE, 0, STRONG), so no Farkas ray may claim infeasibility.
    let cols: Vec<Column> = vec![
        (between(0, LARGE), 0, vec![1, 0]),
        (between(0, 1), 0, vec![-1_000_800, STRONG]),
        (between(0, 100_090_000_000_000), 0, vec![0, 1]),
    ];
    let rows = [at_least(LARGE), at_least(STRONG)];
    let lp = model(ObjSense::Minimize, &rows, &cols);
    let p = policy(ScalingMode::Off);
    let mut b = Bundle::new(&lp, &p);
    let outcome = b.run_sifting(&lp, &p, &mut RunControl::new(&mut clock()));
    assert!(
        !matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
        "{outcome:?}"
    );
    assert_eq!(b.basis.partition().row_count(), lp.row_count());
}

#[test]
fn non_finite_duals_are_a_recoverable_failure() {
    let lp = hidden_optimum(ObjSense::Minimize);
    let p = SimplexPolicy::default();
    let b = Bundle::new(&lp, &p);
    let active = milp_core::index::BitSet::new(u32::try_from(lp.var_count()).expect("vars"));
    let mut priced = Vec::new();
    let mut meter = ScanMeter(0);
    let mut c = clock();
    let mut control = RunControl::new(&mut c);
    let env = SolveEnv::new(
        WorkingView::from_model(&lp),
        &b.scaling,
        &b.lp,
        p.numerics(),
        p.pricing(),
        &b.costs,
    );
    let mut state = EngineState {
        basis: b.basis,
        iterate: b.iterate,
    };
    for value in [f64::NAN, f64::INFINITY] {
        let farkas: IndexVec<LpRow, f64> = IndexVec::constant(lp.row_count(), value);
        let mut batch = pricing::PriceBatch {
            limit: 8,
            out: &mut priced,
            pending_ops: &mut meter,
        };
        let err =
            pricing::price_farkas_inactive(env, &state, &farkas, &active, &mut batch, &mut control)
                .expect_err("non-finite dual");
        assert!(matches!(err, Error::NumericalFailure { .. }), "{err:?}");

        state.iterate.reduced_costs.as_mut_slice().fill(value);
        let err = pricing::price_inactive(env, &state, &active, &mut batch, &mut control)
            .expect_err("non-finite reduced cost");
        assert!(matches!(err, Error::NumericalFailure { .. }), "{err:?}");
    }
}

fn arbitrary_bounds() -> impl Strategy<Value = Interval<i64>> {
    prop_oneof![
        4 => (-4_i64..=4).prop_map(at_least),
        2 => (-4_i64..=4).prop_map(at_most),
        4 => (-4_i64..=4, 0_i64..=6).prop_map(|(lo, len)| between(lo, lo + len)),
        1 => Just(Interval::unbounded()),
    ]
}

fn arbitrary_column(row_count: usize) -> impl Strategy<Value = Column> {
    let coeff = prop_oneof![2 => Just(0_i64), 3 => -5_i64..=5];
    let line = prop::collection::vec(coeff, row_count);
    (arbitrary_bounds(), 0_i64..=9, 0_u32..60, line).prop_map(|(bounds, size, twist, coeffs)| {
        let agreeing = match (bounds.lower().is_finite(), bounds.upper().is_finite()) {
            (true, true) => size - 4,
            (true, false) => size,
            (false, true) => -size,
            (false, false) => 0,
        };
        let cost = if twist == 0 { -agreeing } else { agreeing };
        (bounds, cost, coeffs)
    })
}

fn arbitrary_wide_lp() -> impl Strategy<Value = Model> {
    (0_usize..=4, any::<bool>()).prop_flat_map(|(row_count, maximize)| {
        (
            prop::collection::vec(arbitrary_bounds(), row_count),
            prop::collection::vec(arbitrary_column(row_count), 9..=40),
        )
            .prop_map(move |(rows, mut cols)| {
                if maximize {
                    for (_, cost, _) in &mut cols {
                        *cost = -*cost;
                    }
                    return model(ObjSense::Maximize, &rows, &cols);
                }
                model(ObjSense::Minimize, &rows, &cols)
            })
    })
}

proptest! {
    #[test]
    fn covering_models_match_the_dual_simplex(
        seed in any::<u64>(),
        row_count in 1_usize..=12,
        extra in 1_usize..=150,
    ) {
        let lp = covering(seed, row_count, 2 * row_count + 8 + extra);
        let p = SimplexPolicy::default();
        let mut c = clock();
        let mut control = RunControl::new(&mut c);
        let mut direct = Bundle::new(&lp, &p);
        let expected = direct.run_dual(&lp, &p, &mut control);
        let mut b = Bundle::new(&lp, &p);
        let outcome = b.run_sifting(&lp, &p, &mut control);
        prop_assert_eq!(
            std::mem::discriminant(&outcome),
            std::mem::discriminant(&expected)
        );
        prop_assert_eq!(b.basis.partition().row_count(), lp.row_count());
        prop_assert_eq!(
            b.basis.partition().col_count(),
            lp.var_count() + lp.row_count()
        );
        if matches!(outcome, PhaseOutcome::Optimal) {
            let best = objective(&lp, &direct);
            let gap = objective(&lp, &b) - best;
            prop_assert!(gap.abs() <= 1e-6 * (1.0 + best.abs()), "gap {}", gap);
        }
    }

    #[test]
    fn wide_models_match_the_dual_simplex(lp in arbitrary_wide_lp(), scale in any::<bool>()) {
        let p = policy(if scale { ScalingMode::Equilibrate } else { ScalingMode::Off });
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut direct = Bundle::new(&lp, &p);
        let expected = direct.run_dual(&lp, &p, &mut control);
        let mut b = Bundle::new(&lp, &p);
        let outcome = b.run_sifting(&lp, &p, &mut control);
        certify(&lp, &b, &outcome);
        match (&outcome, &expected) {
            (PhaseOutcome::Optimal, PhaseOutcome::Optimal) => {
                prop_assert_eq!(certify_optimal(&lp, &b), certify_optimal(&lp, &direct));
            }
            (
                PhaseOutcome::PrimalInfeasible { .. } | PhaseOutcome::DualInfeasible { .. },
                PhaseOutcome::PrimalInfeasible { .. } | PhaseOutcome::DualInfeasible { .. },
            ) => {}
            _ => prop_assert!(false, "{outcome:?} against {expected:?}"),
        }
    }
}
