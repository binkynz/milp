use milp_core::clock::{DetClock, FamilyWeights, StopCap, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::{IndexVec, Key};
use milp_core::rng::DeterministicRng;
use milp_core::util::i64_to_f64;
use milp_exact::value::Value;
use milp_exact::wide::Wide;
use proptest::prelude::*;

use super::pricing::{Candidate, Objective};
use super::warm::WarmBasis;
use super::working::Restriction;
use super::{SiftingEngine, Step, solve_sifting};
use crate::basis::SimplexCore;
use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::dual::solve_dual;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{Row, Var};
use crate::state::{Status, structural_col};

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

/// Builds a model from rows and dense `(bounds, cost, coefficients)` columns.
fn model(sense: ObjSense, rows: &[Interval<i64>], cols: &[Column]) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    let rows: Vec<Row> = rows
        .iter()
        .map(|&bounds| builder.add_row(bounds).expect("row"))
        .collect();
    for (bounds, cost, coeffs) in cols {
        let entries: Vec<(Row, i64)> = rows.iter().copied().zip(coeffs.iter().copied()).collect();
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

fn var(idx: usize) -> Var {
    Var::new(u32::try_from(idx).expect("var"))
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

/// Recovers a ray entry by entry. Its raw entries are ratios of small determinants, which
/// rescaling to a unit largest entry would push beyond rational recovery.
fn exact_ray<K: Key>(ray: &IndexVec<K, f64>) -> Vec<(K, Value)> {
    assert!(ray.iter().any(|(_, v)| *v != 0.0), "ray must be nonzero");
    ray.iter().map(|(key, &v)| (key, rational(v))).collect()
}

fn certify_optimal(model: &Model, core: &SimplexCore) -> Value {
    let primal = model
        .bounds()
        .keys()
        .map(|var| {
            let scaled = core.state().primal().get(structural_col(var));
            rational(core.scaling().unscale_primal(var, *scaled.expect("x")))
        })
        .collect();
    let dual = core
        .state()
        .dual()
        .iter()
        .map(|(row, &y)| rational(core.scaling().unscale_dual(row, y)))
        .collect();
    OptimalityCertificate::verify(model, primal, dual)
        .expect("optimality certificate")
        .objective()
}

/// Checks exactly that `ray` is an improving recession direction, feasible model or not.
fn certify_ray(model: &Model, ray: &IndexVec<Var, f64>) {
    let cone = |bounds: &Interval<i64>| {
        let side = |end: &Endpoint<i64>| end.map(|_| 0);
        Interval::new(side(bounds.lower()), side(bounds.upper())).expect("cone")
    };
    let mut builder = Model::builder().with_sense(model.sense());
    for (_, bounds) in model.row_bounds().iter() {
        let _ = builder.add_row(cone(bounds)).expect("row");
    }
    for (var, bounds) in model.bounds().iter() {
        let (rows, coeffs) = model.col(var).expect("column");
        let entries: Vec<(Row, i64)> = rows.iter().copied().zip(coeffs.iter().copied()).collect();
        let cost = model.obj_coeff(var).expect("cost");
        let _ = builder
            .add_col_with_entries(cone(bounds), cost, &entries)
            .expect("column");
    }
    let recession = builder.build().expect("recession cone");
    let origin: IndexVec<Var, Value> = model.bounds().keys().map(|_| Value::ZERO).collect();
    let _ = UnboundedRayCertificate::verify(&recession, &origin, &exact_ray(ray)).expect("ray");
}

/// Checks that `core` holds a consistent factorized basis of the whole of `model`.
fn assert_full_dimension(model: &Model, core: &SimplexCore) {
    let state = core.state();
    assert_eq!(state.var_count(), model.var_count());
    assert_eq!(state.row_count(), model.row_count());
    assert_eq!(state.col_count(), model.var_count() + model.row_count());
    state.verify_dimensions().expect("consistent state");
    assert_eq!(core.scaling().var_count(), model.var_count());
}

fn assert_resumable(model: &Model, core: &SimplexCore) {
    assert_full_dimension(model, core);
    assert!(core.max_primal_residual(model) < 1e-6);
    for (col, status) in core.state().partition().col_status().iter() {
        let (lower, upper) = core
            .state()
            .scaled_col_bounds(col, core.scaling())
            .expect("bounds");
        let bound = match status {
            Status::AtLower | Status::Fixed => lower.expect("lower"),
            Status::AtUpper => upper.expect("upper"),
            Status::SuperBasic => 0.0,
            Status::Basic { .. } => continue,
        };
        let x = *core.state().primal().get(col).expect("x");
        assert!((x - bound).abs() < 1e-12, "{col:?} rests at {x}");
    }
}

fn certify(model: &Model, core: &SimplexCore, outcome: &PhaseOutcome) {
    assert_resumable(model, core);
    match outcome {
        PhaseOutcome::Optimal => {
            let _ = certify_optimal(model, core);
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

/// What a sifting solve did, observed between rounds.
#[derive(Debug, Default)]
struct Trace {
    rounds: u32,
    /// Rounds that ended with a Farkas ray and new columns.
    farkas_rounds: u32,
    /// Largest number of structural columns basic at the start of a round after the first.
    carried: u32,
    delegated: bool,
}

/// Runs the engine round by round, checking the core and the warm start each time.
fn trace(model: &Model, core: &mut SimplexCore) -> (PhaseOutcome, Trace) {
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(model, core, &mut control).expect("engine");
    let mut trace = Trace::default();
    let outcome = loop {
        assert_full_dimension(model, engine.core);
        let preview = preview_round(&mut engine, &mut trace);
        let before = engine.active.clone();
        let step = engine.round().expect("round");
        trace.rounds = engine.rounds;
        match step {
            Step::Continue => {
                let warm = engine.warm.as_ref().expect("warm basis");
                assert!(engine.recent.count_ones() > 0, "a round must add columns");
                for var in engine.recent.iter() {
                    assert!(!before.contains(var) && engine.active.contains(var));
                }
                for var in model.bounds().keys().filter(|&var| warm.is_basic(var)) {
                    assert!(engine.active.contains(var), "purged a basic column");
                }
                if matches!(preview, PhaseOutcome::PrimalInfeasible { .. }) {
                    trace.farkas_rounds += 1;
                }
            }
            Step::Finish(outcome) => break outcome,
            Step::Delegate => {
                trace.delegated = true;
                break engine.delegate().expect("delegate");
            }
        }
    };
    certify(model, core, &outcome);
    (outcome, trace)
}

/// Checks the start of the coming round against the carried basis and solves a copy of it.
fn preview_round(engine: &mut SiftingEngine<'_, '_>, trace: &mut Trace) -> PhaseOutcome {
    let Restriction::Ready(restricted) = engine.restrict().expect("restrict") else {
        panic!("restriction must fit");
    };
    let mut sub_core = engine.start_core(&restricted).expect("core");
    sub_core.state().verify_dimensions().expect("sub state");
    if let Some(warm) = &engine.warm {
        let mut basic = 0;
        for (sub_var, &var) in engine.columns.iter() {
            let col = structural_col(sub_var);
            let is_basic = sub_core.state().partition().is_basic(col);
            assert_eq!(is_basic, warm.is_basic(var), "{var:?} was not carried over");
            basic += u32::from(is_basic);
        }
        assert_eq!(basic, warm.structural_count());
        assert!(sub_core.factor().is_some());
        trace.carried = trace.carried.max(basic);
    }
    solve_dual(&restricted, &mut sub_core, engine.control).expect("preview")
}

fn seed_of(model: &Model, scaling: ScalingMode) -> Vec<Var> {
    let mut core = SimplexCore::new(model, policy(scaling)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let engine = SiftingEngine::new(model, &mut core, &mut control).expect("engine");
    engine.active.iter().collect()
}

fn dual_objective(model: &Model, scaling: ScalingMode) -> Value {
    let mut core = SimplexCore::new(model, policy(scaling)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_dual(model, &mut core, &mut control).expect("dual");
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    certify_optimal(model, &core)
}

/// Two covering rows over cheap weak columns, with two strong and dear columns last.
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

#[test]
fn optimal_columns_outside_the_seed_are_priced_in() {
    for sense in [ObjSense::Minimize, ObjSense::Maximize] {
        let lp = hidden_optimum(sense);
        for scaling in SCALING_MODES {
            let seed = seed_of(&lp, scaling);
            assert_eq!(seed.len(), 8);
            assert!(!seed.contains(&var(30)) && !seed.contains(&var(31)));
            let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
            let (outcome, trace) = trace(&lp, &mut core);
            assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
            assert!(!trace.delegated && trace.rounds >= 2, "{trace:?}");
            assert_eq!(trace.carried, 2, "{trace:?}");
            for hidden in [30, 31] {
                assert!(
                    core.state()
                        .partition()
                        .is_basic(structural_col(var(hidden)))
                );
            }
            let expected = match sense {
                ObjSense::Minimize => 49,
                ObjSense::Maximize => -49,
            };
            assert_eq!(certify_optimal(&lp, &core), Value::from_i64(expected));
        }
    }
}

/// Seed columns cannot reach either row; only the dear last columns can.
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

#[test]
fn farkas_pricing_repairs_an_infeasible_working_set() {
    let lp = hidden_feasibility(50);
    for scaling in SCALING_MODES {
        assert!(
            seed_of(&lp, scaling)
                .iter()
                .all(|seeded| seeded.index() < 30)
        );
        let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let (outcome, trace) = trace(&lp, &mut core);
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert!(trace.farkas_rounds >= 2, "{trace:?}");
        assert!(!trace.delegated, "{trace:?}");
        // 30 cheap units, 10 dear ones for the first row, and 5 for the second.
        assert_eq!(
            certify_optimal(&lp, &core),
            Value::from_i64(30 + 1000 + 500)
        );
    }
}

#[test]
fn infeasibility_is_proved_only_after_pricing_every_column() {
    // The last columns help, but not enough.
    let lp = hidden_feasibility(4);
    for scaling in SCALING_MODES {
        let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let (outcome, trace) = trace(&lp, &mut core);
        assert!(
            matches!(outcome, PhaseOutcome::PrimalInfeasible { .. }),
            "{outcome:?}"
        );
        assert!(!trace.delegated && trace.rounds >= 2, "{trace:?}");
    }
}

#[test]
fn unbounded_columns_outside_the_seed_yield_a_full_ray() {
    for (sense, sign) in [(ObjSense::Minimize, 1), (ObjSense::Maximize, -1)] {
        // Boxed columns look best at first. The last two only pay off together.
        let mut cols: Vec<Column> = (0..20)
            .map(|_| (between(0, 3), sign * -9, vec![1, 1]))
            .collect();
        cols.push((at_least(0), sign * -2, vec![1, 0]));
        cols.push((at_least(0), sign, vec![-1, 0]));
        let lp = model(sense, &[at_most(10), at_most(90)], &cols);
        for scaling in SCALING_MODES {
            assert!(
                seed_of(&lp, scaling)
                    .iter()
                    .all(|seeded| seeded.index() < 20)
            );
            let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
            let (outcome, trace) = trace(&lp, &mut core);
            let PhaseOutcome::DualInfeasible { ray } = outcome else {
                panic!("expected a ray, got {outcome:?}");
            };
            assert!(!trace.delegated && trace.rounds >= 2, "{trace:?}");
            assert_eq!(ray.len(), lp.var_count());
            for hidden in [20, 21] {
                assert!(*ray.get(var(hidden)).expect("entry") > 0.0, "{ray:?}");
            }
        }
    }
}

/// Covering model whose cheap columns are weak, so good columns surface over many rounds.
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

fn objective(model: &Model, core: &SimplexCore) -> f64 {
    let primal = core.state().primal();
    model.obj().iter().fold(0.0, |acc, (var, &cost)| {
        let x = *primal.get(structural_col(var)).expect("x");
        acc + i64_to_f64(cost) * core.scaling().unscale_primal(var, x)
    })
}

#[test]
fn long_solves_purge_idle_columns_and_keep_the_basis_warm() {
    for scaling in SCALING_MODES {
        let lp = covering(23, 16, 1500);
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
        let mut purging_rounds = 0;
        let mut carried = 0;
        let outcome = loop {
            let (active, recent) = (engine.active.clone(), engine.recent.clone());
            let purged = engine.purged.count_ones();
            match engine.round().expect("round") {
                Step::Continue => {}
                Step::Finish(outcome) => break outcome,
                Step::Delegate => panic!("sifting must conclude by itself"),
            }
            let warm = engine.warm.as_ref().expect("warm basis");
            carried = carried.max(warm.structural_count());
            if engine.purged.count_ones() == purged {
                continue;
            }
            purging_rounds += 1;
            for var in active.iter().filter(|&var| !engine.active.contains(var)) {
                assert!(!warm.is_basic(var), "purged basic {var:?}");
                assert!(!recent.contains(var), "purged recent {var:?}");
                let (rc, tol) = engine.reduced_cost(var, Objective::Cost).expect("rc");
                assert!(rc.abs() > tol, "purged attractive {var:?}");
            }
        };
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert!(purging_rounds >= 1 && engine.rounds >= 4 && carried >= 6);
        assert!(engine.active.count_ones() < 300);
        assert_resumable(&lp, &core);

        let mut direct = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let _ = solve_dual(&lp, &mut direct, &mut control).expect("dual");
        let gap = objective(&lp, &core) - objective(&lp, &direct);
        assert!(gap.abs() < 1e-6, "objectives differ by {gap}");
    }
}

#[test]
fn purge_never_drops_the_same_column_twice() {
    let lp = covering(3, 2, 200);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    let activate_all = |engine: &mut SiftingEngine<'_, '_>| {
        engine.active.fill_all();
        engine.recent.clear();
        engine.columns = engine.active.iter().collect();
    };
    activate_all(&mut engine);
    engine.purge().expect("purge");
    let dropped = engine.purged.count_ones();
    assert_eq!(dropped, 200 - 32);
    assert_eq!(engine.columns.len(), 32);
    let first_purged = engine.purged.clone();
    activate_all(&mut engine);
    engine.purge().expect("purge");
    assert!(
        first_purged
            .iter()
            .all(|var| { engine.active.contains(var) && engine.columns.as_slice().contains(&var) })
    );
    assert!(engine.active.count_ones() >= dropped);
}

#[test]
fn warm_start_falls_back_when_the_basis_turns_singular() {
    // Column 0 is empty, so a basis holding it is singular.
    let mut cols: Vec<Column> = vec![(at_least(0), 0, vec![0, 0])];
    cols.extend((0..20).map(|_| (at_least(0), 1, vec![1, 2])));
    let lp = model(ObjSense::Minimize, &[at_least(3), at_least(4)], &cols);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let _ = core
        .state_mut()
        .partition_mut()
        .pivot(
            crate::slot::Position::new(0),
            structural_col(var(0)),
            Status::AtLower,
        )
        .expect("pivot");
    {
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
        assert!(
            engine
                .warm
                .as_ref()
                .is_some_and(|warm| warm.is_basic(var(0)))
        );
        let Restriction::Ready(restricted) = engine.restrict().expect("restrict") else {
            panic!("restriction must fit");
        };
        let sub_core = engine.start_core(&restricted).expect("core");
        assert!(sub_core.factor().is_none());
        assert_eq!(
            sub_core.state().partition().basic_cols().as_slice(),
            SimplexCore::new(&restricted, SimplexPolicy::default())
                .expect("fresh")
                .state()
                .partition()
                .basic_cols()
                .as_slice()
        );
        // A singular lift must leave a factorized logical basis, not stale factors.
        assert!(!engine.lift_basis().expect("lift"));
        assert!(engine.core.factor().is_some());
        assert_resumable(&lp, engine.core);
        let logical = (0..2).all(|pos| {
            engine
                .core
                .state()
                .partition()
                .basic_col(crate::slot::Position::new(pos))
                .is_some_and(|col| col.index() >= lp.var_count())
        });
        assert!(logical);
    }
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
    certify(&lp, &core, &outcome);
}

#[test]
fn canceling_large_terms_do_not_mask_a_violation() {
    const LARGE: i64 = 100_000_000;
    let mut cols: Vec<Column> = (0..10).map(|_| (at_least(0), -5, vec![1, 1])).collect();
    cols.push((at_least(0), -1, vec![LARGE, -LARGE]));
    let lp = model(ObjSense::Minimize, &[at_most(9), at_most(9)], &cols);
    let mut core = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    assert!(!engine.active.contains(var(10)));
    engine.multipliers.as_mut_slice().fill(1.0);
    assert!(engine.price(Objective::Cost).expect("price").is_none());
    let hidden = engine.priced.iter().find(|cand| cand.var == var(10));
    let score = hidden.expect("violated column").score;
    assert!((score - 1.0).abs() < 1e-12, "{score}");
}

#[test]
fn pricing_ranks_by_violation_and_respects_the_resting_side() {
    // Eight seeded columns, then one column per resting status.
    let mut cols: Vec<Column> = (0..8).map(|_| (at_least(0), -50, vec![1])).collect();
    cols.push((at_least(0), 3, vec![2]));
    cols.push((at_most(4), -3, vec![-2]));
    cols.push((at_least(0), 3, vec![-2]));
    cols.push((Interval::point(2), 3, vec![9]));
    cols.push((at_least(0), 3, vec![3]));
    let lp = model(ObjSense::Minimize, &[at_least(1)], &cols);
    let mut core = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    engine.multipliers.as_mut_slice().fill(5.0);
    let ranked = |priced: &[Candidate]| -> Vec<usize> {
        priced.iter().map(|cand| cand.var.index()).collect()
    };
    assert!(engine.price(Objective::Cost).expect("price").is_none());
    // Reduced costs: -7, 7, 13, fixed, -12.
    assert_eq!(ranked(&engine.priced), [12, 8, 9]);
    assert!(engine.price(Objective::Farkas).expect("price").is_none());
    // Reduced costs: -10, 10, 10, fixed, -15.
    assert_eq!(ranked(&engine.priced), [12, 8, 9]);

    engine.multipliers.as_mut_slice().fill(f64::NAN);
    assert!(matches!(
        engine.price(Objective::Cost),
        Err(Error::NumericalFailure { .. })
    ));
}

#[test]
fn a_ray_with_a_tiny_unbounded_entry_is_not_a_proof() {
    let mut cols: Vec<Column> = (0..10)
        .map(|_| (between(0, 1), 1, vec![100_000_000]))
        .collect();
    cols.push((at_least(0), 100, vec![1]));
    let lp = model(ObjSense::Minimize, &[at_least(2_000_000_000)], &cols);
    let mut core = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    // Below the pricing tolerance on the unbounded column, yet above zero.
    engine.multipliers.as_mut_slice().fill(1e-8);
    assert!(engine.price(Objective::Farkas).expect("price").is_none());
    assert!(engine.priced.iter().all(|cand| cand.var != var(10)));
    assert!(!engine.is_farkas_proof().expect("proof"));

    let mut control = RunControl::new(&mut clock);
    let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
    // The tiny entry defeats the dual simplex too, but neither may claim infeasibility.
    assert!(
        matches!(outcome, PhaseOutcome::NumericalLimit),
        "{outcome:?}"
    );
    assert_full_dimension(&lp, &core);
}

#[test]
fn a_ray_whose_large_bounds_cancel_is_not_a_proof() {
    const LARGE: i64 = 8_000_000_000_000_000_000;
    const STRONG: i64 = 100_080_000_000_000;
    // Feasible at (LARGE, 0, STRONG).
    let cols: Vec<Column> = vec![
        (between(0, LARGE), 0, vec![1, 0]),
        (between(0, 1), 0, vec![-1_000_800, STRONG]),
        (between(0, 100_090_000_000_000), 0, vec![0, 1]),
    ];
    let rows = [at_least(LARGE), at_least(STRONG)];
    let lp = model(ObjSense::Minimize, &rows, &cols);
    let mut core = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    // The exact total is 100, but the terms of size LARGE absorb the small ones.
    engine
        .multipliers
        .as_mut_slice()
        .copy_from_slice(&[1.0, 1e-8]);
    assert!(matches!(engine.is_farkas_proof(), Ok(false)));
    assert_eq!(engine.pending_ops, 0);
}

#[test]
fn non_finite_duals_are_a_recoverable_failure() {
    let lp = hidden_optimum(ObjSense::Minimize);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut sub_core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    for value in [f64::NAN, f64::INFINITY] {
        sub_core.state_mut().dual_mut().as_mut_slice().fill(value);
        let err = engine.load_duals(&sub_core).expect_err("non-finite dual");
        assert!(SiftingEngine::is_recoverable(err), "{err:?}");
    }
}

#[test]
fn pinned_columns_shift_rows_and_offset_exactly() {
    let mut cols: Vec<Column> = (0..8).map(|_| (at_least(0), -50, vec![1, 0])).collect();
    cols.push((at_least(3), 7, vec![5, -2]));
    cols.push((at_most(-4), -7, vec![1, 6]));
    cols.push((Interval::point(2), 11, vec![0, 1]));
    let lp = model(ObjSense::Minimize, &[between(-9, 30), at_most(40)], &cols);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    let Restriction::Ready(restricted) = engine.restrict().expect("restrict") else {
        panic!("restriction must fit");
    };
    // Pins 3, -4, 2 contribute 11 and -28 to the rows and 71 to the objective.
    assert_eq!(restricted.var_count(), 8);
    assert_eq!(restricted.obj_offset(), 71);
    assert_eq!(
        restricted.row_bounds().as_slice(),
        [between(-20, 19), at_most(68)]
    );
}

#[test]
fn unrepresentable_shifts_delegate_to_the_full_dual() {
    let huge = i64::MAX - 1;
    let cheap =
        |count: usize| -> Vec<Column> { (0..count).map(|_| (at_least(0), 1, vec![1])).collect() };
    let mut row_overflow = cheap(10);
    row_overflow.push((between(4, 9), 50, vec![-huge]));
    let mut offset_overflow = cheap(10);
    offset_overflow.push((Interval::point(3), huge, vec![0]));
    // The shifted bound is exactly `i64::MIN`, which a model rejects.
    let mut minimum = cheap(10);
    minimum.push((Interval::point(1), 50, vec![i64::MAX]));
    for (row, cols) in [
        (at_least(1), row_overflow),
        (at_least(1), offset_overflow),
        (at_least(-1), minimum),
    ] {
        let lp = model(ObjSense::Minimize, &[row], &cols);
        let mut core = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        {
            let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
            assert!(matches!(
                engine.restrict().expect("restrict"),
                Restriction::Overflow
            ));
            assert!(matches!(engine.round().expect("round"), Step::Delegate));
        }
        let mut direct = SimplexCore::new(&lp, policy(ScalingMode::Off)).expect("core");
        let expected = solve_dual(&lp, &mut direct, &mut control).expect("dual");
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        assert_eq!(
            std::mem::discriminant(&outcome),
            std::mem::discriminant(&expected)
        );
        assert_full_dimension(&lp, &core);
    }
}

#[test]
fn mixed_rows_and_columns_match_the_dual_simplex() {
    let mut cols: Vec<Column> = vec![
        (Interval::unbounded(), 1, vec![1, 0, 1]),
        (at_most(5), -1, vec![0, 1, -1]),
        (between(-3, 6), 4, vec![2, 1, 0]),
    ];
    cols.extend((0..30).map(|j| {
        let bounds = if j % 3 == 0 {
            between(1, 4)
        } else {
            at_least(-1)
        };
        (bounds, 3 + j % 7, vec![j % 4, 1 + j % 3, (j % 5) - 2])
    }));
    let rows = [Interval::point(60), between(20, 90), Interval::unbounded()];
    let lp = model(ObjSense::Minimize, &rows, &cols);
    for scaling in SCALING_MODES {
        let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let (outcome, _) = trace(&lp, &mut core);
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert_eq!(certify_optimal(&lp, &core), dual_objective(&lp, scaling));
    }
}

#[test]
fn narrow_and_rowless_models_are_solved() {
    let narrow = model(
        ObjSense::Minimize,
        &[at_least(3), at_least(4)],
        &[(at_least(0), 2, vec![1, 1]), (at_least(0), 4, vec![1, 3])],
    );
    let boxes: Vec<Column> = (0..20).map(|j| (between(-1, 2), j - 10, vec![])).collect();
    let rowless = model(ObjSense::Minimize, &[], &boxes);
    // Costs -10..=9: the negative ones sum to -55 at 2, the others to 45 at -1.
    for (lp, expected) in [(narrow, 7), (rowless, -155)] {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert_eq!(certify_optimal(&lp, &core), Value::from_i64(expected));
    }
}

#[test]
fn working_bounds_come_from_the_core() {
    let lp = hidden_optimum(ObjSense::Minimize);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let first = solve_sifting(&lp, &mut core, &mut control).expect("solve");
    assert!(matches!(first, PhaseOutcome::Optimal), "{first:?}");

    // Cap a hidden column, raise a row, and pin a seeded column away from zero.
    let changes = [(30, between(0, 1)), (0, at_least(2))];
    for (idx, bounds) in changes {
        *core
            .state_mut()
            .bounds_mut()
            .get_mut(var(idx))
            .expect("var") = bounds;
    }
    *core
        .state_mut()
        .row_bounds_mut()
        .get_mut(Row::new(0))
        .expect("row") = at_least(18);
    let (outcome, trace) = {
        let mut updated = lp.clone();
        for (idx, bounds) in changes {
            updated.set_var_bound(var(idx), bounds).expect("var");
        }
        updated
            .set_row_bound(Row::new(0), at_least(18))
            .expect("row");
        let stale = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        assert!(matches!(stale, PhaseOutcome::Optimal), "{stale:?}");
        assert_eq!(
            certify_optimal(&updated, &core),
            dual_objective(&updated, ScalingMode::Equilibrate)
        );
        trace(&updated, &mut core)
    };
    // The incoming basis already holds the answer.
    assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    assert_eq!(trace.rounds, 1);
}

#[test]
fn limits_stop_with_a_full_resumable_core() {
    let lp = covering(5, 8, 200);
    let mut reference = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    let _ = solve_sifting(&lp, &mut reference, &mut control).expect("solve");
    let needed = control.tallies().iterations;
    let total = control.elapsed().get();
    assert!(needed > 8);

    let resume = |mut core: SimplexCore, outcome: &PhaseOutcome, kind: StopKind| {
        assert!(
            matches!(outcome, PhaseOutcome::Stopped(stop) if *stop == kind),
            "{outcome:?}"
        );
        assert_full_dimension(&lp, &core);
        let mut clock = self::clock();
        let mut control = RunControl::new(&mut clock);
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("resume");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
        assert_resumable(&lp, &core);
        let gap = objective(&lp, &core) - objective(&lp, &reference);
        assert!(gap.abs() < 1e-6, "objectives differ by {gap}");
    };
    for limit in 0..needed {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = self::clock();
        let mut control = RunControl::new(&mut clock).with_iteration_limit(Some(limit));
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        assert_eq!(control.tallies().iterations, limit);
        if limit > 0 {
            assert_resumable(&lp, &core);
        }
        resume(core, &outcome, StopKind::IterationLimit);
    }
    for step in 1..20 {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = self::clock();
        let cap = StopCap::new(Work::new(total * step / 20));
        let mut control = RunControl::new(&mut clock).with_stop(cap);
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        resume(core, &outcome, StopKind::WorkLimit);
    }
}

#[test]
fn stops_inside_model_building_and_pricing_are_seen() {
    let lp = covering(9, 10, 3000);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock).with_stop(StopCap::new(Work::new(1)));
    let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
    assert!(matches!(
        engine.restrict().expect("restrict"),
        Restriction::Stopped(StopKind::WorkLimit)
    ));
    assert!(matches!(
        engine.price(Objective::Cost).expect("price"),
        Some(StopKind::WorkLimit)
    ));
    assert!(matches!(
        engine.round().expect("round"),
        Step::Finish(PhaseOutcome::Stopped(StopKind::WorkLimit))
    ));
    assert_full_dimension(&lp, &core);
    assert!(control.elapsed().get() > 0);
}

#[test]
fn errors_leave_the_core_in_full_dimensions() {
    let lp = hidden_optimum(ObjSense::Minimize);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    {
        let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
        assert!(matches!(engine.round().expect("round"), Step::Continue));
        // Dropping a basic column breaks the restricted partition.
        let warm: &WarmBasis = engine.warm.as_ref().expect("warm");
        let basic = lp.bounds().keys().find(|&var| warm.is_basic(var));
        let _ = engine.active.remove(basic.expect("basic column"));
        engine.columns = engine.active.iter().collect();
        assert!(matches!(engine.run(), Err(Error::DimensionMismatch)));
    }
    assert_full_dimension(&lp, &core);
}

#[test]
fn a_wrong_lifted_basis_is_polished() {
    let lp = hidden_optimum(ObjSense::Minimize);
    let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
    let mut clock = clock();
    let mut control = RunControl::new(&mut clock);
    {
        let mut engine = SiftingEngine::new(&lp, &mut core, &mut control).expect("engine");
        // Round one is optimal only for the seed.
        assert!(matches!(engine.round().expect("round"), Step::Continue));
        assert!(engine.lift_basis().expect("lift"));
        assert!(engine.is_primal_feasible().expect("primal"));
        assert!(!engine.is_dual_feasible().expect("dual"));
        for value in [f64::NAN, f64::INFINITY] {
            let col = structural_col(var(0));
            *engine
                .core
                .state_mut()
                .primal_mut()
                .get_mut(col)
                .expect("x") = value;
            assert!(!engine.is_primal_feasible().expect("primal"));
        }
        let outcome = engine.finalize_or_polish().expect("polish");
        assert!(matches!(outcome, PhaseOutcome::Optimal), "{outcome:?}");
    }
    assert_eq!(certify_optimal(&lp, &core), Value::from_i64(49));
}

#[test]
fn identical_inputs_follow_identical_paths() {
    let lp = covering(21, 10, 300);
    let run = || {
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let _ = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        let basis = core.state().partition().clone();
        (basis, *control.tallies(), control.elapsed())
    };
    assert_eq!(run(), run());
}

fn arbitrary_bounds() -> impl Strategy<Value = Interval<i64>> {
    prop_oneof![
        4 => (-4_i64..=4).prop_map(at_least),
        2 => (-4_i64..=4).prop_map(at_most),
        4 => (-4_i64..=4, 0_i64..=6).prop_map(|(lo, len)| between(lo, lo + len)),
        1 => Just(Interval::unbounded()),
    ]
}

/// Column whose cost mostly agrees with its bounds, so that few models are unbounded.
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
    fn wide_models_match_the_dual_simplex(lp in arbitrary_wide_lp(), scale in any::<bool>()) {
        let scaling = if scale { ScalingMode::Equilibrate } else { ScalingMode::Off };
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut direct = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let expected = solve_dual(&lp, &mut direct, &mut control).expect("dual");
        let mut core = SimplexCore::new(&lp, policy(scaling)).expect("core");
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        certify(&lp, &core, &outcome);
        match (&outcome, &expected) {
            (PhaseOutcome::Optimal, PhaseOutcome::Optimal) => {
                prop_assert_eq!(certify_optimal(&lp, &core), certify_optimal(&lp, &direct));
            }
            // A model can be primal and dual infeasible at once; both proofs are certified.
            (
                PhaseOutcome::PrimalInfeasible { .. } | PhaseOutcome::DualInfeasible { .. },
                PhaseOutcome::PrimalInfeasible { .. } | PhaseOutcome::DualInfeasible { .. },
            ) => {}
            _ => prop_assert!(false, "{outcome:?} against {expected:?}"),
        }
    }

    #[test]
    fn covering_models_match_the_dual_simplex(
        seed in any::<u64>(),
        row_count in 1_usize..=12,
        extra in 1_usize..=150,
    ) {
        let lp = covering(seed, row_count, 2 * row_count + 8 + extra);
        let mut clock = clock();
        let mut control = RunControl::new(&mut clock);
        let mut direct = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let expected = solve_dual(&lp, &mut direct, &mut control).expect("dual");
        let mut core = SimplexCore::new(&lp, SimplexPolicy::default()).expect("core");
        let outcome = solve_sifting(&lp, &mut core, &mut control).expect("solve");
        prop_assert_eq!(
            std::mem::discriminant(&outcome),
            std::mem::discriminant(&expected)
        );
        assert_resumable(&lp, &core);
        if matches!(outcome, PhaseOutcome::Optimal) {
            let best = objective(&lp, &direct);
            let gap = objective(&lp, &core) - best;
            prop_assert!(gap.abs() <= 1e-6 * (1.0 + best.abs()), "gap {}", gap);
        }
    }
}
