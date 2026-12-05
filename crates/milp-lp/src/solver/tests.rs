//! Unit tests for [`crate::solver`].

use std::sync::atomic::AtomicBool;

use milp_core::{clock, domain, raw, scale};
use milp_exact::{decimal, number};

use crate::solver;

const fn assert_send<T: Send>() {}
const fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn solver_types_satisfy_concurrency_contracts() {
    assert_send::<solver::LpSolver>();
    assert_send_sync::<solver::LpOptions>();
    assert_send_sync::<solver::LpOutcome>();
    assert_send_sync::<solver::LpVerdict>();
    assert_send_sync::<solver::FarkasProof>();
    assert_send_sync::<solver::Ray>();
    assert_send_sync::<solver::LpBuilder>();
    assert_send_sync::<solver::LpError>();
    assert_send_sync::<solver::Var>();
    assert_send_sync::<solver::Row>();
    assert_send_sync::<solver::Mark>();
    assert_send_sync::<solver::PivotLimit>();
}

#[test]
fn incremental_builder_solves_tightens_adds_row_and_undoes() {
    let mut b = solver::LpBuilder::new();
    let x = b.add_bounded(0, 10).unwrap();
    let y = b.add_bounded(0, 10).unwrap();
    b.add_ge([(x, 1), (y, 1)], 4).unwrap();
    b.set_objective(raw::RawSense::Minimize, [(x, 3), (y, 2)])
        .unwrap();

    let mut lp = b.build().unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let root = lp.solve_with_cancel(1_000, &mut clk, None).unwrap();
    assert_eq!(root.verdict(), solver::LpVerdict::Optimal);
    assert_eq!(root.objective(), Some(&number::Rational::from(8)));
    assert_eq!(root.primal(x), Some(&number::Rational::from(0)));
    assert_eq!(root.primal(y), Some(&number::Rational::from(4)));

    let mark = lp.mark();
    assert_eq!(
        lp.tighten(y, solver::Side::Upper, 1).unwrap(),
        solver::Tightened::Applied
    );
    let child = lp.solve().unwrap();
    assert_eq!(child.verdict(), solver::LpVerdict::Optimal);
    assert_eq!(child.objective(), Some(&number::Rational::from(11)));

    lp.undo(mark).unwrap();
    let restored = lp.solve().unwrap();
    assert_eq!(restored.objective(), Some(&number::Rational::from(8)));

    lp.add_row([(x, 1), (y, 2)], domain::Range::AtMost(6))
        .unwrap();
    let with_cut = lp.solve().unwrap();
    assert_eq!(with_cut.verdict(), solver::LpVerdict::Optimal);
    assert_eq!(with_cut.objective(), Some(&number::Rational::from(10)));
}

#[test]
fn incremental_detects_infeasible_farkas_and_unbounded_ray() {
    let mut inf = solver::LpBuilder::new();
    let x = inf.add_bounded(0, 2).unwrap();
    let y = inf.add_bounded(0, 2).unwrap();
    inf.add_le([(x, 1), (y, 1)], 1).unwrap();
    inf.add_ge([(x, 1), (y, 1)], 3).unwrap();
    inf.set_objective(raw::RawSense::Minimize, [(x, 1), (y, 1)])
        .unwrap();
    let mut inf_solver = inf.build().unwrap();
    let inf_out = inf_solver.solve().unwrap();
    assert_eq!(inf_out.verdict(), solver::LpVerdict::Infeasible);
    assert!(inf_out.farkas().is_some_and(|f| f.margin().is_positive()));

    let mut unb = solver::LpBuilder::new();
    let u = unb.add_nonnegative().unwrap();
    unb.add_ge([(u, 1)], 1).unwrap();
    unb.set_objective(raw::RawSense::Minimize, [(u, -1)])
        .unwrap();
    let mut unb_solver = unb.build().unwrap();
    let unb_out = unb_solver.solve().unwrap();
    assert_eq!(unb_out.verdict(), solver::LpVerdict::Unbounded);
    let ray = unb_out.ray().unwrap();
    assert!(ray.get(u).is_some_and(number::Rational::is_positive));
}

#[test]
fn from_scaled_unbounded_populates_objective_and_cancel_honours_polish_off() {
    let raw_model = raw::RawModel::new(
        "unbounded_scaled",
        vec![raw::RawColumn::new(
            "u",
            raw::RawVarKind::Continuous,
            raw::RawBounds::nonnegative(),
        )],
        vec![raw::RawRow::at_least(
            "r0",
            vec![(0, decimal::Decimal::integer(1))],
            decimal::Decimal::integer(2),
        )],
        vec![raw::RawObjective::new(
            "obj",
            raw::RawSense::Minimize,
            vec![(0, decimal::Decimal::integer(-1))],
            decimal::Decimal::integer(5),
        )],
    )
    .unwrap();
    let scaled = scale::ExactScaler::exact().scale(&raw_model, None).unwrap();
    let mut lp = solver::LpSolver::from_scaled(&scaled, &solver::LpOptions::default()).unwrap();
    let out = lp.solve().unwrap();
    assert_eq!(out.verdict(), solver::LpVerdict::Unbounded);
    assert!(out.scaled_objective().is_some());
    assert!(out.objective().is_some());
    let u_val = out.primals_slice().unwrap().first().unwrap();
    assert_eq!(out.objective(), Some(&(number::Rational::from(5) - u_val)));

    let no_polish_opts = solver::LpOptions {
        polish: solver::PolishMode::Off,
        ..solver::LpOptions::default()
    };
    let mut no_polish = solver::LpSolver::from_scaled(&scaled, &no_polish_opts).unwrap();
    let mut clk = clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
    let flag = AtomicBool::new(true);
    let cancelled = no_polish
        .solve_with_cancel(1_000, &mut clk, Some(&flag))
        .unwrap();
    assert_eq!(cancelled.verdict(), solver::LpVerdict::Cancelled);
}
