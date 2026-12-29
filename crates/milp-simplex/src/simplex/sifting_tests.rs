use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval};
use milp_core::exec::Execution;

use super::{
    EdgeWeightEngine, EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, solve_dual,
    solve_sifting,
};
use crate::lp::{Model, SharedLpCore, WorkingView};
use crate::session::{LpOutcome, solve};
use crate::types::{Policy, PresolveMode, RunControl, RunLimits};

fn fin(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).unwrap()
}

fn ge(lo: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Unbounded).unwrap()
}

fn le(hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Unbounded, Endpoint::Finite(hi)).unwrap()
}

fn make_wide_optimal_lp(cols: usize) -> Model {
    let mut b = Model::builder();
    let mut vars = Vec::with_capacity(cols);
    for i in 0..cols {
        // Place cheapest column near the end so initial seeding must sift it in.
        let cost = if i + 1 == cols {
            -100
        } else {
            i64::try_from((i % 7) + 1).unwrap()
        };
        vars.push(b.add_var(fin(0, 10), cost).unwrap());
    }
    let row0: Vec<_> = vars.iter().map(|&c| (c, 1)).collect();
    let row1: Vec<_> = vars
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, if i % 2 == 0 { 1 } else { 2 }))
        .collect();
    let row2: Vec<_> = vars
        .iter()
        .enumerate()
        .filter(|(i, _)| i % 3 == 0 || *i + 1 == cols)
        .map(|(_, &c)| (c, 1))
        .collect();
    let _ = b.add_row_with_entries(le(12), &row0).unwrap();
    let _ = b.add_row_with_entries(le(18), &row1).unwrap();
    let _ = b.add_row_with_entries(ge(5), &row2).unwrap();
    b.build().unwrap()
}

fn run_sifting_and_dual(model: &Model) -> (PhaseOutcome, PhaseOutcome, f64, f64) {
    let policy = Policy::new().with_presolve(PresolveMode::Off);
    let core = SharedLpCore::new(model.clone(), &policy).unwrap();
    let view = WorkingView::from_model(core.model());
    let ctx =
        SolveContext::new(core.scaled(), view, &policy).with_cost_exp(core.scaling().cost_exp());
    let col_u32 = u32::try_from(model.col_count()).unwrap();

    let mut s_sift = EngineState::logical(view, &policy).unwrap();
    let mut w_sift = EdgeWeightEngine::new(
        policy.pricing(),
        model.row_count(),
        col_u32,
        policy.min_edge_weight(),
    )
    .unwrap();
    let mut scratch_sift = SimplexWorkspace::new();
    let mut c_sift = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_sift = RunControl::new(&mut c_sift, RunLimits::unbounded());
    let out_sift = solve_sifting(
        ctx,
        &mut s_sift,
        &mut w_sift,
        &mut scratch_sift,
        &mut ctrl_sift,
    )
    .unwrap();
    let obj_sift = s_sift.iterate.primal_objective(core.scaled());

    let mut s_dual = EngineState::logical(view, &policy).unwrap();
    let mut w_dual = EdgeWeightEngine::new(
        policy.pricing(),
        model.row_count(),
        col_u32,
        policy.min_edge_weight(),
    )
    .unwrap();
    let mut scratch_dual = SimplexWorkspace::new();
    let mut c_dual = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl_dual = RunControl::new(&mut c_dual, RunLimits::unbounded());
    let out_dual = solve_dual(
        ctx,
        &mut s_dual,
        &mut w_dual,
        &mut scratch_dual,
        &mut ctrl_dual,
    )
    .unwrap();
    let obj_dual = s_dual.iterate.primal_objective(core.scaled());

    (out_sift, out_dual, obj_sift, obj_dual)
}

#[test]
fn sifting_matches_dual_on_wide_optimal_lp() {
    let model = make_wide_optimal_lp(120);
    let (out_sift, out_dual, obj_sift, obj_dual) = run_sifting_and_dual(&model);
    assert_eq!(out_sift, PhaseOutcome::Optimal);
    assert_eq!(out_dual, PhaseOutcome::Optimal);
    assert!(
        (obj_sift - obj_dual).abs() < 1e-6,
        "sift={obj_sift} dual={obj_dual}"
    );

    let mut c = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut c, RunLimits::unbounded());
    let certified = solve(&model, &Policy::new(), &Execution::Inline, &mut ctrl).unwrap();
    assert!(matches!(certified, LpOutcome::Optimal(_)));
}

#[test]
fn sifting_finds_feasibility_column_outside_initial_seed() {
    let mut b = Model::builder();
    let cols = 90_usize;
    let mut vars = Vec::with_capacity(cols);
    for i in 0..cols {
        // Put the only column capable of satisfying x_last >= 5 with highest cost (last seeded).
        let cost = i64::try_from(i + 1).unwrap();
        vars.push(b.add_var(fin(0, 10), cost).unwrap());
    }
    let last = *vars.last().unwrap();
    let _ = b.add_row_with_entries(ge(5), &[(last, 1)]).unwrap();
    let row1: Vec<_> = vars.iter().take(40).map(|&c| (c, 1)).collect();
    let _ = b.add_row_with_entries(le(3), &row1).unwrap();
    let model = b.build().unwrap();

    let (out_sift, out_dual, obj_sift, obj_dual) = run_sifting_and_dual(&model);
    assert_eq!(out_sift, PhaseOutcome::Optimal);
    assert_eq!(out_dual, PhaseOutcome::Optimal);
    assert!(
        (obj_sift - obj_dual).abs() < 1e-6,
        "sift={obj_sift} dual={obj_dual}"
    );
}

#[test]
fn sifting_detects_infeasible_wide_lp() {
    let mut b = Model::builder();
    let mut entries = Vec::new();
    for _ in 0..80 {
        let c = b.add_var(fin(0, 1), 1).unwrap();
        entries.push((c, 1));
    }
    let _ = b.add_row_with_entries(ge(100), &entries).unwrap();
    let model = b.build().unwrap();

    let (out_sift, out_dual, _, _) = run_sifting_and_dual(&model);
    assert!(matches!(out_sift, PhaseOutcome::PrimalInfeasible { .. }));
    assert!(matches!(out_dual, PhaseOutcome::PrimalInfeasible { .. }));
}

#[test]
fn sifting_detects_unbounded_wide_lp() {
    let mut b = Model::builder();
    let mut entries = Vec::new();
    for i in 0..80 {
        let cost = if i == 79 { -5 } else { 1 };
        let c = b.add_var(ge(0), cost).unwrap();
        entries.push((c, 1));
    }
    let _ = b.add_row_with_entries(ge(1), &entries).unwrap();
    let model = b.build().unwrap();

    let (out_sift, out_dual, _, _) = run_sifting_and_dual(&model);
    assert!(matches!(out_sift, PhaseOutcome::DualInfeasible { .. }));
    assert!(matches!(out_dual, PhaseOutcome::DualInfeasible { .. }));
}

#[test]
fn sifting_purges_idle_columns_above_threshold() {
    let model = make_wide_optimal_lp(320);
    let (out_sift, out_dual, obj_sift, obj_dual) = run_sifting_and_dual(&model);
    assert_eq!(out_sift, PhaseOutcome::Optimal);
    assert_eq!(out_dual, PhaseOutcome::Optimal);
    assert!(
        (obj_sift - obj_dual).abs() < 1e-6,
        "sift={obj_sift} dual={obj_dual}"
    );
}

#[test]
fn sifting_rejects_non_finite_reduced_costs_and_hints() {
    let model = make_wide_optimal_lp(100);
    let policy = Policy::new().with_presolve(PresolveMode::Off);
    let core = SharedLpCore::new(model.clone(), &policy).unwrap();
    let view = WorkingView::from_model(core.model());
    let ctx =
        SolveContext::new(core.scaled(), view, &policy).with_cost_exp(core.scaling().cost_exp());
    let col_u32 = u32::try_from(model.col_count()).unwrap();
    let mut state = EngineState::logical(view, &policy).unwrap();
    let mask = milp_core::index::BitSet::new(col_u32);
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());

    // NaN dual multiplier triggers NumericalFailure in price_inactive_structural.
    *state
        .iterate
        .dual
        .get_mut(crate::types::LpRow::new(0))
        .unwrap() = f64::NAN;
    assert_eq!(
        super::sifting::price_inactive_structural(ctx, &mut state, &mask, &mut ctrl).unwrap_err(),
        crate::types::Error::NumericalFailure {
            stage: crate::types::Stage::Solve
        }
    );

    // NaN reduced cost triggers NumericalFailure in update_idle_counts.
    let mut full_mask = milp_core::index::BitSet::new(col_u32);
    let _ = full_mask.insert(crate::types::Col::new(0));
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(0))
        .unwrap() = f64::NAN;
    let mut idle = milp_core::index::IndexVec::try_constant(model.var_count(), 0_u8).unwrap();
    assert_eq!(
        super::sifting::update_idle_counts(ctx, &state, &full_mask, &mut idle).unwrap_err(),
        crate::types::Error::NumericalFailure {
            stage: crate::types::Stage::Solve
        }
    );

    // Non-finite ray hint returns Ok(0) so solve_sifting falls back cleanly to solve_dual.
    let bad_hint = [(crate::types::LpRow::new(0), f64::INFINITY)];
    let added = super::sifting::admit_farkas_violators(
        ctx,
        &mut state,
        &mut full_mask,
        Some(&bad_hint),
        16,
        &mut ctrl,
    )
    .unwrap();
    assert_eq!(added, 0);
}

#[test]
fn sifting_respects_nested_column_view_mask() {
    let mut b = Model::builder();
    let mut vars = Vec::new();
    for i in 0..80_usize {
        // Variable 79 is very attractive (-100) but excluded by outer mask.
        let cost = if i == 79 { -100 } else { 1 };
        vars.push(b.add_var(fin(0, 10), cost).unwrap());
    }
    let row: Vec<_> = vars.iter().map(|&c| (c, 1)).collect();
    let _ = b.add_row_with_entries(le(5), &row).unwrap();
    let model = b.build().unwrap();

    let policy = Policy::new().with_presolve(PresolveMode::Off);
    let core = SharedLpCore::new(model.clone(), &policy).unwrap();
    let view = WorkingView::from_model(core.model());
    let col_u32 = u32::try_from(model.col_count()).unwrap();
    let mut outer_mask = milp_core::index::BitSet::new(col_u32);
    for idx in 0..79_u32 {
        let _ = outer_mask.insert(crate::types::Col::new(idx));
    }
    let _ = outer_mask.insert(crate::types::Col::new(80)); // row 0 logical

    let ctx = SolveContext::new(core.scaled(), view, &policy)
        .with_cost_exp(core.scaling().cost_exp())
        .with_col_view(crate::simplex::ColumnView::Mask(&outer_mask));
    let mut state = EngineState::logical(view, &policy).unwrap();
    let mut weights = EdgeWeightEngine::new(
        policy.pricing(),
        model.row_count(),
        col_u32,
        policy.min_edge_weight(),
    )
    .unwrap();
    let mut ws = SimplexWorkspace::new();
    let mut clk = DetClock::new(WorkerId::MAIN, FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clk, RunLimits::unbounded());
    let out = solve_sifting(ctx, &mut state, &mut weights, &mut ws, &mut ctrl).unwrap();
    assert_eq!(out, PhaseOutcome::Optimal);
    let x79 = *state
        .iterate
        .primal
        .get(crate::types::Col::new(79))
        .unwrap();
    assert!(
        x79.abs() < 1e-12,
        "excluded column entered basis: x79={x79}"
    );
    let obj = state.iterate.primal_objective(core.scaled());
    assert!(
        obj >= -1e-6,
        "excluded negative-cost column used: obj={obj}"
    );
}

#[test]
fn sifting_update_idle_counts_does_not_mark_zero_rc_idle() {
    let mut b = Model::builder();
    let x_lo_zero = b.add_var(ge(0), 0).unwrap();
    let x_lo_pos = b.add_var(ge(0), 10).unwrap();
    let x_hi_zero = b.add_var(fin(0, 5), 0).unwrap();
    let x_hi_neg = b.add_var(fin(0, 5), -10).unwrap();
    let x_fix = b.add_var(fin(2, 2), 0).unwrap();
    let x_free = b
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Unbounded).unwrap(),
            0,
        )
        .unwrap();
    let _ = b
        .add_row_with_entries(
            le(10),
            &[
                (x_lo_zero, 1),
                (x_lo_pos, 1),
                (x_hi_zero, 1),
                (x_hi_neg, 1),
                (x_fix, 1),
                (x_free, 1),
            ],
        )
        .unwrap();
    let model = b.build().unwrap();
    let policy = Policy::new().with_scaling(crate::types::ScalingMode::Off);
    let core = SharedLpCore::new(model.clone(), &policy).unwrap();
    let view = WorkingView::from_model(core.model());
    let ctx = SolveContext::new(core.scaled(), view, &policy);
    let mut state = EngineState::logical(view, &policy).unwrap();
    state
        .basis
        .set_nonbasic_status(
            crate::types::Col::new(x_hi_zero.get()),
            crate::basis::Status::AtUpper,
        )
        .unwrap();
    state
        .basis
        .set_nonbasic_status(
            crate::types::Col::new(x_hi_neg.get()),
            crate::basis::Status::AtUpper,
        )
        .unwrap();

    let mut mask = milp_core::index::BitSet::new(u32::try_from(model.col_count()).unwrap());
    for i in 0..model.var_count() {
        let _ = mask.insert(crate::types::Col::new(u32::try_from(i).unwrap()));
    }
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_lo_zero.get()))
        .unwrap() = 0.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_lo_pos.get()))
        .unwrap() = 1.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_hi_zero.get()))
        .unwrap() = 0.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_hi_neg.get()))
        .unwrap() = -1.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_fix.get()))
        .unwrap() = 0.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(crate::types::Col::new(x_free.get()))
        .unwrap() = 0.0;

    let mut idle = milp_core::index::IndexVec::try_constant(model.var_count(), 2_u8).unwrap();
    super::sifting::update_idle_counts(ctx, &state, &mask, &mut idle).unwrap();
    assert_eq!(*idle.get(x_lo_zero).unwrap(), 0);
    assert_eq!(*idle.get(x_lo_pos).unwrap(), 3);
    assert_eq!(*idle.get(x_hi_zero).unwrap(), 0);
    assert_eq!(*idle.get(x_hi_neg).unwrap(), 3);
    assert_eq!(*idle.get(x_fix).unwrap(), 3);
    assert_eq!(*idle.get(x_free).unwrap(), 0);
}
