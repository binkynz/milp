//! Unit tests verifying barrier-to-simplex crossover produces clean vertex bases certified
//! through simplex cleanup on equality, ranged, free, and dense-column LPs.

use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::dyadic::mul_pow2;

use super::{CrossoverCleanup, CrossoverDriver, CrossoverOutcome, crossover_from_barrier};
use crate::engine::barrier::BarrierPoint;
use crate::engine::basis::{NonbasicStatus, RepairMode, Status};
use crate::engine::lp::{Model, ScaledLp, ScaledRange, Scaling, WorkingView};
use crate::engine::simplex::{
    EdgeWeightEngine, EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, solve_dual,
    solve_primal,
};
use crate::engine::types::{
    Col, LpCol, LpRow, Policy, Position, RunControl, RunLimits, ScalingMode,
};

fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).expect("valid interval")
}

fn build_interior_point(lp: &ScaledLp, x_struct: &[f64], y_dual: &[f64]) -> BarrierPoint {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let mut primal = IndexVec::try_constant(var_count + row_count, 0.0).expect("primal");
    let mut dual = IndexVec::try_constant(row_count, 0.0).expect("dual");
    let mut rc = IndexVec::try_constant(var_count + row_count, 0.0).expect("rc");

    for (i, &xv) in x_struct.iter().enumerate() {
        let col = Col::new(u32::try_from(i).expect("u32"));
        *primal.get_mut(col).expect("slot") = xv;
    }
    for (r, &yv) in y_dual.iter().enumerate() {
        let lp_row = LpRow::new(u32::try_from(r).expect("u32"));
        *dual.get_mut(lp_row).expect("slot") = yv;
        let (cols, vals) = lp.row(lp_row).expect("row");
        let mut act = 0.0_f64;
        for (&lp_col, &a) in cols.iter().zip(vals) {
            act += a * (*primal.get(Col::new(lp_col.get())).expect("x"));
        }
        let log_col = Col::new(u32::try_from(var_count + r).expect("u32"));
        *primal.get_mut(log_col).expect("log") = act;
        *rc.get_mut(log_col).expect("rc_log") = yv;
    }
    for j in 0..var_count {
        let lp_col = LpCol::new(u32::try_from(j).expect("u32"));
        let col = Col::new(lp_col.get());
        let mut val = lp.min_cost(col).expect("cost");
        let (rows, vals) = lp.col(lp_col).expect("col");
        for (&lp_row, &a) in rows.iter().zip(vals) {
            val -= a * (*dual.get(lp_row).expect("y"));
        }
        *rc.get_mut(col).expect("rc") = val;
    }
    BarrierPoint::new(primal, dual, rc, 0.0, 0.0, 0.0).expect("valid barrier point")
}

fn run_crossover_cleanup(model: &Model, x_struct: &[f64], y_dual: &[f64]) -> (PhaseOutcome, f64) {
    let policy = Policy::new();
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let lp = ScaledLp::materialize(view, &scaling).expect("scaled");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    let scaled_x: Vec<f64> = x_struct
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let col = LpCol::new(u32::try_from(i).expect("u32"));
            let exp = i32::from(scaling.col_exp(col).expect("exp"));
            mul_pow2(x, -exp)
        })
        .collect();
    let scaled_y: Vec<f64> = y_dual
        .iter()
        .enumerate()
        .map(|(r, &y)| {
            let row = LpRow::new(u32::try_from(r).expect("u32"));
            let r_exp = i32::from(scaling.row_exp(row).expect("r_exp"));
            let c_exp = i32::from(scaling.cost_exp());
            mul_pow2(y, c_exp - r_exp)
        })
        .collect();
    let pt = build_interior_point(&lp, &scaled_x, &scaled_y);

    let ctx = SolveContext::new(&lp, view, &policy).with_cost_exp(scaling.cost_exp());
    let mut ws = SimplexWorkspace::new();
    let (mut state, xover) =
        crossover_from_barrier(ctx, &pt, &mut ws, &mut ctrl).expect("crossover");
    let CrossoverOutcome::Ready(cleanup) = xover else {
        panic!("expected Ready crossover, got {xover:?}");
    };
    state.basis.partition().validate().expect("valid bijection");
    assert!(
        state
            .basis
            .partition()
            .col_status()
            .iter()
            .all(|(_, st)| !matches!(st, Status::Nonbasic(NonbasicStatus::SuperBasic))),
        "expected zero SuperBasic columns after Ready crossover"
    );

    let col_u32 = u32::try_from(model.col_count()).expect("col_u32");
    let phase = match cleanup {
        CrossoverCleanup::Primal => {
            let mut w = EdgeWeightEngine::new(
                policy.pricing(),
                model.col_count(),
                col_u32,
                policy.min_edge_weight_checked(),
            )
            .expect("weights");
            solve_primal(ctx, &mut state, &mut w, &mut ws, &mut ctrl).expect("primal")
        }
        CrossoverCleanup::Dual => {
            let mut w = EdgeWeightEngine::<Position>::new(
                policy.pricing(),
                model.row_count(),
                col_u32,
                policy.min_edge_weight_checked(),
            )
            .expect("weights");
            solve_dual(ctx, &mut state, &mut w, &mut ws, &mut ctrl).expect("dual")
        }
    };
    let scaled_obj: f64 = (0..model.var_count())
        .map(|i| {
            let col = Col::new(u32::try_from(i).expect("u32"));
            let c = lp.min_cost(col).expect("cost");
            let x = *state.iterate.primal.get(col).expect("x");
            c * x
        })
        .sum();
    let obj = mul_pow2(scaled_obj, -i32::from(scaling.cost_exp()));
    (phase, obj)
}

#[test]
fn crossover_handles_equality_ranged_and_free_variables() {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(Some(0), Some(5)), -3).expect("x0");
    let x1 = b.add_var(iv(None, None), 1).expect("x1");
    let x2 = b.add_var(iv(Some(0), None), 2).expect("x2");
    let _ = b
        .add_row_with_entries(iv(Some(4), Some(4)), &[(x0, 1), (x1, 1)])
        .expect("eq");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(6)), &[(x1, 1), (x2, 1)])
        .expect("ranged");
    let model = b.build().expect("model");

    // Strictly interior feasible point: x0 = 2.5, x1 = 1.5, x2 = 2.0 (eq = 4, ranged = 3.5).
    let (phase, obj) = run_crossover_cleanup(&model, &[2.5, 1.5, 2.0], &[0.0, 0.0]);
    assert_eq!(phase, PhaseOutcome::Solved(()));
    assert!((obj - (-12.0)).abs() < 1e-6, "obj={obj}");
}

#[test]
fn crossover_handles_dense_column_lp() {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let rows = 36;
    let mut xs = Vec::with_capacity(rows);
    for _ in 0..rows {
        xs.push(b.add_var(iv(Some(0), Some(10)), -1).expect("x"));
    }
    let dense = b.add_var(iv(Some(0), Some(10)), -2).expect("dense");
    for (i, &xi) in xs.iter().enumerate() {
        let mut entries = vec![(xi, 1), (dense, 1)];
        if let Some(prev) = i.checked_sub(1).and_then(|idx| xs.get(idx)) {
            entries.push((*prev, 1));
        }
        let _ = b
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let model = b.build().expect("model");

    // Strictly interior point: every x_i = 1.0, dense = 1.0 (row activities 2 or 3 <= 5).
    let x_struct = vec![1.0_f64; rows + 1];
    let y_dual = vec![0.0_f64; rows];
    let (phase, obj) = run_crossover_cleanup(&model, &x_struct, &y_dual);
    assert_eq!(phase, PhaseOutcome::Solved(()));
    assert!((obj - (-90.0)).abs() < 1e-6, "obj={obj}");
}

#[test]
fn crossover_repairs_singular_basis_without_leaving_superbasics() {
    // Two identical equality rows force a singular basis slot when both structural variables
    // are driven into the basis; post-snap RestingBound repair must leave zero SuperBasics.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(Some(0), Some(5)), -1).expect("x0");
    let x1 = b.add_var(iv(Some(0), Some(5)), -2).expect("x1");
    let _ = b
        .add_row_with_entries(iv(Some(3), Some(3)), &[(x0, 1), (x1, 1)])
        .expect("eq0");
    let _ = b
        .add_row_with_entries(iv(Some(3), Some(3)), &[(x0, 1), (x1, 1)])
        .expect("eq1");
    let model = b.build().expect("model");

    let (phase, obj) = run_crossover_cleanup(&model, &[1.5, 1.5], &[0.0, 0.0]);
    assert_eq!(phase, PhaseOutcome::Solved(()));
    assert!((obj - (-6.0)).abs() < 1e-6, "obj={obj}");
}

#[test]
fn crossover_preserves_superbasic_primal_and_pivots_free_var_at_zero() {
    let policy = Policy::new().with_scaling(ScalingMode::Off);

    // (a) Intermediate refresh_state preserves SuperBasic x = 150.0 on [100, 200].
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b.add_var(iv(Some(100), Some(200)), 1).expect("x0");
    let _ = b
        .add_row_with_entries(iv(Some(0), Some(500)), &[(x0, 1)])
        .expect("r0");
    let model = b.build().expect("model");
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::identity(model.var_count(), model.row_count()).expect("id");
    let lp = ScaledLp::materialize(view, &scaling).expect("lp");
    let ctx = SolveContext::new(&lp, view, &policy);
    let mut state = EngineState::logical(view, &policy).expect("state");
    state
        .basis
        .set_nonbasic_status(Col::new(x0.get()), NonbasicStatus::SuperBasic)
        .expect("sb");
    *state.iterate.primal.get_mut(Col::new(x0.get())).expect("p") = 150.0;
    let mut ws = SimplexWorkspace::new();
    ws.ensure_dims(1, 2).expect("dims");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut driver = CrossoverDriver {
        ctx,
        state: &mut state,
        ws: &mut ws,
        control: &mut ctrl,
    };
    driver
        .refresh_state(RepairMode::EjectToSuperBasic)
        .expect("refresh");
    assert!(
        (state
            .iterate
            .primal
            .get(Col::new(x0.get()))
            .copied()
            .expect("x")
            - 150.0)
            .abs()
            < 1e-12
    );

    // (b) Free variable starting at 0.0 enters basis during primal_push without stalling.
    let mut bf = Model::builder().with_sense(ObjSense::Minimize);
    let xf = bf.add_var(iv(None, None), 1).expect("xf");
    let _ = bf
        .add_row_with_entries(iv(Some(-5), Some(5)), &[(xf, 1)])
        .expect("r0");
    let mfree = bf.build().expect("mfree");
    let vfree = WorkingView::from_model(&mfree);
    let free_scaling = Scaling::identity(mfree.var_count(), mfree.row_count()).expect("id");
    let lp_free = ScaledLp::materialize(vfree, &free_scaling).expect("lp");
    let ctx_free = SolveContext::new(&lp_free, vfree, &policy);
    let mut free_state = EngineState::logical(vfree, &policy).expect("st");
    free_state
        .basis
        .set_nonbasic_status(Col::new(xf.get()), NonbasicStatus::SuperBasic)
        .expect("sb");
    *free_state
        .iterate
        .primal
        .get_mut(Col::new(xf.get()))
        .expect("p") = 0.0;
    let mut ws_free = SimplexWorkspace::new();
    ws_free.ensure_dims(1, 2).expect("dims");
    free_state
        .basis
        .refactorize_with(&lp_free, &policy, &mut ws_free.lu, &mut ctrl)
        .expect("lu");
    free_state
        .iterate
        .recompute_primal(
            &lp_free,
            &free_state.basis,
            &mut ws_free,
            &policy,
            &mut ctrl,
        )
        .expect("primal");
    free_state
        .iterate
        .recompute_duals(
            &lp_free,
            &free_state.basis,
            &mut ws_free,
            &policy,
            &mut ctrl,
        )
        .expect("duals");
    let mut free_driver = CrossoverDriver {
        ctx: ctx_free,
        state: &mut free_state,
        ws: &mut ws_free,
        control: &mut ctrl,
    };
    let stop = free_driver.primal_push().expect("push");
    assert!(stop.is_none());
    assert!(
        free_state.basis.partition().is_basic(Col::new(xf.get())),
        "free variable at 0.0 must pivot into basis"
    );
}

#[test]
fn complementarity_prepass_snaps_near_bound_active_vars_only() {
    let range = ScaledRange::new(0.0, 10.0).expect("range");
    // Near lower bound with strong positive reduced cost: d = 0.002 / 1.002, r = 5.0 / 2.0 = 2.5
    // -> d / (d + r) << 0.01 -> snap to AtLower.
    assert_eq!(
        super::classify_initial_status(range, 0.002, 5.0, 1.0, 1e-5, 1e-9),
        NonbasicStatus::AtLower
    );
    // Near upper bound with strong negative reduced cost -> snap to AtUpper.
    assert_eq!(
        super::classify_initial_status(range, 9.998, -5.0, 1.0, 1e-5, 1e-9),
        NonbasicStatus::AtUpper
    );
    // Genuinely interior with zero reduced cost -> stays SuperBasic.
    assert_eq!(
        super::classify_initial_status(range, 5.0, 0.0, 1.0, 1e-5, 1e-9),
        NonbasicStatus::SuperBasic
    );
    // Near lower bound with opposite-sign reduced cost -> stays SuperBasic.
    assert_eq!(
        super::classify_initial_status(range, 0.002, -5.0, 1.0, 1e-5, 1e-9),
        NonbasicStatus::SuperBasic
    );
    // Far from bound even with large reduced cost -> stays SuperBasic.
    assert_eq!(
        super::classify_initial_status(range, 1.0, 100.0, 1.0, 1e-5, 1e-9),
        NonbasicStatus::SuperBasic
    );
}
