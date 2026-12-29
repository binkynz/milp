//! Unit and property tests for standard-form conversion, AMD ordering, sparse `LDL^T` + dense
//! SMW accuracy, HSD convergence on optimal/infeasible/unbounded/edge LPs, and determinism.

use milp_core::clock::{
    CounterFamily, Deadline, DetClock, FamilyWeights, RunControl, RunLimits, StopKind, Work,
    WorkMark,
};
use milp_core::coord::{LpCol, WorkerId};
use milp_core::domain::{Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::kernel::KernelDispatch;
use milp_core::units::{NonNegFiniteF64, Peak, non_neg_finite_f64};
use milp_core::util::f64_max;
use milp_exact::dyadic::mul_pow2;

use super::cholesky::{CholeskySolver, FactorCtx, FactorParams, FactorResult};
use super::ordering::cost::Postorder;
use super::ordering::{Adjacency, DenseSplit, OpsMeter, Ordering, PermRow};
use super::space::{HsdPoint, HsdResiduals, apply_normal_op};
use super::standard::{StandardForm, StandardResult, StdCol};
use super::step::{StepOutcome, StepState};
use super::step_dir::StepDirection;
use super::symbolic::SymbolicFactor;
use super::{BarrierOutcome, BarrierPoint};
use crate::error::Error;
use crate::lp::{Col, Model, ScaledLp, Scaling, WorkingView};
use crate::policy::{Policy, ScalingMode};

fn is_valid_ordering(ordering: &Ordering, dim: usize) -> bool {
    let perm = ordering.perm();
    let inv_perm = ordering.inv_perm();
    if perm.len() != dim || inv_perm.len() != dim {
        return false;
    }
    for (new_row, &old_row) in perm.iter() {
        if old_row.index() >= dim || inv_perm.get(old_row).copied() != Some(new_row) {
            return false;
        }
    }
    true
}

fn unscaled_min_obj(lp: &ScaledLp, scaling: &Scaling, pt: &BarrierPoint) -> f64 {
    let mut scaled_obj = 0.0_f64;
    for i in 0..lp.var_count() {
        let col = Col::new(u32::try_from(i).expect("u32"));
        let c = lp.min_cost(col).expect("cost");
        let x = *pt.primal().get(col).expect("primal");
        scaled_obj += c * x;
    }
    mul_pow2(scaled_obj, -i32::from(scaling.cost_exp()))
}

fn iv(lo: Option<i64>, hi: Option<i64>) -> Interval<i64> {
    let l = lo.map_or(Endpoint::Unbounded, Endpoint::Finite);
    let h = hi.map_or(Endpoint::Unbounded, Endpoint::Finite);
    Interval::new(l, h).expect("valid interval")
}

fn build_scaled(model: &Model, policy: &Policy) -> ScaledLp {
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    ScaledLp::materialize(view, &scaling).expect("scaled")
}

fn make_clock() -> DetClock {
    DetClock::new(WorkerId::new(0), FamilyWeights::default())
}

fn mixed_types_lp() -> Model {
    // Covers lower-only, upper-only, boxed, free, fixed vars; eq, le, ge, ranged rows; Maximize.
    let mut b = Model::builder().with_sense(ObjSense::Maximize);
    let x0 = b.add_var(iv(Some(0), Some(5)), 3).expect("x0");
    let x1 = b.add_var(iv(None, Some(4)), 2).expect("x1");
    let x2 = b.add_var(iv(None, None), -1).expect("x2");
    let x3 = b.add_var(iv(Some(2), Some(2)), 5).expect("x3");
    let x4 = b.add_var(iv(Some(1), None), -2).expect("x4");
    let _ = b
        .add_row_with_entries(iv(Some(3), Some(3)), &[(x0, 1), (x2, 1), (x3, 1)])
        .expect("eq");
    let _ = b
        .add_row_with_entries(iv(Some(-2), Some(6)), &[(x0, 1), (x1, 1), (x4, -1)])
        .expect("ranged");
    let _ = b
        .add_row_with_entries(iv(None, Some(8)), &[(x1, 2), (x2, -1), (x4, 1)])
        .expect("le");
    b.build().expect("model")
}

fn dense_column_lp(rows: usize) -> Model {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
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
    b.build().expect("model")
}

fn std_from_scaled(lp: &ScaledLp, tol: f64) -> StandardResult {
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    StandardForm::from_scaled(lp, tol, &mut ctrl).expect("std")
}

fn sym_l_nnz(sym: &SymbolicFactor) -> usize {
    sym.supernodes
        .meta
        .as_slice()
        .iter()
        .map(|m| {
            let w = m.c1 - m.c0.index();
            let h = m.r1 - m.r0;
            w * (w - 1) / 2 + w * h
        })
        .sum()
}

fn detect_with_threshold(
    std_lp: &StandardForm,
    min_rows: usize,
    min_col_nnz: usize,
    max_dense_cols: usize,
) -> DenseSplit {
    let col_u32 = u32::try_from(std_lp.col_count()).expect("col_u32");
    if std_lp.row_count < min_rows || max_dense_cols == 0 {
        return DenseSplit::empty(col_u32);
    }
    let mut cands = Vec::new();
    for idx in 0..col_u32 {
        let std_col = StdCol::new(idx);
        let deg = std_lp.col(std_col).expect("col").0.len();
        if deg >= min_col_nnz {
            cands.push((deg, std_col));
        }
    }
    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    cands.truncate(max_dense_cols);
    let cols: Vec<StdCol> = cands.into_iter().map(|(_, col)| col).collect();
    DenseSplit::from_cols(col_u32, cols).expect("from_cols")
}

#[test]
fn standard_form_roundtrip_handles_mixed_bounds_and_ranged_rows() {
    let model = mixed_types_lp();
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let outcome = BarrierPoint::solve(&lp, &policy, &mut ctrl).expect("barrier");
    let BarrierOutcome::Solved(pt) = outcome else {
        panic!("expected converged, got {outcome:?}");
    };
    assert!(pt.primal_residual() < 1e-6, "p={}", pt.primal_residual());
    assert!(pt.dual_residual() < 1e-6, "d={}", pt.dual_residual());
    assert!(pt.gap_residual() < 1e-6, "g={}", pt.gap_residual());
    assert_eq!(pt.col_count(), lp.bounds().len());
    assert_eq!(pt.row_count(), lp.row_count());

    // Fixed variable x3 must stay pinned at its scaled value.
    let fixed_col = Col::new(3);
    let expected = lp.col_bounds(fixed_col).expect("bounds").lower();
    let actual = *pt.primal().get(fixed_col).expect("primal");
    assert!((actual - expected).abs() < 1e-12);
    assert!(std_lp.col_count() > 0);

    // Exact optimal maximization objective is 30.0 (minimization = -30.0).
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let min_obj = unscaled_min_obj(&lp, &scaling, &pt);
    assert!((min_obj - (-30.0)).abs() < 1e-4, "min_obj={min_obj}");
}

#[test]
fn amd_ordering_and_sparse_ldlt_solve_accurate_with_dense_smw() {
    let model = dense_column_lp(16);
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    // Force dense column detection on our small test matrix to directly verify SMW accuracy.
    let dense = detect_with_threshold(&std_lp, 8, 8, 4);
    assert!(
        !dense.cols().is_empty(),
        "expected at least one dense column"
    );

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let symbolic = SymbolicFactor::build_with_dense(&std_lp, dense, &mut ctrl).expect("symbolic");
    assert!(is_valid_ordering(&symbolic.ordering, std_lp.row_count));

    let mut solver = CholeskySolver::new(&symbolic);
    let diag_d: Vec<f64> = (0..std_lp.col_count())
        .map(|j| 0.5 + f64::from(u32::try_from(j % 5).expect("u32")) * 0.25)
        .collect();
    let reg_d = 1e-8;
    let ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &symbolic,
    };
    let mut factored = match solver
        .factorize(
            ctx,
            FactorParams {
                diag_d: &diag_d,
                reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                pivot_floor: non_neg_finite_f64!(1e-13),
            },
            &mut ctrl,
        )
        .expect("factor")
    {
        FactorResult::Factored(f) => f,
        FactorResult::Singular => panic!("expected factored"),
    };

    let rhs: Vec<f64> = (0..std_lp.row_count)
        .map(|i| f64::from(u32::try_from(i + 1).expect("u32")) * 0.5)
        .collect();
    let mut sol = vec![0.0_f64; std_lp.row_count];
    factored.solve(ctx, &rhs, &mut sol).expect("solve");

    let mut check = vec![0.0_f64; std_lp.row_count];
    apply_normal_op(
        &std_lp,
        &diag_d,
        reg_d,
        &sol,
        &mut check,
        KernelDispatch::new(),
    )
    .expect("op");
    let mut max_err = Peak::ZERO;
    for (&a, &b) in check.iter().zip(&rhs) {
        max_err.raise((a - b).abs());
    }
    assert!(
        max_err.get() < 1e-11,
        "LDLT+SMW residual too large: {}",
        max_err.get()
    );
}

#[test]
fn hsd_converges_on_optimal_infeasible_and_unbounded() {
    let policy = Policy::new();

    // Optimal: min -x - y s.t. 2x + y <= 4, x + 2y <= 4, x, y >= 0 -> obj = -8/3
    let mut b_opt = Model::builder().with_sense(ObjSense::Minimize);
    let x = b_opt.add_var(iv(Some(0), None), -1).expect("x");
    let y = b_opt.add_var(iv(Some(0), None), -1).expect("y");
    let _ = b_opt
        .add_row_with_entries(iv(None, Some(4)), &[(x, 2), (y, 1)])
        .expect("r0");
    let _ = b_opt
        .add_row_with_entries(iv(None, Some(4)), &[(x, 1), (y, 2)])
        .expect("r1");
    let opt_lp = build_scaled(&b_opt.build().expect("opt"), &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    match BarrierPoint::solve(&opt_lp, &policy, &mut ctrl).expect("solve opt") {
        BarrierOutcome::Solved(pt) => {
            let mut obj = 0.0_f64;
            for (c, &cost) in opt_lp.min_costs().iter() {
                obj += cost.get() * (*pt.primal().get(c).expect("p"));
            }
            assert!((obj - (-8.0 / 3.0)).abs() < 1e-5, "obj={obj}");
        }
        other @ (BarrierOutcome::PrimalInfeasible { .. }
        | BarrierOutcome::DualInfeasible { .. }
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::Breakdown(_)) => panic!("expected Converged, got {other:?}"),
    }

    // Primal infeasible: x + y <= 1, x + y >= 3
    let mut b_inf = Model::builder().with_sense(ObjSense::Minimize);
    let x = b_inf.add_var(iv(Some(0), None), 1).expect("x");
    let y = b_inf.add_var(iv(Some(0), None), 1).expect("y");
    let _ = b_inf
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, 1)])
        .expect("r0");
    let _ = b_inf
        .add_row_with_entries(iv(Some(3), None), &[(x, 1), (y, 1)])
        .expect("r1");
    let inf_lp = build_scaled(&b_inf.build().expect("inf"), &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    assert!(matches!(
        BarrierPoint::solve(&inf_lp, &policy, &mut ctrl).expect("solve inf"),
        BarrierOutcome::PrimalInfeasible { .. }
    ));

    // Unbounded (dual infeasible): min -x s.t. x - y <= 1, x, y >= 0
    let mut b_unb = Model::builder().with_sense(ObjSense::Minimize);
    let x = b_unb.add_var(iv(Some(0), None), -1).expect("x");
    let y = b_unb.add_var(iv(Some(0), None), 0).expect("y");
    let _ = b_unb
        .add_row_with_entries(iv(None, Some(1)), &[(x, 1), (y, -1)])
        .expect("r0");
    let unb_lp = build_scaled(&b_unb.build().expect("unb"), &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    assert!(matches!(
        BarrierPoint::solve(&unb_lp, &policy, &mut ctrl).expect("solve unb"),
        BarrierOutcome::DualInfeasible { .. }
    ));
}

#[test]
fn handles_empty_rows_empty_cols_and_budget_stops() {
    let policy = Policy::new();

    // Zero rows, bounded variable minimizing cost -> upper bound.
    let mut builder_no_rows = Model::builder().with_sense(ObjSense::Minimize);
    let _ = builder_no_rows
        .add_var(iv(Some(0), Some(5)), -2)
        .expect("x");
    let no_rows_lp = build_scaled(&builder_no_rows.build().expect("nr"), &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    match BarrierPoint::solve(&no_rows_lp, &policy, &mut ctrl).expect("nr") {
        BarrierOutcome::Solved(pt) => {
            assert!((pt.primal().get(Col::new(0)).copied().expect("x") - 5.0).abs() < 1e-12);
        }
        other @ (BarrierOutcome::PrimalInfeasible { .. }
        | BarrierOutcome::DualInfeasible { .. }
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::Breakdown(_)) => panic!("expected converged, got {other:?}"),
    }

    // Zero cols, infeasible row [2, 4].
    let mut builder_no_cols = Model::builder().with_sense(ObjSense::Minimize);
    let _ = builder_no_cols
        .add_row_with_entries(iv(Some(2), Some(4)), &[])
        .expect("r0");
    let no_cols_lp = build_scaled(&builder_no_cols.build().expect("nc"), &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    assert!(matches!(
        BarrierPoint::solve(&no_cols_lp, &policy, &mut ctrl).expect("nc"),
        BarrierOutcome::PrimalInfeasible { .. }
    ));

    // Tight iteration / work limit returns Stopped cleanly.
    let dense_lp = build_scaled(&dense_column_lp(40), &policy);
    let mut clock = make_clock();
    let limits = RunLimits::unbounded()
        .with_iter_limit(1)
        .with_budget_deadline(Deadline::at(WorkMark::new(Work::new(100_000).get())));
    let mut ctrl = RunControl::new(&mut clock, limits);
    let outcome = BarrierPoint::solve(&dense_lp, &policy, &mut ctrl).expect("limited");
    assert!(matches!(
        outcome,
        BarrierOutcome::Stopped(StopKind::IterLimit | StopKind::WorkBudget)
    ));
}

#[test]
fn barrier_is_bitwise_deterministic_across_runs() {
    let model = dense_column_lp(36);
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);

    let mut c1 = make_clock();
    let mut ctrl1 = RunControl::new(&mut c1, RunLimits::unbounded());
    let o1 = BarrierPoint::solve(&lp, &policy, &mut ctrl1).expect("run 1");

    let mut c2 = make_clock();
    let mut ctrl2 = RunControl::new(&mut c2, RunLimits::unbounded());
    let o2 = BarrierPoint::solve(&lp, &policy, &mut ctrl2).expect("run 2");

    assert_eq!(o1, o2);
    assert_eq!(ctrl1.tallies(), ctrl2.tallies());

    let BarrierOutcome::Solved(pt) = o1 else {
        panic!("expected Converged on dense-column LP, got {o1:?}");
    };
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::compute(
        view,
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let obj = unscaled_min_obj(&lp, &scaling, &pt);
    assert!((obj - (-90.0)).abs() < 1e-4, "obj={obj}");
}

#[test]
fn sparse_ldlt_handles_etree_ancestor_chains_with_pattern_len_gt_1() {
    // Rows 0 and 1 share column a -> edge (0, 1).
    // Rows 1 and 2 share column b -> edge (1, 2).
    // Rows 0 and 3 share column c -> edge (0, 3).
    // Rows 2 and 3 share column d -> edge (2, 3).
    // Rows 0, 1, 2, 4 share column e -> creates branching etree ancestors for row 4 under
    // identity ordering (0 -> 1 -> 2 -> 4 and 0 -> 3 -> 4, pattern.len() >= 2).
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let col_a = builder.add_var(iv(Some(0), None), 1).expect("a");
    let col_b = builder.add_var(iv(Some(0), None), 1).expect("b");
    let col_c = builder.add_var(iv(Some(0), None), 1).expect("c");
    let col_d = builder.add_var(iv(Some(0), None), 1).expect("d");
    let col_e = builder.add_var(iv(Some(0), None), 1).expect("e");
    let col_f = builder.add_var(iv(Some(0), None), 1).expect("f");
    let _ = builder
        .add_row_with_entries(iv(Some(1), Some(1)), &[(col_a, 1), (col_c, 1), (col_e, 1)])
        .expect("r0");
    let _ = builder
        .add_row_with_entries(iv(Some(1), Some(1)), &[(col_a, 1), (col_b, 2), (col_e, 1)])
        .expect("r1");
    let _ = builder
        .add_row_with_entries(iv(Some(1), Some(1)), &[(col_b, 1), (col_d, 2), (col_e, 1)])
        .expect("r2");
    let _ = builder
        .add_row_with_entries(iv(Some(1), Some(1)), &[(col_c, 2), (col_d, 1), (col_f, 1)])
        .expect("r3");
    let _ = builder
        .add_row_with_entries(iv(Some(1), Some(1)), &[(col_e, 1), (col_f, 2)])
        .expect("r4");
    let model = builder.build().expect("model");
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let dense = DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"));
    let ordering = Ordering::identity(std_lp.row_count).expect("id");
    let symbolic =
        SymbolicFactor::from_ordering(&std_lp, ordering, dense, &mut ctrl).expect("symbolic");
    assert!(sym_l_nnz(&symbolic) >= 6, "expected dense etree fill");

    let mut solver = CholeskySolver::new(&symbolic);
    let diag_d = vec![1.0, 2.0, 0.5, 3.0, 1.5, 0.75];
    let reg_d = 1e-6;
    let ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &symbolic,
    };
    let mut factored = match solver
        .factorize(
            ctx,
            FactorParams {
                diag_d: &diag_d,
                reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                pivot_floor: non_neg_finite_f64!(1e-13),
            },
            &mut ctrl,
        )
        .expect("factor")
    {
        FactorResult::Factored(f) => f,
        FactorResult::Singular => panic!("expected factored"),
    };

    let rhs = vec![1.0, -2.0, 3.0, -4.0, 5.0];
    let mut sol = vec![0.0_f64; std_lp.row_count];
    factored.solve(ctx, &rhs, &mut sol).expect("solve");
    // Verify row_map scratch is completely cleared and solve matches exact operator.
    assert!(solver.row_map_is_clear());
    let mut check = vec![0.0_f64; std_lp.row_count];
    apply_normal_op(
        &std_lp,
        &diag_d,
        reg_d,
        &sol,
        &mut check,
        KernelDispatch::new(),
    )
    .expect("op");
    for (&a_val, &b_val) in check.iter().zip(&rhs) {
        assert!((a_val - b_val).abs() < 1e-12, "a={a_val}, b={b_val}");
    }
}

#[test]
fn handles_redundant_zero_equality_row_and_zero_pivot_guard() {
    let policy = Policy::new();
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), Some(4)), -1).expect("x");
    let _ = b
        .add_row_with_entries(iv(Some(0), Some(0)), &[])
        .expect("zero_eq");
    let _ = b
        .add_row_with_entries(iv(None, Some(2)), &[(x, 1)])
        .expect("le");
    let model = b.build().expect("model");
    let lp = build_scaled(&model, &policy);
    let scaling = Scaling::compute(
        WorkingView::from_model(&model),
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    match BarrierPoint::solve(&lp, &policy, &mut ctrl).expect("solve") {
        BarrierOutcome::Solved(pt) => {
            let x_scaled = pt.primal().get(Col::new(0)).copied().expect("x");
            let col_exp = i32::from(scaling.col_exp(LpCol::new(0)).expect("exp"));
            let x_unscaled = mul_pow2(x_scaled, col_exp);
            assert!((x_unscaled - 2.0).abs() < 1e-5, "x_unscaled={x_unscaled}");
        }
        other @ (BarrierOutcome::PrimalInfeasible { .. }
        | BarrierOutcome::DualInfeasible { .. }
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::Breakdown(_)) => panic!("expected Converged, got {other:?}"),
    }

    // Direct zero-row LDL^T with reg_d = 0.0 and pivot_floor = 0.0 must report Singular.
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock2 = make_clock();
    let mut ctrl2 = RunControl::new(&mut clock2, RunLimits::unbounded());
    let symbolic = SymbolicFactor::build(&std_lp, &mut ctrl2).expect("symbolic");
    let mut solver = CholeskySolver::new(&symbolic);
    let diag_d = vec![1.0; std_lp.col_count()];
    let status = solver
        .factorize(
            FactorCtx {
                std_lp: &std_lp,
                symbolic: &symbolic,
            },
            FactorParams {
                diag_d: &diag_d,
                reg_d: NonNegFiniteF64::ZERO,
                pivot_floor: NonNegFiniteF64::ZERO,
            },
            &mut ctrl2,
        )
        .expect("factor");
    assert!(matches!(status, FactorResult::Singular));
}

#[test]
fn barrier_point_rejects_invalid_inputs() {
    use milp_core::index::IndexVec;

    let ok_p = IndexVec::try_constant(2, 0.0).expect("p");
    let ok_d = IndexVec::try_constant(1, 0.0).expect("d");
    let ok_rc = IndexVec::try_constant(2, 0.0).expect("rc");
    assert!(BarrierPoint::new(ok_p.clone(), ok_d.clone(), ok_rc.clone(), 0.0, 0.0, 0.0).is_ok());

    // Dimension mismatch: primal.len() != reduced_costs.len() and primal.len() < dual.len().
    let short_rc = IndexVec::try_constant(1, 0.0).expect("short");
    let long_d = IndexVec::try_constant(3, 0.0).expect("long");
    assert!(BarrierPoint::new(ok_p.clone(), ok_d.clone(), short_rc, 0.0, 0.0, 0.0).is_err());
    assert!(BarrierPoint::new(ok_p.clone(), long_d, ok_rc.clone(), 0.0, 0.0, 0.0).is_err());

    // Non-finite vector entries.
    let nan_p = IndexVec::try_constant(2, f64::NAN).expect("nan");
    let inf_d = IndexVec::try_constant(1, f64::INFINITY).expect("inf");
    assert!(BarrierPoint::new(nan_p, ok_d.clone(), ok_rc.clone(), 0.0, 0.0, 0.0).is_err());
    assert!(BarrierPoint::new(ok_p.clone(), inf_d, ok_rc.clone(), 0.0, 0.0, 0.0).is_err());

    // Negative / non-finite residuals.
    assert!(BarrierPoint::new(ok_p.clone(), ok_d.clone(), ok_rc.clone(), -1e-9, 0.0, 0.0).is_err());
    assert!(
        BarrierPoint::new(
            ok_p.clone(),
            ok_d.clone(),
            ok_rc.clone(),
            0.0,
            f64::NAN,
            0.0
        )
        .is_err()
    );
    assert!(BarrierPoint::new(ok_p, ok_d, ok_rc, 0.0, 0.0, f64::INFINITY).is_err());
}

fn build_csr(dim: usize, edges: &[(usize, usize)]) -> Adjacency {
    let mut lists = vec![Vec::<usize>::new(); dim];
    for &(u, v) in edges {
        if u != v {
            lists.get_mut(u).expect("u").push(v);
            lists.get_mut(v).expect("v").push(u);
        }
    }
    let mut ptr = Vec::with_capacity(dim + 1);
    let mut idx = Vec::new();
    ptr.push(0);
    for list in &mut lists {
        list.sort_unstable();
        list.dedup();
        idx.extend_from_slice(list);
        ptr.push(idx.len());
    }
    Adjacency::new(ptr, idx).expect("valid csr")
}

fn grid_2d_adj(side: usize) -> Adjacency {
    let mut edges = Vec::new();
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                edges.push((u, u + 1));
            }
            if r + 1 < side {
                edges.push((u, u + side));
            }
        }
    }
    build_csr(side * side, &edges)
}

fn star_adj(leaves: usize) -> Adjacency {
    let edges: Vec<(usize, usize)> = (1..=leaves).map(|v| (0, v)).collect();
    build_csr(leaves + 1, &edges)
}

fn path_adj(len: usize) -> Adjacency {
    let edges: Vec<(usize, usize)> = (0..len.saturating_sub(1)).map(|u| (u, u + 1)).collect();
    build_csr(len, &edges)
}

fn disconnected_adj() -> Adjacency {
    let mut edges = Vec::new();
    // Component 1: path 0..20; Component 2: clique 20..28; Component 3: grid 4x4 at 30..46;
    // isolated nodes 28, 29, 46..50.
    for u in 0..19 {
        edges.push((u, u + 1));
    }
    for u in 20..28 {
        for v in (u + 1)..28 {
            edges.push((u, v));
        }
    }
    for r in 0..4 {
        for c in 0..4 {
            let u = 30 + r * 4 + c;
            if c + 1 < 4 {
                edges.push((u, u + 1));
            }
            if r + 1 < 4 {
                edges.push((u, u + 4));
            }
        }
    }
    build_csr(50, &edges)
}

#[test]
fn quotient_amd_handles_star_grid_hub_over_128_without_postponing() {
    // Hub 0 connects to 140 leaves AND a 16-node path grid (deg = 156 > 128).
    let mut edges = Vec::new();
    for v in 1..=140 {
        edges.push((0, v));
    }
    for v in 141..=156 {
        edges.push((0, v));
        if v < 156 {
            edges.push((v, v + 1));
        }
    }
    let dim = 157;
    let adj = build_csr(dim, &edges);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let ord = Ordering::compute_amd(&adj, &mut ctrl).expect("amd");
    assert!(is_valid_ordering(&ord, dim));

    // All 140 leaves have degree 1 and must be eliminated before hub 0, which ends in the
    // final degree-2 clique {0, 155, 156} (tie-broken by lowest index) with minimal fill.
    let hub_pos = ord
        .inv_perm()
        .get(milp_core::coord::LpRow::new(0))
        .expect("hub")
        .index();
    assert!(
        hub_pos >= dim - 3,
        "hub eliminated too early: pos={hub_pos}"
    );
    assert!(
        ord.perm()
            .as_slice()
            .get(..140)
            .expect("leaves")
            .iter()
            .all(|v| (1..=140).contains(&v.index())),
        "expected all 140 leaves first"
    );
    let cost = ord.estimate_cost(&adj, &mut ctrl).expect("cost");
    assert!(
        cost.l_nnz <= 200,
        "unexpected fill on star+path: {}",
        cost.l_nnz
    );
}

#[test]
fn amf_and_nd_are_valid_bijections_and_deterministic_across_topologies() {
    let graphs = [
        ("disconnected", disconnected_adj()),
        ("grid_12x12", grid_2d_adj(12)),
        ("path_200", path_adj(200)),
        ("star_160", star_adj(160)),
    ];
    for (name, adj) in graphs {
        let dim = adj.dim();
        let mut c1 = make_clock();
        let mut ct1 = RunControl::new(&mut c1, RunLimits::unbounded());
        let amf1 = Ordering::compute_amf(&adj, &mut ct1).expect("amf1");
        let nd1 = Ordering::compute_nd(&adj, &mut ct1).expect("nd1");
        assert!(is_valid_ordering(&amf1, dim), "amf invalid on {name}");
        assert!(is_valid_ordering(&nd1, dim), "nd invalid on {name}");

        let mut c2 = make_clock();
        let mut ct2 = RunControl::new(&mut c2, RunLimits::unbounded());
        let amf2 = Ordering::compute_amf(&adj, &mut ct2).expect("amf2");
        let nd2 = Ordering::compute_nd(&adj, &mut ct2).expect("nd2");
        assert_eq!(amf1, amf2, "amf nondeterministic on {name}");
        assert_eq!(nd1, nd2, "nd nondeterministic on {name}");
    }
}

#[test]
fn ordering_tournament_and_column_count_estimator_match_symbolic_and_beat_identity() {
    let adj = grid_2d_adj(16);
    let dim = adj.dim();
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());

    let id = Ordering::identity(dim).expect("id");
    let amd = Ordering::compute_amd(&adj, &mut ctrl).expect("amd");
    let amf = Ordering::compute_amf(&adj, &mut ctrl).expect("amf");
    let nd = Ordering::compute_nd(&adj, &mut ctrl).expect("nd");
    let best = Ordering::select_best(&adj, &mut ctrl).expect("tournament");

    let cost_id = id.estimate_cost(&adj, &mut ctrl).expect("id");
    let cost_deg = amd.estimate_cost(&adj, &mut ctrl).expect("amd");
    let cost_fill = amf.estimate_cost(&adj, &mut ctrl).expect("amf");
    let cost_dissect = nd.estimate_cost(&adj, &mut ctrl).expect("nd");
    let cost_best = best.estimate_cost(&adj, &mut ctrl).expect("best");

    assert!(cost_best.flop_count <= cost_id.flop_count);
    assert!(cost_best.flop_count <= cost_deg.flop_count);
    assert!(cost_best.flop_count <= cost_fill.flop_count);
    assert!(cost_best.flop_count <= cost_dissect.flop_count);
    assert!(
        cost_best.flop_count < cost_id.flop_count,
        "tournament should strictly beat identity on 16x16 grid"
    );

    // Exact column-count estimator must agree bit-for-bit with SymbolicFactor::from_ordering.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut vars = Vec::new();
    let mut row_entries = vec![Vec::new(); dim];
    for r in 0..16 {
        for c in 0..16 {
            let u = r * 16 + c;
            if c + 1 < 16 {
                let x = b.add_var(iv(Some(0), Some(5)), 1).expect("v");
                row_entries.get_mut(u).expect("u").push((x, 1));
                row_entries.get_mut(u + 1).expect("u+1").push((x, 1));
                vars.push(x);
            }
            if r + 1 < 16 {
                let x = b.add_var(iv(Some(0), Some(5)), 1).expect("v");
                row_entries.get_mut(u).expect("u").push((x, 1));
                row_entries.get_mut(u + 16).expect("u+16").push((x, 1));
                vars.push(x);
            }
        }
    }
    for entries in &row_entries {
        let _ = b
            .add_row_with_entries(iv(Some(1), Some(4)), entries)
            .expect("row");
    }
    let model = b.build().expect("grid model");
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let empty_dense = DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"));
    for (ord, est) in [
        (&id, cost_id),
        (&amd, cost_deg),
        (&amf, cost_fill),
        (&nd, cost_dissect),
    ] {
        let sym =
            SymbolicFactor::from_ordering(&std_lp, ord.clone(), empty_dense.clone(), &mut ctrl)
                .expect("sym");
        assert_eq!(
            est.l_nnz,
            sym_l_nnz(&sym),
            "estimator mismatch vs SymbolicFactor"
        );
    }
}

#[test]
fn dense_split_detects_150_nnz_column_on_2000_row_matrix() {
    let rows = 2_000;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let link = b.add_var(iv(Some(0), Some(10)), 1).expect("link");
    let mut row_vars = Vec::with_capacity(rows);
    for _ in 0..rows {
        row_vars.push(b.add_var(iv(Some(0), Some(10)), 1).expect("x"));
    }
    for (r, &xr) in row_vars.iter().enumerate() {
        let mut entries = vec![(xr, 1)];
        if r < 150 {
            entries.push((link, 1));
        }
        let _ = b
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let model = b.build().expect("model");
    let lp = build_scaled(&model, &Policy::new());
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut det_clock = make_clock();
    let mut det_ctrl = RunControl::new(&mut det_clock, RunLimits::unbounded());
    let dense = DenseSplit::detect(&std_lp, &mut det_ctrl).expect("detect");
    assert_eq!(
        dense.cols(),
        &[StdCol::new(0)],
        "expected 150-nnz linking column to be split on 2000-row matrix"
    );
}

#[test]
fn barrier_solves_sparse_grid_lp_and_dense_column_lp() {
    // 10x10 grid LP: minimize sum(-x_u) s.t. x_u + x_v <= 2 on grid edges, 0 <= x_u <= 2.
    // Optimal objective: all x_u = 1 -> obj = -100.
    let side = 10;
    let dim = side * side;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let xs: Vec<_> = (0..dim)
        .map(|_| b.add_var(iv(Some(0), Some(2)), -1).expect("x"))
        .collect();
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let _ = b
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[(*xs.get(u).expect("u"), 1), (*xs.get(u + 1).expect("r"), 1)],
                    )
                    .expect("h");
            }
            if r + 1 < side {
                let _ = b
                    .add_row_with_entries(
                        iv(None, Some(2)),
                        &[
                            (*xs.get(u).expect("u"), 1),
                            (*xs.get(u + side).expect("d"), 1),
                        ],
                    )
                    .expect("v");
            }
        }
    }
    let grid_model = b.build().expect("grid");
    let policy = Policy::new();
    let grid_lp = build_scaled(&grid_model, &policy);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let BarrierOutcome::Solved(pt) =
        BarrierPoint::solve(&grid_lp, &policy, &mut ctrl).expect("grid")
    else {
        panic!("expected Converged on grid LP");
    };
    let scaling = Scaling::compute(
        WorkingView::from_model(&grid_model),
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("scaling");
    let obj = unscaled_min_obj(&grid_lp, &scaling, &pt);
    assert!((obj - (-100.0)).abs() < 1e-4, "grid obj={obj}");

    // Dense-column LP with 80 rows (triggers DenseSplit::detect automatically!).
    let dense_model = dense_column_lp(80);
    let dense_lp = build_scaled(&dense_model, &policy);
    let mut c2 = make_clock();
    let mut ct2 = RunControl::new(&mut c2, RunLimits::unbounded());
    let BarrierOutcome::Solved(dpt) =
        BarrierPoint::solve(&dense_lp, &policy, &mut ct2).expect("dense")
    else {
        panic!("expected Converged on dense-column LP");
    };
    let dscaling = Scaling::compute(
        WorkingView::from_model(&dense_model),
        policy.scaling(),
        policy.scale_max_exp(),
        policy.scale_max_passes(),
    )
    .expect("dscaling");
    let dobj = unscaled_min_obj(&dense_lp, &dscaling, &dpt);
    // 80 rows, optimal x_i + x_{i-1} + dense <= 5, min -sum x_i - 2*dense -> dense=0, sum x_i = 200 -> -200.
    assert!((dobj - (-200.0)).abs() < 1e-4, "dense obj={dobj}");
}

fn complete_adj(n: usize) -> Adjacency {
    let mut edges = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    build_csr(n, &edges)
}

fn bipartite_adj(m: usize) -> Adjacency {
    let mut edges = Vec::with_capacity(m * m);
    for u in 0..m {
        for v in 0..m {
            edges.push((u, m + v));
        }
    }
    build_csr(2 * m, &edges)
}

fn graph_to_standard_form(dim: usize, adj: &Adjacency) -> StandardForm {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut row_entries = vec![Vec::new(); dim];
    for u in 0..dim {
        for &v in adj.neighbors(u).expect("nbrs") {
            if u < v {
                let x = b.add_var(iv(Some(0), Some(5)), 1).expect("edge var");
                row_entries.get_mut(u).expect("u").push((x, 1));
                row_entries.get_mut(v).expect("v").push((x, 1));
            }
        }
    }
    for entries in &row_entries {
        let _ = b
            .add_row_with_entries(iv(Some(1), Some(4)), entries)
            .expect("row");
    }
    let model = b.build().expect("graph model");
    let lp = build_scaled(&model, &Policy::new());
    match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => *s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    }
}

#[test]
fn postorder_tree_first_matches_min_subtree_postorder() {
    // Multi-root forest with branching nodes (>= 2 children) and mixed depths:
    // Tree A (root 8): 8 -> {2, 5, 7}; 2 -> {0, 1}; 5 -> {3, 4}; 7 -> {6}.
    // Tree B (root 11): 11 -> {9, 10}.
    // Tree C (isolated root 12).
    let parent: IndexVec<PermRow, Option<PermRow>> = IndexVec::try_from_iter(
        [
            Some(2),  // 0
            Some(2),  // 1
            Some(8),  // 2
            Some(5),  // 3
            Some(5),  // 4
            Some(8),  // 5
            Some(7),  // 6
            Some(8),  // 7
            None,     // 8
            Some(11), // 9
            Some(11), // 10
            None,     // 11
            None,     // 12
        ]
        .into_iter()
        .map(|o| o.map(PermRow::new)),
    )
    .expect("parent");
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let mut meter = OpsMeter::new(CounterFamily::Factorisation);
    let po = Postorder::build(&parent, &mut meter, &mut ctrl).expect("po");
    let dim = parent.len();
    assert_eq!(po.order.len(), dim);
    assert_eq!(po.inv.len(), dim);
    assert_eq!(po.first.len(), dim);

    for (pos, &u) in po.order.iter().enumerate() {
        assert_eq!(po.inv.get(u).copied(), Some(pos));
    }
    for u_idx in 0..dim {
        let u = PermRow::new(u32::try_from(u_idx).expect("u32"));
        if let Some(p) = parent.get(u).copied().flatten() {
            let iu = po.inv.get(u).copied().expect("iu");
            let ip = po.inv.get(p).copied().expect("ip");
            assert!(
                iu < ip,
                "child {} must precede parent {} in postorder",
                u.index(),
                p.index()
            );
        }
        // Compute exact min inv[v] across all nodes v having u as an ancestor.
        let mut expected_first = po.inv.get(u).copied().expect("inv u");
        for v_idx in 0..dim {
            let v = PermRow::new(u32::try_from(v_idx).expect("u32"));
            let mut cur = Some(v);
            while let Some(node) = cur {
                if node == u {
                    expected_first = expected_first.min(po.inv.get(v).copied().expect("inv v"));
                    break;
                }
                cur = parent.get(node).copied().flatten();
            }
        }
        assert_eq!(
            po.first.get(u).copied(),
            Some(expected_first),
            "first[{}] mismatch",
            u.index()
        );
    }
}

#[test]
fn complete_and_bipartite_topologies_valid_for_amd_amf_nd() {
    let graphs = [("K_135", complete_adj(135)), ("K_70_70", bipartite_adj(70))];
    for (name, adj) in graphs {
        let dim = adj.dim();
        let mut c1 = make_clock();
        let mut ct1 = RunControl::new(&mut c1, RunLimits::unbounded());
        let amd1 = Ordering::compute_amd(&adj, &mut ct1).expect("amd1");
        let fill1 = Ordering::compute_amf(&adj, &mut ct1).expect("amf1");
        let nd1 = Ordering::compute_nd(&adj, &mut ct1).expect("nd1");
        assert!(is_valid_ordering(&amd1, dim), "amd invalid on {name}");
        assert!(is_valid_ordering(&fill1, dim), "amf invalid on {name}");
        assert!(is_valid_ordering(&nd1, dim), "nd invalid on {name}");

        let mut c2 = make_clock();
        let mut ct2 = RunControl::new(&mut c2, RunLimits::unbounded());
        let amd2 = Ordering::compute_amd(&adj, &mut ct2).expect("amd2");
        let fill2 = Ordering::compute_amf(&adj, &mut ct2).expect("amf2");
        let nd2 = Ordering::compute_nd(&adj, &mut ct2).expect("nd2");
        assert_eq!(amd1, amd2, "amd nondeterministic on {name}");
        assert_eq!(fill1, fill2, "amf nondeterministic on {name}");
        assert_eq!(nd1, nd2, "nd nondeterministic on {name}");
    }
}

#[test]
fn quotient_graph_compaction_with_isolated_vertices() {
    // K_72 has 72*71 = 5112 > 4096 initial adjacency entries; mix in isolated vertices.
    let total = 96;
    let mut edges = Vec::new();
    let clique_nodes: Vec<usize> = (0..total).filter(|&i| i % 4 != 0).collect();
    for (i, &u) in clique_nodes.iter().enumerate() {
        for &v in clique_nodes.iter().skip(i + 1) {
            edges.push((u, v));
        }
    }
    let adj = build_csr(total, &edges);
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let amd = Ordering::compute_amd(&adj, &mut ctrl).expect("amd");
    let amf = Ordering::compute_amf(&adj, &mut ctrl).expect("amf");
    assert!(is_valid_ordering(&amd, total));
    assert!(is_valid_ordering(&amf, total));
    let c_amd = amd.estimate_cost(&adj, &mut ctrl).expect("c_amd");
    let c_fill = amf.estimate_cost(&adj, &mut ctrl).expect("c_amf");
    let k = clique_nodes.len();
    let expected_nnz = k * (k - 1) / 2;
    assert_eq!(c_amd.l_nnz, expected_nnz);
    assert_eq!(c_fill.l_nnz, expected_nnz);
}

#[test]
fn estimate_ordering_cost_matches_symbolic_across_topologies() {
    let mut rng_state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next_rand = || -> usize {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 7;
        rng_state ^= rng_state << 17;
        usize::try_from(rng_state % 1_000_000).expect("mod fits usize")
    };
    let rand_n = 36;
    let mut rand_edges = Vec::new();
    for u in 0..rand_n {
        for v in (u + 1)..rand_n {
            if next_rand() % 5 == 0 {
                rand_edges.push((u, v));
            }
        }
    }

    let graphs = [
        ("disconnected", disconnected_adj()),
        ("star_40", star_adj(40)),
        ("bipartite_12", bipartite_adj(12)),
        ("random_36", build_csr(rand_n, &rand_edges)),
    ];
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    for (name, adj) in graphs {
        let std_lp = graph_to_standard_form(adj.dim(), &adj);
        let empty_dense = DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"));
        let id = Ordering::identity(adj.dim()).expect("id");
        let amd = Ordering::compute_amd(&adj, &mut ctrl).expect("amd");
        let amf = Ordering::compute_amf(&adj, &mut ctrl).expect("amf");
        let nd = Ordering::compute_nd(&adj, &mut ctrl).expect("nd");
        for (ord_name, ord) in [("id", id), ("amd", amd), ("amf", amf), ("nd", nd)] {
            let est = ord.estimate_cost(&adj, &mut ctrl).expect("estimate");
            let sym = SymbolicFactor::from_ordering(&std_lp, ord, empty_dense.clone(), &mut ctrl)
                .expect("sym");
            assert_eq!(est.l_nnz, sym_l_nnz(&sym), "mismatch on {name}/{ord_name}");
        }
    }
}

#[test]
fn ordering_and_smw_respect_cooperative_work_budget() {
    // Use a 15x15 2D grid (dim = 225, max degree = 4 < dense_hub_threshold) so AMD, AMF, and ND
    // all perform real elimination/BFS work under a tight budget.
    let adj = grid_2d_adj(15);
    let tight_limits = RunLimits::unbounded()
        .with_budget_deadline(Deadline::at(WorkMark::new(Work::new(100).get())));

    for label in ["amd", "amf", "nd"] {
        let mut clock = make_clock();
        let mut ctrl = RunControl::new(&mut clock, tight_limits);
        let res = match label {
            "amd" => Ordering::compute_amd(&adj, &mut ctrl),
            "amf" => Ordering::compute_amf(&adj, &mut ctrl),
            _ => Ordering::compute_nd(&adj, &mut ctrl),
        };
        assert!(
            matches!(res, Err(Error::LimitReached(_))),
            "expected LimitReached for {label}, got {res:?}"
        );
    }

    // Dense SMW build must also respect tight work budget.
    let rows = 40;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut xs = Vec::with_capacity(rows);
    for _ in 0..rows {
        xs.push(b.add_var(iv(Some(0), Some(10)), -1).expect("x"));
    }
    let mut ds = Vec::new();
    for _ in 0..4 {
        ds.push(b.add_var(iv(Some(0), Some(10)), -1).expect("d"));
    }
    for (i, &xi) in xs.iter().enumerate() {
        let mut entries = vec![(xi, 1)];
        for (k, &dk) in ds.iter().enumerate() {
            if (i + k) % 2 == 0 {
                entries.push((dk, 1));
            }
        }
        let _ = b
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let lp = build_scaled(&b.build().expect("model"), &Policy::new());
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let dense = detect_with_threshold(&std_lp, 8, 15, 4);
    assert_eq!(dense.cols().len(), 4);
    let mut sym_clock = make_clock();
    let mut sym_ctrl = RunControl::new(&mut sym_clock, RunLimits::unbounded());
    let sym = SymbolicFactor::build_with_dense(&std_lp, dense, &mut sym_ctrl).expect("sym");
    let mut solver = CholeskySolver::new(&sym);
    let diag_d = vec![1.0; std_lp.col_count()];
    let mut lim_clock = make_clock();
    let mut lim_ctrl = RunControl::new(
        &mut lim_clock,
        RunLimits::unbounded()
            .with_budget_deadline(Deadline::at(WorkMark::new(Work::new(20).get()))),
    );
    let err = solver.factorize(
        FactorCtx {
            std_lp: &std_lp,
            symbolic: &sym,
        },
        FactorParams {
            diag_d: &diag_d,
            reg_d: non_neg_finite_f64!(1e-8),
            pivot_floor: non_neg_finite_f64!(1e-13),
        },
        &mut lim_ctrl,
    );
    assert!(matches!(err, Err(Error::LimitReached(_))));
}

#[test]
fn dense_smw_handles_multiple_and_dependent_dense_columns() {
    let rows = 24;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut xs = Vec::with_capacity(rows);
    for _ in 0..rows {
        xs.push(b.add_var(iv(Some(0), Some(10)), -1).expect("x"));
    }
    // Three dense columns where d0 == d1 (linearly dependent) and d2 alternates signs.
    let d0 = b.add_var(iv(Some(0), Some(10)), -1).expect("d0");
    let d1 = b.add_var(iv(Some(0), Some(10)), -1).expect("d1");
    let d2 = b.add_var(iv(Some(0), Some(10)), -1).expect("d2");
    for (i, &xi) in xs.iter().enumerate() {
        let sign = if i % 2 == 0 { 1 } else { -1 };
        let mut entries = vec![(xi, 1), (d0, 1), (d1, 1), (d2, sign)];
        if let Some(&prev) = i.checked_sub(1).and_then(|idx| xs.get(idx)) {
            entries.push((prev, 1));
        }
        let _ = b
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let lp = build_scaled(&b.build().expect("model"), &Policy::new());
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let dense = detect_with_threshold(&std_lp, 8, 16, 4);
    assert_eq!(dense.cols().len(), 3, "expected all 3 dense columns split");

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let sym = SymbolicFactor::build_with_dense(&std_lp, dense, &mut ctrl).expect("sym");
    let mut solver = CholeskySolver::new(&sym);
    let diag_d = vec![1.0; std_lp.col_count()];
    let reg_d = 1e-8;
    let ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &sym,
    };
    let mut factored = match solver
        .factorize(
            ctx,
            FactorParams {
                diag_d: &diag_d,
                reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                pivot_floor: non_neg_finite_f64!(1e-13),
            },
            &mut ctrl,
        )
        .expect("factor")
    {
        FactorResult::Factored(f) => f,
        FactorResult::Singular => panic!("expected factored"),
    };

    let rhs: Vec<f64> = (0..std_lp.row_count)
        .map(|i| f64::from(u32::try_from(i + 1).expect("u32")) * 0.25)
        .collect();
    let mut sol = vec![0.0_f64; std_lp.row_count];
    factored.solve(ctx, &rhs, &mut sol).expect("solve");
    let mut check = vec![0.0_f64; std_lp.row_count];
    apply_normal_op(
        &std_lp,
        &diag_d,
        reg_d,
        &sol,
        &mut check,
        KernelDispatch::new(),
    )
    .expect("op");
    let mut max_err = Peak::ZERO;
    for (&a_val, &b_val) in check.iter().zip(&rhs) {
        max_err.raise((a_val - b_val).abs());
    }
    assert!(
        max_err.get() < 1e-10,
        "multi-column dependent SMW residual too large: {}",
        max_err.get()
    );

    // Zero diagonal entry on a dense column must report Singular cleanly.
    let mut bad_d = diag_d;
    let d_col = sym.dense.cols().first().expect("d0").index();
    *bad_d.get_mut(d_col).expect("slot") = 0.0;
    let bad_status = solver
        .factorize(
            FactorCtx {
                std_lp: &std_lp,
                symbolic: &sym,
            },
            FactorParams {
                diag_d: &bad_d,
                reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                pivot_floor: non_neg_finite_f64!(1e-13),
            },
            &mut ctrl,
        )
        .expect("bad factor");
    assert!(matches!(bad_status, FactorResult::Singular));
}

#[test]
fn hsd_boxed_affine_dtau_matches_analytical_value_and_converges() {
    // 1-var 1-row boxed LP: x = 1, 0 <= x <= 2, c = 0.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), Some(2)), 0).expect("x");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(x, 1)])
        .expect("eq");
    let model = b.build().expect("model");
    let policy = Policy::new().with_scaling(ScalingMode::Off);
    let lp = build_scaled(&model, &policy);
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let symbolic = SymbolicFactor::build(&std_lp, &mut ctrl).expect("symbolic");
    let mut solver = CholeskySolver::new(&symbolic);
    let mut pt = HsdPoint {
        x: IndexVec::try_from_iter([0.5]).expect("x"),
        w: IndexVec::try_from_iter([1.5]).expect("w"),
        y: IndexVec::try_from_iter([0.0]).expect("y"),
        z: IndexVec::try_from_iter([1.0]).expect("z"),
        v: IndexVec::try_from_iter([1.0]).expect("v"),
        tau: 1.0,
        kappa: 1.0,
    };
    let mut res = HsdResiduals::new(&std_lp);
    res.evaluate(&std_lp, &pt, KernelDispatch::new())
        .expect("res");

    let mut step = StepState::new(&std_lp);
    let outcome = step
        .compute_and_apply(
            FactorCtx {
                std_lp: &std_lp,
                symbolic: &symbolic,
            },
            &mut solver,
            &mut pt,
            &res,
            &mut ctrl,
        )
        .expect("step");
    assert_eq!(outcome, StepOutcome::Applied);
    let expected_dtau = -2.0 / 11.0;
    assert!(
        (step.aff.dtau - expected_dtau).abs() < 1e-8,
        "aff.dtau={} expected={expected_dtau}",
        step.aff.dtau
    );

    // Multi-var boxed LP converges tightly to exact objective.
    let mut b2 = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = b2.add_var(iv(Some(0), Some(2)), -3).expect("x0");
    let x1 = b2.add_var(iv(Some(0), Some(3)), -2).expect("x1");
    let _ = b2
        .add_row_with_entries(iv(Some(3), Some(3)), &[(x0, 1), (x1, 1)])
        .expect("eq");
    let lp2 = build_scaled(
        &b2.build().expect("m2"),
        &Policy::new().with_scaling(ScalingMode::Off),
    );
    let mut ctrl2 = RunControl::new(&mut clock, RunLimits::unbounded());
    let BarrierOutcome::Solved(sol) =
        BarrierPoint::solve(&lp2, &Policy::new(), &mut ctrl2).expect("s")
    else {
        panic!("expected converged on boxed LP");
    };
    assert!(sol.primal_residual() < 1e-6);
    assert!(sol.dual_residual() < 1e-6);
    assert!(sol.gap_residual() < 1e-6);
    let mut obj = 0.0_f64;
    for (col, &cost) in lp2.min_costs().iter() {
        obj += cost.get() * (*sol.primal().get(col).expect("p"));
    }
    assert!((obj - (-8.0)).abs() < 1e-5, "obj={obj}");
}

#[test]
fn hsd_applies_split_step_lengths_preserving_positivity() {
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let x = b.add_var(iv(Some(0), Some(2)), 0).expect("x");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(x, 1)])
        .expect("eq");
    let lp = build_scaled(
        &b.build().expect("m"),
        &Policy::new().with_scaling(ScalingMode::Off),
    );
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    let mut pt = HsdPoint {
        x: IndexVec::try_from_iter([0.5]).expect("x"),
        w: IndexVec::try_from_iter([1.5]).expect("w"),
        y: IndexVec::try_from_iter([0.0]).expect("y"),
        z: IndexVec::try_from_iter([1.0]).expect("z"),
        v: IndexVec::try_from_iter([1.0]).expect("v"),
        tau: 1.0,
        kappa: 1.0,
    };
    let dir = StepDirection {
        dx: IndexVec::try_from_iter([-1.0]).expect("dx"), // ap_raw = 0.5
        dw: IndexVec::try_from_iter([0.0]).expect("dw"),
        dy: IndexVec::try_from_iter([0.0]).expect("dy"),
        dz: IndexVec::try_from_iter([-10.0]).expect("dz"), // ad_raw = 0.1
        dv: IndexVec::try_from_iter([0.0]).expect("dv"),
        dtau: -0.5,
        dkappa: -0.5,
    };
    let (ap, ad) = pt.max_step_lengths(&std_lp, &dir, 0.99);
    assert!((ap - 0.495).abs() < 1e-12);
    assert!((ad - 0.099).abs() < 1e-12);
    pt.apply_step(&std_lp, &dir, ap, ad, KernelDispatch::new())
        .expect("apply");
    assert!((pt.x.as_slice().first().copied().expect("x0") - (0.5 - ap)).abs() < 1e-12);
    assert!((pt.z.as_slice().first().copied().expect("z0") - (1.0 - 10.0 * ad)).abs() < 1e-12);
    assert!(pt.tau > 0.0 && pt.kappa > 0.0);
    assert!((pt.tau - (1.0 - 0.5 * ap)).abs() < 1e-12);
    assert!((pt.kappa - (1.0 - 0.5 * ad)).abs() < 1e-12);
}

#[test]
fn cholesky_underflowing_da_kj_keeps_etree_next_ptr_aligned() {
    // Rows 0, 1, 2 share column c0 (giving etree 0 -> 1 -> 2).
    // Rows 1, 2 share column c1 and rows 0, 2 share column c2.
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let c0 = b.add_var(iv(Some(0), None), 1).expect("c0");
    let c1 = b.add_var(iv(Some(0), None), 1).expect("c1");
    let c2 = b.add_var(iv(Some(0), None), 1).expect("c2");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(c0, 1), (c2, 1)])
        .expect("r0");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(c0, 1), (c1, 1)])
        .expect("r1");
    let _ = b
        .add_row_with_entries(iv(Some(1), Some(1)), &[(c0, 1), (c1, 1), (c2, 1)])
        .expect("r2");
    let lp = build_scaled(
        &b.build().expect("m"),
        &Policy::new().with_scaling(ScalingMode::Off),
    );
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let empty_dense = DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"));
    let sym = SymbolicFactor::from_ordering(
        &std_lp,
        Ordering::identity(std_lp.row_count).expect("id"),
        empty_dense,
        &mut ctrl,
    )
    .expect("sym");
    let mut solver = CholeskySolver::new(&sym);

    // c0 has diag_d = 0.0 (modeling underflowing dj * a_kj == 0.0), while c1, c2 are positive.
    let diag_d = vec![0.0, 2.0, 3.0];
    let reg_d = 1e-4;
    let ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &sym,
    };
    let mut factored = match solver
        .factorize(
            ctx,
            FactorParams {
                diag_d: &diag_d,
                reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                pivot_floor: non_neg_finite_f64!(1e-13),
            },
            &mut ctrl,
        )
        .expect("factor")
    {
        FactorResult::Factored(f) => f,
        FactorResult::Singular => panic!("expected factored"),
    };
    assert_eq!(
        sym.supernodes.meta.as_slice().last().map(|m| m.c1),
        Some(sym.dim),
        "supernode partition must cover all rows"
    );

    let rhs = vec![1.0, -2.0, 3.0];
    let mut sol = vec![0.0_f64; sym.dim];
    factored.solve(ctx, &rhs, &mut sol).expect("solve");
    let mut check = vec![0.0_f64; sym.dim];
    apply_normal_op(
        &std_lp,
        &diag_d,
        reg_d,
        &sol,
        &mut check,
        KernelDispatch::new(),
    )
    .expect("op");
    for (&a, &r) in check.iter().zip(&rhs) {
        assert!((a - r).abs() < 1e-10, "a={a} r={r}");
    }
}

#[test]
fn supernodal_ldlt_residual_matches_1e12_across_sparse_dense_and_branching_trees() {
    let check_case = |label: &str, model: &Model, use_dense: bool| {
        let lp = build_scaled(model, &Policy::new().with_scaling(ScalingMode::Off));
        let std_lp = match std_from_scaled(&lp, 1e-9) {
            StandardResult::Ready(s) => s,
            StandardResult::PrimalInfeasible { .. } => panic!("{label}: expected ready"),
        };
        let mut clock = make_clock();
        let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
        let dense = if use_dense {
            DenseSplit::detect(&std_lp, &mut ctrl).expect("detect")
        } else {
            DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"))
        };
        let sym = SymbolicFactor::build_with_dense(&std_lp, dense, &mut ctrl).expect("sym");
        assert!(sym.supernodes.count() <= sym.dim);
        let mut solver = CholeskySolver::new(&sym);
        let diag_d: Vec<f64> = (0..std_lp.col_count())
            .map(|j| 0.5 + f64::from(u32::try_from((j * 7) % 11).expect("u32")) * 0.25)
            .collect();
        let reg_d = 1e-6;
        let ctx = FactorCtx {
            std_lp: &std_lp,
            symbolic: &sym,
        };
        let mut factored = match solver
            .factorize(
                ctx,
                FactorParams {
                    diag_d: &diag_d,
                    reg_d: NonNegFiniteF64::new(reg_d).expect("reg_d"),
                    pivot_floor: non_neg_finite_f64!(1e-13),
                },
                &mut ctrl,
            )
            .expect("factorize")
        {
            FactorResult::Factored(f) => f,
            FactorResult::Singular => panic!("{label}: expected factored"),
        };
        let rhs: Vec<f64> = (0..sym.dim)
            .map(|i| f64::from(i32::try_from((i * 13) % 17).expect("i32") - 8) * 0.5)
            .collect();
        let mut sol = vec![0.0_f64; sym.dim];
        factored.solve(ctx, &rhs, &mut sol).expect("solve");
        let mut check = vec![0.0_f64; sym.dim];
        apply_normal_op(
            &std_lp,
            &diag_d,
            reg_d,
            &sol,
            &mut check,
            KernelDispatch::new(),
        )
        .expect("op");
        let rhs_norm = rhs.iter().fold(1.0_f64, |acc, v| f64_max(acc, v.abs()));
        let max_err = check
            .iter()
            .zip(&rhs)
            .fold(0.0_f64, |acc, (a, r)| f64_max(acc, (a - r).abs()));
        assert!(
            max_err / rhs_norm < 1e-12,
            "{label}: rel residual = {:e} (sup_count={}, max_w={})",
            max_err / rhs_norm,
            sym.supernodes.count(),
            sym.supernodes.max_width
        );
    };

    // 1. Sparse grid (branching etree).
    let mut g = Model::builder().with_sense(ObjSense::Minimize);
    let side = 6;
    let xs: Vec<_> = (0..side * side)
        .map(|_| g.add_var(iv(Some(0), Some(10)), -1).expect("x"))
        .collect();
    for r in 0..side {
        for c in 0..side {
            let u = r * side + c;
            if c + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(5)),
                        &[(*xs.get(u).expect("u"), 1), (*xs.get(u + 1).expect("r"), 1)],
                    )
                    .expect("h");
            }
            if r + 1 < side {
                let _ = g
                    .add_row_with_entries(
                        iv(None, Some(5)),
                        &[
                            (*xs.get(u).expect("u"), 1),
                            (*xs.get(u + side).expect("d"), 1),
                        ],
                    )
                    .expect("v");
            }
        }
    }
    check_case("sparse_grid", &g.build().expect("grid"), false);

    // 2. Dense block (wide supernode).
    let mut d = Model::builder().with_sense(ObjSense::Minimize);
    let n = 20;
    let dv: Vec<_> = (0..n)
        .map(|_| d.add_var(iv(Some(0), Some(10)), -1).expect("x"))
        .collect();
    for i in 0..n {
        let mut entries = vec![(*dv.get(i).expect("x"), 2)];
        for j in 0..n {
            if j != i && (i + j) % 2 == 0 {
                entries.push((*dv.get(j).expect("x"), 1));
            }
        }
        let _ = d
            .add_row_with_entries(iv(None, Some(20)), &entries)
            .expect("row");
    }
    check_case("dense_block", &d.build().expect("dense"), false);

    // 3. Branching tree with multiple dense linking columns (triggers batched SMW).
    let mut t = Model::builder().with_sense(ObjSense::Minimize);
    let rows = 80;
    let tv: Vec<_> = (0..rows)
        .map(|_| t.add_var(iv(Some(0), Some(10)), -1).expect("x"))
        .collect();
    let link_cols: Vec<_> = (0..10)
        .map(|_| t.add_var(iv(Some(0), Some(10)), -1).expect("d"))
        .collect();
    for i in 0..rows {
        let mut entries = vec![(*tv.get(i).expect("x"), 1)];
        if i > 0 {
            let parent = (i - 1) / 2;
            entries.push((*tv.get(parent).expect("p"), 1));
        }
        for (k, &dk) in link_cols.iter().enumerate() {
            if (i + k) % 3 == 0 {
                entries.push((dk, 1));
            }
        }
        let _ = t
            .add_row_with_entries(iv(None, Some(15)), &entries)
            .expect("trow");
    }
    check_case("branching_tree_smw_batch", &t.build().expect("tree"), true);
}

#[test]
fn fill_guided_peeling_scales_beyond_64_columns() {
    let rows = 500;
    let n_dense = 80;
    let mut b = Model::builder().with_sense(ObjSense::Minimize);
    let mut xs = Vec::with_capacity(rows);
    for _ in 0..rows {
        xs.push(b.add_var(iv(Some(0), Some(5)), -1).expect("x"));
    }
    let ds: Vec<_> = (0..n_dense)
        .map(|_| b.add_var(iv(Some(0), Some(5)), -1).expect("d"))
        .collect();
    for (i, &xi) in xs.iter().enumerate() {
        let mut entries = vec![(xi, 1)];
        for (k, &dk) in ds.iter().enumerate() {
            if (i + k) % 3 != 0 {
                entries.push((dk, 1));
            }
        }
        let _ = b
            .add_row_with_entries(iv(None, Some(5)), &entries)
            .expect("row");
    }
    let lp = build_scaled(&b.build().expect("model"), &Policy::new());
    let std_lp = match std_from_scaled(&lp, 1e-9) {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let dense = DenseSplit::detect(&std_lp, &mut ctrl).expect("detect");
    assert!(
        dense.cols().len() > 64,
        "expected fill-guided peeling > 64 dense cols, got {}",
        dense.cols().len()
    );
}
