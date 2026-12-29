//! Unit and property tests for standard-form conversion, AMD ordering, sparse `LDL^T` + dense
//! SMW accuracy, HSD convergence on optimal/infeasible/unbounded/edge LPs, and determinism.

use milp_core::clock::{DetClock, FamilyWeights, Work};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};

use super::cholesky::{CholeskyWork, FactorStatus, NumericFactor};
use super::hsd_space::apply_normal_op;
use super::ordering::{DenseSplit, Ordering};
use super::solve_barrier;
use super::standard::{StandardForm, StandardResult};
use super::symbolic::SymbolicFactor;
use crate::lp::{Model, ScaledLp, Scaling, WorkingView};
use crate::types::{BarrierOutcome, BarrierPoint, Col, Policy, RunControl, RunLimits, StopKind};

fn is_valid_ordering(ordering: &Ordering, dim: usize) -> bool {
    let perm = ordering.perm();
    let inv_perm = ordering.inv_perm();
    if perm.len() != dim || inv_perm.len() != dim {
        return false;
    }
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        if old_idx >= dim || inv_perm.get(old_idx).copied() != Some(new_idx) {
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
    milp_exact::dyadic::mul_pow2(scaled_obj, -i32::from(scaling.cost_exp()))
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

#[test]
fn standard_form_roundtrip_handles_mixed_bounds_and_ranged_rows() {
    let model = mixed_types_lp();
    let policy = Policy::new();
    let lp = build_scaled(&model, &policy);
    let std_lp = match StandardForm::from_scaled(&lp, 1e-9).expect("std") {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let outcome = solve_barrier(&lp, &policy, &mut ctrl).expect("barrier");
    let BarrierOutcome::Converged(pt) = outcome else {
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
    let std_lp = match StandardForm::from_scaled(&lp, 1e-9).expect("std") {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    // Force dense column detection on our small test matrix to directly verify SMW accuracy.
    let dense = DenseSplit::detect_with_threshold(&std_lp, 8, 8, 4).expect("dense");
    assert!(
        !dense.cols().is_empty(),
        "expected at least one dense column"
    );

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let symbolic = SymbolicFactor::build_with_dense(&std_lp, dense, &mut ctrl).expect("symbolic");
    assert!(is_valid_ordering(&symbolic.ordering, std_lp.row_count));

    let mut numeric = NumericFactor::new(&symbolic);
    let mut work = CholeskyWork::new(&symbolic);
    let diag_d: Vec<f64> = (0..std_lp.col_count())
        .map(|j| 0.5 + f64::from(u32::try_from(j % 5).expect("u32")) * 0.25)
        .collect();
    let reg_d = 1e-8;
    let status = numeric
        .factorize(
            &std_lp, &symbolic, &diag_d, reg_d, 1e-13, &mut work, &mut ctrl,
        )
        .expect("factor");
    assert!(matches!(status, FactorStatus::Ok { .. }));

    let rhs: Vec<f64> = (0..std_lp.row_count)
        .map(|i| f64::from(u32::try_from(i + 1).expect("u32")) * 0.5)
        .collect();
    let mut sol = vec![0.0_f64; std_lp.row_count];
    numeric
        .solve(&std_lp, &symbolic, &rhs, &mut sol, &mut work)
        .expect("solve");

    let mut check = vec![0.0_f64; std_lp.row_count];
    apply_normal_op(&std_lp, &diag_d, reg_d, &sol, &mut check).expect("op");
    let mut max_err = milp_core::units::Peak::ZERO;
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
    match solve_barrier(&opt_lp, &policy, &mut ctrl).expect("solve opt") {
        BarrierOutcome::Converged(pt) => {
            let mut obj = 0.0_f64;
            for (c, &cost) in opt_lp.min_costs().iter() {
                obj += cost * (*pt.primal().get(c).expect("p"));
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
        solve_barrier(&inf_lp, &policy, &mut ctrl).expect("solve inf"),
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
        solve_barrier(&unb_lp, &policy, &mut ctrl).expect("solve unb"),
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
    match solve_barrier(&no_rows_lp, &policy, &mut ctrl).expect("nr") {
        BarrierOutcome::Converged(pt) => {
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
        solve_barrier(&no_cols_lp, &policy, &mut ctrl).expect("nc"),
        BarrierOutcome::PrimalInfeasible { .. }
    ));

    // Tight iteration / work limit returns Stopped cleanly.
    let dense_lp = build_scaled(&dense_column_lp(40), &policy);
    let mut clock = make_clock();
    let limits = RunLimits::unbounded()
        .with_iter_limit(1)
        .with_budget_deadline(milp_core::clock::Deadline::at(
            milp_core::clock::WorkMark::new(Work::new(100_000).get()),
        ));
    let mut ctrl = RunControl::new(&mut clock, limits);
    let outcome = solve_barrier(&dense_lp, &policy, &mut ctrl).expect("limited");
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
    let o1 = solve_barrier(&lp, &policy, &mut ctrl1).expect("run 1");

    let mut c2 = make_clock();
    let mut ctrl2 = RunControl::new(&mut c2, RunLimits::unbounded());
    let o2 = solve_barrier(&lp, &policy, &mut ctrl2).expect("run 2");

    assert_eq!(o1, o2);
    assert_eq!(ctrl1.tallies(), ctrl2.tallies());

    let BarrierOutcome::Converged(pt) = o1 else {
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
    let std_lp = match StandardForm::from_scaled(&lp, 1e-9).expect("std") {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };

    let mut clock = make_clock();
    let mut ctrl = RunControl::new(&mut clock, RunLimits::unbounded());
    let dense = DenseSplit::empty(u32::try_from(std_lp.col_count()).expect("u32"));
    let ordering = Ordering::identity(std_lp.row_count);
    let symbolic =
        SymbolicFactor::from_ordering(&std_lp, ordering, dense, &mut ctrl).expect("symbolic");
    assert!(symbolic.l_nnz() >= 6, "expected dense etree fill");

    let mut numeric = NumericFactor::new(&symbolic);
    let mut work = CholeskyWork::new(&symbolic);
    let diag_d = vec![1.0, 2.0, 0.5, 3.0, 1.5, 0.75];
    let reg_d = 1e-6;
    let status = numeric
        .factorize(
            &std_lp, &symbolic, &diag_d, reg_d, 1e-13, &mut work, &mut ctrl,
        )
        .expect("factor");
    assert!(matches!(status, FactorStatus::Ok { .. }));

    // Verify residue in work.y is completely cleared and solve matches exact operator.
    assert!(work.y.iter().all(|&v| v == 0.0));
    let rhs = vec![1.0, -2.0, 3.0, -4.0, 5.0];
    let mut sol = vec![0.0_f64; std_lp.row_count];
    numeric
        .solve(&std_lp, &symbolic, &rhs, &mut sol, &mut work)
        .expect("solve");
    let mut check = vec![0.0_f64; std_lp.row_count];
    apply_normal_op(&std_lp, &diag_d, reg_d, &sol, &mut check).expect("op");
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
    match solve_barrier(&lp, &policy, &mut ctrl).expect("solve") {
        BarrierOutcome::Converged(pt) => {
            let x_scaled = pt.primal().get(Col::new(0)).copied().expect("x");
            let col_exp = i32::from(scaling.col_exp(crate::types::LpCol::new(0)).expect("exp"));
            let x_unscaled = milp_exact::dyadic::mul_pow2(x_scaled, col_exp);
            assert!((x_unscaled - 2.0).abs() < 1e-5, "x_unscaled={x_unscaled}");
        }
        other @ (BarrierOutcome::PrimalInfeasible { .. }
        | BarrierOutcome::DualInfeasible { .. }
        | BarrierOutcome::Stopped(_)
        | BarrierOutcome::Breakdown(_)) => panic!("expected Converged, got {other:?}"),
    }

    // Direct zero-row LDL^T with reg_d = 0.0 and pivot_floor = 0.0 must report Singular.
    let std_lp = match StandardForm::from_scaled(&lp, 1e-9).expect("std") {
        StandardResult::Ready(s) => s,
        StandardResult::PrimalInfeasible { .. } => panic!("expected ready"),
    };
    let mut clock2 = make_clock();
    let mut ctrl2 = RunControl::new(&mut clock2, RunLimits::unbounded());
    let symbolic = SymbolicFactor::build(&std_lp, &mut ctrl2).expect("symbolic");
    let mut numeric = NumericFactor::new(&symbolic);
    let mut work = CholeskyWork::new(&symbolic);
    let diag_d = vec![1.0; std_lp.col_count()];
    let status = numeric
        .factorize(&std_lp, &symbolic, &diag_d, 0.0, 0.0, &mut work, &mut ctrl2)
        .expect("factor");
    assert!(matches!(status, FactorStatus::Singular));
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
