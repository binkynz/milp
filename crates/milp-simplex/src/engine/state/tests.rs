use milp_core::clock::{DetClock, FamilyWeights};
use milp_core::coord::WorkerId;
use milp_core::domain::{Endpoint, Interval, ObjSense};

use super::{
    Basis, ColumnKind, EvalEnv, Iterate, Partition, PivotOutcome, ScaledCosts, SimplexWorkspace,
    Status, classify_col, crash, logical_col, structural_col,
};
use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::scale::Scaling;
use crate::error::{Error, Stage};
use crate::model::Model;
use crate::policy::{RefactorReason, SimplexPolicy};
use crate::slot::{LpCol, LpRow, Position};

fn sample_model(sense: ObjSense) -> Model {
    let mut builder = Model::builder().with_sense(sense);
    builder.set_obj_offset(5).expect("offset");
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("interval"),
            3,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(2)).expect("interval"),
            -2,
        )
        .expect("x1");
    let x2 = builder.add_var(Interval::point(7), 1).expect("x2");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(10)).expect("row"),
            &[(x0, 2), (x1, -1)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(15)).expect("row"),
            &[(x0, 1), (x2, 2)],
        )
        .expect("r1");
    builder.build().expect("model")
}

#[test]
fn partition_logical_and_pivot_bijection() {
    let model = sample_model(ObjSense::Minimize);
    let mut partition = Partition::new_logical(
        model.bounds().iter().map(|(_, iv)| *iv),
        model.var_count(),
        model.row_count(),
    )
    .expect("part");
    partition.verify().expect("valid initial bijection");
    assert!(partition.is_all_logical());

    assert_eq!(
        partition.status(structural_col(LpCol::new(0))),
        Some(Status::AtLower)
    );
    assert_eq!(
        partition.status(structural_col(LpCol::new(1))),
        Some(Status::AtUpper)
    );
    assert_eq!(
        partition.status(structural_col(LpCol::new(2))),
        Some(Status::Fixed)
    );

    let l0 = logical_col(model.var_count(), LpRow::new(0)).expect("l0");
    assert_eq!(partition.position_of(l0), Some(Position::new(0)));

    let leaving = partition
        .pivot(
            Position::new(0),
            structural_col(LpCol::new(0)),
            Status::AtLower,
        )
        .expect("pivot");
    assert_eq!(leaving, l0);
    assert!(!partition.is_all_logical());
    assert_eq!(
        partition.position_of(structural_col(LpCol::new(0))),
        Some(Position::new(0))
    );
    assert_eq!(partition.status(l0), Some(Status::AtLower));
    partition.verify().expect("valid after pivot");

    assert_eq!(
        partition.pivot(
            Position::new(0),
            structural_col(LpCol::new(0)),
            Status::AtLower
        ),
        Err(Error::NumericalFailure {
            stage: Stage::PartitionPivot
        })
    );
    assert_eq!(
        partition.pivot(
            Position::new(0),
            l0,
            Status::Basic {
                position: Position::new(1)
            }
        ),
        Err(Error::NumericalFailure {
            stage: Stage::PartitionPivot
        })
    );
}

#[test]
fn classify_col_maps_spaces_cleanly() {
    let s = structural_col(LpCol::new(2));
    assert_eq!(
        classify_col(3, 2, s),
        Ok(ColumnKind::Structural(LpCol::new(2)))
    );
    let l = logical_col(3, LpRow::new(1)).expect("l");
    assert_eq!(
        classify_col(3, 2, l),
        Ok(ColumnKind::Logical(LpRow::new(1)))
    );
    assert_eq!(
        classify_col(3, 2, logical_col(3, LpRow::new(2)).expect("oob")),
        Err(Error::DimensionMismatch)
    );
}

#[test]
fn basis_and_iterate_lifecycle_wires_real_drift_into_trigger() {
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -2,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(4)).expect("r0"),
            &[(x0, 2), (x1, 1)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(5)).expect("r1"),
            &[(x0, 1), (x1, 3)],
        )
        .expect("r1");
    let model = builder.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = SimplexPolicy::default();
    let numerics = policy.numerics();
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = crate::engine::bound::ScaledLp::from_view(view, &scaling, numerics).expect("lp");
    let costs = ScaledCosts::from_model(&model, &scaling).expect("costs");
    let mut basis = Basis::new_logical(view, numerics).expect("basis");
    let mut iterate = Iterate::initialize(view, &scaling, basis.partition(), &costs).expect("it");
    let mut ws = SimplexWorkspace::for_model(&model).expect("ws");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock);

    assert!(!basis.has_factor());
    basis
        .ensure_factor(&model, &scaling, numerics, &mut control)
        .expect("factor");
    let env = EvalEnv::new(WorkingView::from_model(&model), &scaling, &lp, numerics);
    iterate
        .recompute_duals(env, &costs, &basis, &mut ws, &mut control)
        .expect("duals");
    iterate
        .recompute_primal_basic(env, &basis, &mut ws, &mut control)
        .expect("primal");
    assert!(iterate.max_primal_residual(&model, &scaling) < 1e-12);

    // Real drift above trigger limit reports NeedsRefactor(NumericalDrift).
    let outcome = basis
        .pivot(
            env,
            super::PivotSpec {
                leaving: Position::new(0),
                entering: structural_col(x0),
                leaving_status: Status::AtUpper,
                residual: 1.0,
            },
            &mut ws,
            &mut control,
        )
        .expect("pivot");
    assert!(matches!(
        outcome,
        PivotOutcome::NeedsRefactor(RefactorReason::NumericalDrift { .. })
    ));
    assert_eq!(basis.eta_count(), Some(1));
    basis.partition().verify().expect("valid bijection");

    basis
        .reset_to_logical(view, &scaling, &mut iterate, numerics, &mut control)
        .expect("reset");
    assert_eq!(basis.eta_count(), Some(0));
    assert!(basis.partition().is_all_logical());
}

#[test]
fn status_helpers_cover_all_bounds_and_signs() {
    let fixed = Interval::point(7);
    assert_eq!(Status::default_nonbasic(fixed), (Status::Fixed, 7));

    let bounded = Interval::new(Endpoint::Finite(2), Endpoint::Finite(9)).expect("iv");
    assert_eq!(Status::default_nonbasic(bounded), (Status::AtLower, 2));

    let upper_only = Interval::new(Endpoint::Unbounded, Endpoint::Finite(-3)).expect("iv");
    assert_eq!(Status::default_nonbasic(upper_only), (Status::AtUpper, -3));

    assert_eq!(
        Status::default_nonbasic(Interval::unbounded()),
        (Status::SuperBasic, 0)
    );

    assert!((Status::AtLower.dual_violation(-0.5, 1e-7) - 0.5).abs() < 1e-15);
    assert_eq!(Status::AtLower.entering_sign(-0.5, 1e-7), Some(1.0));
    assert_eq!(Status::AtLower.entering_sign(0.5, 1e-7), None);
    assert_eq!(Status::AtUpper.entering_sign(0.25, 1e-7), Some(-1.0));
    assert_eq!(Status::SuperBasic.entering_sign(-0.2, 1e-7), Some(1.0));
    assert_eq!(Status::SuperBasic.entering_sign(0.2, 1e-7), Some(-1.0));
    assert_eq!(Status::Fixed.entering_sign(-10.0, 1e-7), None);
}

#[test]
fn basis_iterate_and_certificates_integrate_cleanly() {
    use milp_core::index::IndexVec;
    use milp_exact::value::Value;

    use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};

    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("x0");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(2)).expect("r0"),
            &[(x0, 1)],
        )
        .expect("r0");
    let model = builder.build().expect("model");
    let view = WorkingView::from_model(&model);
    let policy = SimplexPolicy::default();
    let numerics = policy.numerics();
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = crate::engine::bound::ScaledLp::from_view(view, &scaling, numerics).expect("lp");
    let costs = ScaledCosts::from_model(&model, &scaling).expect("costs");
    let mut basis = Basis::new_logical(view, numerics).expect("basis");
    let mut iterate = Iterate::initialize(view, &scaling, basis.partition(), &costs).expect("it");
    let mut ws = SimplexWorkspace::for_model(&model).expect("ws");
    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut control = RunControl::new(&mut clock);

    basis
        .ensure_factor(&model, &scaling, numerics, &mut control)
        .expect("factor");
    let env = EvalEnv::new(WorkingView::from_model(&model), &scaling, &lp, numerics);
    let outcome = basis
        .pivot(
            env,
            super::PivotSpec {
                leaving: Position::new(0),
                entering: structural_col(x0),
                leaving_status: Status::AtUpper,
                residual: 0.0,
            },
            &mut ws,
            &mut control,
        )
        .expect("pivot");
    assert_eq!(outcome, PivotOutcome::Accepted);
    iterate
        .recompute_duals(env, &costs, &basis, &mut ws, &mut control)
        .expect("duals");
    iterate
        .recompute_primal_basic(env, &basis, &mut ws, &mut control)
        .expect("primal");
    assert!(iterate.max_primal_residual(&model, &scaling) < 1e-12);

    let mut primal = IndexVec::new();
    primal.push(Value::from_i64(2)).expect("x0");
    let mut dual = IndexVec::new();
    dual.push(Value::from_i64(-1)).expect("y0");
    let cert = OptimalityCertificate::verify(&model, primal, dual).expect("opt");
    assert_eq!(cert.objective(), Value::from_i64(-2));
    cert.reverify(&model).expect("reverify");

    let mut inf_b = Model::builder();
    let ix = inf_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            0,
        )
        .expect("ix");
    let ir = inf_b
        .add_row_with_entries(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(-1)).expect("r"),
            &[(ix, 1)],
        )
        .expect("ir");
    let inf_model = inf_b.build().expect("inf");
    let farkas =
        FarkasCertificate::verify(&inf_model, &[(ir, Value::from_i64(-1))]).expect("farkas");
    farkas.reverify(&inf_model).expect("reverify");

    let mut unb_b = Model::builder();
    let ux = unb_b
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            -1,
        )
        .expect("ux");
    let unb_model = unb_b.build().expect("unb");
    let mut base = IndexVec::new();
    base.push(Value::ZERO).expect("0");
    let ray = UnboundedRayCertificate::verify(&unb_model, &base, &[(ux, Value::ONE)]).expect("ray");
    ray.reverify(&unb_model).expect("reverify");
}

proptest::proptest! {
    #[test]
    fn bitmap_and_scattered_preserve_sorted_support(
        len in 1_u32..64,
        ops in proptest::collection::vec((0_u32..64, -20_i32..20), 0..40),
    ) {
        use milp_core::index::BitSet;
        use milp_core::sparse::Scattered;

        let len_usize = usize::try_from(len).expect("small len");
        let mut bitmap: BitSet<LpCol> = BitSet::new(len);
        let mut scattered: Scattered<LpCol> = Scattered::new(len);
        let mut expected = vec![0.0_f64; len_usize];

        for (raw_idx, delta_i) in ops {
            let idx = raw_idx % len;
            let delta = f64::from(delta_i);
            let col = LpCol::new(idx);
            let _ = bitmap.insert(col);
            scattered.accumulate(col, delta, |cur, d| cur + d).expect("accumulate");
            if let Some(slot) = expected.get_mut(usize::try_from(idx).expect("small index")) {
                *slot += delta;
            }
        }

        let ones: Vec<LpCol> = bitmap.iter().collect();
        proptest::prop_assert!(ones.windows(2).all(|w| matches!(w, [a, b] if a < b)));
        proptest::prop_assert_eq!(ones.len(), usize::try_from(bitmap.count_ones()).expect("count"));

        let drained = scattered.drain_sorted();
        proptest::prop_assert_eq!(scattered.touched_count(), 0);
        proptest::prop_assert!(drained.windows(2).all(|w| matches!(w, [(a, _), (b, _)] if a < b)));
        for (idx, exp) in expected.iter().enumerate() {
            let col = LpCol::new(u32::try_from(idx).expect("small index"));
            let found = drained.iter().find(|&&(v, _)| v == col).map_or(0.0, |&(_, val)| val);
            proptest::prop_assert!((found - exp).abs() < 1e-12);
        }
    }

    #[test]
    fn sparse_matrix_transpose_matches_triplets(
        rows in 1_u32..8,
        cols in 1_u32..8,
        vals in proptest::collection::vec(
            proptest::prelude::Strategy::prop_filter(&(-5_i64..=5), "nonzero", |&v| v != 0),
            0..24,
        ),
        coords in proptest::collection::vec((0_u32..8, 0_u32..8), 0..24),
    ) {
        use milp_core::sparse::{Lines, Matrix};

        let mut seen = std::collections::BTreeSet::new();
        let mut triplets = Vec::new();
        let cols_usize = usize::try_from(cols).expect("small cols");
        let mut buckets: Vec<Vec<(LpRow, i64)>> = (0..cols_usize).map(|_| Vec::new()).collect();
        for ((r, c), v) in coords.into_iter().zip(vals) {
            let rr = r % rows;
            let cc = c % cols;
            if seen.insert((rr, cc)) {
                let row = LpRow::new(rr);
                let col = LpCol::new(cc);
                triplets.push((row, col, v));
                if let Some(bucket) = buckets.get_mut(usize::try_from(cc).expect("small col")) {
                    bucket.push((row, v));
                }
            }
        }
        let mut by_col = Lines::with_capacity(rows, cols_usize, triplets.len());
        for mut bucket in buckets {
            bucket.sort_by_key(|&(row, _)| row);
            by_col.push_line(bucket).expect("push_line");
        }
        let matrix = Matrix::from_columns(by_col).expect("matrix");
        proptest::prop_assert_eq!(matrix.nnz(), triplets.len());
        for &(row, col, v) in &triplets {
            let (row_cols, row_vals) = matrix.row(row).expect("row");
            let pos = row_cols.iter().position(|&k| k == col).expect("present");
            proptest::prop_assert_eq!(row_vals.get(pos).copied(), Some(v));
            let (col_rows, col_vals) = matrix.col(col).expect("col");
            let cpos = col_rows.iter().position(|&k| k == row).expect("present");
            proptest::prop_assert_eq!(col_vals.get(cpos).copied(), Some(v));
        }
    }
}

fn build_scaled_lp(model: &Model) -> ScaledLp {
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(&view, policy.scaling());
    ScaledLp::from_view(view, &scaling, policy.numerics()).expect("scaled_lp")
}

#[test]
fn crash_builds_full_triangular_basis_on_upper_and_lower_systems() {
    // 3x3 lower-triangular equalities with free/one-sided variables.
    let mut lb = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = lb.add_var(Interval::unbounded(), 1).expect("x0");
    let x1 = lb
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            2,
        )
        .expect("x1");
    let x2 = lb
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("x2");
    let _r0 = lb
        .add_row_with_entries(Interval::point(1), &[(x0, 1)])
        .expect("r0");
    let _r1 = lb
        .add_row_with_entries(Interval::point(3), &[(x0, 2), (x1, 1)])
        .expect("r1");
    let _r2 = lb
        .add_row_with_entries(Interval::point(4), &[(x0, 1), (x1, 2), (x2, 1)])
        .expect("r2");
    let lower_model = lb.build().expect("lower_model");
    let lower_lp = build_scaled_lp(&lower_model);

    let mut clock1 = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl1 = RunControl::new(&mut clock1);
    let p_dual = crash::build_basis(&lower_lp, crash::CrashMode::Dual, &mut ctrl1).expect("dual");
    p_dual.verify().expect("valid dual bijection");
    assert_eq!(p_dual.basic_cols().len(), lower_model.row_count());
    assert!(!p_dual.is_all_logical());
    assert!(ctrl1.now().get() > 0);
    assert!(p_dual.is_basic(structural_col(x0)));
    assert!(p_dual.is_basic(structural_col(x1)));
    assert!(p_dual.is_basic(structural_col(x2)));

    // Determinism check: repeated run produces identical partition.
    let mut clock2 = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl2 = RunControl::new(&mut clock2);
    let p_dual_repeat =
        crash::build_basis(&lower_lp, crash::CrashMode::Dual, &mut ctrl2).expect("dual repeat");
    assert_eq!(p_dual, p_dual_repeat);

    // 3x3 upper-triangular equalities.
    let mut ub = Model::builder().with_sense(ObjSense::Minimize);
    let y0 = ub
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("y0");
    let y1 = ub
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("y1");
    let y2 = ub
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("y2");
    let _u0 = ub
        .add_row_with_entries(Interval::point(4), &[(y0, 1), (y1, 2), (y2, 1)])
        .expect("u0");
    let _u1 = ub
        .add_row_with_entries(Interval::point(3), &[(y1, 1), (y2, 2)])
        .expect("u1");
    let _u2 = ub
        .add_row_with_entries(Interval::point(1), &[(y2, 1)])
        .expect("u2");
    let upper_model = ub.build().expect("upper_model");
    let upper_lp = build_scaled_lp(&upper_model);

    let mut clock3 = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl3 = RunControl::new(&mut clock3);
    let p_primal =
        crash::build_basis(&upper_lp, crash::CrashMode::Primal, &mut ctrl3).expect("primal");
    p_primal.verify().expect("valid primal bijection");
    assert_eq!(p_primal.basic_cols().len(), upper_model.row_count());
    assert!(p_primal.is_basic(structural_col(y0)));
    assert!(p_primal.is_basic(structural_col(y1)));
    assert!(p_primal.is_basic(structural_col(y2)));

    // Verify basis matrix is genuinely factorizable (nonsingular).
    let policy = SimplexPolicy::default();
    let view = WorkingView::from_model(&upper_model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let mut basis = Basis::from_partition(p_primal, policy.numerics());
    basis
        .ensure_factor(&upper_model, &scaling, policy.numerics(), &mut ctrl3)
        .expect("crash basis is nonsingular");
}

#[test]
fn crash_orients_nonbasic_statuses_and_falls_back_on_degenerate_models() {
    // Nonbasic two-sided variables on an empty-row model orient differently in Dual vs Primal.
    let mut nb = Model::builder().with_sense(ObjSense::Minimize);
    let x_neg = nb
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("x_neg");
    let x_pos = nb
        .add_var(
            Interval::new(Endpoint::Finite(-5), Endpoint::Finite(1)).expect("iv"),
            4,
        )
        .expect("x_pos");
    let x_fixed = nb.add_var(Interval::point(2), -9).expect("x_fixed");
    let x_free = nb.add_var(Interval::unbounded(), 1).expect("x_free");
    let empty_rows_model = nb.build().expect("empty_rows_model");
    let empty_rows_lp = build_scaled_lp(&empty_rows_model);

    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock);
    let dual = crash::build_basis(&empty_rows_lp, crash::CrashMode::Dual, &mut ctrl).expect("d");
    dual.verify().expect("valid");
    assert!(dual.is_all_logical());
    assert_eq!(dual.status(structural_col(x_neg)), Some(Status::AtUpper));
    assert_eq!(dual.status(structural_col(x_pos)), Some(Status::AtLower));
    assert_eq!(dual.status(structural_col(x_fixed)), Some(Status::Fixed));
    assert_eq!(
        dual.status(structural_col(x_free)),
        Some(Status::SuperBasic)
    );

    let primal =
        crash::build_basis(&empty_rows_lp, crash::CrashMode::Primal, &mut ctrl).expect("p");
    primal.verify().expect("valid");
    assert!(primal.is_all_logical());
    assert_eq!(primal.status(structural_col(x_neg)), Some(Status::AtLower));
    assert_eq!(primal.status(structural_col(x_pos)), Some(Status::AtUpper));

    // All-free rows and all-fixed columns fall back cleanly to all-logical.
    let mut deg = Model::builder().with_sense(ObjSense::Minimize);
    let fx = deg.add_var(Interval::point(3), 1).expect("fx");
    let fr = deg.add_var(Interval::unbounded(), 1).expect("fr");
    let _free_row = deg
        .add_row_with_entries(Interval::unbounded(), &[(fr, 5)])
        .expect("free_row");
    let _eq_fixed = deg
        .add_row_with_entries(Interval::point(6), &[(fx, 2)])
        .expect("eq_fixed");
    let deg_model = deg.build().expect("deg_model");
    let deg_lp = build_scaled_lp(&deg_model);
    let deg_part = crash::build_basis(&deg_lp, crash::CrashMode::Dual, &mut ctrl).expect("deg");
    deg_part.verify().expect("valid");
    assert!(deg_part.is_all_logical());

    // Early cancel returns valid all-logical partition.
    let cancel = milp_core::clock::CancelToken::new();
    cancel.cancel();
    let mut cancel_clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut cancel_ctrl = RunControl::new(&mut cancel_clock).with_cancel(&cancel);
    let cancelled =
        crash::build_basis(&deg_lp, crash::CrashMode::Dual, &mut cancel_ctrl).expect("cancelled");
    cancelled.verify().expect("valid");
    assert!(cancelled.is_all_logical());
}

#[test]
fn crash_rejects_weak_diagonal_ratio_and_factors_dense_core() {
    // Column x0 has giant entry 10_000 in free row r0 and tiny entry 1 in equality row r1,
    // so ratio is 1e-4 < 1e-3 and r1 must NOT pivot on x0.
    let mut wb = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = wb
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Unbounded).expect("iv"),
            1,
        )
        .expect("x0");
    let _free = wb
        .add_row_with_entries(Interval::unbounded(), &[(x0, 10_000)])
        .expect("free");
    let _eq = wb
        .add_row_with_entries(Interval::point(1), &[(x0, 1)])
        .expect("eq");
    let weak_model = wb.build().expect("weak_model");
    let policy = SimplexPolicy::default().with_scaling(crate::policy::ScalingMode::Off);
    let view = WorkingView::from_model(&weak_model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let weak_lp = ScaledLp::from_view(view, &scaling, policy.numerics()).expect("weak_lp");

    let mut clock = DetClock::new(WorkerId::new(0), FamilyWeights::default());
    let mut ctrl = RunControl::new(&mut clock);
    let weak_part = crash::build_basis(&weak_lp, crash::CrashMode::Dual, &mut ctrl).expect("weak");
    weak_part.verify().expect("valid");
    assert!(weak_part.is_all_logical());

    // 2x2 dense equality system still picks a valid nonsingular triangular structural pivot.
    let mut db = Model::builder().with_sense(ObjSense::Minimize);
    let d0 = db
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -3,
        )
        .expect("d0");
    let d1 = db
        .add_var(
            Interval::new(Endpoint::Finite(0), Endpoint::Finite(5)).expect("iv"),
            -2,
        )
        .expect("d1");
    let _dr0 = db
        .add_row_with_entries(Interval::point(4), &[(d0, 2), (d1, 1)])
        .expect("dr0");
    let _dr1 = db
        .add_row_with_entries(Interval::point(5), &[(d0, 1), (d1, 3)])
        .expect("dr1");
    let dense_model = db.build().expect("dense_model");
    let dense_lp = build_scaled_lp(&dense_model);
    let dense_part =
        crash::build_basis(&dense_lp, crash::CrashMode::Dual, &mut ctrl).expect("dense");
    dense_part.verify().expect("valid");
    assert!(!dense_part.is_all_logical());
    let d_policy = SimplexPolicy::default();
    let d_view = WorkingView::from_model(&dense_model);
    let d_scaling = Scaling::compute(&d_view, d_policy.scaling());
    let mut basis = Basis::from_partition(dense_part, d_policy.numerics());
    basis
        .ensure_factor(&dense_model, &d_scaling, d_policy.numerics(), &mut ctrl)
        .expect("dense core basis is nonsingular");
}
