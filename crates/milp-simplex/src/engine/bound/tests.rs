use milp_core::domain::{BoundSide, Endpoint, Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_exact::wide::Wide;

use super::{BoundOverlay, ScaledLp, ScaledRange, WorkingView};
use crate::engine::scale::Scaling;
use crate::error::Error;
use crate::model::Model;
use crate::policy::{ScalingMode, SimplexPolicy};
use crate::slot::{LpCol, LpRow, logical_col, structural_col};

fn is_row_redundant(
    model: &Model,
    bounds: &IndexVec<LpCol, Interval<i64>>,
    row_bounds: &IndexVec<LpRow, Interval<i64>>,
    row: LpRow,
) -> Result<bool, Error> {
    let activity = model.implied_row_activity(bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);
    let lo_ok = activity.lower().cmp_lower(&target_lo).is_ge();
    let hi_ok = activity.upper().cmp_upper(&target_hi).is_le();
    Ok(lo_ok && hi_ok)
}

fn is_row_infeasible(
    model: &Model,
    bounds: &IndexVec<LpCol, Interval<i64>>,
    row_bounds: &IndexVec<LpRow, Interval<i64>>,
    row: LpRow,
) -> Result<bool, Error> {
    let activity = model.implied_row_activity(bounds, row)?;
    let target = row_bounds.get(row).ok_or(Error::DimensionMismatch)?;
    let target_lo = target.lower().map(Wide::from_i64);
    let target_hi = target.upper().map(Wide::from_i64);
    let above = activity.lower().cmp_lower(&target_hi).is_gt()
        && activity.lower().is_finite()
        && target_hi.is_finite();
    let below = activity.upper().cmp_upper(&target_lo).is_lt()
        && activity.upper().is_finite()
        && target_lo.is_finite();
    Ok(above || below)
}

fn build_model() -> Model {
    let mut builder = Model::builder().with_sense(ObjSense::Minimize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(1), Endpoint::Finite(4)).expect("iv"),
            1,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Finite(-2), Endpoint::Finite(3)).expect("iv"),
            2,
        )
        .expect("x1");
    let _r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(-10), Endpoint::Finite(20)).expect("r0"),
            &[(x0, 2), (x1, -3)],
        )
        .expect("r0");
    let _r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(100), Endpoint::Unbounded).expect("r1"),
            &[(x0, 1), (x1, 1)],
        )
        .expect("r1");
    builder.build().expect("model")
}

#[test]
fn tighten_and_restore_bounds_with_session_and_order_checks() {
    let model = build_model();
    let mut overlay = BoundOverlay::new();
    let mut other_overlay = BoundOverlay::new();

    // Non-tightening returns None.
    assert_eq!(
        overlay
            .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(0))
            .expect("noop"),
        None
    );

    // Reject i64::MIN and empty intersection.
    assert_eq!(
        overlay.tighten_col(
            &model,
            LpCol::new(0),
            BoundSide::Lower,
            Endpoint::Finite(i64::MIN),
        ),
        Err(Error::InvalidBound)
    );
    assert_eq!(
        overlay.tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(5)),
        Err(Error::InvalidBound)
    );

    let ch1 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten1")
        .expect("some");
    let ch2 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(3))
        .expect("tighten2")
        .expect("some");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(3)
    );

    // Foreign session and out-of-order restores fail cleanly.
    assert_eq!(
        other_overlay.restore(&model, &ch2),
        Err(Error::InvalidBound)
    );
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));

    overlay.restore(&model, &ch2).expect("restore2");
    overlay.restore(&model, &ch1).expect("restore1");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(1)
    );

    let rch = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row")
        .expect("some");
    overlay.restore(&model, &rch).expect("restore row");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .row_bounds(LpRow::new(0))
            .and_then(|iv| iv.upper().as_finite().copied()),
        Some(20)
    );
}

#[test]
fn stale_bound_change_cannot_replay_after_restore_and_retighten() {
    let model = build_model();
    let mut overlay = BoundOverlay::new();

    let ch1 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten1")
        .expect("some");
    overlay.restore(&model, &ch1).expect("restore1");
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));

    let ch2 = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("tighten2")
        .expect("some");
    assert_eq!(overlay.restore(&model, &ch1), Err(Error::InvalidBound));
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(2)
    );
    overlay.restore(&model, &ch2).expect("restore2");
    assert_eq!(
        WorkingView::from_bounds(&model, &overlay)
            .col_bounds(LpCol::new(0))
            .and_then(|iv| iv.lower().as_finite().copied()),
        Some(1)
    );

    let rch1 = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row1")
        .expect("some");
    overlay.restore(&model, &rch1).expect("restore row1");
    let rch2 = overlay
        .tighten_row(
            &model,
            LpRow::new(0),
            BoundSide::Upper,
            Endpoint::Finite(10),
        )
        .expect("tighten row2")
        .expect("some");
    assert_eq!(overlay.restore(&model, &rch1), Err(Error::InvalidBound));
    overlay.restore(&model, &rch2).expect("restore row2");
    assert!(overlay.is_empty());
}

#[test]
fn exact_implied_activity_detects_redundancy_and_infeasibility() {
    let model = build_model();
    let act0 = model
        .implied_row_activity(model.bounds(), LpRow::new(0))
        .expect("act0");
    assert_eq!(act0.lower(), &Endpoint::Finite(Wide::from_i64(-7)));
    assert_eq!(act0.upper(), &Endpoint::Finite(Wide::from_i64(14)));
    assert!(
        is_row_redundant(&model, model.bounds(), model.row_bounds(), LpRow::new(0)).expect("r")
    );
    assert!(
        !is_row_infeasible(&model, model.bounds(), model.row_bounds(), LpRow::new(0)).expect("i")
    );
    assert!(
        is_row_infeasible(&model, model.bounds(), model.row_bounds(), LpRow::new(1)).expect("i")
    );
    assert!(
        !is_row_redundant(&model, model.bounds(), model.row_bounds(), LpRow::new(1)).expect("r")
    );
}

#[test]
fn implied_activity_handles_large_i64_without_overflow() {
    let big = i64::MAX / 2;
    let mut builder = Model::builder();
    let x0 = builder.add_var(Interval::point(big), 0).expect("x0");
    let _r0 = builder
        .add_row_with_entries(Interval::unbounded(), &[(x0, big)])
        .expect("r0");
    let model = builder.build().expect("model");
    let act = model
        .implied_row_activity(model.bounds(), LpRow::new(0))
        .expect("act");
    let expected = Wide::from_i64(big)
        .checked_mul(&Wide::from_i64(big))
        .expect("mul");
    assert_eq!(act.lower(), &Endpoint::Finite(expected));
    assert_eq!(act.upper(), &Endpoint::Finite(expected));
}

#[test]
fn scaled_lp_matches_working_view_and_scaling_bit_for_bit() {
    use milp_core::util::i64_to_f64;

    let mut builder = Model::builder().with_sense(ObjSense::Maximize);
    let x0 = builder
        .add_var(
            Interval::new(Endpoint::Finite(2), Endpoint::Finite(16)).expect("iv0"),
            7,
        )
        .expect("x0");
    let x1 = builder
        .add_var(
            Interval::new(Endpoint::Unbounded, Endpoint::Finite(8)).expect("iv1"),
            -3,
        )
        .expect("x1");
    let x2 = builder.add_var(Interval::unbounded(), 5).expect("x2");
    let r0 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(-64), Endpoint::Finite(128)).expect("r0"),
            &[(x0, 1024), (x1, -1), (x2, 32)],
        )
        .expect("r0");
    let r1 = builder
        .add_row_with_entries(
            Interval::new(Endpoint::Finite(12), Endpoint::Unbounded).expect("r1"),
            &[(x0, 1), (x1, 512)],
        )
        .expect("r1");
    let model = builder.build().expect("model");
    let policy = SimplexPolicy::default().with_scaling(ScalingMode::Equilibrate);
    let numerics = policy.numerics();
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = ScaledLp::from_view(view, &scaling, numerics).expect("scaled_lp");

    assert_eq!(lp.var_count(), model.var_count());
    assert_eq!(lp.row_count(), model.row_count());
    assert_eq!(lp.col_count(), model.var_count() + model.row_count());
    assert_eq!(lp.nnz(), model.nnz());
    assert_eq!(
        lp.matrix().by_col().line_count(),
        model.by_col().line_count()
    );
    assert_eq!(
        lp.matrix().by_row().line_count(),
        model.by_row().line_count()
    );
    assert_eq!(lp.bounds().as_index_vec().len(), lp.col_count());
    assert_eq!(lp.min_costs().len(), lp.col_count());

    for col in model.bounds().keys() {
        let (exp_rows, exp_coeffs) = model.col(col).expect("col");
        let (got_rows, got_vals) = lp.col_entries(col).expect("scaled col");
        assert_eq!(got_rows, exp_rows);
        for ((&row, &coeff), &got) in exp_rows.iter().zip(exp_coeffs).zip(got_vals) {
            let expected = scaling
                .scale_coeff(row, col, i64_to_f64(coeff))
                .expect("scale_coeff");
            assert!(got.total_cmp(&expected).is_eq());
        }

        let ext = structural_col(col);
        let (lo_opt, hi_opt) = view.scaled_col_bounds(ext, &scaling).expect("view bounds");
        let range = lp.col_range(col).expect("col_range");
        assert!(
            range
                .lower
                .total_cmp(&lo_opt.unwrap_or(f64::NEG_INFINITY))
                .is_eq()
        );
        assert!(
            range
                .upper
                .total_cmp(&hi_opt.unwrap_or(f64::INFINITY))
                .is_eq()
        );
        let ext_range = lp.range(ext).expect("ext range");
        assert!(ext_range.lower_tol.total_cmp(&range.lower_tol).is_eq());
        assert!(ext_range.upper_tol.total_cmp(&range.upper_tol).is_eq());
        assert_eq!(ext_range.is_fixed(), range.is_fixed());

        let min_cost = model.min_obj_coeff(col).expect("min_cost");
        let expected_cost = scaling
            .scale_obj(col, i64_to_f64(min_cost))
            .expect("scale_obj");
        assert!(
            lp.var_cost(col)
                .expect("var_cost")
                .total_cmp(&expected_cost)
                .is_eq()
        );
        assert!(
            lp.min_cost(ext)
                .expect("min_cost ext")
                .total_cmp(&expected_cost)
                .is_eq()
        );
    }

    for row in [r0, r1] {
        let (exp_cols, exp_coeffs) = model.row(row).expect("row");
        let (got_cols, got_vals) = lp.row_entries(row).expect("scaled row");
        assert_eq!(got_cols, exp_cols);
        for ((&col, &coeff), &got) in exp_cols.iter().zip(exp_coeffs).zip(got_vals) {
            let expected = scaling
                .scale_coeff(row, col, i64_to_f64(coeff))
                .expect("scale_coeff");
            assert!(got.total_cmp(&expected).is_eq());
        }

        let ext = logical_col(model.var_count(), row).expect("log");
        let (lo_opt, hi_opt) = view
            .scaled_col_bounds(ext, &scaling)
            .expect("view row bounds");
        let range = lp.row_range(row).expect("row_range");
        assert!(
            range
                .lower
                .total_cmp(&lo_opt.unwrap_or(f64::NEG_INFINITY))
                .is_eq()
        );
        assert!(
            range
                .upper
                .total_cmp(&hi_opt.unwrap_or(f64::INFINITY))
                .is_eq()
        );
        assert!(lp.min_cost(ext).expect("log cost").total_cmp(&0.0).is_eq());
    }
}

#[test]
fn scaled_lp_incremental_updates_and_sync_from_view() {
    let model = build_model();
    let policy = SimplexPolicy::default();
    let numerics = policy.numerics();
    let mut overlay = BoundOverlay::new();
    let base_view = WorkingView::from_model(&model);
    let scaling = Scaling::compute(&base_view, policy.scaling());
    let mut lp = ScaledLp::from_view(base_view, &scaling, numerics).expect("lp");

    let new_col_iv = Interval::new(Endpoint::Finite(2), Endpoint::Finite(3)).expect("iv");
    let ch_col = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Lower, Endpoint::Finite(2))
        .expect("t")
        .expect("some");
    let _ = overlay
        .tighten_col(&model, LpCol::new(0), BoundSide::Upper, Endpoint::Finite(3))
        .expect("t");
    let new_row_iv = Interval::new(Endpoint::Finite(-10), Endpoint::Finite(5)).expect("riv");
    let _ = overlay
        .tighten_row(&model, LpRow::new(0), BoundSide::Upper, Endpoint::Finite(5))
        .expect("tr");

    lp.update_col_bound(LpCol::new(0), new_col_iv, &scaling, numerics)
        .expect("update col");
    lp.update_row_bound(LpRow::new(0), new_row_iv, &scaling, numerics)
        .expect("update row");

    let tightened_view = WorkingView::from_bounds(&model, &overlay);
    let rebuilt = ScaledLp::from_view(tightened_view, &scaling, numerics).expect("rebuilt");

    for col_idx in 0..lp.col_count() {
        let col = crate::slot::Col::new(u32::try_from(col_idx).expect("small"));
        let a = lp.range(col).expect("a");
        let b = rebuilt.range(col).expect("b");
        assert!(a.lower.total_cmp(&b.lower).is_eq());
        assert!(a.upper.total_cmp(&b.upper).is_eq());
        assert!(a.lower_tol.total_cmp(&b.lower_tol).is_eq());
        assert!(a.upper_tol.total_cmp(&b.upper_tol).is_eq());
        assert_eq!(a.is_fixed(), b.is_fixed());
    }

    assert_eq!(
        lp.update_col_bound(LpCol::new(9), new_col_iv, &scaling, numerics),
        Err(Error::DimensionMismatch)
    );
    assert_eq!(
        lp.update_row_bound(LpRow::new(9), new_row_iv, &scaling, numerics),
        Err(Error::DimensionMismatch)
    );

    // Sync from base view restores original ranges in place.
    let _ = ch_col;
    lp.sync_from_view(base_view, &scaling, numerics)
        .expect("sync");
    let fresh = ScaledLp::from_view(base_view, &scaling, numerics).expect("fresh");
    for col_idx in 0..lp.col_count() {
        let col = crate::slot::Col::new(u32::try_from(col_idx).expect("small"));
        let a = lp.range(col).expect("a");
        let b = fresh.range(col).expect("b");
        assert!(a.lower.total_cmp(&b.lower).is_eq());
        assert!(a.upper.total_cmp(&b.upper).is_eq());
        assert!(a.lower_tol.total_cmp(&b.lower_tol).is_eq());
        assert!(a.upper_tol.total_cmp(&b.upper_tol).is_eq());
        assert_eq!(a.is_fixed(), b.is_fixed());
    }

    let free = ScaledRange::from_scaled(f64::NEG_INFINITY, f64::INFINITY, false, numerics);
    assert!(free.is_free());
    assert!(!free.is_fixed());
    assert!(free.lower_opt().is_none());
    assert!(free.upper_opt().is_none());
    assert!(free.is_within(1e20));
    assert!(!free.is_within(f64::NAN));
}

#[test]
fn scaled_range_preserves_exact_fixed_above_f64_precision() {
    let policy = SimplexPolicy::default().with_scaling(ScalingMode::Off);
    let numerics = policy.numerics();
    let base = 1_i64 << 53;
    let near_iv = Interval::new(Endpoint::Finite(base), Endpoint::Finite(base + 1)).expect("iv");
    let point_iv = Interval::point(base);

    let mut builder = Model::builder();
    let c0 = builder.add_var(near_iv, 1).expect("c0");
    let c1 = builder.add_var(point_iv, 1).expect("c1");
    let r0 = builder
        .add_row_with_entries(near_iv, &[(c0, 1)])
        .expect("r0");
    let r1 = builder
        .add_row_with_entries(point_iv, &[(c1, 1)])
        .expect("r1");
    let model = builder.build().expect("model");
    let view = WorkingView::from_model(&model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = ScaledLp::from_view(view, &scaling, numerics).expect("lp");

    let col0 = lp.col_range(c0).expect("col0");
    assert!(col0.lower.total_cmp(&col0.upper).is_eq());
    assert!(!col0.is_fixed());
    assert!(
        !view
            .ext_col_bounds(structural_col(c0))
            .expect("ext")
            .is_fixed()
    );

    let col1 = lp.col_range(c1).expect("col1");
    assert!(col1.is_fixed());
    assert!(
        view.ext_col_bounds(structural_col(c1))
            .expect("ext")
            .is_fixed()
    );

    let row0 = lp.row_range(r0).expect("row0");
    assert!(row0.lower.total_cmp(&row0.upper).is_eq());
    assert!(!row0.is_fixed());
    let row0_ext = logical_col(model.var_count(), r0).expect("row0_ext");
    assert!(!view.ext_col_bounds(row0_ext).expect("ext").is_fixed());

    let row1 = lp.row_range(r1).expect("row1");
    assert!(row1.is_fixed());
    let row1_ext = logical_col(model.var_count(), r1).expect("row1_ext");
    assert!(view.ext_col_bounds(row1_ext).expect("ext").is_fixed());
}

#[test]
fn scaled_range_applies_per_side_tolerances() {
    let policy = SimplexPolicy::default();
    let numerics = policy.numerics();
    let asym = ScaledRange::from_scaled(0.0, 1e12, false, numerics);
    let lo_tol = numerics.primal_tol_for(0.0);
    let hi_tol = numerics.primal_tol_for(1e12);
    assert!(asym.lower_tol.total_cmp(&lo_tol).is_eq());
    assert!(asym.upper_tol.total_cmp(&hi_tol).is_eq());
    assert!(!asym.is_within(-0.05));
    assert!(!asym.is_within(-2.0 * lo_tol));
    assert!(asym.is_within(-0.5 * lo_tol));
    assert!(asym.is_within(1e12 + 0.5 * hi_tol));
    assert!(!asym.is_within(1e12 + 2.0 * hi_tol));

    let lower_only = ScaledRange::from_scaled(0.0, f64::INFINITY, false, numerics);
    assert!(lower_only.lower_tol.total_cmp(&lo_tol).is_eq());
    assert!(!lower_only.is_within(-2.0 * lo_tol));
    assert!(lower_only.is_within(1e20));

    let upper_only = ScaledRange::from_scaled(f64::NEG_INFINITY, 1e12, false, numerics);
    assert!(upper_only.upper_tol.total_cmp(&hi_tol).is_eq());
    assert!(upper_only.is_within(-1e20));
    assert!(!upper_only.is_within(1e12 + 2.0 * hi_tol));
}
