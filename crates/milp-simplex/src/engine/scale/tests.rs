use std::cmp::Ordering;

use milp_core::domain::{Endpoint, Interval};

use super::{DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES, Scaling};
use crate::engine::bound::WorkingView;
use crate::error::Error;
use crate::model::Model;
use crate::policy::ScalingMode;
use crate::slot::{LpCol, LpRow};

fn box_bound(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("valid")
}

#[test]
fn equilibration_reduces_spread_and_preserves_consistency() {
    let mut builder = Model::builder();
    let x0 = builder.add_var(box_bound(0, 100), 10).expect("x0");
    let x1 = builder.add_var(box_bound(0, 100), 20).expect("x1");
    let r0 = builder
        .add_row_with_entries(box_bound(0, 1_024), &[(x0, 1), (x1, 1_024)])
        .expect("r0");
    let r1 = builder
        .add_row_with_entries(box_bound(0, 1_048_576), &[(x0, 1_024), (x1, 1_048_576)])
        .expect("r1");
    let model = builder.build().expect("model");
    let view = WorkingView::from_model(&model);

    let off = Scaling::compute(&view, ScalingMode::Off);
    assert!(off.is_identity());
    let raw_spread = off.max_spread(&model).expect("spread");

    let eq = Scaling::equilibrate(&view, DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES);
    assert!(!eq.is_identity());
    let scaled_spread = eq.max_spread(&model).expect("spread");
    assert!(scaled_spread.total_cmp(&raw_spread).is_lt());

    // Out-of-bounds exponent lookups return DimensionMismatch instead of silently returning 0.
    assert_eq!(eq.col_exp(LpCol::new(99)), Err(Error::DimensionMismatch));
    assert_eq!(eq.row_exp(LpRow::new(99)), Err(Error::DimensionMismatch));

    // Verify exact round-trip of primal, dual, and row scaling maps.
    let x_orig = 5.5_f64;
    let x_rt = eq
        .unscale_primal(x0, eq.scale_primal(x0, x_orig).expect("sp"))
        .expect("up");
    assert_eq!(x_rt.total_cmp(&x_orig), Ordering::Equal);

    let y_orig = -2.25_f64;
    let y_rt = eq
        .unscale_dual(r0, eq.scale_dual(r0, y_orig).expect("sd"))
        .expect("ud");
    assert_eq!(y_rt.total_cmp(&y_orig), Ordering::Equal);

    let b_orig = 16.0_f64;
    let b_rt = eq
        .unscale_row_value(r1, eq.scale_row_value(r1, b_orig).expect("sr"))
        .expect("ur");
    assert_eq!(b_rt.total_cmp(&b_orig), Ordering::Equal);

    // Scaled row dot product equals scaled RHS exactly for power-of-two entries.
    let x_vals = [(x0, 3.0_f64), (x1, 1.5_f64)];
    let orig_lhs = 1024.0 * 3.0 + 1_048_576.0 * 1.5;
    let scaled_lhs = eq.scale_coeff(r1, x0, 1024.0).expect("sc")
        * eq.scale_primal(x0, x_vals[0].1).expect("sp")
        + eq.scale_coeff(r1, x1, 1_048_576.0).expect("sc")
            * eq.scale_primal(x1, x_vals[1].1).expect("sp");
    assert_eq!(
        scaled_lhs.total_cmp(&eq.scale_row_value(r1, orig_lhs).expect("sr")),
        Ordering::Equal
    );
}

#[test]
fn equilibration_caps_excessive_max_exp() {
    let mut builder = Model::builder();
    let x0 = builder.add_var(box_bound(0, 10), 1).expect("x0");
    let x1 = builder.add_var(box_bound(0, 10), 1).expect("x1");
    let _r0 = builder
        .add_row_with_entries(box_bound(0, 100), &[(x0, 1), (x1, 1024)])
        .expect("r0");
    let model = builder.build().expect("model");

    let eq = Scaling::equilibrate(&WorkingView::from_model(&model), u32::MAX, 2);
    assert_eq!(eq.max_exp(), 60);
}

#[test]
fn equilibration_is_deterministic_bounded_and_improves_ill_conditioned_spread() {
    assert_eq!(DEFAULT_MAX_PASSES, 16);

    // Skewed 4x4 matrix with raw spread 2^36 and extreme cost/bound magnitudes.
    let mut builder = Model::builder();
    let x0 = builder.add_var(box_bound(0, 1_000_000), 1).expect("x0");
    let x1 = builder.add_var(box_bound(0, 1_000), 1_048_576).expect("x1");
    let x2 = builder
        .add_var(box_bound(0, 100), 1_073_741_824)
        .expect("x2");
    let x3 = builder.add_var(box_bound(0, 10), i64::MAX / 4).expect("x3");
    let r0 = builder
        .add_row_with_entries(
            box_bound(0, 1_048_576),
            &[(x0, 1), (x1, 1_024), (x2, 1_048_576), (x3, 1)],
        )
        .expect("r0");
    let r1 = builder
        .add_row_with_entries(
            box_bound(0, 1_073_741_824),
            &[(x0, 1_024), (x1, 1_048_576), (x2, 1_073_741_824)],
        )
        .expect("r1");
    let r2 = builder
        .add_row_with_entries(
            box_bound(0, 1_099_511_627_776),
            &[
                (x0, 1_048_576),
                (x2, 1_099_511_627_776),
                (x3, 1_073_741_824),
            ],
        )
        .expect("r2");
    let r3 = builder
        .add_row_with_entries(box_bound(0, 16), &[(x0, 1), (x3, 1_024)])
        .expect("r3");
    let model = builder.build().expect("model");
    let view = WorkingView::from_model(&model);

    let off = Scaling::compute(&view, ScalingMode::Off);
    let raw_spread = off.max_spread(&model).expect("raw spread");

    let first = Scaling::compute(&view, ScalingMode::Equilibrate);
    let second = Scaling::compute(&view, ScalingMode::Equilibrate);
    assert_eq!(first, second);

    let scaled_spread = first.max_spread(&model).expect("scaled spread");
    assert!(
        scaled_spread.total_cmp(&(raw_spread / 64.0)).is_lt(),
        "expected strong spread reduction: raw={raw_spread}, scaled={scaled_spread}"
    );
    assert_eq!(
        first.max_exp(),
        i32::try_from(DEFAULT_MAX_EXP).expect("exp")
    );
    for row in [r0, r1, r2, r3] {
        let exp = first.row_exp(row).expect("row exp");
        assert!(exp.abs() <= first.max_exp());
        assert!(exp.abs() <= 60);
    }
    for col in [x0, x1, x2, x3] {
        let exp = first.col_exp(col).expect("col exp");
        assert!(exp.abs() <= first.max_exp());
        assert!(exp.abs() <= 60);
    }

    // Even with an unbounded request, every row/col exponent stays capped within MAX_ALLOWED_EXP.
    let wide = Scaling::equilibrate(&view, u32::MAX, DEFAULT_MAX_PASSES);
    assert_eq!(wide.max_exp(), 60);
    for row in [r0, r1, r2, r3] {
        assert!(wide.row_exp(row).expect("row exp").abs() <= 60);
    }
    for col in [x0, x1, x2, x3] {
        assert!(wide.col_exp(col).expect("col exp").abs() <= 60);
    }
}

#[test]
fn equilibration_handles_well_scaled_and_zero_nnz_models() {
    let mut empty_builder = Model::builder();
    let _x = empty_builder.add_var(box_bound(0, 1), 1).expect("x");
    let empty_model = empty_builder.build().expect("empty");
    let empty_eq = Scaling::compute(
        &WorkingView::from_model(&empty_model),
        ScalingMode::Equilibrate,
    );
    assert!(empty_eq.is_identity());

    let mut unit_builder = Model::builder();
    let x0 = unit_builder.add_var(box_bound(0, 1), 1).expect("x0");
    let x1 = unit_builder.add_var(box_bound(0, 1), 2).expect("x1");
    let _r0 = unit_builder
        .add_row_with_entries(box_bound(0, 2), &[(x0, 1), (x1, 1)])
        .expect("r0");
    let unit_model = unit_builder.build().expect("unit");
    let unit_eq = Scaling::compute(
        &WorkingView::from_model(&unit_model),
        ScalingMode::Equilibrate,
    );
    let spread = unit_eq.max_spread(&unit_model).expect("spread");
    assert!(spread.total_cmp(&2.0).is_le());
}
