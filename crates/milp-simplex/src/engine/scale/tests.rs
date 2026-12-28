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
