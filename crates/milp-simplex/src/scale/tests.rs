use std::cmp::Ordering;

use milp_core::domain::{Endpoint, Interval};

use super::{DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES, Scaling, floor_log2_u64, mul_pow2};
use crate::model::Model;
use crate::policy::ScalingMode;

fn box_bound(lo: i64, hi: i64) -> Interval<i64> {
    Interval::new(Endpoint::Finite(lo), Endpoint::Finite(hi)).expect("valid")
}

#[test]
fn floor_log2_and_scale_pow2_are_exact() {
    assert_eq!(floor_log2_u64(0), None);
    assert_eq!(floor_log2_u64(1), Some(0));
    assert_eq!(floor_log2_u64(2), Some(1));
    assert_eq!(floor_log2_u64(7), Some(2));
    assert_eq!(floor_log2_u64(1_u64 << 62), Some(62));
    assert_eq!(floor_log2_u64(u64::MAX), Some(63));

    assert_eq!(mul_pow2(3.0, 4).total_cmp(&48.0), Ordering::Equal);
    assert_eq!(mul_pow2(48.0, -4).total_cmp(&3.0), Ordering::Equal);
    assert_eq!(mul_pow2(0.0, 50).total_cmp(&0.0), Ordering::Equal);
    assert_eq!(mul_pow2(-0.0, 50).total_cmp(&-0.0), Ordering::Equal);
    assert_eq!(mul_pow2(7.5, 0).total_cmp(&7.5), Ordering::Equal);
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

    let off = Scaling::compute(&model, ScalingMode::Off);
    assert!(off.is_identity());
    let raw_spread = off.max_spread(&model);

    let eq = Scaling::equilibrate(&model, DEFAULT_MAX_EXP, DEFAULT_MAX_PASSES);
    assert!(!eq.is_identity());
    let scaled_spread = eq.max_spread(&model);
    assert!(scaled_spread.total_cmp(&raw_spread).is_lt());
    assert!(scaled_spread.total_cmp(&2.0).is_le());

    // Verify exact round-trip of primal, dual, and row scaling maps.
    let x_orig = 5.5_f64;
    let x_rt = eq.unscale_primal(x0, eq.scale_primal(x0, x_orig));
    assert_eq!(x_rt.total_cmp(&x_orig), Ordering::Equal);

    let y_orig = -2.25_f64;
    let y_rt = eq.unscale_dual(r0, eq.scale_dual(r0, y_orig));
    assert_eq!(y_rt.total_cmp(&y_orig), Ordering::Equal);

    let b_orig = 16.0_f64;
    let b_rt = eq.unscale_row_value(r1, eq.scale_row_value(r1, b_orig));
    assert_eq!(b_rt.total_cmp(&b_orig), Ordering::Equal);

    // Scaled row dot product equals scaled RHS exactly for power-of-two entries.
    let x_vals = [(x0, 3.0_f64), (x1, 1.5_f64)];
    let orig_lhs = 1024.0 * 3.0 + 1_048_576.0 * 1.5;
    let scaled_lhs = eq.scale_coeff(r1, x0, 1024.0) * eq.scale_primal(x0, x_vals[0].1)
        + eq.scale_coeff(r1, x1, 1_048_576.0) * eq.scale_primal(x1, x_vals[1].1);
    assert_eq!(
        scaled_lhs.total_cmp(&eq.scale_row_value(r1, orig_lhs)),
        Ordering::Equal
    );
}

#[test]
fn equilibration_handles_i32_min_max_exp_without_panic() {
    let mut builder = Model::builder();
    let x0 = builder.add_var(box_bound(0, 10), 1).expect("x0");
    let x1 = builder.add_var(box_bound(0, 10), 1).expect("x1");
    let _r0 = builder
        .add_row_with_entries(box_bound(0, 100), &[(x0, 1), (x1, 1024)])
        .expect("r0");
    let model = builder.build().expect("model");

    let eq = Scaling::equilibrate(&model, i32::MIN, 2);
    assert_eq!(eq.max_exp(), i32::MAX);
}
