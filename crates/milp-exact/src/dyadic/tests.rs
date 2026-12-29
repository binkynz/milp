#![expect(
    clippy::disallowed_methods,
    reason = "bit-exact IEEE-754 test assertions"
)]

use std::cmp::Ordering;

use super::{Dyadic, f64_norm_exp, floor_log2_i64, mul_pow2};
use crate::wide::Wide;

#[test]
fn dyadic_from_i64_normalizes_including_min() {
    assert_eq!(Dyadic::from_i64(0), Dyadic::ZERO);
    assert!(Dyadic::from_i64(0).is_zero());

    let twelve = Dyadic::from_i64(12);
    assert_eq!(twelve.mantissa(), 3);
    assert_eq!(twelve.exponent(), 2);

    let min = Dyadic::from_i64(i64::MIN);
    assert_eq!(min.mantissa(), -1);
    assert_eq!(min.exponent(), 63);
    assert_eq!(min.scaled_i128(0), Some(i128::from(i64::MIN)));
}

#[test]
fn dyadic_new_checks_exponent_overflow() {
    assert_eq!(Dyadic::new(0, i32::MAX), Some(Dyadic::ZERO));
    assert_eq!(Dyadic::new(2, i32::MAX), None);
    let val = Dyadic::new(-40, -3).unwrap();
    assert_eq!(val.mantissa(), -5);
    assert_eq!(val.exponent(), 0);
}

#[test]
fn dyadic_from_f64_handles_special_and_subnormal_values() {
    assert_eq!(Dyadic::from_f64(f64::NAN), None);
    assert_eq!(Dyadic::from_f64(f64::INFINITY), None);
    assert_eq!(Dyadic::from_f64(f64::NEG_INFINITY), None);
    assert_eq!(Dyadic::from_f64(-0.0), Some(Dyadic::ZERO));

    let half = Dyadic::from_f64(0.5).unwrap();
    assert_eq!(half.mantissa(), 1);
    assert_eq!(half.exponent(), -1);

    let neg_quarter = Dyadic::from_f64(-0.25).unwrap();
    assert_eq!(neg_quarter.mantissa(), -1);
    assert_eq!(neg_quarter.exponent(), -2);

    let min_sub = Dyadic::from_f64(f64::from_bits(1)).unwrap();
    assert_eq!(min_sub.mantissa(), 1);
    assert_eq!(min_sub.exponent(), -1074);
}

#[test]
fn dyadic_scaling_i128_and_wide() {
    let values = [
        Dyadic::from_f64(0.5).unwrap(),
        Dyadic::from_f64(-0.125).unwrap(),
        Dyadic::ZERO,
    ];
    let shift = Dyadic::common_shift(&values);
    assert_eq!(shift, 3);
    assert_eq!(values[0].scaled_i128(shift), Some(4));
    assert_eq!(values[1].scaled_i128(shift), Some(-1));
    assert_eq!(values[1].scaled_i128(2), None);
    assert_eq!(values[2].scaled_i128(0), Some(0));

    let huge = Dyadic::new(1, 200).unwrap();
    assert_eq!(huge.scaled_i128(0), None);
    assert!(huge.scaled_wide(0).is_some());
    assert_eq!(Dyadic::new(1, 500).unwrap().scaled_wide(0), None);
    assert_eq!(Dyadic::ZERO.scaled_wide(0), Some(Wide::ZERO));
}

#[test]
fn mul_pow2_scales_and_saturates_in_constant_time() {
    assert_eq!(mul_pow2(3.0, 4).total_cmp(&48.0), Ordering::Equal);
    assert_eq!(mul_pow2(48.0, -4).total_cmp(&3.0), Ordering::Equal);
    assert_eq!(mul_pow2(0.0, 50).total_cmp(&0.0), Ordering::Equal);
    assert_eq!(mul_pow2(-0.0, 50).total_cmp(&-0.0), Ordering::Equal);
    assert_eq!(mul_pow2(7.5, 0).total_cmp(&7.5), Ordering::Equal);
    assert!(mul_pow2(f64::NAN, 10).is_nan());
    assert_eq!(
        mul_pow2(f64::INFINITY, -10).total_cmp(&f64::INFINITY),
        Ordering::Equal
    );
    assert_eq!(
        mul_pow2(f64::NEG_INFINITY, -10).total_cmp(&f64::NEG_INFINITY),
        Ordering::Equal
    );
    // Extreme exponents saturate without looping through i32::MAX / 1023 steps.
    assert_eq!(
        mul_pow2(1.0, i32::MAX).total_cmp(&f64::INFINITY),
        Ordering::Equal
    );
    assert_eq!(
        mul_pow2(-1.0, i32::MAX).total_cmp(&f64::NEG_INFINITY),
        Ordering::Equal
    );
    assert_eq!(mul_pow2(1.0, i32::MIN).total_cmp(&0.0), Ordering::Equal);
    assert_eq!(mul_pow2(-1.0, i32::MIN).total_cmp(&-0.0), Ordering::Equal);
}

#[test]
fn floor_log2_i64_covers_zero_signs_and_extremes() {
    assert_eq!(floor_log2_i64(0), None);
    assert_eq!(floor_log2_i64(1), Some(0));
    assert_eq!(floor_log2_i64(-1), Some(0));
    assert_eq!(floor_log2_i64(2), Some(1));
    assert_eq!(floor_log2_i64(3), Some(1));
    assert_eq!(floor_log2_i64(-3), Some(1));
    assert_eq!(floor_log2_i64(4), Some(2));
    assert_eq!(floor_log2_i64(-8), Some(3));
    assert_eq!(floor_log2_i64(i64::MAX), Some(62));
    assert_eq!(floor_log2_i64(i64::MIN), Some(63));
}

#[test]
fn f64_norm_exp_covers_normals_subnormals_and_specials() {
    assert_eq!(f64_norm_exp(0.0), None);
    assert_eq!(f64_norm_exp(-0.0), None);
    assert_eq!(f64_norm_exp(f64::NAN), None);
    assert_eq!(f64_norm_exp(f64::INFINITY), None);
    assert_eq!(f64_norm_exp(f64::NEG_INFINITY), None);
    assert_eq!(f64_norm_exp(1.0), Some(0));
    assert_eq!(f64_norm_exp(-1.0), Some(0));
    assert_eq!(f64_norm_exp(1.99), Some(0));
    assert_eq!(f64_norm_exp(2.0), Some(1));
    assert_eq!(f64_norm_exp(3.0), Some(1));
    assert_eq!(f64_norm_exp(-3.0), Some(1));
    assert_eq!(f64_norm_exp(0.5), Some(-1));
    assert_eq!(f64_norm_exp(-0.375), Some(-2));
    assert_eq!(f64_norm_exp(f64::MIN_POSITIVE), Some(-1022));
    assert_eq!(f64_norm_exp(f64::from_bits(1)), Some(-1074));
    assert_eq!(f64_norm_exp(f64::MAX), Some(1023));
}
