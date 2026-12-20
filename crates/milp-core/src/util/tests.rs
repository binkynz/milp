use std::time::{Duration, Instant};

use crate::clock;
use crate::util::{
    TimeoutWatchdog, ceil_div_i128, f64_to_i64_clamped, f64_to_u64_clamped, floor_div_i128,
    fnv1a_64, fnv1a_64_update,
};

#[test]
fn floor_and_ceil_div_i128_handle_signs_zero_and_overflow() {
    assert_eq!(floor_div_i128(7, 3), Some(2));
    assert_eq!(floor_div_i128(-7, 3), Some(-3));
    assert_eq!(floor_div_i128(7, -3), Some(-3));
    assert_eq!(floor_div_i128(-7, -3), Some(2));
    assert_eq!(floor_div_i128(6, -3), Some(-2));
    assert_eq!(floor_div_i128(0, -5), Some(0));
    assert_eq!(floor_div_i128(1, 0), None);
    assert_eq!(floor_div_i128(i128::MIN, -1), None);
    assert_eq!(floor_div_i128(i128::MIN, 1), Some(i128::MIN));

    assert_eq!(ceil_div_i128(7, 3), Some(3));
    assert_eq!(ceil_div_i128(-7, 3), Some(-2));
    assert_eq!(ceil_div_i128(7, -3), Some(-2));
    assert_eq!(ceil_div_i128(-7, -3), Some(3));
    assert_eq!(ceil_div_i128(-6, 3), Some(-2));
    assert_eq!(ceil_div_i128(0, 5), Some(0));
    assert_eq!(ceil_div_i128(1, 0), None);
    assert_eq!(ceil_div_i128(i128::MIN, -1), None);
    assert_eq!(ceil_div_i128(i128::MAX, 1), Some(i128::MAX));
}

#[test]
fn f64_clamped_conversions_saturate_and_guard_nan() {
    assert_eq!(f64_to_u64_clamped(f64::NAN), 0);
    assert_eq!(f64_to_u64_clamped(f64::NEG_INFINITY), 0);
    assert_eq!(f64_to_u64_clamped(-1.5), 0);
    assert_eq!(f64_to_u64_clamped(0.0), 0);
    assert_eq!(f64_to_u64_clamped(42.9), 42);
    assert_eq!(f64_to_u64_clamped((1_u128 << 64) as f64), u64::MAX);
    assert_eq!(f64_to_u64_clamped(f64::INFINITY), u64::MAX);

    assert_eq!(f64_to_i64_clamped(f64::NAN), 0);
    assert_eq!(f64_to_i64_clamped(f64::NEG_INFINITY), i64::MIN);
    assert_eq!(f64_to_i64_clamped(i64::MIN as f64), i64::MIN);
    assert_eq!(f64_to_i64_clamped(-42.9), -42);
    assert_eq!(f64_to_i64_clamped(42.9), 42);
    assert_eq!(f64_to_i64_clamped((1_u128 << 63) as f64), i64::MAX);
    assert_eq!(f64_to_i64_clamped(f64::INFINITY), i64::MAX);
}

#[test]
fn fnv1a_64_matches_known_vectors_and_streaming_updates() {
    assert_eq!(fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);

    let streamed = fnv1a_64_update(fnv1a_64(b"foo"), b"bar");
    assert_eq!(streamed, fnv1a_64(b"foobar"));
}

#[test]
fn timeout_watchdog_skips_thread_when_unbounded_and_forwards_signals() {
    let none = TimeoutWatchdog::spawn(None, &[]).unwrap();
    assert!(!none.has_thread());
    assert!(!none.token().is_cancelled());

    let ext = clock::CancelToken::new();
    let single = TimeoutWatchdog::spawn(None, std::slice::from_ref(&ext)).unwrap();
    assert!(!single.has_thread());
    assert!(!single.token().is_cancelled());
    ext.cancel();
    assert!(single.token().is_cancelled());

    let immediate = TimeoutWatchdog::spawn(Some(Duration::ZERO), &[]).unwrap();
    assert!(!immediate.has_thread());
    assert!(immediate.token().is_cancelled());

    let ext_a = clock::CancelToken::new();
    let ext_b = clock::CancelToken::new();
    let multi = TimeoutWatchdog::spawn(None, &[ext_a.clone(), ext_b]).unwrap();
    assert!(multi.has_thread());
    assert!(!multi.token().is_cancelled());
    ext_a.cancel();
    let start = Instant::now();
    while !multi.token().is_cancelled() && start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(multi.token().is_cancelled());

    let timed = TimeoutWatchdog::spawn(Some(Duration::from_millis(20)), &[]).unwrap();
    assert!(timed.has_thread());
    let start = Instant::now();
    while !timed.token().is_cancelled() && start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(timed.token().is_cancelled());
}
