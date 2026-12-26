use std::collections::BTreeMap;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

use proptest::prelude::*;

#[cfg(feature = "bigint")]
use crate::problem::column::{self, Side};
use crate::{clock, util};

fn from_i128(x: i128) -> (i128, u128) {
    (if x < 0 { -1 } else { 0 }, x as u128)
}

fn neg_i256(a: (i128, u128)) -> (i128, u128) {
    let lo = (!a.1).wrapping_add(1);
    let hi = (!a.0).wrapping_add(i128::from(lo == 0));
    (hi, lo)
}

fn add_i256(a: (i128, u128), b: (i128, u128)) -> (i128, u128) {
    let (lo, carry) = a.1.overflowing_add(b.1);
    (a.0.wrapping_add(b.0).wrapping_add(i128::from(carry)), lo)
}

fn mul_i128_wide(a: i128, b: i128) -> (i128, u128) {
    let ua = a.unsigned_abs();
    let ub = b.unsigned_abs();
    let (a_lo, a_hi) = (ua & u128::from(u64::MAX), ua >> 64);
    let (b_lo, b_hi) = (ub & u128::from(u64::MAX), ub >> 64);
    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;
    let mid = (p0 >> 64) + (p1 & u128::from(u64::MAX)) + (p2 & u128::from(u64::MAX));
    let lo = (p0 & u128::from(u64::MAX)) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    let pos = (hi as i128, lo);
    if (a < 0) != (b < 0) {
        neg_i256(pos)
    } else {
        pos
    }
}

fn assert_exact_floor_ceil(a: i128, b: i128) {
    let fl = util::floor_div_i128(a, b);
    let cl = util::ceil_div_i128(a, b);
    if b == 0 || (a == i128::MIN && b == -1) {
        assert_eq!(fl, None, "floor {a}/{b}");
        assert_eq!(cl, None, "ceil {a}/{b}");
        return;
    }
    let fl = fl.unwrap_or_else(|| panic!("floor {a}/{b} unexpectedly None"));
    let cl = cl.unwrap_or_else(|| panic!("ceil {a}/{b} unexpectedly None"));

    let a_w = from_i128(a);
    let b_w = from_i128(b);

    let fl_b = mul_i128_wide(fl, b);
    let fl1_b = add_i256(fl_b, b_w);
    if b > 0 {
        assert!(fl_b <= a_w && a_w < fl1_b, "floor bound {a}/{b} -> {fl}");
    } else {
        assert!(fl_b >= a_w && a_w > fl1_b, "floor bound {a}/{b} -> {fl}");
    }

    let cl_b = mul_i128_wide(cl, b);
    let clm1_b = add_i256(cl_b, neg_i256(b_w));
    if b > 0 {
        assert!(clm1_b < a_w && a_w <= cl_b, "ceil bound {a}/{b} -> {cl}");
    } else {
        assert!(clm1_b > a_w && a_w >= cl_b, "ceil bound {a}/{b} -> {cl}");
    }

    if fl_b == a_w {
        assert_eq!(fl, cl, "exact division {a}/{b}");
    } else {
        assert_eq!(cl, fl + 1, "inexact division {a}/{b}");
    }
}

#[test]
fn floor_and_ceil_div_i128_handle_signs_zero_and_overflow() {
    assert_eq!(util::floor_div_i128(5, -2), Some(-3));
    assert_eq!(util::floor_div_i128(-5, -2), Some(2));
    assert_eq!(util::floor_div_i128(7, 3), Some(2));
    assert_eq!(util::floor_div_i128(-7, 3), Some(-3));
    assert_eq!(util::floor_div_i128(7, -3), Some(-3));
    assert_eq!(util::floor_div_i128(-7, -3), Some(2));
    assert_eq!(util::floor_div_i128(6, -3), Some(-2));
    assert_eq!(util::floor_div_i128(0, -5), Some(0));
    assert_eq!(util::floor_div_i128(1, 0), None);
    assert_eq!(util::floor_div_i128(i128::MIN, -1), None);
    assert_eq!(util::floor_div_i128(i128::MIN, 1), Some(i128::MIN));
    assert_eq!(util::floor_div_i128(i128::MAX, -1), Some(i128::MIN + 1));
    assert_eq!(util::floor_div_i128(i128::MIN, i128::MIN), Some(1));
    assert_eq!(util::floor_div_i128(i128::MAX, i128::MIN), Some(-1));
    assert_eq!(util::floor_div_i128(i128::MIN, i128::MAX), Some(-2));

    assert_eq!(util::ceil_div_i128(5, -2), Some(-2));
    assert_eq!(util::ceil_div_i128(-5, -2), Some(3));
    assert_eq!(util::ceil_div_i128(7, 3), Some(3));
    assert_eq!(util::ceil_div_i128(-7, 3), Some(-2));
    assert_eq!(util::ceil_div_i128(7, -3), Some(-2));
    assert_eq!(util::ceil_div_i128(-7, -3), Some(3));
    assert_eq!(util::ceil_div_i128(-6, 3), Some(-2));
    assert_eq!(util::ceil_div_i128(0, 5), Some(0));
    assert_eq!(util::ceil_div_i128(1, 0), None);
    assert_eq!(util::ceil_div_i128(i128::MIN, -1), None);
    assert_eq!(util::ceil_div_i128(i128::MAX, 1), Some(i128::MAX));
    assert_eq!(util::ceil_div_i128(i128::MAX, -1), Some(i128::MIN + 1));
    assert_eq!(util::ceil_div_i128(i128::MIN, i128::MIN), Some(1));
    assert_eq!(util::ceil_div_i128(i128::MAX, i128::MIN), Some(0));
    assert_eq!(util::ceil_div_i128(i128::MIN, i128::MAX), Some(-1));
}

#[test]
fn floor_and_ceil_div_i128_satisfy_exact_grid_and_extremes() {
    let extremes = [
        0_i128,
        1,
        -1,
        2,
        -2,
        3,
        -3,
        5,
        -5,
        6,
        -6,
        7,
        -7,
        i128::from(i64::MIN),
        i128::from(i64::MIN) + 1,
        i128::from(i64::MIN) - 1,
        i128::from(i64::MIN) - 3,
        i128::from(i64::MAX),
        i128::from(i64::MAX) - 1,
        i128::from(i64::MAX) + 1,
        i128::from(i64::MAX) + 7,
        i128::MIN,
        i128::MIN + 1,
        i128::MAX,
        i128::MAX - 1,
    ];
    for &a in &extremes {
        for &b in &extremes {
            assert_exact_floor_ceil(a, b);
        }
    }
    for a in -17_i128..=17 {
        for b in -17_i128..=17 {
            assert_exact_floor_ceil(a, b);
        }
    }
}

proptest! {
    #[test]
    fn floor_and_ceil_div_i128_exact_for_arbitrary_i128(
        a in any::<i128>(),
        b in any::<i128>(),
    ) {
        assert_exact_floor_ceil(a, b);
    }

    #[test]
    fn floor_and_ceil_div_i128_exact_for_small_divisors(
        a in -1_000_i128..=1_000,
        b in -100_i128..=100,
    ) {
        assert_exact_floor_ceil(a, b);
    }
}

#[test]
fn integer_sqrt_exact_at_edges_and_squares() {
    let assert_exact = |n: u64| {
        let r = util::integer_sqrt(n);
        let r128 = u128::from(r);
        let n128 = u128::from(n);
        assert!(r128 * r128 <= n128, "n={n}, r={r}");
        assert!((r128 + 1) * (r128 + 1) > n128, "n={n}, r={r}");
    };

    assert_eq!(util::integer_sqrt(0), 0);
    assert_eq!(util::integer_sqrt(1), 1);
    assert_eq!(util::integer_sqrt(u64::MAX), u64::from(u32::MAX));

    let max_root = u64::from(u32::MAX);
    let max_sq = max_root * max_root;
    for k in [
        0_u64,
        1,
        2,
        3,
        4,
        5,
        7,
        8,
        9,
        15,
        16,
        17,
        255,
        256,
        257,
        1024,
        24_576,
        65_535,
        65_536,
        max_sq - 1,
        max_sq,
        max_sq + 1,
        u64::MAX - 1,
        u64::MAX,
    ] {
        assert_exact(k);
    }
    for root in [2_u64, 10, 157, 1000, 65_535, 65_536, 1_000_000, max_root] {
        let sq = root * root;
        assert_eq!(util::integer_sqrt(sq - 1), root - 1);
        assert_eq!(util::integer_sqrt(sq), root);
        assert_eq!(util::integer_sqrt(sq + 1), root);
    }
}

#[test]
fn f64_clamped_conversions_saturate_and_guard_nan() {
    assert_eq!(util::f64_to_u64_clamped(f64::NAN), 0);
    assert_eq!(util::f64_to_u64_clamped(f64::NEG_INFINITY), 0);
    assert_eq!(util::f64_to_u64_clamped(-1.5), 0);
    assert_eq!(util::f64_to_u64_clamped(0.0), 0);
    assert_eq!(util::f64_to_u64_clamped(42.9), 42);
    assert_eq!(util::f64_to_u64_clamped((1_u128 << 64) as f64), u64::MAX);
    assert_eq!(util::f64_to_u64_clamped(f64::INFINITY), u64::MAX);

    let u128_upper = ((1_u128 << 127) as f64) * 2.0;
    let u128_below_upper = f64::from_bits(u128_upper.to_bits() - 1);
    assert_eq!(util::f64_to_u128_clamped(f64::NAN), 0);
    assert_eq!(util::f64_to_u128_clamped(f64::NEG_INFINITY), 0);
    assert_eq!(util::f64_to_u128_clamped(-1.0), 0);
    assert_eq!(util::f64_to_u128_clamped(0.0), 0);
    assert_eq!(util::f64_to_u128_clamped(42.9), 42);
    assert_eq!(
        util::f64_to_u128_clamped(u128_below_upper),
        ((1_u128 << 53) - 1) << 75
    );
    assert_eq!(util::f64_to_u128_clamped(u128_upper), u128::MAX);
    assert_eq!(util::f64_to_u128_clamped(f64::INFINITY), u128::MAX);

    assert_eq!(util::f64_to_i64_clamped(f64::NAN), 0);
    assert_eq!(util::f64_to_i64_clamped(f64::NEG_INFINITY), i64::MIN);
    assert_eq!(util::f64_to_i64_clamped(i64::MIN as f64), i64::MIN);
    assert_eq!(util::f64_to_i64_clamped(-42.9), -42);
    assert_eq!(util::f64_to_i64_clamped(42.9), 42);
    assert_eq!(util::f64_to_i64_clamped((1_u128 << 63) as f64), i64::MAX);
    assert_eq!(util::f64_to_i64_clamped(f64::INFINITY), i64::MAX);
}

#[test]
fn fnv1a_64_matches_known_vectors_and_streaming_updates() {
    assert_eq!(util::fnv1a_64(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(util::fnv1a_64(b"a"), 0xaf63_dc4c_8601_ec8c);
    assert_eq!(util::fnv1a_64(b"foobar"), 0x8594_4171_f739_67e8);

    let streamed = util::fnv1a_64_update(util::fnv1a_64(b"foo"), b"bar");
    assert_eq!(streamed, util::fnv1a_64(b"foobar"));
}

#[test]
fn timeout_watchdog_skips_thread_when_unbounded_and_forwards_signals() {
    let none = util::TimeoutWatchdog::spawn(None, &[]).unwrap();
    assert!(!none.has_thread());
    assert!(!none.token().is_cancelled());

    let ext = clock::CancelToken::new();
    let single = util::TimeoutWatchdog::spawn(None, std::slice::from_ref(&ext)).unwrap();
    assert!(!single.has_thread());
    assert!(!single.token().is_cancelled());
    ext.cancel();
    assert!(single.token().is_cancelled());

    let immediate = util::TimeoutWatchdog::spawn(Some(Duration::ZERO), &[]).unwrap();
    assert!(!immediate.has_thread());
    assert!(immediate.token().is_cancelled());

    let ext_a = clock::CancelToken::new();
    let ext_b = clock::CancelToken::new();
    let multi = util::TimeoutWatchdog::spawn(None, &[ext_a.clone(), ext_b]).unwrap();
    assert!(multi.has_thread());
    assert!(!multi.token().is_cancelled());
    ext_a.cancel();
    let start = Instant::now();
    while !multi.token().is_cancelled() && start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(multi.token().is_cancelled());

    let timed = util::TimeoutWatchdog::spawn(Some(Duration::from_millis(20)), &[]).unwrap();
    assert!(timed.has_thread());
    let start = Instant::now();
    while !timed.token().is_cancelled() && start.elapsed() < Duration::from_secs(1) {
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(timed.token().is_cancelled());
}

#[test]
fn sat_u64_is_exact_over_the_usize_range() {
    const AT_COMPILE_TIME: u64 = util::sat_u64(7);
    assert_eq!(AT_COMPILE_TIME, 7);
    for n in [0_usize, 1, 1_000, usize::MAX - 1, usize::MAX] {
        assert_eq!(util::sat_u64(n), u64::try_from(n).unwrap_or(u64::MAX));
    }
}

#[test]
fn ratio_per_mille_floors_and_handles_zero_and_extreme_operands() {
    const HALF: u32 = util::ratio_per_mille(1, 2);
    assert_eq!(HALF, 500);
    assert_eq!(util::ratio_per_mille(0, 0), 0);
    assert_eq!(util::ratio_per_mille(5, 0), 0);
    assert_eq!(util::ratio_per_mille(0, 5), 0);
    assert_eq!(util::ratio_per_mille(2, 3), 666);
    assert_eq!(util::ratio_per_mille(999, 1_000), 999);
    assert_eq!(util::ratio_per_mille(3, 2), 1_500);

    // `num * 1_000` exceeds `u64` here, yet the ratio stays exact.
    assert_eq!(util::ratio_per_mille_u64(u64::MAX, u64::MAX), 1_000);
    assert_eq!(util::ratio_per_mille_u64(u64::MAX / 2, u64::MAX), 499);
    assert_eq!(util::ratio_per_mille_u64(u64::MAX, 1), u32::MAX);
}

#[test]
fn neumaier_add_recovers_terms_lost_to_plain_summation() {
    let total = |terms: &[f64]| {
        let (mut sum, mut comp) = (0.0_f64, 0.0_f64);
        for &term in terms {
            util::neumaier_add(&mut sum, &mut comp, term);
        }
        (sum, comp)
    };

    // The second term exceeds the running sum, exercising the swapped compensation order.
    assert_eq!(total(&[1.0, 1e100, 1.0, -1e100]), (0.0, 2.0));

    let big = 9_007_199_254_740_992.0_f64;
    assert_eq!(total(&[big, 1.0, -big]), (0.0, 1.0));
    assert_eq!(total(&[]), (0.0, 0.0));
}

#[test]
fn lock_unpoisoned_recovers_the_value_left_by_a_panicking_holder() {
    let mutex = Mutex::new(1_u32);
    let panicked = thread::scope(|scope| {
        scope
            .spawn(|| {
                let mut guard = mutex.lock().unwrap();
                *guard = 2;
                panic!("deliberate panic while holding the lock");
            })
            .join()
            .is_err()
    });
    assert!(panicked);
    assert!(mutex.is_poisoned());

    *util::lock_unpoisoned(&mutex) += 1;
    assert_eq!(*util::lock_unpoisoned(&mutex), 3);
}

#[cfg(feature = "bigint")]
#[test]
fn checked_max_activity_needs_the_active_bound_and_the_i64_domain() {
    let integer =
        |lower, upper| column::Column::sided(lower, upper, column::Integrality::Integer).unwrap();
    let columns = [
        integer(Side::Finite(-3), Side::Finite(5)),
        integer(Side::Finite(-2), Side::Finite(7)),
        integer(Side::Finite(0), Side::Finite(1 << 40)),
        integer(Side::Finite(0), Side::Free),
    ];
    let [x, y, big, up] = [0, 1, 2, 3].map(column::Id::new);
    let max = |terms: &[_]| util::checked_max_activity(&columns, terms);

    assert_eq!(max(&[]), Some(0));
    assert_eq!(max(&[(x, 2), (y, -4)]), Some(18));
    assert_eq!(max(&[(up, -1), (x, 1)]), Some(5));
    assert_eq!(max(&[(up, 1)]), None);
    assert_eq!(max(&[(column::Id::new(4), 1)]), None);
    assert_eq!(max(&[(big, 1 << 40)]), None);
}

#[test]
fn sort_by_score_desc_breaks_ties_by_ascending_key() {
    let mut items = [
        (1.0, 3),
        (2.0, 9),
        (1.0, 1),
        (f64::NAN, 4),
        (-0.0, 5),
        (0.0, 6),
    ];
    util::sort_by_score_desc(&mut items, |item| item.0, |item| item.1);
    assert_eq!(items.map(|item| item.1), [4, 9, 1, 3, 6, 5]);
}

#[test]
fn merge_scaled_deltas_covers_the_union_in_key_order() {
    let merge = |base: &[(u32, i64)], target: &[(u32, i64)]| {
        let base: BTreeMap<_, _> = base.iter().copied().collect();
        let target: BTreeMap<_, _> = target.iter().copied().collect();
        util::merge_scaled_deltas(&base, &target, &3).collect::<Vec<_>>()
    };
    assert_eq!(
        merge(&[(1, 5), (2, 6), (7, 1)], &[(0, 4), (2, 2), (9, -1)]),
        [(0, 12), (1, -5), (2, 0), (7, -1), (9, -3)]
    );
    assert_eq!(merge(&[], &[(4, 1)]), [(4, 3)]);
    assert_eq!(merge(&[(4, 1)], &[]), [(4, -1)]);
    assert_eq!(merge(&[], &[]), []);
}
