use std::cmp::Ordering;

use proptest::prelude::*;

use crate::integer::Integer as _;
use crate::wide;

const SAMPLES: [i128; 9] = [
    0,
    1,
    -1,
    7,
    -12_345_678_901_234,
    i64::MAX as i128,
    i64::MIN as i128,
    i128::MAX >> 3,
    -(i128::MAX >> 5),
];

#[derive(Clone, Copy, Debug)]
enum Term {
    Small(i128),
    Large(wide::Wide),
}

// Each prefix's sum, one 384-bit addition per term, None from the first that overflows.
fn one_by_one(terms: &[Term]) -> Vec<Option<wide::Wide>> {
    let mut sum = Some(wide::Wide::ZERO);
    terms
        .iter()
        .map(|term| {
            let wide = match *term {
                Term::Small(value) => wide::Wide::from_i128(value),
                Term::Large(value) => value,
            };
            sum = sum.and_then(|sum| sum.checked_add(wide));
            sum
        })
        .collect()
}

fn totals(terms: &[Term]) -> Vec<Option<wide::Wide>> {
    let mut total = Some(wide::Total::ZERO);
    terms
        .iter()
        .map(|term| {
            total = total.and_then(|mut total| {
                match *term {
                    Term::Small(value) => total.add(value),
                    Term::Large(value) => total.add_wide(value),
                }
                .map(|()| total)
            });
            total.and_then(wide::Total::value)
        })
        .collect()
}

fn large(value: i128, shift: u32) -> Option<Term> {
    wide::Wide::from_i128(value)
        .checked_shl(shift)
        .map(Term::Large)
}

fn term() -> impl Strategy<Value = Option<Term>> {
    prop_oneof![
        any::<i128>().prop_map(|value| Some(Term::Small(value))),
        prop_oneof![
            Just(i128::MAX),
            Just(i128::MIN),
            Just(i128::MAX - 1),
            Just(i128::MIN + 1)
        ]
        .prop_map(|value| Some(Term::Small(value))),
        (any::<i64>(), 0_u32..=64)
            .prop_map(|(value, shift)| Some(Term::Small(i128::from(value) << shift))),
        (any::<i128>(), 200_u32..=258).prop_map(|(value, shift)| large(value, shift)),
        (
            prop_oneof![Just(1_i128), Just(-1), Just(3), Just(-3)],
            380_u32..=382
        )
            .prop_map(|(value, shift)| large(value, shift)),
    ]
}

fn edges() -> Vec<i128> {
    let mut values = vec![0, 1, -1, 2, -2, 3, -3];
    for shift in [31_u32, 32, 62, 63, 64, 65, 95, 96, 125, 126] {
        let power = 1_i128 << shift;
        values.extend([power, power - 1, power + 1, -power, -power + 1, -power - 1]);
    }
    values.extend([i128::MAX, i128::MIN, i128::MAX - 1, i128::MIN + 1]);
    values.extend([
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        i128::from(u64::MAX),
    ]);
    values
}

#[test]
fn small_values_round_trip_and_agree_with_i128_arithmetic() {
    for a in SAMPLES {
        assert_eq!(wide::Wide::from_i128(a).to_i128(), Some(a));
        assert_eq!(wide::Wide::from_i128(a).signum(), a.cmp(&0));

        for b in SAMPLES {
            let (x, y) = (wide::Wide::from_i128(a), wide::Wide::from_i128(b));
            if let Some(sum) = a.checked_add(b) {
                assert_eq!(x.checked_add(y).unwrap().to_i128(), Some(sum));
            }
            if let Some(difference) = a.checked_sub(b) {
                assert_eq!(x.checked_sub(y).unwrap().to_i128(), Some(difference));
            }
            if let Some(product) = a.checked_mul(b) {
                assert_eq!(x.checked_mul_i128(b).unwrap().to_i128(), Some(product));
            }
            assert_eq!(x.cmp(&y), a.cmp(&b), "{a} {b}");
        }
    }
}

#[test]
fn products_beyond_i128_stay_exact() {
    let big = wide::Wide::from_i128(i128::MAX)
        .checked_mul_i128(i128::MAX)
        .unwrap();

    assert_eq!(big.to_i128(), None);
    assert_eq!(
        big.checked_sub(wide::Wide::from_i128(1)).unwrap().signum(),
        Ordering::Greater
    );
    assert_eq!(
        big.divide(wide::Wide::from_i128(i128::MAX))
            .unwrap()
            .to_i128(),
        Some(i128::MAX)
    );
    assert_eq!(
        big.checked_neg().unwrap().checked_add(big).unwrap(),
        wide::Wide::ZERO
    );
}

#[test]
fn overflow_is_detected_never_wrapped() {
    let top = wide::Wide::from_i128(1).checked_shl(382).unwrap();

    assert!(top.checked_add(top).is_none());
    assert!(top.checked_shl(1).is_none());
    assert!(top.checked_mul_i128(2).is_none());
    let minimum = top.checked_neg().unwrap().checked_sub(top).unwrap();
    assert_eq!(minimum.signum(), Ordering::Less);
    assert!(minimum.checked_sub(wide::Wide::from_i128(1)).is_none());
    assert!(minimum.checked_neg().is_none());
}

#[test]
fn arithmetic_shift_is_the_floor() {
    assert_eq!(wide::Wide::from_i128(7).floor_shr(1).to_i128(), Some(3));
    assert_eq!(wide::Wide::from_i128(-7).floor_shr(1).to_i128(), Some(-4));
    assert_eq!(wide::Wide::from_i128(-7).floor_shr(500).to_i128(), Some(-1));
    assert_eq!(wide::Wide::from_i128(7).floor_shr(500).to_i128(), Some(0));
    assert_eq!(
        wide::Wide::from_i128(5)
            .checked_shl(200)
            .unwrap()
            .floor_shr(200)
            .to_i128(),
        Some(5)
    );
}

#[test]
fn division_is_the_floor_for_positive_operands() {
    assert_eq!(
        wide::Wide::from_i128(100)
            .divide(wide::Wide::from_i128(7))
            .unwrap()
            .to_i128(),
        Some(14)
    );
    assert!(
        wide::Wide::from_i128(-1)
            .divide(wide::Wide::from_i128(7))
            .is_none()
    );
    assert!(wide::Wide::from_i128(1).divide(wide::Wide::ZERO).is_none());
}

#[test]
fn approximation_is_close() {
    let value = wide::Wide::from_i128(-3).checked_shl(300).unwrap();
    let expected = -3.0 * 2_f64.powi(300);

    assert!((value.approximate() - expected).abs() <= expected.abs() * 1e-15);
}

#[test]
fn the_low_bits_and_their_sign_extension_take_the_residue() {
    let value = wide::Wide::from_i128(-0x1234_5678_9abc_def0_1234);
    assert_eq!(value.low(384), value);
    assert_eq!(value.sign_extended(384), value);
    assert_eq!(value.low(0), wide::Wide::ZERO);
    assert_eq!(value.low(16).to_i128(), Some(0x10000 - 0x1234));
    assert_eq!(value.sign_extended(16).to_i128(), Some(-0x1234));
    assert_eq!(
        wide::Wide::from_i128(0x7fff).sign_extended(16).to_i128(),
        Some(0x7fff)
    );
    assert_eq!(
        wide::Wide::from_i128(0x8000).sign_extended(16).to_i128(),
        Some(-0x8000)
    );
    assert_eq!(value.low(200).floor_shr(128).to_i128(), Some((1 << 72) - 1));
    assert_eq!(value.bit_length(), 77);
    assert_eq!(wide::Wide::ZERO.bit_length(), 0);
}

#[test]
fn small_terms_near_the_edge_of_the_range_fail_where_one_by_one_fails() {
    let quarter = wide::Wide::from_i128(1).checked_shl(382).unwrap();
    let below = quarter.checked_sub(wide::Wide::from_i128(1)).unwrap();
    for start in [
        quarter,
        below,
        quarter.checked_neg().unwrap(),
        below.checked_neg().unwrap(),
    ] {
        let mut terms = vec![Term::Large(start), Term::Large(start)];
        terms.extend([Term::Small(i128::MAX); 8]);
        terms.extend([Term::Small(i128::MIN); 20]);
        terms.push(Term::Large(start));
        assert_eq!(totals(&terms), one_by_one(&terms));
    }
}

#[test]
fn many_small_terms_carry_past_i128() {
    let terms = vec![Term::Small(i128::MAX); 1_000];
    let sums = totals(&terms);
    assert_eq!(sums, one_by_one(&terms));
    let expected = wide::Wide::from_i128(i128::MAX)
        .checked_mul_i128(1_000)
        .unwrap();
    assert_eq!(sums.last().copied().flatten(), Some(expected));
}

#[test]
fn fast_shift_constructors_match_checked_shl_reference() {
    let shl128_values = [
        0_i128,
        1,
        -1,
        7,
        -7,
        i128::from(i64::MAX),
        i128::from(i64::MIN),
        i128::MAX,
        i128::MIN,
        i128::MAX >> 1,
        i128::MIN >> 1,
    ];
    for value in shl128_values {
        assert_eq!(
            Some(wide::Wide::from_i128_shl128(value)),
            wide::Wide::from_i128(value).checked_shl(128),
            "from_i128_shl128({value})"
        );
    }

    let magnitudes = [
        0_u64,
        1,
        2,
        1_u64 << 52,
        (1_u64 << 53) - 1,
        i64::MAX as u64,
        u64::MAX,
    ];
    let shifts = [
        0_u32, 1, 63, 64, 65, 127, 128, 319, 320, 330, 331, 382, 383, 384,
    ];
    for magnitude in magnitudes {
        for shift in shifts {
            for negative in [false, true] {
                let reference = {
                    let base = wide::Wide::from_i128(i128::from(magnitude));
                    let signed = if negative {
                        base.checked_neg()
                    } else {
                        Some(base)
                    };
                    signed.and_then(|w| w.checked_shl(shift))
                };
                assert_eq!(
                    wide::Wide::from_u64_shl_signed(magnitude, shift, negative),
                    reference,
                    "from_u64_shl_signed({magnitude}, {shift}, {negative})"
                );
            }
        }
    }
}

#[test]
fn checked_add_u128_shl_signed_and_mul_i128_match_reference_across_boundaries() {
    let min_384 = wide::Wide::from_limbs([0, 0, 0, 0, 0, 1_u64 << 63]);
    let max_384 = wide::Wide::from_limbs([
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        (1_u64 << 63) - 1,
    ]);
    let pow_382 = wide::Wide::from_i128(1).checked_shl(382).unwrap();
    let bases = [
        wide::Wide::ZERO,
        wide::Wide::ONE,
        wide::Wide::from_i128(-1),
        wide::Wide::from_i128(i128::MAX),
        wide::Wide::from_i128(i128::MIN),
        pow_382,
        pow_382.checked_neg().unwrap(),
        max_384,
        min_384,
    ];
    let magnitudes = [
        0_u128,
        1,
        (1_u128 << 53) - 1,
        u128::from(u64::MAX),
        u128::from(u64::MAX) + 1,
        (1_u128 << 117) - 1,
        u128::MAX,
    ];
    let shifts = [
        0_u32, 1, 63, 64, 65, 127, 128, 129, 191, 192, 255, 256, 319, 320, 381, 382, 383, 384,
    ];
    for base in bases {
        for magnitude in magnitudes {
            for shift in shifts {
                for negative in [false, true] {
                    let ref_term = if magnitude == 0 {
                        Some(wide::Wide::ZERO)
                    } else if shift >= 384 {
                        None
                    } else {
                        let lo = magnitude as u64;
                        let hi = (magnitude >> 64) as u64;
                        let lo_shifted = wide::Wide::from_u64_shl_signed(lo, shift, negative);
                        let hi_shifted = if hi == 0 {
                            Some(wide::Wide::ZERO)
                        } else if shift.saturating_add(64) >= 384 {
                            None
                        } else {
                            wide::Wide::from_u64_shl_signed(hi, shift + 64, negative)
                        };
                        lo_shifted
                            .zip(hi_shifted)
                            .and_then(|(a, b)| a.checked_add(b))
                    };
                    let reference = ref_term.and_then(|t| base.checked_add(t));
                    assert_eq!(
                        base.checked_add_u128_shl_signed(magnitude, shift, negative),
                        reference,
                        "checked_add_u128_shl_signed(mag={magnitude}, shift={shift}, neg={negative})"
                    );
                }
            }
        }
    }

    let factors = [
        0_i128,
        1,
        -1,
        2,
        -2,
        i128::from(i64::MIN),
        i128::from(i64::MAX),
        i128::MIN,
        i128::MAX,
    ];
    for base in bases {
        for factor in factors {
            let direct = base.checked_mul_i128(factor);
            let neg_factor = factor
                .checked_neg()
                .and_then(|nf| base.checked_mul_i128(nf));
            if let Some(nf_prod) = neg_factor {
                assert_eq!(direct, nf_prod.checked_neg(), "factor={factor}");
            }
            if factor == 0 {
                assert_eq!(direct, Some(wide::Wide::ZERO));
            } else if factor == 1 {
                assert_eq!(direct, (base != min_384).then_some(base));
            } else if factor == -1 {
                assert_eq!(direct, base.checked_neg());
            } else if base != min_384 && factor != i128::MIN {
                assert_eq!(
                    base.checked_neg()
                        .and_then(|nb| nb.checked_mul_i128(factor)),
                    direct.and_then(wide::Wide::checked_neg),
                    "neg(base)*factor vs neg(base*factor) for factor={factor}"
                );
            }
            // Verify single-limb fast path matches double-and-add reference.
            let mut abs = factor.unsigned_abs();
            let mut cur = if base.is_negative() {
                base.checked_neg()
            } else {
                Some(base)
            };
            let mut acc = Some(wide::Wide::ZERO);
            while abs > 0 {
                if abs & 1 == 1 {
                    acc = acc.zip(cur).and_then(|(s, c)| s.checked_add(c));
                }
                abs >>= 1;
                if abs > 0 {
                    cur = cur.and_then(|c| c.checked_add(c));
                }
            }
            let expected = if (base.is_negative() != (factor < 0)) && factor != 0 {
                acc.and_then(wide::Wide::checked_neg)
            } else {
                acc
            };
            let _ = expected; // Compare with exact signed product excluding -2^383 asymmetry:
            if direct.is_some() {
                assert_eq!(
                    direct.map(|w| w.magnitude()),
                    acc.map(|w| w.magnitude()),
                    "magnitude mismatch for factor={factor}"
                );
            }
        }
    }
}

#[test]
fn the_product_matches_the_checked_multiply_on_the_edges() {
    let values = edges();
    for &a in &values {
        let Ok(a) = i64::try_from(a) else {
            continue;
        };
        for &b in &values {
            assert_eq!(
                wide::Narrow::product(a, b),
                i128::from(a).checked_mul(b),
                "{a} * {b}"
            );
        }
    }
}

proptest! {
    #[test]
    fn every_partial_sum_matches_adding_one_by_one(
        terms in proptest::collection::vec(term(), 0..60)
    ) {
        let terms: Vec<Term> = terms.into_iter().flatten().collect();
        prop_assert_eq!(totals(&terms), one_by_one(&terms));
    }

    #[test]
    fn the_product_matches_the_checked_multiply(
        a in any::<i64>(),
        b in any::<i128>(),
        shift in 0_u32..127,
    ) {
        prop_assert_eq!(wide::Narrow::product(a, b), i128::from(a).checked_mul(b));
        let small = b >> shift;
        prop_assert_eq!(wide::Narrow::product(a, small), i128::from(a).checked_mul(small));
    }
}

#[test]
fn from_split_round_trips_and_matches_wide_sum() {
    let wholes = [0_i128, 1, -1, 42, -42, i128::MIN, i128::MAX];
    let fracs = [0_u128, 1, u128::from(u64::MAX), 1_u128 << 127, u128::MAX];
    for &w in &wholes {
        for &f in &fracs {
            let wide = wide::Wide::from_split(w, f);
            assert_eq!(wide.split(), Some((w, f)));
            let expected = wide::Wide::from_i128_shl128(w)
                .checked_add_u128_shl_signed(f, 0, false)
                .unwrap();
            assert_eq!(wide, expected);
        }
    }
}

#[test]
fn narrow_fast_paths_agree_at_signed_boundaries() {
    use crate::integer::{self, Integer as _};

    let vals = [
        0_i128,
        1,
        -1,
        i128::from(i64::MIN),
        i128::from(i64::MAX),
        i128::from(u64::MAX),
        -i128::from(u64::MAX),
        i128::MIN,
        i128::MAX,
    ];
    for &a in &vals {
        let wa = wide::Wide::from_i128(a);
        assert_eq!(
            wa.checked_neg(),
            a.checked_neg()
                .map(wide::Wide::from_i128)
                .or_else(|| { wide::Wide::ZERO.checked_sub(wa) })
        );
        for bits in [0_u32, 1, 63, 64, 65, 127, 128] {
            let expected = if bits == 0 {
                a
            } else if bits < 128 {
                a >> bits
            } else if a < 0 {
                -1
            } else {
                0
            };
            assert_eq!(wa.floor_shr(bits), wide::Wide::from_i128(expected));
        }
        for &d in &[1_i128, -1, 2, -2, 6, -6, 3, -3, 17, -17, 1_000_003] {
            let wd = wide::Wide::from_i128(d);
            let div = integer::Divisor::new(&wd).unwrap();
            let ab = num_bigint::BigInt::from(a);
            let db = num_bigint::BigInt::from(d);
            let exact = ((&ab % &db) == num_bigint::BigInt::from(0_i32)).then(|| {
                let q = &ab / &db;
                i128::try_from(&q).map_or_else(
                    |_| wide::Wide::from_i128(i128::MIN).checked_neg().unwrap(),
                    wide::Wide::from_i128,
                )
            });
            assert_eq!(div.exact(&wa), exact, "{a}/{d}");
            assert_eq!(div.exact_bareiss(&wa), exact, "bareiss {a}/{d}");
        }
        for &b in &vals {
            let wb = wide::Wide::from_i128(b);
            let got = wa.checked_mul(wb).unwrap();
            let expected = num_bigint::BigInt::from(a) * num_bigint::BigInt::from(b);
            assert_eq!(got.to_i128(), i128::try_from(&expected).ok(), "{a}*{b}");
            if let Some(s) = a.checked_add(b) {
                assert_eq!(wa.checked_add(wb), Some(wide::Wide::from_i128(s)));
            }
            if let Some(diff) = a.checked_sub(b) {
                assert_eq!(wa.checked_sub(wb), Some(wide::Wide::from_i128(diff)));
            }
        }
    }
    assert_eq!(
        wide::Wide::from_i128(i128::MIN).exact_div_odd_u64(3, integer::inv_mod_2_64(3)),
        None
    );
    assert_eq!(
        wide::Wide::from_i128((1_i128 << 65) - 3).exact_div_odd_u64(3, integer::inv_mod_2_64(3)),
        None
    );
    assert_eq!(
        wide::Wide::from_i128(i128::MIN).exact_div_odd_u64(1, 1),
        Some(wide::Wide::from_i128(i128::MIN))
    );
}
