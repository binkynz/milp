use std::cmp::Ordering;

use num_traits::{Signed as _, Zero as _};
use proptest::prelude::*;

use crate::integer::{self, Integer as _};
use crate::{vast as vast_mod, wide};

fn big(value: vast_mod::Vast) -> num_bigint::BigInt {
    let bytes: Vec<u8> = value
        .limbs
        .iter()
        .flat_map(|limb| limb.to_le_bytes())
        .collect();
    let sign = match value.signum() {
        Ordering::Less => num_bigint::Sign::Minus,
        Ordering::Equal => num_bigint::Sign::NoSign,
        Ordering::Greater => num_bigint::Sign::Plus,
    };
    num_bigint::BigInt::from_biguint(sign, num_bigint::BigUint::from_bytes_le(&bytes))
}

fn magnitude_key(value: vast_mod::Vast) -> [u64; vast_mod::LIMBS] {
    let mut key = value.limbs;
    key.reverse();
    key
}

// The value, where it lies in the 3,584-bit range.
fn vast(value: &num_bigint::BigInt) -> Option<vast_mod::Vast> {
    let digits = value.magnitude().to_u64_digits();
    if digits.len() > vast_mod::LIMBS {
        return None;
    }
    let mut limbs = [0; vast_mod::LIMBS];
    for (limb, digit) in limbs.iter_mut().zip(digits) {
        *limb = digit;
    }
    let len = vast_mod::limb::Limbs::trim(&limbs, vast_mod::LIMBS);
    vast_mod::Vast::from_mag_strict(limbs, len, value.is_negative())
}

fn modulo(value: &num_bigint::BigInt, bits: u32) -> num_bigint::BigInt {
    let modulus = num_bigint::BigInt::from(1_u32) << bits;
    ((value % &modulus) + &modulus) % &modulus
}

// A value of up to `limbs` limbs, of either sign, often with long runs of zero or one bits.
fn value(limbs: usize) -> impl Strategy<Value = vast_mod::Vast> {
    (
        prop::collection::vec(
            prop_oneof![any::<u64>(), Just(0_u64), Just(u64::MAX), 1_u64..16],
            0..=limbs,
        ),
        any::<bool>(),
    )
        .prop_map(|(digits, negative)| {
            let magnitude = num_bigint::BigInt::from_biguint(
                num_bigint::Sign::Plus,
                num_bigint::BigUint::new(
                    digits
                        .iter()
                        .flat_map(|&digit| [digit as u32, (digit >> 32) as u32])
                        .collect(),
                ),
            );
            let value = if negative { -magnitude } else { magnitude };
            vast(&value).unwrap_or(vast_mod::Vast::ONE)
        })
}

#[test]
fn small_values_agree_with_i128_and_wide() {
    for a in [0_i128, 1, -1, 7, -12_345_678_901_234, i128::MAX, i128::MIN] {
        let x = vast_mod::Vast::from_i128(a);
        assert_eq!(x.to_i128(), Some(a));
        assert_eq!(x.signum(), a.cmp(&0));
        assert_eq!(vast_mod::Vast::from_wide(wide::Wide::from_i128(a)), x);
        assert_eq!(x.narrow(), Some(wide::Wide::from_i128(a)));
        assert_eq!(big(x), num_bigint::BigInt::from(a));
    }
    assert_eq!(vast_mod::Vast::ONE.checked_shl(3583), None);
    assert_eq!(
        vast_mod::Vast::ONE
            .checked_shl(3582)
            .as_ref()
            .map(vast_mod::Vast::bit_length),
        Some(3583)
    );
    assert_eq!(vast_mod::Vast::ZERO.trailing_zeros(), 3584);
    assert_eq!(vast_mod::Vast::ZERO.bit_length(), 0);
}

#[test]
fn narrowing_keeps_exactly_the_384_bit_range() {
    let top = num_bigint::BigInt::from(1_u32) << 383_u32;
    for (value, fits) in [
        (&top - 1_u32, true),
        (-top.clone(), true),
        (top.clone(), false),
        (-&top - 1_u32, false),
    ] {
        let narrowed = vast(&value).unwrap().narrow();
        assert_eq!(narrowed.is_some(), fits, "{value}");
        if let Some(narrowed) = narrowed {
            assert_eq!(vast_mod::Vast::from_wide(narrowed), vast(&value).unwrap());
        }
    }
}

#[test]
fn the_extremes_overflow_where_big_integers_leave_the_range() {
    let half = vast(&-(num_bigint::BigInt::from(1_u32) << 3582_u32)).unwrap();
    let least = half.checked_add(&half).unwrap();
    assert_eq!(big(least), -(num_bigint::BigInt::from(1_u32) << 3583_u32));
    assert_eq!(least.checked_neg(), None);
    assert_eq!(least.checked_sub(&vast_mod::Vast::ONE), None);
    assert_eq!(least.gcd(&vast_mod::Vast::ZERO), None);
    let most = vast(&((num_bigint::BigInt::from(1_u32) << 3583_u32) - 1)).unwrap();
    assert_eq!(most.checked_add(&vast_mod::Vast::ONE), None);
    assert_eq!(most.checked_mul_i128(2), None);
    assert_eq!(most.checked_mul(&most), None);
}

#[test]
fn checked_sub_handles_signs_equal_operands_and_max_span_boundaries() {
    let two_to_3582 = num_bigint::BigInt::from(1_u32) << 3582_u32;
    let two_to_3583 = num_bigint::BigInt::from(1_u32) << 3583_u32;
    let half = vast(&-&two_to_3582).unwrap();
    let least = half.checked_add(&half).unwrap();
    let most = vast(&(&two_to_3583 - 1_u32)).unwrap();
    let one = vast_mod::Vast::ONE;
    let neg_one = vast_mod::Vast::from_i128(-1);
    let boundary_neg_limb =
        vast(&(-(num_bigint::BigInt::from(1_u32) << (64 * (vast_mod::LIMBS - 1) - 1)))).unwrap();
    let boundary_pos_limb =
        vast(&((num_bigint::BigInt::from(1_u32) << (64 * (vast_mod::LIMBS - 1) - 1)) - 1)).unwrap();
    let below_max_span =
        vast(&((num_bigint::BigInt::from(1_u32) << (64 * (vast_mod::LIMBS - 2) - 1)) - 1)).unwrap();
    let cross_64 = vast_mod::Vast::from_i128(1).checked_shl(64).unwrap();
    let cross_64_plus = cross_64.checked_add(&one).unwrap();

    // Equal operands of every sign and span yield zero.
    for value in [
        vast_mod::Vast::ZERO,
        one,
        neg_one,
        cross_64,
        below_max_span,
        boundary_pos_limb,
        boundary_neg_limb,
        most,
        least,
    ] {
        assert_eq!(value.checked_sub(&value), Some(vast_mod::Vast::ZERO));
    }

    // (-1) - (-2^3583) = 2^3583 - 1 (fits even though -(-2^3583) overflows), while 0 - (-2^3583) overflows.
    assert_eq!(neg_one.checked_sub(&least), Some(most));
    assert_eq!(vast_mod::Vast::ZERO.checked_sub(&least), None);
    assert_eq!(
        vast_mod::Vast::from_i128(-2).checked_sub(&least),
        vast(&(&two_to_3583 - 2_u32))
    );
    assert_eq!(most.checked_sub(&neg_one), None);
    assert_eq!(least.checked_sub(&one), None);
    assert_eq!(least.checked_sub(&neg_one), vast(&-(&two_to_3583 - 1_u32)));

    // Sign flips, negative operands, and span = LIMBS - 1 / LIMBS / LIMBS + 1 boundaries.
    let samples = [
        vast_mod::Vast::ZERO,
        one,
        neg_one,
        vast_mod::Vast::from_i128(7),
        vast_mod::Vast::from_i128(-7),
        cross_64,
        cross_64_plus,
        cross_64.checked_neg().unwrap(),
        below_max_span,
        below_max_span.checked_neg().unwrap(),
        boundary_pos_limb,
        boundary_neg_limb,
        vast(&two_to_3582).unwrap(),
        vast(&-&two_to_3582).unwrap(),
        most,
        least,
    ];
    for a in samples {
        for b in samples {
            let diff = big(a) - big(b);
            let expected = if diff == -&two_to_3583 {
                Some(least)
            } else {
                vast(&diff)
            };
            assert_eq!(a.checked_sub(&b), expected, "{:?} - {:?}", big(a), big(b));
        }
    }
}

#[test]
fn checked_mul_handles_signs_zeros_and_limb_boundaries() {
    let two_to_3583 = num_bigint::BigInt::from(1_u32) << 3583_u32;
    let half = vast(&-(num_bigint::BigInt::from(1_u32) << 3582_u32)).unwrap();
    let least = half.checked_add(&half).unwrap();
    let most = vast(&(&two_to_3583 - 1_u32)).unwrap();
    let neg_one = vast_mod::Vast::from_i128(-1);

    // Zero absorbs any operand, including least and most.
    for value in [
        vast_mod::Vast::ZERO,
        vast_mod::Vast::ONE,
        neg_one,
        most,
        least,
    ] {
        assert_eq!(
            vast_mod::Vast::ZERO.checked_mul(&value),
            Some(vast_mod::Vast::ZERO)
        );
        assert_eq!(
            value.checked_mul(&vast_mod::Vast::ZERO),
            Some(vast_mod::Vast::ZERO)
        );
    }

    // Sign and extreme-value boundaries: magnitude 2^3583 overflows Vast::signed even when
    // negative, while ±(2^3583 - 1) fits in both signs.
    assert_eq!(least.checked_mul(&vast_mod::Vast::ONE), None);
    assert_eq!(least.checked_mul(&neg_one), None);
    assert_eq!(most.checked_mul(&neg_one), vast(&-(&two_to_3583 - 1_u32)));
    assert_eq!(
        least
            .checked_add(&vast_mod::Vast::ONE)
            .unwrap()
            .checked_mul(&neg_one),
        Some(most)
    );

    // Exact 2^3583 boundary from two half-width factors overflows in either sign, while
    // (2^1792 - 1) * 2^1791 fits in both signs.
    let p_1792 = vast_mod::Vast::ONE.checked_shl(1792).unwrap();
    let p_1791 = vast_mod::Vast::ONE.checked_shl(1791).unwrap();
    let n_1792 = p_1792.checked_neg().unwrap();
    let n_1791 = p_1791.checked_neg().unwrap();
    assert_eq!(p_1792.checked_mul(&p_1791), None);
    assert_eq!(n_1792.checked_mul(&n_1791), None);
    assert_eq!(n_1792.checked_mul(&p_1791), None);
    assert_eq!(p_1792.checked_mul(&n_1791), None);
    let below_1792 = p_1792.checked_sub(&vast_mod::Vast::ONE).unwrap();
    let neg_below_1792 = below_1792.checked_neg().unwrap();
    let expected_below = ((num_bigint::BigInt::from(1_u32) << 1792_u32) - 1_u32) << 1791_u32;
    assert_eq!(below_1792.checked_mul(&p_1791), vast(&expected_below));
    assert_eq!(neg_below_1792.checked_mul(&p_1791), vast(&-expected_below));
    assert_eq!(
        p_1791.checked_mul(&p_1791),
        vast(&(num_bigint::BigInt::from(1_u32) << 3582_u32))
    );

    // Limb-count guard: used_first + used_second - 2 == LIMBS overflows immediately, while
    // used_first + used_second - 2 == LIMBS - 1 checks the high limb.
    let half_limbs = vast_mod::Vast::ONE.checked_shl(64 * 28).unwrap(); // 29 limbs used
    let high_limbs = vast_mod::Vast::ONE.checked_shl(64 * 27).unwrap(); // 28 limbs used: 29 + 28 - 2 = 55 == LIMBS - 1
    assert_eq!(half_limbs.checked_mul(&half_limbs), None);
    assert_eq!(
        half_limbs.checked_mul(&high_limbs),
        vast(&(num_bigint::BigInt::from(1_u32) << (64 * 55_u32)))
    );
    assert_eq!(
        half_limbs.checked_neg().unwrap().checked_mul(&high_limbs),
        vast(&-(num_bigint::BigInt::from(1_u32) << (64 * 55_u32)))
    );
    let below_sign_val = (num_bigint::BigInt::from(1_u32) << (64 * 28 + 63)) - 1_u32;
    let below_sign = vast(&below_sign_val).unwrap();
    assert_eq!(
        below_sign.checked_mul(&high_limbs),
        vast(&(&below_sign_val << (64 * 27_u32)))
    );
    let overflow_sign = vast(&(num_bigint::BigInt::from(1_u32) << (64 * 28 + 63))).unwrap();
    assert_eq!(overflow_sign.checked_mul(&high_limbs), None);
    let overflow_high = vast(&((num_bigint::BigInt::from(1_u32) << (64 * 29)) - 1_u32)).unwrap();
    let high_two = vast_mod::Vast::ONE.checked_shl(64 * 27 + 1).unwrap();
    assert_eq!(overflow_high.checked_mul(&high_two), None);
}

proptest! {
    #[test]
    fn arithmetic_agrees_with_big_integers(a in value(40), b in value(40), shift in 0_u32..3600) {
        let (x, y) = (big(a), big(b));
        prop_assert_eq!(a.checked_add(&b), vast(&(&x + &y)));
        prop_assert_eq!(a.checked_sub(&b), vast(&(&x - &y)));
        prop_assert_eq!(a.checked_neg(), vast(&-&x));
        prop_assert_eq!(a.checked_mul(&b), vast(&(&x * &y)));
        prop_assert_eq!(a.cmp(&b), x.cmp(&y));
        prop_assert_eq!(
            magnitude_key(a).cmp(&magnitude_key(b)),
            x.abs().cmp(&y.abs())
        );
        prop_assert_eq!(u64::from(a.bit_length()), x.bits());
        prop_assert_eq!(modulo(&big(a.wrapping_mul(&b)), 3584), modulo(&(&x * &y), 3584));
        prop_assert_eq!(modulo(&big(a.wrapping_sub(&b)), 3584), modulo(&(&x - &y), 3584));

        let floor = if x.is_negative() {
            -((-&x - 1_u32) >> shift) - 1_u32
        } else {
            &x >> shift
        };
        prop_assert_eq!(big(a.floor_shr(shift)), floor);
        let shifted = &x << shift;
        let fits = x.is_zero() || shifted.abs().bits() < 3584;
        prop_assert_eq!(a.checked_shl(shift), vast(&shifted).filter(|_| fits));
        let bits = shift.min(3583);
        prop_assert_eq!(big(a.low(bits)), modulo(&x, bits));
        let bits = shift.clamp(1, 3584);
        let half = num_bigint::BigInt::from(1_u32) << (bits - 1);
        let residue = modulo(&x, bits);
        let extended = if residue >= half { residue - (num_bigint::BigInt::from(1_u32) << bits) } else { residue };
        prop_assert_eq!(big(a.sign_extended(bits)), extended);
        if !x.is_zero() {
            prop_assert_eq!(u64::from(a.trailing_zeros()), x.trailing_zeros().unwrap());
        }
        prop_assert_eq!(a.cmp_magnitude(&b), x.abs().cmp(&y.abs()));
        let p = crate::integer::MERSENNE_61;
        let p_big = num_bigint::BigInt::from(p);
        let expected_mod = ((&x % &p_big) + &p_big) % &p_big;
        prop_assert_eq!(num_bigint::BigInt::from(a.residue(p)), expected_mod);
        for d in [1_u64, 2, 7, 1_000_000_007, u64::MAX] {
            let d_big = num_bigint::BigInt::from(d);
            let rem = &x % &d_big;
            let expected = if rem.is_zero() { vast(&(&x / &d_big)) } else { None };
            prop_assert_eq!(a.exact_div_u64(d), expected);
        }
    }

    #[test]
    fn gcds_and_divisions_agree_with_big_integers(a in value(30), b in value(24)) {
        let (x, y) = (big(a), big(b));
        let (mut first, mut second) = (x.abs(), y.abs());
        while !second.is_zero() {
            let rest = &first % &second;
            first = second;
            second = rest;
        }
        prop_assert_eq!(a.gcd(&b).map(big), Some(first));

        if !y.is_zero() {
            if let Some(product) = a.checked_mul(&b) {
                prop_assert_eq!(integer::Division::exact(&product, &b), Some(a));
            }
            let exact = integer::Division::exact(&a, &b);
            prop_assert_eq!(exact.is_some(), (&x % &y).is_zero());
            if let Some(quotient) = exact {
                prop_assert_eq!(big(quotient), &x / &y);
            }
            let positive = vast(&y.abs()).unwrap();
            let quotient = &x / y.abs();
            let floor = if (&x - &quotient * y.abs()).is_negative() { quotient - 1_u32 } else { quotient };
            prop_assert_eq!(integer::Division::floor(&a, &positive).map(big), Some(floor));
        }
    }

    #[test]
    fn fractions_over_the_wide_type_stay_in_lowest_terms(
        a in value(12), b in value(12), c in value(12), d in value(12)
    ) {
        let (Some(first), Some(second)) = (
            integer::Fraction::new(a, b),
            integer::Fraction::new(c, d),
        ) else {
            return Ok(());
        };
        let sum = first.checked_add(second).unwrap();
        let expected = num_rational::BigRational::new(big(a), big(b))
            + num_rational::BigRational::new(big(c), big(d));
        prop_assert_eq!(big(sum.numerator()), expected.numer().clone());
        prop_assert_eq!(big(sum.denominator()), expected.denom().clone());
    }
}

#[test]
fn wrapping_mul_low_agrees_with_big_integers() {
    let a = vast(&((num_bigint::BigInt::from(1_u32) << 300_u32) + 123_456_789_u32)).unwrap();
    let b = vast(&-((num_bigint::BigInt::from(1_u32) << 250_u32) + 987_654_321_u32)).unwrap();
    let (x, y) = (big(a), big(b));
    assert_eq!(a.wrapping_mul_low(&b, 0), vast_mod::Vast::ZERO);
    for bits in [1_u32, 63, 64, 65, 192, 513, 1280, 3584] {
        assert_eq!(
            modulo(&big(a.wrapping_mul_low(&b, bits)), bits),
            modulo(&(&x * &y), bits),
            "bits={bits}"
        );
    }
}

#[test]
fn one_and_two_limb_fast_paths_agree_with_big_integers() {
    let vals = [
        0_i128,
        1,
        -1,
        i128::from(u64::MAX),
        -i128::from(u64::MAX),
        (1_i128 << 64) + 17,
        -((1_i128 << 64) + 17),
        i128::MAX,
        i128::MIN,
    ];
    for &a in &vals {
        let va = vast_mod::Vast::from_i128(a);
        assert_eq!(
            va.trailing_zeros(),
            if a == 0 { 3584 } else { a.trailing_zeros() }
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
            assert_eq!(
                va.floor_shr(bits),
                vast_mod::Vast::from_i128(expected),
                "{a} >> {bits}"
            );
        }
        for &b in &vals {
            let vb = vast_mod::Vast::from_i128(b);
            assert_eq!(
                big(va.checked_add(&vb).unwrap()),
                num_bigint::BigInt::from(a) + num_bigint::BigInt::from(b),
                "{a}+{b}"
            );
            assert_eq!(
                big(va.checked_sub(&vb).unwrap()),
                num_bigint::BigInt::from(a) - num_bigint::BigInt::from(b),
                "{a}-{b}"
            );
            assert_eq!(
                big(va.checked_mul(&vb).unwrap()),
                num_bigint::BigInt::from(a) * num_bigint::BigInt::from(b),
                "{a}*{b}"
            );
        }
        for &d in &[1_i128, -1, 2, -2, 6, -6, 3, -3, 17, -17, 1_000_003] {
            let vd = vast_mod::Vast::from_i128(d);
            let div = integer::Divisor::new(&vd).unwrap();
            let ab = num_bigint::BigInt::from(a);
            let db = num_bigint::BigInt::from(d);
            let exact = ((&ab % &db) == num_bigint::BigInt::from(0_i32)).then(|| &ab / &db);
            assert_eq!(div.exact(&va).map(big), exact, "{a}/{d}");
            assert_eq!(div.exact_bareiss(&va).map(big), exact, "bareiss {a}/{d}");
        }
    }
}
