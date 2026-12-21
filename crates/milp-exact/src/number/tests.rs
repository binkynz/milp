//! Unit and property tests for [`crate::number::Rational`].

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash as _, Hasher as _};

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use proptest::prelude::*;

use crate::{decimal, number, rational, value, wide};

fn hash_of(value: &number::Rational) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn big(numer: i128, denom: i128) -> num_rational::BigRational {
    num_rational::BigRational::new(
        num_bigint::BigInt::from(numer),
        num_bigint::BigInt::from(denom),
    )
}

#[test]
fn canonical_invariants_and_i128_min_max_edges() {
    assert!(number::Rational::zero().is_zero());
    assert_eq!(number::Rational::zero().as_ratio_i128(), Some((0, 1)));
    assert_eq!(number::Rational::one().as_i128(), Some(1));
    assert_eq!(
        number::Rational::new(0, -9).unwrap().as_ratio_i128(),
        Some((0, 1))
    );
    assert_eq!(
        number::Rational::new(1, 0),
        Err(number::NumericError::ZeroDenominator)
    );
    assert_eq!(
        number::Rational::new(-6, -9).unwrap().as_ratio_i128(),
        Some((2, 3))
    );
    assert_eq!(
        number::Rational::new(6, -9).unwrap().as_ratio_i128(),
        Some((-2, 3))
    );

    let min = number::Rational::from(i128::MIN);
    assert_eq!(min.as_i128(), Some(i128::MIN));
    assert!(min.is_integer());
    assert!(min.is_negative());
    assert!(!min.is_positive());

    let neg_min = min.negated();
    assert_eq!(neg_min.as_i128(), None);
    assert_eq!(neg_min.as_ratio_i128(), None);
    assert!(neg_min.is_integer());
    assert!(neg_min.is_positive());
    assert_eq!(min.abs(), neg_min);

    let back = &neg_min - &number::Rational::one();
    assert_eq!(back.as_i128(), Some(i128::MAX));

    let min_div_neg_one = number::Rational::new(i128::MIN, -1).unwrap();
    assert_eq!(min_div_neg_one, neg_min);
    assert_eq!(min_div_neg_one.as_ratio_i128(), None);

    let min_div_min = number::Rational::new(i128::MIN, i128::MIN).unwrap();
    assert_eq!(min_div_min, number::Rational::one());
    assert_eq!(min_div_min.as_i128(), Some(1));

    let min_denom = number::Rational::new(1, i128::MIN).unwrap();
    assert_eq!(min_denom.as_ratio_i128(), None);
    assert_eq!(
        min_denom.to_big_rational(),
        num_rational::BigRational::new(
            num_bigint::BigInt::from(-1),
            -num_bigint::BigInt::from(i128::MIN)
        )
    );

    let half_min = number::Rational::new(i128::MIN, -2).unwrap();
    assert_eq!(half_min.as_i128(), Some(1_i128 << 126));

    let spilled = &number::Rational::from(i128::MAX) + &number::Rational::from(i128::MAX);
    assert_eq!(spilled.as_ratio_i128(), None);
    let cancelled = &spilled - &number::Rational::from(i128::MAX);
    assert_eq!(cancelled.as_i128(), Some(i128::MAX));
}

#[test]
fn from_bigint_parts_with_scratch_covers_zero_sign_inline_and_reuse() {
    let mut scratch = rational::GcdScratch::new();

    assert_eq!(
        number::Rational::from_bigint_parts_with_scratch(
            num_bigint::BigInt::from(5),
            num_bigint::BigInt::zero(),
            &mut scratch,
        ),
        Err(number::NumericError::ZeroDenominator)
    );

    let big_neg_den: num_bigint::BigInt = -(num_bigint::BigInt::one() << 200_u32);
    let zero = number::Rational::from_bigint_parts_with_scratch(
        num_bigint::BigInt::zero(),
        big_neg_den.clone(),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(zero, number::Rational::zero());
    assert_eq!(zero.as_ratio_i128(), Some((0, 1)));

    // Inline negative-denominator normalization and >128-bit negative-denominator normalization.
    let small_neg_den = number::Rational::from_bigint_parts_with_scratch(
        num_bigint::BigInt::from(6),
        num_bigint::BigInt::from(-9),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(small_neg_den.as_ratio_i128(), Some((-2, 3)));

    let big_pos_num: num_bigint::BigInt =
        (num_bigint::BigInt::one() << 140_u32) + num_bigint::BigInt::from(3);
    let big_signed = number::Rational::from_bigint_parts_with_scratch(
        big_pos_num.clone(),
        big_neg_den.clone(),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(
        big_signed.to_big_rational(),
        num_rational::BigRational::new(big_pos_num, big_neg_den)
    );

    // d_abs == 1 with numer = 2^127 and denom = -1 normalizes back to inline i128::MIN.
    let i128_min_from_big = number::Rational::from_bigint_parts_with_scratch(
        num_bigint::BigInt::one() << 127_u32,
        num_bigint::BigInt::from(-1),
        &mut scratch,
    )
    .unwrap();
    assert_eq!(i128_min_from_big, number::Rational::from(i128::MIN));
    assert_eq!(i128_min_from_big.as_i128(), Some(i128::MIN));

    // Common factor g > 1 reduces >128-bit components back into inline i128.
    let common_factor: num_bigint::BigInt =
        (num_bigint::BigInt::one() << 140_u32) + num_bigint::BigInt::from(19);
    let reduced_inline = number::Rational::from_bigint_parts_with_scratch(
        &common_factor * 7_i64,
        &common_factor * 11_i64,
        &mut scratch,
    )
    .unwrap();
    assert_eq!(reduced_inline.as_ratio_i128(), Some((7, 11)));

    // Reusing the same GcdScratch across mixed bit widths matches from_bigint_parts.
    for bits in [0_u32, 64, 128, 130, 260] {
        let base: num_bigint::BigInt =
            (num_bigint::BigInt::one() << bits) + num_bigint::BigInt::from(15);
        let n = &base * -21_i64;
        let d = &base * -35_i64;
        let with_scratch =
            number::Rational::from_bigint_parts_with_scratch(n.clone(), d.clone(), &mut scratch)
                .unwrap();
        let fresh = number::Rational::from_bigint_parts(n, d).unwrap();
        assert_eq!(with_scratch, fresh);
    }
}

#[test]
fn from_bigint_parts_with_fixed_denom_covers_zero_sign_inline_and_big() {
    let mut zero_gcd = rational::FixedDenomGcd::new(&num_bigint::BigUint::zero());
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            num_bigint::BigInt::from(0),
            false,
            &mut zero_gcd,
        ),
        Err(number::NumericError::ZeroDenominator)
    );

    let mut one_gcd = rational::FixedDenomGcd::new(&num_bigint::BigUint::one());
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            num_bigint::BigInt::from(1),
            true,
            &mut one_gcd,
        )
        .unwrap()
        .as_i128(),
        Some(-1)
    );
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            num_bigint::BigInt::one() << 127_u32,
            true,
            &mut one_gcd,
        )
        .unwrap()
        .as_i128(),
        Some(i128::MIN)
    );

    let big_den_mag = (num_bigint::BigUint::one() << 140_u32) + num_bigint::BigUint::from(19_u64);
    let mut big_gcd = rational::FixedDenomGcd::new(&(&big_den_mag * 35_u64));
    let big_den_neg =
        num_bigint::BigInt::from_biguint(num_bigint::Sign::Minus, big_gcd.denom().clone());
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            num_bigint::BigInt::zero(),
            true,
            &mut big_gcd,
        )
        .unwrap()
        .as_ratio_i128(),
        Some((0, 1))
    );
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            big_den_neg.clone(),
            true,
            &mut big_gcd,
        )
        .unwrap(),
        number::Rational::one()
    );
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(
            -big_den_neg.clone(),
            true,
            &mut big_gcd,
        )
        .unwrap(),
        number::Rational::from(-1_i128)
    );
    let n_pos = num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, &big_den_mag * 21_u64);
    assert_eq!(
        number::Rational::from_bigint_parts_with_fixed_denom(n_pos, true, &mut big_gcd)
            .unwrap()
            .as_ratio_i128(),
        Some((-3, 5))
    );

    // u128::MAX denominator (> i128::MAX) reduces inline when reduced denom fits in i128,
    // and stays Big when irreducible.
    let mut u128_max_gcd = rational::FixedDenomGcd::new(&num_bigint::BigUint::from(u128::MAX));
    let reduced = number::Rational::from_bigint_parts_with_fixed_denom(
        num_bigint::BigInt::from(3_u64),
        true,
        &mut u128_max_gcd,
    )
    .unwrap();
    assert_eq!(
        reduced.as_ratio_i128(),
        Some((-1, i128::try_from(u128::MAX / 3).unwrap()))
    );
    let irreducible = number::Rational::from_bigint_parts_with_fixed_denom(
        num_bigint::BigInt::from(1_u64),
        true,
        &mut u128_max_gcd,
    )
    .unwrap();
    assert_eq!(irreducible.as_ratio_i128(), None);
    assert_eq!(
        irreducible.to_big_rational(),
        num_rational::BigRational::new(
            num_bigint::BigInt::from(-1),
            num_bigint::BigInt::from(u128::MAX),
        )
    );
}

#[test]
fn small_and_big_eq_ord_hash_agree_after_normalization() {
    let big_one = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1));
    let huge = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << 200);
    let recovered = number::Rational::from_big(&huge + &big_one) - number::Rational::from_big(huge);

    assert_eq!(recovered.as_i128(), Some(1));
    assert_eq!(recovered, number::Rational::one());
    assert_eq!(hash_of(&recovered), hash_of(&number::Rational::one()));

    let big_val = number::Rational::from_big(num_rational::BigRational::from_integer(
        num_bigint::BigInt::from(1) << 150,
    ));
    let neg_big_val = -big_val.clone();
    let small_val = number::Rational::new(7, 3).unwrap();
    let ordered = BTreeSet::from([
        big_val.clone(),
        small_val.clone(),
        neg_big_val.clone(),
        number::Rational::zero(),
    ]);
    let list: Vec<number::Rational> = ordered.into_iter().collect();
    assert_eq!(
        list,
        vec![neg_big_val, number::Rational::zero(), small_val, big_val]
    );
}

#[test]
fn from_value_and_from_decimal_are_lossless() {
    let v_dyadic = value::Value::new(wide::Wide::from_i128(-30), 3);
    let r_dyadic = number::Rational::from_value(v_dyadic);
    assert_eq!(r_dyadic.as_ratio_i128(), Some((-15, 4)));

    let v_general =
        value::Value::fraction(wide::Wide::from_i128(30), 1, wide::Wide::from_i128(24)).unwrap();
    assert_eq!(
        number::Rational::from_value(v_general).as_ratio_i128(),
        Some((5, 8))
    );

    let wide_num = wide::Wide::from_i128(3).checked_shl(200).unwrap();
    let wide_den = wide::Wide::from_i128(5);
    let v_wide = value::Value::fraction(wide_num, 199, wide_den).unwrap();
    assert_eq!(
        number::Rational::from_value(v_wide).as_ratio_i128(),
        Some((6, 5))
    );

    let very_wide = value::Value::fraction(wide_num, 0, wide_den).unwrap();
    assert_eq!(
        number::Rational::from_value(very_wide).to_big_rational(),
        num_rational::BigRational::new(
            num_bigint::BigInt::from(3) << 200,
            num_bigint::BigInt::from(5)
        )
    );
    assert_eq!(
        number::Rational::from_value(value::Value::ZERO),
        number::Rational::zero()
    );

    let dec: decimal::Decimal = "-0.0025".parse().unwrap();
    assert_eq!(
        number::Rational::from_decimal(&dec).as_ratio_i128(),
        Some((-1, 400))
    );
    let big_dec: decimal::Decimal = "1e60".parse().unwrap();
    assert_eq!(
        number::Rational::from(&big_dec).to_big_rational(),
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(10).pow(60))
    );
}

#[test]
fn checked_div_floor_ceil_and_from_str() {
    let a = number::Rational::new(3, 4).unwrap();
    let b = number::Rational::new(-9, 8).unwrap();
    assert_eq!(a.checked_div(&number::Rational::zero()), None);
    assert_eq!(a.checked_div(&b).unwrap().as_ratio_i128(), Some((-2, 3)));
    assert_eq!(
        number::Rational::zero().checked_div(&b).unwrap(),
        number::Rational::zero()
    );

    assert_eq!(b.floor_bigint(), num_bigint::BigInt::from(-2));
    assert_eq!(b.ceil_bigint(), num_bigint::BigInt::from(-1));
    assert_eq!(a.floor_bigint(), num_bigint::BigInt::from(0));
    assert_eq!(a.ceil_bigint(), num_bigint::BigInt::from(1));
    assert_eq!(
        number::Rational::from(i128::MIN).floor_bigint(),
        num_bigint::BigInt::from(i128::MIN)
    );
    assert_eq!(
        number::Rational::from(i128::MIN).ceil_bigint(),
        num_bigint::BigInt::from(i128::MIN)
    );

    assert_eq!(
        "42".parse::<number::Rational>().unwrap().as_i128(),
        Some(42)
    );
    assert_eq!(
        "-6/4".parse::<number::Rational>().unwrap().as_ratio_i128(),
        Some((-3, 2))
    );
    assert_eq!(
        "1.25".parse::<number::Rational>().unwrap().as_ratio_i128(),
        Some((5, 4))
    );
    assert_eq!(
        "1e-2".parse::<number::Rational>().unwrap().as_ratio_i128(),
        Some((1, 100))
    );
    assert_eq!(
        format!("{}/3", num_bigint::BigInt::from(1) << 150)
            .parse::<number::Rational>()
            .unwrap()
            .to_big_rational(),
        num_rational::BigRational::new(
            num_bigint::BigInt::from(1) << 150,
            num_bigint::BigInt::from(3)
        )
    );
    assert_eq!(
        "1/0".parse::<number::Rational>(),
        Err(number::NumericError::ZeroDenominator)
    );
    assert_eq!(
        "1e1001".parse::<number::Rational>(),
        Err(number::NumericError::ExponentOutOfRange { exponent: 1001 })
    );
    for bad in ["", "1/2/3", " 1", "1/2.5", "abc", "1_000/2"] {
        assert_eq!(
            bad.parse::<number::Rational>(),
            Err(number::NumericError::InvalidLiteral)
        );
    }

    let big_ratio = number::Rational::from_big(num_rational::BigRational::new(
        (num_bigint::BigInt::from(1) << 1500) * num_bigint::BigInt::from(3),
        num_bigint::BigInt::from(1) << 1499,
    ));
    assert!((big_ratio.to_f64_lossy() - 6.0).abs() < 1e-12);
}

#[test]
fn send_and_sync_compile_and_transfer() {
    fn require<T: Send + Sync>(value: T) -> T {
        value
    }
    let val = require(number::Rational::new(7, 11).unwrap());
    assert_eq!(val.to_string(), "7/11");
}

#[test]
fn from_value_preserves_full_odd_denominator_when_shift_overflows_u128() {
    // 1 / (3 * 2^127): u128::checked_shl(127) previously truncated bit 1 of 3.
    let val = value::Value::fraction(wide::Wide::ONE, 127, wide::Wide::from_i128(3)).unwrap();
    let expected = num_rational::BigRational::new(
        num_bigint::BigInt::from(1),
        num_bigint::BigInt::from(3) << 127_u32,
    );
    assert_eq!(
        number::Rational::from_value(val).to_big_rational(),
        expected
    );

    // -1 / ((2^100 + 1) * 2^50): shifting 101-bit odd denominator left by 50 exceeds u128.
    let big_odd_i128 = (1_i128 << 100) + 1;
    let val_wide = value::Value::fraction(
        wide::Wide::from_i128(-1),
        50,
        wide::Wide::from_i128(big_odd_i128),
    )
    .unwrap();
    let expected_wide = num_rational::BigRational::new(
        num_bigint::BigInt::from(-1),
        num_bigint::BigInt::from(big_odd_i128) << 50_u32,
    );
    assert_eq!(
        number::Rational::from_value(val_wide).to_big_rational(),
        expected_wide
    );

    // Exact boundary that fits in u128: (2^100 + 1) * 2^27 has 128 bits.
    let val_fit =
        value::Value::fraction(wide::Wide::ONE, 27, wide::Wide::from_i128(big_odd_i128)).unwrap();
    let expected_fit = num_rational::BigRational::new(
        num_bigint::BigInt::from(1),
        num_bigint::BigInt::from(big_odd_i128) << 27_u32,
    );
    assert_eq!(
        number::Rational::from_value(val_fit).to_big_rational(),
        expected_fit
    );

    // i128::MIN negation, abs, division, floor, ceil, and zero denominator invariants.
    let min_rat = number::Rational::new(i128::MIN, 1).unwrap();
    assert_eq!(min_rat.as_i128(), Some(i128::MIN));
    assert_eq!(
        min_rat.negated().to_big_rational(),
        num_rational::BigRational::from_integer(-num_bigint::BigInt::from(i128::MIN))
    );
    assert_eq!(
        min_rat.abs().to_big_rational(),
        num_rational::BigRational::from_integer(-num_bigint::BigInt::from(i128::MIN))
    );
    assert_eq!(min_rat.floor_bigint(), num_bigint::BigInt::from(i128::MIN));
    assert_eq!(min_rat.ceil_bigint(), num_bigint::BigInt::from(i128::MIN));
    assert_eq!(
        number::Rational::one().checked_div(&number::Rational::zero()),
        None
    );
    assert_eq!(
        number::Rational::new(1, 0),
        Err(number::NumericError::ZeroDenominator)
    );
    assert_eq!(
        number::Rational::new(i128::MIN, i128::MIN).unwrap(),
        number::Rational::one()
    );
    let inv_min = number::Rational::one().checked_div(&min_rat).unwrap();
    assert_eq!(
        inv_min.to_big_rational(),
        num_rational::BigRational::new(
            num_bigint::BigInt::from(1),
            num_bigint::BigInt::from(i128::MIN)
        )
    );

    for bad in [
        "1e++2", "1e+-2", "1e-+2", "1e--2", "1E++2", "1d+-2", "1D++2",
    ] {
        assert!(bad.parse::<number::Rational>().is_err(), "{bad}");
    }
}

proptest! {
    #[test]
    fn arithmetic_floor_ceil_and_ord_match_big_rational(
        n1 in -1_000_000_000_i128..1_000_000_000,
        d1 in 1_i128..1_000_000,
        n2 in -1_000_000_000_i128..1_000_000_000,
        d2 in 1_i128..1_000_000,
        shift in 0_u32..160,
    ) {
        let r1 = number::Rational::new(n1, d1).unwrap();
        let r2 = number::Rational::new(n2, d2).unwrap();
        let b1 = big(n1, d1);
        let b2 = big(n2, d2);

        prop_assert_eq!((&r1 + &r2).to_big_rational(), &b1 + &b2);
        prop_assert_eq!((&r1 - &r2).to_big_rational(), &b1 - &b2);
        prop_assert_eq!((&r1 * &r2).to_big_rational(), &b1 * &b2);
        prop_assert_eq!(r1.negated().to_big_rational(), -b1.clone());
        prop_assert_eq!(r1.abs().to_big_rational(), b1.abs());
        prop_assert_eq!(r1.floor_bigint(), b1.floor().to_integer());
        prop_assert_eq!(r1.ceil_bigint(), b1.ceil().to_integer());
        prop_assert_eq!(r1.cmp(&r2), b1.cmp(&b2));
        prop_assert_eq!(
            r1.checked_div(&r2).map(number::Rational::into_big_rational),
            (!b2.is_zero()).then(|| &b1 / &b2)
        );
        if let Some(approx) = b1.to_f64() {
            prop_assert!((r1.to_f64_lossy() - approx).abs() <= approx.abs() * 1e-12 + 1e-300);
        }

        let scale = number::Rational::from_big(num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << shift));
        let s1 = &r1 * &scale;
        let sb1 = &b1 * num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << shift);
        prop_assert_eq!(&s1.to_big_rational(), &sb1);
        prop_assert_eq!(s1.cmp(&r2), sb1.cmp(&b2));
        prop_assert_eq!(r2.cmp(&s1), b2.cmp(&sb1));
        prop_assert_eq!(
            s1.checked_div(&number::Rational::one())
                .unwrap()
                .as_ratio_i128()
                .is_some(),
            s1.as_ratio_i128().is_some()
        );
    }
}
