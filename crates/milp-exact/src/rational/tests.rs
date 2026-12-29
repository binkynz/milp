//! Unit and property tests for [`Rational`] and [`Dyadic`].

#![expect(
    clippy::disallowed_methods,
    reason = "bit-exact IEEE-754 test assertions"
)]

use std::collections::BTreeSet;
use std::hash::{DefaultHasher, Hash, Hasher};

use num_bigint::BigInt;
use num_integer::Integer as _;
use proptest::prelude::*;

use super::{Error, Rational, lcm_denominators};
use crate::dyadic::Dyadic;

fn ratio(numerator: i128, denominator: i128) -> Rational {
    Rational::new(numerator, denominator).unwrap()
}

fn power(bits: u32) -> BigInt {
    BigInt::from(1) << bits
}

fn hash(value: &Rational) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// Integers clustered around the word, double-word, and heap-allocated ranges.
fn any_integer() -> impl Strategy<Value = BigInt> {
    prop_oneof![
        (-20_i64..20).prop_map(BigInt::from),
        any::<i64>().prop_map(BigInt::from),
        any::<i128>().prop_map(BigInt::from),
        Just(BigInt::from(i128::MIN)),
        Just(BigInt::from(i128::MAX)),
        (any::<bool>(), prop::collection::vec(any::<u32>(), 0..12)).prop_map(
            |(negative, digits)| {
                let value = BigInt::from(num_bigint::BigUint::new(digits));
                if negative { -value } else { value }
            }
        ),
    ]
}

fn any_rational() -> impl Strategy<Value = Rational> {
    (any_integer(), any_integer())
        .prop_filter_map("zero denominator", |(numerator, denominator)| {
            Rational::from_bigints(numerator, denominator).ok()
        })
}

/// Checks lowest terms, the sign convention, and that the inline form is used exactly when it can
/// be, which together make structural equality correct.
fn is_canonical(value: &Rational) -> Result<(), TestCaseError> {
    let (numerator, denominator) = (value.numerator(), value.denominator());
    prop_assert!(*denominator > BigInt::ZERO);
    prop_assert_eq!(numerator.gcd(&denominator), BigInt::from(1));
    let inline = i128::try_from(&*numerator)
        .ok()
        .zip(i128::try_from(&*denominator).ok());
    prop_assert_eq!(value.to_i128_parts(), inline);
    Ok(())
}

#[test]
fn construction_reduces_and_moves_the_sign_to_the_numerator() {
    assert_eq!(ratio(-6, -12).to_i128_parts(), Some((1, 2)));
    assert_eq!(ratio(6, -4).to_i128_parts(), Some((-3, 2)));
    assert_eq!(ratio(0, -5), Rational::ZERO);
    assert_eq!(ratio(i128::MIN, i128::MIN), Rational::ONE);
    assert_eq!(Rational::new(1, 0), Err(Error::ZeroDenominator));
    assert_eq!(
        Rational::from_bigints(power(200), BigInt::ZERO),
        Err(Error::ZeroDenominator)
    );
}

#[test]
fn values_spill_past_the_inline_range_and_return() {
    let most = Rational::from(i128::MAX);
    let past = &most + &Rational::ONE;
    assert_eq!(past.to_i128_parts(), None);
    assert_eq!(past.numerator().into_owned(), power(127));
    assert_eq!(&past - &Rational::ONE, most);
    // `-2^127` is inline although `2^127` is not.
    let least = -&past;
    assert_eq!(least.to_i128(), Some(i128::MIN));
    assert_eq!(-&least, past);
    assert_eq!(least.abs(), past);
    let inverse = least.checked_recip().unwrap();
    assert_eq!(inverse.to_i128_parts(), None);
    assert_eq!(&inverse * &least, Rational::ONE);
}

#[test]
fn division_reports_a_zero_divisor() {
    assert_eq!(ratio(1, 2) / ratio(-3, 4), Ok(ratio(-2, 3)));
    assert_eq!(Rational::ONE / Rational::ZERO, Err(Error::DivisionByZero));
    assert_eq!(Rational::ZERO.checked_recip(), None);
    assert_eq!(ratio(1, 2).checked_div(&Rational::ZERO), None);
}

#[test]
fn rounding_covers_signs_and_ties() {
    for (numerator, denominator, floor, ceil, round) in [
        (7, 2, 3, 4, 4),
        (-7, 2, -4, -3, -4),
        (7, 3, 2, 3, 2),
        (-7, 3, -3, -2, -2),
        (8, 3, 2, 3, 3),
        (1, 2, 0, 1, 1),
        (-1, 2, -1, 0, -1),
        (-6, 3, -2, -2, -2),
        (0, 1, 0, 0, 0),
        (i128::MAX, 2, i128::MAX / 2, 1 << 126, 1 << 126),
        (i128::MIN, 1, i128::MIN, i128::MIN, i128::MIN),
    ] {
        let value = ratio(numerator, denominator);
        assert_eq!(value.floor(), BigInt::from(floor), "floor {value}");
        assert_eq!(value.ceil(), BigInt::from(ceil), "ceil {value}");
        assert_eq!(value.round(), BigInt::from(round), "round {value}");
    }
}

#[test]
fn text_round_trips_and_rejects_malformed_literals() {
    for (text, printed) in [("-6/4", "-3/2"), ("8/4", "2"), ("+7", "7"), ("0/9", "0")] {
        assert_eq!(text.parse::<Rational>().unwrap().to_string(), printed);
    }
    assert_eq!("1/0".parse::<Rational>(), Err(Error::ZeroDenominator));
    for text in ["", "/", "1/", "/2", "1/2/3", "1_0", "+-1", " 1", "1.5", "-"] {
        assert_eq!(
            text.parse::<Rational>(),
            Err(Error::InvalidLiteral),
            "{text}"
        );
    }
}

#[test]
fn non_finite_floats_are_refused() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(Rational::from_f64_exact(value), Err(Error::NotFinite));
        assert_eq!(Dyadic::from_f64(value), None);
    }
}

#[test]
fn floats_convert_to_their_exact_value() {
    assert_eq!(Rational::from_f64_exact(-0.0), Ok(Rational::ZERO));
    assert_eq!(Rational::from_f64_exact(-0.375), Ok(ratio(-3, 8)));
    assert_eq!(
        Rational::from_f64_exact(0.1),
        Ok(ratio(3_602_879_701_896_397, 1 << 55))
    );
    let least = Rational::from_f64_exact(f64::from_bits(1)).unwrap();
    assert_eq!(least.denominator().into_owned(), power(1074));
}

#[test]
fn float_rounding_breaks_ties_to_even_across_the_range() {
    let unit = |bits: u32| Rational::from(power(bits));
    let float = |value: &Rational| value.to_f64().to_bits();
    let bits = |value: f64| value.to_bits();
    assert_eq!(
        float(&(unit(53) + Rational::ONE)),
        bits(9_007_199_254_740_992.0)
    );
    assert_eq!(
        float(&(unit(53) + Rational::from(3_i64))),
        bits(9_007_199_254_740_996.0)
    );
    // Half of the smallest subnormal ties to zero, and anything above it does not.
    let half_least = Rational::ONE.mul_pow2(-1075);
    assert_eq!(float(&half_least), bits(0.0));
    assert_eq!(float(&(&half_least * &ratio(3, 2))), 1);
    assert_eq!(float(&(&half_least * &ratio(3, 1))), 2);
    assert_eq!(float(&(&half_least * &ratio(1, 2))), bits(0.0));
    // The largest subnormal rounds up into the normal range.
    let normal = Rational::ONE.mul_pow2(-1022);
    assert_eq!(float(&(&normal - &half_least)), bits(f64::MIN_POSITIVE));
    // Halfway between the largest finite float and `2^1024` ties up to infinity.
    let limit = unit(1024) - unit(970);
    assert_eq!(float(&limit), bits(f64::INFINITY));
    assert_eq!(float(&(&limit - &Rational::ONE)), bits(f64::MAX));
    assert_eq!(float(&-unit(5000)), bits(f64::NEG_INFINITY));
}

#[test]
fn dyadics_share_a_scale() {
    let values: Vec<Dyadic> = [0.0, 6.0, -0.375, 0.5]
        .into_iter()
        .filter_map(Dyadic::from_f64)
        .collect();
    let shift = Dyadic::common_shift(&values);
    assert_eq!(shift, 3);
    let scaled: Option<Vec<BigInt>> = values.iter().map(|value| value.scaled(shift)).collect();
    assert_eq!(scaled, Some([0, 48, -3, 4].map(BigInt::from).to_vec()));
    let eighths = Dyadic::from_f64(-0.375).unwrap();
    assert_eq!((eighths.mantissa(), eighths.exponent()), (-3, -3));
    assert_eq!(eighths.scaled(2), None);
}

#[test]
fn equal_values_collapse_in_ordered_sets() {
    let set: BTreeSet<Rational> = [ratio(1, 2), ratio(2, 4), ratio(-1, -2), ratio(1, 3)].into();
    assert_eq!(
        set.into_iter().collect::<Vec<_>>(),
        [ratio(1, 3), ratio(1, 2)]
    );
}

proptest! {
    #[test]
    fn arithmetic_matches_cross_multiplication(a in any_rational(), b in any_rational()) {
        let (an, ad) = (a.numerator().into_owned(), a.denominator().into_owned());
        let (bn, bd) = (b.numerator().into_owned(), b.denominator().into_owned());
        let exact = |numerator, denominator| Rational::from_bigints(numerator, denominator);
        prop_assert_eq!(Ok(&a + &b), exact(&an * &bd + &bn * &ad, &ad * &bd));
        prop_assert_eq!(Ok(&a - &b), exact(&an * &bd - &bn * &ad, &ad * &bd));
        prop_assert_eq!(Ok(&a * &b), exact(&an * &bn, &ad * &bd));
        prop_assert_eq!(a.cmp(&b), (&an * &bd).cmp(&(&bn * &ad)));
        if !b.is_zero() {
            prop_assert_eq!(&a / &b, exact(&an * &bd, &ad * &bn));
        }
        let mut updated = a.clone();
        updated += &b;
        updated -= &b;
        prop_assert_eq!(&updated, &a);
    }

    #[test]
    fn results_are_canonical(a in any_rational(), b in any_rational(), exponent in -300_i32..300) {
        for value in [&a + &b, &a - &b, &a * &b, &a - &a, -&a, a.abs(), a.mul_pow2(exponent)] {
            is_canonical(&value)?;
        }
        if let Some(quotient) = a.checked_div(&b) {
            is_canonical(&quotient)?;
        }
    }

    #[test]
    fn equal_values_hash_alike(a in any_rational(), b in any_rational()) {
        let back = &(&a + &b) - &b;
        prop_assert_eq!(&back, &a);
        prop_assert_eq!(hash(&back), hash(&a));
    }

    #[test]
    fn rounding_brackets_the_value(a in any_rational()) {
        let [floor, ceil, round] = [a.floor(), a.ceil(), a.round()].map(Rational::from);
        prop_assert!(floor <= a && a <= ceil);
        let gap = if a.is_integer() { Rational::ZERO } else { Rational::ONE };
        prop_assert_eq!(&ceil - &floor, gap);
        prop_assert!((&round - &a).abs() <= ratio(1, 2));
    }

    #[test]
    fn text_round_trips(a in any_rational()) {
        prop_assert_eq!(a.to_string().parse::<Rational>(), Ok(a));
    }

    #[test]
    fn finite_floats_round_trip(bits in any::<u64>()) {
        let value = f64::from_bits(bits);
        prop_assume!(value.is_finite() && bits != (-0.0_f64).to_bits());
        let exact = Rational::from_f64_exact(value).unwrap();
        is_canonical(&exact)?;
        prop_assert_eq!(exact.to_f64().to_bits(), bits);
    }

    #[test]
    fn float_rounding_matches_decimal_parsing(digits in any::<i128>(), places in 0_u32..380) {
        prop_assume!(digits != 0);
        let value = Rational::from_bigints(BigInt::from(digits), BigInt::from(10).pow(places));
        let parsed: f64 = format!("{digits}e-{places}").parse().unwrap();
        prop_assert_eq!(value.unwrap().to_f64().to_bits(), parsed.to_bits());
    }

    #[test]
    fn powers_of_two_scale_exactly(a in any_rational(), exponent in -300_i32..300) {
        let factor = Rational::from(power(exponent.unsigned_abs()));
        let expected = if exponent < 0 { a.checked_div(&factor) } else { Some(&a * &factor) };
        prop_assert_eq!(Some(a.mul_pow2(exponent)), expected);
    }
}

#[test]
fn positive_rational_enforces_sign_and_divides_infallibly() {
    use std::num::NonZeroU64;

    use crate::PositiveRational;
    use crate::rational::Error;

    assert_eq!(
        PositiveRational::new(Rational::ZERO),
        Err(Error::NonPositive)
    );
    assert_eq!(
        PositiveRational::new(Rational::from(-5)),
        Err(Error::NonPositive)
    );
    assert_eq!(PositiveRational::from_u64(0), Err(Error::NonPositive));

    let three_halves = PositiveRational::new(ratio(3, 2)).unwrap();
    let two = PositiveRational::from_nonzero_u64(NonZeroU64::new(2).unwrap());
    assert_eq!(PositiveRational::from_u64(2), Ok(two.clone()));
    assert_eq!(three_halves.to_string(), "3/2");
    assert_eq!(three_halves.as_rational(), &ratio(3, 2));
    assert_eq!(
        PositiveRational::try_from(ratio(3, 2)),
        Ok(three_halves.clone())
    );
    assert!(three_halves < two);

    assert_eq!(&three_halves * three_halves.recip(), PositiveRational::ONE);
    assert_eq!(ratio(-9, 4) / &three_halves, ratio(-3, 2));
    assert_eq!(&ratio(-9, 4) / three_halves.clone(), ratio(-3, 2));
    assert_eq!(&ratio(-9, 4) / &three_halves, ratio(-3, 2));
    assert_eq!(ratio(-9, 4) / three_halves.clone(), ratio(-3, 2));
    assert_eq!(
        &three_halves + &two,
        PositiveRational::new(ratio(7, 2)).unwrap()
    );
    assert_eq!(
        &three_halves / &two,
        PositiveRational::new(ratio(3, 4)).unwrap()
    );
    assert_eq!(
        three_halves.mul_pow2(-2),
        PositiveRational::new(ratio(3, 8)).unwrap()
    );

    let big_num = BigInt::from(1) << 180;
    let big_den = (BigInt::from(1) << 150) + 1;
    let big = PositiveRational::new(Rational::from_bigints(big_num, big_den).unwrap()).unwrap();
    assert_eq!(&big * big.recip(), PositiveRational::ONE);
    assert_eq!(big.clone().into_rational() / &big, Rational::ONE);
    assert_eq!(ratio(2, 3) * &three_halves, Rational::ONE);
    assert_eq!(&three_halves * ratio(2, 3), Rational::ONE);
    assert_eq!(three_halves.gcd_rational(&Rational::ZERO), three_halves);
    assert_eq!(
        three_halves.gcd_rational(&ratio(-9, 4)),
        PositiveRational::new(ratio(3, 4)).unwrap()
    );
    assert_eq!(PositiveRational::common_divisor(&[Rational::ZERO]), None);
    assert_eq!(
        PositiveRational::common_divisor(&[ratio(3, 2), ratio(-9, 4)]),
        Some(PositiveRational::new(ratio(3, 4)).unwrap())
    );
    let nz = std::num::NonZeroU64::new(7).unwrap();
    assert_eq!(
        PositiveRational::from(nz),
        PositiveRational::from_nonzero_u64(nz)
    );
}

#[test]
fn conversion_lattice_round_trips_wide_vast_and_value() {
    use crate::value::Value;
    use crate::vast::Vast;
    use crate::wide::Wide;

    for wide in [
        Wide::MIN,
        Wide::from_i64(-42),
        Wide::ZERO,
        Wide::ONE,
        Wide::MAX,
    ] {
        let rat = Rational::from(wide);
        assert_eq!(Wide::try_from(&rat), Ok(wide));
        assert_eq!(Wide::from_bigint(&wide.to_bigint()), Some(wide));
        let vast = Vast::from(wide);
        assert_eq!(Vast::from_bigint(&vast.to_bigint()), Some(vast.clone()));
        assert_eq!(Rational::from(vast), rat);
    }
    let val = Value::new(Wide::MAX, Wide::MAX.checked_sub(&Wide::ONE).unwrap()).unwrap();
    let rat = Rational::from(val);
    assert_eq!(Value::try_from(&rat), Ok(val));
    assert_eq!(Wide::try_from(&rat), Err(Error::NotInteger));

    let too_big_int = Rational::from(BigInt::from(1) << 400);
    assert_eq!(Wide::try_from(&too_big_int), Err(Error::OutOfRange));
    assert_eq!(Value::try_from(&too_big_int), Err(Error::OutOfRange));
}

#[test]
fn rational_gcd_and_common_divisor_cover_small_and_big() {
    assert_eq!(Rational::ZERO.gcd(&Rational::ZERO), Rational::ZERO);
    assert_eq!(Rational::ZERO.gcd(&ratio(-3, 4)), ratio(3, 4));
    assert_eq!(ratio(-3, 4).gcd(&Rational::ZERO), ratio(3, 4));
    assert_eq!(ratio(6, 5).gcd(&ratio(-9, 10)), ratio(3, 10));
    assert_eq!(
        Rational::common_divisor(&[ratio(6, 5), Rational::ZERO, ratio(-9, 10)]),
        ratio(3, 10)
    );
    assert_eq!(Rational::common_divisor(std::iter::empty()), Rational::ZERO);

    let big_a = Rational::from((BigInt::from(1) << 140) * 6);
    let big_b = Rational::from((BigInt::from(1) << 140) * -9);
    assert_eq!(
        big_a.gcd(&big_b),
        Rational::from((BigInt::from(1) << 140) * 3)
    );
    let big_den_a = Rational::from_bigints(BigInt::from(1), (BigInt::from(1) << 100) * 2).unwrap();
    let big_den_b = Rational::from_bigints(BigInt::from(3), (BigInt::from(1) << 100) * 3).unwrap();
    let expected = Rational::from_bigints(BigInt::from(1), (BigInt::from(1) << 100) * 2).unwrap();
    assert_eq!(big_den_a.gcd(&big_den_b), expected);
}

proptest! {
    #[test]
    fn rational_gcd_divides_both_operands_integrally(a in any_rational(), b in any_rational()) {
        let g = a.gcd(&b);
        prop_assert!(!g.is_negative());
        if a.is_zero() && b.is_zero() {
            prop_assert!(g.is_zero());
        } else {
            prop_assert!(g.is_positive());
            let qa = a.checked_div(&g).unwrap();
            let qb = b.checked_div(&g).unwrap();
            prop_assert!(qa.is_integer() && qb.is_integer());
            prop_assert_eq!(
                num_integer::Integer::gcd(&*qa.numerator(), &*qb.numerator()),
                BigInt::from(1)
            );
        }
    }
}

#[test]
fn lcm_denominators_covers_empty_integers_and_wide_values() {
    use crate::value::Value;
    use crate::wide::Wide;

    assert_eq!(lcm_denominators(std::iter::empty()), BigInt::from(1));
    assert_eq!(
        lcm_denominators(&[Value::ZERO, Value::from_i64(-7), Value::ONE]),
        BigInt::from(1)
    );

    let vals = [
        Value::new(Wide::from_i64(1), Wide::from_i64(4)).unwrap(),
        Value::new(Wide::from_i64(-5), Wide::from_i64(6)).unwrap(),
        Value::from_i64(3),
        Value::new(Wide::from_i64(7), Wide::from_i64(10)).unwrap(),
    ];
    assert_eq!(lcm_denominators(&vals), BigInt::from(60));

    let big_d1 = (Wide::ONE.shl(140).unwrap())
        .checked_mul(&Wide::from_i64(3))
        .unwrap();
    let big_d2 = (Wide::ONE.shl(140).unwrap())
        .checked_mul(&Wide::from_i64(5))
        .unwrap();
    let big_vals = [
        Value::new(Wide::ONE, big_d1).unwrap(),
        Value::new(Wide::from_i64(2), big_d2).unwrap(),
    ];
    let expected = (BigInt::from(1) << 140) * 15;
    assert_eq!(lcm_denominators(&big_vals), expected);
}

#[test]
fn from_convergent_exact_recovers_exact_and_large_rationals() {
    use std::num::{NonZeroU32, NonZeroU64};

    let nz64 = |n| NonZeroU64::new(n).unwrap();
    let nz32 = |n| NonZeroU32::new(n).unwrap();

    let target = ratio(-2, 7);
    assert_eq!(
        Rational::from_convergent_exact(&target, nz64(10), &Rational::ZERO, nz32(16)),
        Some(target)
    );
    assert_eq!(
        Rational::from_convergent_exact(&Rational::ZERO, nz64(10), &Rational::ZERO, nz32(1)),
        Some(Rational::ZERO)
    );
    assert_eq!(
        Rational::from_convergent_exact(&ratio(1, 1000), nz64(10), &ratio(1, 100), nz32(8)),
        Some(Rational::ZERO)
    );
    assert_eq!(
        Rational::from_convergent_exact(&ratio(1, 3), nz64(10), &ratio(-1, 100), nz32(8)),
        None
    );
    let pi_approx = ratio(355, 113);
    assert_eq!(
        Rational::from_convergent_exact(&pi_approx, nz64(10), &ratio(1, 100), nz32(16)),
        Some(ratio(22, 7))
    );
    assert_eq!(
        Rational::from_convergent_exact(&pi_approx, nz64(10), &ratio(1, 1000), nz32(16)),
        None
    );
    assert_eq!(
        Rational::from_convergent_exact(&pi_approx, nz64(10), &ratio(1, 100), nz32(1)),
        None
    );
    // Arbitrary-precision (> 384-bit) numerator and denominator near 1.
    let big_den = power(512);
    let near_one = Rational::from_bigints(&big_den - 1, big_den).unwrap();
    assert_eq!(
        Rational::from_convergent_exact(&near_one, nz64(10), &ratio(1, 100), nz32(8)),
        Some(Rational::ONE)
    );
    // Matches Value::from_convergent_exact on a negative rational within tolerance.
    let neg_pi = -&pi_approx;
    assert_eq!(
        Rational::from_convergent_exact(&neg_pi, nz64(10), &ratio(1, 100), nz32(16)),
        Some(ratio(-22, 7))
    );
}
