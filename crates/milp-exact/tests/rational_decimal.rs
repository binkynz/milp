//! Arbitrary-size rationals and decimals checked against an independent rational type.

#![cfg(feature = "bigint")]
#![expect(
    clippy::disallowed_methods,
    reason = "bit-exact IEEE-754 test assertions"
)]

use std::hash::{DefaultHasher, Hash, Hasher};

use milp_exact::decimal::{Decimal, Error as DecimalError};
use milp_exact::rational::{Error, Rational};
use num_bigint::BigInt;
use num_rational::BigRational;
use proptest::prelude::*;

/// Integers in three regimes: well inside `i128`, astride its limits, and far past them.
fn part() -> impl Strategy<Value = BigInt> {
    let edge = (any::<bool>(), 120_u32..136, -2_i64..=2).prop_map(|(negative, power, offset)| {
        let magnitude = (BigInt::from(1) << power) + offset;
        if negative { -magnitude } else { magnitude }
    });
    prop_oneof![
        2 => (-20_i64..=20).prop_map(BigInt::from),
        2 => any::<i64>().prop_map(BigInt::from),
        2 => any::<i128>().prop_map(BigInt::from),
        2 => edge,
        2 => [any::<i128>(), any::<i128>(), any::<i128>()]
            .prop_map(|factors| factors.into_iter().map(BigInt::from).product()),
    ]
}

/// A numerator and a nonzero denominator of either sign, not necessarily in lowest terms.
fn unreduced() -> impl Strategy<Value = (BigInt, BigInt)> {
    (part(), part()).prop_map(|(numerator, denominator)| {
        if denominator == BigInt::ZERO {
            (numerator, BigInt::from(1))
        } else {
            (numerator, denominator)
        }
    })
}

fn fraction() -> impl Strategy<Value = BigRational> {
    unreduced().prop_map(|(numerator, denominator)| BigRational::new(numerator, denominator))
}

fn build(exact: &BigRational) -> Result<Rational, Error> {
    Rational::from_bigints(exact.numer().clone(), exact.denom().clone())
}

fn exact(value: &Rational) -> BigRational {
    BigRational::new(
        value.numerator().into_owned(),
        value.denominator().into_owned(),
    )
}

/// Checks the value, its lowest terms, and that it is stored inline exactly when it fits.
fn check(value: &Rational, expected: &BigRational) -> Result<(), TestCaseError> {
    prop_assert_eq!(&*value.numerator(), expected.numer());
    prop_assert_eq!(&*value.denominator(), expected.denom());
    let inline = i128::try_from(expected.numer())
        .ok()
        .zip(i128::try_from(expected.denom()).ok());
    prop_assert_eq!(value.to_i128_parts(), inline);
    Ok(())
}

/// Hashes with fixed keys, so the result is the same in every run.
fn hash(value: &impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

#[test]
fn sums_move_between_the_inline_and_boxed_forms() {
    let largest = Rational::from(i128::MAX);
    let above = &largest + &Rational::ONE;
    assert_eq!(above.to_i128_parts(), None);
    assert_eq!(above.to_string(), i128::MIN.unsigned_abs().to_string());
    let back = &above - &Rational::ONE;
    assert_eq!(back.to_i128_parts(), Some((i128::MAX, 1)));
    assert_eq!((hash(&back), &back), (hash(&largest), &largest));
    // The numerator range is asymmetric, so negation leaves it at one end only.
    let least = Rational::from(i128::MIN);
    assert_eq!(-&least, above);
    assert_eq!(-&above, least);
    let inverse = least.checked_recip().unwrap();
    assert_eq!(inverse.to_i128_parts(), None);
    assert_eq!(inverse.checked_recip(), Some(least));
}

#[test]
fn zero_divisors_and_malformed_text_are_refused() {
    assert_eq!(Rational::new(1, 0), Err(Error::ZeroDenominator));
    assert_eq!(
        Rational::from_bigints(BigInt::from(1), BigInt::ZERO),
        Err(Error::ZeroDenominator)
    );
    assert_eq!(Rational::ONE.checked_div(&Rational::ZERO), None);
    assert_eq!(&Rational::ONE / &Rational::ZERO, Err(Error::DivisionByZero));
    assert_eq!(Rational::ZERO.checked_recip(), None);
    assert_eq!("1/0".parse::<Rational>(), Err(Error::ZeroDenominator));
    for text in [
        "", "/", "1/", "/2", "1/2/3", "1.5", "1e3", " 1", "--1", "1_000", "x",
    ] {
        assert_eq!(
            text.parse::<Rational>(),
            Err(Error::InvalidLiteral),
            "{text}"
        );
    }
}

proptest! {
    #[test]
    fn rational_construction_and_text_match((numerator, denominator) in unreduced()) {
        let expected = BigRational::new(numerator.clone(), denominator.clone());
        let parsed = format!("{numerator}/{denominator}").parse::<Rational>().unwrap();
        check(&parsed, &expected)?;
        if let (Ok(n), Ok(d)) = (i128::try_from(&numerator), i128::try_from(&denominator)) {
            check(&Rational::new(n, d).unwrap(), &expected)?;
        }
        let built = Rational::from_bigints(numerator, denominator).unwrap();
        check(&built, &expected)?;
        prop_assert_eq!(built.to_string(), expected.to_string());
        prop_assert_eq!(built.to_string().parse::<Rational>(), Ok(built));
    }

    #[test]
    fn rational_arithmetic_matches(a in fraction(), b in fraction()) {
        let (x, y) = (build(&a).unwrap(), build(&b).unwrap());
        check(&(&x + &y), &(&a + &b))?;
        check(&(&x - &y), &(&a - &b))?;
        check(&(&x * &y), &(&a * &b))?;
        check(&-&x, &-&a)?;
        if let Some(quotient) = x.checked_div(&y) {
            check(&quotient, &(&a / &b))?;
            prop_assert_eq!(&x / &y, Ok(quotient));
            check(&y.checked_recip().unwrap(), &b.recip())?;
        } else {
            prop_assert_eq!(b.numer(), &BigInt::ZERO);
            prop_assert_eq!(y.checked_recip(), None);
        }
    }

    #[test]
    fn rational_rounding_matches(a in fraction(), halves in any::<i128>()) {
        let half = BigRational::new(BigInt::from(halves), BigInt::from(2));
        for expected in [a, half] {
            let value = build(&expected).unwrap();
            prop_assert_eq!(value.floor(), expected.floor().to_integer());
            prop_assert_eq!(value.ceil(), expected.ceil().to_integer());
            prop_assert_eq!(value.round(), expected.round().to_integer());
        }
    }

    #[test]
    fn rational_order_and_hash_match(a in fraction(), b in fraction(), offset in -1_i64..=1) {
        let (x, y) = (build(&a).unwrap(), build(&b).unwrap());
        let close = BigRational::new(a.numer() + offset, a.denom().clone());
        for other in [&b, &close] {
            let built = build(other).unwrap();
            prop_assert_eq!(x.cmp(&built), a.cmp(other));
            prop_assert_eq!(x == built, a == *other);
        }
        // The same value reached through another regime is indistinguishable.
        let back = &(&x + &y) - &y;
        prop_assert_eq!(hash(&back), hash(&x));
        prop_assert_eq!(back, x);
    }
}

/// Checks the conversion from `value` against an independent decoder, and the way back.
fn float_is_exact(value: f64) -> bool {
    let Ok(converted) = Rational::from_f64_exact(value) else {
        return false;
    };
    // The sign of zero is the one thing a rational does not keep.
    let restored = if converted.is_zero() {
        0.0_f64.copysign(value)
    } else {
        converted.to_f64()
    };
    BigRational::from_float(value) == Some(exact(&converted))
        && restored.to_bits() == value.to_bits()
}

#[test]
fn every_power_of_two_and_its_neighbours_convert_exactly() {
    for exponent in -1074_i32..=1023 {
        // Subnormal powers are a single fraction bit; normal ones have an empty fraction.
        let bits = match u64::try_from(exponent + 1023) {
            Ok(field) if field > 0 => field << 52,
            _ => 1 << (exponent + 1074),
        };
        let power = BigInt::from(1) << exponent.unsigned_abs();
        let expected = if exponent < 0 {
            BigRational::new(BigInt::from(1), power)
        } else {
            BigRational::from(power)
        };
        let converted = Rational::from_f64_exact(f64::from_bits(bits)).unwrap();
        assert_eq!(exact(&converted), expected, "2^{exponent}");
        for bits in [bits - 1, bits, bits + 1] {
            let value = f64::from_bits(bits);
            assert!(float_is_exact(value) && float_is_exact(-value), "{value:e}");
        }
    }
    for value in [
        0.0,
        -0.0,
        f64::MAX,
        f64::MIN,
        f64::MIN_POSITIVE,
        f64::EPSILON,
        0.1,
    ] {
        assert!(float_is_exact(value), "{value:e}");
    }
}

#[test]
fn infinities_and_nan_are_refused() {
    for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, -f64::NAN] {
        assert_eq!(Rational::from_f64_exact(value), Err(Error::NotFinite));
    }
}

proptest! {
    #[test]
    fn floats_convert_exactly_or_are_refused(
        negative in any::<bool>(),
        field in 0_u64..2048,
        fraction in 0_u64..1 << 52,
    ) {
        // Subnormals and nonfinite floats are single exponent fields, so force them every time.
        for field in [field, 0, 2047] {
            let magnitude = f64::from_bits((field << 52) | fraction);
            let value = if negative { -magnitude } else { magnitude };
            if field == 2047 {
                prop_assert_eq!(Rational::from_f64_exact(value), Err(Error::NotFinite));
            } else {
                prop_assert!(float_is_exact(value), "{:e}", value);
            }
        }
    }
}

fn any_decimal() -> impl Strategy<Value = Decimal> {
    (part(), -60_i32..=60).prop_filter_map("scale out of range", |(mantissa, scale)| {
        Decimal::new(mantissa, scale).ok()
    })
}

/// `mantissa * 10^-scale`, computed without [`Decimal`].
fn scaled(mantissa: &BigInt, scale: i32) -> BigRational {
    let power = BigInt::from(10).pow(scale.unsigned_abs());
    if scale > 0 {
        BigRational::new(mantissa.clone(), power)
    } else {
        BigRational::from(mantissa * power)
    }
}

/// The scale of `mantissa * 10^-scale` once trailing zeros are dropped, or zero for zero.
fn normal_scale(mantissa: &BigInt, scale: i32) -> i32 {
    if *mantissa == BigInt::ZERO {
        return 0;
    }
    let text = mantissa.to_string();
    text.bytes()
        .rev()
        .take_while(|&digit| digit == b'0')
        .fold(scale, |scale, _| scale - 1)
}

proptest! {
    #[test]
    fn decimal_literals_parse_exactly(
        sign in prop::sample::select(vec!["", "+", "-"]),
        (whole, fraction) in prop_oneof![
            ("[0-9]{1,50}", "[0-9]{0,50}"),
            ("[0-9]{0,50}", "[0-9]{1,50}"),
        ],
        marker in prop::sample::select(vec!["e", "E", "d", "D"]),
        exponent in prop::option::of(-80_i32..=80),
    ) {
        let point = if fraction.is_empty() { "" } else { "." };
        let suffix = exponent.map_or_else(String::new, |exponent| format!("{marker}{exponent}"));
        let literal = format!("{sign}{whole}{point}{fraction}{suffix}");
        let parsed = literal.parse::<Decimal>().unwrap();

        let digits: BigInt = format!("{whole}{fraction}").parse().unwrap();
        let mantissa = if sign == "-" { -digits } else { digits };
        let scale = i32::try_from(fraction.len()).unwrap() - exponent.unwrap_or(0);
        prop_assert_eq!(exact(&parsed.to_rational()), scaled(&mantissa, scale));
        prop_assert_eq!(parsed.scale(), normal_scale(&mantissa, scale));
    }

    #[test]
    fn decimal_text_round_trips(value in any_decimal()) {
        let text = value.to_string();
        prop_assert!(text.bytes().all(|byte| byte.is_ascii_digit() || b"-.".contains(&byte)));
        prop_assert_eq!(text.parse::<Decimal>(), Ok(value.clone()));
        let scientific = format!("{}e{}", value.mantissa(), -value.scale());
        prop_assert_eq!(scientific.parse::<Decimal>(), Ok(value));
    }

    #[test]
    fn decimal_arithmetic_agrees_with_rationals(a in any_decimal(), b in any_decimal()) {
        let (x, y) = (exact(&a.to_rational()), exact(&b.to_rational()));
        prop_assert_eq!(&x, &scaled(a.mantissa(), a.scale()));
        let value = |result: Option<Decimal>| result.map(|result| exact(&result.to_rational()));
        prop_assert_eq!(value(a.checked_add(&b)), Some(&x + &y));
        prop_assert_eq!(value(a.checked_sub(&b)), Some(&x - &y));
        prop_assert_eq!(value(a.checked_mul(&b)), Some(&x * &y));
        prop_assert_eq!(value(Some(-&a)), Some(-&x));
        prop_assert_eq!(a.cmp(&b), x.cmp(&y));
        prop_assert_eq!(a == b, x == y);
        prop_assert_eq!(a.checked_sub(&a), Some(Decimal::ZERO));
    }

    /// Scales near half the limit put products on both sides of it.
    #[test]
    fn decimal_products_are_refused_exactly_past_the_scale_limit(
        factors in [-1000_i64..=1000, -1000_i64..=1000],
        scales in [4_990_i32..=5_010, 4_990_i32..=5_010],
        negative in any::<bool>(),
    ) {
        let [a, b] = factors.map(BigInt::from);
        let [first, second] = scales.map(|scale| if negative { -scale } else { scale });
        let x = Decimal::new(a.clone(), first).unwrap();
        let y = Decimal::new(b.clone(), second).unwrap();
        let mantissa = a * b;
        let scale = normal_scale(&mantissa, first + second);
        let product = x.checked_mul(&y);
        prop_assert_eq!(product.is_some(), scale.abs() <= Decimal::MAX_SCALE);
        if let Some(product) = product {
            prop_assert_eq!(product.scale(), scale);
            // The dropped zeros are the difference between the two scales.
            let dropped = BigInt::from(10).pow((first + second).abs_diff(scale));
            if mantissa == BigInt::ZERO {
                prop_assert!(product.is_zero());
            } else {
                prop_assert_eq!(product.mantissa() * dropped, mantissa);
            }
        }
    }
}

#[test]
fn sums_at_the_scale_limit_are_exact_or_refused() {
    let limit = Decimal::MAX_SCALE;
    let five = |scale| Decimal::new(BigInt::from(5), scale).unwrap();
    // Doubling five carries into the next power of ten, which only the coarse end refuses.
    assert_eq!(five(-limit).checked_add(&five(-limit)), None);
    let carried = five(limit).checked_add(&five(limit)).unwrap();
    assert_eq!(
        (carried.mantissa(), carried.scale()),
        (&BigInt::from(1), limit - 1)
    );
    assert_eq!(five(-limit).checked_sub(&five(-limit)), Some(Decimal::ZERO));

    let spread = five(-limit).checked_add(&five(limit)).unwrap();
    assert_eq!(spread.scale(), limit);
    assert_eq!(spread.checked_sub(&five(limit)), Some(five(-limit)));
    assert!(five(limit) < five(-limit));
    assert!(-five(-limit) < -five(limit));
    assert_eq!(spread.to_string().parse::<Decimal>(), Ok(spread));

    let refused = Err(DecimalError::ScaleOutOfRange);
    let one = BigInt::from(1);
    assert_eq!(Decimal::new(one.clone(), limit + 1), refused);
    assert_eq!(Decimal::new(one, -limit - 1), refused);
    assert_eq!(format!("1e{}", limit + 1).parse::<Decimal>(), refused);
    // Only the normalized scale counts.
    let normalized = Decimal::new(BigInt::from(10), limit + 1).unwrap();
    assert_eq!(normalized.scale(), limit);
}
