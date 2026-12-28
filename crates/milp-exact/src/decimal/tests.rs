//! Unit and property tests for [`Decimal`].

use num_bigint::BigInt;
use proptest::prelude::*;

use super::{Decimal, Error};
use crate::rational::Rational;

fn decimal(text: &str) -> Decimal {
    text.parse().unwrap()
}

fn any_decimal() -> impl Strategy<Value = Decimal> {
    let mantissa = prop_oneof![
        (-2_000_i128..2_000).prop_map(BigInt::from),
        any::<i128>().prop_map(BigInt::from),
        any::<(i128, i128)>().prop_map(|(a, b)| BigInt::from(a) * b),
    ];
    (mantissa, -60_i32..60).prop_map(|(mantissa, scale)| Decimal::new(mantissa, scale).unwrap())
}

#[test]
fn literals_normalize_and_print_in_full() {
    for (text, mantissa, scale, printed) in [
        ("1.06", 106, 2, "1.06"),
        ("-.4", -4, 1, "-0.4"),
        ("12.", 12, 0, "12"),
        ("1e3", 1, -3, "1000"),
        ("1.5D+02", 15, -1, "150"),
        ("-2.50E-3", -25, 4, "-0.0025"),
        ("0.000", 0, 0, "0"),
        ("-0e99999999999999999999", 0, 0, "0"),
        ("+0012000.000e-2", 12, -1, "120"),
        ("100.050", 10_005, 2, "100.05"),
    ] {
        let value = decimal(text);
        assert_eq!(value.mantissa(), &BigInt::from(mantissa), "{text}");
        assert_eq!(value.scale(), scale, "{text}");
        assert_eq!(value.to_string(), printed, "{text}");
    }
}

#[test]
fn malformed_literals_are_refused() {
    for text in [
        "", ".", "+", "-.", "1.2.3", "abc", "1e", "1e+", "--1", "+-1", " 1", "1 ", "1e+-2", "1_0",
        "1e1e1", "1e1.5", "e5", "inf", "NaN", "\u{661}",
    ] {
        assert_eq!(
            text.parse::<Decimal>(),
            Err(Error::InvalidLiteral),
            "{text}"
        );
    }
}

#[test]
fn scales_past_the_limit_are_refused() {
    let limit = Decimal::MAX_SCALE;
    assert_eq!(decimal(&format!("1e-{limit}")).scale(), limit);
    assert_eq!(decimal(&format!("1e{limit}")).scale(), -limit);
    // Only the normalized scale counts.
    assert_eq!(decimal(&format!("10e-{}", limit + 1)).scale(), limit);
    for text in [
        format!("1e-{}", limit + 1),
        format!("10e{limit}"),
        "1e99999999999999999999".to_owned(),
        "1e-9223372036854775808".to_owned(),
        "0.1e-9223372036854775808".to_owned(),
    ] {
        assert_eq!(
            text.parse::<Decimal>(),
            Err(Error::ScaleOutOfRange),
            "{text}"
        );
    }
    assert_eq!(
        Decimal::new(BigInt::from(1), i32::MIN),
        Err(Error::ScaleOutOfRange)
    );
    let least = decimal(&format!("1e-{limit}"));
    assert_eq!(least.checked_mul(&least), None);
    assert_eq!(least.checked_mul(&Decimal::ZERO), Some(Decimal::ZERO));
}

#[test]
fn arithmetic_aligns_scales() {
    let sum = decimal("1.25").checked_add(&decimal("-300"));
    assert_eq!(sum, Some(decimal("-298.75")));
    assert_eq!(
        decimal("1.25").checked_add(&decimal("8.75")),
        Some(Decimal::from(10_i64))
    );
    assert_eq!(
        decimal("0.5").checked_mul(&decimal("-0.2")),
        Some(decimal("-0.1"))
    );
    assert_eq!((-decimal("0.5")).abs(), decimal("0.5"));
    assert_eq!(Decimal::from(i64::MIN).to_string(), i64::MIN.to_string());
}

#[test]
fn conversion_to_rational_is_exact() {
    assert_eq!(decimal("0.1").to_rational(), Rational::new(1, 10).unwrap());
    assert_eq!(
        decimal("-12.5").to_rational(),
        Rational::new(-25, 2).unwrap()
    );
    assert_eq!(
        decimal("3e40").to_rational(),
        Rational::from(BigInt::from(3) * BigInt::from(10).pow(40))
    );
    assert_eq!(
        Rational::from(decimal("0.25")),
        Rational::new(1, 4).unwrap()
    );
    assert_eq!(Decimal::from(i128::MAX).to_string(), i128::MAX.to_string());
    assert_eq!(
        Decimal::try_from(&Rational::new(1, 3).unwrap()),
        Err(Error::NonTerminating)
    );
    assert_eq!(
        Decimal::try_from(Rational::new(3, 8).unwrap()),
        Ok(decimal("0.375"))
    );
}

#[test]
fn padding_applies_to_the_whole_number() {
    assert_eq!(format!("{:>7}", decimal("-1.5")), "   -1.5");
    assert_eq!(format!("{:07}", decimal("-1.5")), "-0001.5");
}

proptest! {
    #[test]
    fn text_round_trips(value in any_decimal()) {
        prop_assert_eq!(value.to_string().parse::<Decimal>(), Ok(value));
    }

    #[test]
    fn arithmetic_and_order_match_rationals(a in any_decimal(), b in any_decimal()) {
        let (x, y) = (a.to_rational(), b.to_rational());
        prop_assert_eq!(a.cmp(&b), x.cmp(&y));
        prop_assert_eq!(a.checked_add(&b).unwrap().to_rational(), &x + &y);
        prop_assert_eq!(a.checked_sub(&b).unwrap().to_rational(), &x - &y);
        prop_assert_eq!(a.checked_mul(&b).unwrap().to_rational(), &x * &y);
        prop_assert_eq!((-&a).to_rational(), -&x);
    }

    #[test]
    fn equal_values_have_equal_parts(value in any_decimal(), places in 0_u32..30) {
        let scale = value.scale() + i32::try_from(places).unwrap();
        let widened = value.mantissa() * BigInt::from(10).pow(places);
        prop_assert_eq!(Decimal::new(widened, scale), Ok(value));
    }
}
