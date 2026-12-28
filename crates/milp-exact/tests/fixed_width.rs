//! Fixed-width integers and fractions checked against arbitrary-precision arithmetic.
//!
//! Results are compared as decimal text, so the reference never depends on the conversions under
//! test. A reference value outside the width must come back as `None`.

#![cfg(feature = "bigint")]

use milp_exact::value::Value;
use milp_exact::vast::Vast;
use milp_exact::wide::Wide;
use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use proptest::prelude::*;

/// Integers of a two's-complement width: every length, sparse and saturated limbs, and the
/// neighbours of each power of two, both ends of the range included.
fn integer(bits: u32) -> impl Strategy<Value = BigInt> {
    let limb = prop_oneof![3 => any::<u32>(), 1 => Just(0), 1 => Just(u32::MAX)];
    let max_limbs = usize::try_from(bits.div_ceil(32)).unwrap_or(0);
    let limbs = prop::collection::vec(limb, 0..=max_limbs);
    let edge =
        (0..bits, -2_i64..=2).prop_map(|(power, offset)| (BigInt::from(1) << power) + offset);
    let magnitude = prop_oneof![
        3 => limbs.prop_map(|limbs| BigInt::from(BigUint::new(limbs))),
        2 => edge,
        1 => any::<u8>().prop_map(BigInt::from),
    ];
    let limit = BigInt::from(1) << (bits - 1);
    (any::<bool>(), magnitude).prop_map(move |(negative, magnitude)| {
        let value = if negative { -magnitude } else { magnitude };
        value.clamp(-&limit, &limit - 1)
    })
}

/// Whether a two's-complement integer of `bits` bits holds `value`.
fn fits(value: &BigInt, bits: u32) -> bool {
    let limit = BigInt::from(1) << (bits - 1);
    (-&limit..limit).contains(value)
}

/// The text a checked operation must produce for the exact result `value`.
fn expected(value: &BigInt, bits: u32) -> Option<String> {
    fits(value, bits).then(|| value.to_string())
}

/// Compares every integer operation of a fixed-width type with its reference.
macro_rules! integer_suite {
    ($suite:ident, $integer:ident) => {
        mod $suite {
            use num_bigint::{BigInt, Sign};
            use num_integer::Integer as _;
            use proptest::prelude::*;

            use super::{expected, integer, $integer};

            const BITS: u32 = $integer::BITS;

            /// Assembles a value one limb at a time, or returns `None` when it does not fit.
            #[expect(
                clippy::redundant_pub_crate,
                reason = "helper is called by sibling macro-generated module"
            )]
            pub(super) fn build(value: &BigInt) -> Option<$integer> {
                let (sign, limbs) = value.to_u64_digits();
                limbs
                    .into_iter()
                    .rev()
                    .try_fold($integer::ZERO, |high, limb| {
                        let high = high.shl(64)?;
                        let low = $integer::from_i128(i128::from(limb));
                        if sign == Sign::Minus {
                            high.checked_sub(&low)
                        } else {
                            high.checked_add(&low)
                        }
                    })
            }

            fn text(value: Option<$integer>) -> Option<String> {
                value.map(|value| value.to_string())
            }

            #[test]
            fn the_ends_of_the_range_are_exact() {
                let limit = BigInt::from(1) << (BITS - 1);
                let least = build(&-&limit).unwrap();
                let top: BigInt = &limit - 1;
                let most = build(&top).unwrap();
                assert_eq!(build(&limit), None);
                assert_eq!(build(&(-&limit - 1)), None);
                assert_eq!(least.to_string(), (-&limit).to_string());
                assert_eq!(most.to_string(), top.to_string());

                let minus_one = $integer::from_i64(-1);
                assert_eq!(least.checked_neg(), None);
                assert_eq!(least.checked_abs(), None);
                assert_eq!(least.checked_sub(&$integer::ONE), None);
                assert_eq!(most.checked_add(&$integer::ONE), None);
                assert_eq!(least.checked_mul(&minus_one), None);
                assert_eq!(least.div_rem(&minus_one), None);
                assert_eq!(least.gcd(&least), None);
                assert_eq!(least.gcd(&$integer::ZERO), None);
                assert_eq!(least.gcd(&most), Some($integer::ONE));
                assert_eq!(minus_one.shl(BITS - 1), Some(least));
            }

            #[test]
            fn shifts_past_the_width_saturate() {
                let minus_one = $integer::from_i64(-1);
                for bits in [BITS, BITS + 1, u32::MAX] {
                    assert_eq!($integer::ZERO.shl(bits), Some($integer::ZERO));
                    assert_eq!($integer::ONE.shl(bits), None);
                    assert_eq!($integer::ONE.shr(bits), $integer::ZERO);
                    assert_eq!(minus_one.shr(bits), minus_one);
                }
            }

            proptest! {
                #[test]
                fn sums_differences_and_products_match(a in integer(BITS), b in integer(BITS)) {
                    let (x, y) = (build(&a).unwrap(), build(&b).unwrap());
                    prop_assert_eq!(text(x.checked_add(&y)), expected(&(&a + &b), BITS));
                    prop_assert_eq!(text(x.checked_sub(&y)), expected(&(&a - &b), BITS));
                    prop_assert_eq!(text(x.checked_mul(&y)), expected(&(&a * &b), BITS));
                }

                /// Factors of half the width put products on both sides of the limit.
                #[test]
                fn half_width_products_match(
                    a in integer(BITS / 2 + 1),
                    b in integer(BITS / 2 + 1),
                ) {
                    let product = build(&a).unwrap().checked_mul(&build(&b).unwrap());
                    prop_assert_eq!(text(product), expected(&(&a * &b), BITS));
                }

                #[test]
                fn signs_and_text_match(a in integer(BITS)) {
                    let x = build(&a).unwrap();
                    prop_assert_eq!(x.to_string(), a.to_string());
                    prop_assert_eq!(text(x.checked_neg()), expected(&-&a, BITS));
                    let magnitude = BigInt::from(a.magnitude().clone());
                    prop_assert_eq!(text(x.checked_abs()), expected(&magnitude, BITS));
                    prop_assert_eq!(x.is_zero(), a == BigInt::ZERO);
                    prop_assert_eq!(x.is_negative(), a < BigInt::ZERO);
                }

                #[test]
                fn quotients_and_remainders_match(a in integer(BITS), b in integer(BITS)) {
                    let divided = build(&a).unwrap().div_rem(&build(&b).unwrap());
                    let divided = divided.map(|(quotient, remainder)| {
                        (quotient.to_string(), remainder.to_string())
                    });
                    let exact = (b != BigInt::ZERO)
                        .then(|| (&a / &b, &a % &b))
                        .and_then(|(quotient, remainder)| {
                            Some((expected(&quotient, BITS)?, expected(&remainder, BITS)?))
                        });
                    prop_assert_eq!(divided, exact);
                }

                #[test]
                fn greatest_common_divisors_match(
                    a in integer(BITS),
                    b in integer(BITS),
                    parts in [integer(BITS / 2), integer(BITS / 2), integer(BITS / 2)],
                ) {
                    let [first, second, shared] = parts;
                    for (a, b) in [(a, b), (first * &shared, second * &shared)] {
                        let common = build(&a).unwrap().gcd(&build(&b).unwrap());
                        prop_assert_eq!(text(common), expected(&a.gcd(&b), BITS));
                    }
                }

                #[test]
                fn shifts_match(a in integer(BITS), bits in 0..BITS + 70) {
                    let x = build(&a).unwrap();
                    prop_assert_eq!(text(x.shl(bits)), expected(&(&a << bits), BITS));
                    let floor = &a >> bits;
                    prop_assert_eq!(x.shr(bits).to_string(), floor.to_string());
                    // Dropping the low bits first leaves room for the shift back.
                    prop_assert_eq!(text(x.shr(bits).shl(bits)), expected(&(floor << bits), BITS));
                }

                #[test]
                fn order_matches(a in integer(BITS), b in integer(BITS), offset in -2_i64..=2) {
                    let x = build(&a).unwrap();
                    for other in [b, &a + offset, -&a] {
                        if let Some(y) = build(&other) {
                            prop_assert_eq!(x.cmp(&y), a.cmp(&other));
                            prop_assert_eq!(x == y, a == other);
                        }
                    }
                }

                #[test]
                fn words_convert_both_ways(
                    word in any::<i64>(),
                    double in any::<i128>(),
                    near in integer(130),
                    any in integer(BITS),
                ) {
                    prop_assert_eq!($integer::from_i64(word).to_string(), word.to_string());
                    prop_assert_eq!($integer::from_i128(double).to_string(), double.to_string());
                    prop_assert_eq!($integer::from_i128(double).to_i128(), Some(double));
                    for value in [near, any] {
                        let narrowed = build(&value).unwrap().to_i128();
                        prop_assert_eq!(narrowed, i128::try_from(&value).ok());
                    }
                }
            }
        }
    };
}

integer_suite!(wide, Wide);
integer_suite!(vast, Vast);

#[test]
fn wide_constants_are_the_ends_of_the_range() {
    let limit = BigInt::from(1) << (Wide::BITS - 1);
    assert_eq!(Wide::MIN.to_string(), (-&limit).to_string());
    let top: BigInt = limit - 1;
    assert_eq!(Wide::MAX.to_string(), top.to_string());
}

proptest! {
    #[test]
    fn wide_narrows_to_a_word_exactly_when_it_fits(
        near in integer(66),
        any in integer(Wide::BITS),
    ) {
        for value in [near, any] {
            let narrowed = wide::build(&value).unwrap().to_i64();
            prop_assert_eq!(narrowed, i64::try_from(&value).ok());
        }
    }

    #[test]
    fn wide_and_vast_convert_exactly_when_the_value_fits(
        narrow in integer(Wide::BITS),
        near in integer(Wide::BITS + 2),
        any in integer(Vast::BITS),
    ) {
        for value in [narrow, near, any] {
            let vast = vast::build(&value).unwrap();
            let narrowed = vast.to_wide();
            prop_assert_eq!(
                narrowed.map(|wide| wide.to_string()),
                expected(&value, Wide::BITS)
            );
            if let Some(wide) = narrowed {
                prop_assert_eq!(Vast::from_wide(&wide), vast);
            }
        }
    }
}

/// Fractions whose reduced parts fit in a [`Wide`], from byte-sized to full-width ones.
fn fraction() -> impl Strategy<Value = BigRational> {
    prop_oneof![Just(8), Just(64), Just(128), Just(192), Just(Wide::BITS)]
        .prop_flat_map(|bits| (integer(bits), integer(bits)))
        .prop_map(|(numerator, denominator)| {
            let largest = (BigInt::from(1) << (Wide::BITS - 1)) - 1;
            let denominator = BigInt::from(denominator.magnitude().clone());
            BigRational::new(numerator, denominator.clamp(BigInt::from(1), largest))
        })
}

fn build_value(exact: &BigRational) -> Option<Value> {
    Value::new(wide::build(exact.numer())?, wide::build(exact.denom())?)
}

/// The text of `exact`, or `None` when a reduced part does not fit in a [`Wide`].
fn expected_value(exact: &BigRational) -> Option<String> {
    let in_range = fits(exact.numer(), Wide::BITS) && fits(exact.denom(), Wide::BITS);
    in_range.then(|| exact.to_string())
}

fn value_text(value: Option<Value>) -> Option<String> {
    value.map(|value| value.to_string())
}

/// Whether `a + b` can be formed over the least common denominator without leaving the range.
fn sum_stays_in_range(a: &BigRational, b: &BigRational) -> bool {
    let common = num_integer::Integer::lcm(a.denom(), b.denom());
    let first = a.numer() * (&common / a.denom());
    let second = b.numer() * (&common / b.denom());
    let total = &first + &second;
    let sum = a + b;
    [&first, &second, &total, sum.denom()]
        .into_iter()
        .all(|part| fits(part, Wide::BITS))
}

proptest! {
    #[test]
    fn value_construction_reduces(
        numerator in integer(Wide::BITS),
        denominator in integer(Wide::BITS),
        parts in [integer(192), integer(192), integer(192)],
    ) {
        let [first, second, shared] = parts;
        for (numerator, denominator) in [
            (numerator, denominator),
            (first * &shared, second * &shared),
        ] {
            let value = Value::new(
                wide::build(&numerator).unwrap(),
                wide::build(&denominator).unwrap(),
            );
            if denominator == BigInt::ZERO {
                prop_assert_eq!(value, None);
                continue;
            }
            let exact = BigRational::new(numerator, denominator);
            prop_assert_eq!(value_text(value), expected_value(&exact));
            if let Some(value) = value {
                prop_assert_eq!(value.numerator().to_string(), exact.numer().to_string());
                prop_assert_eq!(value.denominator().to_string(), exact.denom().to_string());
                prop_assert_eq!(value.is_integer(), exact.is_integer());
            }
        }
    }

    #[test]
    fn value_integers_match(
        value in integer(Wide::BITS),
        word in any::<i64>(),
        double in any::<i128>(),
    ) {
        let integral = Value::from_integer(wide::build(&value).unwrap());
        prop_assert_eq!(integral.to_string(), value.to_string());
        prop_assert!(integral.is_integer());
        prop_assert_eq!(Value::from_i64(word).to_string(), word.to_string());
        prop_assert_eq!(Value::from_i128(double).to_string(), double.to_string());
    }

    #[test]
    fn value_sums_and_differences_match(a in fraction(), b in fraction()) {
        let (x, y) = (build_value(&a).unwrap(), build_value(&b).unwrap());
        let negated = -&b;
        for (result, other) in [(x.checked_add(&y), &b), (x.checked_sub(&y), &negated)] {
            if let Some(result) = result {
                prop_assert_eq!(result.to_string(), (&a + other).to_string());
            } else {
                let avoidable = fits(other.numer(), Wide::BITS) && sum_stays_in_range(&a, other);
                prop_assert!(!avoidable, "refused {} + {}", a, other);
            }
        }
    }

    #[test]
    fn value_products_quotients_and_signs_match(a in fraction(), b in fraction()) {
        let (x, y) = (build_value(&a).unwrap(), build_value(&b).unwrap());
        prop_assert_eq!(value_text(x.checked_mul(&y)), expected_value(&(&a * &b)));
        prop_assert_eq!(value_text(x.checked_neg()), expected_value(&-&a));
        let magnitude = if x.is_negative() { -&a } else { a.clone() };
        prop_assert_eq!(value_text(x.checked_abs()), expected_value(&magnitude));

        let quotient = (!y.is_zero())
            .then(|| b.recip())
            .filter(|inverse| expected_value(inverse).is_some())
            .and_then(|inverse| expected_value(&(&a * inverse)));
        prop_assert_eq!(value_text(x.checked_div(&y)), quotient);
    }

    #[test]
    fn value_rounding_and_order_match(a in fraction(), b in fraction(), offset in -1_i64..=1) {
        let x = build_value(&a).unwrap();
        prop_assert_eq!(x.floor().map(|value| value.to_string()), Some(a.floor().to_string()));
        prop_assert_eq!(x.ceil().map(|value| value.to_string()), Some(a.ceil().to_string()));
        // A neighbour with the same denominator needs a full double-width comparison.
        let close = BigRational::new(a.numer() + offset, a.denom().clone());
        for other in [b, close, -&a] {
            if let Some(y) = build_value(&other) {
                prop_assert_eq!(x.cmp(&y), a.cmp(&other));
                prop_assert_eq!(x == y, a == other);
            }
        }
    }
}
