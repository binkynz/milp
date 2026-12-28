//! Unit and property tests for [`Wide`] and the shared limb kernels.

#![expect(
    clippy::disallowed_methods,
    reason = "bit-exact IEEE-754 test assertions"
)]

use std::collections::BTreeSet;

use proptest::prelude::*;

use super::{Wide, limb};
use crate::integer::Integer;

fn wide(value: i128) -> Wide {
    Wide::from_i128(value)
}

/// Values of every length and sign, including the ends of the range.
fn any_wide() -> impl Strategy<Value = Wide> {
    prop_oneof![
        8 => (any::<[u64; 6]>(), 0_u32..384)
            .prop_map(|(limbs, bits)| Wide { limbs }.shr(bits)),
        1 => prop_oneof![
            Just(Wide::MIN),
            Just(Wide::MAX),
            Just(Wide::ZERO),
            Just(Wide::ONE),
            Just(wide(-1)),
        ],
    ]
}

/// Values that multiply pairwise without overflow.
fn half_wide() -> impl Strategy<Value = Wide> {
    any_wide().prop_map(|value| value.shr(193))
}

#[test]
fn conversions_accept_exactly_their_range() {
    for value in [i128::MIN, -1, 0, 1, i128::MAX] {
        assert_eq!(wide(value).to_i128(), Some(value));
    }
    for value in [i64::MIN, -1, 0, 1, i64::MAX] {
        assert_eq!(Wide::from_i64(value).to_i64(), Some(value));
    }
    assert_eq!(wide(i128::from(i64::MAX) + 1).to_i64(), None);
    assert_eq!(wide(i128::from(i64::MIN) - 1).to_i64(), None);
    assert_eq!(
        wide(i128::MAX).checked_add(&Wide::ONE).unwrap().to_i128(),
        None
    );
    assert_eq!(
        wide(i128::MIN).checked_sub(&Wide::ONE).unwrap().to_i128(),
        None
    );
}

#[test]
fn arithmetic_refuses_results_just_past_the_range() {
    let minus_one = wide(-1);
    assert_eq!(Wide::MAX.checked_add(&Wide::ONE), None);
    assert_eq!(Wide::MIN.checked_sub(&Wide::ONE), None);
    assert_eq!(Wide::MIN.checked_neg(), None);
    assert_eq!(Wide::MIN.checked_abs(), None);
    assert_eq!(Wide::MIN.checked_mul(&minus_one), None);
    assert_eq!(Wide::MIN.div_rem(&minus_one), None);
    assert_eq!(Wide::ZERO.checked_sub(&Wide::MIN), None);
    assert_eq!(Wide::MIN.checked_add(&Wide::MAX), Some(minus_one));
    assert_eq!(minus_one.checked_sub(&Wide::MAX), Some(Wide::MIN));
    assert_eq!(Wide::MIN.checked_mul(&Wide::ONE), Some(Wide::MIN));
}

#[test]
fn a_product_may_land_exactly_on_the_minimum() {
    let factor = Wide::ONE.shl(200).unwrap();
    let other = wide(-1).shl(183).unwrap();
    assert_eq!(factor.checked_mul(&other), Some(Wide::MIN));
    assert_eq!(factor.checked_mul(&other.checked_neg().unwrap()), None);
    assert_eq!(factor.checked_mul(&factor), None);
}

#[test]
fn shifts_stop_at_the_sign_bit_and_round_down() {
    assert_eq!(Wide::ONE.shl(383), None);
    assert_eq!(wide(-1).shl(383), Some(Wide::MIN));
    assert_eq!(wide(-1).shl(384), None);
    assert_eq!(Wide::ZERO.shl(u32::MAX), Some(Wide::ZERO));
    assert_eq!(Wide::ONE.shl(u32::MAX), None);
    assert_eq!(wide(-5).shr(1), wide(-3));
    assert_eq!(wide(5).shr(1), wide(2));
    assert_eq!(Wide::MIN.shr(383), wide(-1));
    assert_eq!(wide(-1).shr(u32::MAX), wide(-1));
    assert_eq!(Wide::MAX.shr(384), Wide::ZERO);
}

#[test]
fn division_truncates_and_the_remainder_follows_the_numerator() {
    for (a, b) in [(7, 2), (-7, 2), (7, -2), (-7, -2), (1, 9), (0, 3)] {
        assert_eq!(wide(a).div_rem(&wide(b)), Some((wide(a / b), wide(a % b))));
    }
    assert_eq!(Wide::ONE.div_rem(&Wide::ZERO), None);
    assert_eq!(Wide::MIN.div_rem(&Wide::MIN), Some((Wide::ONE, Wide::ZERO)));
    assert_eq!(Wide::MAX.div_rem(&Wide::MIN), Some((Wide::ZERO, Wide::MAX)));
}

#[test]
fn long_division_corrects_an_overestimated_digit() {
    // The two-limb digit estimate is one too large here, which forces the add-back step.
    let mut numerator = [0, 0, 1 << 63, (1 << 63) - 1, 0];
    let mut divisor = [u64::MAX, 0, 1 << 63];
    let original = (numerator, divisor);
    let mut quotient = [0; 2];
    limb::divide(&mut numerator, &mut divisor, &mut quotient).unwrap();
    assert_eq!(divisor, original.1);
    assert!(limb::compare(&numerator, &divisor).is_lt());
    let mut rebuilt = [0; 5];
    limb::multiply(&mut rebuilt, &quotient, &divisor);
    assert!(!limb::add_assign(&mut rebuilt, &numerator));
    assert_eq!(rebuilt, original.0);
}

#[test]
fn gcds_cover_zero_and_the_minimum() {
    assert_eq!(Wide::ZERO.gcd(&Wide::ZERO), Some(Wide::ZERO));
    assert_eq!(Wide::ZERO.gcd(&wide(-6)), Some(wide(6)));
    assert_eq!(wide(-12).gcd(&wide(18)), Some(wide(6)));
    assert_eq!(Wide::MIN.gcd(&Wide::MIN), None);
    assert_eq!(Wide::MIN.gcd(&Wide::ZERO), None);
    assert_eq!(Wide::MIN.gcd(&wide(12)), Some(wide(4)));
}

#[test]
fn consecutive_fibonacci_numbers_are_coprime() {
    // Every quotient is one, the longest run of Euclidean steps for this width.
    let (mut a, mut b) = (Wide::ONE, Wide::ONE);
    while let Some(next) = a.checked_add(&b) {
        (a, b) = (b, next);
    }
    assert!(b.bit_length() > 380);
    assert_eq!(a.gcd(&b), Some(Wide::ONE));
}

#[test]
fn display_matches_known_decimals() {
    assert_eq!(Wide::ZERO.to_string(), "0");
    assert_eq!(
        Wide::ONE.shl(128).unwrap().to_string(),
        "340282366920938463463374607431768211456"
    );
    // An all-zero chunk in the middle keeps its padding.
    let ten_to_38 = 10_i128.pow(38);
    assert_eq!(wide(-ten_to_38).to_string(), (-ten_to_38).to_string());
    assert_eq!(format!("{:>+5}", wide(42)), "  +42");
}

#[test]
fn floats_round_to_nearest_even() {
    let bits = |value: Wide| value.to_f64().to_bits();
    let two_to_53 = 1_i128 << 53;
    assert_eq!(bits(Wide::ZERO), 0.0_f64.to_bits());
    assert_eq!(bits(wide(-3)), (-3.0_f64).to_bits());
    assert_eq!(
        bits(wide(two_to_53 + 1)),
        9_007_199_254_740_992.0_f64.to_bits()
    );
    assert_eq!(
        bits(wide(two_to_53 + 3)),
        9_007_199_254_740_996.0_f64.to_bits()
    );
    assert_eq!(bits(Wide::MIN), (-(2.0_f64.powi(383))).to_bits());
    assert_eq!(bits(Wide::MAX), 2.0_f64.powi(383).to_bits());
}

#[test]
fn ordering_agrees_across_signs_and_lengths() {
    let ascending = [
        Wide::MIN,
        wide(i128::MIN),
        wide(-1),
        Wide::ZERO,
        Wide::ONE,
        wide(i128::MAX),
        Wide::MAX,
    ];
    let sorted: Vec<Wide> = ascending
        .iter()
        .rev()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(sorted, ascending);
}

proptest! {
    #[test]
    fn subtraction_undoes_addition(a in any_wide(), b in any_wide()) {
        if let Some(sum) = a.checked_add(&b) {
            prop_assert_eq!(sum.checked_sub(&b), Some(a));
        } else {
            prop_assert_eq!(a.is_negative(), b.is_negative());
        }
    }

    #[test]
    fn multiplication_distributes_over_addition(
        a in half_wide(), b in half_wide(), c in half_wide(),
    ) {
        let left = a.checked_mul(&b.shr(1).checked_add(&c.shr(1)).unwrap());
        let right = a
            .checked_mul(&b.shr(1))
            .and_then(|ab| ab.checked_add(&a.checked_mul(&c.shr(1))?));
        prop_assert!(left.is_some());
        prop_assert_eq!(left, right);
        prop_assert_eq!(a.checked_mul(&b), b.checked_mul(&a));
    }

    #[test]
    fn division_rebuilds_the_numerator(a in any_wide(), b in any_wide()) {
        prop_assume!(!(b.is_zero() || (a == Wide::MIN && b == wide(-1))));
        let (quotient, remainder) = a.div_rem(&b).unwrap();
        prop_assert!(remainder.is_zero() || remainder.is_negative() == a.is_negative());
        prop_assert!(limb::compare(&remainder.magnitude(), &b.magnitude()).is_lt());
        let rebuilt = quotient.checked_mul(&b).and_then(|product| product.checked_add(&remainder));
        prop_assert_eq!(rebuilt, Some(a));
    }

    #[test]
    fn a_gcd_divides_both_and_leaves_coprime_cofactors(
        a in half_wide(), b in half_wide(), c in half_wide(),
    ) {
        prop_assume!(!a.is_zero() && !b.is_zero() && !c.is_zero());
        let (first, second) = (a.checked_mul(&c).unwrap(), b.checked_mul(&c).unwrap());
        let common = first.gcd(&second).unwrap();
        prop_assert!(common > Wide::ZERO);
        prop_assert_eq!(common.div_rem(&c).unwrap().1, Wide::ZERO);
        let (left, left_rest) = first.div_rem(&common).unwrap();
        let (right, right_rest) = second.div_rem(&common).unwrap();
        prop_assert!(left_rest.is_zero() && right_rest.is_zero());
        prop_assert_eq!(left.gcd(&right), Some(Wide::ONE));
    }

    #[test]
    fn shifts_match_powers_of_two(a in any_wide(), bits in 0_u32..382) {
        let power = Wide::ONE.shl(bits).unwrap();
        prop_assert_eq!(a.shl(bits), a.checked_mul(&power));
        prop_assert_eq!(Some(a.shr(bits)), crate::integer::checked_floor_div(&a, &power));
    }

    #[test]
    fn order_matches_the_sign_of_the_difference(a in half_wide(), b in half_wide()) {
        let difference = a.checked_sub(&b).unwrap();
        prop_assert_eq!(a.cmp(&b), difference.cmp(&Wide::ZERO));
    }
}

/// Comparison with an independent arbitrary-precision implementation.
#[cfg(feature = "bigint")]
mod oracle {
    use num_bigint::BigInt;
    use num_integer::Integer as _;
    use proptest::prelude::*;

    use super::{Wide, any_wide};
    use crate::integer::Integer as _;

    fn big(value: &Wide) -> BigInt {
        value.to_string().parse().unwrap()
    }

    fn in_range(value: &BigInt) -> bool {
        *value >= big(&Wide::MIN) && *value <= big(&Wide::MAX)
    }

    proptest! {
        #[test]
        fn arithmetic_matches_big_integers(a in any_wide(), b in any_wide(), bits in 0_u32..384) {
            let (x, y) = (big(&a), big(&b));
            for (ours, theirs) in [
                (a.checked_add(&b), &x + &y),
                (a.checked_sub(&b), &x - &y),
                (a.checked_mul(&b), &x * &y),
                (a.gcd(&b), num_integer::Integer::gcd(&x, &y)),
                (a.shl(bits), &x << bits),
            ] {
                prop_assert_eq!(ours.as_ref().map(big), Some(theirs).filter(in_range));
            }
            if let Some((quotient, remainder)) = a.div_rem(&b) {
                prop_assert_eq!((big(&quotient), big(&remainder)), (&x / &y, &x % &y));
            }
            if bits < 383 {
                let low = a.mul_low(&b, bits).unwrap();
                prop_assert_eq!(big(&low), (&x * &y).mod_floor(&(BigInt::from(1) << bits)));
            }
        }
    }
}
