//! Unit and property tests for [`Vast`].

use std::collections::BTreeSet;

use proptest::prelude::*;

use super::Vast;
use crate::integer::{Division, Integer, checked_floor_div};
use crate::wide::Wide;

fn vast(value: i128) -> Vast {
    Vast::from_i128(value)
}

fn most_negative() -> Vast {
    vast(-1).shl(Vast::BITS - 1).unwrap()
}

/// Values of up to `limbs` limbs and either sign.
fn any_vast(limbs: usize) -> impl Strategy<Value = Vast> {
    (
        prop::collection::vec(any::<u64>(), 0..=limbs),
        0_u32..64,
        any::<bool>(),
    )
        .prop_map(|(limbs, bits, negative)| {
            let magnitude = limbs.iter().fold(Vast::ZERO, |value, &limb| {
                value
                    .shl(64)
                    .and_then(|value| value.checked_add(&vast(i128::from(limb))))
                    .unwrap()
            });
            let value = magnitude.shr(bits);
            if negative {
                value.checked_neg().unwrap()
            } else {
                value
            }
        })
}

#[test]
fn widening_and_narrowing_meet_at_the_wide_range() {
    for value in [
        Wide::MIN,
        Wide::from_i64(-1),
        Wide::ZERO,
        Wide::ONE,
        Wide::MAX,
    ] {
        assert_eq!(Vast::from_wide(&value).to_wide(), Some(value));
    }
    let past = Vast::from_wide(&Wide::MAX).checked_add(&Vast::ONE).unwrap();
    assert_eq!(past.to_wide(), None);
    let below = Vast::from_wide(&Wide::MIN).checked_sub(&Vast::ONE).unwrap();
    assert_eq!(below.to_wide(), None);
    assert_eq!(past.shl(1_000).unwrap().to_wide(), None);
    assert_eq!(vast(i128::MIN).to_i128(), Some(i128::MIN));
    assert_eq!(past.to_i128(), None);
}

#[test]
fn arithmetic_refuses_results_just_past_the_range() {
    let minimum = most_negative();
    let maximum = minimum
        .checked_add(&Vast::ONE)
        .and_then(|value| value.checked_neg())
        .unwrap();
    assert_eq!(maximum.checked_add(&Vast::ONE), None);
    assert_eq!(minimum.checked_sub(&Vast::ONE), None);
    assert_eq!(minimum.checked_neg(), None);
    assert_eq!(minimum.checked_abs(), None);
    assert_eq!(minimum.checked_mul(&vast(-1)), None);
    assert_eq!(minimum.div_rem(&vast(-1)), None);
    assert_eq!(minimum.gcd(&minimum), None);
    assert_eq!(minimum.checked_add(&minimum), None);
    assert_eq!(maximum.checked_mul(&maximum), None);
    assert_eq!(minimum.checked_add(&maximum), Some(vast(-1)));
    assert_eq!(vast(-1).checked_sub(&maximum), Some(minimum));
}

#[test]
fn shifts_stop_at_the_sign_bit_and_round_down() {
    assert_eq!(Vast::ONE.shl(Vast::BITS - 1), None);
    assert_eq!(vast(-1).shl(Vast::BITS), None);
    assert_eq!(Vast::ZERO.shl(u32::MAX), Some(Vast::ZERO));
    assert_eq!(vast(-5).shr(1), vast(-3));
    assert_eq!(vast(-4).shr(1), vast(-2));
    assert_eq!(vast(5).shr(1), vast(2));
    assert_eq!(vast(-1).shr(u32::MAX), vast(-1));
    assert_eq!(Vast::ONE.shr(u32::MAX), Vast::ZERO);
    assert_eq!(most_negative().shr(Vast::BITS - 1), vast(-1));
    // Rounding down carries through a full limb.
    assert_eq!(vast(-((1 << 65) - 1)).shr(1), vast(-(1 << 64)));
}

#[test]
fn zero_is_never_negative() {
    let zero = vast(-7).checked_add(&vast(7)).unwrap();
    assert_eq!(zero, Vast::ZERO);
    assert!(!zero.is_negative());
    assert_eq!(Vast::ZERO.checked_neg(), Some(Vast::ZERO));
    assert_eq!(vast(-7).checked_mul(&Vast::ZERO), Some(Vast::ZERO));
    assert_eq!(vast(-7).div_rem(&vast(7)), Some((vast(-1), Vast::ZERO)));
}

#[test]
fn division_truncates_and_refuses_zero() {
    for (a, b) in [(7, 2), (-7, 2), (7, -2), (-7, -2), (0, 3)] {
        assert_eq!(vast(a).div_rem(&vast(b)), Some((vast(a / b), vast(a % b))));
    }
    assert_eq!(Vast::ONE.div_rem(&Vast::ZERO), None);
}

#[test]
fn consecutive_fibonacci_numbers_are_coprime() {
    let (mut a, mut b) = (Vast::ONE, Vast::ONE);
    while let Some(next) = a.checked_add(&b) {
        (a, b) = (b, next);
    }
    assert!(b.bit_length() > 3_580);
    assert_eq!(a.gcd(&b), Some(Vast::ONE));
}

#[test]
fn display_and_order_match_smaller_types() {
    let ascending = [
        most_negative(),
        vast(i128::MIN),
        vast(-1),
        Vast::ZERO,
        vast(i128::MAX),
    ];
    let sorted: Vec<Vast> = ascending
        .iter()
        .rev()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    assert_eq!(sorted, ascending);
    assert_eq!(vast(i128::MIN).to_string(), i128::MIN.to_string());
    assert_eq!(Vast::ZERO.to_string(), "0");
}

proptest! {
    #[test]
    fn vast_agrees_with_wide(parts in any::<[i128; 4]>(), bits in 0_u32..400) {
        let join = |high: i128, shift: u32, low: i128| {
            let high = Wide::from_i128(high).shl(shift).unwrap();
            high.checked_add(&Wide::from_i128(low)).unwrap()
        };
        let [x_high, x_low, y_high, y_low] = parts;
        let (x, y) = (join(x_high, 127, x_low), join(y_high, 64, y_low));
        let (p, q) = (Vast::from_wide(&x), Vast::from_wide(&y));
        prop_assert_eq!(p.checked_add(&q).unwrap().to_wide(), x.checked_add(&y));
        prop_assert_eq!(p.checked_sub(&q).unwrap().to_wide(), x.checked_sub(&y));
        prop_assert_eq!(p.checked_mul(&q).unwrap().to_wide(), x.checked_mul(&y));
        prop_assert_eq!(p.gcd(&q).unwrap().to_wide(), x.gcd(&y));
        prop_assert_eq!(p.shr(bits).to_wide(), Some(x.shr(bits)));
        prop_assert_eq!(p.cmp(&q), x.cmp(&y));
        prop_assert_eq!(p.to_string(), x.to_string());
        prop_assert_eq!(p.low_u64(), x.low_u64());
        prop_assert_eq!(p.mersenne61(), x.mersenne61());
    }

    #[test]
    fn division_rebuilds_the_numerator(a in any_vast(55), b in any_vast(30)) {
        prop_assume!(!b.is_zero());
        let (quotient, remainder) = a.div_rem(&b).unwrap();
        prop_assert!(remainder.is_zero() || remainder.is_negative() == a.is_negative());
        prop_assert!(remainder.checked_abs() < b.checked_abs());
        let rebuilt = quotient.checked_mul(&b).and_then(|product| product.checked_add(&remainder));
        prop_assert_eq!(rebuilt, Some(a));
    }

    #[test]
    fn exact_division_inverts_multiplication(a in any_vast(27), b in any_vast(27)) {
        prop_assume!(!b.is_zero());
        let product = a.checked_mul(&b).unwrap();
        prop_assert_eq!(Division::exact(&product, &b), Some(a));
        if b.bit_length() > 1 {
            let off = product.checked_add(&Vast::ONE).unwrap();
            prop_assert_eq!(Division::exact(&off, &b), None);
        }
    }

    #[test]
    fn a_gcd_divides_both_and_leaves_coprime_cofactors(
        a in any_vast(20), b in any_vast(20), c in any_vast(20),
    ) {
        prop_assume!(!a.is_zero() && !b.is_zero() && !c.is_zero());
        let (first, second) = (a.checked_mul(&c).unwrap(), b.checked_mul(&c).unwrap());
        let common = first.gcd(&second).unwrap();
        prop_assert!(Division::exact(&common, &c).is_some());
        let left = Division::exact(&first, &common).unwrap();
        let right = Division::exact(&second, &common).unwrap();
        prop_assert_eq!(left.gcd(&right), Some(Vast::ONE));
    }

    #[test]
    fn shifts_and_low_products_match_powers_of_two(
        a in any_vast(27), b in any_vast(27), bits in 0_u32..1_700,
    ) {
        let power = Vast::ONE.shl(bits).unwrap();
        prop_assert_eq!(a.shl(bits), a.checked_mul(&power));
        prop_assert_eq!(Some(a.shr(bits)), checked_floor_div(&a, &power));
        let product = a.checked_mul(&b).unwrap();
        let multiple = product.shr(bits).checked_mul(&power).unwrap();
        prop_assert_eq!(a.mul_low(&b, bits), product.checked_sub(&multiple));
    }
}
