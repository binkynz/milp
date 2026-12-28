//! Tests of the [`Integer`] contract on values no fixed-width type holds.

use std::cmp::Ordering;

use num_bigint::{BigInt, BigUint};
use proptest::prelude::*;

use crate::integer::{Division, Integer, Mersenne61, checked_ceil_div, checked_floor_div};

fn any_integer() -> impl Strategy<Value = BigInt> {
    let digits = prop::collection::vec(any::<u32>(), 0..200);
    (any::<bool>(), digits).prop_map(|(negative, digits)| {
        let value = BigInt::from(BigUint::new(digits));
        if negative { -value } else { value }
    })
}

#[test]
fn zero_has_no_trailing_zeros_and_no_inverse() {
    let zero = <BigInt as Integer>::zero();
    assert_eq!(Integer::trailing_zeros(&zero), None);
    assert_eq!(zero.bit_length(), 0);
    assert_eq!(BigInt::from(5).div_rem(&zero), None);
    assert_eq!(checked_floor_div(&BigInt::from(5), &zero), None);
    assert_eq!(zero.mul_low(&BigInt::from(5), 0), Some(zero.clone()));
}

#[test]
fn a_zero_factor_orders_below_any_product() {
    let (zero, large) = (BigInt::ZERO, BigInt::from(1) << 900_u32);
    let one = BigInt::from(1);
    assert_eq!(large.cmp_products(&zero, &one, &one), Ordering::Less);
    assert_eq!(one.cmp_products(&one, &large, &zero), Ordering::Greater);
    assert_eq!(zero.cmp_products(&one, &zero, &large), Ordering::Equal);
}

proptest! {
    #[test]
    fn division_and_residues_match_the_definitions(a in any_integer(), b in any_integer()) {
        prop_assume!(!Integer::is_zero(&b));
        let (quotient, remainder) = a.div_rem(&b).unwrap();
        prop_assert_eq!(&quotient * &b + &remainder, a.clone());
        let floor = checked_floor_div(&a, &b).unwrap();
        let ceil = checked_ceil_div(&a, &b).unwrap();
        prop_assert_eq!(&ceil - &floor, BigInt::from(i32::from(!Integer::is_zero(&remainder))));
        prop_assert_eq!(Division::exact(&(&a * &b), &b), Some(a.clone()));
        prop_assert_eq!(
            a.checked_mul(&b).unwrap().mersenne61(),
            a.mersenne61() * b.mersenne61()
        );
        let prime = BigInt::from(Mersenne61::MODULUS);
        prop_assert!(Integer::is_zero(&((&a - BigInt::from(a.mersenne61().value())) % prime)));
    }

    #[test]
    fn low_products_and_shifts_agree(a in any_integer(), b in any_integer(), bits in 0_u32..900) {
        let modulus = Integer::shl(&BigInt::from(1), bits).unwrap();
        let low = a.mul_low(&b, bits).unwrap();
        prop_assert!(!Integer::is_negative(&low) && low < modulus);
        prop_assert!(Integer::is_zero(&((&a * &b - &low) % &modulus)));
        prop_assert_eq!(Integer::shr(&a, bits), checked_floor_div(&a, &modulus).unwrap());
    }

    #[test]
    fn product_order_matches_the_products(
        [a, b, c, d] in [any_integer(), any_integer(), any_integer(), any_integer()],
    ) {
        let magnitudes = ((&a * &b).magnitude().clone(), (&c * &d).magnitude().clone());
        prop_assert_eq!(a.cmp_products(&b, &c, &d), magnitudes.0.cmp(&magnitudes.1));
        prop_assert_eq!(a.cmp_products(&b, &b, &a), Ordering::Equal);
    }
}
