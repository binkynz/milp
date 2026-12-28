//! Tests of the multi-limb greatest common divisor against an independent implementation.

use num_bigint::{BigInt, BigUint};
use num_integer::Integer as _;
use proptest::prelude::*;

use super::{from_limbs, gcd, lehmer, reduce};

/// Magnitudes of up to about 1,900 bits, with runs of set and clear bits that stress carries.
fn any_magnitude() -> impl Strategy<Value = BigInt> {
    let digit = prop_oneof![4 => any::<u32>(), 1 => Just(0), 1 => Just(u32::MAX)];
    prop::collection::vec(digit, 0..60).prop_map(|digits| BigInt::from(BigUint::new(digits)))
}

#[test]
fn zeros_units_and_signs() {
    let large = BigInt::from(3) << 500_u32;
    assert_eq!(gcd(&BigInt::ZERO, &BigInt::ZERO), BigInt::ZERO);
    assert_eq!(gcd(&BigInt::ZERO, &-&large), large);
    assert_eq!(gcd(&large, &BigInt::ZERO), large);
    assert_eq!(gcd(&-&large, &-&large), large);
    assert_eq!(gcd(&large, &BigInt::from(-6)), BigInt::from(6));
    let power = BigInt::from(1) << 300_u32;
    assert_eq!(gcd(&large, &power), power);
}

/// Consecutive Fibonacci numbers make every quotient one, the longest possible run of steps.
#[test]
fn consecutive_fibonacci_numbers_are_coprime() {
    let (mut previous, mut current) = (BigInt::from(1), BigInt::from(1));
    for _ in 0..4_000 {
        let next = &previous + &current;
        (previous, current) = (current, next);
    }
    assert_eq!(gcd(&previous, &current), BigInt::from(1));
    let factor = (BigInt::from(1) << 700_u32) - 1;
    assert_eq!(gcd(&(&previous * &factor), &(&current * &factor)), factor);
}

/// A stalled second run or a refused operand would only cost speed, so check for them directly.
#[test]
fn a_pass_retires_more_than_a_single_word_of_steps() {
    let mut large = (BigInt::from(3).pow(700)).magnitude().to_u64_digits();
    let mut small = (BigInt::from(7).pow(390)).magnitude().to_u64_digits();
    let used = large.len();
    large.push(0);
    small.resize(used + 1, 0);
    let rows = lehmer::cofactors(&large, &small, used).unwrap();
    let widest = rows.iter().flatten().map(|entry| entry.unsigned_abs());
    assert!(widest.max() > Some(1 << 50));
    assert_eq!(
        reduce(&mut large, &mut small, lehmer::cofactors).map(from_limbs),
        Some(BigUint::from(1_u32))
    );
}

#[test]
fn near_equal_and_unbalanced_operands_agree() {
    let base = (BigInt::from(1) << 1_000_u32) - 1;
    for offset in [1_u32, 2, 30, 1 << 20] {
        let near = &base - offset;
        assert_eq!(gcd(&base, &near), base.gcd(&near));
        let long = &base * &base * &base + offset;
        assert_eq!(gcd(&long, &near), long.gcd(&near));
    }
}

proptest! {
    #[test]
    fn matches_the_reference(a in any_magnitude(), b in any_magnitude(), c in any_magnitude()) {
        prop_assert_eq!(gcd(&a, &b), a.gcd(&b));
        let (left, right) = (&a * &c, &b * &c);
        prop_assert_eq!(gcd(&left, &right), left.gcd(&right));
    }

    /// Operands built from chosen quotients reach the large quotients random pairs rarely have.
    #[test]
    fn chosen_quotient_sequences_recover_the_divisor(
        quotients in prop::collection::vec(
            prop_oneof![1_u64..4, any::<u64>().prop_map(|value| value.max(1))],
            1..80,
        ),
        common in any_magnitude(),
    ) {
        let common: BigInt = common + 1;
        let (mut large, mut small) = (common.clone(), BigInt::ZERO);
        for quotient in quotients {
            let next = &large * quotient + &small;
            (small, large) = (large, next);
        }
        prop_assert_eq!(gcd(&large, &small), common.clone());
        prop_assert_eq!(gcd(&small, &large), common);
    }
}
