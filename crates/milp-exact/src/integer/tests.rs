//! Unit and property tests for the canonical integer helpers.

use proptest::prelude::*;

use super::{
    Division, Divisor, Fraction, Integer, Mersenne61, checked_ceil_div, checked_floor_div, gcd_u64,
    gcd_u128, lcm_u64, lcm_u128, word,
};
use crate::vast::Vast;
use crate::wide::Wide;

fn fraction(numerator: i128, denominator: i128) -> Fraction<i128> {
    Fraction::new(numerator, denominator).unwrap()
}

/// Exercises one implementation against `i128` on operands whose results all fit.
fn matches_i128<I: Integer>(a: i64, b: i64, bits: u32) -> Result<(), TestCaseError> {
    let (x, y) = (I::from_i64(a), I::from_i64(b));
    let (wide_a, wide_b) = (i128::from(a), i128::from(b));
    let product = wide_a * wide_b;
    prop_assert_eq!(x.to_i128(), Some(wide_a));
    prop_assert_eq!(x.is_negative(), a < 0);
    prop_assert_eq!(x.is_zero(), a == 0);
    prop_assert_eq!(x.cmp(&y), a.cmp(&b));
    prop_assert_eq!(x.to_string(), a.to_string());
    prop_assert_eq!(x.trailing_zeros(), (a != 0).then(|| a.trailing_zeros()));
    prop_assert_eq!(x.bit_length(), 64 - a.unsigned_abs().leading_zeros());
    prop_assert_eq!(x.low_u64(), word::low(word::to_bits(wide_a)));
    prop_assert_eq!(x.shr(bits).to_i128(), Some(wide_a >> bits));
    prop_assert_eq!(
        x.mul_low(&y, bits).and_then(|low| low.to_i128()),
        Some(product.rem_euclid(1 << bits))
    );
    prop_assert_eq!(
        x.cmp_products(&y, &y, &I::one()),
        product.unsigned_abs().cmp(&wide_b.unsigned_abs())
    );
    let prime = i128::from(Mersenne61::MODULUS);
    prop_assert_eq!(i128::from(x.mersenne61().value()), wide_a.rem_euclid(prime));
    // `i64::MIN / -1` fits only the wider types.
    if b != 0 && (a, b) != (i64::MIN, -1) {
        let floor = checked_floor_div(&x, &y).and_then(|floor| floor.to_i128());
        let ceil = checked_ceil_div(&x, &y).and_then(|ceil| ceil.to_i128());
        let (floor, ceil) = (floor.unwrap(), ceil.unwrap());
        // Measured against a positive divisor, `floor * b <= a <= ceil * b`.
        let sign = wide_b.signum();
        prop_assert!((wide_a - floor * wide_b) * sign >= 0);
        prop_assert!((ceil * wide_b - wide_a) * sign >= 0);
        prop_assert_eq!(ceil - floor, i128::from(wide_a % wide_b != 0));
    }
    Ok(())
}

#[test]
fn floor_and_ceil_division_round_outwards_for_every_sign_pair() {
    for (numerator, divisor, floor, ceil) in [
        (7_i64, 2_i64, 3, 4),
        (-7, 2, -4, -3),
        (7, -2, -4, -3),
        (-7, -2, 3, 4),
        (6, 3, 2, 2),
        (-6, 3, -2, -2),
        (0, -5, 0, 0),
        (1, 9, 0, 1),
        (-1, 9, -1, 0),
    ] {
        assert_eq!(checked_floor_div(&numerator, &divisor), Some(floor));
        assert_eq!(checked_ceil_div(&numerator, &divisor), Some(ceil));
        let (wide, by) = (Wide::from_i64(numerator), Wide::from_i64(divisor));
        assert_eq!(checked_floor_div(&wide, &by), Some(Wide::from_i64(floor)));
        assert_eq!(checked_ceil_div(&wide, &by), Some(Wide::from_i64(ceil)));
    }
}

#[test]
fn rounding_division_refuses_zero_divisors_and_overflow() {
    assert_eq!(checked_floor_div(&1_i64, &0), None);
    assert_eq!(checked_ceil_div(&1_i128, &0), None);
    assert_eq!(checked_floor_div(&i64::MIN, &-1), None);
    assert_eq!(checked_ceil_div(&i128::MIN, &-1), None);
    assert_eq!(checked_floor_div(&i64::MIN, &1), Some(i64::MIN));
    assert_eq!(checked_floor_div(&Wide::MIN, &Wide::from_i64(-1)), None);
}

#[test]
fn gcds_handle_zero_and_values_wider_than_a_word() {
    assert_eq!(gcd_u64(0, 0), 0);
    assert_eq!(gcd_u64(0, 9), 9);
    assert_eq!(gcd_u64(9, 0), 9);
    assert_eq!(gcd_u64(48, 180), 12);
    assert_eq!(gcd_u64(u64::MAX, u64::MAX), u64::MAX);
    assert_eq!(gcd_u128(3 << 100, 6), 6);
    assert_eq!(gcd_u128(3 << 100, 5 << 90), 1 << 90);
    assert_eq!(gcd_u128(0, 3 << 100), 3 << 100);
}

#[test]
fn lcms_handle_zero_and_overflow() {
    assert_eq!(lcm_u64(4, 6), Some(12));
    assert_eq!(lcm_u64(0, 6), Some(0));
    assert_eq!(lcm_u64(6, 0), Some(0));
    assert_eq!(lcm_u64(u64::MAX, u64::MAX), Some(u64::MAX));
    assert_eq!(lcm_u64(1 << 63, 3), None);
    assert_eq!(lcm_u128(0, 0), Some(0));
    assert_eq!(lcm_u128(1 << 127, 2), Some(1 << 127));
    assert_eq!(lcm_u128(1 << 127, 3), None);
}

#[test]
fn mersenne_residues_stay_reduced_at_the_edges() {
    let most = Mersenne61::new(Mersenne61::MODULUS - 1);
    assert_eq!(Mersenne61::new(Mersenne61::MODULUS), Mersenne61::ZERO);
    assert_eq!(Mersenne61::new(u64::MAX).value(), 7);
    assert_eq!(most * most, Mersenne61::ONE);
    assert_eq!(most + Mersenne61::ONE, Mersenne61::ZERO);
    assert_eq!(-Mersenne61::ZERO, Mersenne61::ZERO);
    assert_eq!(Mersenne61::ZERO - Mersenne61::ONE, most);
    assert_eq!(Mersenne61::from_limbs(&[]), Mersenne61::ZERO);
    assert_eq!(Mersenne61::from_limbs(&[0, 1]).value(), 8);
}

#[test]
fn exact_division_handles_signs_powers_of_two_and_refusals() {
    for (numerator, divisor, expected) in [
        (21_i64, 7_i64, Some(3)),
        (-21, 7, Some(-3)),
        (21, -7, Some(-3)),
        (-96, -32, Some(3)),
        (96, 12, Some(8)),
        (0, 5, Some(0)),
        (22, 7, None),
        (6, 4, None),
        (3, 9, None),
        (6, 0, None),
        (0, 0, None),
        (i64::MIN, 1, Some(i64::MIN)),
        (i64::MIN, -1, None),
        (i64::MIN, i64::MIN, Some(1)),
        (i64::MIN, 3, None),
        (i64::MAX, i64::MAX, Some(1)),
    ] {
        assert_eq!(
            Division::exact(&numerator, &divisor),
            expected,
            "{numerator} / {divisor}"
        );
    }
}

#[test]
fn a_divisor_prepared_for_short_quotients_still_divides_long_ones() {
    let divisor = Vast::from_i64(1_000_003).shl(5).unwrap();
    let quotient = Vast::from_i64(-999_983)
        .shl(700)
        .and_then(|value| value.checked_add(&Vast::ONE))
        .unwrap();
    let product = quotient.checked_mul(&divisor).unwrap();
    for quotient_bits in [0, 62, 63, 1_000, u32::MAX] {
        let prepared = Divisor::new(&divisor, quotient_bits).unwrap();
        assert_eq!(prepared.exact(&product), Some(quotient.clone()));
        let off = product.checked_add(&divisor.shr(1)).unwrap();
        assert_eq!(prepared.exact(&off), None);
    }
}

#[test]
fn a_fraction_is_reduced_with_a_positive_denominator() {
    let half = fraction(-6, -12);
    assert_eq!((half.numerator(), half.denominator()), (&1, &2));
    let negative = fraction(6, -4);
    assert_eq!((negative.numerator(), negative.denominator()), (&-3, &2));
    let zero = fraction(0, -5);
    assert_eq!((zero.numerator(), zero.denominator()), (&0, &1));
    assert_eq!(Fraction::new(1_i64, 0), None);
    assert_eq!(Fraction::new(0_i64, 0), None);
}

#[test]
fn fractions_at_the_edge_of_the_range_reduce_or_refuse() {
    let one = Fraction::from_integer(1_i64);
    assert_eq!(Fraction::new(i64::MIN, i64::MIN), Some(one));
    assert_eq!(Fraction::new(1, i64::MIN), None);
    assert_eq!(Fraction::new(i64::MIN, -1), None);
    let reduced = Fraction::new(2, i64::MIN).unwrap();
    assert_eq!(reduced.numerator(), &-1);
    assert_eq!(reduced.denominator(), &(1 << 62));
    let most = Fraction::from_integer(i64::MAX);
    assert_eq!(most.checked_add(&one), None);
    assert_eq!(Fraction::from_integer(i64::MIN).checked_neg(), None);
}

#[test]
fn fraction_order_is_exact_where_cross_products_overflow_the_type() {
    let below = Fraction::new(i64::MAX - 1, i64::MAX).unwrap();
    let above = Fraction::new(i64::MAX, i64::MAX - 1).unwrap();
    assert!(below < above);
    assert!(above.checked_neg() < below.checked_neg());
    let negative = below.checked_neg().unwrap();
    assert!(negative < below);
}

#[test]
fn fractions_print_without_a_unit_denominator() {
    assert_eq!(fraction(-6, 4).to_string(), "-3/2");
    assert_eq!(fraction(8, 4).to_string(), "2");
}

#[test]
fn fraction_rounding_and_division_cover_signs() {
    assert_eq!(fraction(-7, 2).floor(), Some(-4));
    assert_eq!(fraction(-7, 2).ceil(), Some(-3));
    assert_eq!(fraction(4, 2).floor(), Some(2));
    assert_eq!(
        fraction(1, 2).checked_div(&fraction(-3, 4)),
        Some(fraction(-2, 3))
    );
    assert_eq!(fraction(1, 2).checked_div(&fraction(0, 1)), None);
    assert_eq!(fraction(-1, 2).checked_abs(), Some(fraction(1, 2)));
}

proptest! {
    #[test]
    fn every_width_matches_i128(a in any::<i64>(), b in any::<i64>(), bits in 0_u32..63) {
        matches_i128::<i64>(a, b, bits)?;
        matches_i128::<i128>(a, b, bits)?;
        matches_i128::<Wide>(a, b, bits)?;
        matches_i128::<Vast>(a, b, bits)?;
        #[cfg(feature = "bigint")]
        matches_i128::<num_bigint::BigInt>(a, b, bits)?;
    }

    #[test]
    fn a_gcd_divides_both_and_leaves_coprime_cofactors(a in any::<u128>(), b in 1_u128..) {
        let common = gcd_u128(a, b);
        prop_assert_eq!(a % common, 0);
        prop_assert_eq!(b % common, 0);
        prop_assert_eq!(gcd_u128(a / common, b / common), 1);
    }

    #[test]
    fn double_word_products_match_smaller_pieces(a in any::<u128>(), b in any::<u64>()) {
        let (high, low) = word::mul_wide(a, u128::from(b));
        let bottom = u128::from(word::low(a)) * u128::from(b);
        let top = u128::from(word::high(a)) * u128::from(b) + (bottom >> 64);
        prop_assert_eq!(low, (top << 64) | u128::from(word::low(bottom)));
        prop_assert_eq!(high, top >> 64);
    }

    #[test]
    fn mersenne_arithmetic_matches_division(a in any::<u64>(), b in any::<u64>()) {
        let prime = u128::from(Mersenne61::MODULUS);
        let (x, y) = (Mersenne61::new(a), Mersenne61::new(b));
        let (a, b) = (u128::from(a), u128::from(b));
        prop_assert_eq!(u128::from((x * y).value()), a * b % prime);
        prop_assert_eq!(u128::from((x + y).value()), (a + b) % prime);
        prop_assert_eq!((x - y) + y, x);
    }

    #[test]
    fn exact_division_inverts_multiplication(q in any::<i128>(), d in any::<i128>()) {
        prop_assume!(d != 0);
        let (wide, divisor) = (Wide::from_i128(q), Wide::from_i128(d));
        let product = wide.checked_mul(&divisor).unwrap();
        prop_assert_eq!(Division::exact(&product, &divisor), Some(wide));
        if d.unsigned_abs() > 1 {
            let off = product.checked_add(&Wide::ONE).unwrap();
            prop_assert_eq!(Division::exact(&off, &divisor), None);
        }
    }

    #[test]
    fn fraction_arithmetic_matches_cross_multiplication(
        a in any::<i32>(), b in 1_i32.., c in any::<i32>(), d in 1_i32..,
    ) {
        let (a, b, c, d) = (i128::from(a), i128::from(b), i128::from(c), i128::from(d));
        let (first, second) = (fraction(a, b), fraction(c, d));
        prop_assert_eq!(first.checked_add(&second), Fraction::new(a * d + c * b, b * d));
        prop_assert_eq!(first.checked_sub(&second), Fraction::new(a * d - c * b, b * d));
        prop_assert_eq!(first.checked_mul(&second), Fraction::new(a * c, b * d));
        prop_assert_eq!(first.checked_div(&second), Fraction::new(a * d, b * c));
        prop_assert_eq!(first.cmp(&second), (a * d).cmp(&(c * b)));
        prop_assert_eq!(first.floor(), Some(a.div_euclid(b)));
    }
}
