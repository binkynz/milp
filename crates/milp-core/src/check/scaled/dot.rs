//! Allocation-free exact dot products of scaled decimal coefficients with a common-denominator
//! point.

use std::cmp::Ordering;

use num_traits::{ToPrimitive as _, Zero as _};

/// Exact integer coefficient `mantissa * 10^exponent` after a row's common decimal shift.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Coeff {
    Small(i128),
    Big(num_bigint::BigInt),
}

impl Coeff {
    fn is_negative(&self) -> bool {
        match self {
            Coeff::Small(value) => *value < 0,
            Coeff::Big(value) => value.sign() == num_bigint::Sign::Minus,
        }
    }
}

/// One coordinate of a point over its common denominator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Coordinate<'a> {
    /// The coordinate's own integer value, not multiplied by the common denominator.
    Integer(i128),
    /// Sign and little-endian magnitude of the numerator over the common denominator.
    Fraction { negative: bool, limbs: &'a [u64] },
}

/// Exact running sum `integer + (positive - negative) / denominator`.
///
/// Fractional terms accumulate by sign into two magnitudes, so no term allocates or borrows, and
/// integer terms stay apart from the common denominator until a sign needs them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Dot {
    positive: Vec<u64>,
    negative: Vec<u64>,
    integer: i128,
    // Integer terms and partial sums that outgrew `i128`.
    wide: num_bigint::BigInt,
}

impl Dot {
    /// Empties the sum, keeping its buffers.
    pub(super) fn clear(&mut self) {
        self.positive.clear();
        self.negative.clear();
        self.integer = 0;
        self.wide.set_zero();
    }

    /// Adds `coeff * coordinate`.
    pub(super) fn add_term(&mut self, coeff: &Coeff, coordinate: Coordinate<'_>) {
        match coordinate {
            Coordinate::Integer(value) => match coeff {
                Coeff::Small(c) => match c.checked_mul(value) {
                    Some(product) => self.add_small(product),
                    None => {
                        self.wide += num_bigint::BigInt::from(*c) * num_bigint::BigInt::from(value);
                    }
                },
                Coeff::Big(c) => self.wide += c * num_bigint::BigInt::from(value),
            },
            Coordinate::Fraction { negative, limbs } => {
                let side = if negative == coeff.is_negative() {
                    &mut self.positive
                } else {
                    &mut self.negative
                };
                match coeff {
                    Coeff::Small(c) => add_product_u128(side, limbs, c.unsigned_abs()),
                    Coeff::Big(c) => add_product_digits(side, limbs, c.iter_u64_digits()),
                }
            }
        }
    }

    /// Adds the integer `value`.
    pub(super) fn add_integer(&mut self, value: &Coeff) {
        match value {
            Coeff::Small(small) => self.add_small(*small),
            Coeff::Big(big) => self.wide += big,
        }
    }

    /// Subtracts the integer `value`.
    pub(super) fn sub_integer(&mut self, value: &Coeff) {
        match value {
            Coeff::Small(small) => match small.checked_neg() {
                Some(negated) => self.add_small(negated),
                None => self.wide -= num_bigint::BigInt::from(*small),
            },
            Coeff::Big(big) => self.wide -= big,
        }
    }

    /// The sum's exact sign, given the limbs of the positive common denominator. The value of the
    /// sum does not change.
    pub(super) fn sign(&mut self, denominator: &[u64]) -> Ordering {
        if self.wide.is_zero() && self.positive.is_empty() && self.negative.is_empty() {
            return self.integer.cmp(&0);
        }

        let integer = std::mem::take(&mut self.integer);
        let side = if integer < 0 {
            &mut self.negative
        } else {
            &mut self.positive
        };
        add_product_u128(side, denominator, integer.unsigned_abs());

        if !self.wide.is_zero() {
            let wide = std::mem::take(&mut self.wide);
            let side = if wide.sign() == num_bigint::Sign::Minus {
                &mut self.negative
            } else {
                &mut self.positive
            };
            add_product_digits(side, denominator, wide.iter_u64_digits());
        }
        compare_limbs(&self.positive, &self.negative)
    }

    /// The sum's exact numerator over `denominator`.
    pub(super) fn numerator(&self, denominator: &num_bigint::BigInt) -> num_bigint::BigInt {
        let fraction = bigint_from_limbs(&self.positive) - bigint_from_limbs(&self.negative);
        let integer = &self.wide + num_bigint::BigInt::from(self.integer);
        if integer.is_zero() {
            return fraction;
        }

        fraction + integer * denominator
    }

    fn add_small(&mut self, value: i128) {
        match self.integer.checked_add(value) {
            Some(sum) => self.integer = sum,
            None => {
                self.wide += num_bigint::BigInt::from(std::mem::replace(&mut self.integer, value));
            }
        }
    }
}

fn bigint_from_limbs(limbs: &[u64]) -> num_bigint::BigInt {
    let bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();

    num_bigint::BigInt::from_bytes_le(num_bigint::Sign::Plus, &bytes)
}

/// Compares two little-endian magnitudes that may carry leading zero limbs.
fn compare_limbs(a: &[u64], b: &[u64]) -> Ordering {
    let common = a.len().min(b.len());
    let (a_low, a_high) = a.split_at_checked(common).unwrap_or((a, &[]));
    let (b_low, b_high) = b.split_at_checked(common).unwrap_or((b, &[]));

    if a_high.iter().any(|&limb| limb != 0) {
        return Ordering::Greater;
    }
    if b_high.iter().any(|&limb| limb != 0) {
        return Ordering::Less;
    }
    a_low.iter().rev().cmp(b_low.iter().rev())
}

fn add_product_u128(acc: &mut Vec<u64>, limbs: &[u64], factor: u128) {
    let (low, high) = split(factor);

    add_product(acc, 0, limbs, low);
    add_product(acc, 1, limbs, high);
}

fn add_product_digits(acc: &mut Vec<u64>, limbs: &[u64], digits: impl Iterator<Item = u64>) {
    for (offset, digit) in digits.enumerate() {
        add_product(acc, offset, limbs, digit);
    }
}

/// `acc += limbs * factor * 2^(64 * offset)`, growing `acc` so that no carry is lost.
fn add_product(acc: &mut Vec<u64>, offset: usize, limbs: &[u64], factor: u64) {
    if factor == 0 || limbs.is_empty() {
        return;
    }
    let needed = offset + limbs.len() + 1;
    if acc.len() < needed {
        acc.resize(needed, 0);
    }

    let mut carry = 0_u64;
    let mut slots = acc.iter_mut().skip(offset);
    for (&limb, slot) in limbs.iter().zip(slots.by_ref()) {
        // At most `(2^64 - 1)^2 + 2 * (2^64 - 1) = 2^128 - 1`, so the sum cannot overflow.
        let sum = u128::from(limb) * u128::from(factor) + u128::from(*slot) + u128::from(carry);
        (*slot, carry) = split(sum);
    }
    for slot in slots {
        if carry == 0 {
            return;
        }
        let (sum, overflowed) = slot.overflowing_add(carry);
        *slot = sum;
        carry = u64::from(overflowed);
    }
    if carry != 0 {
        acc.push(carry);
    }
}

#[inline]
fn split(value: u128) -> (u64, u64) {
    let low = value & u128::from(u64::MAX);

    (
        low.to_u64().unwrap_or(u64::MAX),
        (value >> 64_u32).to_u64().unwrap_or(u64::MAX),
    )
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use num_traits::Signed as _;
    use proptest::prelude::*;

    use crate::check::scaled::dot;

    fn limbs(value: &num_bigint::BigInt) -> Vec<u64> {
        value.iter_u64_digits().collect()
    }

    fn big(bytes: &[u8]) -> num_bigint::BigInt {
        num_bigint::BigInt::from_signed_bytes_le(bytes)
    }

    fn coeff(value: &num_bigint::BigInt) -> dot::Coeff {
        i128::try_from(value).map_or_else(|_| dot::Coeff::Big(value.clone()), dot::Coeff::Small)
    }

    #[test]
    fn carries_ripple_through_and_past_the_accumulator() {
        let ones = [u64::MAX; 3];
        let mut sum = dot::Dot::default();
        let mut expected = num_bigint::BigInt::ZERO;
        let value = dot::bigint_from_limbs(&ones);
        let one = num_bigint::BigInt::from(1);
        for factor in [
            i128::MAX,
            i128::MIN + 1,
            i128::from(u64::MAX),
            1,
            -1,
            i128::MIN,
        ] {
            for negative in [false, true] {
                for _ in 0..3 {
                    sum.add_term(
                        &dot::Coeff::Small(factor),
                        dot::Coordinate::Fraction {
                            negative,
                            limbs: &ones,
                        },
                    );
                    let signed = if negative { -&value } else { value.clone() };
                    expected += signed * factor;
                }
            }
            assert_eq!(sum.numerator(&one), expected);
        }
    }

    #[test]
    fn integer_overflow_spills_without_losing_either_operand() {
        let mut sum = dot::Dot::default();
        sum.add_integer(&dot::Coeff::Small(i128::MAX));
        sum.add_integer(&dot::Coeff::Small(i128::MAX));
        sum.sub_integer(&dot::Coeff::Small(i128::MIN));
        sum.add_term(
            &dot::Coeff::Small(i128::MAX),
            dot::Coordinate::Integer(i128::MIN),
        );
        let max = num_bigint::BigInt::from(i128::MAX);
        let min = num_bigint::BigInt::from(i128::MIN);
        let expected = &max * 2 - &min + &max * &min;
        assert_eq!(sum.numerator(&num_bigint::BigInt::from(1)), expected);
        assert_eq!(sum.sign(&[1]), Ordering::Less);

        sum.clear();
        assert_eq!(sum, dot::Dot::default());
        assert_eq!(sum.sign(&[1]), Ordering::Equal);
    }

    proptest! {
        #[test]
        fn matches_big_integer_arithmetic(
            den in prop::collection::vec(any::<u8>(), 1..40),
            terms in prop::collection::vec(
                (
                    prop::collection::vec(any::<u8>(), 0..24),
                    prop::collection::vec(any::<u8>(), 0..48),
                    any::<bool>(),
                ),
                0..12,
            ),
            shift in prop::collection::vec(any::<u8>(), 0..24),
        ) {
            let den = big(&den).abs() + 1;
            let den_limbs = limbs(&den);
            let mut sum = dot::Dot::default();
            let mut expected = num_bigint::BigInt::ZERO;
            for (c, x, integral) in &terms {
                let (c, x) = (big(c), big(x));
                match i128::try_from(&x) {
                    Ok(value) if *integral => {
                        sum.add_term(&coeff(&c), dot::Coordinate::Integer(value));
                        expected += &c * &x * &den;
                    }
                    _ => {
                        let magnitude = limbs(&x);
                        sum.add_term(&coeff(&c), dot::Coordinate::Fraction {
                            negative: x.is_negative(),
                            limbs: &magnitude,
                        });
                        expected += &c * &x;
                    }
                }
            }
            prop_assert_eq!(sum.numerator(&den), expected.clone());
            prop_assert_eq!(sum.sign(&den_limbs), expected.cmp(&num_bigint::BigInt::ZERO));

            // Reading the sign folds the integer part in; the value and later signs stay exact.
            let shift = big(&shift);
            sum.sub_integer(&coeff(&shift));
            expected -= &shift * &den;
            prop_assert_eq!(sum.sign(&den_limbs), expected.cmp(&num_bigint::BigInt::ZERO));
            sum.add_integer(&coeff(&shift));
            expected += &shift * &den;
            prop_assert_eq!(sum.numerator(&den), expected.clone());

            // Exact cancellation must read as zero whatever the accumulators hold.
            let magnitude = limbs(&expected);
            sum.add_term(&dot::Coeff::Small(-1), dot::Coordinate::Fraction {
                negative: expected.is_negative(),
                limbs: &magnitude,
            });
            prop_assert_eq!(sum.sign(&den_limbs), Ordering::Equal);
        }
    }
}
