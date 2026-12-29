//! Greatest common divisor of multi-limb magnitudes.
//!
//! Each round runs Euclid's algorithm on the leading 62 bits of both operands, keeping only the
//! steps that every value with those leading bits would take, and applies them to the full operands
//! as one linear combination. When the leading bits decide nothing, one full division makes
//! progress instead. Operands of at most two limbs finish in double-word arithmetic.
//!
//! # References
//!
//! - D. H. Lehmer (1938), "Euclid's algorithm for large numbers", *The American Mathematical
//!   Monthly* 45(4):227-233.
//! - D. E. Knuth (1997), *The Art of Computer Programming*, volume 2, section 4.5.2, Algorithm L.

use std::cmp::Ordering;

use super::limb;
use crate::integer::{gcd_u128, word};

/// Coefficients of a run of Euclidean steps: the new operands are the rows applied to the old pair.
pub(crate) type Cofactors = [[i64; 2]; 2];

/// Computes the greatest common divisor, using both operands as scratch space.
///
/// The slices must have equal lengths and at least one high zero limb each; otherwise the result
/// may be `None`.
pub(crate) fn gcd<'a>(first: &'a mut [u64], second: &'a mut [u64]) -> Option<&'a [u64]> {
    reduce(first, second, cofactors)
}

/// Computes the greatest common divisor with a caller-supplied source of [`Cofactors`].
///
/// `cofactors` receives operands in descending order and the significant limb count of the first,
/// which is at least three. Its rows must be steps of Euclid's algorithm on exactly these operands,
/// with entries of magnitude at most `2^62`. The slices are as in [`gcd`].
pub(crate) fn reduce<'a>(
    mut first: &'a mut [u64],
    mut second: &'a mut [u64],
    cofactors: impl Fn(&[u64], &[u64], usize) -> Option<Cofactors>,
) -> Option<&'a [u64]> {
    loop {
        if limb::compare(first, second) == Ordering::Less {
            std::mem::swap(&mut first, &mut second);
        }
        let used = limb::significant(first);
        if used <= 2 {
            let common = gcd_u128(double_word(first), double_word(second));
            for (slot, value) in first
                .iter_mut()
                .zip([word::low(common), word::high(common)])
            {
                *slot = value;
            }
            return Some(first);
        }
        if limb::significant(second) == 0 {
            return Some(first);
        }
        match cofactors(first, second, used) {
            Some(rows) => combine(first, second, used, &rows),
            None => limb::divide(first, second, &mut [])?,
        }
    }
}

/// Low two limbs as one double word.
fn double_word(limbs: &[u64]) -> u128 {
    match *limbs {
        [low, high, ..] => word::join(low, high),
        [low] => word::join(low, 0),
        [] => 0,
    }
}

/// Runs Euclid's algorithm on the leading bits of `first >= second`, or returns `None` when they
/// determine no step.
fn cofactors(first: &[u64], second: &[u64], used: usize) -> Option<Cofactors> {
    let shift = first.get(..used)?.last()?.leading_zeros();
    euclid(
        leading_bits(first, used, shift)?,
        leading_bits(second, used, shift)?,
        1,
    )
}

/// Runs the steps of Euclid's algorithm shared by every pair in `[x, x + spread]` and
/// `[y, y + spread]`, or returns `None` when there are none.
///
/// Requires `x >= y >= 0` and `x * spread <= 2^62`.
pub(crate) fn euclid(mut x: i64, mut y: i64, spread: i64) -> Option<Cofactors> {
    let mut upper = [1, 0];
    let mut lower = [0, 1];
    // The entries of a row differ in sign, so a quotient takes its extremes where one operand is at
    // the top of its range and the other at the bottom. Entries grow no larger than the initial
    // `x`, so every quantity below stays in range.
    loop {
        let divisors = lower.map(|entry| y + spread * entry);
        if divisors[0] == 0 || divisors[1] == 0 {
            break;
        }
        let quotient = (x + spread * upper[0]) / divisors[0];
        if quotient != (x + spread * upper[1]) / divisors[1] {
            break;
        }
        let next = [
            upper[0] - quotient * lower[0],
            upper[1] - quotient * lower[1],
        ];
        (upper, lower) = (lower, next);
        (x, y) = (y, x - quotient * y);
    }
    (upper[1] != 0).then_some([upper, lower])
}

/// Bits of the top two limbs below `used`, shifted left by `shift` and cut to the leading 62.
fn leading_bits(limbs: &[u64], used: usize, shift: u32) -> Option<i64> {
    let [.., low, high] = *limbs.get(..used)? else {
        return None;
    };
    i64::try_from(word::high(word::join(low, high) << shift) >> 2).ok()
}

/// Replaces the low `used` limbs of the operands by the two combinations in `rows`, both of which
/// must be non-negative and fit in that length.
///
/// Entries of `rows` have magnitude at most `2^62`.
pub(crate) fn combine(first: &mut [u64], second: &mut [u64], used: usize, rows: &Cofactors) {
    let [upper, lower] = rows.map(|row| row.map(i128::from));
    let mut upper_carry = 0;
    let mut lower_carry = 0;
    for (x, y) in first.iter_mut().zip(second.iter_mut()).take(used) {
        let (a, b) = (i128::from(*x), i128::from(*y));
        // Each product has magnitude at most `2^126 - 2^62` and each carry less than `2^63`, so the
        // totals fit even when both products have the same sign.
        let upper_total = upper[0] * a + upper[1] * b + upper_carry;
        let lower_total = lower[0] * a + lower[1] * b + lower_carry;
        *x = word::low(word::to_bits(upper_total));
        *y = word::low(word::to_bits(lower_total));
        upper_carry = upper_total >> 64;
        lower_carry = lower_total >> 64;
    }
}
