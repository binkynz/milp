//! Greatest common divisor of arbitrary-precision integers.
//!
//! Reducing fractions dominates exact arithmetic on large values. Operands that fit in a double
//! word use [`gcd_u128`]; powers of two, common as denominators of converted floats, need only a
//! count of trailing zeros. Everything else runs the crate's one multi-limb Euclidean loop, with
//! cofactors from the `lehmer` submodule that retire about twice as many bits per pass as the
//! single-word kernel for fixed-width integers. The cost is quadratic in the operand length.

use num_bigint::{BigInt, BigUint};

use crate::integer::gcd_u128;
use crate::wide::gcd::reduce;

/// Non-negative greatest common divisor, with `gcd(0, 0) == 0`.
pub(crate) fn gcd(first: &BigInt, second: &BigInt) -> BigInt {
    let (large, small) = if first.magnitude() < second.magnitude() {
        (second.magnitude(), first.magnitude())
    } else {
        (first.magnitude(), second.magnitude())
    };
    if *small == BigUint::ZERO {
        return BigInt::from(large.clone());
    }
    if small.bits() <= 128 {
        let mut digits = small.iter_u64_digits();
        let low = digits.next().unwrap_or(0);
        let high = digits.next().unwrap_or(0);
        return BigInt::from(gcd_double_word(
            large,
            crate::integer::word::join(low, high),
        ));
    }
    let zeros = |value: &BigUint| value.trailing_zeros().unwrap_or(0);
    if is_power_of_two(large) || is_power_of_two(small) {
        return BigInt::from(1) << zeros(large).min(zeros(small));
    }
    let mut large_limbs = large.to_u64_digits();
    let mut small_limbs = small.to_u64_digits();
    // The loop needs equal lengths and one spare high limb.
    let length = large_limbs.len() + 1;
    large_limbs.resize(length, 0);
    small_limbs.resize(length, 0);
    reduce(&mut large_limbs, &mut small_limbs, cofactors).map_or_else(
        || BigInt::from(num_integer::Integer::gcd(large, small)),
        |common| BigInt::from(from_limbs(common)),
    )
}

/// Non-negative least common multiple, with `lcm(0, _) == 0`.
pub(crate) fn lcm(first: &BigInt, second: &BigInt) -> BigInt {
    if *first == BigInt::ZERO || *second == BigInt::ZERO {
        return BigInt::ZERO;
    }
    if first.magnitude() == second.magnitude() {
        return BigInt::from(first.magnitude().clone());
    }
    let common = gcd(first, second);
    (BigInt::from(first.magnitude().clone()) / &common) * BigInt::from(second.magnitude().clone())
}

/// Greatest common divisor with a nonzero double word, after at most one long division.
fn gcd_double_word(large: &BigUint, small: u128) -> u128 {
    if small == 1 {
        return 1;
    }
    let residue = if large.bits() <= 128 {
        let mut digits = large.iter_u64_digits();
        let low = digits.next().unwrap_or(0);
        let high = digits.next().unwrap_or(0);
        crate::integer::word::join(low, high)
    } else {
        // `large % small < small <= u128::MAX`, so at most two 64-bit limbs exist.
        let rem = large % small;
        let mut digits = rem.iter_u64_digits();
        let low = digits.next().unwrap_or(0);
        let high = digits.next().unwrap_or(0);
        crate::integer::word::join(low, high)
    };
    gcd_u128(residue, small)
}

/// Whether a nonzero value has a single set bit.
fn is_power_of_two(value: &BigUint) -> bool {
    value.trailing_zeros().map(|zeros| zeros + 1) == Some(value.bits())
}

/// The unsigned integer with little-endian `limbs`.
pub(crate) fn from_limbs(limbs: &[u64]) -> BigUint {
    let bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();
    BigUint::from_bytes_le(&bytes)
}

#[cfg(test)]
mod tests;

use crate::integer::word;
use crate::wide::gcd::{Cofactors, euclid};

/// Bits handed to the second run, which leaves room for its wider spread.
const SECOND_BITS: u32 = 60;

/// Largest cofactor magnitude the full-length combination accepts.
const LIMIT: u128 = 1 << 62;

/// Runs Euclid's algorithm on the leading bits of `first >= second`, where `first` has `used >= 3`
/// significant limbs, or returns `None` when they determine no step.
pub(crate) fn cofactors(first: &[u64], second: &[u64], used: usize) -> Option<Cofactors> {
    let shift = first.get(..used)?.last()?.leading_zeros();
    let x = leading_bits(first, used, shift)?;
    let y = leading_bits(second, used, shift)?;
    let head = |value: i128| i64::try_from(value >> 64).ok();
    let rows = euclid(head(x)?, head(y)?, 1)?;
    Some(extend(&rows, x, y).unwrap_or(rows))
}

/// Continues `rows` with the steps that the full window still determines, if any.
fn extend(rows: &Cofactors, x: i128, y: i128) -> Option<Cofactors> {
    // The discarded low bits of each operand are worth less than one window unit, so they move a
    // reduced value by less than the largest cofactor.
    let error = rows
        .iter()
        .flatten()
        .map(|entry| entry.unsigned_abs())
        .max()?;
    let error = i128::from(error);
    let [low_x, low_y] = rows.map(|row| {
        // The products may wrap, but the reduced value is within the window, so the sum is exact.
        let [a, b] = row.map(i128::from);
        a.wrapping_mul(x).wrapping_add(b.wrapping_mul(y)) - error
    });
    if low_y < 0 {
        return None;
    }
    let length = i128::BITS - low_x.leading_zeros();
    let scale = length.saturating_sub(SECOND_BITS);
    // With the error interval no wider than one scaled unit, each scaled value is within two units
    // above its truncation.
    if 1 << scale < 2 * error {
        return None;
    }
    let scaled = |value: i128| i64::try_from(value >> scale).ok();
    let next = euclid(scaled(low_x)?, scaled(low_y)?, 2)?;
    compose(&next, rows)
}

/// The matrix product `next * rows`, or `None` when an entry exceeds [`LIMIT`].
fn compose(next: &Cofactors, rows: &Cofactors) -> Option<Cofactors> {
    let [upper, lower] = rows.map(|row| row.map(i128::from));
    let row = |factors: [i64; 2]| {
        let [p, q] = factors.map(i128::from);
        let entry = |above: i128, below: i128| {
            let total = p * above + q * below;
            (total.unsigned_abs() <= LIMIT)
                .then(|| i64::try_from(total).ok())
                .flatten()
        };
        Some([entry(upper[0], lower[0])?, entry(upper[1], lower[1])?])
    };
    Some([row(next[0])?, row(next[1])?])
}

/// Bits of the top three limbs below `used`, shifted left by `shift` and cut to the leading 126.
fn leading_bits(limbs: &[u64], used: usize, shift: u32) -> Option<i128> {
    let [.., low, middle, high] = *limbs.get(..used)? else {
        return None;
    };
    let below = word::high(u128::from(low) << shift);
    let window = (word::join(middle, high) << shift) | u128::from(below);
    i128::try_from(window >> 2).ok()
}
