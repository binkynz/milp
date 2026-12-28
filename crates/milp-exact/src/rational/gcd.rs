//! Greatest common divisor of arbitrary-precision integers.
//!
//! Reducing fractions dominates exact arithmetic on large values. Operands that fit in a double
//! word use [`gcd_u128`]; powers of two, common as denominators of converted floats, need only a
//! count of trailing zeros. Everything else runs the crate's one multi-limb Euclidean loop, with
//! cofactors from the `lehmer` submodule that retire about twice as many bits per pass as the
//! single-word kernel for fixed-width integers. The cost is quadratic in the operand length.

mod lehmer;

use num_bigint::{BigInt, BigUint};

pub(crate) use self::lehmer::cofactors;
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
    if let Ok(small) = u128::try_from(small) {
        return BigInt::from(gcd_double_word(large, small));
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

/// Greatest common divisor with a nonzero double word, after at most one long division.
fn gcd_double_word(large: &BigUint, small: u128) -> u128 {
    if small == 1 {
        return 1;
    }
    // A remainder is below `small`, so the fallback is never taken.
    let residue = u128::try_from(large)
        .or_else(|_| u128::try_from(large % small))
        .unwrap_or(0);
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
