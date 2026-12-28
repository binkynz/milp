//! [`Integer`] for [`BigInt`], whose range is bounded only by memory.
//!
//! Range checks never fail here, so an operation returns `None` only for a zero divisor. The two
//! bit counts saturate at `u32::MAX`, beyond any value of practical size.

use std::cmp::Ordering;

use num_bigint::BigInt;

use super::{Integer, Mersenne61, sealed};
use crate::rational::gcd::gcd;

impl sealed::Sealed for BigInt {}

impl Integer for BigInt {
    fn from_i64(value: i64) -> Self {
        Self::from(value)
    }

    fn to_i128(&self) -> Option<i128> {
        i128::try_from(self).ok()
    }

    fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }

    fn is_negative(&self) -> bool {
        *self < Self::ZERO
    }

    fn checked_add(&self, other: &Self) -> Option<Self> {
        Some(self + other)
    }

    fn checked_sub(&self, other: &Self) -> Option<Self> {
        Some(self - other)
    }

    fn checked_neg(&self) -> Option<Self> {
        Some(-self)
    }

    fn checked_mul(&self, other: &Self) -> Option<Self> {
        Some(self * other)
    }

    fn shl(&self, bits: u32) -> Option<Self> {
        Some(self << bits)
    }

    fn shr(&self, bits: u32) -> Self {
        // The shift operator rounds negative values down as well.
        self >> bits
    }

    fn trailing_zeros(&self) -> Option<u32> {
        Self::trailing_zeros(self).map(saturating_u32)
    }

    fn bit_length(&self) -> u32 {
        saturating_u32(self.bits())
    }

    fn low_u64(&self) -> u64 {
        let low = self.iter_u64_digits().next().unwrap_or(0);
        if Integer::is_negative(self) {
            low.wrapping_neg()
        } else {
            low
        }
    }

    fn mul_low(&self, other: &Self, bits: u32) -> Option<Self> {
        let mask = (Self::from(1) << bits) - 1;
        // Bitwise operators act on two's complement, so the result is the non-negative residue.
        Some((self * other) & mask)
    }

    fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        (!Integer::is_zero(divisor)).then(|| num_integer::Integer::div_rem(self, divisor))
    }

    fn gcd(&self, other: &Self) -> Option<Self> {
        Some(gcd(self, other))
    }

    fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering {
        let (first, second) = (self.magnitude(), factor.magnitude());
        let (third, fourth) = (other.magnitude(), other_factor.magnitude());
        let left = first.bits() + second.bits();
        let right = third.bits() + fourth.bits();
        // A product of nonzero factors has as many bits as the factors together, or one fewer.
        let nonzero = [first, second, third, fourth]
            .iter()
            .all(|value| value.bits() > 0);
        if nonzero && left.abs_diff(right) > 1 {
            left.cmp(&right)
        } else {
            (first * second).cmp(&(third * fourth))
        }
    }

    fn mersenne61(&self) -> Mersenne61 {
        let residue = Mersenne61::from_limbs(&self.magnitude().to_u64_digits());
        if Integer::is_negative(self) {
            -residue
        } else {
            residue
        }
    }
}

const fn saturating_u32(value: u64) -> u32 {
    let [b0, b1, b2, b3, b4, b5, b6, b7] = value.to_le_bytes();
    if b4 | b5 | b6 | b7 != 0 {
        return u32::MAX;
    }
    u32::from_le_bytes([b0, b1, b2, b3])
}

#[cfg(test)]
mod tests;
