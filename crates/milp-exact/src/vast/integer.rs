//! [`Integer`] for [`Vast`].

use std::cmp::Ordering;

use super::{Vast, limb};
use crate::integer::{Integer, Mersenne61};
use crate::wide;

/// Limbs in a full product.
const DOUBLE: usize = limb::LIMBS * 2;

impl Integer for Vast {
    fn from_i64(value: i64) -> Self {
        Self::from_i64(value)
    }

    fn to_i128(&self) -> Option<i128> {
        Self::to_i128(self)
    }

    fn is_negative(&self) -> bool {
        Self::is_negative(self)
    }

    fn checked_add(&self, other: &Self) -> Option<Self> {
        Self::checked_add(self, other)
    }

    fn checked_sub(&self, other: &Self) -> Option<Self> {
        Self::checked_sub(self, other)
    }

    fn checked_neg(&self) -> Option<Self> {
        Self::checked_neg(self)
    }

    fn checked_mul(&self, other: &Self) -> Option<Self> {
        Self::checked_mul(self, other)
    }

    fn shl(&self, bits: u32) -> Option<Self> {
        Self::shl(self, bits)
    }

    fn shr(&self, bits: u32) -> Self {
        Self::shr(self, bits)
    }

    fn trailing_zeros(&self) -> Option<u32> {
        self.magnitude.trailing_zeros()
    }

    fn bit_length(&self) -> u32 {
        self.magnitude.bit_length()
    }

    fn low_u64(&self) -> u64 {
        let low = self.magnitude.lowest();
        if self.is_negative {
            low.wrapping_neg()
        } else {
            low
        }
    }

    fn mul_low(&self, other: &Self, bits: u32) -> Option<Self> {
        if bits >= Self::BITS {
            return None;
        }
        let negate = self.is_negative != other.is_negative;
        let residue = self.magnitude.mul_low(&other.magnitude, bits, negate)?;
        Some(Self::in_range(residue, false))
    }

    fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        Self::div_rem(self, divisor)
    }

    fn gcd(&self, other: &Self) -> Option<Self> {
        Self::gcd(self, other)
    }

    fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering {
        wide::limb::compare_products::<DOUBLE>(
            self.magnitude.active(),
            factor.magnitude.active(),
            other.magnitude.active(),
            other_factor.magnitude.active(),
        )
    }

    fn mersenne61(&self) -> Mersenne61 {
        let residue = Mersenne61::from_limbs(self.magnitude.active());
        if self.is_negative { -residue } else { residue }
    }
}
