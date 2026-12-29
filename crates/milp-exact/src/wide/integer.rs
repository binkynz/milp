//! [`Integer`] for [`Wide`].

use std::cmp::Ordering;

use super::{DOUBLE, LIMBS, Wide, limb};
use crate::integer::{Integer, Mersenne61, word};

impl Integer for Wide {
    fn from_i64(value: i64) -> Self {
        Self::from_i64(value)
    }

    fn to_i128(&self) -> Option<i128> {
        Self::to_i128(*self)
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
        limb::trailing_zeros(&self.limbs)
    }

    fn bit_length(&self) -> u32 {
        limb::bit_length(&self.magnitude())
    }

    fn low_u64(&self) -> u64 {
        self.limbs[0]
    }

    fn mul_low(&self, other: &Self, bits: u32) -> Option<Self> {
        if bits >= Self::BITS {
            return None;
        }
        // Low limbs of a product depend only on low limbs, so sign extension needs no care.
        let mut limbs = [0; LIMBS];
        let words = usize::try_from(bits.div_ceil(word::BITS)).ok()?;
        limb::multiply(limbs.get_mut(..words)?, &self.limbs, &other.limbs);
        limb::mask_low(&mut limbs, bits);
        Some(Self { limbs })
    }

    fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        Self::div_rem(self, divisor)
    }

    fn gcd(&self, other: &Self) -> Option<Self> {
        Self::gcd(self, other)
    }

    fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering {
        limb::compare_products::<DOUBLE>(
            &self.magnitude(),
            &factor.magnitude(),
            &other.magnitude(),
            &other_factor.magnitude(),
        )
    }

    fn mersenne61(&self) -> Mersenne61 {
        let residue = Mersenne61::from_limbs(&self.magnitude());
        if self.is_negative() {
            -residue
        } else {
            residue
        }
    }
}
