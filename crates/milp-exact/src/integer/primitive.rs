//! [`Integer`] for the built-in signed words, so one set of generic helpers covers every width.

use std::cmp::Ordering;

use super::{Integer, Mersenne61, gcd_u64, gcd_u128, word};

macro_rules! impl_integer {
    ($int:ident, $gcd:ident) => {
        impl Integer for $int {
            fn from_i64(value: i64) -> Self {
                $int::from(value)
            }

            fn to_i128(&self) -> Option<i128> {
                Some(i128::from(*self))
            }

            fn is_negative(&self) -> bool {
                *self < 0
            }

            fn checked_add(&self, other: &Self) -> Option<Self> {
                $int::checked_add(*self, *other)
            }

            fn checked_sub(&self, other: &Self) -> Option<Self> {
                $int::checked_sub(*self, *other)
            }

            fn checked_neg(&self) -> Option<Self> {
                $int::checked_neg(*self)
            }

            fn checked_mul(&self, other: &Self) -> Option<Self> {
                $int::checked_mul(*self, *other)
            }

            fn shl(&self, bits: u32) -> Option<Self> {
                if *self == 0 {
                    return Some(0);
                }
                let shifted = $int::checked_shl(*self, bits)?;
                (shifted >> bits == *self).then_some(shifted)
            }

            fn shr(&self, bits: u32) -> Self {
                $int::checked_shr(*self, bits).unwrap_or(if *self < 0 { -1 } else { 0 })
            }

            fn trailing_zeros(&self) -> Option<u32> {
                (*self != 0).then(|| $int::trailing_zeros(*self))
            }

            fn bit_length(&self) -> u32 {
                $int::BITS - $int::unsigned_abs(*self).leading_zeros()
            }

            fn low_u64(&self) -> u64 {
                word::low(word::to_bits(i128::from(*self)))
            }

            fn mul_low(&self, other: &Self, bits: u32) -> Option<Self> {
                let unused = ($int::BITS - 1).checked_sub(bits)?;
                Some($int::wrapping_mul(*self, *other) & ($int::MAX >> unused))
            }

            fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
                Some((
                    $int::checked_div(*self, *divisor)?,
                    $int::checked_rem(*self, *divisor)?,
                ))
            }

            fn gcd(&self, other: &Self) -> Option<Self> {
                let common = $gcd($int::unsigned_abs(*self), $int::unsigned_abs(*other));
                $int::try_from(common).ok()
            }

            fn cmp_products(&self, factor: &Self, other: &Self, other_factor: &Self) -> Ordering {
                let magnitude = |value: &Self| u128::from($int::unsigned_abs(*value));
                word::mul_wide(magnitude(self), magnitude(factor))
                    .cmp(&word::mul_wide(magnitude(other), magnitude(other_factor)))
            }

            fn mersenne61(&self) -> Mersenne61 {
                let magnitude = u128::from($int::unsigned_abs(*self));
                let residue =
                    Mersenne61::from_limbs(&[word::low(magnitude), word::high(magnitude)]);
                if *self < 0 { -residue } else { residue }
            }
        }
    };
}

impl_integer!(i64, gcd_u64);
impl_integer!(i128, gcd_u128);
