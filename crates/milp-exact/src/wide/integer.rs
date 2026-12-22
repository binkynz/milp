//! Ordering and [`crate::integer::Integer`] trait implementation for [`super::Wide`].

use std::cmp::Ordering;

use super::limb;
use crate::integer;

impl Ord for super::Wide {
    fn cmp(&self, other: &super::Wide) -> Ordering {
        match (self.is_negative(), other.is_negative()) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => limb::Limbs::compare(self.limbs, other.limbs),
        }
    }
}

impl PartialOrd for super::Wide {
    fn partial_cmp(&self, other: &super::Wide) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl integer::Integer for super::Wide {
    const BITS: u32 = super::Wide::BITS;
    const ZERO: super::Wide = super::Wide::ZERO;
    const ONE: super::Wide = super::Wide::ONE;
    const CORRECTION_ONLY: bool = false;
    type Key = [u64; 6];

    #[inline]
    fn from_i128(value: i128) -> super::Wide {
        super::Wide::from_i128(value)
    }

    #[inline]
    fn from_wide(value: super::Wide) -> super::Wide {
        value
    }

    #[inline]
    fn narrow(&self) -> Option<super::Wide> {
        Some(*self)
    }

    #[inline]
    fn to_i128(&self) -> Option<i128> {
        (*self).to_i128()
    }

    #[inline]
    fn is_negative(&self) -> bool {
        (*self).is_negative()
    }

    #[inline]
    fn signum(&self) -> Ordering {
        (*self).signum()
    }

    #[inline]
    fn checked_add(&self, other: &super::Wide) -> Option<super::Wide> {
        (*self).checked_add(*other)
    }

    #[inline]
    fn checked_sub(&self, other: &super::Wide) -> Option<super::Wide> {
        (*self).checked_sub(*other)
    }

    #[inline]
    fn checked_neg(&self) -> Option<super::Wide> {
        (*self).checked_neg()
    }

    #[inline]
    fn checked_mul(&self, other: &super::Wide) -> Option<super::Wide> {
        (*self).checked_mul(*other)
    }

    #[inline]
    fn checked_mul_i128(&self, factor: i128) -> Option<super::Wide> {
        (*self).checked_mul_i128(factor)
    }

    fn checked_shl(&self, bits: u32) -> Option<super::Wide> {
        (*self).checked_shl(bits)
    }

    fn wrapping_mul(&self, other: &super::Wide) -> super::Wide {
        (*self).wrapping_mul(*other)
    }

    fn wrapping_sub(&self, other: &super::Wide) -> super::Wide {
        (*self).wrapping_sub(*other)
    }

    fn low(&self, bits: u32) -> super::Wide {
        if bits >= super::Wide::BITS {
            return *self;
        }
        let kept = limb::Limbs::shift_left(self.limbs, super::Wide::BITS - bits);
        super::Wide {
            limbs: limb::Limbs::shift_right(kept, super::Wide::BITS - bits, 0),
        }
    }

    fn sign_extended(&self, bits: u32) -> super::Wide {
        if bits >= super::Wide::BITS || bits == 0 {
            return integer::Integer::low(self, bits);
        }
        let raised = super::Wide {
            limbs: limb::Limbs::shift_left(self.limbs, super::Wide::BITS - bits),
        };
        raised.floor_shr(super::Wide::BITS - bits)
    }

    #[inline]
    fn trailing_zeros(&self) -> u32 {
        (*self).trailing_zeros()
    }

    #[inline]
    fn bit_length(&self) -> u32 {
        super::Wide::BITS - limb::Limbs::leading_zeros(self.magnitude())
    }

    #[inline]
    fn floor_shr(&self, bits: u32) -> super::Wide {
        (*self).floor_shr(bits)
    }

    fn gcd(&self, other: &super::Wide) -> Option<super::Wide> {
        (*self).gcd(*other)
    }

    fn divide(&self, divisor: &super::Wide) -> Option<super::Wide> {
        (*self).divide(*divisor)
    }

    fn exact_div_u64(&self, divisor: u64) -> Option<super::Wide> {
        if divisor == 0 {
            return None;
        }
        if *self == super::Wide::ZERO {
            return Some(super::Wide::ZERO);
        }
        if divisor == 1 {
            return Some(*self);
        }
        let tz = divisor.trailing_zeros();
        let shifted = if tz == 0 {
            *self
        } else {
            if self.trailing_zeros() < tz {
                return None;
            }
            self.floor_shr(tz)
        };
        let odd = divisor >> tz;
        if odd == 1 {
            return Some(shifted);
        }
        shifted.exact_div_odd_u64(odd, integer::inv_mod_2_64(odd))
    }

    #[inline]
    fn exact_div_odd_u64(&self, divisor: u64, inv: u64) -> Option<super::Wide> {
        if *self == super::Wide::ZERO {
            return Some(super::Wide::ZERO);
        }
        if divisor == 1 {
            return Some(*self);
        }
        if let Some(val) = self.to_i128() {
            let neg = val < 0;
            let mag = val.unsigned_abs();
            let d = u128::from(divisor);
            if mag <= u128::from(u64::MAX) {
                let lo = mag as u64;
                let q = lo.wrapping_mul(inv);
                if (u128::from(q) * d) >> 64 != 0 {
                    return None;
                }
                let q_i = i128::from(q);
                return Some(super::Wide::from_i128(if neg { -q_i } else { q_i }));
            }
            let lo = mag as u64;
            let hi = (mag >> 64) as u64;
            let q0 = lo.wrapping_mul(inv);
            let b0 = ((u128::from(q0) * d) >> 64) as u64;
            let (diff1, b1) = hi.overflowing_sub(b0);
            let q1 = diff1.wrapping_mul(inv);
            let b_top = ((u128::from(q1) * d) >> 64) as u64 + u64::from(b1);
            if b_top != 0 {
                return None;
            }
            let q_mag = u128::from(q0) | (u128::from(q1) << 64);
            let signed = if neg {
                let pos = i128::try_from(q_mag).ok()?;
                -pos
            } else {
                i128::try_from(q_mag).ok()?
            };
            return Some(super::Wide::from_i128(signed));
        }
        let neg = self.is_negative();
        let mag = self.magnitude();
        let used = mag
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |at| at + 1);
        let d = u128::from(divisor);
        let mut out = [0_u64; 6];
        let mut borrow = 0_u64;
        for (dst, &limb) in out.iter_mut().zip(mag.iter()).take(used) {
            let (diff, b1) = limb.overflowing_sub(borrow);
            let q = diff.wrapping_mul(inv);
            *dst = q;
            let hi = ((u128::from(q) * d) >> 64) as u64;
            borrow = hi + u64::from(b1);
        }
        if borrow != 0 {
            return None;
        }
        let val = super::Wide::from_limbs(out);
        if neg { val.checked_neg() } else { Some(val) }
    }

    #[inline]
    fn low_u64(&self) -> u64 {
        self.limbs[0]
    }

    fn cmp_magnitude(&self, other: &super::Wide) -> Ordering {
        limb::Limbs::compare(self.magnitude(), other.magnitude())
    }

    fn residue(&self, modulus: u64) -> u64 {
        if modulus == 0 {
            return 0;
        }
        let magnitude = self.magnitude();
        if modulus == integer::MERSENNE_61 {
            let p = u128::from(integer::MERSENNE_61);
            let mut acc = 0_u128;
            for &limb in magnitude.iter().rev() {
                acc = (acc << 3) + u128::from(limb);
                acc = (acc & p) + (acc >> 61);
            }
            acc = (acc & p) + (acc >> 61);
            let mut rest = if acc >= p {
                (acc - p) as u64
            } else {
                acc as u64
            };
            if self.is_negative() && rest != 0 {
                rest = integer::MERSENNE_61 - rest;
            }
            return rest;
        }
        let modulus = u128::from(modulus);
        let rest = magnitude.iter().rev().fold(0_u128, |rest, &limb| {
            ((rest << 64) | u128::from(limb)) % modulus
        });
        let rest = if self.is_negative() {
            (modulus - rest) % modulus
        } else {
            rest
        };
        u64::try_from(rest).unwrap_or(0)
    }
}
