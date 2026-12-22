//! [`crate::integer::Integer`] trait implementation for [`super::Vast`].

use std::cmp::Ordering;

use super::limb;
use crate::{integer, wide};

impl integer::Integer for super::Vast {
    const BITS: u32 = super::Vast::BITS;
    const ZERO: super::Vast = super::Vast::ZERO;
    const ONE: super::Vast = super::Vast::ONE;
    const CORRECTION_ONLY: bool = true;
    type Key = [u64; super::LIMBS];

    #[inline]
    fn from_i128(value: i128) -> super::Vast {
        super::Vast::from_i128(value)
    }

    fn from_wide(value: wide::Wide) -> super::Vast {
        let neg = value.is_negative();
        let mag = value.magnitude();
        let mut limbs = [0_u64; super::LIMBS];
        for (dst, src) in limbs.iter_mut().zip(mag) {
            *dst = src;
        }
        let len = limb::Limbs::trim(&limbs, 6);
        super::Vast {
            limbs,
            len: len as u8,
            sign: super::Sign::from_negative(neg && len != 0),
        }
    }

    fn narrow(&self) -> Option<wide::Wide> {
        if self.len == 0 {
            return Some(wide::Wide::ZERO);
        }
        if self.len > 6 {
            return None;
        }
        let low = <[u64; 6]>::try_from(self.limbs.get(..6)?).ok()?;
        if !self.sign.is_negative() {
            return (low[5] >> 63 == 0).then(|| wide::Wide::from_limbs(low));
        }
        if low[5] > (1_u64 << 63)
            || (low[5] == (1_u64 << 63) && low.get(..5)?.iter().any(|&limb| limb != 0))
        {
            return None;
        }
        let mut negated = low.map(|limb| !limb);
        for limb in &mut negated {
            let (next, carry) = limb.overflowing_add(1);
            *limb = next;
            if !carry {
                break;
            }
        }
        Some(wide::Wide::from_limbs(negated))
    }

    #[inline]
    fn to_i128(&self) -> Option<i128> {
        if self.len == 0 {
            return Some(0);
        }
        if self.len > 2 {
            return None;
        }
        let mag = u128::from(self.limbs[0]) | (u128::from(self.limbs[1]) << 64);
        if !self.sign.is_negative() {
            return i128::try_from(mag).ok();
        }
        if mag == (1_u128 << 127) {
            return Some(i128::MIN);
        }
        i128::try_from(mag).ok().map(|v| -v)
    }

    #[inline]
    fn is_negative(&self) -> bool {
        self.sign.is_negative()
    }

    #[inline]
    fn signum(&self) -> Ordering {
        if self.sign.is_negative() {
            Ordering::Less
        } else if self.len == 0 {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    }

    #[inline]
    fn checked_add(&self, other: &super::Vast) -> Option<super::Vast> {
        self.add_signed(other, other.sign.is_negative())
    }

    #[inline]
    fn checked_sub(&self, other: &super::Vast) -> Option<super::Vast> {
        self.add_signed(other, !other.sign.is_negative())
    }

    #[inline]
    fn checked_neg(&self) -> Option<super::Vast> {
        if self.len == 0 {
            return Some(super::Vast::ZERO);
        }
        if self.is_min() {
            return None;
        }
        Some(super::Vast {
            limbs: self.limbs,
            len: self.len,
            sign: self.sign.negated(),
        })
    }

    #[inline]
    fn checked_mul(&self, other: &super::Vast) -> Option<super::Vast> {
        let (used_first, used_second) = (usize::from(self.len), usize::from(other.len));
        if used_first == 0 || used_second == 0 {
            return Some(super::Vast::ZERO);
        }
        let negative = self.sign != other.sign;
        if used_first == 1 && used_second == 1 {
            let total = u128::from(self.limbs[0]) * u128::from(other.limbs[0]);
            let lo = total as u64;
            let hi = (total >> 64) as u64;
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = lo;
            limbs[1] = hi;
            return Some(super::Vast {
                limbs,
                len: if hi != 0 { 2 } else { 1 },
                sign: super::Sign::from_negative(negative),
            });
        }
        if used_first == 1 && used_second == 2 {
            let a = u128::from(self.limbs[0]);
            let p0 = a * u128::from(other.limbs[0]);
            let p1 = a * u128::from(other.limbs[1]) + (p0 >> 64);
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = p0 as u64;
            limbs[1] = p1 as u64;
            limbs[2] = (p1 >> 64) as u64;
            let len = if limbs[2] != 0 { 3 } else { 2 };
            return Some(super::Vast {
                limbs,
                len,
                sign: super::Sign::from_negative(negative),
            });
        }
        if used_first == 2 && used_second == 1 {
            let b = u128::from(other.limbs[0]);
            let p0 = u128::from(self.limbs[0]) * b;
            let p1 = u128::from(self.limbs[1]) * b + (p0 >> 64);
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = p0 as u64;
            limbs[1] = p1 as u64;
            limbs[2] = (p1 >> 64) as u64;
            let len = if limbs[2] != 0 { 3 } else { 2 };
            return Some(super::Vast {
                limbs,
                len,
                sign: super::Sign::from_negative(negative),
            });
        }
        if used_first + used_second - 2 >= super::LIMBS {
            return None;
        }

        let mut product = [0_u64; super::LIMBS + 1];
        limb::Limbs::accumulate(
            &mut product,
            &self.limbs,
            used_first,
            &other.limbs,
            used_second,
        );
        if product[super::LIMBS] != 0 {
            return None;
        }
        let low = <[u64; super::LIMBS]>::try_from(product.get(..super::LIMBS)?).ok()?;
        let max_len = (used_first + used_second).min(super::LIMBS);
        let len = limb::Limbs::trim(&low, max_len);
        super::Vast::from_mag_strict(low, len, negative)
    }

    #[inline]
    fn checked_mul_i128(&self, factor: i128) -> Option<super::Vast> {
        let used_first = usize::from(self.len);
        if used_first == 0 || factor == 0 {
            return Some(super::Vast::ZERO);
        }
        let negative = self.sign.is_negative() != (factor < 0);
        let mag = factor.unsigned_abs();
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;
        if used_first == 1 && hi == 0 {
            let total = u128::from(self.limbs[0]) * u128::from(lo);
            let p_lo = total as u64;
            let p_hi = (total >> 64) as u64;
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = p_lo;
            limbs[1] = p_hi;
            return Some(super::Vast {
                limbs,
                len: if p_hi != 0 { 2 } else { 1 },
                sign: super::Sign::from_negative(negative),
            });
        }
        let other = super::Vast::from_i128(factor);
        self.checked_mul(&other)
    }

    // The shift loses no bit and leaves the sign bit clear exactly when it is below the
    // magnitude's leading zeros.
    fn checked_shl(&self, bits: u32) -> Option<super::Vast> {
        let length = self.bit_length();
        if length == 0 {
            return Some(super::Vast::ZERO);
        }
        if bits >= super::Vast::BITS - length {
            return None;
        }
        let (shifted, len) =
            limb::Limbs::shift_left_within(&self.limbs, usize::from(self.len), bits);
        super::Vast::from_mag(shifted, len, self.sign.is_negative())
    }

    fn wrapping_mul(&self, other: &super::Vast) -> super::Vast {
        let a = self.twos_complement(super::LIMBS);
        let b = other.twos_complement(super::LIMBS);
        let used_a = limb::Limbs::trim(&a, super::LIMBS);
        let used_b = limb::Limbs::trim(&b, super::LIMBS);
        let mut out = [0_u64; super::LIMBS];
        limb::Limbs::accumulate_low_bounded(&mut out, &a, used_a, &b, used_b, super::LIMBS);
        super::Vast::from_twos(out)
    }

    #[inline]
    fn wrapping_mul_low(&self, other: &super::Vast, bits: u32) -> super::Vast {
        if bits == 0 || self.len == 0 || other.len == 0 {
            return super::Vast::ZERO;
        }
        if bits >= super::Vast::BITS {
            return self.wrapping_mul(other);
        }
        let words = (bits.div_ceil(64) as usize).min(super::LIMBS);
        let mut limbs = [0_u64; super::LIMBS];
        limb::Limbs::accumulate_low_bounded(
            &mut limbs,
            &self.limbs,
            usize::from(self.len),
            &other.limbs,
            usize::from(other.len),
            words,
        );
        let rem = bits % 64;
        if rem != 0
            && let Some(top) = limbs.get_mut(words - 1)
        {
            *top &= (1_u64 << rem) - 1;
        }
        let mut len = limb::Limbs::trim(&limbs, words);
        if len == 0 {
            return super::Vast::ZERO;
        }
        if self.sign != other.sign {
            limb::Limbs::negate_low(&mut limbs, words);
            if rem != 0
                && let Some(top) = limbs.get_mut(words - 1)
            {
                *top &= (1_u64 << rem) - 1;
            }
            len = limb::Limbs::trim(&limbs, words);
        }
        super::Vast {
            limbs,
            len: len as u8,
            sign: super::Sign::NonNegative,
        }
    }

    fn wrapping_sub(&self, other: &super::Vast) -> super::Vast {
        let mut a = self.twos_complement(super::LIMBS);
        let b = other.twos_complement(super::LIMBS);
        limb::Limbs::subtract(&mut a, &b);
        super::Vast::from_twos(a)
    }

    fn low(&self, bits: u32) -> super::Vast {
        if bits >= super::Vast::BITS {
            return *self;
        }
        if bits == 0 || self.len == 0 {
            return super::Vast::ZERO;
        }
        let words = (bits.div_ceil(64) as usize).min(super::LIMBS);
        let mut limbs = self.twos_complement(words);
        let rem = bits % 64;
        if rem != 0
            && let Some(top) = limbs.get_mut(words - 1)
        {
            *top &= (1_u64 << rem) - 1;
        }
        let len = limb::Limbs::trim(&limbs, words);
        super::Vast {
            limbs,
            len: len as u8,
            sign: super::Sign::NonNegative,
        }
    }

    #[inline]
    fn sign_extended(&self, bits: u32) -> super::Vast {
        if bits == 0 || bits >= super::Vast::BITS {
            return self.low(bits);
        }
        let mut low = if self.sign.is_negative() || self.bit_length() > bits {
            self.low(bits)
        } else {
            *self
        };
        let top = bits - 1;
        let set = low
            .limbs
            .get((top / 64) as usize)
            .is_some_and(|limb| (limb >> (top % 64)) & 1 == 1);
        if !set {
            return low;
        }
        let words = (bits.div_ceil(64) as usize).min(super::LIMBS);
        limb::Limbs::negate_low(&mut low.limbs, words);
        let rem = bits % 64;
        if rem != 0
            && let Some(slot) = low.limbs.get_mut(words - 1)
        {
            *slot &= (1_u64 << rem) - 1;
        }
        let len = limb::Limbs::trim(&low.limbs, words);
        super::Vast {
            limbs: low.limbs,
            len: len as u8,
            sign: super::Sign::from_negative(len != 0),
        }
    }

    #[inline]
    fn trailing_zeros(&self) -> u32 {
        if self.len == 0 {
            return super::Vast::BITS;
        }
        if self.limbs[0] != 0 {
            return self.limbs[0].trailing_zeros();
        }
        let mut zeros = 64;
        for &limb in self.limbs.iter().take(usize::from(self.len)).skip(1) {
            if limb != 0 {
                return zeros + limb.trailing_zeros();
            }
            zeros += 64;
        }
        super::Vast::BITS
    }

    #[inline]
    fn bit_length(&self) -> u32 {
        limb::Limbs::length_within(&self.limbs, usize::from(self.len))
    }

    // Arithmetic shift, so the result is the floor of self / 2^bits.
    #[inline]
    fn floor_shr(&self, bits: u32) -> super::Vast {
        if bits == 0 || self.len == 0 {
            return *self;
        }
        if bits >= super::Vast::BITS {
            return if self.sign.is_negative() {
                super::Vast::from_i128(-1)
            } else {
                super::Vast::ZERO
            };
        }
        if self.len == 1 {
            let mag = self.limbs[0];
            let (q, dropped) = if bits < 64 {
                (mag >> bits, (mag & ((1_u64 << bits) - 1)) != 0)
            } else {
                (0, true)
            };
            let rounded = q + u64::from(self.sign.is_negative() && dropped);
            if rounded == 0 {
                return super::Vast::ZERO;
            }
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = rounded;
            return super::Vast {
                limbs,
                len: 1,
                sign: self.sign,
            };
        }
        if self.len == 2 && bits < 128 {
            let mag = u128::from(self.limbs[0]) | (u128::from(self.limbs[1]) << 64);
            let q = mag >> bits;
            let dropped = (mag & ((1_u128 << bits) - 1)) != 0;
            let rounded = q + u128::from(self.sign.is_negative() && dropped);
            if rounded == 0 {
                return super::Vast::ZERO;
            }
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = rounded as u64;
            limbs[1] = (rounded >> 64) as u64;
            let len = if limbs[1] != 0 { 2 } else { 1 };
            return super::Vast {
                limbs,
                len,
                sign: self.sign,
            };
        }
        let (mut shifted, mut len, dropped) =
            limb::Limbs::shift_right_unsigned(&self.limbs, usize::from(self.len), bits);
        if self.sign.is_negative() && dropped {
            let mut carry = true;
            for limb in shifted.iter_mut().take(len) {
                let (sum, over) = limb.overflowing_add(u64::from(carry));
                *limb = sum;
                carry = over;
                if !carry {
                    break;
                }
            }
            if carry && let Some(slot) = shifted.get_mut(len) {
                *slot = 1;
                len += 1;
            }
        }
        super::Vast {
            limbs: shifted,
            len: len as u8,
            sign: super::Sign::from_negative(self.sign.is_negative() && len != 0),
        }
    }

    // gcd(|self|, |other|) by Lehmer-accelerated Euclidean/binary reduction over the active
    // limbs, finished in u128 once both fit; none when it is 2^3583, which no positive value holds.
    fn gcd(&self, other: &super::Vast) -> Option<super::Vast> {
        if self.len == 0 {
            return super::Vast::from_mag_strict(other.limbs, usize::from(other.len), false);
        }
        if other.len == 0 {
            return super::Vast::from_mag_strict(self.limbs, usize::from(self.len), false);
        }
        if (self.len == 1 && self.limbs[0] == 1) || (other.len == 1 && other.limbs[0] == 1) {
            return Some(super::Vast::ONE);
        }
        if self.len == 1 {
            let u = self.limbs[0];
            let g = integer::gcd_u64(u, other.residue(u));
            return Some(super::Vast::from_i128(i128::from(g)));
        }
        if other.len == 1 {
            let u = other.limbs[0];
            let g = integer::gcd_u64(u, self.residue(u));
            return Some(super::Vast::from_i128(i128::from(g)));
        }
        let (shifted, len) = limb::Limbs::gcd(
            &self.limbs,
            (usize::from(self.len), self.trailing_zeros()),
            &other.limbs,
            (usize::from(other.len), other.trailing_zeros()),
        );
        super::Vast::from_mag_strict(shifted, len, false)
    }

    // Floor of self / divisor for self ≥ 0 and divisor > 0, by binary long division from the
    // numerator's highest bit.
    fn divide(&self, divisor: &super::Vast) -> Option<super::Vast> {
        if self.sign.is_negative() || divisor.signum() != Ordering::Greater {
            return None;
        }
        if self.len == 0 {
            return Some(super::Vast::ZERO);
        }
        let div_len = usize::from(divisor.len);
        let mut quotient = [0_u64; super::LIMBS];
        let mut remainder = [0_u64; super::LIMBS];
        let mut rem_len = 0_usize;
        for bit in (0..self.bit_length()).rev() {
            let (shifted, new_len) = limb::Limbs::shift_left_within(&remainder, rem_len, 1);
            remainder = shifted;
            rem_len = new_len;
            let next = self
                .limbs
                .get((bit / 64) as usize)
                .map_or(0, |limb| (limb >> (bit % 64)) & 1);
            remainder[0] |= next;
            if rem_len == 0 && remainder[0] != 0 {
                rem_len = 1;
            }
            let cmp = rem_len
                .cmp(&div_len)
                .then_with(|| limb::Limbs::compare_within(&remainder, &divisor.limbs, rem_len));
            if cmp != Ordering::Less {
                limb::Limbs::subtract_within(&mut remainder, &divisor.limbs, rem_len);
                rem_len = limb::Limbs::trim(&remainder, rem_len);
                *quotient.get_mut((bit / 64) as usize)? |= 1 << (bit % 64);
            }
        }
        let q_len = limb::Limbs::trim(&quotient, usize::from(self.len));
        super::Vast::from_mag(quotient, q_len, false)
    }

    #[inline]
    fn exact_div_u64(&self, divisor: u64) -> Option<super::Vast> {
        if divisor == 0 {
            return None;
        }
        if self.len == 0 {
            return Some(super::Vast::ZERO);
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
    fn exact_div_odd_u64(&self, divisor: u64, inv: u64) -> Option<super::Vast> {
        if self.len == 0 {
            return Some(super::Vast::ZERO);
        }
        if divisor == 1 {
            return Some(*self);
        }
        if self.len == 1 {
            let lo = self.limbs[0];
            let q = lo.wrapping_mul(inv);
            if (u128::from(q) * u128::from(divisor)) >> 64 != 0 {
                return None;
            }
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = q;
            return Some(super::Vast {
                limbs,
                len: 1,
                sign: self.sign,
            });
        }
        if self.len == 2 {
            let d = u128::from(divisor);
            let q0 = self.limbs[0].wrapping_mul(inv);
            let b0 = ((u128::from(q0) * d) >> 64) as u64;
            let (diff1, b1) = self.limbs[1].overflowing_sub(b0);
            let q1 = diff1.wrapping_mul(inv);
            let b_top = ((u128::from(q1) * d) >> 64) as u64 + u64::from(b1);
            if b_top != 0 {
                return None;
            }
            let mut limbs = [0_u64; super::LIMBS];
            limbs[0] = q0;
            limbs[1] = q1;
            let len = if q1 != 0 { 2 } else { 1 };
            return Some(super::Vast {
                limbs,
                len,
                sign: self.sign,
            });
        }
        let (out, q_len) =
            limb::Limbs::exact_div_odd_u64(&self.limbs, usize::from(self.len), divisor, inv)?;
        super::Vast::from_mag(out, q_len, self.sign.is_negative())
    }

    #[inline]
    fn low_u64(&self) -> u64 {
        if self.len == 0 {
            0
        } else if !self.sign.is_negative() {
            self.limbs[0]
        } else {
            self.limbs[0].wrapping_neg()
        }
    }

    #[inline]
    fn cmp_magnitude(&self, other: &super::Vast) -> Ordering {
        self.cmp_mag(other)
    }

    #[inline]
    fn residue(&self, modulus: u64) -> u64 {
        if modulus == 0 || self.len == 0 {
            return 0;
        }
        let len = usize::from(self.len);
        if modulus == integer::MERSENNE_61 {
            let p = u128::from(integer::MERSENNE_61);
            let mut acc = 0_u128;
            for &limb in self.limbs.iter().take(len).rev() {
                acc = (acc << 3) + u128::from(limb);
                acc = (acc & p) + (acc >> 61);
            }
            acc = (acc & p) + (acc >> 61);
            let mut rest = if acc >= p {
                (acc - p) as u64
            } else {
                acc as u64
            };
            if self.sign.is_negative() && rest != 0 {
                rest = integer::MERSENNE_61 - rest;
            }
            return rest;
        }
        let modulus = u128::from(modulus);
        let rest = self
            .limbs
            .iter()
            .take(len)
            .rev()
            .fold(0_u128, |rest, &limb| {
                ((rest << 64) | u128::from(limb)) % modulus
            });
        let rest = if self.sign.is_negative() {
            (modulus - rest) % modulus
        } else {
            rest
        };
        u64::try_from(rest).unwrap_or(0)
    }
}
