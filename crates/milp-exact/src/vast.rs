//! Active-limb checked 3,584-bit sign-magnitude integer with Lehmer-accelerated GCD.
//!
//! Used by wide free-column correction kernels once 384-bit steps overflow, without pulling in any
//! arbitrary-precision heap dependency. Multi-limb GCD accelerates steps using Derrick H. Lehmer
//! (1938), "Euclid's algorithm for large numbers", The American Mathematical Monthly
//! 45(4):227-233, extracting 64-bit cofactors from the top active limbs.

mod integer;
mod limb;

use std::cmp::Ordering;

pub(super) const LIMBS: usize = 56;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sign {
    NonNegative,
    Negative,
}

impl Sign {
    #[inline]
    pub(super) const fn from_negative(negative: bool) -> Sign {
        if negative {
            Sign::Negative
        } else {
            Sign::NonNegative
        }
    }

    #[inline]
    pub(super) const fn is_negative(self) -> bool {
        matches!(self, Sign::Negative)
    }

    #[inline]
    pub(super) const fn negated(self) -> Sign {
        match self {
            Sign::NonNegative => Sign::Negative,
            Sign::Negative => Sign::NonNegative,
        }
    }
}

/// Signed 3,584-bit integer covering `[-2^3583, 2^3583 - 1]`, stored in sign-magnitude with an
/// active limb count so arithmetic touches only limbs in use.
#[derive(Clone, Copy, Debug)]
pub struct Vast {
    pub(super) limbs: [u64; LIMBS],
    pub(super) len: u8,
    pub(super) sign: Sign,
}

impl PartialEq for Vast {
    #[inline]
    fn eq(&self, other: &Vast) -> bool {
        if self.len != other.len || self.sign != other.sign {
            return false;
        }
        let len = usize::from(self.len);
        self.limbs.get(..len) == other.limbs.get(..len)
    }
}

impl Eq for Vast {}

impl Vast {
    /// Additive identity (`0`).
    pub const ZERO: Vast = Vast {
        limbs: [0; LIMBS],
        len: 0,
        sign: Sign::NonNegative,
    };
    /// Multiplicative identity (`1`).
    pub const ONE: Vast = {
        let mut limbs = [0; LIMBS];
        limbs[0] = 1;
        Vast {
            limbs,
            len: 1,
            sign: Sign::NonNegative,
        }
    };
    pub(super) const BITS: u32 = 3584;

    /// Converts an `i128` value without loss.
    #[inline]
    pub fn from_i128(value: i128) -> Vast {
        if value == 0 {
            return Vast::ZERO;
        }
        let sign = Sign::from_negative(value < 0);
        let mag = value.unsigned_abs();
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;
        let mut limbs = [0_u64; LIMBS];
        limbs[0] = lo;
        limbs[1] = hi;
        let len = if hi != 0 { 2 } else { 1 };
        Vast { limbs, len, sign }
    }

    /// Returns the little-endian 64-bit limbs of `|self|` up to its highest nonzero limb (empty
    /// for zero).
    pub fn magnitude_limbs(&self) -> Vec<u64> {
        self.limbs
            .get(..usize::from(self.len))
            .unwrap_or_default()
            .to_vec()
    }

    #[inline]
    pub(super) fn is_min(&self) -> bool {
        self.sign.is_negative()
            && usize::from(self.len) == LIMBS
            && self.limbs[LIMBS - 1] == (1_u64 << 63)
    }

    #[inline]
    pub(super) fn from_mag_strict(limbs: [u64; LIMBS], len: usize, neg: bool) -> Option<Vast> {
        if len == 0 {
            return Some(Vast::ZERO);
        }
        if len == LIMBS && (limbs[LIMBS - 1] >> 63) != 0 {
            return None;
        }
        Some(Vast {
            limbs,
            len: u8::try_from(len).ok()?,
            sign: Sign::from_negative(neg),
        })
    }

    #[inline]
    pub(super) fn from_mag(limbs: [u64; LIMBS], len: usize, neg: bool) -> Option<Vast> {
        if len == 0 {
            return Some(Vast::ZERO);
        }
        if len == LIMBS {
            let top = limbs[LIMBS - 1];
            if top > (1_u64 << 63) {
                return None;
            }
            if top == (1_u64 << 63)
                && (!neg || limbs.get(..LIMBS - 1)?.iter().any(|&limb| limb != 0))
            {
                return None;
            }
        }
        Some(Vast {
            limbs,
            len: u8::try_from(len).ok()?,
            sign: Sign::from_negative(neg),
        })
    }

    pub(super) fn from_twos(limbs: [u64; LIMBS]) -> Vast {
        let neg = limbs[LIMBS - 1] >> 63 == 1;
        if !neg {
            let len = limb::Limbs::trim(&limbs, LIMBS);
            return Vast {
                limbs,
                len: len as u8,
                sign: Sign::NonNegative,
            };
        }
        let mut mag = limbs;
        limb::Limbs::negate_low(&mut mag, LIMBS);
        let len = limb::Limbs::trim(&mag, LIMBS);
        Vast {
            limbs: mag,
            len: len as u8,
            sign: Sign::from_negative(len != 0),
        }
    }

    pub(super) fn twos_complement(&self, words: usize) -> [u64; LIMBS] {
        let mut out = [0_u64; LIMBS];
        let copy = words.min(usize::from(self.len));
        if let (Some(dst), Some(src)) = (out.get_mut(..copy), self.limbs.get(..copy)) {
            dst.copy_from_slice(src);
        }
        if self.sign.is_negative() {
            limb::Limbs::negate_low(&mut out, words);
        }
        out
    }

    #[inline]
    pub(super) fn cmp_mag(&self, other: &Vast) -> Ordering {
        self.len.cmp(&other.len).then_with(|| {
            limb::Limbs::compare_within(&self.limbs, &other.limbs, usize::from(self.len))
        })
    }

    /// Adds two single-limb values.
    #[inline]
    fn add_one_limb(&self, other: &Vast, other_neg: bool) -> Vast {
        let a = self.limbs[0];
        let b = other.limbs[0];
        if self.sign.is_negative() == other_neg {
            let sum = u128::from(a) + u128::from(b);
            let lo = sum as u64;
            let hi = (sum >> 64) as u64;
            let mut limbs = [0_u64; LIMBS];
            limbs[0] = lo;
            limbs[1] = hi;
            return Vast {
                limbs,
                len: if hi != 0 { 2 } else { 1 },
                sign: self.sign,
            };
        }
        let diff = a.abs_diff(b);
        if diff == 0 {
            return Vast::ZERO;
        }
        let mut limbs = [0_u64; LIMBS];
        limbs[0] = diff;
        Vast {
            limbs,
            len: 1,
            sign: if a > b {
                self.sign
            } else {
                Sign::from_negative(other_neg)
            },
        }
    }

    /// Adds two values of at most two limbs each.
    #[inline]
    fn add_two_limbs(&self, other: &Vast, other_neg: bool) -> Vast {
        let a = u128::from(self.limbs[0]) | (u128::from(self.limbs[1]) << 64);
        let b = u128::from(other.limbs[0]) | (u128::from(other.limbs[1]) << 64);
        let (mag, neg, carry) = if self.sign.is_negative() == other_neg {
            let (sum, ov) = a.overflowing_add(b);
            (sum, self.sign.is_negative(), ov)
        } else if a >= b {
            (a - b, self.sign.is_negative(), false)
        } else {
            (b - a, other_neg, false)
        };
        if mag == 0 && !carry {
            return Vast::ZERO;
        }
        let mut limbs = [0_u64; LIMBS];
        limbs[0] = mag as u64;
        limbs[1] = (mag >> 64) as u64;
        let len = if carry {
            limbs[2] = 1;
            3
        } else if limbs[1] != 0 {
            2
        } else {
            1
        };
        Vast {
            limbs,
            len,
            sign: Sign::from_negative(neg),
        }
    }

    #[inline]
    pub(super) fn add_signed(&self, other: &Vast, other_neg: bool) -> Option<Vast> {
        if self.len == 0 {
            return Vast::from_mag(
                other.limbs,
                usize::from(other.len),
                other_neg && other.len != 0,
            );
        }
        if other.len == 0 {
            return Some(*self);
        }
        let self_neg = self.sign.is_negative();
        if self.len == 1 && other.len == 1 {
            return Some(self.add_one_limb(other, other_neg));
        }
        if self.len <= 2 && other.len <= 2 {
            return Some(self.add_two_limbs(other, other_neg));
        }
        if self_neg == other_neg {
            let (out, len, overflow) = limb::Limbs::add_unsigned(
                &self.limbs,
                usize::from(self.len),
                &other.limbs,
                usize::from(other.len),
            );
            if overflow {
                return None;
            }
            return Vast::from_mag(out, len, self_neg);
        }
        match self.cmp_mag(other) {
            Ordering::Equal => Some(Vast::ZERO),
            Ordering::Greater => {
                let (out, len) = limb::Limbs::sub_unsigned(
                    &self.limbs,
                    usize::from(self.len),
                    &other.limbs,
                    usize::from(other.len),
                );
                Vast::from_mag(out, len, self_neg)
            }
            Ordering::Less => {
                let (out, len) = limb::Limbs::sub_unsigned(
                    &other.limbs,
                    usize::from(other.len),
                    &self.limbs,
                    usize::from(self.len),
                );
                Vast::from_mag(out, len, other_neg)
            }
        }
    }
}

impl Ord for Vast {
    #[inline]
    fn cmp(&self, other: &Vast) -> Ordering {
        match (self.sign, other.sign) {
            (Sign::Negative, Sign::NonNegative) => Ordering::Less,
            (Sign::NonNegative, Sign::Negative) => Ordering::Greater,
            (Sign::NonNegative, Sign::NonNegative) => self.cmp_mag(other),
            (Sign::Negative, Sign::Negative) => other.cmp_mag(self),
        }
    }
}

impl PartialOrd for Vast {
    #[inline]
    fn partial_cmp(&self, other: &Vast) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod tests;
