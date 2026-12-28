//! Unsigned 3,584-bit magnitudes with an active limb count.
//!
//! Limbs at and above `len` are zero and the limb below it is not, so kernels touch only the limbs
//! in use. The slice kernels come from [`crate::wide::limb`]; this module adds the capacity checks
//! and keeps the count.

use std::hash::{Hash, Hasher};

use crate::integer::word;
use crate::wide::{gcd, limb};

/// Limbs in a [`super::Vast`].
pub(super) const LIMBS: usize = 56;
/// Limbs with one limb of headroom, as division and products need.
const PADDED: usize = LIMBS + 1;
/// Bits in a full magnitude.
pub(super) const BITS: u32 = 3584;

/// An unsigned integer below `2^3584`.
#[derive(Clone, Debug)]
pub(super) struct Magnitude {
    limbs: [u64; LIMBS],
    len: usize,
}

impl Magnitude {
    pub(super) const ZERO: Self = Self {
        limbs: [0; LIMBS],
        len: 0,
    };

    pub(super) const ONE: Self = {
        let mut limbs = [0; LIMBS];
        limbs[0] = 1;
        Self { limbs, len: 1 }
    };

    /// Counts the active limbs of `limbs`.
    pub(super) fn new(limbs: &[u64; LIMBS]) -> Self {
        let len = limb::significant(limbs);
        Self { limbs: *limbs, len }
    }

    /// Converts a slice of any length, or returns `None` when the value does not fit.
    fn from_slice(limbs: &[u64]) -> Option<Self> {
        (limb::significant(limbs) <= LIMBS).then(|| {
            let sized: [u64; LIMBS] = limb::resize(limbs);
            Self::new(&sized)
        })
    }

    /// The limbs in use, lowest first.
    pub(super) fn active(&self) -> &[u64] {
        self.limbs.get(..self.len).unwrap_or_default()
    }

    pub(super) const fn is_zero(&self) -> bool {
        self.len == 0
    }

    pub(super) const fn lowest(&self) -> u64 {
        self.limbs[0]
    }

    pub(super) fn bit_length(&self) -> u32 {
        limb::bit_length(self.active())
    }

    pub(super) fn trailing_zeros(&self) -> Option<u32> {
        limb::trailing_zeros(self.active())
    }

    /// Returns `self + other`, or `None` at `2^3584` and above.
    pub(super) fn add(&self, other: &Self) -> Option<Self> {
        let mut limbs = self.limbs;
        let carry = limb::add_assign(&mut limbs, other.active());
        (!carry).then(|| Self::new(&limbs))
    }

    /// Returns `self - other`, or `None` when `other` is larger.
    pub(super) fn sub(&self, other: &Self) -> Option<Self> {
        let mut limbs = self.limbs;
        let borrow = limb::sub_assign(&mut limbs, other.active());
        (!borrow).then(|| Self::new(&limbs))
    }

    /// Returns `self * other`, or `None` at `2^3584` and above.
    pub(super) fn mul(&self, other: &Self) -> Option<Self> {
        // A product has at least one limb fewer than its factors together.
        if self.len + other.len > PADDED {
            return None;
        }
        let mut product = [0; PADDED];
        limb::multiply(&mut product, self.active(), other.active());
        Self::from_slice(&product)
    }

    /// Returns `self * other mod 2^bits`, or that of the negated product when `negate` is set.
    pub(super) fn mul_low(&self, other: &Self, bits: u32, negate: bool) -> Option<Self> {
        let mut limbs = [0; LIMBS];
        let low = limbs.get_mut(..usize::try_from(bits.div_ceil(word::BITS)).ok()?)?;
        limb::multiply(low, self.active(), other.active());
        if negate {
            limb::negate(low);
        }
        limb::mask_low(low, bits);
        Some(Self::new(&limbs))
    }

    /// Returns `self * 2^bits`, or `None` at `2^3584` and above.
    pub(super) fn shl(&self, bits: u32) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::ZERO);
        }
        if self.bit_length().saturating_add(bits) > BITS {
            return None;
        }
        let mut limbs = self.limbs;
        limb::shift_left(&mut limbs, bits);
        Some(Self::new(&limbs))
    }

    /// Returns `self / 2^bits` rounded down, or up when `round_up` is set.
    pub(super) fn shr(&self, bits: u32, round_up: bool) -> Self {
        let mut limbs = self.limbs;
        limb::shift_right(&mut limbs, bits, 0);
        if round_up && self.trailing_zeros().is_some_and(|zeros| zeros < bits) {
            // A set bit was dropped, so `bits > 0` and the top bit is clear: no carry out.
            limb::add_assign(&mut limbs, &[1]);
        }
        Self::new(&limbs)
    }

    /// Returns the quotient and remainder, or `None` for a zero divisor.
    pub(super) fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        let mut remainder: [u64; PADDED] = limb::resize(self.active());
        let mut scratch = divisor.limbs;
        let mut quotient = [0; LIMBS];
        limb::divide(&mut remainder, &mut scratch, &mut quotient)?;
        Some((Self::new(&quotient), Self::from_slice(&remainder)?))
    }

    /// Greatest common divisor, with `gcd(0, 0) == 0`.
    pub(super) fn gcd(&self, other: &Self) -> Option<Self> {
        let mut first: [u64; PADDED] = limb::resize(self.active());
        let mut second: [u64; PADDED] = limb::resize(other.active());
        let used = self.len.max(other.len);
        let common = gcd::gcd(first.get_mut(..=used)?, second.get_mut(..=used)?)?;
        Self::from_slice(common)
    }
}

impl PartialEq for Magnitude {
    fn eq(&self, other: &Self) -> bool {
        self.active() == other.active()
    }
}

impl Eq for Magnitude {}

impl Hash for Magnitude {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.active().hash(state);
    }
}

impl Ord for Magnitude {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        limb::compare(self.active(), other.active())
    }
}

impl PartialOrd for Magnitude {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
