//! Checked 3,584-bit signed integers for intermediates that outgrow [`Wide`].
//!
//! [`Vast`] covers `[-2^3583, 2^3583 - 1]` in 56 limbs, stored as a sign and a magnitude with an
//! active limb count, so the cost of an operation follows the size of the values rather than the
//! capacity. Zero is never negative. The type is about 450 bytes and deliberately not `Copy`. An
//! operation whose exact result is out of range returns `None`.

mod integer;
mod limb;

use std::cmp::Ordering;
use std::fmt;

use self::limb::Magnitude;
use crate::integer::word;
use crate::wide::{self, Wide};

/// A signed 3,584-bit integer.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Vast {
    is_negative: bool,
    magnitude: Magnitude,
}

impl Vast {
    /// Width of the equivalent two's-complement representation.
    pub const BITS: u32 = limb::BITS;
    /// Additive identity.
    pub const ZERO: Self = Self {
        is_negative: false,
        magnitude: Magnitude::ZERO,
    };
    /// Multiplicative identity.
    pub const ONE: Self = Self {
        is_negative: false,
        magnitude: Magnitude::ONE,
    };

    /// Converts without loss.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_i128(i128::from(value))
    }

    /// Converts without loss.
    #[must_use]
    pub fn from_i128(value: i128) -> Self {
        let bits = value.unsigned_abs();
        let limbs = wide::limb::resize(&[word::low(bits), word::high(bits)]);
        Self::in_range(Magnitude::new(&limbs), value < 0)
    }

    /// Widens without loss.
    #[must_use]
    pub fn from_wide(value: &Wide) -> Self {
        let limbs = wide::limb::resize(&value.magnitude());
        Self::in_range(Magnitude::new(&limbs), value.is_negative())
    }

    /// Narrows to [`Wide`], or returns `None` when out of range.
    #[must_use]
    pub fn to_wide(&self) -> Option<Wide> {
        let active = self.magnitude.active();
        if active.len() > wide::LIMBS {
            return None;
        }
        Wide::from_magnitude(wide::limb::resize(active), self.is_negative)
    }

    /// Narrows to `i128`, or returns `None` when out of range.
    #[must_use]
    pub fn to_i128(&self) -> Option<i128> {
        self.to_wide().and_then(Wide::to_i128)
    }

    /// Converts without loss to an arbitrary-precision integer.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn to_bigint(&self) -> num_bigint::BigInt {
        let active = self.magnitude.active();
        let mut bytes = Vec::with_capacity(active.len() * 8);
        for &limb in active {
            bytes.extend_from_slice(&limb.to_le_bytes());
        }
        let sign = if self.is_zero() {
            num_bigint::Sign::NoSign
        } else if self.is_negative {
            num_bigint::Sign::Minus
        } else {
            num_bigint::Sign::Plus
        };
        num_bigint::BigInt::from_bytes_le(sign, &bytes)
    }

    /// Narrows an arbitrary-precision integer to [`Vast`], or returns `None` when out of range.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn from_bigint(value: &num_bigint::BigInt) -> Option<Self> {
        let mut mag = [0_u64; limb::LIMBS];
        let mut digits = value.iter_u64_digits();
        for slot in &mut mag {
            match digits.next() {
                Some(limb) => *slot = limb,
                None => break,
            }
        }
        if digits.next().is_some() {
            return None;
        }
        Self::from_magnitude(Magnitude::new(&mag), *value < num_bigint::BigInt::ZERO)
    }

    /// Whether the value is zero.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.magnitude.is_zero()
    }

    /// Whether the value is below zero.
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        self.is_negative
    }

    /// Returns `self + other`, or `None` when out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        self.add_signed(other, other.is_negative)
    }

    /// Returns `self - other`, or `None` when out of range.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        self.add_signed(other, !other.is_negative)
    }

    /// Returns `-self`, or `None` for the most negative value.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        Self::from_magnitude(self.magnitude.clone(), !self.is_negative)
    }

    /// Returns `|self|`, or `None` for the most negative value.
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        Self::from_magnitude(self.magnitude.clone(), false)
    }

    /// Returns `self * other`, or `None` when out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        let product = self.magnitude.mul(&other.magnitude)?;
        Self::from_magnitude(product, self.is_negative != other.is_negative)
    }

    /// Returns the quotient truncated towards zero and the remainder, which takes the sign of
    /// `self`; `None` for a zero divisor or a quotient out of range.
    #[must_use]
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        let (quotient, remainder) = self.magnitude.div_rem(&divisor.magnitude)?;
        Some((
            Self::from_magnitude(quotient, self.is_negative != divisor.is_negative)?,
            Self::from_magnitude(remainder, self.is_negative)?,
        ))
    }

    /// Non-negative greatest common divisor, with `gcd(0, 0) == 0`; `None` only when it is
    /// `2^3583`.
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Option<Self> {
        Self::from_magnitude(self.magnitude.gcd(&other.magnitude)?, false)
    }

    /// Returns `self * 2^bits`, or `None` when out of range.
    #[must_use]
    pub fn shl(&self, bits: u32) -> Option<Self> {
        Self::from_magnitude(self.magnitude.shl(bits)?, self.is_negative)
    }

    /// Returns `floor(self / 2^bits)`.
    #[must_use]
    pub fn shr(&self, bits: u32) -> Self {
        Self::in_range(self.magnitude.shr(bits, self.is_negative), self.is_negative)
    }

    /// Adds `other` with its sign replaced by `other_negative`.
    fn add_signed(&self, other: &Self, other_negative: bool) -> Option<Self> {
        let (first, second) = (&self.magnitude, &other.magnitude);
        if self.is_negative == other_negative {
            return Self::from_magnitude(first.add(second)?, self.is_negative);
        }
        if first >= second {
            Self::from_magnitude(first.sub(second)?, self.is_negative)
        } else {
            Self::from_magnitude(second.sub(first)?, other_negative)
        }
    }

    /// Applies a sign, or returns `None` when out of range.
    fn from_magnitude(magnitude: Magnitude, negative: bool) -> Option<Self> {
        let most_negative = negative && magnitude.trailing_zeros() == Some(Self::BITS - 1);
        (magnitude.bit_length() < Self::BITS || most_negative)
            .then(|| Self::in_range(magnitude, negative))
    }

    /// Applies a sign to a magnitude known to be in range, keeping zero non-negative.
    fn in_range(magnitude: Magnitude, negative: bool) -> Self {
        Self {
            is_negative: negative && !magnitude.is_zero(),
            magnitude,
        }
    }
}

impl From<i64> for Vast {
    fn from(value: i64) -> Self {
        Self::from_i64(value)
    }
}

impl From<i128> for Vast {
    fn from(value: i128) -> Self {
        Self::from_i128(value)
    }
}

impl From<Wide> for Vast {
    fn from(value: Wide) -> Self {
        Self::from_wide(&value)
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl From<Vast> for num_bigint::BigInt {
    fn from(value: Vast) -> Self {
        value.to_bigint()
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl TryFrom<&num_bigint::BigInt> for Vast {
    type Error = crate::rational::Error;

    fn try_from(value: &num_bigint::BigInt) -> Result<Self, Self::Error> {
        Self::from_bigint(value).ok_or(crate::rational::Error::OutOfRange)
    }
}

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
impl TryFrom<num_bigint::BigInt> for Vast {
    type Error = crate::rational::Error;

    fn try_from(value: num_bigint::BigInt) -> Result<Self, Self::Error> {
        Self::try_from(&value)
    }
}

impl Ord for Vast {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.is_negative, other.is_negative) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => self.magnitude.cmp(&other.magnitude),
            (true, true) => other.magnitude.cmp(&self.magnitude),
        }
    }
}

impl PartialOrd for Vast {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Vast {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut limbs = self.magnitude.active().to_vec();
        formatter.pad_integral(!self.is_negative, "", &wide::limb::decimal(&mut limbs))
    }
}

#[cfg(test)]
mod tests;
