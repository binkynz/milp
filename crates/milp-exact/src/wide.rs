//! Checked 384-bit signed integers.
//!
//! [`Wide`] stores six little-endian `u64` limbs in two's complement and covers
//! `[-2^383, 2^383 - 1]`. It lives on the stack and never allocates outside `Display`. Addition,
//! comparison, and shifts are linear in the limb count; multiplication and division are quadratic
//! in the limbs in use. An operation whose exact result is out of range returns `None`.

pub(crate) mod gcd;
mod integer;
pub(crate) mod limb;

use std::cmp::Ordering;
use std::fmt;

use crate::integer::word;

/// Limbs in a [`Wide`].
pub(crate) const LIMBS: usize = 6;
/// Limbs in a magnitude with one limb of headroom, as division needs.
const PADDED: usize = LIMBS + 1;
/// Limbs in a full product.
const DOUBLE: usize = LIMBS * 2;

/// A signed 384-bit integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Wide {
    limbs: [u64; LIMBS],
}

impl Wide {
    /// Width of the two's-complement representation.
    pub const BITS: u32 = 384;
    /// Additive identity.
    pub const ZERO: Self = Self::from_i128(0);
    /// Multiplicative identity.
    pub const ONE: Self = Self::from_i128(1);
    /// Most negative value, `-2^383`.
    pub const MIN: Self = Self {
        limbs: [0, 0, 0, 0, 0, 1 << 63],
    };
    /// Largest value, `2^383 - 1`.
    pub const MAX: Self = Self {
        limbs: [
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX,
            u64::MAX >> 1,
        ],
    };

    /// Converts without loss.
    #[must_use]
    pub fn from_i64(value: i64) -> Self {
        Self::from_i128(i128::from(value))
    }

    /// Converts without loss.
    #[must_use]
    pub const fn from_i128(value: i128) -> Self {
        let bits = word::to_bits(value);
        let fill = sign_fill(value < 0);
        Self {
            limbs: [word::low(bits), word::high(bits), fill, fill, fill, fill],
        }
    }

    /// Narrows to `i64`, or returns `None` when out of range.
    #[must_use]
    pub fn to_i64(self) -> Option<i64> {
        self.to_i128().and_then(|value| i64::try_from(value).ok())
    }

    /// Narrows to `i128`, or returns `None` when out of range.
    #[must_use]
    pub fn to_i128(self) -> Option<i128> {
        let [low, high, rest @ ..] = self.limbs;
        let value = word::from_bits(word::join(low, high));
        let fill = sign_fill(value < 0);
        rest.iter().all(|&limb| limb == fill).then_some(value)
    }

    /// Nearest `f64`, with ties to even.
    ///
    /// The result is exact only when the value has at most 53 significant bits, so it must never
    /// feed a feasibility, bound, or certificate decision.
    #[must_use]
    #[expect(
        clippy::disallowed_methods,
        reason = "canonical IEEE-754 Wide-to-f64 encoder in milp-exact::wide"
    )]
    pub fn to_f64(self) -> f64 {
        let mut magnitude = self.magnitude();
        let length = limb::bit_length(&magnitude);
        if length == 0 {
            return 0.0;
        }
        limb::shift_left(&mut magnitude, Self::BITS - length);
        let [rest @ .., top] = magnitude;
        let mantissa = top >> 11;
        let tail = top & 0x7FF;
        let tie_up = mantissa & 1 == 1 || rest.iter().any(|&limb| limb != 0);
        let round_up = tail > 0x400 || (tail == 0x400 && tie_up);
        // The mantissa still holds its implicit leading bit, which adds one to the exponent field,
        // and a mantissa that rounds up to the next power of two carries into it correctly.
        let bits = (u64::from(length + 1021) << 52) + mantissa + u64::from(round_up);
        f64::from_bits(bits | (u64::from(self.is_negative()) << 63))
    }

    /// Whether the value is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        *self == Self::ZERO
    }

    /// Whether the value is below zero.
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        self.limbs[LIMBS - 1] >> 63 == 1
    }

    /// Returns `self + other`, or `None` when out of range.
    #[must_use]
    pub fn checked_add(&self, other: &Self) -> Option<Self> {
        let mut sum = *self;
        limb::add_assign(&mut sum.limbs, &other.limbs);
        let overflow =
            self.is_negative() == other.is_negative() && sum.is_negative() != self.is_negative();
        (!overflow).then_some(sum)
    }

    /// Returns `self - other`, or `None` when out of range.
    #[must_use]
    pub fn checked_sub(&self, other: &Self) -> Option<Self> {
        let mut difference = *self;
        limb::sub_assign(&mut difference.limbs, &other.limbs);
        let overflow = self.is_negative() != other.is_negative()
            && difference.is_negative() != self.is_negative();
        (!overflow).then_some(difference)
    }

    /// Returns `-self`, or `None` for [`Wide::MIN`].
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        Self::from_magnitude(self.magnitude(), !self.is_negative())
    }

    /// Returns `|self|`, or `None` for [`Wide::MIN`].
    #[must_use]
    pub fn checked_abs(&self) -> Option<Self> {
        Self::from_magnitude(self.magnitude(), false)
    }

    /// Returns `self * other`, or `None` when out of range.
    #[must_use]
    pub fn checked_mul(&self, other: &Self) -> Option<Self> {
        let mut product = [0; DOUBLE];
        limb::multiply(
            &mut product,
            limb::trim(&self.magnitude()),
            limb::trim(&other.magnitude()),
        );
        if limb::significant(&product) > LIMBS {
            return None;
        }
        let negative = self.is_negative() != other.is_negative();
        Self::from_magnitude(limb::resize(&product), negative)
    }

    /// Returns the quotient truncated towards zero and the remainder, which takes the sign of
    /// `self`; `None` for a zero divisor or for `MIN / -1`.
    #[must_use]
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        let mut remainder: [u64; PADDED] = limb::resize(&self.magnitude());
        let mut quotient = [0; LIMBS];
        limb::divide(&mut remainder, &mut divisor.magnitude(), &mut quotient)?;
        let negative = self.is_negative() != divisor.is_negative();
        Some((
            Self::from_magnitude(quotient, negative)?,
            Self::from_magnitude(limb::resize(&remainder), self.is_negative())?,
        ))
    }

    /// Non-negative greatest common divisor, with `gcd(0, 0) == 0`; `None` only when it is `2^383`.
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Option<Self> {
        let mut first: [u64; PADDED] = limb::resize(&self.magnitude());
        let mut second: [u64; PADDED] = limb::resize(&other.magnitude());
        let common = gcd::gcd(&mut first, &mut second)?;
        Self::from_magnitude(limb::resize(common), false)
    }

    /// Returns `self * 2^bits`, or `None` when out of range.
    #[must_use]
    pub fn shl(&self, bits: u32) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::ZERO);
        }
        let mut magnitude = self.magnitude();
        if limb::bit_length(&magnitude).saturating_add(bits) > Self::BITS {
            return None;
        }
        limb::shift_left(&mut magnitude, bits);
        Self::from_magnitude(magnitude, self.is_negative())
    }

    /// Returns `floor(self / 2^bits)`.
    #[must_use]
    pub fn shr(&self, bits: u32) -> Self {
        let mut shifted = *self;
        limb::shift_right(&mut shifted.limbs, bits, sign_fill(self.is_negative()));
        shifted
    }

    /// Little-endian limbs of `|self|`, which is at most `2^383`.
    pub(crate) fn magnitude(&self) -> [u64; LIMBS] {
        let mut limbs = self.limbs;
        if self.is_negative() {
            limb::negate(&mut limbs);
        }
        limbs
    }

    /// Applies a sign to an unsigned magnitude, or returns `None` when out of range.
    pub(crate) fn from_magnitude(magnitude: [u64; LIMBS], negative: bool) -> Option<Self> {
        let mut value = Self { limbs: magnitude };
        if negative {
            limb::negate(&mut value.limbs);
        }
        // Out-of-range magnitudes land on the wrong side of zero.
        (value.is_negative() == negative || value.is_zero()).then_some(value)
    }
}

impl Ord for Wide {
    fn cmp(&self, other: &Self) -> Ordering {
        // Within one sign, two's-complement patterns order like the values.
        other
            .is_negative()
            .cmp(&self.is_negative())
            .then_with(|| limb::compare(&self.limbs, &other.limbs))
    }
}

impl PartialOrd for Wide {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Display for Wide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = limb::decimal(&mut self.magnitude());
        formatter.pad_integral(!self.is_negative(), "", &digits)
    }
}

/// The limb that extends a sign upwards.
const fn sign_fill(negative: bool) -> u64 {
    if negative { u64::MAX } else { 0 }
}

/// Bounded proofs that [`Wide`] agrees with built-in arithmetic where both are defined.
#[cfg(kani)]
mod proofs {
    use super::Wide;

    #[kani::proof]
    #[kani::unwind(8)]
    fn i128_round_trips() {
        let value: i128 = kani::any();
        assert_eq!(Wide::from_i128(value).to_i128(), Some(value));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn addition_and_subtraction_match_i128() {
        let (a, b): (i128, i128) = (kani::any(), kani::any());
        let (x, y) = (Wide::from_i128(a), Wide::from_i128(b));
        let sum = x.checked_add(&y);
        let difference = x.checked_sub(&y);
        assert!(sum.is_some() && difference.is_some());
        assert_eq!(sum.and_then(Wide::to_i128), a.checked_add(b));
        assert_eq!(difference.and_then(Wide::to_i128), a.checked_sub(b));
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn addition_reports_exactly_the_overflows() {
        let (x, y) = (Wide { limbs: kani::any() }, Wide { limbs: kani::any() });
        match x.checked_add(&y) {
            Some(sum) => assert_eq!(sum.checked_sub(&y), Some(x)),
            None => assert_eq!(x.is_negative(), y.is_negative()),
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn negation_is_an_involution_except_at_the_minimum() {
        let value = Wide { limbs: kani::any() };
        match value.checked_neg() {
            Some(negated) => assert_eq!(negated.checked_neg(), Some(value)),
            None => assert_eq!(value, Wide::MIN),
        }
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn ordering_matches_i128() {
        let (a, b): (i128, i128) = (kani::any(), kani::any());
        assert_eq!(Wide::from_i128(a).cmp(&Wide::from_i128(b)), a.cmp(&b));
    }

    #[kani::proof]
    #[kani::unwind(14)]
    fn multiplication_matches_i128() {
        let (a, b): (i16, i16) = (kani::any(), kani::any());
        let product = Wide::from_i64(i64::from(a)).checked_mul(&Wide::from_i64(i64::from(b)));
        assert_eq!(
            product.and_then(Wide::to_i128),
            Some(i128::from(a) * i128::from(b))
        );
    }

    #[kani::proof]
    #[kani::unwind(8)]
    fn a_left_shift_is_undone_by_a_right_shift() {
        let value: i64 = kani::any();
        let bits: u32 = kani::any();
        kani::assume(bits < 64);
        let wide = Wide::from_i64(value);
        assert_eq!(wide.shl(bits).map(|shifted| shifted.shr(bits)), Some(wide));
    }
}

#[cfg(test)]
mod tests;
