//! Checked 384-bit two's-complement integers and fast `i128`-buffered bound accumulators.
//!
//! Designed for exact safe-bound evaluation where sums stay below `2^274` under model limits:
//! [`Total`] accumulates `i128` terms without touching 6-limb arithmetic while the settled total
//! stays within `[-2^382, 2^382)`, failing at the exact same term as one-by-one 384-bit addition.

mod integer;
mod limb;

use std::cmp::Ordering;

/// Signed 384-bit two's-complement integer stored in six little-endian `u64` limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Wide {
    limbs: [u64; 6],
}

/// Checked 384-bit accumulator that buffers `i128` additions while headroom guarantees equivalence
/// with term-by-term 384-bit checked addition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Total {
    settled: Wide,
    pending: i128,
}

/// Checked `i64 * i128` multiplication fast path.
#[derive(Clone, Copy, Debug)]
pub struct Narrow;

impl Wide {
    /// Additive identity (`0`).
    pub const ZERO: Wide = Wide { limbs: [0; 6] };
    /// Multiplicative identity (`1`).
    pub const ONE: Wide = Wide {
        limbs: [1, 0, 0, 0, 0, 0],
    };
    const BITS: u32 = 384;

    /// Converts a signed 128-bit integer to 384 bits by sign extension.
    #[inline]
    pub fn from_i128(value: i128) -> Wide {
        let fill = if value < 0 { u64::MAX } else { 0 };
        let bits = value as u128;

        Wide {
            limbs: [bits as u64, (bits >> 64) as u64, fill, fill, fill, fill],
        }
    }

    /// Constructs `value * 2^128` exactly in 384 bits by sign extension.
    #[inline]
    pub const fn from_i128_shl128(value: i128) -> Wide {
        let fill = if value < 0 { u64::MAX } else { 0 };
        let bits = value as u128;

        Wide {
            limbs: [0, 0, bits as u64, (bits >> 64) as u64, fill, fill],
        }
    }

    /// Constructs `whole * 2^128 + fraction` exactly in 384 bits.
    #[inline]
    pub const fn from_split(whole: i128, fraction: u128) -> Wide {
        let fill = if whole < 0 { u64::MAX } else { 0 };
        let bits = whole as u128;

        Wide {
            limbs: [
                fraction as u64,
                (fraction >> 64) as u64,
                bits as u64,
                (bits >> 64) as u64,
                fill,
                fill,
            ],
        }
    }

    /// Constructs `(−1)^negative * magnitude * 2^bits`, returning `None` on signed 384-bit overflow.
    #[inline]
    pub fn from_u64_shl_signed(magnitude: u64, bits: u32, negative: bool) -> Option<Wide> {
        if magnitude == 0 {
            return Some(Wide::ZERO);
        }
        let sig_bits = u64::BITS - magnitude.leading_zeros();
        let high_bit = bits.saturating_add(sig_bits);
        if high_bit > Wide::BITS - 1 {
            // Note: `-2^383` would fit in signed two's complement iff `negative` and exact power of two,
            // matching `Wide::from_i128(magnitude).checked_shl(bits)` returning `None` first because
            // `checked_shl` checks signed positive capacity `< 2^383`.
            return None;
        }
        let mut limbs = [0_u64; 6];
        let w = (bits / 64) as usize;
        let r = bits % 64;
        if let Some(slot) = limbs.get_mut(w) {
            *slot = magnitude << r;
        }
        if r != 0
            && let Some(slot) = limbs.get_mut(w + 1)
        {
            *slot = magnitude >> (64 - r);
        }
        let value = Wide { limbs };
        if negative {
            value.checked_neg()
        } else {
            Some(value)
        }
    }

    /// Constructs a `Wide` from raw little-endian two's-complement 64-bit limbs.
    pub fn from_limbs(limbs: [u64; 6]) -> Wide {
        Wide { limbs }
    }

    /// Returns `true` if `self < 0`.
    #[inline]
    pub fn is_negative(self) -> bool {
        self.limbs[5] >> 63 == 1
    }

    /// Returns the sign of `self` (`Less`, `Equal`, or `Greater`).
    pub fn signum(self) -> Ordering {
        if self.is_negative() {
            Ordering::Less
        } else if self == Wide::ZERO {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    }

    /// Narrows `self` to `i128`, or `None` if out of range.
    #[inline]
    pub fn to_i128(self) -> Option<i128> {
        let low = u128::from(self.limbs[0]) | (u128::from(self.limbs[1]) << 64);
        let value = low as i128;
        let fill = (value >> 127) as u64;
        let diff = (self.limbs[2] ^ fill)
            | (self.limbs[3] ^ fill)
            | (self.limbs[4] ^ fill)
            | (self.limbs[5] ^ fill);
        (diff == 0).then_some(value)
    }

    /// Splits `self = whole * 2^128 + fraction` with `0 <= fraction < 2^128`, returning `None` if
    /// `whole` does not fit in `i128`.
    #[inline]
    pub fn split(self) -> Option<(i128, u128)> {
        let fraction = u128::from(self.limbs[0]) | (u128::from(self.limbs[1]) << 64);
        let whole = (u128::from(self.limbs[2]) | (u128::from(self.limbs[3]) << 64)) as i128;
        let fill = if whole < 0 { u64::MAX } else { 0 };

        (self.limbs[4] == fill && self.limbs[5] == fill).then_some((whole, fraction))
    }

    #[inline]
    fn as_i64_fast(self) -> Option<i64> {
        let v = self.limbs[0] as i64;
        let fill = (v >> 63) as u64;
        let diff = (self.limbs[1] ^ fill)
            | (self.limbs[2] ^ fill)
            | (self.limbs[3] ^ fill)
            | (self.limbs[4] ^ fill)
            | (self.limbs[5] ^ fill);
        (diff == 0).then_some(v)
    }

    /// Checked addition, returning `None` on signed 384-bit overflow.
    #[inline]
    pub fn checked_add(self, other: Wide) -> Option<Wide> {
        if let (Some(a), Some(b)) = (self.to_i128(), other.to_i128())
            && let Some(sum) = a.checked_add(b)
        {
            return Some(Wide::from_i128(sum));
        }
        let mut limbs = [0; 6];
        let mut carry = false;
        for ((out, a), b) in limbs.iter_mut().zip(self.limbs).zip(other.limbs) {
            let (sum, first) = a.overflowing_add(b);
            let (sum, second) = sum.overflowing_add(u64::from(carry));
            *out = sum;
            carry = first || second;
        }

        let sum = Wide { limbs };
        let mixed = self.is_negative() != other.is_negative();
        (mixed || sum.is_negative() == self.is_negative()).then_some(sum)
    }

    /// Checked negation, returning `None` for `-2^383`.
    #[inline]
    pub fn checked_neg(self) -> Option<Wide> {
        if let Some(a) = self.to_i128()
            && let Some(neg) = a.checked_neg()
        {
            return Some(Wide::from_i128(neg));
        }
        Wide {
            limbs: self.limbs.map(|limb| !limb),
        }
        .checked_add(Wide::ONE)
    }

    /// Checked subtraction, returning `None` on signed 384-bit overflow.
    #[inline]
    pub fn checked_sub(self, other: Wide) -> Option<Wide> {
        if let (Some(a), Some(b)) = (self.to_i128(), other.to_i128())
            && let Some(diff) = a.checked_sub(b)
        {
            return Some(Wide::from_i128(diff));
        }
        let mut limbs = [0; 6];
        let mut borrow = false;
        for ((out, a), b) in limbs.iter_mut().zip(self.limbs).zip(other.limbs) {
            let (diff, first) = a.overflowing_sub(b);
            let (diff, second) = diff.overflowing_sub(u64::from(borrow));
            *out = diff;
            borrow = first || second;
        }
        let diff = Wide { limbs };
        let mixed = self.is_negative() != other.is_negative();
        (!mixed || diff.is_negative() == self.is_negative()).then_some(diff)
    }

    /// Computes `self + (-1)^negative * magnitude * 2^shift`, returning `None` if either the
    /// shifted addend reaches `2^383` or the signed 384-bit sum overflows.
    #[inline]
    pub fn checked_add_u128_shl_signed(
        self,
        magnitude: u128,
        shift: u32,
        negative: bool,
    ) -> Option<Wide> {
        if magnitude == 0 {
            return Some(self);
        }
        let sig_bits = u128::BITS - magnitude.leading_zeros();
        if shift.saturating_add(sig_bits) > Wide::BITS - 1 {
            return None;
        }
        let w = (shift / 64) as usize;
        let r = shift % 64;
        let lo = magnitude as u64;
        let hi = (magnitude >> 64) as u64;
        let (t0, t1, t2) = if r == 0 {
            (lo, hi, 0)
        } else {
            (lo << r, (lo >> (64 - r)) | (hi << r), hi >> (64 - r))
        };
        let b_limbs = match w {
            0 => [t0, t1, t2, 0, 0, 0],
            1 => [0, t0, t1, t2, 0, 0],
            2 => [0, 0, t0, t1, t2, 0],
            3 => [0, 0, 0, t0, t1, t2],
            4 => [0, 0, 0, 0, t0, t1],
            _ => [0, 0, 0, 0, 0, t0],
        };
        let mut limbs = [0_u64; 6];
        if negative {
            let mut borrow = false;
            for ((out, a), b) in limbs.iter_mut().zip(self.limbs).zip(b_limbs) {
                let (diff, first) = a.overflowing_sub(b);
                let (diff, second) = diff.overflowing_sub(u64::from(borrow));
                *out = diff;
                borrow = first || second;
            }
            let diff = Wide { limbs };
            (!self.is_negative() || diff.is_negative()).then_some(diff)
        } else {
            let mut carry = false;
            for ((out, a), b) in limbs.iter_mut().zip(self.limbs).zip(b_limbs) {
                let (sum, first) = a.overflowing_add(b);
                let (sum, second) = sum.overflowing_add(u64::from(carry));
                *out = sum;
                carry = first || second;
            }
            let sum = Wide { limbs };
            (self.is_negative() || !sum.is_negative()).then_some(sum)
        }
    }

    /// Checked multiplication by an `i128` scalar, returning `None` on overflow.
    #[inline]
    pub fn checked_mul_i128(self, factor: i128) -> Option<Wide> {
        if factor == 0 {
            return Some(Wide::ZERO);
        }
        if factor == 1 {
            return (self.limbs != [0, 0, 0, 0, 0, 1_u64 << 63]).then_some(self);
        }
        if factor == -1 {
            return self.checked_neg();
        }
        let negative = self.is_negative() != (factor < 0);
        let magnitude = self.magnitude();
        let factor_abs = factor.unsigned_abs();
        if (factor_abs >> 64) == 0 {
            let d = u128::from(factor_abs as u64);
            let mut out = [0_u64; 6];
            let mut carry = 0_u128;
            for (dst, &limb) in out.iter_mut().zip(magnitude.iter()) {
                let prod = u128::from(limb) * d + carry;
                *dst = prod as u64;
                carry = prod >> 64;
            }
            if carry != 0 {
                return None;
            }
            return Wide::signed(out, negative);
        }
        let factor = [factor_abs as u64, (factor_abs >> 64) as u64];
        let used = magnitude
            .iter()
            .rposition(|&limb| limb != 0)
            .map_or(0, |at| at + 1);
        let digits = match factor {
            [_, 0] => 1,
            _ => 2,
        };
        let factor = factor.get(..digits)?;

        let mut product = [0_u64; 8];
        for (offset, &limb) in magnitude.iter().enumerate().take(used) {
            let mut carry: u128 = 0;
            for (step, &digit) in factor.iter().enumerate() {
                let slot = product.get_mut(offset + step)?;
                let total = u128::from(limb) * u128::from(digit) + u128::from(*slot) + carry;
                *slot = total as u64;
                carry = total >> 64;
            }
            *product.get_mut(offset + factor.len())? = carry as u64;
        }

        let [a, b, c, d, e, f, g, h] = product;
        if g != 0 || h != 0 {
            return None;
        }
        Wide::signed([a, b, c, d, e, f], negative)
    }

    /// Checked multiplication `self * other`, returning `None` on overflow.
    #[inline]
    pub fn checked_mul(self, other: Wide) -> Option<Wide> {
        if let (Some(a), Some(b)) = (self.as_i64_fast(), other.as_i64_fast()) {
            return Some(Wide::from_i128(i128::from(a) * i128::from(b)));
        }
        let negative = self.is_negative() != other.is_negative();
        let low = limb::Limbs::product_checked(self.magnitude(), other.magnitude())?;
        Wide::signed(low, negative)
    }

    /// Wrapping multiplication modulo `2^384`.
    pub fn wrapping_mul(self, other: Wide) -> Wide {
        Wide {
            limbs: limb::Limbs::product_low(self.limbs, other.limbs),
        }
    }

    /// Wrapping subtraction modulo `2^384`.
    pub fn wrapping_sub(self, other: Wide) -> Wide {
        Wide {
            limbs: limb::Limbs::subtract(self.limbs, other.limbs),
        }
    }

    /// Number of trailing zero bits (`384` for zero).
    #[inline]
    pub fn trailing_zeros(self) -> u32 {
        if self.limbs[0] != 0 {
            return self.limbs[0].trailing_zeros();
        }
        let mut zeros = 64;
        for limb in self.limbs.iter().skip(1) {
            if *limb != 0 {
                return zeros + limb.trailing_zeros();
            }
            zeros += 64;
        }
        zeros
    }

    /// Computes `gcd(|self|, |other|)` via the binary GCD algorithm, returning `None` if the
    /// result equals `2^383` (overflowing signed positive range).
    pub fn gcd(self, other: Wide) -> Option<Wide> {
        let (mut first, mut second) = (self.magnitude(), other.magnitude());
        let zeros = |limbs: [u64; 6]| Wide { limbs }.trailing_zeros();
        if zeros(first) == Wide::BITS {
            return Wide::signed(second, false);
        }
        if zeros(second) == Wide::BITS {
            return Wide::signed(first, false);
        }

        let twos = zeros(first).min(zeros(second));
        first = limb::Limbs::shift_right(first, zeros(first), 0);
        loop {
            second = limb::Limbs::shift_right(second, zeros(second), 0);
            if limb::Limbs::compare(first, second) == Ordering::Greater {
                std::mem::swap(&mut first, &mut second);
            }
            second = limb::Limbs::subtract(second, first);
            if zeros(second) == Wide::BITS {
                break;
            }
        }
        Wide::signed(limb::Limbs::shift_left(first, twos), false)
    }

    /// Checked left shift by `bits`, returning `None` if any significant bit would overflow.
    pub fn checked_shl(self, bits: u32) -> Option<Wide> {
        let magnitude = self.magnitude();
        if magnitude.iter().all(|&limb| limb == 0) {
            return Some(Wide::ZERO);
        }
        if bits >= limb::Limbs::leading_zeros(magnitude) {
            return None;
        }

        Wide::signed(limb::Limbs::shift_left(magnitude, bits), self.is_negative())
    }

    /// Arithmetic right shift computing `floor(self / 2^bits)`.
    #[inline]
    pub fn floor_shr(self, bits: u32) -> Wide {
        if bits == 0 {
            return self;
        }
        if bits < 128
            && let Some(v) = self.to_i128()
        {
            return Wide::from_i128(v >> bits);
        }
        let fill = if self.is_negative() { u64::MAX } else { 0 };

        Wide {
            limbs: limb::Limbs::shift_right(self.limbs, bits, fill),
        }
    }

    /// Computes `floor(self / divisor)` for `self >= 0` and `divisor > 0` by binary long division.
    pub fn divide(self, divisor: Wide) -> Option<Wide> {
        if self.is_negative() || divisor.signum() != Ordering::Greater {
            return None;
        }

        let mut quotient = [0_u64; 6];
        let mut remainder = [0_u64; 6];
        for bit in (0..Wide::BITS).rev() {
            remainder = limb::Limbs::shift_left(remainder, 1);
            remainder[0] |= limb::Limbs::bit(self.limbs, bit);
            if limb::Limbs::compare(remainder, divisor.limbs) != Ordering::Less {
                remainder = limb::Limbs::subtract(remainder, divisor.limbs);
                let limb = quotient.get_mut((bit / 64) as usize)?;
                *limb |= 1 << (bit % 64);
            }
        }

        Some(Wide { limbs: quotient })
    }

    /// Returns the little-endian unsigned 64-bit limbs of `|self|`.
    pub fn magnitude(self) -> [u64; 6] {
        if !self.is_negative() {
            return self.limbs;
        }

        let mut limbs = self.limbs.map(|limb| !limb);
        for limb in &mut limbs {
            let (next, carry) = limb.overflowing_add(1);
            *limb = next;
            if !carry {
                break;
            }
        }
        limbs
    }

    /// Returns a floating-point approximation of `self` (for display or steering only).
    pub fn approximate(self) -> f64 {
        // 2^64.
        const LIMB: f64 = f64::from_bits(0x43F0_0000_0000_0000);
        let magnitude = self
            .magnitude()
            .iter()
            .rev()
            .fold(0.0, |total, &limb| total * LIMB + limb as f64);

        if self.is_negative() {
            -magnitude
        } else {
            magnitude
        }
    }

    // Whether the value lies in [-2^382, 2^382), where adding any i128 cannot overflow.
    fn has_headroom(self) -> bool {
        matches!(self.limbs[5] >> 62, 0 | 3)
    }

    fn signed(magnitude: [u64; 6], negative: bool) -> Option<Wide> {
        let value = Wide { limbs: magnitude };

        match (value.is_negative(), negative) {
            (true, _) => None,
            (false, true) => value.checked_neg(),
            (false, false) => Some(value),
        }
    }
}

impl Total {
    /// Zero accumulator.
    pub const ZERO: Total = Total {
        settled: Wide::ZERO,
        pending: 0,
    };

    /// Adds an `i128` term in place, returning `None` on 384-bit overflow.
    #[inline(always)]
    pub fn add(&mut self, term: i128) -> Option<()> {
        if self.settled.has_headroom()
            && let Some(pending) = self.pending.checked_add(term)
        {
            self.pending = pending;
            return Some(());
        }
        self.carry(term)
    }

    /// Adds a 384-bit [`Wide`] term in place, returning `None` on 384-bit overflow.
    pub fn add_wide(&mut self, term: Wide) -> Option<()> {
        self.settled = self.value()?.checked_add(term)?;
        self.pending = 0;
        Some(())
    }

    /// Finalizes the accumulated 384-bit total, returning `None` on overflow.
    pub fn value(self) -> Option<Wide> {
        if self.pending == 0 {
            return Some(self.settled);
        }
        self.settled.checked_add(Wide::from_i128(self.pending))
    }

    #[cold]
    #[inline(never)]
    fn carry(&mut self, term: i128) -> Option<()> {
        self.add_wide(Wide::from_i128(term))
    }
}

impl Narrow {
    /// Computes `a * b` in `i128`, returning `None` on overflow.
    #[inline(always)]
    pub fn product(a: i64, b: i128) -> Option<i128> {
        let high = (b >> 64) as i64;
        let low = b as u64;
        let upper = i128::from(a) * i128::from(high);

        match i64::try_from(upper) {
            Ok(upper) => (i128::from(upper) << 64).checked_add(i128::from(a) * i128::from(low)),
            Err(_) => Narrow::general(a, b),
        }
    }

    #[cold]
    #[inline(never)]
    fn general(a: i64, b: i128) -> Option<i128> {
        i128::from(a).checked_mul(b)
    }
}

#[cfg(test)]
mod tests;
