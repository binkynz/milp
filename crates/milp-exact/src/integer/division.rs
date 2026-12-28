//! Exact division from the low end, by multiplying with an inverse modulo a power of two.
//!
//! For an odd divisor `d` and a numerator `n = q * d` with `0 <= q < 2^k`, the quotient is
//! `n * d^-1 mod 2^k`. The inverse comes from Newton (Hensel) lifting, which doubles its precision
//! per step, and only as many bits are computed as the quotient can have. Factors of two are
//! shifted out first. Every candidate is multiplied back, so a numerator that is not a multiple is
//! always refused.
//!
//! # References
//!
//! - T. Jebelean (1993), "An algorithm for exact division", *Journal of Symbolic Computation*
//!   15(2):169-180.

use super::{Integer, word};

/// Bits of the inverse obtained from single-word arithmetic; fits a non-negative `i64`.
const SEED_BITS: u32 = 62;

/// One-off exact division.
#[derive(Clone, Copy, Debug)]
pub struct Division;

/// A divisor prepared for repeated exact divisions.
#[derive(Clone, Copy, Debug)]
pub struct Divisor<I> {
    twos: u32,
    odd: I,
    odd_bits: u32,
    is_negative: bool,
    inverse: I,
    precision: u32,
}

impl Division {
    /// Returns `numerator / divisor`, or `None` when the division is not exact, the divisor is
    /// zero, or the quotient is out of range.
    #[must_use]
    pub fn exact<I: Integer>(numerator: &I, divisor: &I) -> Option<I> {
        let quotient_bits = numerator
            .bit_length()
            .saturating_sub(divisor.bit_length())
            .saturating_add(1);
        Divisor::new(divisor, quotient_bits)?.exact(numerator)
    }
}

impl<I: Integer> Divisor<I> {
    /// Prepares `divisor` for quotients of up to about `quotient_bits` bits, or returns `None` for
    /// zero.
    ///
    /// The bit count only decides how much work is done up front: longer quotients are still
    /// correct, but refine the inverse again on each call.
    #[must_use]
    pub fn new(divisor: &I, quotient_bits: u32) -> Option<Self> {
        let twos = divisor.trailing_zeros()?;
        let shifted = divisor.shr(twos);
        let is_negative = shifted.is_negative();
        let odd = shifted.checked_abs()?;
        let odd_bits = odd.bit_length();
        let seed = word::inverse(odd.low_u64()) & ((1 << SEED_BITS) - 1);
        let seed = I::from_i64(i64::try_from(seed).ok()?);
        // Dividing by a power of two never consults the inverse.
        let target = if odd_bits == 1 { 0 } else { quotient_bits };
        let (inverse, precision) = refine(&odd, seed, SEED_BITS, target);
        Some(Self {
            twos,
            odd,
            odd_bits,
            is_negative,
            inverse,
            precision,
        })
    }

    /// Returns `numerator / divisor`, or `None` when the division is not exact or the quotient is
    /// out of range.
    #[must_use]
    pub fn exact(&self, numerator: &I) -> Option<I> {
        let Some(twos) = numerator.trailing_zeros() else {
            return Some(I::zero());
        };
        if twos < self.twos {
            return None;
        }
        let shifted = numerator.shr(self.twos);
        if self.odd_bits == 1 {
            return if self.is_negative {
                shifted.checked_neg()
            } else {
                Some(shifted)
            };
        }
        // Only the most negative value has no magnitude, and no odd divisor above one divides it.
        let magnitude = shifted.checked_abs()?;
        let bits = magnitude.bit_length().checked_sub(self.odd_bits)? + 1;
        let quotient = if bits <= self.precision {
            magnitude.mul_low(&self.inverse, bits)?
        } else {
            let (inverse, precision) =
                refine(&self.odd, self.inverse.clone(), self.precision, bits);
            if precision < bits {
                return None;
            }
            magnitude.mul_low(&inverse, bits)?
        };
        if quotient.checked_mul(&self.odd)? != magnitude {
            return None;
        }
        if shifted.is_negative() == self.is_negative {
            Some(quotient)
        } else {
            quotient.checked_neg()
        }
    }
}

/// Lifts `inverse` from `precision` bits towards `target` bits, stopping early where the next step
/// would not fit the integer type, and returns it with the precision reached.
fn refine<I: Integer>(odd: &I, inverse: I, precision: u32, target: u32) -> (I, u32) {
    let (mut inverse, mut precision) = (inverse, precision);
    while precision < target {
        let bits = precision.saturating_mul(2).min(target);
        let Some(refined) = newton_step(odd, &inverse, bits) else {
            break;
        };
        (inverse, precision) = (refined, bits);
    }
    (inverse, precision)
}

/// Computes `inverse * (2 - odd * inverse) mod 2^bits`.
fn newton_step<I: Integer>(odd: &I, inverse: &I, bits: u32) -> Option<I> {
    let product = odd.mul_low(inverse, bits)?;
    let correction = I::from_i64(2).checked_sub(&product)?;
    inverse.mul_low(&correction, bits)
}
