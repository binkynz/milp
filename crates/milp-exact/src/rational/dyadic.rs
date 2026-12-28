//! Powers of two and binary floats.
//!
//! Every finite `f64` is a [`Dyadic`]: an integer times a power of two. A row of them reaches a
//! common integer scale by shifting alone, without a greatest common divisor. Conversion from a
//! float is exact; conversion to one rounds and is meant for reporting and steering only.

use num_bigint::{BigInt, BigUint};

use super::{Error, Rational, Repr};
use crate::integer::word;

/// Stored significand bits of an `f64`, without the implicit leading one.
const FRACTION_BITS: u32 = 52;
/// Exponent of the smallest positive `f64`.
const LEAST_EXPONENT: i32 = -1074;

/// The exact value `mantissa * 2^exponent`, with an odd mantissa or zero as `0 * 2^0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dyadic {
    mantissa: i64,
    exponent: i32,
}

impl Dyadic {
    /// Decodes a float exactly, or returns `None` when it is not finite.
    #[must_use]
    pub fn from_f64(value: f64) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let bits = value.to_bits();
        let fraction = bits & ((1 << FRACTION_BITS) - 1);
        let field = i32::try_from((bits >> FRACTION_BITS) & 0x7FF).ok()?;
        let (magnitude, exponent) = if field == 0 {
            (fraction, LEAST_EXPONENT)
        } else {
            (fraction | (1 << FRACTION_BITS), LEAST_EXPONENT + field - 1)
        };
        if magnitude == 0 {
            return Some(Self {
                mantissa: 0,
                exponent: 0,
            });
        }
        let zeros = magnitude.trailing_zeros();
        let odd = i64::try_from(magnitude >> zeros).ok()?;
        Some(Self {
            mantissa: if value.is_sign_negative() { -odd } else { odd },
            exponent: exponent.checked_add_unsigned(zeros)?,
        })
    }

    /// The odd mantissa, or zero.
    #[must_use]
    pub const fn mantissa(self) -> i64 {
        self.mantissa
    }

    /// The power of two that scales the mantissa.
    #[must_use]
    pub const fn exponent(self) -> i32 {
        self.exponent
    }

    /// Least `shift` for which every value times `2^shift` is an integer.
    #[must_use]
    pub fn common_shift(values: &[Self]) -> u32 {
        values
            .iter()
            .map(|value| value.exponent.min(0).unsigned_abs())
            .max()
            .unwrap_or(0)
    }

    /// Returns `self * 2^shift`, or `None` when that is not an integer.
    #[must_use]
    pub fn scaled(self, shift: u32) -> Option<BigInt> {
        let exponent = i64::from(self.exponent) + i64::from(shift);
        u64::try_from(exponent)
            .ok()
            .map(|bits| BigInt::from(self.mantissa) << bits)
    }
}

impl From<Dyadic> for Rational {
    fn from(value: Dyadic) -> Self {
        Self::from_dyadic(BigInt::from(value.mantissa), value.exponent)
    }
}

impl Rational {
    /// The value `mantissa * 2^exponent`, reduced by shifting alone.
    #[must_use]
    pub fn from_dyadic(mantissa: BigInt, exponent: i32) -> Self {
        let bits = u64::from(exponent.unsigned_abs());
        if exponent >= 0 {
            return Self::from(mantissa << bits);
        }
        let Some(zeros) = mantissa.trailing_zeros() else {
            return Self::ZERO;
        };
        let shared = zeros.min(bits);
        Self::from_reduced(mantissa >> shared, BigInt::from(1) << (bits - shared))
    }

    /// Returns `self * 2^exponent`.
    #[must_use]
    pub fn mul_pow2(&self, exponent: i32) -> Self {
        self * Self::from_dyadic(BigInt::from(1), exponent)
    }

    /// Converts a float to exactly the value it represents.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotFinite`] for an infinity or a NaN.
    pub fn from_f64_exact(value: f64) -> Result<Self, Error> {
        Dyadic::from_f64(value)
            .map(Self::from)
            .ok_or(Error::NotFinite)
    }

    /// Nearest `f64`, with ties to even; values past the finite range become infinite.
    ///
    /// The result is generally inexact, so it must never feed a feasibility, bound, or certificate
    /// decision.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        if let Repr::Small(ratio) = &self.repr {
            // The quotient of two exact floats is rounded only once.
            if let (Some(numerator), Some(denominator)) = (
                exact_f64(*ratio.numerator()),
                exact_f64(*ratio.denominator()),
            ) {
                return numerator / denominator;
            }
        }
        let ratio = self.to_big();
        let rounded = nearest(
            ratio.numerator().magnitude(),
            ratio.denominator().magnitude(),
        );
        if self.is_negative() {
            -rounded
        } else {
            rounded
        }
    }
}

/// Converts an integer of at most 53 bits, or returns `None`.
fn exact_f64(value: i128) -> Option<f64> {
    let magnitude = u64::try_from(value.unsigned_abs()).ok()?;
    if magnitude >> (FRACTION_BITS + 1) != 0 {
        return None;
    }
    let high = u32::try_from(magnitude >> 32).ok()?;
    let low = u32::try_from(magnitude & 0xFFFF_FFFF).ok()?;
    let float = f64::from(high) * 4_294_967_296.0 + f64::from(low);
    Some(if value < 0 { -float } else { float })
}

/// Nearest `f64` to a quotient of positive integers, with ties to even.
fn nearest(numerator: &BigUint, denominator: &BigUint) -> f64 {
    let bits = |value: &BigUint| {
        let raw = value.bits();
        if raw > i64::MAX.unsigned_abs() {
            i64::MAX
        } else {
            i64::from_le_bytes(raw.to_le_bytes())
        }
    };
    // The quotient lies strictly between `2^(gap - 1)` and `2^(gap + 1)`.
    let gap = bits(numerator) - bits(denominator);
    if gap > 1024 {
        return f64::INFINITY;
    }
    if gap < i64::from(LEAST_EXPONENT) - 1 {
        return 0.0;
    }
    // Scale so that the integer quotient has 66 or 67 bits, more than any rounding consults.
    let shift = 66 - gap;
    let amount = shift.unsigned_abs();
    let (quotient, remainder) = if shift >= 0 {
        num_integer::Integer::div_rem(&(numerator << amount), denominator)
    } else {
        num_integer::Integer::div_rem(numerator, &(denominator << amount))
    };
    let mut digits = quotient.iter_u64_digits();
    let (low, high) = (digits.next().unwrap_or(0), digits.next().unwrap_or(0));
    // A nonzero remainder only matters for breaking ties, so it can live in the lowest bit.
    let quotient = word::join(low, high) | u128::from(remainder != BigUint::ZERO);

    let length = u128::BITS - quotient.leading_zeros();
    let leading = i64::from(length) - 1 - shift;
    if leading > 1023 {
        return f64::INFINITY;
    }
    // Subnormal results keep fewer than 53 bits, and a negative count means less than half of the
    // smallest one.
    let kept = (leading - i64::from(LEAST_EXPONENT) + 1).min(i64::from(FRACTION_BITS) + 1);
    let Ok(kept) = u32::try_from(kept) else {
        return 0.0;
    };
    let dropped = length - kept;
    let mantissa = word::low(quotient >> dropped);
    let tail = quotient & ((1 << dropped) - 1);
    let half = 1 << (dropped - 1);
    let round_up = tail > half || (tail == half && mantissa & 1 == 1);
    // The implicit leading bit of a normal mantissa adds one to the exponent field, and a mantissa
    // that rounds up to the next power of two carries into it correctly.
    let field = if leading < -1022 {
        0
    } else {
        (leading + 1022).unsigned_abs()
    };
    f64::from_bits((field << FRACTION_BITS) + mantissa + u64::from(round_up))
}
