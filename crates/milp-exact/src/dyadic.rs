//! Dyadic numbers (`mantissa * 2^exponent`) and exact binary-float decoding.
//!
//! Every finite `f64` is a [`Dyadic`]: an odd signed integer times a power of two (with zero
//! represented canonically as `0 * 2^0`). A slice of dyadic values shares a common integer scale
//! by shifting alone, with no greatest common divisor computation.
//!
//! This module belongs to the zero-dependency default tier so every downstream crate shares one
//! exact `f64` decomposition without enabling arbitrary-precision arithmetic.

use crate::wide::Wide;

/// Stored significand bits of an `f64`, without the implicit leading one.
pub(crate) const FRACTION_BITS: u32 = 52;
/// Exponent of the smallest positive subnormal `f64`.
pub(crate) const LEAST_EXPONENT: i32 = -1074;

/// Exact value `mantissa * 2^exponent`, with an odd mantissa or canonical zero (`0 * 2^0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dyadic {
    mantissa: i64,
    exponent: i32,
}

impl Dyadic {
    /// Canonical zero (`0 * 2^0`).
    pub const ZERO: Self = Self {
        mantissa: 0,
        exponent: 0,
    };

    /// Constructs a normalized dyadic value, or `None` if removing trailing powers of two
    /// overflows `i32` exponent range.
    #[must_use]
    pub const fn new(mantissa: i64, exponent: i32) -> Option<Self> {
        if mantissa == 0 {
            return Some(Self::ZERO);
        }
        let zeros = mantissa.trailing_zeros();
        let Some(norm_exp) = exponent.checked_add_unsigned(zeros) else {
            return None;
        };
        Some(Self {
            mantissa: mantissa >> zeros,
            exponent: norm_exp,
        })
    }

    /// Converts an `i64` into its canonical [`Dyadic`] representation.
    #[must_use]
    pub const fn from_i64(value: i64) -> Self {
        if value == 0 {
            return Self::ZERO;
        }
        let zeros = value.trailing_zeros();
        let [b0, b1, b2, b3] = zeros.to_le_bytes();
        Self {
            mantissa: value >> zeros,
            exponent: i32::from_le_bytes([b0, b1, b2, b3]),
        }
    }

    /// Decodes a finite `f64` exactly, returning `None` for infinities and NaNs.
    #[must_use]
    #[expect(
        clippy::disallowed_methods,
        reason = "canonical IEEE-754 f64 decoder in milp-exact::dyadic"
    )]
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
            return Some(Self::ZERO);
        }
        let zeros = magnitude.trailing_zeros();
        let odd = i64::try_from(magnitude >> zeros).ok()?;
        Some(Self {
            mantissa: if value.is_sign_negative() { -odd } else { odd },
            exponent: exponent.checked_add_unsigned(zeros)?,
        })
    }

    /// Returns the odd mantissa, or `0` for [`Self::ZERO`].
    #[must_use]
    pub const fn mantissa(self) -> i64 {
        self.mantissa
    }

    /// Returns the base-2 exponent scaling the mantissa.
    #[must_use]
    pub const fn exponent(self) -> i32 {
        self.exponent
    }

    /// Returns `true` when this value is zero.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.mantissa == 0
    }

    /// Least shift `s` such that every value times `2^s` is an integer.
    #[must_use]
    pub fn common_shift(values: &[Self]) -> u32 {
        values
            .iter()
            .map(|value| value.exponent.min(0).unsigned_abs())
            .max()
            .unwrap_or(0)
    }

    /// Returns `self * 2^shift` as `i128`, or `None` if non-integral or out of range.
    #[must_use]
    pub fn scaled_i128(self, shift: u32) -> Option<i128> {
        if self.is_zero() {
            return Some(0);
        }
        let exponent = i64::from(self.exponent) + i64::from(shift);
        let bits = u32::try_from(exponent).ok()?;
        if bits >= i128::BITS {
            return None;
        }
        let base = i128::from(self.mantissa);
        let shifted = base << bits;
        ((shifted >> bits) == base).then_some(shifted)
    }

    /// Returns `self * 2^shift` as [`Wide`], or `None` if non-integral or out of range.
    #[must_use]
    pub fn scaled_wide(self, shift: u32) -> Option<Wide> {
        if self.is_zero() {
            return Some(Wide::ZERO);
        }
        let exponent = i64::from(self.exponent) + i64::from(shift);
        let bits = u32::try_from(exponent).ok()?;
        Wide::from_i64(self.mantissa).shl(bits)
    }

    /// Returns `self * 2^shift`, or `None` when that is not an integer.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    #[must_use]
    pub fn scaled(self, shift: u32) -> Option<num_bigint::BigInt> {
        if self.is_zero() {
            return Some(num_bigint::BigInt::from(0));
        }
        let exponent = i64::from(self.exponent) + i64::from(shift);
        u64::try_from(exponent)
            .ok()
            .map(|bits| num_bigint::BigInt::from(self.mantissa) << bits)
    }
}

/// Returns `floor(log2(|value|))` for nonzero `value`, or `None` when `value == 0`.
#[must_use]
pub const fn floor_log2_i64(value: i64) -> Option<i32> {
    let Some(mag) = value.unsigned_abs().checked_ilog2() else {
        return None;
    };
    let [b0, b1, b2, b3] = mag.to_le_bytes();
    Some(i32::from_le_bytes([b0, b1, b2, b3]))
}

/// Returns the base-2 exponent `e` such that `|value| * 2^-e` lies in `[1, 2)`,
/// or `None` when `value` is zero or non-finite.
#[must_use]
pub fn f64_norm_exp(value: f64) -> Option<i32> {
    let dyadic = Dyadic::from_f64(value)?;
    let bit_pos = floor_log2_i64(dyadic.mantissa())?;
    dyadic.exponent().checked_add(bit_pos)
}

/// Constructs an exact normal power of two `2^exp` for `-1022 <= exp <= 1023`.
#[expect(
    clippy::disallowed_methods,
    reason = "canonical IEEE-754 power-of-two exponent builder in milp-exact::dyadic"
)]
fn normal_pow2(exp: i32) -> f64 {
    let biased = if exp >= 0 {
        1_023_u64.saturating_add(u64::from(exp.unsigned_abs()))
    } else {
        1_023_u64.saturating_sub(u64::from(exp.unsigned_abs()))
    };
    f64::from_bits(biased << FRACTION_BITS)
}

/// Multiplies `value` by exact power of two `2^exp` via IEEE-754 exponent construction.
///
/// Returns `value` unchanged when `exp == 0`, `value` is non-finite, or `value` is zero.
/// Exits early once the product overflows to infinity or underflows to zero so extreme
/// exponents complete in constant time.
#[must_use]
pub fn mul_pow2(value: f64, mut exp: i32) -> f64 {
    if exp == 0 || !value.is_finite() || value.abs().total_cmp(&0.0).is_eq() {
        return value;
    }
    let mut out = value;
    while exp > 1_023 {
        out *= normal_pow2(1_023);
        if !out.is_finite() {
            return out;
        }
        exp -= 1_023;
    }
    while exp < -1_022 {
        out *= normal_pow2(-1_022);
        if out.abs().total_cmp(&0.0).is_eq() {
            return out;
        }
        exp += 1_022;
    }
    out * normal_pow2(exp)
}

#[cfg(feature = "bigint")]
impl crate::rational::Rational {
    /// Nearest `f64`, with ties to even; values past the finite range become infinite.
    ///
    /// The result is generally inexact, so it must never feed a feasibility, bound, or certificate
    /// decision.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        if let Some((num, den)) = self.small_ratio() {
            // The quotient of two exact floats is rounded only once.
            if let (Some(numerator), Some(denominator)) = (exact_f64(num), exact_f64(den)) {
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
#[cfg(feature = "bigint")]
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
#[cfg(feature = "bigint")]
#[expect(
    clippy::disallowed_methods,
    reason = "canonical IEEE-754 Rational-to-f64 encoder in milp-exact::dyadic"
)]
fn nearest(numerator: &num_bigint::BigUint, denominator: &num_bigint::BigUint) -> f64 {
    let bits = |value: &num_bigint::BigUint| {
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
    let quotient =
        crate::integer::word::join(low, high) | u128::from(remainder != num_bigint::BigUint::ZERO);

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
    let mantissa = crate::integer::word::low(quotient >> dropped);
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

#[cfg(test)]
mod tests;
