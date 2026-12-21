//! Exact dyadic floating-point decoding (`mantissa * 2^exponent`) and shift-based conversion.

use num_traits::{One as _, Zero as _};

/// Exact dyadic representation `mantissa * 2^exponent` of a finite `f64`, with `0` encoded as
/// `(0, 0)` and every nonzero `mantissa` odd (`|mantissa| < 2^53`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dyadic {
    /// Odd signed significand (or `0` for zero).
    pub mantissa: i64,
    /// Binary exponent such that the exact value is `mantissa * 2^exponent`.
    pub exponent: i32,
}

impl Dyadic {
    /// Decodes a finite `f64` into its exact dyadic form, returning `None` for NaN or infinity.
    pub fn from_float(value: f64) -> Option<Dyadic> {
        if !value.is_finite() {
            return None;
        }
        if value == 0.0 {
            return Some(Dyadic {
                mantissa: 0,
                exponent: 0,
            });
        }
        let bits = value.to_bits();
        let negative = (bits >> 63) != 0;
        let biased = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1_u64 << 52) - 1);
        let (mut mant, mut exp) = if biased == 0 {
            (frac, -1074_i32)
        } else {
            (frac | (1_u64 << 52), biased - 1075_i32)
        };
        let tz = mant.trailing_zeros();
        mant >>= tz;
        exp += tz as i32;
        let signed = i64::try_from(mant).ok()?;
        let mantissa = if negative { -signed } else { signed };

        Some(Dyadic {
            mantissa,
            exponent: exp,
        })
    }

    /// Decodes a slice of `f64` values into exact dyadics, returning `None` if any value is
    /// non-finite.
    pub fn floats(values: &[f64]) -> Option<Vec<Dyadic>> {
        values.iter().map(|&v| Dyadic::from_float(v)).collect()
    }

    /// Returns the minimum non-negative shift `s` such that every value in `values` becomes an
    /// integer after multiplying by `2^s`.
    pub fn common_shift(values: &[Dyadic]) -> u32 {
        values
            .iter()
            .filter(|d| d.mantissa != 0 && d.exponent < 0)
            .map(|d| d.exponent.unsigned_abs())
            .max()
            .unwrap_or(0)
    }

    /// Computes exact `self * 2^shift`, returning `None` when nonzero `self.exponent + shift < 0`
    /// or the resulting shift exceeds `u32::MAX`.
    pub fn scaled_to(self, shift: u32) -> Option<num_bigint::BigInt> {
        if self.mantissa == 0 {
            return Some(num_bigint::BigInt::zero());
        }
        let net = i64::from(self.exponent) + i64::from(shift);
        if net < 0 {
            return None;
        }
        let left = u32::try_from(net).ok()?;
        if left == 0 {
            Some(num_bigint::BigInt::from(self.mantissa))
        } else {
            Some(num_bigint::BigInt::from(self.mantissa) << left)
        }
    }

    /// Forms reduced `num / 2^shift` by bit shifting without Euclidean GCD.
    pub fn from_bigint_shifted(num: num_bigint::BigInt, shift: u32) -> num_rational::BigRational {
        if num.is_zero() {
            return num_rational::BigRational::zero();
        }
        if shift == 0 {
            return num_rational::BigRational::from_integer(num);
        }
        let tz = num.trailing_zeros().unwrap_or(0).min(u64::from(shift)) as u32;
        let reduced_num = if tz > 0 { num >> tz } else { num };
        let reduced_shift = shift - tz;
        if reduced_shift == 0 {
            num_rational::BigRational::from_integer(reduced_num)
        } else {
            num_rational::BigRational::new_raw(
                reduced_num,
                num_bigint::BigInt::one() << reduced_shift,
            )
        }
    }

    /// Converts this dyadic value into an exact reduced [`num_rational::BigRational`].
    pub fn to_rational(self) -> num_rational::BigRational {
        if self.mantissa == 0 {
            return num_rational::BigRational::zero();
        }
        if self.exponent >= 0 {
            num_rational::BigRational::from_integer(
                num_bigint::BigInt::from(self.mantissa) << self.exponent.unsigned_abs(),
            )
        } else {
            num_rational::BigRational::new_raw(
                num_bigint::BigInt::from(self.mantissa),
                num_bigint::BigInt::one() << self.exponent.unsigned_abs(),
            )
        }
    }

    /// Computes exact `self - bound` as `(numerator, shift)` representing `numerator / 2^shift`.
    pub fn sub_i64(self, bound: i64) -> (num_bigint::BigInt, u32) {
        if self.mantissa == 0 {
            return (num_bigint::BigInt::from(-i128::from(bound)), 0);
        }
        if self.exponent >= 0 {
            let left = self.exponent.unsigned_abs();
            let val = if left <= 60
                && let Some(shifted) = i128::from(self.mantissa).checked_shl(left)
                && let Some(diff) = shifted.checked_sub(i128::from(bound))
            {
                num_bigint::BigInt::from(diff)
            } else {
                (num_bigint::BigInt::from(self.mantissa) << left) - num_bigint::BigInt::from(bound)
            };
            return (val, 0);
        }
        let shift = self.exponent.unsigned_abs();
        let val = if shift <= 60
            && let Some(bound_shifted) = i128::from(bound).checked_shl(shift)
            && let Some(diff) = i128::from(self.mantissa).checked_sub(bound_shifted)
        {
            num_bigint::BigInt::from(diff)
        } else {
            num_bigint::BigInt::from(self.mantissa) - (num_bigint::BigInt::from(bound) << shift)
        };
        (val, shift)
    }

    /// Exact test of `abs_num / 2^shift > 2^exponent / factor` for `abs_num >= 0` and `factor > 0`.
    pub fn exceeds_scaled_unit(
        abs_num: &num_bigint::BigInt,
        shift: u32,
        factor: u64,
        exponent: i32,
    ) -> bool {
        if abs_num.is_zero() {
            return false;
        }
        let k = i64::from(shift) + i64::from(exponent);
        if k < 0 {
            return true;
        }
        let ku = k as u64;
        let factor_bits = u64::from(64 - factor.leading_zeros());
        let a_bits = abs_num.bits();
        if a_bits.saturating_add(factor_bits) <= ku {
            return false;
        }
        if a_bits.saturating_add(factor_bits) >= ku.saturating_add(3) {
            return true;
        }
        let lhs = abs_num * factor;
        let bits = lhs.bits();
        if bits <= ku {
            false
        } else if bits > ku + 1 {
            true
        } else {
            lhs.trailing_zeros() != Some(ku)
        }
    }
}
