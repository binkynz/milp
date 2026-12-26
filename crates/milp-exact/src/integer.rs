//! Checked fixed-width integer traits, Jebelean exact division, and lowest-terms fractions.
//!
//! Exact division follows Tudor Jebelean (1993), "An algorithm for exact division", Journal of
//! Symbolic Computation 15(2):169-180, inverting the odd divisor modulo a power of two via Newton
//! iteration. Local variations use single-limb 64-bit fast paths, active-width truncated inverses
//! on the 3,584-bit correction integer, and division-free Mersenne-61 verification for Bareiss
//! elimination steps.

#[cfg(feature = "bigint")]
mod bigint;
mod division;
pub(crate) mod mersenne;

use std::cmp::Ordering;
use std::fmt;

#[cfg(feature = "bigint")]
#[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
pub use self::bigint::{bigint_floor_div, gcd_bigint, lcm_bigint};
pub use self::mersenne::{MERSENNE_61, mul_mod_mersenne};
use crate::wide;

/// Computes `gcd(a, b)` for `u32` via the binary GCD algorithm.
#[inline]
pub const fn gcd_u32(a: u32, b: u32) -> u32 {
    gcd_u64(a as u64, b as u64) as u32
}

macro_rules! binary_gcd {
    ($a:ident, $b:ident) => {{
        if $a == 0 {
            return $b;
        }
        if $b == 0 {
            return $a;
        }
        let shift = ($a | $b).trailing_zeros();
        $a >>= $a.trailing_zeros();
        loop {
            $b >>= $b.trailing_zeros();
            if $a > $b {
                let tmp = $a;
                $a = $b;
                $b = tmp;
            }
            $b -= $a;
            if $b == 0 {
                return $a << shift;
            }
        }
    }};
}

/// Computes `gcd(a, b)` via the binary GCD algorithm.
#[inline]
pub const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    binary_gcd!(a, b)
}

/// Computes `gcd(a, b)` for `u128` via the binary GCD algorithm, in 64-bit words when both fit.
#[inline]
pub const fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if (a | b) >> 64 == 0 {
        return gcd_u64(a as u64, b as u64) as u128;
    }
    binary_gcd!(a, b)
}

/// Computes `gcd(|a|, |b|)` as a non-negative `u64` (avoiding overflow on `i64::MIN`).
#[inline]
pub const fn gcd_i64(a: i64, b: i64) -> u64 {
    gcd_u64(a.unsigned_abs(), b.unsigned_abs())
}

/// Computes `gcd(|a|, |b|)` as a non-negative `u128` (avoiding overflow on `i128::MIN`).
#[inline]
pub const fn gcd_i128(a: i128, b: i128) -> u128 {
    gcd_u128(a.unsigned_abs(), b.unsigned_abs())
}

/// Computes the non-negative `gcd` of the magnitudes of `values` (`0` when all are zero), stopping
/// once it reaches `1`.
#[inline]
pub fn gcd_all_i128(values: impl IntoIterator<Item = i128>) -> u128 {
    let mut gcd = 0;
    for value in values {
        gcd = gcd_u128(gcd, value.unsigned_abs());
        if gcd == 1 {
            break;
        }
    }
    gcd
}

/// Computes `lcm(a, b)` (`0` if either operand is `0`), or `None` on overflow.
#[inline]
pub const fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if b == 1 || a == b {
        return Some(a);
    }
    if a == 1 {
        return Some(b);
    }
    // `a != b`, so the divisor is positive.
    (a / gcd_u128(a, b)).checked_mul(b)
}

/// Computes `lcm(|a|, |b|)` as a non-negative `i128`, or `None` on overflow.
#[inline]
pub fn lcm_i128(a: i128, b: i128) -> Option<i128> {
    i128::try_from(lcm_u128(a.unsigned_abs(), b.unsigned_abs())?).ok()
}

/// Computes the multiplicative inverse of an odd `u64` modulo `2^64` via five Newton steps.
#[inline]
pub fn inv_mod_2_64(odd: u64) -> u64 {
    let mut inv = odd;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2_u64.wrapping_sub(odd.wrapping_mul(inv)));
    }
    inv
}

/// A signed two's-complement-range integer of `BITS` bits whose fallible operations return `None`
/// on overflow.
pub trait Integer: Copy + fmt::Debug + Eq + Ord {
    /// Bit width of the integer representation.
    const BITS: u32;
    /// Additive identity (`0`).
    const ZERO: Self;
    /// Multiplicative identity (`1`).
    const ONE: Self;
    /// Marks the wide correction-only integer, whose kernels use Hadamard bounds and shortened
    /// modular inverses.
    const CORRECTION_ONLY: bool;
    /// Comparable key ordering values by magnitude.
    type Key: Ord;

    /// Converts a signed 128-bit integer without loss.
    fn from_i128(value: i128) -> Self;
    /// Widens a 384-bit [`wide::Wide`] integer without loss.
    fn from_wide(value: wide::Wide) -> Self;
    /// Narrows to a 384-bit [`wide::Wide`] integer, or `None` if out of range.
    fn narrow(&self) -> Option<wide::Wide>;
    /// Narrows to `i128`, or `None` if out of range.
    fn to_i128(&self) -> Option<i128>;
    /// Returns `true` if `self < 0`.
    fn is_negative(&self) -> bool;
    /// Returns the sign of `self` (`Less`, `Equal`, or `Greater`).
    fn signum(&self) -> Ordering;
    /// Checked addition, returning `None` on overflow.
    fn checked_add(&self, other: &Self) -> Option<Self>;
    /// Checked subtraction, returning `None` on overflow.
    fn checked_sub(&self, other: &Self) -> Option<Self>;
    /// Checked negation, returning `None` on overflow.
    fn checked_neg(&self) -> Option<Self>;
    /// Checked multiplication, returning `None` on overflow.
    fn checked_mul(&self, other: &Self) -> Option<Self>;
    /// Checked multiplication by an `i128` scalar, returning `None` on overflow.
    fn checked_mul_i128(&self, factor: i128) -> Option<Self>;
    /// Checked left shift by `bits`, returning `None` on overflow.
    fn checked_shl(&self, bits: u32) -> Option<Self>;
    /// Wrapping multiplication modulo `2^BITS`.
    fn wrapping_mul(&self, other: &Self) -> Self;
    /// Returns `(self * other) mod 2^bits` in `[0, 2^bits)` for `bits < BITS`, or `wrapping_mul`
    /// otherwise.
    fn wrapping_mul_low(&self, other: &Self, bits: u32) -> Self {
        self.low(bits).wrapping_mul(&other.low(bits)).low(bits)
    }
    /// Wrapping subtraction modulo `2^BITS`.
    fn wrapping_sub(&self, other: &Self) -> Self;
    /// Returns `self mod 2^bits` in `[0, 2^bits)` for `bits < BITS`, or `self` otherwise.
    fn low(&self, bits: u32) -> Self;
    /// Sign-extends the low `bits` of `self` into `[-2^(bits - 1), 2^(bits - 1))`.
    fn sign_extended(&self, bits: u32) -> Self;
    /// Number of trailing zero bits (`BITS` for zero).
    fn trailing_zeros(&self) -> u32;
    /// Bit length of `|self|` (`0` for zero).
    fn bit_length(&self) -> u32;
    /// Arithmetic right shift, computing `floor(self / 2^bits)`.
    fn floor_shr(&self, bits: u32) -> Self;
    /// Greatest common divisor `gcd(|self|, |other|)`, or `None` if it overflows positive range.
    fn gcd(&self, other: &Self) -> Option<Self>;
    /// Computes `floor(self / divisor)` for `self >= 0` and `divisor > 0`.
    fn divide(&self, divisor: &Self) -> Option<Self>;
    /// Exact signed division by a positive `u64`, returning `None` if zero or not divisible.
    fn exact_div_u64(&self, divisor: u64) -> Option<Self>;
    /// Exact signed division by an odd positive `u64` with precomputed inverse modulo `2^64`.
    fn exact_div_odd_u64(&self, divisor: u64, inv: u64) -> Option<Self>;
    /// Low 64 bits of `self` in two's complement.
    fn low_u64(&self) -> u64;
    /// Compares `|self|` against `|other|`.
    fn cmp_magnitude(&self, other: &Self) -> Ordering;
    /// Returns `self mod modulus` in `[0, modulus)`, or `0` when `modulus == 0`.
    fn residue(&self, modulus: u64) -> u64;
}

/// Signed exact and floor divisions over [`Integer`] types.
#[derive(Clone, Copy, Debug)]
pub struct Division;

/// A pre-inverted divisor for repeated exact divisions during fraction-free elimination.
#[derive(Clone, Copy, Debug)]
pub struct Divisor<I> {
    twos: u32,
    odd: I,
    odd_bits: u32,
    odd_res: u64,
    odd_u64: Option<(u64, u64, bool)>,
    inverse: I,
}

/// A lowest-terms checked rational `numerator / denominator` with `denominator > 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fraction<I> {
    numerator: I,
    denominator: I,
}

impl<I: Integer> Fraction<I> {
    /// Additive identity `0 / 1`.
    pub const ZERO: Fraction<I> = Fraction {
        numerator: I::ZERO,
        denominator: I::ONE,
    };

    /// Wraps an integer `value` as `value / 1`.
    pub fn integer(value: I) -> Fraction<I> {
        Fraction {
            numerator: value,
            denominator: I::ONE,
        }
    }

    /// Constructs `numerator / denominator` in lowest terms with positive denominator, or `None`
    /// if `denominator == 0` or reduction overflows.
    pub fn new(numerator: I, denominator: I) -> Option<Fraction<I>> {
        let (numerator, denominator) = if denominator.is_negative() {
            (numerator.checked_neg()?, denominator.checked_neg()?)
        } else {
            (numerator, denominator)
        };
        if denominator == I::ZERO {
            return None;
        }
        if numerator == I::ZERO {
            return Some(Fraction::ZERO);
        }
        if denominator == I::ONE || numerator == I::ONE || numerator == I::from_i128(-1) {
            return Some(Fraction {
                numerator,
                denominator,
            });
        }
        let common = numerator.gcd(&denominator)?;
        if common == I::ONE {
            return Some(Fraction {
                numerator,
                denominator,
            });
        }
        let max_bits = numerator
            .bit_length()
            .max(denominator.bit_length())
            .saturating_sub(common.bit_length())
            .saturating_add(3);
        let divisor = Divisor::new_up_to(&common, max_bits)?;

        Some(Fraction {
            numerator: divisor.exact(&numerator)?,
            denominator: divisor.exact(&denominator)?,
        })
    }

    /// Returns the reduced numerator.
    pub fn numerator(self) -> I {
        self.numerator
    }

    /// Returns the positive reduced denominator.
    pub fn denominator(self) -> I {
        self.denominator
    }

    /// Returns `true` if the fraction is zero.
    pub fn is_zero(self) -> bool {
        self.numerator == I::ZERO
    }

    /// Adds two fractions over their least common denominator, returning `None` on overflow.
    pub fn checked_add(self, other: Fraction<I>) -> Option<Fraction<I>> {
        if other.is_zero() {
            return Some(self);
        }
        if self.is_zero() {
            return Some(other);
        }
        if self.denominator == other.denominator {
            let numerator = self.numerator.checked_add(&other.numerator)?;
            return Fraction::new(numerator, self.denominator);
        }
        if other.denominator == I::ONE {
            let numerator = self
                .numerator
                .checked_add(&other.numerator.checked_mul(&self.denominator)?)?;
            return if numerator == I::ZERO {
                Some(Fraction::ZERO)
            } else {
                Some(Fraction {
                    numerator,
                    denominator: self.denominator,
                })
            };
        }
        if self.denominator == I::ONE {
            let numerator = self
                .numerator
                .checked_mul(&other.denominator)?
                .checked_add(&other.numerator)?;
            return if numerator == I::ZERO {
                Some(Fraction::ZERO)
            } else {
                Some(Fraction {
                    numerator,
                    denominator: other.denominator,
                })
            };
        }
        let common = self.denominator.gcd(&other.denominator)?;
        if common == I::ONE {
            // Coprime reduced inputs imply `gcd(a*d2 + b*d1, d1*d2) == 1` whenever nonzero.
            let numerator = self
                .numerator
                .checked_mul(&other.denominator)?
                .checked_add(&other.numerator.checked_mul(&self.denominator)?)?;
            return if numerator == I::ZERO {
                Some(Fraction::ZERO)
            } else {
                Some(Fraction {
                    numerator,
                    denominator: self.denominator.checked_mul(&other.denominator)?,
                })
            };
        }
        let max_bits = self
            .denominator
            .bit_length()
            .max(other.denominator.bit_length())
            .saturating_sub(common.bit_length())
            .saturating_add(3);
        let divisor = Divisor::new_up_to(&common, max_bits)?;
        let left = divisor.exact(&other.denominator)?;
        let right = divisor.exact(&self.denominator)?;
        let numerator = self
            .numerator
            .checked_mul(&left)?
            .checked_add(&other.numerator.checked_mul(&right)?)?;

        Fraction::new(numerator, self.denominator.checked_mul(&left)?)
    }

    /// Subtracts `other` from `self`, returning `None` on overflow.
    pub fn checked_sub(self, other: Fraction<I>) -> Option<Fraction<I>> {
        self.checked_add(Fraction {
            numerator: other.numerator.checked_neg()?,
            denominator: other.denominator,
        })
    }

    /// Multiplies `self` by an `i64` scalar in lowest terms, returning `None` on overflow.
    pub fn scaled(self, factor: i64) -> Option<Fraction<I>> {
        if factor == 0 || self.is_zero() {
            return Some(Fraction::ZERO);
        }
        if factor == 1 {
            return Some(self);
        }
        if factor == -1 {
            return Some(Fraction {
                numerator: self.numerator.checked_neg()?,
                denominator: self.denominator,
            });
        }
        let product = self.numerator.checked_mul_i128(i128::from(factor))?;
        if self.denominator == I::ONE {
            return Some(Fraction {
                numerator: product,
                denominator: I::ONE,
            });
        }
        let mag = factor.unsigned_abs();
        let g = gcd_u64(mag, self.denominator.residue(mag));
        if g == 1 {
            return Some(Fraction {
                numerator: product,
                denominator: self.denominator,
            });
        }
        Some(Fraction {
            numerator: product.exact_div_u64(g)?,
            denominator: self.denominator.exact_div_u64(g)?,
        })
    }

    /// Divides `self` by a nonzero `i64` scalar in lowest terms, returning `None` if `divisor == 0`
    /// or on overflow.
    pub fn divided(self, divisor: i64) -> Option<Fraction<I>> {
        if divisor == 0 {
            return None;
        }
        if self.is_zero() {
            return Some(Fraction::ZERO);
        }
        if divisor == 1 {
            return Some(self);
        }
        if divisor == -1 {
            return Some(Fraction {
                numerator: self.numerator.checked_neg()?,
                denominator: self.denominator,
            });
        }
        let den_product = self.denominator.checked_mul_i128(i128::from(divisor))?;
        let (numerator, denominator) = if den_product.is_negative() {
            (self.numerator.checked_neg()?, den_product.checked_neg()?)
        } else {
            (self.numerator, den_product)
        };
        let mag = divisor.unsigned_abs();
        let g = gcd_u64(mag, numerator.residue(mag));
        if g == 1 {
            return Some(Fraction {
                numerator,
                denominator,
            });
        }
        Some(Fraction {
            numerator: numerator.exact_div_u64(g)?,
            denominator: denominator.exact_div_u64(g)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;

    use num_traits::{Signed as _, Zero as _};
    use proptest::prelude::*;

    use crate::integer::{self, Integer as _};
    use crate::{vast, wide as wide_mod};

    type Fraction = integer::Fraction<wide_mod::Wide>;

    fn big(value: wide_mod::Wide) -> num_bigint::BigInt {
        let bytes: Vec<u8> = value
            .magnitude()
            .iter()
            .flat_map(|limb| limb.to_le_bytes())
            .collect();
        let sign = match value.signum() {
            Ordering::Less => num_bigint::Sign::Minus,
            Ordering::Equal => num_bigint::Sign::NoSign,
            Ordering::Greater => num_bigint::Sign::Plus,
        };
        num_bigint::BigInt::from_biguint(sign, num_bigint::BigUint::from_bytes_le(&bytes))
    }

    // A value of up to about 380 bits, as a product of up to three i128 factors.
    fn wide() -> impl Strategy<Value = wide_mod::Wide> {
        (any::<i128>(), any::<i128>(), any::<i128>(), 0_usize..3).prop_map(|(a, b, c, factors)| {
            let mut value = wide_mod::Wide::from_i128(a);
            for factor in [b >> 2, c >> 2].into_iter().take(factors) {
                value = value.checked_mul_i128(factor).unwrap_or(value);
            }
            value
        })
    }

    fn floor(numerator: &num_bigint::BigInt, divisor: &num_bigint::BigInt) -> num_bigint::BigInt {
        let quotient = numerator / divisor;
        if (numerator - &quotient * divisor).is_negative() {
            quotient - 1
        } else {
            quotient
        }
    }

    fn rational(value: Fraction) -> num_rational::BigRational {
        num_rational::BigRational::new(big(value.numerator()), big(value.denominator()))
    }

    fn fraction() -> impl Strategy<Value = Fraction> {
        (any::<i64>(), 1_i64..1_000_000, any::<i64>()).prop_map(
            |(numerator, denominator, scale)| {
                Fraction::new(
                    wide_mod::Wide::from_i128(i128::from(numerator))
                        .checked_mul_i128(i128::from(scale))
                        .unwrap(),
                    wide_mod::Wide::from_i128(i128::from(denominator)),
                )
                .unwrap()
            },
        )
    }

    #[test]
    fn the_inverse_divides_odd_even_and_negative_divisors() {
        for (numerator, divisor) in [
            (0_i128, 3_i128),
            (21, 7),
            (-21, 7),
            (21, -7),
            (96, 12),
            (-96, -32),
            (i128::MAX - (i128::MAX % 9), 9),
            (1 << 100, 1 << 60),
        ] {
            let quotient = integer::Division::exact(
                &wide_mod::Wide::from_i128(numerator),
                &wide_mod::Wide::from_i128(divisor),
            );
            assert_eq!(
                quotient.and_then(wide_mod::Wide::to_i128),
                Some(numerator / divisor),
                "{numerator} / {divisor}"
            );
        }
        assert_eq!(
            integer::Division::exact(
                &wide_mod::Wide::from_i128(22),
                &wide_mod::Wide::from_i128(7)
            ),
            None
        );
        assert_eq!(
            integer::Division::exact(&wide_mod::Wide::from_i128(6), &wide_mod::Wide::from_i128(4)),
            None
        );
        assert_eq!(
            integer::Division::exact(&wide_mod::Wide::from_i128(6), &wide_mod::Wide::ZERO),
            None
        );
    }

    #[test]
    fn the_floor_rounds_down_on_both_signs() {
        for numerator in [-7_i128, -6, -1, 0, 1, 6, 7] {
            for divisor in [1_i128, 2, 3, 7] {
                assert_eq!(
                    integer::Division::floor(
                        &wide_mod::Wide::from_i128(numerator),
                        &wide_mod::Wide::from_i128(divisor)
                    )
                    .and_then(wide_mod::Wide::to_i128),
                    Some(numerator.div_euclid(divisor))
                );
            }
        }
        assert_eq!(
            integer::Division::floor(
                &wide_mod::Wide::from_i128(5),
                &wide_mod::Wide::from_i128(-2)
            ),
            None
        );
    }

    #[test]
    fn gcds_and_lcms_handle_zero_signs_mixed_widths_and_overflow() {
        let wide = 3_u128 << 100;
        assert_eq!(integer::gcd_u128(wide, 6), 6);
        assert_eq!(integer::gcd_u128(u128::from(u64::MAX), 15), 15);
        assert_eq!(integer::gcd_u128(0, wide), wide);

        assert_eq!(integer::gcd_all_i128([]), 0);
        assert_eq!(integer::gcd_all_i128([0, -12, 18]), 6);
        assert_eq!(integer::gcd_all_i128([5, 3, 0]), 1);
        assert_eq!(integer::gcd_all_i128([i128::MIN, 0]), 1 << 127);

        assert_eq!(integer::lcm_u128(4, 6), Some(12));
        assert_eq!(integer::lcm_u128(0, 7), Some(0));
        assert_eq!(integer::lcm_u128(7, 0), Some(0));
        assert_eq!(integer::lcm_u128(0, 0), Some(0));
        assert_eq!(integer::lcm_u128(1 << 127, 2), Some(1 << 127));
        assert_eq!(integer::lcm_u128(1 << 127, 3), None);
        assert_eq!(integer::lcm_i128(-4, 6), Some(12));
        assert_eq!(integer::lcm_i128(1 << 126, 3), None);
        assert_eq!(integer::lcm_i128(i128::MIN, 2), None);
    }

    #[cfg(feature = "bigint")]
    #[test]
    fn bigint_floor_div_rounds_down_for_every_sign_pair_and_beyond_i128() {
        for num in -13_i128..=13 {
            for den in (-5_i128..=5).filter(|&d| d != 0) {
                let (n, d) = if den < 0 { (-num, -den) } else { (num, den) };
                assert_eq!(
                    integer::bigint_floor_div(&num.into(), &den.into()),
                    n.div_euclid(d).into(),
                    "{num} / {den}"
                );
            }
        }
        let min = num_bigint::BigInt::from(i128::MIN);
        assert_eq!(integer::bigint_floor_div(&min, &(-1).into()), -&min);
        assert_eq!(
            integer::bigint_floor_div(&(&min * 4_i64 - 1_i64), &4.into()),
            min - 1_i64
        );
    }

    #[test]
    fn zero_has_no_divisor() {
        assert!(integer::Divisor::new(&wide_mod::Wide::ZERO).is_none());
        assert!(integer::Divisor::new(&vast::Vast::ZERO).is_none());
    }

    #[test]
    fn a_fraction_is_kept_in_lowest_terms_with_a_positive_denominator() {
        let half = Fraction::new(
            wide_mod::Wide::from_i128(-6),
            wide_mod::Wide::from_i128(-12),
        )
        .unwrap();
        assert_eq!(half.numerator(), wide_mod::Wide::from_i128(1));
        assert_eq!(half.denominator(), wide_mod::Wide::from_i128(2));
        let zero = Fraction::new(wide_mod::Wide::ZERO, wide_mod::Wide::from_i128(-5)).unwrap();
        assert_eq!(zero, Fraction::ZERO);
        assert_eq!(
            Fraction::new(wide_mod::Wide::ONE, wide_mod::Wide::ZERO),
            None
        );
    }

    proptest! {
        #[test]
        fn exact_division_and_floor_agree_with_big_integers(a in wide(), b in wide()) {
            if b != wide_mod::Wide::ZERO {
                if let Some(product) = a.checked_mul(b) {
                    prop_assert_eq!(integer::Division::exact(&product, &b), Some(a));
                }
                let exact = integer::Division::exact(&a, &b);
                prop_assert_eq!(exact.is_some(), (big(a) % big(b)).is_zero());
                if let Some(quotient) = exact {
                    prop_assert_eq!(big(quotient), big(a) / big(b));
                }
                let positive = if b.is_negative() { b.checked_neg() } else { Some(b) };
                if let Some(positive) = positive
                    && a.checked_neg().is_some()
                {
                    prop_assert_eq!(
                        integer::Division::floor(&a, &positive).map(big),
                        Some(floor(&big(a), &big(positive)))
                    );
                }
            }
        }

        #[test]
        fn products_gcds_and_wrapping_agree_with_big_integers(a in wide(), b in wide()) {
            let exact = big(a) * big(b);
            match a.checked_mul(b) {
                Some(product) => prop_assert_eq!(&big(product), &exact),
                None => prop_assert!(exact.bits() >= 383),
            }
            let modulus = num_bigint::BigInt::from(1) << 384;
            let wrapped = ((exact % &modulus) + &modulus) % &modulus;
            let low = big(a.wrapping_mul(b));
            prop_assert_eq!(((low % &modulus) + &modulus) % &modulus, wrapped);

            let (mut x, mut y) = (big(a).abs(), big(b).abs());
            while !y.is_zero() {
                let rest = &x % &y;
                x = y;
                y = rest;
            }
            prop_assert_eq!(a.gcd(b).map(big), Some(x));
        }

        // One inverse taken for the divisor gives every quotient the one-off division gives.
        #[test]
        fn a_prepared_divisor_divides_as_the_division_does(
            a in any::<i128>(), b in any::<i128>(), c in 1_i128..i128::MAX, d in any::<i64>(), shift in 0_u32..300,
        ) {
            let (x, y) = (wide_mod::Wide::from_i128(a), wide_mod::Wide::from_i128(c));
            let product = x.checked_mul_i128(b >> 2).unwrap_or(x);
            let divisor = integer::Divisor::new(&y).unwrap();
            prop_assert_eq!(divisor.exact(&product), integer::Division::exact(&product, &y));
            if let Some(multiple) = product.checked_mul(y) {
                prop_assert_eq!(divisor.exact(&multiple), Some(product));
            }

            let wide = vast::Vast::from_i128(a).checked_mul_i128(b).unwrap().checked_shl(shift).unwrap();
            let odd = vast::Vast::from_i128(c).checked_mul_i128(i128::from(d)).unwrap();
            if let Some(divisor) = integer::Divisor::new(&odd) {
                prop_assert_eq!(divisor.exact(&wide), integer::Division::exact(&wide, &odd));
                prop_assert_eq!(divisor.exact(&wide.checked_mul(&odd).unwrap()), Some(wide));
            }
        }

        #[test]
        fn arithmetic_agrees_with_rationals(a in fraction(), b in fraction(), factor in any::<i64>()) {
            if let Some(sum) = a.checked_add(b) {
                prop_assert_eq!(rational(sum), rational(a) + rational(b));
            }
            if let Some(difference) = a.checked_sub(b) {
                prop_assert_eq!(rational(difference), rational(a) - rational(b));
            }
            if let Some(scaled) = a.scaled(factor) {
                prop_assert_eq!(rational(scaled), rational(a) * num_rational::BigRational::from_integer(factor.into()));
            }
            if factor != 0
                && let Some(divided) = a.divided(factor)
            {
                prop_assert_eq!(rational(divided), rational(a) / num_rational::BigRational::from_integer(factor.into()));
            }
        }
    }

    #[test]
    fn vast_divisor_and_exact_handle_zeros_powers_of_two_and_non_divisible_values() {
        for d in [
            1_i128,
            -1,
            8,
            -8,
            1_i128 << 80,
            -(1_i128 << 80),
            37,
            -123_457,
        ] {
            let divisor_val = vast::Vast::from_i128(d);
            let prepared = integer::Divisor::new(&divisor_val).unwrap();
            assert_eq!(prepared.exact(&vast::Vast::ZERO), Some(vast::Vast::ZERO));
            assert_eq!(
                integer::Division::exact(&vast::Vast::ZERO, &divisor_val),
                Some(vast::Vast::ZERO)
            );
            if d.abs() > 1 {
                assert_eq!(prepared.exact(&vast::Vast::ONE), None);
                assert_eq!(
                    integer::Division::exact(&vast::Vast::ONE, &divisor_val),
                    None
                );
            }
            for q in [0_i128, 1, -1, 17, -99, i128::MAX >> 40, i128::MIN >> 40] {
                let num = vast::Vast::from_i128(q).checked_mul(&divisor_val).unwrap();
                assert_eq!(prepared.exact(&num), Some(vast::Vast::from_i128(q)));
                assert_eq!(
                    integer::Division::exact(&num, &divisor_val),
                    Some(vast::Vast::from_i128(q))
                );
            }
        }
        let big_odd = vast::Vast::from_i128(999_983).checked_shl(300).unwrap();
        let big_q = vast::Vast::from_i128(-777_777).checked_shl(250).unwrap();
        let big_prod = big_q.checked_mul(&big_odd).unwrap();
        let prepared = integer::Divisor::new(&big_odd).unwrap();
        assert_eq!(prepared.exact(&big_prod), Some(big_q));
        assert_eq!(
            prepared.exact(&big_prod.checked_add(&vast::Vast::ONE).unwrap()),
            None
        );
    }

    #[test]
    fn bounded_divisor_exact_bareiss_and_fraction_factor_fast_paths_agree() {
        for d in [1_i128, -1, 7, -19, 1_i128 << 70, -(3_i128 << 90), 999_983] {
            let div = vast::Vast::from_i128(d);
            let bounded = integer::Divisor::new_up_to(&div, 320).unwrap();
            for q in [0_i128, 1, -1, 42, -1337, i128::MAX >> 50, i128::MIN >> 50] {
                let num = vast::Vast::from_i128(q).checked_mul(&div).unwrap();
                assert_eq!(bounded.exact(&num), Some(vast::Vast::from_i128(q)));
                assert_eq!(bounded.exact_bareiss(&num), Some(vast::Vast::from_i128(q)));
                if d.abs() > 1 {
                    let off = num.checked_add(&vast::Vast::ONE).unwrap();
                    assert_eq!(bounded.exact(&off), None);
                    assert_eq!(bounded.exact_bareiss(&off), None);
                }
            }
        }

        let frac = super::Fraction::new(
            vast::Vast::from_i128(15_i128 << 80),
            vast::Vast::from_i128(21),
        )
        .unwrap();
        for factor in [1_i64, -1, 3, -7, 14, -49, i64::MAX, i64::MIN] {
            let scaled = frac.scaled(factor).unwrap();
            let divided = scaled.divided(factor).unwrap();
            assert_eq!(divided, frac);
        }
        assert_eq!(frac.scaled(0), Some(super::Fraction::ZERO));
        assert_eq!(frac.divided(0), None);
    }

    #[test]
    fn jebelean_single_limb_hensel_exact_division_matches_wide_and_vast() {
        let odd_divisors = [
            1_i128,
            -1,
            3,
            -3,
            7,
            -17,
            65_537,
            -1_000_000_007,
            i128::from(u64::MAX),
            -i128::from(u64::MAX),
            3_i128 << 5,
            -(19_i128 << 17),
        ];

        for d in odd_divisors {
            let wide_d = wide_mod::Wide::from_i128(d);
            let vast_d = vast::Vast::from_i128(d);
            let wide_div = integer::Divisor::new(&wide_d).unwrap();
            let vast_div = integer::Divisor::new(&vast_d).unwrap();

            for q in [
                0_i128,
                1,
                -1,
                42,
                -999_983,
                i128::MAX >> 65,
                i128::MIN >> 65,
            ] {
                let wide_q = wide_mod::Wide::from_i128(q);
                let wide_prod = wide_q.checked_mul(wide_d).unwrap();
                assert_eq!(wide_div.exact(&wide_prod), Some(wide_q));
                assert_eq!(integer::Division::exact(&wide_prod, &wide_d), Some(wide_q));

                // Multi-limb Wide product (crossing 3..5 limbs).
                let shifted_q = wide_mod::Wide::from_i128(q)
                    .checked_mul(wide_mod::Wide::from_i128(1_i128 << 100))
                    .unwrap();
                if let Some(big_prod) = shifted_q.checked_mul(wide_d) {
                    assert_eq!(wide_div.exact(&big_prod), Some(shifted_q));
                    if d.abs() > 1
                        && let Some(off) = big_prod.checked_add(wide_mod::Wide::ONE)
                    {
                        assert_eq!(wide_div.exact(&off), None);
                    }
                }

                // Multi-limb Vast product (crossing 6+ limbs).
                let vast_q = vast::Vast::from_i128(q).checked_shl(320).unwrap();
                let vast_prod = vast_q.checked_mul(&vast_d).unwrap();
                assert_eq!(vast_div.exact(&vast_prod), Some(vast_q));
                assert_eq!(integer::Division::exact(&vast_prod, &vast_d), Some(vast_q));
                if d.abs() > 1 {
                    let off = vast_prod.checked_add(&vast::Vast::ONE).unwrap();
                    assert_eq!(vast_div.exact(&off), None);
                }
            }
        }
    }
}
