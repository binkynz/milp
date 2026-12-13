//! Exact dyadic floating-point decoding and common-denominator rational scaling helpers.
//!
//! Avoids repeated Euclidean GCD reductions when scaling rows, computing exact dot products, or
//! checking floating-point tolerances in exact arithmetic, and accelerates multi-limb greatest
//! common divisor computations via Lehmer reduction following Donald E. Knuth (1997), *The Art
//! of Computer Programming*, Volume 2: Seminumerical Algorithms, 3rd edition, Section 4.5.2.

use std::collections::BTreeSet;
use std::mem;

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use crate::integer;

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

    /// Computes exact `self * 2^shift`, assuming `self.exponent + shift >= 0` when nonzero.
    pub fn scaled_to(self, shift: u32) -> BigInt {
        if self.mantissa == 0 {
            return BigInt::zero();
        }
        let net = i64::from(self.exponent) + i64::from(shift);
        debug_assert!(net >= 0);
        let left = u32::try_from(net).unwrap_or(0);
        if left == 0 {
            BigInt::from(self.mantissa)
        } else {
            BigInt::from(self.mantissa) << left
        }
    }

    /// Forms reduced `num / 2^shift` by bit shifting without Euclidean GCD.
    pub fn from_bigint_shifted(num: BigInt, shift: u32) -> BigRational {
        if num.is_zero() {
            return BigRational::zero();
        }
        if shift == 0 {
            return BigRational::from_integer(num);
        }
        let tz = num.trailing_zeros().unwrap_or(0).min(u64::from(shift)) as u32;
        let reduced_num = if tz > 0 { num >> tz } else { num };
        let reduced_shift = shift - tz;
        if reduced_shift == 0 {
            BigRational::from_integer(reduced_num)
        } else {
            BigRational::new_raw(reduced_num, BigInt::one() << reduced_shift)
        }
    }

    /// Converts this dyadic value into an exact reduced [`BigRational`].
    pub fn to_rational(self) -> BigRational {
        if self.mantissa == 0 {
            return BigRational::zero();
        }
        if self.exponent >= 0 {
            BigRational::from_integer(BigInt::from(self.mantissa) << self.exponent.unsigned_abs())
        } else {
            BigRational::new_raw(
                BigInt::from(self.mantissa),
                BigInt::one() << self.exponent.unsigned_abs(),
            )
        }
    }

    /// Computes exact `self - bound` as `(numerator, shift)` representing `numerator / 2^shift`.
    pub fn sub_i64(self, bound: i64) -> (BigInt, u32) {
        if self.mantissa == 0 {
            return (BigInt::from(-i128::from(bound)), 0);
        }
        if self.exponent >= 0 {
            let left = self.exponent.unsigned_abs();
            let val = if left <= 60
                && let Some(shifted) = i128::from(self.mantissa).checked_shl(left)
                && let Some(diff) = shifted.checked_sub(i128::from(bound))
            {
                BigInt::from(diff)
            } else {
                (BigInt::from(self.mantissa) << left) - BigInt::from(bound)
            };
            return (val, 0);
        }
        let shift = self.exponent.unsigned_abs();
        let val = if shift <= 60
            && let Some(bound_shifted) = i128::from(bound).checked_shl(shift)
            && let Some(diff) = i128::from(self.mantissa).checked_sub(bound_shifted)
        {
            BigInt::from(diff)
        } else {
            BigInt::from(self.mantissa) - (BigInt::from(bound) << shift)
        };
        (val, shift)
    }

    /// Exact test of `abs_num / 2^shift > 2^exponent / factor` for `abs_num >= 0` and `factor > 0`.
    pub fn exceeds_scaled_unit(abs_num: &BigInt, shift: u32, factor: u64, exponent: i32) -> bool {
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

/// Exact rational scaling, common-denominator reduction, and integer dot-product helpers.
pub struct Rational;

impl Rational {
    /// Wraps an `i64` as an exact [`BigRational`].
    pub fn integer(value: i64) -> BigRational {
        BigRational::from_integer(BigInt::from(value))
    }

    /// Converts a slice of finite `f64` values into exact [`BigRational`]s, returning `None` if
    /// any element is non-finite.
    pub fn floats(values: &[f64]) -> Option<Vec<BigRational>> {
        values
            .iter()
            .map(|&value| BigRational::from_float(value))
            .collect()
    }

    /// Computes exact `(numerator / denominator) * 2^exponent`.
    pub fn scaled(numerator: i64, denominator: i64, exponent: i32) -> BigRational {
        let base = BigRational::new(BigInt::from(numerator), BigInt::from(denominator));
        let power = BigRational::from_integer(BigInt::from(2).pow(exponent.unsigned_abs()));

        if exponent >= 0 {
            base * power
        } else {
            base / power
        }
    }

    /// Computes non-negative `gcd(a, b)` using Lehmer reduction for multi-limb inputs.
    pub fn gcd(a: BigInt, b: BigInt) -> BigInt {
        let g = gcd_biguint(a.into_parts().1, b.into_parts().1);

        BigInt::from_biguint(Sign::Plus, g)
    }

    /// Computes non-negative `lcm(a, b)` (`0` if either input is zero).
    pub fn lcm(a: &BigInt, b: &BigInt) -> BigInt {
        if a.is_zero() || b.is_zero() {
            return BigInt::zero();
        }
        if a.is_one() {
            return b.clone();
        }
        if b.is_one() {
            return a.clone();
        }
        let g = Rational::gcd(a.clone(), b.clone());

        (a / &g) * b
    }

    /// Computes the least common multiple of the denominators of all nonzero entries in `values`.
    pub fn common_denom<'a>(values: impl Iterator<Item = &'a BigRational>) -> BigInt {
        let denoms: BTreeSet<&BigInt> = values
            .filter(|value| !value.is_zero() && !value.denom().is_one())
            .map(BigRational::denom)
            .collect();

        denoms
            .into_iter()
            .fold(BigInt::one(), |acc, den| Rational::lcm(&acc, den))
    }

    /// Scales `value` by a multiple `common_den` of its denominator into an exact [`BigInt`].
    pub fn scale_to(value: &BigRational, common_den: &BigInt) -> BigInt {
        if value.is_zero() {
            BigInt::zero()
        } else if common_den.is_one() || value.denom() == common_den {
            value.numer().clone()
        } else if value.denom().is_one() {
            value.numer() * common_den
        } else {
            value.numer() * (common_den / value.denom())
        }
    }

    /// Scales rational direction `values` to their smallest non-zero primitive `i128` multiple,
    /// returning `None` if all entries are zero or any scaled entry overflows `i128`.
    pub fn scale_to_primitive_i128(values: &[BigRational]) -> Option<Vec<i128>> {
        let common = Rational::common_denom(values.iter());
        let scaled: Vec<BigInt> = values
            .iter()
            .map(|value| Rational::scale_to(value, &common))
            .collect();
        let divisor = scaled.iter().fold(BigInt::zero(), |acc, value| {
            integer::gcd_bigint(&acc, value)
        });
        if divisor.is_zero() {
            return None;
        }
        scaled
            .iter()
            .map(|value| (value / &divisor).to_i128())
            .collect()
    }

    /// Returns `Some(k)` if `value == 2^k` for a positive integer `value`, or `None` otherwise.
    pub fn power_of_two_shift(value: &BigInt) -> Option<u32> {
        if !value.is_positive() {
            return None;
        }
        let bits = value.bits();
        let tz = value.trailing_zeros()?;
        if bits == tz + 1 {
            u32::try_from(tz).ok()
        } else {
            None
        }
    }

    /// Converts `(numerators, denominator)` into reduced [`BigRational`] entries, taking the
    /// bit-shift fast path whenever `denominator` is a power of two.
    pub fn to_rationals(numerators: &[BigInt], denominator: &BigInt) -> Vec<BigRational> {
        if denominator.is_one() {
            return numerators
                .iter()
                .map(|num| BigRational::from_integer(num.clone()))
                .collect();
        }
        if let Some(shift) = Rational::power_of_two_shift(denominator) {
            return numerators
                .iter()
                .map(|num| Dyadic::from_bigint_shifted(num.clone(), shift))
                .collect();
        }

        numerators
            .iter()
            .map(|num| {
                if num.is_zero() {
                    BigRational::zero()
                } else {
                    BigRational::new(num.clone(), denominator.clone())
                }
            })
            .collect()
    }

    /// Computes exact `sum_i costs[i] * (numerators[i] / denominator)` with one final GCD.
    pub fn dot_scaled(
        costs: &[BigRational],
        numerators: &[BigInt],
        denominator: &BigInt,
    ) -> BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let mut acc = BigInt::zero();
        for (cost, num) in costs.iter().zip(numerators) {
            if cost.is_zero() || num.is_zero() {
                continue;
            }
            if cost_den.is_one() {
                acc += cost.numer() * num;
            } else {
                acc += Rational::scale_to(cost, &cost_den) * num;
            }
        }
        if acc.is_zero() {
            return BigRational::zero();
        }
        let total_den = if cost_den.is_one() {
            denominator.clone()
        } else if denominator.is_one() {
            cost_den
        } else {
            cost_den * denominator
        };
        if total_den.is_one() {
            BigRational::from_integer(acc)
        } else {
            BigRational::new(acc, total_den)
        }
    }

    /// Computes exact `sum_i costs[i] * values[i]` over a single shared denominator.
    pub fn dot(costs: &[BigRational], values: &[BigRational]) -> BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let val_den = Rational::common_denom(values.iter());

        let mut acc = BigInt::zero();
        for (cost, value) in costs.iter().zip(values) {
            if cost.is_zero() || value.is_zero() {
                continue;
            }
            if cost_den.is_one() {
                acc += cost.numer() * Rational::scale_to(value, &val_den);
            } else if val_den.is_one() {
                acc += Rational::scale_to(cost, &cost_den) * value.numer();
            } else {
                acc += Rational::scale_to(cost, &cost_den) * Rational::scale_to(value, &val_den);
            }
        }

        if acc.is_zero() {
            return BigRational::zero();
        }
        let denom = &cost_den * &val_den;
        if denom.is_one() {
            BigRational::from_integer(acc)
        } else {
            BigRational::new(acc, denom)
        }
    }
}

const LEHMER_COFACTOR_LIMIT: u128 = 1_u128 << 62;

pub(crate) fn gcd_biguint(mut a: BigUint, mut b: BigUint) -> BigUint {
    if a.is_zero() {
        return b;
    }
    if b.is_zero() {
        return a;
    }
    let tz_a = a.trailing_zeros().unwrap_or(0);
    let tz_b = b.trailing_zeros().unwrap_or(0);
    let shift = tz_a.min(tz_b);
    if tz_a > 0 {
        a >>= tz_a;
    }
    if tz_b > 0 {
        b >>= tz_b;
    }

    while !b.is_zero() {
        if a < b {
            mem::swap(&mut a, &mut b);
        }
        if b.is_one() {
            return BigUint::one() << shift;
        }
        if a.bits() <= 128
            && let (Some(ua), Some(ub)) = (a.to_u128(), b.to_u128())
        {
            return BigUint::from(gcd_u128(ua, ub)) << shift;
        }
        let bit_gap = a.bits().saturating_sub(b.bits());
        let reduced_via_lehmer = if bit_gap <= 32 {
            lehmer_step(&mut a, &mut b)
        } else {
            false
        };
        if !reduced_via_lehmer {
            a %= &b;
            mem::swap(&mut a, &mut b);
        }
        strip_trailing_zeros(&mut a);
        strip_trailing_zeros(&mut b);
    }

    a << shift
}

fn strip_trailing_zeros(value: &mut BigUint) {
    if let Some(tz) = value.trailing_zeros()
        && tz > 0
    {
        *value >>= tz;
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn shift_right_top_u64(val: &BigUint, shift: u64) -> u64 {
    let word = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit = u32::try_from(shift % 64).unwrap_or(0);
    let mut digits = val.iter_u64_digits();
    let lo = digits.nth(word).unwrap_or(0);
    if bit == 0 {
        lo
    } else {
        let hi = digits.next().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

fn lehmer_cofactors(a: &BigUint, b: &BigUint) -> Option<(u64, u64, u64, u64, bool)> {
    let bits = a.bits();
    if bits <= 128 {
        return None;
    }
    let shift = bits - 63;
    let mut u = shift_right_top_u64(a, shift);
    let mut v = shift_right_top_u64(b, shift);
    if v == 0 {
        return None;
    }

    let (mut a0, mut b0, mut a1, mut b1) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut even = true;
    let mut steps = 0_u32;

    loop {
        let (q_lo, q_hi) = if even {
            if u < b0 || v <= a1 {
                break;
            }
            ((u - b0) / (v + b1), (u + a0) / (v - a1))
        } else {
            if u < a0 || v <= b1 {
                break;
            }
            ((u - a0) / (v + a1), (u + b0) / (v - b1))
        };
        if q_lo != q_hi || q_lo == 0 {
            break;
        }
        let na_wide =
            u128::from(a0).saturating_add(u128::from(q_lo).saturating_mul(u128::from(a1)));
        let nb_wide =
            u128::from(b0).saturating_add(u128::from(q_lo).saturating_mul(u128::from(b1)));
        if na_wide >= LEHMER_COFACTOR_LIMIT || nb_wide >= LEHMER_COFACTOR_LIMIT {
            break;
        }
        let (Ok(na), Ok(nb)) = (u64::try_from(na_wide), u64::try_from(nb_wide)) else {
            break;
        };
        let nu = u - q_lo * v;
        a0 = a1;
        b0 = b1;
        a1 = na;
        b1 = nb;
        u = v;
        v = nu;
        even = !even;
        steps += 1;
    }

    (steps > 0).then_some((a0, b0, a1, b1, even))
}

fn lehmer_step(a: &mut BigUint, b: &mut BigUint) -> bool {
    let Some((a0, b0, a1, b1, even)) = lehmer_cofactors(a, b) else {
        return false;
    };
    let (next_a, next_b) = if even {
        (&*a * a0 - &*b * b0, &*b * b1 - &*a * a1)
    } else {
        (&*b * b0 - &*a * a0, &*a * a1 - &*b * b1)
    };
    *a = next_a;
    *b = next_b;

    true
}

#[cfg(test)]
mod tests {
    use num_bigint::{BigInt, BigUint, Sign};
    use num_rational::BigRational;
    use num_traits::{One as _, Signed as _, Zero as _};
    use proptest::prelude::*;

    use crate::rational;

    fn rat(num: i64, den: i64) -> BigRational {
        BigRational::new(BigInt::from(num), BigInt::from(den))
    }

    #[test]
    fn common_denom_and_dot_match_direct_rational_arithmetic() {
        let costs = [rat(0, 1), rat(3, 4), rat(-5, 1), rat(7, 6)];
        let vals = [rat(11, 13), rat(2, 9), rat(4, 9), rat(-3, 2)];

        assert_eq!(
            rational::Rational::common_denom(costs.iter()),
            BigInt::from(12)
        );
        assert_eq!(
            rational::Rational::common_denom(vals.iter()),
            BigInt::from(234)
        );

        let expected: BigRational = costs.iter().zip(&vals).map(|(c, v)| c * v).sum();
        assert_eq!(rational::Rational::dot(&costs, &vals), expected);

        let int_costs = [rat(2, 1), rat(-3, 1), rat(0, 1)];
        let common_vals = [rat(5, 7), rat(4, 7), rat(9, 7)];
        let expected_int: BigRational =
            int_costs.iter().zip(&common_vals).map(|(c, v)| c * v).sum();
        assert_eq!(
            rational::Rational::dot(&int_costs, &common_vals),
            expected_int
        );

        let val_den = BigInt::from(234);
        let val_nums: Vec<BigInt> = vals
            .iter()
            .map(|v| rational::Rational::scale_to(v, &val_den))
            .collect();
        assert_eq!(
            rational::Rational::dot_scaled(&costs, &val_nums, &val_den),
            expected
        );
        assert_eq!(
            rational::Rational::dot_scaled(
                &int_costs,
                &[BigInt::from(5), BigInt::from(4), BigInt::from(9)],
                &BigInt::from(7),
            ),
            expected_int
        );
    }

    #[test]
    fn dyadic_encoding_shift_and_tolerance_boundaries_match_bigrational() {
        let samples = [
            0.0_f64,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -0.125,
            std::f64::consts::PI,
            -1e-12,
            1e20,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            -f64::from_bits(7),
            12345.6789012345,
        ];
        for &v in &samples {
            let d = rational::Dyadic::from_float(v).unwrap();
            let expected = BigRational::from_float(v).unwrap();
            assert_eq!(d.to_rational(), expected, "v={v}");
            for bound in [-1_000_000_i64, -1, 0, 1, 1_000_000] {
                let (num, shift) = d.sub_i64(bound);
                let got = rational::Dyadic::from_bigint_shifted(num, shift);
                assert_eq!(
                    got,
                    &expected - BigRational::from_integer(BigInt::from(bound))
                );
            }
        }
        assert!(rational::Dyadic::from_float(f64::NAN).is_none());
        assert!(rational::Dyadic::from_float(f64::INFINITY).is_none());
        assert!(rational::Dyadic::from_float(f64::NEG_INFINITY).is_none());

        assert_eq!(
            rational::Rational::power_of_two_shift(&BigInt::from(1)),
            Some(0)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&(BigInt::from(1) << 127)),
            Some(127)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&BigInt::from(6)),
            None
        );

        let factor = 1_000_000_u64;
        for shift in [0_u32, 10, 53, 80] {
            for exp in [-25_i32, -10, 0, 10] {
                let tol = rational::Rational::scaled(10, 10_000_000, exp);
                let k = i64::from(shift) + i64::from(exp);
                let mut candidates = vec![BigInt::from(0), BigInt::from(1), BigInt::from(2)];
                if k >= 0 {
                    let exact = (BigInt::from(1) << (k as u32)) / BigInt::from(factor);
                    for delta in [-2_i64, -1, 0, 1, 2] {
                        let c = &exact + BigInt::from(delta);
                        if c >= BigInt::from(0) {
                            candidates.push(c);
                        }
                    }
                }
                for num in candidates {
                    let rat_val = rational::Dyadic::from_bigint_shifted(num.clone(), shift);
                    let got = rational::Dyadic::exceeds_scaled_unit(&num, shift, factor, exp);
                    assert_eq!(got, rat_val > tol, "num={num}, shift={shift}, exp={exp}");
                }
            }
        }
    }

    #[test]
    fn lehmer_gcd_matches_multi_thousand_bit_fibonacci_and_multiples() {
        let mut f0 = BigInt::from(0);
        let mut f1 = BigInt::from(1);
        for _ in 0..5000 {
            let next = &f0 + &f1;
            f0 = f1;
            f1 = next;
        }
        assert_eq!(
            rational::Rational::gcd(f0.clone(), f1.clone()),
            BigInt::one()
        );

        let factor = (BigInt::from(1) << 2500) + BigInt::from(123_456_789_u64);
        assert_eq!(
            rational::Rational::gcd(&f0 * &factor, &f1 * &factor),
            factor
        );
        assert_eq!(rational::Rational::gcd(BigInt::zero(), f0.clone()), f0);
        assert_eq!(rational::Rational::gcd(-f0.clone(), BigInt::zero()), f0);
    }

    proptest! {
        #[test]
        fn prop_lehmer_gcd_agrees_with_euclidean(
            limbs_a in prop::collection::vec(any::<u64>(), 0..64),
            limbs_b in prop::collection::vec(any::<u64>(), 0..64),
            limbs_g in prop::collection::vec(any::<u64>(), 0..32),
            neg_a in any::<bool>(),
            neg_b in any::<bool>(),
        ) {
            let words_to_uint = |ws: &[u64]| -> BigUint {
                let mut u32s = Vec::with_capacity(ws.len() * 2);
                for &w in ws {
                    let lo = u32::try_from(w & 0xffff_ffff).unwrap_or(0);
                    let hi = u32::try_from(w >> 32).unwrap_or(0);
                    u32s.push(lo);
                    u32s.push(hi);
                }
                BigUint::from_slice(&u32s)
            };
            let ua = words_to_uint(&limbs_a);
            let ub = words_to_uint(&limbs_b);
            let ug = words_to_uint(&limbs_g);
            let mul_g = if ug.is_zero() { BigUint::one() } else { ug };
            let sign_a = if neg_a { Sign::Minus } else { Sign::Plus };
            let sign_b = if neg_b { Sign::Minus } else { Sign::Plus };
            let a = BigInt::from_biguint(sign_a, &ua * &mul_g);
            let b = BigInt::from_biguint(sign_b, &ub * &mul_g);
            let got = rational::Rational::gcd(a.clone(), b.clone());
            let mut ea = a.abs();
            let mut eb = b.abs();
            while !eb.is_zero() {
                let r = ea % &eb;
                ea = eb;
                eb = r;
            }
            prop_assert_eq!(got, ea);
        }
    }
}
