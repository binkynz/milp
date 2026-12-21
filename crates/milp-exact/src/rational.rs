//! Exact dyadic floating-point decoding and common-denominator rational scaling helpers.
//!
//! Avoids repeated Euclidean GCD reductions when scaling rows, computing exact dot products, or
//! checking floating-point tolerances in exact arithmetic, and accelerates multi-limb greatest
//! common divisor computations via Lehmer reduction following Donald E. Knuth (1997), *The Art
//! of Computer Programming*, Volume 2: Seminumerical Algorithms, 3rd edition, Section 4.5.2.

mod dyadic;
pub(crate) mod gcd;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use crate::integer;

pub use self::dyadic::Dyadic;
pub use self::gcd::{FixedDenomGcd, GcdScratch};

/// Exact rational scaling, common-denominator reduction, and integer dot-product helpers.
pub struct Rational;

impl Rational {
    /// Wraps an `i64` as an exact [`num_rational::BigRational`].
    pub fn integer(value: i64) -> num_rational::BigRational {
        num_rational::BigRational::from_integer(num_bigint::BigInt::from(value))
    }

    /// Converts a slice of finite `f64` values into exact [`num_rational::BigRational`]s, returning `None` if
    /// any element is non-finite.
    pub fn floats(values: &[f64]) -> Option<Vec<num_rational::BigRational>> {
        values
            .iter()
            .map(|&value| num_rational::BigRational::from_float(value))
            .collect()
    }

    /// Computes exact `(numerator / denominator) * 2^exponent`, returning `None` when
    /// `denominator == 0`.
    pub fn scaled(
        numerator: i64,
        denominator: i64,
        exponent: i32,
    ) -> Option<num_rational::BigRational> {
        if denominator == 0 {
            return None;
        }
        if numerator == 0 {
            return Some(num_rational::BigRational::zero());
        }
        let base = num_rational::BigRational::new(
            num_bigint::BigInt::from(numerator),
            num_bigint::BigInt::from(denominator),
        );
        let power = num_rational::BigRational::from_integer(
            num_bigint::BigInt::one() << exponent.unsigned_abs(),
        );

        if exponent >= 0 {
            Some(base * power)
        } else {
            Some(base / power)
        }
    }

    /// Computes non-negative `gcd(a, b)` using Lehmer reduction for multi-limb inputs.
    pub fn gcd(a: num_bigint::BigInt, b: num_bigint::BigInt) -> num_bigint::BigInt {
        let g = gcd::gcd_biguint_ref(a.magnitude(), b.magnitude());

        num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, g)
    }

    /// Computes non-negative `lcm(a, b)` (`0` if either input is zero).
    pub fn lcm(a: &num_bigint::BigInt, b: &num_bigint::BigInt) -> num_bigint::BigInt {
        integer::lcm_bigint(a, b)
    }

    /// Computes the least common multiple of the denominators of all nonzero entries in `values`.
    pub fn common_denom<'a>(
        values: impl Iterator<Item = &'a num_rational::BigRational>,
    ) -> num_bigint::BigInt {
        let denoms: BTreeSet<&num_bigint::BigInt> = values
            .filter(|value| !value.is_zero() && !value.denom().is_one())
            .map(num_rational::BigRational::denom)
            .collect();

        denoms
            .into_iter()
            .fold(num_bigint::BigInt::one(), |acc, den| {
                Rational::lcm(&acc, den)
            })
    }

    /// Computes the least common multiple of the denominators of all nonzero entries in `values`,
    /// returning `None` promptly if `abort` is signaled.
    pub fn common_denom_abort<'a>(
        values: impl Iterator<Item = &'a num_rational::BigRational>,
        abort: Option<&AtomicBool>,
    ) -> Option<num_bigint::BigInt> {
        let mut denoms: BTreeSet<&num_bigint::BigInt> = BTreeSet::new();
        for (idx, value) in values.enumerate() {
            if idx & 0xFF == 0 && abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            if !value.is_zero() && !value.denom().is_one() {
                denoms.insert(value.denom());
            }
        }

        let mut acc = num_bigint::BigInt::one();
        for den in denoms {
            if abort.is_some_and(|flag| flag.load(AtomicOrdering::Relaxed)) {
                return None;
            }
            acc = Rational::lcm(&acc, den);
        }

        Some(acc)
    }

    /// Scales `value` by a multiple `common_den` of its denominator into an exact [`num_bigint::BigInt`].
    pub fn scale_to(
        value: &num_rational::BigRational,
        common_den: &num_bigint::BigInt,
    ) -> num_bigint::BigInt {
        if value.is_zero() {
            num_bigint::BigInt::zero()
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
    pub fn scale_to_primitive_i128(values: &[num_rational::BigRational]) -> Option<Vec<i128>> {
        let common = Rational::common_denom(values.iter());
        let scaled: Vec<num_bigint::BigInt> = values
            .iter()
            .map(|value| Rational::scale_to(value, &common))
            .collect();
        let divisor = scaled
            .iter()
            .fold(num_bigint::BigInt::zero(), |acc, value| {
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
    pub fn power_of_two_shift(value: &num_bigint::BigInt) -> Option<u32> {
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

    /// Converts `(numerators, denominator)` into reduced [`num_rational::BigRational`] entries, taking the
    /// bit-shift fast path whenever `denominator` is a power of two.
    pub fn to_rationals(
        numerators: &[num_bigint::BigInt],
        denominator: &num_bigint::BigInt,
    ) -> Vec<num_rational::BigRational> {
        if denominator.is_one() {
            return numerators
                .iter()
                .map(|num| num_rational::BigRational::from_integer(num.clone()))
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
                    num_rational::BigRational::zero()
                } else {
                    num_rational::BigRational::new(num.clone(), denominator.clone())
                }
            })
            .collect()
    }

    /// Computes exact `sum_i costs[i] * (numerators[i] / denominator)` with one final GCD.
    pub fn dot_scaled(
        costs: &[num_rational::BigRational],
        numerators: &[num_bigint::BigInt],
        denominator: &num_bigint::BigInt,
    ) -> num_rational::BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let mut acc = num_bigint::BigInt::zero();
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
            return num_rational::BigRational::zero();
        }
        let total_den = if cost_den.is_one() {
            denominator.clone()
        } else if denominator.is_one() {
            cost_den
        } else {
            cost_den * denominator
        };
        if total_den.is_one() {
            num_rational::BigRational::from_integer(acc)
        } else {
            num_rational::BigRational::new(acc, total_den)
        }
    }

    /// Computes exact `sum_i costs[i] * values[i]` over a single shared denominator.
    pub fn dot(
        costs: &[num_rational::BigRational],
        values: &[num_rational::BigRational],
    ) -> num_rational::BigRational {
        let cost_den = Rational::common_denom(costs.iter());
        let val_den = Rational::common_denom(values.iter());

        let mut acc = num_bigint::BigInt::zero();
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
            return num_rational::BigRational::zero();
        }
        let denom = &cost_den * &val_den;
        if denom.is_one() {
            num_rational::BigRational::from_integer(acc)
        } else {
            num_rational::BigRational::new(acc, denom)
        }
    }
}

#[cfg(test)]
mod tests {
    use num_traits::Zero as _;

    use crate::rational;

    fn rat(num: i64, den: i64) -> num_rational::BigRational {
        num_rational::BigRational::new(num_bigint::BigInt::from(num), num_bigint::BigInt::from(den))
    }

    #[test]
    fn common_denom_and_dot_match_direct_rational_arithmetic() {
        let costs = [rat(0, 1), rat(3, 4), rat(-5, 1), rat(7, 6)];
        let vals = [rat(11, 13), rat(2, 9), rat(4, 9), rat(-3, 2)];

        assert_eq!(
            rational::Rational::common_denom(costs.iter()),
            num_bigint::BigInt::from(12)
        );
        assert_eq!(
            rational::Rational::common_denom(vals.iter()),
            num_bigint::BigInt::from(234)
        );

        let expected: num_rational::BigRational = costs.iter().zip(&vals).map(|(c, v)| c * v).sum();
        assert_eq!(rational::Rational::dot(&costs, &vals), expected);

        let int_costs = [rat(2, 1), rat(-3, 1), rat(0, 1)];
        let common_vals = [rat(5, 7), rat(4, 7), rat(9, 7)];
        let expected_int: num_rational::BigRational =
            int_costs.iter().zip(&common_vals).map(|(c, v)| c * v).sum();
        assert_eq!(
            rational::Rational::dot(&int_costs, &common_vals),
            expected_int
        );

        let val_den = num_bigint::BigInt::from(234);
        let val_nums: Vec<num_bigint::BigInt> = vals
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
                &[
                    num_bigint::BigInt::from(5),
                    num_bigint::BigInt::from(4),
                    num_bigint::BigInt::from(9)
                ],
                &num_bigint::BigInt::from(7),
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
            let expected = num_rational::BigRational::from_float(v).unwrap();
            assert_eq!(d.to_rational(), expected, "v={v}");
            for bound in [-1_000_000_i64, -1, 0, 1, 1_000_000] {
                let (num, shift) = d.sub_i64(bound);
                let got = rational::Dyadic::from_bigint_shifted(num, shift);
                assert_eq!(
                    got,
                    &expected
                        - num_rational::BigRational::from_integer(num_bigint::BigInt::from(bound))
                );
            }
        }
        assert!(rational::Dyadic::from_float(f64::NAN).is_none());
        assert!(rational::Dyadic::from_float(f64::INFINITY).is_none());
        assert!(rational::Dyadic::from_float(f64::NEG_INFINITY).is_none());

        assert_eq!(
            rational::Rational::power_of_two_shift(&num_bigint::BigInt::from(1)),
            Some(0)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&(num_bigint::BigInt::from(1) << 127)),
            Some(127)
        );
        assert_eq!(
            rational::Rational::power_of_two_shift(&num_bigint::BigInt::from(6)),
            None
        );

        let factor = 1_000_000_u64;
        for shift in [0_u32, 10, 53, 80] {
            for exp in [-25_i32, -10, 0, 10] {
                let tol = rational::Rational::scaled(10, 10_000_000, exp).unwrap();
                let k = i64::from(shift) + i64::from(exp);
                let mut candidates = vec![
                    num_bigint::BigInt::from(0),
                    num_bigint::BigInt::from(1),
                    num_bigint::BigInt::from(2),
                ];
                if k >= 0 {
                    let exact = (num_bigint::BigInt::from(1) << (k as u32))
                        / num_bigint::BigInt::from(factor);
                    for delta in [-2_i64, -1, 0, 1, 2] {
                        let c = &exact + num_bigint::BigInt::from(delta);
                        if c >= num_bigint::BigInt::from(0) {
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
    fn lcm_and_scaled_handle_negative_and_zero_inputs() {
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-3), &num_bigint::BigInt::from(5)),
            num_bigint::BigInt::from(15)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(1), &num_bigint::BigInt::from(-5)),
            num_bigint::BigInt::from(5)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-5), &num_bigint::BigInt::from(1)),
            num_bigint::BigInt::from(5)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-4), &num_bigint::BigInt::from(-6)),
            num_bigint::BigInt::from(12)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(0), &num_bigint::BigInt::from(5)),
            num_bigint::BigInt::from(0)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(-5), &num_bigint::BigInt::from(0)),
            num_bigint::BigInt::from(0)
        );
        assert_eq!(
            rational::Rational::lcm(&num_bigint::BigInt::from(0), &num_bigint::BigInt::from(0)),
            num_bigint::BigInt::from(0)
        );

        assert_eq!(rational::Rational::scaled(3, 0, 2), None);
        assert_eq!(
            rational::Rational::scaled(3, 4, 3),
            Some(num_rational::BigRational::from_integer(
                num_bigint::BigInt::from(6)
            ))
        );
        assert_eq!(
            rational::Rational::scaled(3, 4, -2),
            Some(num_rational::BigRational::new(
                num_bigint::BigInt::from(3),
                num_bigint::BigInt::from(16)
            ))
        );
        assert_eq!(
            rational::Rational::scaled(0, 7, i32::MIN),
            Some(num_rational::BigRational::zero())
        );
        assert_eq!(
            rational::Rational::scaled(0, -7, i32::MAX),
            Some(num_rational::BigRational::zero())
        );

        let dyad = rational::Dyadic::from_float(0.25).unwrap();
        assert_eq!(dyad.scaled_to(2), Some(num_bigint::BigInt::from(1)));
        assert_eq!(dyad.scaled_to(4), Some(num_bigint::BigInt::from(4)));
        assert_eq!(dyad.scaled_to(1), None);
        assert_eq!(
            rational::Dyadic {
                mantissa: 0,
                exponent: -10
            }
            .scaled_to(0),
            Some(num_bigint::BigInt::from(0))
        );
    }
}
