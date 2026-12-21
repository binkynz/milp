//! Exact 384-bit rational values for safe dual bounds, reduced costs, and Farkas margins.
//!
//! Reduced-cost fixing follows George B. Dantzig, Ray Fulkerson, and Selmer Johnson (1954),
//! "Solution of a large-scale traveling-salesman problem", Journal of the Operations Research
//! Society of America 2(4):393-410, and George L. Nemhauser and Laurence A. Wolsey (1988),
//! Integer and Combinatorial Optimization (Wiley, New York), evaluated strictly in exact
//! 384-bit integer arithmetic so ties survive to tie-breaking.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use crate::{integer, wide};

/// An exact rational number `numerator / (2^exponent * denominator)` backed by signed 384-bit
/// integers with an odd, positive `denominator`.
///
/// Uncorrected dyadic bounds have `denominator == 1`; corrected or shifted bounds may have an odd
/// `denominator > 1` in lowest terms. Exact rounding helpers ([`Value::ceil`], [`Value::floor`],
/// [`Value::ceil_scaled`], [`Value::exceeds`], [`Value::steps_within`]) never rely on floating
/// point.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Value {
    numerator: wide::Wide,
    exponent: u16,
    denominator: wide::Wide,
}

impl Value {
    /// Additive identity (`0`).
    pub const ZERO: Value = Value {
        numerator: wide::Wide::ZERO,
        exponent: 0,
        denominator: wide::Wide::ONE,
    };

    /// Constructs an exact integer value `value`.
    pub fn from_i128(value: i128) -> Value {
        Value::new(wide::Wide::from_i128(value), 0)
    }

    /// Constructs a dyadic value `numerator / 2^exponent`.
    pub fn new(numerator: wide::Wide, exponent: u16) -> Value {
        Value {
            numerator,
            exponent,
            denominator: wide::Wide::ONE,
        }
    }

    /// Constructs `numerator / (2^exponent * denominator)` for a positive `denominator`, moving
    /// its factors of two into the binary exponent and reducing its odd part to lowest terms.
    /// Returns `None` if `denominator <= 0` or the combined exponent overflows `u16`.
    pub fn fraction(
        numerator: wide::Wide,
        exponent: u32,
        denominator: wide::Wide,
    ) -> Option<Value> {
        if denominator.signum() != Ordering::Greater {
            return None;
        }
        let twos = denominator.trailing_zeros();
        let odd = denominator.floor_shr(twos);
        let common = numerator.gcd(odd)?;

        Some(Value {
            numerator: integer::Division::exact(&numerator, &common)?,
            exponent: u16::try_from(exponent.checked_add(twos)?).ok()?,
            denominator: integer::Division::exact(&odd, &common)?,
        })
    }

    /// Constructs `numerator / (2^exponent * denominator)` from arbitrary-width [`integer::Integer`]
    /// parts, reducing to lowest terms before narrowing to 384 bits. Returns `None` if the reduced
    /// value does not fit in 384 bits.
    pub fn lowest<I: integer::Integer>(
        numerator: I,
        exponent: u16,
        denominator: I,
    ) -> Option<Value> {
        let exponent = u32::from(exponent);
        if let (Some(numerator), Some(denominator)) = (numerator.narrow(), denominator.narrow()) {
            return Value::fraction(numerator, exponent, denominator);
        }
        let (numerator, exponent, odd) = Value::reduced(&numerator, exponent, &denominator)?;
        Value::fraction(numerator.narrow()?, exponent, odd.narrow()?)
    }

    /// Returns a dyadic lower bound `floor(v * 2^k) / 2^k <= v` for `v = numerator / (2^exponent * denominator)`,
    /// choosing the largest `k` representable in 384 bits and a 16-bit exponent. Returns `None` if
    /// `v` is too large for any `k` or `denominator <= 0`.
    pub fn floored<I: integer::Integer>(
        numerator: I,
        exponent: u16,
        denominator: I,
    ) -> Option<Value> {
        let (numerator, exponent, odd) =
            Value::reduced(&numerator, u32::from(exponent), &denominator)?;
        let estimate = 382 + i64::from(exponent) + i64::from(odd.bit_length())
            - i64::from(numerator.bit_length());
        [estimate + 1, estimate]
            .into_iter()
            .filter_map(|shift| {
                let shift = u16::try_from(shift.clamp(0, i64::from(u16::MAX))).ok()?;
                let scaled = match u32::from(shift).checked_sub(exponent) {
                    Some(up) => numerator.checked_shl(up)?,
                    None => numerator.floor_shr(exponent - u32::from(shift)),
                };
                let floor = integer::Division::floor(&scaled, &odd)?.narrow()?;
                Some(Value::new(floor, shift))
            })
            .next()
    }

    /// Returns the sign of this value (`Less` for negative, `Equal` for zero, `Greater` for
    /// positive).
    pub fn sign(&self) -> Ordering {
        self.numerator.signum()
    }

    /// Returns the little-endian 64-bit limbs of `|numerator|`.
    pub fn magnitude(&self) -> [u64; 6] {
        self.numerator.magnitude()
    }

    /// Returns the binary exponent `e` in `numerator / (2^e * denominator)`.
    pub fn exponent(&self) -> u16 {
        self.exponent
    }

    /// Returns the little-endian 64-bit limbs of the odd positive denominator (`[1, 0, 0, 0, 0, 0]`
    /// for uncorrected dyadic values).
    pub fn denominator(&self) -> [u64; 6] {
        self.denominator.magnitude()
    }

    /// Returns `ceil(self)` as an exact `i128`, or `None` if the ceiling does not fit in `i128`.
    pub fn ceil(&self) -> Option<i128> {
        self.ceiling()?.to_i128()
    }

    /// Returns `ceil(self * 2^shift)` as an exact `i128`, or `None` on overflow.
    pub fn ceil_scaled(&self, shift: u32) -> Option<i128> {
        let exponent = u32::from(self.exponent);
        let scaled = match shift.checked_sub(exponent) {
            Some(up) => Value {
                numerator: self.numerator.checked_shl(up)?,
                exponent: 0,
                denominator: self.denominator,
            },
            None => Value {
                numerator: self.numerator,
                exponent: u16::try_from(exponent - shift).ok()?,
                denominator: self.denominator,
            },
        };

        scaled.ceil()
    }

    /// Returns `floor(self)` as an exact `i128`, or `None` if the floor does not fit in `i128`.
    pub fn floor(&self) -> Option<i128> {
        let shifted = self.numerator.floor_shr(u32::from(self.exponent));
        if self.dyadic() {
            return shifted.to_i128();
        }
        integer::Division::floor(&shifted, &self.denominator)?.to_i128()
    }

    /// Returns `true` if `self` is strictly greater than `value` in exact arithmetic.
    pub fn exceeds(&self, value: i64) -> bool {
        self.ceiling()
            .is_some_and(|ceiling| ceiling > wide::Wide::from_i128(i128::from(value)))
    }

    /// Compares `self` against `other` exactly over their common denominator, returning `None` if
    /// cross-multiplication leaves the 384-bit range.
    pub fn compare(&self, other: &Value) -> Option<Ordering> {
        let exponent = self.exponent.max(other.exponent);
        let first = self
            .numerator
            .checked_mul(other.denominator)?
            .checked_shl(u32::from(exponent - self.exponent))?;
        let second = other
            .numerator
            .checked_mul(self.denominator)?
            .checked_shl(u32::from(exponent - other.exponent))?;
        Some(first.cmp(&second))
    }

    /// Returns `-self`, or `None` if negating the 384-bit numerator overflows.
    pub fn negated(&self) -> Option<Value> {
        Some(Value {
            numerator: self.numerator.checked_neg()?,
            exponent: self.exponent,
            denominator: self.denominator,
        })
    }

    /// Returns `self + other` in exact arithmetic, or `None` on 384-bit overflow.
    pub fn checked_add(self, other: Value) -> Option<Value> {
        let exponent = self.exponent.max(other.exponent);
        let first = self
            .numerator
            .checked_mul(other.denominator)?
            .checked_shl(u32::from(exponent - self.exponent))?;
        let second = other
            .numerator
            .checked_mul(self.denominator)?
            .checked_shl(u32::from(exponent - other.exponent))?;
        let numerator = first.checked_add(second)?;
        if self.dyadic() && other.dyadic() {
            Some(Value::new(numerator, exponent))
        } else {
            Value::fraction(
                numerator,
                u32::from(exponent),
                self.denominator.checked_mul(other.denominator)?,
            )
        }
    }

    /// Returns `self - other` in exact arithmetic, or `None` on 384-bit overflow.
    pub fn checked_sub(self, other: Value) -> Option<Value> {
        self.checked_add(other.negated()?)
    }

    /// Returns `self * factor` in exact arithmetic, or `None` on 384-bit overflow.
    pub fn checked_mul_i128(self, factor: i128) -> Option<Value> {
        let numerator = self.numerator.checked_mul_i128(factor)?;
        if self.dyadic() {
            Some(Value::new(numerator, self.exponent))
        } else {
            Value::fraction(numerator, u32::from(self.exponent), self.denominator)
        }
    }

    /// Computes `floor((cutoff - self) / step)` in exact arithmetic for reduced-cost fixing,
    /// saturating to `u64::MAX` when the non-negative quotient exceeds `u64::MAX`.
    ///
    /// Returns `None` if `step <= 0`, `self > cutoff`, or intermediate 384-bit arithmetic
    /// overflows.
    pub fn steps_within(&self, step: &Value, cutoff: i64) -> Option<u64> {
        let exponent = self.exponent.max(step.exponent);
        let start = self
            .numerator
            .checked_shl(u32::from(exponent - self.exponent))?;
        let step_numerator = step
            .numerator
            .checked_shl(u32::from(exponent - step.exponent))?;
        let limit = wide::Wide::from_i128(i128::from(cutoff)).checked_shl(u32::from(exponent))?;
        let steps = if self.dyadic() && step.dyadic() {
            limit.checked_sub(start)?.divide(step_numerator)?
        } else {
            // (cutoff - s / (2^e d1)) / (t / (2^e d2)) = (limit * d1 - s) * d2 / (t * d1).
            limit
                .checked_mul(self.denominator)?
                .checked_sub(start)?
                .checked_mul(step.denominator)?
                .divide(step_numerator.checked_mul(self.denominator)?)?
        };

        Some(
            steps
                .to_i128()
                .and_then(|steps| u64::try_from(steps).ok())
                .unwrap_or(u64::MAX),
        )
    }

    /// Returns a floating-point approximation of this value (for display or steering only).
    pub fn approximate(&self) -> f64 {
        let mut value = self.numerator.approximate();
        let mut exponent = u32::from(self.exponent);

        while exponent > 0 && value != 0.0 {
            let step = exponent.min(1000);
            value *= f64::from_bits(u64::from(1023 - step) << 52);
            exponent -= step;
        }
        if self.dyadic() {
            value
        } else {
            value / self.denominator.approximate()
        }
    }

    fn reduced<I: integer::Integer>(
        numerator: &I,
        exponent: u32,
        denominator: &I,
    ) -> Option<(I, u32, I)> {
        if denominator.signum() != Ordering::Greater {
            return None;
        }
        let twos = denominator.trailing_zeros();
        let odd = denominator.floor_shr(twos);
        let common = numerator.gcd(&odd)?;
        let numerator = integer::Division::exact(numerator, &common)?;
        let exponent = exponent.checked_add(twos)?;
        let shared = numerator.trailing_zeros().min(exponent);
        Some((
            numerator.floor_shr(shared),
            exponent - shared,
            integer::Division::exact(&odd, &common)?,
        ))
    }

    fn dyadic(&self) -> bool {
        self.denominator == wide::Wide::ONE
    }

    // ceil(n / (2^e d)) = -floor(floor(-n / 2^e) / d).
    fn ceiling(&self) -> Option<wide::Wide> {
        let shifted = self
            .numerator
            .checked_neg()?
            .floor_shr(u32::from(self.exponent));
        let floor = if self.dyadic() {
            shifted
        } else {
            integer::Division::floor(&shifted, &self.denominator)?
        };
        floor.checked_neg()
    }
}

impl Hash for Value {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.numerator.hash(state);
        self.exponent.hash(state);
        if !self.dyadic() {
            self.denominator.hash(state);
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut value = formatter.debug_struct("Value");
        value
            .field("numerator", &self.numerator)
            .field("exponent", &self.exponent);
        if !self.dyadic() {
            value.field("denominator", &self.denominator);
        }
        value.finish()
    }
}

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use std::hash::{DefaultHasher, Hash as _, Hasher as _};

    use num_traits::{Signed as _, ToPrimitive as _};

    use crate::integer::Integer as _;
    use crate::{value as value_mod, vast, wide};

    fn value(numerator: i128, exponent: u16) -> value_mod::Value {
        value_mod::Value::new(wide::Wide::from_i128(numerator), exponent)
    }

    #[test]
    fn negation_flips_the_sign_and_keeps_the_scale() {
        let negated = value(-12, 2).negated().unwrap();

        assert_eq!(negated.sign(), Ordering::Greater);
        assert_eq!(negated.exponent(), 2);
        assert_eq!(negated.floor(), Some(3));
        assert_eq!(value(0, 5).negated().unwrap().sign(), Ordering::Equal);
    }

    #[test]
    fn a_negated_reduced_cost_gives_the_steps_a_negative_one_cannot() {
        let bound = value(10, 0);
        let reduced = value(-3, 1);

        assert_eq!(bound.steps_within(&reduced, 16), None);
        assert_eq!(bound.steps_within(&reduced.negated().unwrap(), 16), Some(4));
    }

    #[test]
    fn the_scaled_ceiling_is_the_ceiling_on_a_finer_grid() {
        for numerator in [-1_000_i128, -37, -8, -1, 0, 1, 5, 8, 37, 1_000] {
            for exponent in [0_u16, 1, 3, 7] {
                let exact = value(numerator, exponent);

                assert_eq!(exact.ceil_scaled(0), exact.ceil());
                for shift in [1_u32, 2, 3, 10] {
                    let scaled = numerator << shift;
                    let denominator = 1_i128 << exponent;
                    let ceiling = scaled.div_euclid(denominator)
                        + i128::from(scaled.rem_euclid(denominator) != 0);
                    assert_eq!(exact.ceil_scaled(shift), Some(ceiling));
                }
            }
        }
        assert_eq!(value(1, 0).ceil_scaled(200), None);
    }

    fn rational(value: &value_mod::Value) -> num_rational::BigRational {
        let limbs = |limbs: [u64; 6]| {
            let bytes: Vec<u8> = limbs.iter().flat_map(|limb| limb.to_le_bytes()).collect();
            num_bigint::BigUint::from_bytes_le(&bytes)
        };
        let sign = match value.sign() {
            Ordering::Less => num_bigint::Sign::Minus,
            Ordering::Equal => num_bigint::Sign::NoSign,
            Ordering::Greater => num_bigint::Sign::Plus,
        };
        num_rational::BigRational::new(
            num_bigint::BigInt::from_biguint(sign, limbs(value.magnitude())),
            (num_bigint::BigInt::from(1) << value.exponent())
                * num_bigint::BigInt::from_biguint(
                    num_bigint::Sign::Plus,
                    limbs(value.denominator()),
                ),
        )
    }

    #[test]
    fn a_dyadic_value_prints_and_hashes_as_before_the_denominator() {
        let dyadic = value(-12, 2);
        assert_eq!(
            format!("{dyadic:?}"),
            format!(
                "Value {{ numerator: {:?}, exponent: 2 }}",
                wide::Wide::from_i128(-12)
            )
        );
        let mut hashed = DefaultHasher::new();
        dyadic.hash(&mut hashed);
        let mut fields = DefaultHasher::new();
        wide::Wide::from_i128(-12).hash(&mut fields);
        2_u16.hash(&mut fields);
        assert_eq!(hashed.finish(), fields.finish());

        let general =
            value_mod::Value::fraction(wide::Wide::from_i128(-12), 2, wide::Wide::from_i128(9))
                .unwrap();
        assert_eq!(general.denominator(), [3, 0, 0, 0, 0, 0]);
        assert!(format!("{general:?}").contains("denominator"));
        assert_ne!(general, value(-4, 2));
    }

    #[test]
    fn a_fraction_moves_its_twos_into_the_exponent_and_reduces_its_odd_part() {
        let reduced =
            value_mod::Value::fraction(wide::Wide::from_i128(30), 1, wide::Wide::from_i128(24))
                .unwrap();
        assert_eq!(reduced.exponent(), 4);
        assert_eq!(reduced.denominator(), [1, 0, 0, 0, 0, 0]);
        assert_eq!(reduced, value(10, 4));
        assert_eq!(
            value_mod::Value::fraction(wide::Wide::ONE, 0, wide::Wide::ZERO),
            None
        );
        assert_eq!(
            value_mod::Value::fraction(wide::Wide::ONE, 0, wide::Wide::from_i128(-3)),
            None
        );
        assert_eq!(
            value_mod::Value::fraction(
                wide::Wide::ONE,
                u32::from(u16::MAX),
                wide::Wide::from_i128(2)
            ),
            None
        );
    }

    proptest::proptest! {
        // Every method on a general denominator against the same value in rationals.
        #[test]
        fn a_general_value_agrees_with_rationals(
            numerator in proptest::prelude::any::<i64>(),
            exponent in 0_u32..12,
            denominator in 1_i64..100_000,
            step in 1_i64..1_000_000,
            step_exponent in 0_u32..12,
            step_denominator in 1_i64..1_000,
            cutoff in -1_000_000_i64..1_000_000,
            shift in 0_u32..8,
        ) {
            let make = |numerator: i64, exponent: u32, denominator: i64| {
                value_mod::Value::fraction(
                    wide::Wide::from_i128(i128::from(numerator)),
                    exponent,
                    wide::Wide::from_i128(i128::from(denominator)),
                )
                .unwrap()
            };
            let exact = make(numerator, exponent, denominator);
            let x = rational(&exact);
            proptest::prop_assert_eq!(
                &x,
                &num_rational::BigRational::new(numerator.into(), (num_bigint::BigInt::from(denominator)) << exponent)
            );
            proptest::prop_assert_eq!(exact.sign(), numerator.cmp(&0));
            proptest::prop_assert_eq!(exact.floor(), x.floor().to_integer().to_i128());
            proptest::prop_assert_eq!(exact.ceil(), x.ceil().to_integer().to_i128());
            let scaled = &x * num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << shift);
            proptest::prop_assert_eq!(exact.ceil_scaled(shift), scaled.ceil().to_integer().to_i128());
            proptest::prop_assert_eq!(
                exact.exceeds(cutoff),
                x > num_rational::BigRational::from_integer(cutoff.into())
            );
            let negated = exact.negated().unwrap();
            proptest::prop_assert_eq!(rational(&negated), -x.clone());
            let approximate = x.to_f64().unwrap();
            proptest::prop_assert!((exact.approximate() - approximate).abs() <= approximate.abs() * 1e-12);

            let step = make(step, step_exponent, step_denominator);
            let room = num_rational::BigRational::from_integer(cutoff.into()) - &x;
            let expected = if room < num_rational::BigRational::from_integer(0.into()) {
                None
            } else {
                Some((room / rational(&step)).floor().to_integer().to_u64().unwrap_or(u64::MAX))
            };
            proptest::prop_assert_eq!(exact.steps_within(&step, cutoff), expected);
            proptest::prop_assert_eq!(exact.compare(&step), Some(x.cmp(&rational(&step))));
            proptest::prop_assert_eq!(step.compare(&exact), Some(rational(&step).cmp(&x)));
        }
    }

    // A wide value from i64 factors: a product of `factors` of them, each up to 2^63.
    fn vast_product(factors: &[i64]) -> crate::vast::Vast {
        factors
            .iter()
            .fold(crate::vast::Vast::ONE, |product, &factor| {
                product.checked_mul_i128(i128::from(factor)).unwrap()
            })
    }

    fn big_of(value: crate::vast::Vast) -> num_bigint::BigInt {
        let negative = value.is_negative();
        let mut rest = if negative {
            value.checked_neg().unwrap()
        } else {
            value
        };
        let mut magnitude = num_bigint::BigInt::from(0);
        let mut place = 0_u32;
        while rest != crate::vast::Vast::ZERO {
            let digit = rest.low(64).to_i128().unwrap();
            magnitude += num_bigint::BigInt::from(digit) << place;
            rest = rest.floor_shr(64);
            place += 64;
        }
        if negative { -magnitude } else { magnitude }
    }

    #[test]
    fn a_wide_value_that_fits_is_the_same_value_and_one_that_does_not_is_refused() {
        // 6 · 2^400 / (2^410 · 9) = 2 / (2^10 · 3): only the reduced parts fit.
        let numerator = vast::Vast::from_i128(6).checked_shl(400).unwrap();
        let reduced = value_mod::Value::lowest(numerator, 410, vast::Vast::from_i128(9)).unwrap();
        assert_eq!(
            rational(&reduced),
            num_rational::BigRational::new(2.into(), num_bigint::BigInt::from(3 << 10))
        );
        let wide = value_mod::Value::lowest(wide::Wide::from_i128(6), 3, wide::Wide::from_i128(9));
        assert_eq!(
            wide,
            value_mod::Value::fraction(wide::Wide::from_i128(6), 3, wide::Wide::from_i128(9))
        );
        let past = vast_product(&[i64::MAX; 7]);
        assert_eq!(value_mod::Value::lowest(past, 0, vast::Vast::ONE), None);
    }

    proptest::proptest! {
        // The floor of a wide value onto the finest grid a value holds: at most the value, within
        // one step of that grid, and one step finer would not fit.
        #[test]
        fn a_floored_value_is_the_floor_on_the_finest_grid_that_fits(
            numerator in proptest::collection::vec(proptest::prelude::any::<i64>(), 1..12),
            denominator in proptest::collection::vec(1_i64..i64::MAX, 0..12),
            exponent in 0_u16..600,
        ) {
            let (top, bottom) = (vast_product(&numerator), vast_product(&denominator));
            let exact = num_rational::BigRational::new(big_of(top), big_of(bottom) << exponent);
            let Some(floored) = value_mod::Value::floored(top, exponent, bottom) else {
                // Only a value past 2^383 in magnitude has no grid.
                proptest::prop_assert!(exact.abs() >= num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << 382_u32));
                return Ok(());
            };
            proptest::prop_assert_eq!(floored.denominator(), [1, 0, 0, 0, 0, 0]);
            let grid = num_rational::BigRational::from_integer(num_bigint::BigInt::from(1) << u32::from(floored.exponent()));
            proptest::prop_assert_eq!(rational(&floored), (&exact * &grid).floor() / &grid);
            if floored.exponent() < u16::MAX {
                let finer = &grid * num_rational::BigRational::from_integer(num_bigint::BigInt::from(4));
                let numerator = (&exact * &finer).floor().to_integer();
                proptest::prop_assert!(numerator.bits() >= 383);
            }
        }
    }
}
