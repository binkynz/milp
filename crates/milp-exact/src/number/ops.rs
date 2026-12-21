//! Trait implementations and arbitrary-precision scaling, parsing, and limb helpers for
//! [`super::Rational`].

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};
use std::str::FromStr;

use num_traits::{Signed as _, ToPrimitive as _, Zero as _};

use crate::{decimal, integer, number, wide};

impl Default for number::Rational {
    fn default() -> Self {
        number::Rational::zero()
    }
}

impl fmt::Debug for number::Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            number::Repr::Small { numer, denom } => formatter
                .debug_struct("Rational")
                .field("numer", numer)
                .field("denom", denom)
                .finish(),
            number::Repr::Big(value) => formatter
                .debug_struct("Rational")
                .field("numer", value.numer())
                .field("denom", value.denom())
                .finish(),
        }
    }
}

impl fmt::Display for number::Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            number::Repr::Small { numer, denom: 1 } => write!(formatter, "{numer}"),
            number::Repr::Small { numer, denom } => write!(formatter, "{numer}/{denom}"),
            number::Repr::Big(value) => write!(formatter, "{value}"),
        }
    }
}

impl PartialEq for number::Rational {
    fn eq(&self, other: &Self) -> bool {
        match (&self.repr, &other.repr) {
            (
                number::Repr::Small {
                    numer: n1,
                    denom: d1,
                },
                number::Repr::Small {
                    numer: n2,
                    denom: d2,
                },
            ) => n1 == n2 && d1 == d2,
            (number::Repr::Big(a), number::Repr::Big(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for number::Rational {}

impl Hash for number::Rational {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.repr {
            number::Repr::Small { numer, denom } => {
                0_u8.hash(state);
                numer.hash(state);
                denom.hash(state);
            }
            number::Repr::Big(value) => {
                1_u8.hash(state);
                value.hash(state);
            }
        }
    }
}

impl PartialOrd for number::Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for number::Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.repr, &other.repr) {
            (
                number::Repr::Small { numer: a, denom: b },
                number::Repr::Small { numer: c, denom: d },
            ) => {
                let sign_cmp = a.cmp(&0).cmp(&c.cmp(&0));
                if sign_cmp != Ordering::Equal {
                    return sign_cmp;
                }
                if b == d {
                    return a.cmp(c);
                }
                if let (Some(left), Some(right)) = (
                    wide::Wide::from_i128(*a).checked_mul_i128(*d),
                    wide::Wide::from_i128(*c).checked_mul_i128(*b),
                ) && let Some(diff) = left.checked_sub(right)
                {
                    return diff.signum();
                }

                (num_bigint::BigInt::from(*a) * num_bigint::BigInt::from(*d))
                    .cmp(&(num_bigint::BigInt::from(*c) * num_bigint::BigInt::from(*b)))
            }
            (number::Repr::Big(a), number::Repr::Big(b)) => a.cmp(b),
            (number::Repr::Small { numer, denom }, number::Repr::Big(other_big)) => {
                let sign_cmp = numer
                    .cmp(&0)
                    .cmp(&other_big.numer().cmp(&num_bigint::BigInt::zero()));
                if sign_cmp != Ordering::Equal {
                    return sign_cmp;
                }

                (num_bigint::BigInt::from(*numer) * other_big.denom())
                    .cmp(&(other_big.numer() * num_bigint::BigInt::from(*denom)))
            }
            (number::Repr::Big(_), number::Repr::Small { .. }) => other.cmp(self).reverse(),
        }
    }
}

impl Add<&number::Rational> for &number::Rational {
    type Output = number::Rational;

    fn add(self, rhs: &number::Rational) -> number::Rational {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if let (
            number::Repr::Small { numer: a, denom: b },
            number::Repr::Small { numer: c, denom: d },
        ) = (&self.repr, &rhs.repr)
            && let Some(sum) = number::Rational::add_small(*a, *b, *c, *d)
        {
            return sum;
        }

        number::Rational::from_big(self.to_big_rational() + rhs.to_big_rational())
    }
}

impl Sub<&number::Rational> for &number::Rational {
    type Output = number::Rational;

    fn sub(self, rhs: &number::Rational) -> number::Rational {
        if rhs.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return rhs.negated();
        }
        if let (
            number::Repr::Small { numer: a, denom: b },
            number::Repr::Small { numer: c, denom: d },
        ) = (&self.repr, &rhs.repr)
            && let Some(neg_c) = c.checked_neg()
            && let Some(diff) = number::Rational::add_small(*a, *b, neg_c, *d)
        {
            return diff;
        }

        number::Rational::from_big(self.to_big_rational() - rhs.to_big_rational())
    }
}

impl Mul<&number::Rational> for &number::Rational {
    type Output = number::Rational;

    fn mul(self, rhs: &number::Rational) -> number::Rational {
        if self.is_zero() || rhs.is_zero() {
            return number::Rational::zero();
        }
        match (&self.repr, &rhs.repr) {
            (
                number::Repr::Small { numer: a, denom: b },
                number::Repr::Small { numer: c, denom: d },
            ) => {
                if let Some(prod) = number::Rational::mul_small(*a, *b, *c, *d) {
                    return prod;
                }
            }
            (number::Repr::Big(big), number::Repr::Small { numer: c, denom: d }) => {
                return scale_big_ratio(big, c.unsigned_abs(), d.unsigned_abs(), *c < 0);
            }
            (number::Repr::Small { numer: c, denom: d }, number::Repr::Big(big)) => {
                return scale_big_ratio(big, c.unsigned_abs(), d.unsigned_abs(), *c < 0);
            }
            (number::Repr::Big(_), number::Repr::Big(_)) => {}
        }

        number::Rational::from_big(self.to_big_rational() * rhs.to_big_rational())
    }
}

impl Neg for &number::Rational {
    type Output = number::Rational;

    fn neg(self) -> number::Rational {
        self.negated()
    }
}

impl Neg for number::Rational {
    type Output = number::Rational;

    fn neg(self) -> number::Rational {
        match self.repr {
            number::Repr::Small { numer, denom } => match numer.checked_neg() {
                Some(neg) => number::Rational {
                    repr: number::Repr::Small { numer: neg, denom },
                },
                None => number::Rational::from_big(num_rational::BigRational::new_raw(
                    -num_bigint::BigInt::from(numer),
                    num_bigint::BigInt::from(denom),
                )),
            },
            number::Repr::Big(value) => number::Rational::from_big(-*value),
        }
    }
}

macro_rules! forward_binary_op {
    ($trait:ident, $method:ident) => {
        impl $trait<number::Rational> for number::Rational {
            type Output = number::Rational;

            #[inline]
            fn $method(self, rhs: number::Rational) -> number::Rational {
                (&self).$method(&rhs)
            }
        }

        impl $trait<&number::Rational> for number::Rational {
            type Output = number::Rational;

            #[inline]
            fn $method(self, rhs: &number::Rational) -> number::Rational {
                (&self).$method(rhs)
            }
        }

        impl $trait<number::Rational> for &number::Rational {
            type Output = number::Rational;

            #[inline]
            fn $method(self, rhs: number::Rational) -> number::Rational {
                self.$method(&rhs)
            }
        }
    };
}

forward_binary_op!(Add, add);
forward_binary_op!(Sub, sub);
forward_binary_op!(Mul, mul);

impl AddAssign<number::Rational> for number::Rational {
    #[inline]
    fn add_assign(&mut self, rhs: number::Rational) {
        let lhs = std::mem::take(self);
        *self = lhs + rhs;
    }
}

impl AddAssign<&number::Rational> for number::Rational {
    #[inline]
    fn add_assign(&mut self, rhs: &number::Rational) {
        let lhs = std::mem::take(self);
        *self = lhs + rhs;
    }
}

impl SubAssign<number::Rational> for number::Rational {
    #[inline]
    fn sub_assign(&mut self, rhs: number::Rational) {
        let lhs = std::mem::take(self);
        *self = lhs - rhs;
    }
}

impl SubAssign<&number::Rational> for number::Rational {
    #[inline]
    fn sub_assign(&mut self, rhs: &number::Rational) {
        let lhs = std::mem::take(self);
        *self = lhs - rhs;
    }
}

impl From<i32> for number::Rational {
    #[inline]
    fn from(value: i32) -> Self {
        number::Rational {
            repr: number::Repr::Small {
                numer: i128::from(value),
                denom: 1,
            },
        }
    }
}

impl From<i64> for number::Rational {
    #[inline]
    fn from(value: i64) -> Self {
        number::Rational {
            repr: number::Repr::Small {
                numer: i128::from(value),
                denom: 1,
            },
        }
    }
}

impl From<i128> for number::Rational {
    #[inline]
    fn from(value: i128) -> Self {
        number::Rational {
            repr: number::Repr::Small {
                numer: value,
                denom: 1,
            },
        }
    }
}

impl From<num_bigint::BigInt> for number::Rational {
    fn from(value: num_bigint::BigInt) -> Self {
        match value.to_i128() {
            Some(small) => number::Rational::from(small),
            None => number::Rational {
                repr: number::Repr::Big(Box::new(num_rational::BigRational::from_integer(value))),
            },
        }
    }
}

impl From<num_rational::BigRational> for number::Rational {
    fn from(value: num_rational::BigRational) -> Self {
        number::Rational::from_big(value)
    }
}

impl From<&decimal::Decimal> for number::Rational {
    fn from(value: &decimal::Decimal) -> Self {
        number::Rational::from_decimal(value)
    }
}

impl FromStr for number::Rational {
    type Err = number::NumericError;

    fn from_str(text: &str) -> Result<Self, number::NumericError> {
        if let Some((num_str, den_str)) = text.split_once('/') {
            let numer = parse_signed_integer(num_str)?;
            let denom = parse_signed_integer(den_str)?;
            if denom.is_zero() {
                return Err(number::NumericError::ZeroDenominator);
            }
            if let (Some(n), Some(d)) = (numer.to_i128(), denom.to_i128()) {
                return number::Rational::new(n, d);
            }
            return Ok(number::Rational::from_big(num_rational::BigRational::new(
                numer, denom,
            )));
        }

        match decimal::Decimal::from_str(text) {
            Ok(dec) => Ok(number::Rational::from_decimal(&dec)),
            Err(decimal::Error::Exponent { exponent }) => {
                Err(number::NumericError::ExponentOutOfRange { exponent })
            }
            Err(decimal::Error::Invalid { .. }) => Err(number::NumericError::InvalidLiteral),
        }
    }
}

fn parse_signed_integer(text: &str) -> Result<num_bigint::BigInt, number::NumericError> {
    let digits = text
        .strip_prefix('-')
        .or_else(|| text.strip_prefix('+'))
        .unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(number::NumericError::InvalidLiteral);
    }

    text.parse::<num_bigint::BigInt>()
        .map_err(|_| number::NumericError::InvalidLiteral)
}

fn biguint_rem_u128(value: &num_bigint::BigUint, modulus: u128) -> u128 {
    if modulus <= 1 {
        return 0;
    }
    if modulus <= u128::from(u64::MAX) {
        let mut rem = 0_u128;
        for limb in value.iter_u64_digits().rev() {
            rem = ((rem << 64) | u128::from(limb)) % modulus;
        }

        return rem;
    }

    let mod_big = num_bigint::BigUint::from(modulus);
    (value % &mod_big).to_u128().unwrap_or(0)
}

pub(super) fn scale_big_ratio(
    big: &num_rational::BigRational,
    num_mag: u128,
    den_mag: u128,
    flip_sign: bool,
) -> number::Rational {
    if num_mag == 0 {
        return number::Rational::zero();
    }
    if num_mag == 1 && den_mag == 1 {
        return if flip_sign {
            number::Rational::from_big(-big)
        } else {
            number::Rational::from_big(big.clone())
        };
    }

    let p_abs = big.numer().magnitude();
    let q_abs = big.denom().magnitude();
    let neg = big.numer().is_negative() ^ flip_sign;

    let g1 = if den_mag == 1 {
        1
    } else {
        integer::gcd_u128(biguint_rem_u128(p_abs, den_mag), den_mag)
    };
    let g2 = if num_mag == 1 {
        1
    } else {
        integer::gcd_u128(biguint_rem_u128(q_abs, num_mag), num_mag)
    };

    let p_scale = num_mag / g2;
    let q_scale = den_mag / g1;

    let mut num_abs = if g1 == 1 {
        p_abs.clone()
    } else {
        p_abs / num_bigint::BigUint::from(g1)
    };
    if p_scale > 1 {
        num_abs *= num_bigint::BigUint::from(p_scale);
    }

    let mut den_abs = if g2 == 1 {
        q_abs.clone()
    } else {
        q_abs / num_bigint::BigUint::from(g2)
    };
    if q_scale > 1 {
        den_abs *= num_bigint::BigUint::from(q_scale);
    }

    let sign = if neg {
        num_bigint::Sign::Minus
    } else {
        num_bigint::Sign::Plus
    };
    let numer = num_bigint::BigInt::from_biguint(sign, num_abs);
    let denom = num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, den_abs);

    number::Rational::from_big(num_rational::BigRational::new_raw(numer, denom))
}

pub(super) fn signed_u128_to_i128(value: u128, negative: bool) -> Option<i128> {
    if !negative {
        return i128::try_from(value).ok();
    }
    if value == i128::MIN.unsigned_abs() {
        return Some(i128::MIN);
    }
    i128::try_from(value).ok().map(|v| -v)
}

pub(super) fn limbs_to_u128(limbs: [u64; 6]) -> Option<u128> {
    let [l0, l1, l2, l3, l4, l5] = limbs;
    if (l2 | l3 | l4 | l5) != 0 {
        return None;
    }

    Some(u128::from(l0) | (u128::from(l1) << 64))
}

pub(super) fn limbs_to_biguint(limbs: [u64; 6]) -> num_bigint::BigUint {
    let mut bytes = [0_u8; 48];
    for (chunk, limb) in bytes.chunks_exact_mut(8).zip(limbs) {
        chunk.copy_from_slice(&limb.to_le_bytes());
    }

    num_bigint::BigUint::from_bytes_le(&bytes)
}

pub(super) fn big_rational_to_f64(value: &num_rational::BigRational) -> f64 {
    if value.is_zero() {
        return 0.0;
    }
    let negative = value.is_negative();
    let num_mag = value.numer().magnitude();
    let den_mag = value.denom().magnitude();
    let num_bits = num_mag.bits();
    let den_bits = den_mag.bits();

    let (Ok(nb), Ok(db)) = (i64::try_from(num_bits), i64::try_from(den_bits)) else {
        return if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    };
    let bit_diff = nb - db;
    if bit_diff > 1025 {
        return if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if bit_diff < -1076 {
        return if negative { -0.0 } else { 0.0 };
    }

    let shift_n = num_bits.saturating_sub(120);
    let shift_d = den_bits.saturating_sub(120);
    let n_top = (num_mag >> shift_n).to_u128().unwrap_or(0) as f64;
    let d_top = (den_mag >> shift_d).to_u128().unwrap_or(1) as f64;
    let mut scaled = n_top / d_top;

    let mut exp_diff = i64::try_from(shift_n).unwrap_or(0) - i64::try_from(shift_d).unwrap_or(0);
    while exp_diff > 0 {
        let step = u32::try_from(exp_diff.min(512)).unwrap_or(512);
        scaled *= f64::from_bits((1023 + u64::from(step)) << 52);
        exp_diff -= i64::from(step);
    }
    while exp_diff < 0 {
        let step = u32::try_from((-exp_diff).min(512)).unwrap_or(512);
        scaled *= f64::from_bits((1023 - u64::from(step)) << 52);
        exp_diff += i64::from(step);
    }

    if negative { -scaled } else { scaled }
}
