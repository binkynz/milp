//! Exact canonical rational numbers backed by an inline `i128` fast path.
//!
//! [`Rational`] stores reduced fractions `numer / denom` with `denom > 0` inline whenever both
//! numerator and denominator fit in `i128` (and `0` canonically as `0 / 1`), spilling
//! transparently to a boxed [`BigRational`] when operands exceed 128 bits and normalizing back to
//! the inline representation whenever the reduced result fits in `i128`.
//!
//! Arithmetic avoids panicking division by exposing [`Rational::checked_div`] instead of `Div`,
//! and accelerates inline addition, subtraction, multiplication, and division via Euclidean
//! cross-cancellation following Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2:
//! Seminumerical Algorithms, 3rd edition, Section 4.5.1.

use std::cmp::Ordering;
use std::error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, Mul, Neg, Sub};
use std::str::FromStr;

use num_bigint::{BigInt, BigUint, Sign};
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use crate::{decimal, rational, value, wide};

#[derive(Clone, Debug)]
enum Repr {
    Small { numer: i128, denom: i128 },
    Big(Box<BigRational>),
}

/// Exact canonical rational number with an inline `i128 / i128` fast path.
///
/// Every value is stored in lowest terms with a positive denominator, with zero uniquely
/// represented as `0 / 1`. Any operation whose reduced numerator and denominator both fit in
/// `i128` normalizes back to the allocation-free inline representation.
#[derive(Clone)]
pub struct Rational {
    repr: Repr,
}

/// Errors returned when constructing or parsing a [`Rational`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum NumericError {
    /// A fraction was constructed or parsed with a zero denominator.
    ZeroDenominator,
    /// A decimal literal's normalized exponent exceeds the supported range.
    ExponentOutOfRange {
        /// The out-of-range base-10 exponent.
        exponent: i64,
    },
    /// Input text is not a valid integer, fraction, or decimal literal.
    InvalidLiteral,
}

impl fmt::Display for NumericError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NumericError::ZeroDenominator => formatter.write_str("rational denominator is zero"),
            NumericError::ExponentOutOfRange { exponent } => {
                write!(
                    formatter,
                    "decimal exponent {exponent} is beyond the supported range"
                )
            }
            NumericError::InvalidLiteral => formatter.write_str("invalid rational literal"),
        }
    }
}

impl error::Error for NumericError {}

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<Rational>();

impl Rational {
    /// Returns the additive identity (`0`).
    #[inline]
    pub const fn zero() -> Self {
        Rational {
            repr: Repr::Small { numer: 0, denom: 1 },
        }
    }

    /// Returns the multiplicative identity (`1`).
    #[inline]
    pub const fn one() -> Self {
        Rational {
            repr: Repr::Small { numer: 1, denom: 1 },
        }
    }

    /// Constructs a canonical rational from `numer / denom`, returning
    /// [`NumericError::ZeroDenominator`] when `denom == 0`.
    pub fn new(numer: i128, denom: i128) -> Result<Self, NumericError> {
        if denom == 0 {
            return Err(NumericError::ZeroDenominator);
        }
        if numer == 0 {
            return Ok(Rational::zero());
        }
        let negative = (numer < 0) ^ (denom < 0);

        Ok(Rational::from_u128_parts(
            numer.unsigned_abs(),
            denom.unsigned_abs(),
            negative,
        ))
    }

    /// Constructs a canonical [`Rational`] from arbitrary-precision `numer / denom`, accelerating
    /// reduction with Lehmer GCD and returning [`NumericError::ZeroDenominator`] if `denom == 0`.
    pub fn from_bigint_parts(numer: BigInt, denom: BigInt) -> Result<Self, NumericError> {
        if denom.is_zero() {
            return Err(NumericError::ZeroDenominator);
        }
        if numer.is_zero() {
            return Ok(Rational::zero());
        }
        if let (Some(n), Some(d)) = (numer.to_i128(), denom.to_i128()) {
            return Rational::new(n, d);
        }

        let negative = numer.is_negative() ^ denom.is_negative();
        let n_abs = numer.into_parts().1;
        let d_abs = denom.into_parts().1;
        if d_abs.is_one() {
            let signed_n = if negative {
                BigInt::from_biguint(Sign::Minus, n_abs)
            } else {
                BigInt::from_biguint(Sign::Plus, n_abs)
            };

            return Ok(Rational::from_big(BigRational::from_integer(signed_n)));
        }

        let g = rational::gcd_biguint(n_abs.clone(), d_abs.clone());
        let (rn_abs, rd_abs) = if g.is_one() {
            (n_abs, d_abs)
        } else {
            (n_abs / &g, d_abs / &g)
        };
        let sign = if negative { Sign::Minus } else { Sign::Plus };
        let reduced_n = BigInt::from_biguint(sign, rn_abs);
        let reduced_d = BigInt::from_biguint(Sign::Plus, rd_abs);

        Ok(Rational::from_big(BigRational::new_raw(
            reduced_n, reduced_d,
        )))
    }

    /// Converts a [`BigRational`] into a canonical [`Rational`], normalizing inline whenever both
    /// reduced components fit in `i128`.
    pub fn from_big(value: BigRational) -> Self {
        if value.is_zero() {
            return Rational::zero();
        }
        if let (Some(numer), Some(denom)) = (value.numer().to_i128(), value.denom().to_i128())
            && denom > 0
        {
            return Rational {
                repr: Repr::Small { numer, denom },
            };
        }

        Rational {
            repr: Repr::Big(Box::new(value)),
        }
    }

    /// Converts an exact base-10 [`decimal::Decimal`] into a canonical [`Rational`].
    pub fn from_decimal(value: &decimal::Decimal) -> Self {
        if value.is_zero() {
            return Rational::zero();
        }
        if let Some(mantissa) = value.mantissa_i128() {
            let exponent = value.exponent();
            if exponent == 0 {
                return Rational::from(mantissa);
            }
            if exponent > 0
                && let Some(power) = 10_i128.checked_pow(exponent.unsigned_abs())
                && let Some(product) = mantissa.checked_mul(power)
            {
                return Rational::from(product);
            }
            if exponent < 0
                && let Some(power) = 10_u128.checked_pow(exponent.unsigned_abs())
            {
                return Rational::from_u128_parts(mantissa.unsigned_abs(), power, mantissa < 0);
            }
        }

        Rational::from_big(value.rational())
    }

    /// Losslessly converts a 384-bit [`value::Value`] (`numerator / (2^exponent * denominator)`)
    /// into a canonical [`Rational`].
    pub fn from_value(value: value::Value) -> Self {
        let sign = value.sign();
        if sign == Ordering::Equal {
            return Rational::zero();
        }
        let negative = sign == Ordering::Less;
        let mag_limbs = value.magnitude();
        let den_limbs = value.denominator();
        let exp = u32::from(value.exponent());

        if let (Some(mag), Some(den_odd)) = (limbs_to_u128(mag_limbs), limbs_to_u128(den_limbs)) {
            let shared = mag.trailing_zeros().min(exp);
            let reduced_mag = mag >> shared;
            let rem_exp = exp - shared;
            if rem_exp < 128
                && let Some(den_shifted) = den_odd.checked_shl(rem_exp)
            {
                return Rational::from_u128_parts(reduced_mag, den_shifted, negative);
            }
        }

        let numer_abs = BigInt::from_biguint(Sign::Plus, limbs_to_biguint(mag_limbs));
        let numer = if negative { -numer_abs } else { numer_abs };
        let denom = BigInt::from_biguint(Sign::Plus, limbs_to_biguint(den_limbs)) << exp;

        Rational::from_big(BigRational::new(numer, denom))
    }

    /// Returns this value as an owned [`BigRational`].
    pub fn to_big_rational(&self) -> BigRational {
        match &self.repr {
            Repr::Small { numer, denom } => {
                if *denom == 1 {
                    BigRational::from_integer(BigInt::from(*numer))
                } else {
                    BigRational::new_raw(BigInt::from(*numer), BigInt::from(*denom))
                }
            }
            Repr::Big(value) => (**value).clone(),
        }
    }

    /// Consumes `self` and returns it as a [`BigRational`].
    pub fn into_big_rational(self) -> BigRational {
        match self.repr {
            Repr::Small { numer, denom } => {
                if denom == 1 {
                    BigRational::from_integer(BigInt::from(numer))
                } else {
                    BigRational::new_raw(BigInt::from(numer), BigInt::from(denom))
                }
            }
            Repr::Big(value) => *value,
        }
    }

    /// Returns the exact `i128` value if `self` is an integer that fits in `i128`.
    #[inline]
    pub fn as_i128(&self) -> Option<i128> {
        match &self.repr {
            Repr::Small { numer, denom: 1 } => Some(*numer),
            _ => None,
        }
    }

    /// Returns `(numer, denom)` if both reduced components fit in `i128`.
    #[inline]
    pub fn as_ratio_i128(&self) -> Option<(i128, i128)> {
        match &self.repr {
            Repr::Small { numer, denom } => Some((*numer, *denom)),
            Repr::Big(_) => None,
        }
    }

    /// Returns `true` if `self == 0`.
    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self.repr, Repr::Small { numer: 0, denom: 1 })
    }

    /// Returns `true` if `self` is an integer (`denom == 1`).
    #[inline]
    pub fn is_integer(&self) -> bool {
        match &self.repr {
            Repr::Small { denom, .. } => *denom == 1,
            Repr::Big(value) => value.is_integer(),
        }
    }

    /// Returns `true` if `self > 0`.
    #[inline]
    pub fn is_positive(&self) -> bool {
        match &self.repr {
            Repr::Small { numer, .. } => *numer > 0,
            Repr::Big(value) => value.is_positive(),
        }
    }

    /// Returns `true` if `self < 0`.
    #[inline]
    pub fn is_negative(&self) -> bool {
        match &self.repr {
            Repr::Small { numer, .. } => *numer < 0,
            Repr::Big(value) => value.is_negative(),
        }
    }

    /// Returns `|self|`.
    pub fn abs(&self) -> Self {
        match &self.repr {
            Repr::Small { numer, denom } => match numer.checked_abs() {
                Some(abs) => Rational {
                    repr: Repr::Small {
                        numer: abs,
                        denom: *denom,
                    },
                },
                None => Rational::from_big(BigRational::new_raw(
                    -BigInt::from(*numer),
                    BigInt::from(*denom),
                )),
            },
            Repr::Big(value) => Rational::from_big(value.abs()),
        }
    }

    /// Returns `-self`.
    pub fn negated(&self) -> Self {
        match &self.repr {
            Repr::Small { numer, denom } => match numer.checked_neg() {
                Some(neg) => Rational {
                    repr: Repr::Small {
                        numer: neg,
                        denom: *denom,
                    },
                },
                None => Rational::from_big(BigRational::new_raw(
                    -BigInt::from(*numer),
                    BigInt::from(*denom),
                )),
            },
            Repr::Big(value) => Rational::from_big(-value.as_ref()),
        }
    }

    /// Returns `floor(self)` as an exact [`BigInt`].
    pub fn floor_bigint(&self) -> BigInt {
        match &self.repr {
            Repr::Small { numer, denom } => BigInt::from(numer.div_euclid(*denom)),
            Repr::Big(value) => value.floor().to_integer(),
        }
    }

    /// Returns `ceil(self)` as an exact [`BigInt`].
    pub fn ceil_bigint(&self) -> BigInt {
        match &self.repr {
            Repr::Small { numer, denom } => {
                let quotient = numer.div_euclid(*denom);
                let remainder = numer.rem_euclid(*denom);
                BigInt::from(quotient) + BigInt::from(i8::from(remainder != 0))
            }
            Repr::Big(value) => value.ceil().to_integer(),
        }
    }

    /// Returns a floating-point approximation of `self` (for display or steering only).
    pub fn to_f64_lossy(&self) -> f64 {
        match &self.repr {
            Repr::Small { numer, denom } => (*numer as f64) / (*denom as f64),
            Repr::Big(value) => big_rational_to_f64(value),
        }
    }

    /// Computes `self / rhs`, returning `None` if `rhs == 0`.
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        if rhs.is_zero() {
            return None;
        }
        if self.is_zero() {
            return Some(Rational::zero());
        }
        match (&self.repr, &rhs.repr) {
            (Repr::Small { numer: a, denom: b }, Repr::Small { numer: c, denom: d }) => {
                let negative = (*a < 0) ^ (*c < 0);
                let a_abs = a.unsigned_abs();
                let b_abs = b.unsigned_abs();
                let c_abs = c.unsigned_abs();
                let d_abs = d.unsigned_abs();
                let g_ac = gcd_u128(a_abs, c_abs);
                let g_bd = gcd_u128(b_abs, d_abs);
                if let (Some(num), Some(den)) = (
                    (a_abs / g_ac).checked_mul(d_abs / g_bd),
                    (b_abs / g_bd).checked_mul(c_abs / g_ac),
                ) {
                    return Some(Rational::from_u128_parts_reduced(num, den, negative));
                }
            }
            (Repr::Big(big), Repr::Small { numer: c, denom: d }) => {
                return Some(scale_big_ratio(
                    big,
                    d.unsigned_abs(),
                    c.unsigned_abs(),
                    *c < 0,
                ));
            }
            _ => {}
        }

        Some(Rational::from_big(
            self.to_big_rational() / rhs.to_big_rational(),
        ))
    }

    fn from_u128_parts(numer: u128, denom: u128, negative: bool) -> Self {
        if numer == 0 {
            return Rational::zero();
        }
        let g = gcd_u128(numer, denom);

        Rational::from_u128_parts_reduced(numer / g, denom / g, negative)
    }

    fn from_u128_parts_reduced(numer: u128, denom: u128, negative: bool) -> Self {
        if numer == 0 {
            return Rational::zero();
        }
        if let Some(signed_num) = signed_u128_to_i128(numer, negative)
            && let Ok(signed_den) = i128::try_from(denom)
        {
            return Rational {
                repr: Repr::Small {
                    numer: signed_num,
                    denom: signed_den,
                },
            };
        }
        let big_num = BigInt::from(numer);
        let signed_big = if negative { -big_num } else { big_num };

        Rational {
            repr: Repr::Big(Box::new(BigRational::new_raw(
                signed_big,
                BigInt::from(denom),
            ))),
        }
    }

    fn add_small(a: i128, b: i128, c: i128, d: i128) -> Option<Self> {
        let g = gcd_u128(b.unsigned_abs(), d.unsigned_abs());
        let g_i128 = i128::try_from(g).ok()?;
        let b1 = b / g_i128;
        let d1 = d / g_i128;
        let t1 = a.checked_mul(d1)?;
        let t2 = c.checked_mul(b1)?;
        let num = t1.checked_add(t2)?;
        if num == 0 {
            return Some(Rational::zero());
        }
        let den = b1.checked_mul(d)?;
        let g2 = gcd_u128(num.unsigned_abs(), g);
        let g2_i128 = i128::try_from(g2).ok()?;

        Some(Rational {
            repr: Repr::Small {
                numer: num / g2_i128,
                denom: den / g2_i128,
            },
        })
    }

    fn mul_small(a: i128, b: i128, c: i128, d: i128) -> Option<Self> {
        let negative = (a < 0) ^ (c < 0);
        let a_abs = a.unsigned_abs();
        let b_abs = b.unsigned_abs();
        let c_abs = c.unsigned_abs();
        let d_abs = d.unsigned_abs();
        let g1 = gcd_u128(a_abs, d_abs);
        let g2 = gcd_u128(c_abs, b_abs);
        let num = (a_abs / g1).checked_mul(c_abs / g2)?;
        let den = (b_abs / g2).checked_mul(d_abs / g1)?;

        Some(Rational::from_u128_parts_reduced(num, den, negative))
    }
}

impl Default for Rational {
    fn default() -> Self {
        Rational::zero()
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            Repr::Small { numer, denom } => formatter
                .debug_struct("Rational")
                .field("numer", numer)
                .field("denom", denom)
                .finish(),
            Repr::Big(value) => formatter
                .debug_struct("Rational")
                .field("numer", value.numer())
                .field("denom", value.denom())
                .finish(),
        }
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            Repr::Small { numer, denom: 1 } => write!(formatter, "{numer}"),
            Repr::Small { numer, denom } => write!(formatter, "{numer}/{denom}"),
            Repr::Big(value) => write!(formatter, "{value}"),
        }
    }
}

impl PartialEq for Rational {
    fn eq(&self, other: &Self) -> bool {
        match (&self.repr, &other.repr) {
            (
                Repr::Small {
                    numer: n1,
                    denom: d1,
                },
                Repr::Small {
                    numer: n2,
                    denom: d2,
                },
            ) => n1 == n2 && d1 == d2,
            (Repr::Big(a), Repr::Big(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for Rational {}

impl Hash for Rational {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.repr {
            Repr::Small { numer, denom } => {
                0_u8.hash(state);
                numer.hash(state);
                denom.hash(state);
            }
            Repr::Big(value) => {
                1_u8.hash(state);
                value.hash(state);
            }
        }
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        match (&self.repr, &other.repr) {
            (Repr::Small { numer: a, denom: b }, Repr::Small { numer: c, denom: d }) => {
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

                (BigInt::from(*a) * BigInt::from(*d)).cmp(&(BigInt::from(*c) * BigInt::from(*b)))
            }
            (Repr::Big(a), Repr::Big(b)) => a.cmp(b),
            (Repr::Small { numer, denom }, Repr::Big(other_big)) => {
                let sign_cmp = numer.cmp(&0).cmp(&other_big.numer().cmp(&BigInt::zero()));
                if sign_cmp != Ordering::Equal {
                    return sign_cmp;
                }

                (BigInt::from(*numer) * other_big.denom())
                    .cmp(&(other_big.numer() * BigInt::from(*denom)))
            }
            (Repr::Big(_), Repr::Small { .. }) => other.cmp(self).reverse(),
        }
    }
}

impl Add<&Rational> for &Rational {
    type Output = Rational;

    fn add(self, rhs: &Rational) -> Rational {
        if self.is_zero() {
            return rhs.clone();
        }
        if rhs.is_zero() {
            return self.clone();
        }
        if let (Repr::Small { numer: a, denom: b }, Repr::Small { numer: c, denom: d }) =
            (&self.repr, &rhs.repr)
            && let Some(sum) = Rational::add_small(*a, *b, *c, *d)
        {
            return sum;
        }

        Rational::from_big(self.to_big_rational() + rhs.to_big_rational())
    }
}

impl Sub<&Rational> for &Rational {
    type Output = Rational;

    fn sub(self, rhs: &Rational) -> Rational {
        if rhs.is_zero() {
            return self.clone();
        }
        if self.is_zero() {
            return rhs.negated();
        }
        if let (Repr::Small { numer: a, denom: b }, Repr::Small { numer: c, denom: d }) =
            (&self.repr, &rhs.repr)
            && let Some(neg_c) = c.checked_neg()
            && let Some(diff) = Rational::add_small(*a, *b, neg_c, *d)
        {
            return diff;
        }

        Rational::from_big(self.to_big_rational() - rhs.to_big_rational())
    }
}

impl Mul<&Rational> for &Rational {
    type Output = Rational;

    fn mul(self, rhs: &Rational) -> Rational {
        if self.is_zero() || rhs.is_zero() {
            return Rational::zero();
        }
        match (&self.repr, &rhs.repr) {
            (Repr::Small { numer: a, denom: b }, Repr::Small { numer: c, denom: d }) => {
                if let Some(prod) = Rational::mul_small(*a, *b, *c, *d) {
                    return prod;
                }
            }
            (Repr::Big(big), Repr::Small { numer: c, denom: d }) => {
                return scale_big_ratio(big, c.unsigned_abs(), d.unsigned_abs(), *c < 0);
            }
            (Repr::Small { numer: c, denom: d }, Repr::Big(big)) => {
                return scale_big_ratio(big, c.unsigned_abs(), d.unsigned_abs(), *c < 0);
            }
            (Repr::Big(_), Repr::Big(_)) => {}
        }

        Rational::from_big(self.to_big_rational() * rhs.to_big_rational())
    }
}

impl Neg for &Rational {
    type Output = Rational;

    fn neg(self) -> Rational {
        self.negated()
    }
}

impl Neg for Rational {
    type Output = Rational;

    fn neg(self) -> Rational {
        match self.repr {
            Repr::Small { numer, denom } => match numer.checked_neg() {
                Some(neg) => Rational {
                    repr: Repr::Small { numer: neg, denom },
                },
                None => Rational::from_big(BigRational::new_raw(
                    -BigInt::from(numer),
                    BigInt::from(denom),
                )),
            },
            Repr::Big(value) => Rational::from_big(-*value),
        }
    }
}

macro_rules! forward_binary_op {
    ($trait:ident, $method:ident) => {
        impl $trait<Rational> for Rational {
            type Output = Rational;

            #[inline]
            fn $method(self, rhs: Rational) -> Rational {
                (&self).$method(&rhs)
            }
        }

        impl $trait<&Rational> for Rational {
            type Output = Rational;

            #[inline]
            fn $method(self, rhs: &Rational) -> Rational {
                (&self).$method(rhs)
            }
        }

        impl $trait<Rational> for &Rational {
            type Output = Rational;

            #[inline]
            fn $method(self, rhs: Rational) -> Rational {
                self.$method(&rhs)
            }
        }
    };
}

forward_binary_op!(Add, add);
forward_binary_op!(Sub, sub);
forward_binary_op!(Mul, mul);

impl From<i32> for Rational {
    #[inline]
    fn from(value: i32) -> Self {
        Rational {
            repr: Repr::Small {
                numer: i128::from(value),
                denom: 1,
            },
        }
    }
}

impl From<i64> for Rational {
    #[inline]
    fn from(value: i64) -> Self {
        Rational {
            repr: Repr::Small {
                numer: i128::from(value),
                denom: 1,
            },
        }
    }
}

impl From<i128> for Rational {
    #[inline]
    fn from(value: i128) -> Self {
        Rational {
            repr: Repr::Small {
                numer: value,
                denom: 1,
            },
        }
    }
}

impl From<BigInt> for Rational {
    fn from(value: BigInt) -> Self {
        match value.to_i128() {
            Some(small) => Rational::from(small),
            None => Rational {
                repr: Repr::Big(Box::new(BigRational::from_integer(value))),
            },
        }
    }
}

impl From<BigRational> for Rational {
    fn from(value: BigRational) -> Self {
        Rational::from_big(value)
    }
}

impl From<&decimal::Decimal> for Rational {
    fn from(value: &decimal::Decimal) -> Self {
        Rational::from_decimal(value)
    }
}

impl FromStr for Rational {
    type Err = NumericError;

    fn from_str(text: &str) -> Result<Self, NumericError> {
        if let Some((num_str, den_str)) = text.split_once('/') {
            let numer = parse_signed_integer(num_str)?;
            let denom = parse_signed_integer(den_str)?;
            if denom.is_zero() {
                return Err(NumericError::ZeroDenominator);
            }
            if let (Some(n), Some(d)) = (numer.to_i128(), denom.to_i128()) {
                return Rational::new(n, d);
            }
            return Ok(Rational::from_big(BigRational::new(numer, denom)));
        }

        match decimal::Decimal::from_str(text) {
            Ok(dec) => Ok(Rational::from_decimal(&dec)),
            Err(decimal::Error::Exponent { exponent }) => {
                Err(NumericError::ExponentOutOfRange { exponent })
            }
            Err(decimal::Error::Invalid { .. }) => Err(NumericError::InvalidLiteral),
        }
    }
}

fn parse_signed_integer(text: &str) -> Result<BigInt, NumericError> {
    let digits = text
        .strip_prefix('-')
        .or_else(|| text.strip_prefix('+'))
        .unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(NumericError::InvalidLiteral);
    }

    text.parse::<BigInt>()
        .map_err(|_| NumericError::InvalidLiteral)
}

fn biguint_rem_u128(value: &BigUint, modulus: u128) -> u128 {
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

    let mod_big = BigUint::from(modulus);
    (value % &mod_big).to_u128().unwrap_or(0)
}

fn scale_big_ratio(big: &BigRational, num_mag: u128, den_mag: u128, flip_sign: bool) -> Rational {
    if num_mag == 0 {
        return Rational::zero();
    }
    if num_mag == 1 && den_mag == 1 {
        return if flip_sign {
            Rational::from_big(-big)
        } else {
            Rational::from_big(big.clone())
        };
    }

    let p_abs = big.numer().magnitude();
    let q_abs = big.denom().magnitude();
    let neg = big.numer().is_negative() ^ flip_sign;

    let g1 = if den_mag == 1 {
        1
    } else {
        gcd_u128(biguint_rem_u128(p_abs, den_mag), den_mag)
    };
    let g2 = if num_mag == 1 {
        1
    } else {
        gcd_u128(biguint_rem_u128(q_abs, num_mag), num_mag)
    };

    let p_scale = num_mag / g2;
    let q_scale = den_mag / g1;

    let mut num_abs = if g1 == 1 {
        p_abs.clone()
    } else {
        p_abs / BigUint::from(g1)
    };
    if p_scale > 1 {
        num_abs *= BigUint::from(p_scale);
    }

    let mut den_abs = if g2 == 1 {
        q_abs.clone()
    } else {
        q_abs / BigUint::from(g2)
    };
    if q_scale > 1 {
        den_abs *= BigUint::from(q_scale);
    }

    let sign = if neg { Sign::Minus } else { Sign::Plus };
    let numer = BigInt::from_biguint(sign, num_abs);
    let denom = BigInt::from_biguint(Sign::Plus, den_abs);

    Rational::from_big(BigRational::new_raw(numer, denom))
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }

    a
}

fn signed_u128_to_i128(value: u128, negative: bool) -> Option<i128> {
    if !negative {
        return i128::try_from(value).ok();
    }
    if value == i128::MIN.unsigned_abs() {
        return Some(i128::MIN);
    }
    i128::try_from(value).ok().map(|v| -v)
}

fn limbs_to_u128(limbs: [u64; 6]) -> Option<u128> {
    let [l0, l1, l2, l3, l4, l5] = limbs;
    if (l2 | l3 | l4 | l5) != 0 {
        return None;
    }

    Some(u128::from(l0) | (u128::from(l1) << 64))
}

fn limbs_to_biguint(limbs: [u64; 6]) -> BigUint {
    let mut bytes = [0_u8; 48];
    for (chunk, limb) in bytes.chunks_exact_mut(8).zip(limbs) {
        chunk.copy_from_slice(&limb.to_le_bytes());
    }

    BigUint::from_bytes_le(&bytes)
}

fn big_rational_to_f64(value: &BigRational) -> f64 {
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::hash::{DefaultHasher, Hash as _, Hasher as _};

    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
    use proptest::prelude::*;

    use crate::{decimal, number, value, wide};

    fn hash_of(value: &number::Rational) -> u64 {
        let mut hasher = DefaultHasher::new();
        value.hash(&mut hasher);
        hasher.finish()
    }

    fn big(numer: i128, denom: i128) -> BigRational {
        BigRational::new(BigInt::from(numer), BigInt::from(denom))
    }

    #[test]
    fn canonical_invariants_and_i128_min_max_edges() {
        assert!(number::Rational::zero().is_zero());
        assert_eq!(number::Rational::zero().as_ratio_i128(), Some((0, 1)));
        assert_eq!(number::Rational::one().as_i128(), Some(1));
        assert_eq!(
            number::Rational::new(0, -9).unwrap().as_ratio_i128(),
            Some((0, 1))
        );
        assert_eq!(
            number::Rational::new(1, 0),
            Err(number::NumericError::ZeroDenominator)
        );
        assert_eq!(
            number::Rational::new(-6, -9).unwrap().as_ratio_i128(),
            Some((2, 3))
        );
        assert_eq!(
            number::Rational::new(6, -9).unwrap().as_ratio_i128(),
            Some((-2, 3))
        );

        let min = number::Rational::from(i128::MIN);
        assert_eq!(min.as_i128(), Some(i128::MIN));
        assert!(min.is_integer());
        assert!(min.is_negative());
        assert!(!min.is_positive());

        let neg_min = min.negated();
        assert_eq!(neg_min.as_i128(), None);
        assert_eq!(neg_min.as_ratio_i128(), None);
        assert!(neg_min.is_integer());
        assert!(neg_min.is_positive());
        assert_eq!(min.abs(), neg_min);

        let back = &neg_min - &number::Rational::one();
        assert_eq!(back.as_i128(), Some(i128::MAX));

        let min_div_neg_one = number::Rational::new(i128::MIN, -1).unwrap();
        assert_eq!(min_div_neg_one, neg_min);
        assert_eq!(min_div_neg_one.as_ratio_i128(), None);

        let min_div_min = number::Rational::new(i128::MIN, i128::MIN).unwrap();
        assert_eq!(min_div_min, number::Rational::one());
        assert_eq!(min_div_min.as_i128(), Some(1));

        let min_denom = number::Rational::new(1, i128::MIN).unwrap();
        assert_eq!(min_denom.as_ratio_i128(), None);
        assert_eq!(
            min_denom.to_big_rational(),
            BigRational::new(BigInt::from(-1), -BigInt::from(i128::MIN))
        );

        let half_min = number::Rational::new(i128::MIN, -2).unwrap();
        assert_eq!(half_min.as_i128(), Some(1_i128 << 126));

        let spilled = &number::Rational::from(i128::MAX) + &number::Rational::from(i128::MAX);
        assert_eq!(spilled.as_ratio_i128(), None);
        let cancelled = &spilled - &number::Rational::from(i128::MAX);
        assert_eq!(cancelled.as_i128(), Some(i128::MAX));
    }

    #[test]
    fn small_and_big_eq_ord_hash_agree_after_normalization() {
        let big_one = BigRational::from_integer(BigInt::from(1));
        let huge = BigRational::from_integer(BigInt::from(1) << 200);
        let recovered =
            number::Rational::from_big(&huge + &big_one) - number::Rational::from_big(huge);

        assert_eq!(recovered.as_i128(), Some(1));
        assert_eq!(recovered, number::Rational::one());
        assert_eq!(hash_of(&recovered), hash_of(&number::Rational::one()));

        let big_val = number::Rational::from_big(BigRational::from_integer(BigInt::from(1) << 150));
        let neg_big_val = -big_val.clone();
        let small_val = number::Rational::new(7, 3).unwrap();
        let ordered = BTreeSet::from([
            big_val.clone(),
            small_val.clone(),
            neg_big_val.clone(),
            number::Rational::zero(),
        ]);
        let list: Vec<number::Rational> = ordered.into_iter().collect();
        assert_eq!(
            list,
            vec![neg_big_val, number::Rational::zero(), small_val, big_val]
        );
    }

    #[test]
    fn from_value_and_from_decimal_are_lossless() {
        let v_dyadic = value::Value::new(wide::Wide::from_i128(-30), 3);
        let r_dyadic = number::Rational::from_value(v_dyadic);
        assert_eq!(r_dyadic.as_ratio_i128(), Some((-15, 4)));

        let v_general =
            value::Value::fraction(wide::Wide::from_i128(30), 1, wide::Wide::from_i128(24))
                .unwrap();
        assert_eq!(
            number::Rational::from_value(v_general).as_ratio_i128(),
            Some((5, 8))
        );

        let wide_num = wide::Wide::from_i128(3).checked_shl(200).unwrap();
        let wide_den = wide::Wide::from_i128(5);
        let v_wide = value::Value::fraction(wide_num, 199, wide_den).unwrap();
        assert_eq!(
            number::Rational::from_value(v_wide).as_ratio_i128(),
            Some((6, 5))
        );

        let very_wide = value::Value::fraction(wide_num, 0, wide_den).unwrap();
        assert_eq!(
            number::Rational::from_value(very_wide).to_big_rational(),
            BigRational::new(BigInt::from(3) << 200, BigInt::from(5))
        );
        assert_eq!(
            number::Rational::from_value(value::Value::ZERO),
            number::Rational::zero()
        );

        let dec: decimal::Decimal = "-0.0025".parse().unwrap();
        assert_eq!(
            number::Rational::from_decimal(&dec).as_ratio_i128(),
            Some((-1, 400))
        );
        let big_dec: decimal::Decimal = "1e60".parse().unwrap();
        assert_eq!(
            number::Rational::from(&big_dec).to_big_rational(),
            BigRational::from_integer(BigInt::from(10).pow(60))
        );
    }

    #[test]
    fn checked_div_floor_ceil_and_from_str() {
        let a = number::Rational::new(3, 4).unwrap();
        let b = number::Rational::new(-9, 8).unwrap();
        assert_eq!(a.checked_div(&number::Rational::zero()), None);
        assert_eq!(a.checked_div(&b).unwrap().as_ratio_i128(), Some((-2, 3)));
        assert_eq!(
            number::Rational::zero().checked_div(&b).unwrap(),
            number::Rational::zero()
        );

        assert_eq!(b.floor_bigint(), BigInt::from(-2));
        assert_eq!(b.ceil_bigint(), BigInt::from(-1));
        assert_eq!(a.floor_bigint(), BigInt::from(0));
        assert_eq!(a.ceil_bigint(), BigInt::from(1));
        assert_eq!(
            number::Rational::from(i128::MIN).floor_bigint(),
            BigInt::from(i128::MIN)
        );
        assert_eq!(
            number::Rational::from(i128::MIN).ceil_bigint(),
            BigInt::from(i128::MIN)
        );

        assert_eq!(
            "42".parse::<number::Rational>().unwrap().as_i128(),
            Some(42)
        );
        assert_eq!(
            "-6/4".parse::<number::Rational>().unwrap().as_ratio_i128(),
            Some((-3, 2))
        );
        assert_eq!(
            "1.25".parse::<number::Rational>().unwrap().as_ratio_i128(),
            Some((5, 4))
        );
        assert_eq!(
            "1e-2".parse::<number::Rational>().unwrap().as_ratio_i128(),
            Some((1, 100))
        );
        assert_eq!(
            format!("{}/3", BigInt::from(1) << 150)
                .parse::<number::Rational>()
                .unwrap()
                .to_big_rational(),
            BigRational::new(BigInt::from(1) << 150, BigInt::from(3))
        );
        assert_eq!(
            "1/0".parse::<number::Rational>(),
            Err(number::NumericError::ZeroDenominator)
        );
        assert_eq!(
            "1e1001".parse::<number::Rational>(),
            Err(number::NumericError::ExponentOutOfRange { exponent: 1001 })
        );
        for bad in ["", "1/2/3", " 1", "1/2.5", "abc", "1_000/2"] {
            assert_eq!(
                bad.parse::<number::Rational>(),
                Err(number::NumericError::InvalidLiteral)
            );
        }

        let big_ratio = number::Rational::from_big(BigRational::new(
            (BigInt::from(1) << 1500) * BigInt::from(3),
            BigInt::from(1) << 1499,
        ));
        assert!((big_ratio.to_f64_lossy() - 6.0).abs() < 1e-12);
    }

    #[test]
    fn send_and_sync_compile_and_transfer() {
        fn require<T: Send + Sync>(value: T) -> T {
            value
        }
        let val = require(number::Rational::new(7, 11).unwrap());
        assert_eq!(val.to_string(), "7/11");
    }

    proptest! {
        #[test]
        fn arithmetic_floor_ceil_and_ord_match_big_rational(
            n1 in -1_000_000_000_i128..1_000_000_000,
            d1 in 1_i128..1_000_000,
            n2 in -1_000_000_000_i128..1_000_000_000,
            d2 in 1_i128..1_000_000,
            shift in 0_u32..160,
        ) {
            let r1 = number::Rational::new(n1, d1).unwrap();
            let r2 = number::Rational::new(n2, d2).unwrap();
            let b1 = big(n1, d1);
            let b2 = big(n2, d2);

            prop_assert_eq!((&r1 + &r2).to_big_rational(), &b1 + &b2);
            prop_assert_eq!((&r1 - &r2).to_big_rational(), &b1 - &b2);
            prop_assert_eq!((&r1 * &r2).to_big_rational(), &b1 * &b2);
            prop_assert_eq!(r1.negated().to_big_rational(), -b1.clone());
            prop_assert_eq!(r1.abs().to_big_rational(), b1.abs());
            prop_assert_eq!(r1.floor_bigint(), b1.floor().to_integer());
            prop_assert_eq!(r1.ceil_bigint(), b1.ceil().to_integer());
            prop_assert_eq!(r1.cmp(&r2), b1.cmp(&b2));
            prop_assert_eq!(r1.checked_div(&r2).map(number::Rational::into_big_rational), (!b2.is_zero()).then(|| &b1 / &b2));
            if let Some(approx) = b1.to_f64() {
                prop_assert!((r1.to_f64_lossy() - approx).abs() <= approx.abs() * 1e-12 + 1e-300);
            }

            let scale = number::Rational::from_big(BigRational::from_integer(BigInt::from(1) << shift));
            let s1 = &r1 * &scale;
            let sb1 = &b1 * BigRational::from_integer(BigInt::from(1) << shift);
            prop_assert_eq!(s1.to_big_rational(), sb1.clone());
            prop_assert_eq!(s1.cmp(&r2), sb1.cmp(&b2));
            prop_assert_eq!(r2.cmp(&s1), b2.cmp(&sb1));
            prop_assert_eq!(
                s1.checked_div(&number::Rational::one())
                    .unwrap()
                    .as_ratio_i128()
                    .is_some(),
                s1.as_ratio_i128().is_some()
            );
        }
    }
}
