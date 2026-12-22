//! Exact canonical rational numbers backed by an inline `i128` fast path.
//!
//! [`Rational`] stores reduced fractions `numer / denom` with `denom > 0` inline whenever both
//! numerator and denominator fit in `i128` (and `0` canonically as `0 / 1`), spilling
//! transparently to a boxed [`num_rational::BigRational`] when operands exceed 128 bits and normalizing back to
//! the inline representation whenever the reduced result fits in `i128`.
//!
//! Arithmetic avoids panicking division by exposing [`Rational::checked_div`] instead of `Div`,
//! and accelerates inline addition, subtraction, multiplication, and division via Euclidean
//! cross-cancellation following Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2:
//! Seminumerical Algorithms, 3rd edition, Section 4.5.1.

mod ops;
#[cfg(test)]
mod tests;

use std::cmp::Ordering;
use std::error;
use std::fmt;

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use crate::{decimal, integer, rational, value};

#[derive(Clone, Debug)]
pub(super) enum Repr {
    Small { numer: i128, denom: i128 },
    Big(Box<num_rational::BigRational>),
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
    pub fn from_bigint_parts(
        numer: num_bigint::BigInt,
        denom: num_bigint::BigInt,
    ) -> Result<Self, NumericError> {
        let mut scratch = rational::GcdScratch::new();

        Self::from_bigint_parts_with_scratch(numer, denom, &mut scratch)
    }

    /// Constructs a canonical reduced [`Rational`] from arbitrary-precision `(numer, denom)`
    /// while reusing `scratch` across batches of GCD reductions.
    pub fn from_bigint_parts_with_scratch(
        numer: num_bigint::BigInt,
        denom: num_bigint::BigInt,
        scratch: &mut rational::GcdScratch,
    ) -> Result<Self, NumericError> {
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
                num_bigint::BigInt::from_biguint(num_bigint::Sign::Minus, n_abs)
            } else {
                num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, n_abs)
            };

            return Ok(Rational::from_big(num_rational::BigRational::from_integer(
                signed_n,
            )));
        }

        let g = rational::gcd::gcd_biguint_ref_with_scratch(&n_abs, &d_abs, scratch);
        Ok(finish_reduced_bigint_parts(n_abs, d_abs, &g, negative))
    }

    /// Constructs a canonical reduced [`Rational`] from `numer` divided by the signed denominator
    /// whose magnitude is cached in `fixed_gcd` (negated when `denom_is_negative` is `true`).
    pub fn from_bigint_parts_with_fixed_denom(
        numer: num_bigint::BigInt,
        denom_is_negative: bool,
        fixed_gcd: &mut rational::FixedDenomGcd,
    ) -> Result<Self, NumericError> {
        let d_abs = fixed_gcd.denom();
        if d_abs.is_zero() {
            return Err(NumericError::ZeroDenominator);
        }
        if numer.is_zero() {
            return Ok(Rational::zero());
        }
        let negative = numer.is_negative() ^ denom_is_negative;
        let n_abs = numer.into_parts().1;
        if &n_abs == d_abs {
            return Ok(if negative {
                Rational::from(-1_i128)
            } else {
                Rational::one()
            });
        }
        if d_abs.is_one() {
            if let Some(n_u128) = n_abs.to_u128() {
                return Ok(Rational::from_u128_parts_reduced(n_u128, 1, negative));
            }
            let signed_n = if negative {
                num_bigint::BigInt::from_biguint(num_bigint::Sign::Minus, n_abs)
            } else {
                num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, n_abs)
            };

            return Ok(Rational::from_big(num_rational::BigRational::from_integer(
                signed_n,
            )));
        }
        if let (Some(n_u128), Some(d_u128)) = (n_abs.to_u128(), d_abs.to_u128()) {
            return Ok(Rational::from_u128_parts(n_u128, d_u128, negative));
        }
        if let Some((p, q)) = fixed_gcd.try_small_ratio(&n_abs) {
            return Ok(Rational::from_u128_parts_reduced(
                u128::from(p),
                u128::from(q),
                negative,
            ));
        }

        let g = fixed_gcd.gcd(&n_abs);
        let (rn_abs, rd_abs) = if g.is_one() {
            (n_abs, fixed_gcd.denom().clone())
        } else {
            let rn = fixed_gcd.exact_div(&n_abs, &g);
            let rd = fixed_gcd.exact_div_denom(&g);
            (rn, rd)
        };
        Ok(finish_already_reduced_bigint_parts(
            rn_abs, rd_abs, negative,
        ))
    }

    /// Converts a [`num_rational::BigRational`] into a canonical [`Rational`], normalizing inline whenever both
    /// reduced components fit in `i128`.
    pub fn from_big(value: num_rational::BigRational) -> Self {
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

        if let (Some(mag), Some(den_odd)) =
            (ops::limbs_to_u128(mag_limbs), ops::limbs_to_u128(den_limbs))
        {
            let shared = mag.trailing_zeros().min(exp);
            let reduced_mag = mag >> shared;
            let rem_exp = exp - shared;
            if den_odd != 0 && rem_exp < den_odd.leading_zeros() {
                let den_shifted = den_odd << rem_exp;
                return Rational::from_u128_parts(reduced_mag, den_shifted, negative);
            }
        }

        let numer_abs = num_bigint::BigInt::from_biguint(
            num_bigint::Sign::Plus,
            ops::limbs_to_biguint(mag_limbs),
        );
        let numer = if negative { -numer_abs } else { numer_abs };
        let denom = num_bigint::BigInt::from_biguint(
            num_bigint::Sign::Plus,
            ops::limbs_to_biguint(den_limbs),
        ) << exp;

        Rational::from_big(num_rational::BigRational::new(numer, denom))
    }

    /// Returns this value as an owned [`num_rational::BigRational`].
    pub fn to_big_rational(&self) -> num_rational::BigRational {
        match &self.repr {
            Repr::Small { numer, denom } => {
                if *denom == 1 {
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(*numer))
                } else {
                    num_rational::BigRational::new_raw(
                        num_bigint::BigInt::from(*numer),
                        num_bigint::BigInt::from(*denom),
                    )
                }
            }
            Repr::Big(value) => (**value).clone(),
        }
    }

    /// Consumes `self` and returns it as a [`num_rational::BigRational`].
    pub fn into_big_rational(self) -> num_rational::BigRational {
        match self.repr {
            Repr::Small { numer, denom } => {
                if denom == 1 {
                    num_rational::BigRational::from_integer(num_bigint::BigInt::from(numer))
                } else {
                    num_rational::BigRational::new_raw(
                        num_bigint::BigInt::from(numer),
                        num_bigint::BigInt::from(denom),
                    )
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
                None => Rational::from_big(num_rational::BigRational::new_raw(
                    -num_bigint::BigInt::from(*numer),
                    num_bigint::BigInt::from(*denom),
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
                None => Rational::from_big(num_rational::BigRational::new_raw(
                    -num_bigint::BigInt::from(*numer),
                    num_bigint::BigInt::from(*denom),
                )),
            },
            Repr::Big(value) => Rational::from_big(-value.as_ref()),
        }
    }

    /// Returns `floor(self)` as an exact [`num_bigint::BigInt`].
    pub fn floor_bigint(&self) -> num_bigint::BigInt {
        match &self.repr {
            Repr::Small { numer, denom } => num_bigint::BigInt::from(numer.div_euclid(*denom)),
            Repr::Big(value) => value.floor().to_integer(),
        }
    }

    /// Returns `ceil(self)` as an exact [`num_bigint::BigInt`].
    pub fn ceil_bigint(&self) -> num_bigint::BigInt {
        match &self.repr {
            Repr::Small { numer, denom } => {
                let quotient = numer.div_euclid(*denom);
                let remainder = numer.rem_euclid(*denom);
                num_bigint::BigInt::from(quotient)
                    + num_bigint::BigInt::from(i8::from(remainder != 0))
            }
            Repr::Big(value) => value.ceil().to_integer(),
        }
    }

    /// Returns a floating-point approximation of `self` (for display or steering only).
    pub fn to_f64_lossy(&self) -> f64 {
        match &self.repr {
            Repr::Small { numer, denom } => (*numer as f64) / (*denom as f64),
            Repr::Big(value) => ops::big_rational_to_f64(value),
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
                let g_ac = integer::gcd_u128(a_abs, c_abs);
                let g_bd = integer::gcd_u128(b_abs, d_abs);
                if let (Some(num), Some(den)) = (
                    (a_abs / g_ac).checked_mul(d_abs / g_bd),
                    (b_abs / g_bd).checked_mul(c_abs / g_ac),
                ) {
                    return Some(Rational::from_u128_parts_reduced(num, den, negative));
                }
            }
            (Repr::Big(big), Repr::Small { numer: c, denom: d }) => {
                return Some(ops::scale_big_ratio(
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
        let g = integer::gcd_u128(numer, denom);

        Rational::from_u128_parts_reduced(numer / g, denom / g, negative)
    }

    fn from_u128_parts_reduced(numer: u128, denom: u128, negative: bool) -> Self {
        if numer == 0 {
            return Rational::zero();
        }
        if let Some(signed_num) = ops::signed_u128_to_i128(numer, negative)
            && let Ok(signed_den) = i128::try_from(denom)
        {
            return Rational {
                repr: Repr::Small {
                    numer: signed_num,
                    denom: signed_den,
                },
            };
        }
        let big_num = num_bigint::BigInt::from(numer);
        let signed_big = if negative { -big_num } else { big_num };

        Rational {
            repr: Repr::Big(Box::new(num_rational::BigRational::new_raw(
                signed_big,
                num_bigint::BigInt::from(denom),
            ))),
        }
    }

    pub(super) fn add_small(a: i128, b: i128, c: i128, d: i128) -> Option<Self> {
        let g = integer::gcd_u128(b.unsigned_abs(), d.unsigned_abs());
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
        let g2 = integer::gcd_u128(num.unsigned_abs(), g);
        let g2_i128 = i128::try_from(g2).ok()?;

        Some(Rational {
            repr: Repr::Small {
                numer: num / g2_i128,
                denom: den / g2_i128,
            },
        })
    }

    pub(super) fn mul_small(a: i128, b: i128, c: i128, d: i128) -> Option<Self> {
        let negative = (a < 0) ^ (c < 0);
        let a_abs = a.unsigned_abs();
        let b_abs = b.unsigned_abs();
        let c_abs = c.unsigned_abs();
        let d_abs = d.unsigned_abs();
        let g1 = integer::gcd_u128(a_abs, d_abs);
        let g2 = integer::gcd_u128(c_abs, b_abs);
        let num = (a_abs / g1).checked_mul(c_abs / g2)?;
        let den = (b_abs / g2).checked_mul(d_abs / g1)?;

        Some(Rational::from_u128_parts_reduced(num, den, negative))
    }
}

fn finish_reduced_bigint_parts(
    n_abs: num_bigint::BigUint,
    d_abs: num_bigint::BigUint,
    g: &num_bigint::BigUint,
    negative: bool,
) -> Rational {
    let (rn_abs, rd_abs) = if g.is_one() {
        (n_abs, d_abs)
    } else {
        (n_abs / g, d_abs / g)
    };
    finish_already_reduced_bigint_parts(rn_abs, rd_abs, negative)
}

fn finish_already_reduced_bigint_parts(
    rn_abs: num_bigint::BigUint,
    rd_abs: num_bigint::BigUint,
    negative: bool,
) -> Rational {
    let sign = if negative {
        num_bigint::Sign::Minus
    } else {
        num_bigint::Sign::Plus
    };
    let reduced_n = num_bigint::BigInt::from_biguint(sign, rn_abs);
    let reduced_d = num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, rd_abs);

    Rational::from_big(num_rational::BigRational::new_raw(reduced_n, reduced_d))
}
