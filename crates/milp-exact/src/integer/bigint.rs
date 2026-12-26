//! Greatest common divisors, least common multiples, and floor division of arbitrary-precision
//! integers.

use num_bigint::{BigInt, Sign};
use num_traits::{One as _, Signed as _, Zero as _};

use crate::rational::gcd;

/// Computes `gcd(|a|, |b|)` for arbitrary-precision signed integers.
#[must_use]
pub fn gcd_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    BigInt::from(gcd::gcd_biguint_ref(a.magnitude(), b.magnitude()))
}

/// Computes `lcm(|a|, |b|)` for arbitrary-precision signed integers (`0` if either operand is `0`).
#[must_use]
pub fn lcm_bigint(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() || b.is_zero() {
        return BigInt::zero();
    }
    let a_mag = a.magnitude();
    let b_mag = b.magnitude();
    if a_mag.is_one() {
        return BigInt::from_biguint(Sign::Plus, b_mag.clone());
    }
    if b_mag.is_one() {
        return BigInt::from_biguint(Sign::Plus, a_mag.clone());
    }
    let g = gcd::gcd_biguint_ref(a_mag, b_mag);
    if g.is_zero() {
        BigInt::zero()
    } else if g.is_one() {
        BigInt::from_biguint(Sign::Plus, a_mag * b_mag)
    } else if a_mag.bits() <= b_mag.bits() {
        BigInt::from_biguint(Sign::Plus, (a_mag / &g) * b_mag)
    } else {
        BigInt::from_biguint(Sign::Plus, (b_mag / &g) * a_mag)
    }
}

/// Computes exact mathematical `floor(num / den)` for nonzero `den` of either sign.
#[must_use]
pub fn bigint_floor_div(num: &BigInt, den: &BigInt) -> BigInt {
    let (quot, rem) = (num / den, num % den);
    if !rem.is_zero() && (num.is_negative() != den.is_negative()) {
        quot - 1_i64
    } else {
        quot
    }
}
