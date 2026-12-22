//! Exact fixed-width integer and rational helpers for zero-drift matrix scaling.

use num_traits::One as _;

use milp_exact::{decimal, integer};

#[inline]
pub(super) fn gcd_fast(a: u128, b: u128) -> u128 {
    if let (Ok(a64), Ok(b64)) = (u64::try_from(a), u64::try_from(b)) {
        u128::from(integer::gcd_u64(a64, b64))
    } else {
        integer::gcd_u128(a, b)
    }
}

#[inline]
pub(super) fn lcm_u128(a: u128, b: u128) -> Option<u128> {
    if b == 1 || a == b {
        return Some(a);
    }
    if a == 1 {
        return Some(b);
    }
    let g = gcd_fast(a, b);
    if g == b {
        return Some(a);
    }
    if g == a {
        return Some(b);
    }
    (a / g).checked_mul(b)
}

#[inline]
pub(super) fn signed_u128_to_i128(mag: u128, negative: bool) -> Option<i128> {
    if negative {
        (mag <= i128::MIN.unsigned_abs()).then(|| 0_i128.wrapping_sub_unsigned(mag))
    } else {
        i128::try_from(mag).ok()
    }
}

#[inline]
pub(super) fn scale_i128_by_lcm(numer: i128, denom: u128, lcm: u128) -> Option<i128> {
    if lcm == 1 || denom == lcm {
        return Some(numer);
    }
    let factor = if denom == 1 { lcm } else { lcm / denom };
    numer.checked_mul(i128::try_from(factor).ok()?)
}

pub(super) fn scale_big_by_lcm(
    numer: num_bigint::BigInt,
    denom: &num_bigint::BigInt,
    lcm: &num_bigint::BigInt,
) -> num_bigint::BigInt {
    if lcm.is_one() || denom == lcm {
        numer
    } else if denom.is_one() {
        numer * lcm
    } else {
        numer * (lcm / denom)
    }
}

/// Converts `dec` into a lowest-terms `(numer, denom)` pair with `denom > 0` when both fit in
/// `i128`/`u128`, returning `None` on overflow.
pub(super) fn decimal_to_small_ratio(dec: &decimal::Decimal) -> Option<(i128, u128)> {
    let m = dec.mantissa_i128()?;
    if m == 0 {
        return Some((0, 1));
    }
    let exp = dec.exponent();
    if exp == 0 {
        return Some((m, 1));
    }
    if exp > 0 {
        let pow = 10_i128.checked_pow(exp.unsigned_abs())?;
        return Some((m.checked_mul(pow)?, 1));
    }
    let k = exp.unsigned_abs();
    let pow = 10_u128.checked_pow(k)?;
    let mag = m.unsigned_abs();
    if let (Ok(mut r64), Ok(mut d64)) = (u64::try_from(mag), u64::try_from(pow)) {
        // pow = 2^k * 5^k, so stripping at most k factors each of 2 and 5 guarantees coprimality.
        let twos = r64.trailing_zeros().min(k);
        r64 >>= twos;
        d64 >>= twos;
        let mut fives = k;
        while fives > 0 && r64.is_multiple_of(5) {
            r64 /= 5;
            d64 /= 5;
            fives -= 1;
        }
        return Some((
            signed_u128_to_i128(u128::from(r64), m < 0)?,
            u128::from(d64),
        ));
    }
    let g = gcd_fast(mag, pow);
    let (rn_abs, rd) = if g == 1 {
        (mag, pow)
    } else {
        (mag / g, pow / g)
    };
    Some((signed_u128_to_i128(rn_abs, m < 0)?, rd))
}
