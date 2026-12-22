//! Fast exact small-ratio detection (`n / d == p / q` in lowest terms) for large fixed denominators.
//!
//! Computes continued-fraction convergents of the top 127 bits of `(n, d)` to propose coprime
//! `(p, q)` candidates (`0 < p, q < 2^62`), filters mismatches in `O(1)` via the lowest limb
//! modulo `2^64`, and certifies exact equality `q * n == p * d` across all 64-bit limbs in a
//! single linear pass without running multi-limb GCD or division.

use num_traits::Zero as _;

/// Exclusive upper bound on candidate numerator and denominator magnitudes (`< 2^62`).
const RATIO_LIMIT: u64 = 1_u64 << 62;

/// Minimum bit length required to extract a full 127-bit leading window without padding bias.
const MIN_WINDOW_BITS: u64 = 128;

/// Maximum difference in bit lengths between `n` and `d` for `p, q < 2^62` to be possible.
const MAX_BIT_GAP: u64 = 62;

/// Returns coprime `(p, q)` with `0 < p, q < 2^62` if `n / d == p / q` exactly and
/// `max(n.bits(), d.bits()) >= 128`.
///
/// Precondition: both `n` and `d` are strictly positive.
#[must_use]
pub(super) fn try_small_ratio(
    n: &num_bigint::BigUint,
    d: &num_bigint::BigUint,
    d_bits: u64,
    d_low0: u64,
) -> Option<(u64, u64)> {
    let n_bits = n.bits();
    if n_bits == 0 || d_bits == 0 || n_bits.abs_diff(d_bits) > MAX_BIT_GAP {
        return None;
    }
    let max_bits = n_bits.max(d_bits);
    if max_bits < MIN_WINDOW_BITS {
        return None;
    }
    let shift = max_bits - 127;
    let u = shift_right_u128(n, shift);
    let v = shift_right_u128(d, shift);
    if u == 0 || v == 0 {
        return None;
    }

    // Fast path for exact small integer multiples `n = k * d` (and unit reciprocals `d = k * n`)
    // when the bit gap guarantees `k` fits comfortably in `u64`.
    if n_bits >= d_bits {
        let q_lo = u128_div_approx(u, v);
        if q_lo > 0 && q_lo < u128::from(RATIO_LIMIT) {
            let k = q_lo as u64;
            for cand in [k, k.saturating_add(1), k.saturating_sub(1)] {
                if cand > 0 && cand < RATIO_LIMIT && check_exact_ratio(n, d, d_low0, cand, 1) {
                    return Some((cand, 1));
                }
            }
        }
    } else {
        let q_lo = u128_div_approx(v, u);
        if q_lo > 0 && q_lo < u128::from(RATIO_LIMIT) {
            let k = q_lo as u64;
            for cand in [k, k.saturating_add(1), k.saturating_sub(1)] {
                if cand > 0 && cand < RATIO_LIMIT && check_exact_ratio(n, d, d_low0, 1, cand) {
                    return Some((1, cand));
                }
            }
        }
    }

    // General continued-fraction convergent scan over `(u, v)`.
    let (mut p0, mut p1) = (0_u64, 1_u64);
    let (mut q0, mut q1) = (1_u64, 0_u64);
    let (mut a, mut b) = (u, v);
    for _ in 0..96 {
        if b == 0 {
            break;
        }
        let q_step = a / b;
        let rem = a - q_step * b;
        let Some(np) = q_step
            .checked_mul(u128::from(p1))
            .and_then(|v| v.checked_add(u128::from(p0)))
            .and_then(|v| u64::try_from(v).ok())
        else {
            break;
        };
        let Some(nq) = q_step
            .checked_mul(u128::from(q1))
            .and_then(|v| v.checked_add(u128::from(q0)))
            .and_then(|v| u64::try_from(v).ok())
        else {
            break;
        };
        if np >= RATIO_LIMIT || nq >= RATIO_LIMIT {
            break;
        }
        p0 = p1;
        p1 = np;
        q0 = q1;
        q1 = nq;
        if p1 > 0 && q1 > 0 && window_close_enough(u, v, p1, q1) {
            // Convergent denominators grow monotonically; test immediately for exact match.
            if check_exact_ratio(n, d, d_low0, p1, q1) {
                return Some((p1, q1));
            }
        }
        a = b;
        b = rem;
    }

    None
}

/// Checks `|u * q - v * p| <= p + q + 2` in 192-bit precision.
#[inline]
fn window_close_enough(u: u128, v: u128, p: u64, q: u64) -> bool {
    let lhs = mul_u128_u64(u, q);
    let rhs = mul_u128_u64(v, p);
    let diff = if (lhs.2, lhs.1, lhs.0) >= (rhs.2, rhs.1, rhs.0) {
        sub_u192(lhs, rhs)
    } else {
        sub_u192(rhs, lhs)
    };
    diff.2 == 0 && diff.1 == 0 && u128::from(diff.0) <= u128::from(p) + u128::from(q) + 2
}

/// Returns `true` if `q * n == p * d` holds identically across all 64-bit limbs.
///
/// Precondition: `p > 0`, `q > 0`, `gcd(p, q) == 1`, and `d_low0` is the lowest 64-bit limb of `d`.
#[inline]
fn check_exact_ratio(
    n: &num_bigint::BigUint,
    d: &num_bigint::BigUint,
    d_low0: u64,
    p: u64,
    q: u64,
) -> bool {
    // O(1) modular rejection on limb 0 before touching the rest of either operand.
    let mut n_iter = n.iter_u64_digits();
    let Some(n0) = n_iter.next() else {
        return false;
    };
    if n0.wrapping_mul(q) != d_low0.wrapping_mul(p) {
        return false;
    }
    if p == 1 && q == 1 {
        return n == d;
    }
    // Check `q * n == p * d` across all remaining 64-bit limbs with early exit.
    let mut d_iter = d.iter_u64_digits();
    let Some(d0) = d_iter.next() else {
        return false;
    };
    let q_u = u128::from(q);
    let p_u = u128::from(p);
    let lhs0 = u128::from(n0) * q_u;
    let rhs0 = u128::from(d0) * p_u;
    if (lhs0 as u64) != (rhs0 as u64) {
        return false;
    }
    let mut carry_n = lhs0 >> 64;
    let mut carry_d = rhs0 >> 64;
    loop {
        let nl = n_iter.next();
        let dl = d_iter.next();
        if nl.is_none() && dl.is_none() {
            return carry_n == carry_d;
        }
        let lhs = u128::from(nl.unwrap_or(0)) * q_u + carry_n;
        let rhs = u128::from(dl.unwrap_or(0)) * p_u + carry_d;
        if (lhs as u64) != (rhs as u64) {
            return false;
        }
        carry_n = lhs >> 64;
        carry_d = rhs >> 64;
    }
}

#[inline]
fn u128_div_approx(num: u128, den: u128) -> u128 {
    if den == 0 || num < den {
        return 0;
    }
    num / den
}

#[inline]
fn mul_u128_u64(a: u128, b: u64) -> (u64, u64, u64) {
    let b_u = u128::from(b);
    let lo = u128::from(a as u64) * b_u;
    let hi = (a >> 64) * b_u + (lo >> 64);
    (lo as u64, hi as u64, (hi >> 64) as u64)
}

#[inline]
fn sub_u192(a: (u64, u64, u64), b: (u64, u64, u64)) -> (u64, u64, u64) {
    let (w0, b0) = a.0.overflowing_sub(b.0);
    let (t1, b1a) = a.1.overflowing_sub(b.1);
    let (w1, b1b) = t1.overflowing_sub(u64::from(b0));
    let w2 =
        a.2.wrapping_sub(b.2)
            .wrapping_sub(u64::from(b1a) + u64::from(b1b));
    (w0, w1, w2)
}

/// Extracts `(val >> shift) as u128` (precondition: `val.bits() <= shift + 128`).
#[inline]
fn shift_right_u128(val: &num_bigint::BigUint, shift: u64) -> u128 {
    if val.is_zero() {
        return 0;
    }
    let word = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit = u32::try_from(shift % 64).unwrap_or(0);
    let mut digits = val.iter_u64_digits().skip(word);
    let w0 = digits.next().unwrap_or(0);
    let w1 = digits.next().unwrap_or(0);
    if bit == 0 {
        u128::from(w0) | (u128::from(w1) << 64)
    } else {
        let w2 = digits.next().unwrap_or(0);
        let lo = (w0 >> bit) | (w1 << (64 - bit));
        let hi = (w1 >> bit) | (w2 << (64 - bit));
        u128::from(lo) | (u128::from(hi) << 64)
    }
}

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Zero as _};

    fn is_exact_reduced_ratio(
        n: &num_bigint::BigUint,
        d: &num_bigint::BigUint,
        p: u64,
        q: u64,
    ) -> bool {
        if n.is_zero() || d.is_zero() || p == 0 || q == 0 || crate::integer::gcd_u64(p, q) != 1 {
            return false;
        }
        let d_low0 = d.iter_u64_digits().next().unwrap_or(0);
        super::check_exact_ratio(n, d, d_low0, p, q)
    }

    #[test]
    fn small_ratio_detects_exact_integers_fractions_and_rejects_misses() {
        let base = (num_bigint::BigUint::one() << 240_u32) + 123_456_789_u64;
        for &(p, q) in &[
            (1_u64, 1_u64),
            (2, 1),
            (1, 2),
            (3, 7),
            (17, 13),
            (1_000_003, 999_983),
            ((1_u64 << 45) + 3, (1_u64 << 41) + 7),
            ((1_u64 << 59) + 1, 1),
            (1, (1_u64 << 59) + 1),
            ((1_u64 << 50) + 9, (1_u64 << 49) + 3),
        ] {
            if crate::integer::gcd_u64(p, q) != 1 {
                continue;
            }
            let n = &base * p;
            let d = &base * q;
            let d_bits = d.bits();
            let d_low0 = d.iter_u64_digits().next().unwrap_or(0);
            let got = super::try_small_ratio(&n, &d, d_bits, d_low0);
            assert_eq!(got, Some((p, q)), "p={p} q={q}");
            assert!(is_exact_reduced_ratio(&n, &d, p, q));

            // Perturb by +1 in the lowest limb: must reject cleanly.
            let n_bad = &n + 1_u64;
            assert_eq!(super::try_small_ratio(&n_bad, &d, d_bits, d_low0), None);
        }

        // Factorable with trailing zero limbs in both `n` and `d`.
        let shifted_base = &base << 128_u32;
        let n = &shifted_base * 11_u64;
        let d = &shifted_base * 5_u64;
        let d_bits = d.bits();
        let d_low0 = d.iter_u64_digits().next().unwrap_or(0);
        assert_eq!(
            super::try_small_ratio(&n, &d, d_bits, d_low0),
            Some((11, 5))
        );

        // Regression: `lhs` and `rhs` must compare `(hi, mid, lo)` in `window_close_enough`,
        // not Rust's tuple order `(lo, mid, hi)`.
        let n_reg: num_bigint::BigUint =
            "69992023714537583750872882610064183661065184206221864926749796707059084606715411169419216850889211905"
                .parse()
                .ok()
                .unwrap_or_default();
        let d_reg: num_bigint::BigUint =
            "273406342634904696205422065918101906230477024435179524843468503364849230667423544612467457187119105"
                .parse()
                .ok()
                .unwrap_or_default();
        let d_reg_bits = d_reg.bits();
        let d_reg_low0 = d_reg.iter_u64_digits().next().unwrap_or(0);
        assert_eq!(
            super::try_small_ratio(&n_reg, &d_reg, d_reg_bits, d_reg_low0),
            Some((9_007_199_254_740_991, 35_184_372_088_831))
        );
    }
}
