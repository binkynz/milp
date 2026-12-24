//! Lehmer cofactors for plain GCD from exact single-word Euclid with a relaxed stop rule.
//!
//! Plain GCD needs only a unimodular reduction, not a certified prefix of the quotient sequence:
//! any integer matrix with `det = +/-1` maps `(a, b)` to a pair with the same GCD. Each stage runs
//! exact Euclid on 64 leading bits and keeps only remainders of at least `2^31` — a relaxed
//! version of the half-word (`2^32`) single-limb rule of Niels Möller (2008), "On Schönhage's
//! algorithm and subquadratic integer GCD computation", *Mathematics of Computation*
//! 77(261):589–607, so a stage can overshoot and return a negative leading row. The caller takes
//! absolute values after combining and falls back to a division step without progress, so an
//! over-eager final quotient costs speed, never exactness. Wang reconstruction and Half-GCD keep
//! the interval-checked kernels, which certify every quotient.

#[cfg(test)]
mod tests;

/// Remainders kept by each stage stay at or above `2^31`, so stage cofactors stay below `2^33`
/// and two stages already pack ~58 bits without invoking a third stage on typical widths.
const STAGE_STOP: u64 = 1_u64 << 31;

/// Maximum limb count that uses two packing stages before extra stages repay their setup cost.
const TWO_STAGE_MAX_LIMBS: usize = 256;

/// Composed cofactors stay below `2^63`, matching `combine::lehmer_combine_pair`.
const COFACTOR_LIMIT: u64 = 1_u64 << 63;

/// Runs exact Euclid on `u >= v`, keeping only steps whose remainder is at least `STAGE_STOP` and
/// whose cofactors stay below `limit`.
///
/// Every cofactor `t_k` of Euclid on `(u, v)` satisfies `t_k * r_(k-1) <= u < 2^64`, and every
/// divisor is `>= 2^31`, so cofactors, even those of an exiting step, stay strictly below `2^33`
/// and the updates never overflow `u64`. Quotients always use the hardware divider: the remainder chain is then
/// bound by divide latency rather than by mispredicted small-quotient branches. Forming the
/// cofactors before the exit test lets one division yield both quotient and remainder.
#[inline]
fn euclid_u64(mut u: u64, mut v: u64, limit: u64) -> Option<super::LehmerMatrix> {
    debug_assert!(u >= v);
    let (mut a0, mut b0, mut a1, mut b1) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut steps = 0_u32;
    while v >= STAGE_STOP {
        let (q, r) = (u / v, u % v);
        let na = a0 + q * a1;
        let nb = b0 + q * b1;
        if r < STAGE_STOP || (na | nb) >= limit {
            break;
        }
        a0 = a1;
        b0 = b1;
        a1 = na;
        b1 = nb;
        u = v;
        v = r;
        steps += 1;
    }
    (steps > 0).then_some(super::LehmerMatrix {
        a: a0,
        b: b0,
        c: a1,
        d: b1,
        even: steps & 1 == 0,
    })
}

/// Returns the 192-bit product `x * k` as `(high word, low 128 bits)`.
#[inline]
fn mul_u128_u64(x: u128, k: u64) -> (u64, u128) {
    let k = u128::from(k);
    let lo = (x & u128::from(u64::MAX)) * k;
    let hi = (x >> 64) * k + (lo >> 64);
    ((hi >> 64) as u64, (hi << 64) | (lo & u128::from(u64::MAX)))
}

/// Computes `kx * x - ky * y`, or `None` when it is negative or does not fit in `u128`.
#[inline]
fn sub_mul_checked(x: u128, kx: u64, y: u128, ky: u64) -> Option<u128> {
    let (px_hi, px_lo) = mul_u128_u64(x, kx);
    let (py_hi, py_lo) = mul_u128_u64(y, ky);
    let (lo, borrow) = px_lo.overflowing_sub(py_lo);
    let hi = px_hi.checked_sub(py_hi)?.checked_sub(u64::from(borrow))?;
    (hi == 0).then_some(lo)
}

/// Applies `m` to the leading 128-bit pair `(u, v)`, or returns `None` if a row goes negative.
#[inline]
fn apply_u128(m: super::LehmerMatrix, u: u128, v: u128) -> Option<(u128, u128)> {
    if m.even {
        Some((
            sub_mul_checked(u, m.a, v, m.b)?,
            sub_mul_checked(v, m.d, u, m.c)?,
        ))
    } else {
        Some((
            sub_mul_checked(v, m.b, u, m.a)?,
            sub_mul_checked(u, m.c, v, m.d)?,
        ))
    }
}

/// Computes a unimodular matrix with cofactors below `2^63` reducing `a >= b` (where `a` has
/// `a_bits` significant bits) by about 58 bits up to `TWO_STAGE_MAX_LIMBS` limbs (or about 60.5
/// bits above), or `None` when `a_bits <= 128` or the leading words admit no Euclid step above
/// `STAGE_STOP`.
pub(super) fn half_cofactors(a: &[u64], b: &[u64], a_bits: u64) -> Option<super::LehmerMatrix> {
    if a_bits <= 128 {
        return None;
    }
    let shift = a_bits - 128;
    let u = super::shift_right_top_u128_limbs(a, shift);
    let v = super::shift_right_top_u128_limbs(b, shift);
    let m1 = euclid_u64((u >> 64) as u64, (v >> 64) as u64, u64::MAX)?;
    let Some((nu, nv)) = apply_u128(m1, u, v) else {
        return Some(m1);
    };
    // Exchanging the rows of `m1` keeps it unimodular and orders the reduced pair.
    let (mut m, mut cu, mut cv) = if nu < nv {
        let swapped = super::LehmerMatrix {
            a: m1.c,
            b: m1.d,
            c: m1.a,
            d: m1.b,
            even: !m1.even,
        };
        (swapped, nv, nu)
    } else {
        (m1, nu, nv)
    };
    // A second single-word Euclid stage captures ~58 bits; further stages only reclaim a few
    // bits at much higher cost per bit unless operands are very wide.
    let extra_stages = if a.len() <= TWO_STAGE_MAX_LIMBS { 1 } else { 4 };
    for stage in 0..extra_stages {
        let sh = (128 - cu.leading_zeros()).saturating_sub(64);
        if sh == 0 {
            break;
        }
        let max_sum = m.a.saturating_add(m.c).max(m.b.saturating_add(m.d)).max(1);
        let limit = (COFACTOR_LIMIT - 1) / max_sum;
        if limit <= 1 {
            break;
        }
        let Some(m2) = euclid_u64((cu >> sh) as u64, (cv >> sh) as u64, limit) else {
            break;
        };
        let Some(mc) = super::combine::compose_lehmer(m, m2) else {
            break;
        };
        if stage + 1 == extra_stages {
            return Some(mc);
        }
        let Some((nu2, nv2)) = apply_u128(mc, u, v) else {
            break;
        };
        m = mc;
        if nu2 < nv2 {
            m = super::LehmerMatrix {
                a: m.c,
                b: m.d,
                c: m.a,
                d: m.b,
                even: !m.even,
            };
            cu = nv2;
            cv = nu2;
        } else {
            cu = nu2;
            cv = nv2;
        }
    }
    Some(m)
}
