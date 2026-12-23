//! Recursive Half-GCD reduction for large arbitrary-precision integers.
//!
//! Follows Niels Möller (2008), "On Schönhage's algorithm and subquadratic integer GCD
//! computation", *Mathematics of Computation* 77(261):589–607, Algorithm 1, using non-negative
//! unimodular `2x2` matrices and delegating large products to `num-bigint`. The top-level
//! reduction skips forming the final composed matrix `M1 * M2` because only the reduced pair
//! `(u, v)` is needed.

use std::cmp::Ordering;
use std::mem;

use num_traits::{One as _, Zero as _};

/// Minimum odd bit length for both operands to engage recursive Half-GCD.
///
/// Measured against the Lehmer path on random odd pairs, Half-GCD costs at least 1.3x as much
/// from 2,048 to 131,072 bits and only breaks even near 262,144 bits.
pub(super) const HGCD_THRESHOLD: u64 = 262_144;

/// Base-case bit length below which `hgcd` runs bounded `u128` Lehmer steps directly.
pub(super) const HGCD_BASE_BITS: u64 = 8192;

/// Reusable scratch buffers shared across recursive Half-GCD calls and leaf base reductions.
#[derive(Clone, Debug, Default)]
pub(super) struct HgcdScratch {
    low_buf: Vec<u32>,
    u_limbs: Vec<u64>,
    v_limbs: Vec<u64>,
    nu: Vec<u64>,
    nv: Vec<u64>,
    m: [Vec<u64>; 4],
    nm: [Vec<u64>; 4],
}

impl HgcdScratch {
    #[inline]
    pub(super) const fn new() -> Self {
        Self {
            low_buf: Vec::new(),
            u_limbs: Vec::new(),
            v_limbs: Vec::new(),
            nu: Vec::new(),
            nv: Vec::new(),
            m: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            nm: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }
}

#[inline]
fn mul_skip_01(lhs: &num_bigint::BigUint, rhs: &num_bigint::BigUint) -> num_bigint::BigUint {
    if lhs.is_zero() || rhs.is_zero() {
        num_bigint::BigUint::zero()
    } else if lhs.is_one() {
        rhs.clone()
    } else if rhs.is_one() {
        lhs.clone()
    } else {
        lhs * rhs
    }
}

/// Non-negative unimodular `2x2` matrix mapping reduced `(u, v)` back to `(a, b)` via
/// `a = m00 * u + m01 * v`, `b = m10 * u + m11 * v`.
///
/// `det(M) = +1` when `even` is `true`, and `-1` when `even` is `false`.
#[derive(Clone, Debug)]
pub(super) struct HgcdMatrix {
    pub(super) m00: num_bigint::BigUint,
    pub(super) m01: num_bigint::BigUint,
    pub(super) m10: num_bigint::BigUint,
    pub(super) m11: num_bigint::BigUint,
    pub(super) even: bool,
}

impl HgcdMatrix {
    pub(super) fn identity() -> Self {
        Self {
            m00: num_bigint::BigUint::one(),
            m01: num_bigint::BigUint::zero(),
            m10: num_bigint::BigUint::zero(),
            m11: num_bigint::BigUint::one(),
            even: true,
        }
    }

    pub(super) fn is_identity(&self) -> bool {
        self.even
            && self.m00.is_one()
            && self.m01.is_zero()
            && self.m10.is_zero()
            && self.m11.is_one()
    }

    /// Right-multiplies by the elementary quotient matrix `[[q, 1], [1, 0]]`.
    pub(super) fn step_q(&mut self, q: &num_bigint::BigUint) {
        let old_m00 = mem::take(&mut self.m00);
        let old_m10 = mem::take(&mut self.m10);
        if q.is_one() {
            self.m01 += &old_m00;
            self.m11 += &old_m10;
        } else if let Ok(q_u64) = u64::try_from(q) {
            if !old_m00.is_zero() {
                self.m01 += &old_m00 * q_u64;
            }
            if !old_m10.is_zero() {
                self.m11 += &old_m10 * q_u64;
            }
        } else {
            if !old_m00.is_zero() {
                self.m01 += &old_m00 * q;
            }
            if !old_m10.is_zero() {
                self.m11 += &old_m10 * q;
            }
        }
        self.m00 = mem::replace(&mut self.m01, old_m00);
        self.m10 = mem::replace(&mut self.m11, old_m10);
        self.even = !self.even;
    }

    /// Right-multiplies by `[[1, q1], [0, 1]]` (`det = +1`) for a `q - 1` step followed by swap.
    pub(super) fn step_q_minus_one_swap(&mut self, q1: &num_bigint::BigUint) {
        if q1.is_zero() {
            return;
        }
        if q1.is_one() {
            self.m01 += &self.m00;
            self.m11 += &self.m10;
        } else if let Ok(q1_u64) = u64::try_from(q1) {
            if !self.m00.is_zero() {
                let mut add0 = self.m00.clone();
                add0 *= q1_u64;
                self.m01 += add0;
            }
            if !self.m10.is_zero() {
                let mut add1 = self.m10.clone();
                add1 *= q1_u64;
                self.m11 += add1;
            }
        } else {
            if !self.m00.is_zero() {
                self.m01 += &self.m00 * q1;
            }
            if !self.m10.is_zero() {
                self.m11 += &self.m10 * q1;
            }
        }
    }

    pub(super) fn swap_cols(&mut self) {
        mem::swap(&mut self.m00, &mut self.m01);
        mem::swap(&mut self.m10, &mut self.m11);
        self.even = !self.even;
    }

    pub(super) fn mul(&self, rhs: &Self) -> Self {
        if self.is_identity() {
            return rhs.clone();
        }
        if rhs.is_identity() {
            return self.clone();
        }
        Self {
            m00: mul_skip_01(&self.m00, &rhs.m00) + mul_skip_01(&self.m01, &rhs.m10),
            m01: mul_skip_01(&self.m00, &rhs.m01) + mul_skip_01(&self.m01, &rhs.m11),
            m10: mul_skip_01(&self.m10, &rhs.m00) + mul_skip_01(&self.m11, &rhs.m10),
            m11: mul_skip_01(&self.m10, &rhs.m01) + mul_skip_01(&self.m11, &rhs.m11),
            even: self.even == rhs.even,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MatrixMode {
    Need,
    Discard,
}

#[inline]
fn checked_sub_biguint(
    lhs: num_bigint::BigUint,
    rhs: &num_bigint::BigUint,
) -> Option<num_bigint::BigUint> {
    (lhs >= *rhs).then(|| lhs - rhs)
}

#[inline]
pub(super) fn diff_exceeds_pow2(u: &num_bigint::BigUint, v: &num_bigint::BigUint, p: u64) -> bool {
    let ub = u.bits();
    if ub <= p || u <= v {
        return false;
    }
    let vb = v.bits();
    if ub > vb.max(p).saturating_add(1) {
        return true;
    }
    (u - v).bits() > p
}

/// Computes `(q, r)` for `u >= v > 0`, avoiding division and `q * v` multiplication when
/// `u.bits() - v.bits() <= 4`.
#[inline]
pub(super) fn div_rem_small(
    u: &num_bigint::BigUint,
    v: &num_bigint::BigUint,
) -> (num_bigint::BigUint, num_bigint::BigUint) {
    let gap = u.bits().saturating_sub(v.bits());
    if gap == 0 {
        let d = u - v;
        debug_assert!(d < *v);
        return (num_bigint::BigUint::one(), d);
    }
    if gap == 1 {
        let mut r = u - v;
        let mut q = 1_u64;
        while r >= *v {
            r -= v;
            q += 1;
        }
        debug_assert!(r < *v && q <= 3);
        return (num_bigint::BigUint::from(q), r);
    }
    if gap <= 4 {
        let mut r = u.clone();
        let mut shifted = v << gap;
        let mut q = 0_u64;
        for shift in (0..=gap).rev() {
            if r >= shifted {
                r -= &shifted;
                q |= 1_u64 << shift;
            }
            if shift > 0 {
                shifted >>= 1_u32;
            }
        }
        debug_assert!(r < *v);
        return (num_bigint::BigUint::from(q), r);
    }
    num_traits::Euclid::div_rem_euclid(u, v)
}

fn low_bits(x: &num_bigint::BigUint, p: u64, buf: &mut Vec<u32>) -> num_bigint::BigUint {
    if x.bits() <= p {
        return x.clone();
    }
    let full_u32s = usize::try_from(p / 32).unwrap_or(usize::MAX);
    let rem_bits = u32::try_from(p % 32).unwrap_or(0);
    let mut iter = x.iter_u32_digits();
    buf.clear();
    buf.reserve(full_u32s.saturating_add(usize::from(rem_bits > 0)));
    for _ in 0..full_u32s {
        let Some(d) = iter.next() else {
            break;
        };
        buf.push(d);
    }
    if rem_bits > 0
        && let Some(d) = iter.next()
    {
        buf.push(d & ((1_u32 << rem_bits) - 1));
    }
    num_bigint::BigUint::from_slice(buf)
}

/// Computes `(u, v) = M^{-1}(a, b)` using already-reduced upper halves `(c, d) = M^{-1}(a >> p, b >> p)`
/// and the low `p` bits of `(a, b)`, returning `Some((max(u, v), min(u, v), u < v))` when neither
/// component underflows.
pub(super) fn adjust_inv(
    m: &HgcdMatrix,
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    mut c: num_bigint::BigUint,
    mut d: num_bigint::BigUint,
    p: u64,
    low_buf: &mut Vec<u32>,
) -> Option<(num_bigint::BigUint, num_bigint::BigUint, bool)> {
    let a0 = low_bits(a, p, low_buf);
    let b0 = low_bits(b, p, low_buf);
    c <<= p;
    d <<= p;
    let (u, v) = if m.even {
        c += mul_skip_01(&m.m11, &a0);
        let u = checked_sub_biguint(c, &mul_skip_01(&m.m01, &b0))?;
        d += mul_skip_01(&m.m00, &b0);
        let v = checked_sub_biguint(d, &mul_skip_01(&m.m10, &a0))?;
        (u, v)
    } else {
        c += mul_skip_01(&m.m01, &b0);
        let u = checked_sub_biguint(c, &mul_skip_01(&m.m11, &a0))?;
        d += mul_skip_01(&m.m10, &a0);
        let v = checked_sub_biguint(d, &mul_skip_01(&m.m00, &b0))?;
        (u, v)
    };
    if u >= v {
        Some((u, v, false))
    } else {
        Some((v, u, true))
    }
}

pub(super) fn hgcd_base(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    stop_bits: u64,
    hs: &mut HgcdScratch,
) -> (num_bigint::BigUint, num_bigint::BigUint, HgcdMatrix) {
    let u_limbs = &mut hs.u_limbs;
    let v_limbs = &mut hs.v_limbs;
    super::load_shifted_limbs(a, 0, u_limbs);
    super::load_shifted_limbs(b, 0, v_limbs);
    let nu = &mut hs.nu;
    let nv = &mut hs.nv;

    let [m00, m01, m10, m11] = &mut hs.m;
    let [nm00, nm01, nm10, nm11] = &mut hs.nm;
    m00.clear();
    m00.push(1_u64);
    m01.clear();
    m10.clear();
    m11.clear();
    m11.push(1_u64);
    let mut even = true;

    while super::limbs_bit_len(v_limbs) > stop_bits {
        let u_bits = super::limbs_bit_len(u_limbs);
        let v_bits = super::limbs_bit_len(v_limbs);
        if u_bits <= 128 {
            break;
        }
        if u_bits.saturating_sub(v_bits) <= 64
            && let Some(lm) =
                super::lehmer_cofactors_limbs_bounded(u_limbs, v_limbs, u_bits, stop_bits)
        {
            if lm.even {
                super::fused_sub_mul_limbs(u_limbs, lm.a, v_limbs, lm.b, nu);
                super::fused_sub_mul_limbs(v_limbs, lm.d, u_limbs, lm.c, nv);
            } else {
                super::fused_sub_mul_limbs(v_limbs, lm.b, u_limbs, lm.a, nu);
                super::fused_sub_mul_limbs(u_limbs, lm.c, v_limbs, lm.d, nv);
            }
            if super::cmp_limbs(nu, nv) == Ordering::Less {
                break;
            }
            // Right-multiply M by [[lm.d, lm.b], [lm.c, lm.a]].
            super::fused_add_mul_limbs(m00, lm.d, m01, lm.c, nm00);
            super::fused_add_mul_limbs(m00, lm.b, m01, lm.a, nm01);
            super::fused_add_mul_limbs(m10, lm.d, m11, lm.c, nm10);
            super::fused_add_mul_limbs(m10, lm.b, m11, lm.a, nm11);
            mem::swap(u_limbs, nu);
            mem::swap(v_limbs, nv);
            mem::swap(m00, nm00);
            mem::swap(m01, nm01);
            mem::swap(m10, nm10);
            mem::swap(m11, nm11);
            even = even == lm.even;
        } else {
            break;
        }
    }

    let mut u = super::limbs_to_biguint(u_limbs);
    let mut v = super::limbs_to_biguint(v_limbs);
    let mut m = HgcdMatrix {
        m00: super::limbs_to_biguint(m00),
        m01: super::limbs_to_biguint(m01),
        m10: super::limbs_to_biguint(m10),
        m11: super::limbs_to_biguint(m11),
        even,
    };

    while v.bits() > stop_bits && diff_exceeds_pow2(&u, &v, stop_bits) {
        let (q, r) = div_rem_small(&u, &v);
        if r.bits() > stop_bits {
            m.step_q(&q);
            u = v;
            v = r;
        } else if !q.is_one() {
            let q1 = q - 1_u64;
            m.step_q_minus_one_swap(&q1);
            let mut sum = r;
            sum += &v;
            u = sum;
            break;
        } else {
            break;
        }
    }

    (u, v, m)
}

pub(super) fn hgcd_inner(
    a: &num_bigint::BigUint,
    b: &num_bigint::BigUint,
    mode: MatrixMode,
    hs: &mut HgcdScratch,
) -> Option<(num_bigint::BigUint, num_bigint::BigUint, Option<HgcdMatrix>)> {
    let n = a.bits();
    let p = n.div_ceil(2);
    if n <= HGCD_BASE_BITS {
        let (u, v, m) = hgcd_base(a, b, p, hs);
        let progressed = !m.is_identity();
        return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
    }
    if b.bits() <= p || !diff_exceeds_pow2(a, b, p) {
        return None;
    }

    let a1 = a >> p;
    let b1 = b >> p;
    let (mut u, mut v, mut m) = match hgcd_inner(&a1, &b1, MatrixMode::Need, hs) {
        Some((c, d, Some(mut mat))) => match adjust_inv(&mat, a, b, c, d, p, &mut hs.low_buf) {
            Some((u, v, swapped)) => {
                if swapped {
                    mat.swap_cols();
                }
                (u, v, mat)
            }
            None => (a.clone(), b.clone(), HgcdMatrix::identity()),
        },
        _ => (a.clone(), b.clone(), HgcdMatrix::identity()),
    };

    let mut progressed = !m.is_identity();
    if v.bits() > p && diff_exceeds_pow2(&u, &v, p) {
        let (q, r) = div_rem_small(&u, &v);
        if r.bits() > p {
            if mode == MatrixMode::Need {
                m.step_q(&q);
            }
            u = v;
            v = r;
            progressed = true;
        } else if !q.is_one() {
            if mode == MatrixMode::Need {
                let q1 = q - 1_u64;
                m.step_q_minus_one_swap(&q1);
            }
            let mut sum = r;
            sum += &v;
            u = sum;
            return Some((u, v, (mode == MatrixMode::Need).then_some(m)));
        } else {
            return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
        }
    } else {
        return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
    }

    let m_bits = u.bits();
    let s2 = (2 * p).saturating_sub(m_bits);
    let can_second = m_bits > p
        && v.bits() > p
        && diff_exceeds_pow2(&u, &v, p)
        && s2 > 0
        && m_bits.saturating_sub(s2) < n
        && v.bits() > s2
        && diff_exceeds_pow2(&u, &v, s2);
    if !can_second {
        return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
    }

    let u2 = &u >> s2;
    let v2 = &v >> s2;
    let Some((c2, d2, Some(mut m2))) = hgcd_inner(&u2, &v2, MatrixMode::Need, hs) else {
        return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
    };
    let Some((u_fin, v_fin, swapped2)) = adjust_inv(&m2, &u, &v, c2, d2, s2, &mut hs.low_buf)
    else {
        return progressed.then_some((u, v, (mode == MatrixMode::Need).then_some(m)));
    };
    let mat_out = (mode == MatrixMode::Need).then(|| {
        if swapped2 {
            m2.swap_cols();
        }
        m.mul(&m2)
    });
    Some((u_fin, v_fin, mat_out))
}

pub(super) fn gcd_odd_biguint_hgcd(
    mut a: num_bigint::BigUint,
    mut b: num_bigint::BigUint,
    shift: u64,
    scratch: &mut super::GcdScratch,
) -> num_bigint::BigUint {
    while !b.is_zero() {
        if a < b {
            mem::swap(&mut a, &mut b);
        }
        if b.is_one() {
            return num_bigint::BigUint::one() << shift;
        }
        let a_bits = a.bits();
        let b_bits = b.bits();
        if b_bits < HGCD_THRESHOLD {
            super::load_shifted_limbs(&a, 0, &mut scratch.a);
            super::load_shifted_limbs(&b, 0, &mut scratch.b);
            return super::gcd_odd_limbs_with_scratch(shift, scratch);
        }
        if a_bits.saturating_sub(b_bits) <= a_bits / 4 {
            if let Some((mut u, v, _)) = hgcd_inner(&a, &b, MatrixMode::Discard, &mut scratch.hgcd)
            {
                if v.is_zero() {
                    let tz = u.trailing_zeros().unwrap_or(0);
                    if tz > 0 {
                        u >>= tz;
                    }
                    return u << shift;
                }
                let rem = if u.bits() == v.bits() {
                    let d = u - &v;
                    debug_assert!(d < v);
                    d
                } else {
                    u % &v
                };
                a = v;
                b = rem;
            } else {
                let rem = a % &b;
                a = b;
                b = rem;
            }
        } else {
            let rem = a % &b;
            a = b;
            b = rem;
        }
        if !a.is_zero() {
            let tz = a.trailing_zeros().unwrap_or(0);
            if tz > 0 {
                a >>= tz;
            }
        }
        if !b.is_zero() {
            let tz = b.trailing_zeros().unwrap_or(0);
            if tz > 0 {
                b >>= tz;
            }
        }
    }

    a << shift
}
