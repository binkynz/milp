//! Multi-limb Euclidean division and remainder on `u64` limbs (Knuth Algorithm D).
//!
//! Follows Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2: Seminumerical
//! Algorithms, 3rd edition, Section 4.3.1, Algorithm D, avoiding the `u32`-limb conversion and
//! per-step allocations of `num-bigint` inside repeated GCD reductions. Trial quotients use the
//! invariant-divisor reciprocal of Niels Möller and Torbjörn Granlund (2011), "Improved division
//! by invariant integers", *IEEE Transactions on Computers* 60(2):165–175, Algorithm 4, and each
//! multiply-subtract pass runs two independent borrow chains over the halves of the divisor.

use std::cmp::Ordering;

/// Reusable scratch buffers for `u64`-limb Knuth Algorithm D division.
#[derive(Clone, Debug, Default)]
pub(crate) struct DivRemScratch {
    un: Vec<u64>,
    vn: Vec<u64>,
}

impl DivRemScratch {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            un: Vec::new(),
            vn: Vec::new(),
        }
    }
}

/// Computes `rem = u % v` in place on trimmed `u64` slices using `scratch`, storing the trimmed
/// remainder in `rem_out`.
///
/// Precondition: `v` is non-empty and trimmed (`v.last() != Some(&0)`).
pub(crate) fn rem_limbs_into(
    u: &[u64],
    v: &[u64],
    rem_out: &mut Vec<u64>,
    scratch: &mut DivRemScratch,
) {
    div_rem_inner(u, v, None, rem_out, scratch);
}

/// Computes `quot = u / v` and `rem = u % v` on `u64` slices using `scratch`, storing both trimmed.
///
/// Leaves both outputs empty when `v` is zero.
pub(crate) fn div_rem_limbs_into(
    u: &[u64],
    v: &[u64],
    quot: &mut Vec<u64>,
    rem_out: &mut Vec<u64>,
    scratch: &mut DivRemScratch,
) {
    div_rem_inner(u, v, Some(quot), rem_out, scratch);
}

fn div_rem_inner(
    u: &[u64],
    v: &[u64],
    mut quot: Option<&mut Vec<u64>>,
    rem_out: &mut Vec<u64>,
    scratch: &mut DivRemScratch,
) {
    if let Some(q) = quot.as_deref_mut() {
        q.clear();
    }
    let u_len = u.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
    let v_len = v.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
    rem_out.clear();
    let (Some(u), Some(v)) = (u.get(..u_len), v.get(..v_len)) else {
        return;
    };
    if v.is_empty() {
        return;
    }
    if super::cmp_limbs(u, v) == Ordering::Less {
        rem_out.extend_from_slice(u);
        return;
    }
    if let [d] = *v {
        div_rem_limb(u, d, quot, rem_out);
        return;
    }

    let n = v.len();
    let m = u.len() - n;
    let shift = v.last().copied().unwrap_or(0).leading_zeros();

    scratch.vn.resize(n, 0);
    scratch.un.resize(m + n + 1, 0);
    shift_left_into(v, shift, &mut scratch.vn);
    shift_left_into(u, shift, &mut scratch.un);

    let top = scratch.vn.get(n - 1).copied().unwrap_or(0);
    let divisor = Divisor {
        limbs: &scratch.vn,
        top,
        next: scratch.vn.get(n - 2).copied().unwrap_or(0),
        inv: reciprocal(top),
    };
    if let Some(q) = quot.as_deref_mut() {
        q.resize(m + 1, 0);
    }
    for j in (0..=m).rev() {
        let Some(window) = scratch.un.get_mut(j..=j + n) else {
            continue;
        };
        let digit = divisor.reduce(window);
        if let Some(q_slot) = quot.as_deref_mut().and_then(|q| q.get_mut(j)) {
            *q_slot = digit;
        }
    }
    if let Some(q) = quot {
        super::trim_limbs(q);
    }

    if let Some(rem_sl) = scratch.un.get(..n) {
        if shift == 0 {
            rem_out.extend_from_slice(rem_sl);
        } else {
            let lshift = 64 - shift;
            rem_out.reserve(n);
            for idx in 0..n {
                let lo = rem_sl.get(idx).copied().unwrap_or(0);
                let hi = rem_sl.get(idx + 1).copied().unwrap_or(0);
                rem_out.push((lo >> shift) | (hi << lshift));
            }
        }
    }
    super::trim_limbs(rem_out);
}

/// Divides trimmed `u` by the nonzero limb `d`, storing the trimmed quotient and remainder.
fn div_rem_limb(u: &[u64], d: u64, mut quot: Option<&mut Vec<u64>>, rem_out: &mut Vec<u64>) {
    // Normalize so `div_2by1` applies: `(u * 2^s) / (d * 2^s)` keeps the quotient and scales
    // the remainder by `2^s`.
    let s = d.leading_zeros();
    let dn = d << s;
    let inv = reciprocal(dn);
    let mut rem = if s == 0 {
        0
    } else {
        u.last().copied().unwrap_or(0) >> (64 - s)
    };
    if let Some(q) = quot.as_deref_mut() {
        q.resize(u.len(), 0);
    }
    for i in (0..u.len()).rev() {
        let ui = u.get(i).copied().unwrap_or(0);
        let lo = if s == 0 {
            ui
        } else {
            let below = i
                .checked_sub(1)
                .and_then(|j| u.get(j))
                .copied()
                .unwrap_or(0);
            (ui << s) | (below >> (64 - s))
        };
        let (qi, ri) = div_2by1(rem, lo, dn, inv);
        if let Some(q_slot) = quot.as_deref_mut().and_then(|q| q.get_mut(i)) {
            *q_slot = qi;
        }
        rem = ri;
    }
    if let Some(q) = quot {
        super::trim_limbs(q);
    }
    if rem != 0 {
        rem_out.push(rem >> s);
    }
}

/// Writes `src << shift` for `shift < 64` into `dst`, with the shifted-out bits in the limb after
/// it when `dst` has one.
#[inline]
fn shift_left_into(src: &[u64], shift: u32, dst: &mut [u64]) {
    let mut carry = 0_u64;
    if shift == 0 {
        for (slot, &limb) in dst.iter_mut().zip(src) {
            *slot = limb;
        }
    } else {
        for (slot, &limb) in dst.iter_mut().zip(src) {
            *slot = (limb << shift) | carry;
            carry = limb >> (64 - shift);
        }
    }
    if let Some(top) = dst.get_mut(src.len()) {
        *top = carry;
    }
}

/// Normalized divisor of at least two limbs with its two leading limbs and reciprocal.
struct Divisor<'a> {
    limbs: &'a [u64],
    top: u64,
    next: u64,
    inv: u64,
}

impl Divisor<'_> {
    /// Reduces `window`, one limb longer than the divisor, modulo it and returns the quotient
    /// digit.
    #[inline]
    fn reduce(&self, window: &mut [u64]) -> u64 {
        let Some((top, low)) = window.split_last_mut() else {
            return 0;
        };
        let (u_lo, u_mid) = match low {
            [.., lo, mid] => (*lo, *mid),
            _ => (0, 0),
        };
        let top_wide = u128::from(self.top);
        let (mut qhat, mut rhat) = if *top >= self.top {
            (u64::MAX, u128::from(u_mid) + top_wide)
        } else {
            let (q, r) = div_2by1(*top, u_mid, self.top, self.inv);
            (q, u128::from(r))
        };
        while rhat <= u128::from(u64::MAX)
            && u128::from(qhat) * u128::from(self.next) > ((rhat << 64) | u128::from(u_lo))
        {
            qhat = qhat.wrapping_sub(1);
            rhat += top_wide;
        }

        let borrow = sub_mul_limbs(low, self.limbs, qhat);
        let (diff, underflow) = top.overflowing_sub(borrow as u64);
        *top = diff;
        if underflow || (borrow >> 64) != 0 {
            qhat = qhat.wrapping_sub(1);
            let mut carry = 0_u64;
            for (dst, &vi) in low.iter_mut().zip(self.limbs) {
                let s = u128::from(*dst) + u128::from(vi) + u128::from(carry);
                *dst = s as u64;
                carry = (s >> 64) as u64;
            }
            *top = top.wrapping_add(carry);
        }

        qhat
    }
}

/// Returns the reciprocal `floor((2^128 - 1) / d) - 2^64` of a normalized `d >= 2^63`.
#[inline]
fn reciprocal(d: u64) -> u64 {
    debug_assert!(d >> 63 == 1);
    (u128::MAX / u128::from(d.max(1 << 63))) as u64
}

/// Divides `u1 * 2^64 + u0` by a normalized `d` with `u1 < d`, given `v = reciprocal(d)`, returning
/// the quotient and remainder (Möller and Granlund 2011, Algorithm 4).
#[inline]
fn div_2by1(u1: u64, u0: u64, d: u64, v: u64) -> (u64, u64) {
    debug_assert!(u1 < d && d >> 63 == 1);
    let prod = u128::from(v) * u128::from(u1) + ((u128::from(u1) << 64) | u128::from(u0));
    let mut q1 = ((prod >> 64) as u64).wrapping_add(1);
    let q0 = prod as u64;
    let mut r = u0.wrapping_sub(q1.wrapping_mul(d));
    if r > q0 {
        q1 = q1.wrapping_sub(1);
        r = r.wrapping_add(d);
    }
    if r >= d {
        q1 = q1.wrapping_add(1);
        r -= d;
    }
    (q1, r)
}

/// Minimum divisor length for splitting the multiply-subtract pass into two borrow chains.
const SPLIT_MIN_LIMBS: usize = 8;

/// Subtracts `q * v` from the low `v.len()` limbs of `win`, returning the borrow out of the top.
///
/// Each step keeps `q * v_i + c <= 2^128 - 2^64`, so the single-limb borrow `c` stays below
/// `2^64`. Long divisors run two independent chains over the halves and then ripple the lower
/// chain's borrow into the upper half, which hides the carry latency behind the multiplies.
#[inline]
fn sub_mul_limbs(win: &mut [u64], v: &[u64], q: u64) -> u128 {
    let n = win.len().min(v.len());
    let q_u = u128::from(q);
    if n < SPLIT_MIN_LIMBS {
        return u128::from(sub_mul_chain(win, v, q_u));
    }
    let h = n / 2;
    let (Some((w_lo, w_hi)), Some((v_lo, v_hi))) = (
        win.get_mut(..n).map(|w| w.split_at_mut(h)),
        v.get(..n).map(|v| v.split_at(h)),
    ) else {
        return u128::from(sub_mul_chain(win, v, q_u));
    };
    let (mut c_lo, mut c_hi) = (0_u64, 0_u64);
    for ((a, &va), (b, &vb)) in w_lo.iter_mut().zip(v_lo).zip(w_hi.iter_mut().zip(v_hi)) {
        let p_lo = q_u * u128::from(va) + u128::from(c_lo);
        let p_hi = q_u * u128::from(vb) + u128::from(c_hi);
        let (r_lo, b_lo) = a.overflowing_sub(p_lo as u64);
        let (r_hi, b_hi) = b.overflowing_sub(p_hi as u64);
        *a = r_lo;
        *b = r_hi;
        c_lo = (p_lo >> 64) as u64 + u64::from(b_lo);
        c_hi = (p_hi >> 64) as u64 + u64::from(b_hi);
    }
    if let (Some(w_tail), Some(v_tail)) = (w_hi.get_mut(h..), v_hi.get(h..)) {
        c_hi = sub_mul_chain_from(w_tail, v_tail, q_u, c_hi);
    }
    let mut ripple = c_lo;
    for b in w_hi.iter_mut() {
        if ripple == 0 {
            break;
        }
        let (r, under) = b.overflowing_sub(ripple);
        *b = r;
        ripple = u64::from(under);
    }
    u128::from(c_hi) + u128::from(ripple)
}

#[inline]
fn sub_mul_chain(win: &mut [u64], v: &[u64], q_u: u128) -> u64 {
    sub_mul_chain_from(win, v, q_u, 0)
}

#[inline]
fn sub_mul_chain_from(win: &mut [u64], v: &[u64], q_u: u128, mut c: u64) -> u64 {
    for (d, &vi) in win.iter_mut().zip(v) {
        let p = q_u * u128::from(vi) + u128::from(c);
        let (r, under) = d.overflowing_sub(p as u64);
        *d = r;
        c = (p >> 64) as u64 + u64::from(under);
    }
    c
}

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Zero as _};
    use proptest::prelude::*;

    fn to_big(limbs: &[u64]) -> num_bigint::BigUint {
        super::super::limbs_to_biguint(limbs)
    }

    fn from_big(val: &num_bigint::BigUint) -> Vec<u64> {
        val.iter_u64_digits().collect()
    }

    fn check_div_rem(u: &num_bigint::BigUint, v: &num_bigint::BigUint) {
        assert!(!v.is_zero());
        let want_r = u % v;
        let u_l = from_big(u);
        let v_l = from_big(v);
        let mut scratch = super::DivRemScratch::new();
        let mut got_r_only = vec![u64::MAX; 16];
        super::rem_limbs_into(&u_l, &v_l, &mut got_r_only, &mut scratch);
        assert_eq!(to_big(&got_r_only), want_r, "rem mismatch u={u} v={v}");
        assert_ne!(got_r_only.last(), Some(&0), "untrimmed remainder");
        let mut got_q = vec![u64::MAX; 16];
        let mut got_r = vec![u64::MAX; 16];
        super::div_rem_limbs_into(&u_l, &v_l, &mut got_q, &mut got_r, &mut scratch);
        assert_eq!(to_big(&got_q), u / v, "quot mismatch u={u} v={v}");
        assert_eq!(got_r, got_r_only, "rem mismatch u={u} v={v}");
        assert_ne!(got_q.last(), Some(&0), "untrimmed quotient");
    }

    #[test]
    fn div_rem_limbs_matches_biguint_on_knuth_d_corner_cases() {
        let one = num_bigint::BigUint::one();
        let max64 = num_bigint::BigUint::from(u64::MAX);
        // Classic Knuth Algorithm D add-back trigger (`qhat` overestimated by 1):
        // v = (b/2) * b + (b - 1), u = (b/2 - 1) * b^2 + (b - 1) * b + ...
        let b = &one << 64_u32;
        let b2 = &one << 128_u32;
        let b3 = &one << 192_u32;
        let b4 = &one << 256_u32;
        let v_addback = (&one << 127_u32) + &b + &max64;
        let u_addback = ((&one << 63_u32) - &one) * &b3 + (&b - &one) * &b2;
        check_div_rem(&u_addback, &v_addback);
        check_div_rem(&((&one << 192_u32) - &one), &((&one << 128_u32) - &one));
        check_div_rem(&b4, &((&one << 128_u32) + &one));
        // u_hi == v_top case triggering qhat = u64::MAX.
        let v_same_top = (&max64 << 128_u32) | (&max64 << 64_u32) | &max64;
        let u_same_top = (&max64 << 192_u32) | (&max64 << 128_u32);
        check_div_rem(&u_same_top, &v_same_top);
        // u_hi == v_top with add-back (all MAX words).
        check_div_rem(
            &((&max64 << 192_u32) | (&max64 << 128_u32) | (&one << 64_u32)),
            &((&max64 << 128_u32) | (&max64 << 64_u32) | &max64),
        );
        // Zero, smaller, equal, single-limb, unshifted, shifted.
        check_div_rem(&num_bigint::BigUint::zero(), &one);
        check_div_rem(&one, &one);
        check_div_rem(&one, &max64);
        check_div_rem(&b4, &one);
        check_div_rem(&b4, &b);
        check_div_rem(&((&b4) - &one), &max64);
        check_div_rem(&((&one << 500_u32) + 17_u64), &((&one << 250_u32) + 3_u64));
        check_div_rem(&((&one << 500_u32) + 17_u64), &((&one << 250_u32) - 1_u64));
        check_div_rem(&((&one << 500_u32) * 3_u64), &((&one << 250_u32) * 3_u64));
    }

    fn sub_mul_reference(win: &[u64], v: &[u64], q: u64) -> (Vec<u64>, u128) {
        let mut out = win.to_vec();
        let n = win.len().min(v.len());
        let borrow = u128::from(super::sub_mul_chain(
            out.get_mut(..n).unwrap_or(&mut []),
            v.get(..n).unwrap_or(&[]),
            u128::from(q),
        ));
        (out, borrow)
    }

    fn check_sub_mul(win: &[u64], v: &[u64], q: u64) {
        let (want, want_borrow) = sub_mul_reference(win, v, q);
        let mut got = win.to_vec();
        let borrow = super::sub_mul_limbs(&mut got, v, q);
        assert_eq!(
            (&got, borrow),
            (&want, want_borrow),
            "q={q} len={}",
            v.len()
        );
        // Value identity: win - q * v == got - borrow * 2^(64 n).
        let n = win.len().min(v.len());
        let lhs =
            to_big(win.get(..n).unwrap_or(&[])) + (num_bigint::BigUint::from(borrow) << (64 * n));
        let rhs = to_big(want.get(..n).unwrap_or(&[])) + to_big(v.get(..n).unwrap_or(&[])) * q;
        assert_eq!(lhs, rhs);
    }

    #[test]
    fn div_2by1_matches_u128_division_on_extremes() {
        for d in [
            1_u64 << 63,
            (1_u64 << 63) + 1,
            u64::MAX - 1,
            u64::MAX,
            0xdead_beef_0000_0001 | (1 << 63),
        ] {
            let v = super::reciprocal(d);
            assert_eq!(u128::from(v), u128::MAX / u128::from(d) - (1_u128 << 64));
            for u1 in [0, 1, d / 2, d - 2, d - 1] {
                for u0 in [0, 1, d - 1, d, u64::MAX - 1, u64::MAX] {
                    let num = (u128::from(u1) << 64) | u128::from(u0);
                    let want = ((num / u128::from(d)) as u64, (num % u128::from(d)) as u64);
                    assert_eq!(super::div_2by1(u1, u0, d, v), want, "u1={u1} u0={u0} d={d}");
                }
            }
        }
    }

    #[test]
    fn sub_mul_limbs_split_matches_single_chain_on_extremes() {
        for n in [1_usize, 7, 8, 9, 16, 17, 63, 64, 191] {
            let max = vec![u64::MAX; n];
            let zero = vec![0_u64; n];
            let mut one_low = vec![0_u64; n];
            if let Some(low) = one_low.first_mut() {
                *low = 1;
            }
            for q in [0, 1, 2, u64::MAX - 1, u64::MAX] {
                check_sub_mul(&zero, &max, q);
                check_sub_mul(&max, &max, q);
                check_sub_mul(&one_low, &max, q);
                check_sub_mul(&zero, &one_low, q);
                check_sub_mul(&max, &zero, q);
            }
        }
    }

    proptest! {
        #[test]
        fn prop_div_2by1_matches_u128_division(d in any::<u64>(), u1 in any::<u64>(), u0 in any::<u64>()) {
            let d = d | (1 << 63);
            let u1 = u1 % d;
            let num = (u128::from(u1) << 64) | u128::from(u0);
            let want = ((num / u128::from(d)) as u64, (num % u128::from(d)) as u64);
            prop_assert_eq!(super::div_2by1(u1, u0, d, super::reciprocal(d)), want);
        }

        #[test]
        fn prop_sub_mul_limbs_matches_single_chain(
            win in prop::collection::vec(any::<u64>(), 1..80),
            v in prop::collection::vec(any::<u64>(), 1..80),
            q in any::<u64>(),
            saturate in 0_u8..4,
        ) {
            let v: Vec<u64> = match saturate {
                0 => v,
                1 => v.iter().map(|w| w | (u64::MAX << 8)).collect(),
                _ => v.iter().map(|_| u64::MAX).collect(),
            };
            let q = if saturate == 3 { u64::MAX } else { q };
            check_sub_mul(&win, &v, q);
        }

        #[test]
        fn prop_div_rem_wide_matches_biguint(
            u_w in prop::collection::vec(any::<u64>(), 1..120),
            v_w in prop::collection::vec(any::<u64>(), 2..70),
            shift in 0_u32..64,
        ) {
            let u = to_big(&u_w);
            let mut v = to_big(&v_w);
            if v.is_zero() {
                v = num_bigint::BigUint::one();
            }
            v >>= shift;
            if v.is_zero() {
                v = num_bigint::BigUint::one();
            }
            check_div_rem(&u, &v);
            check_div_rem(&(&u * &v + (&v - 1_u64)), &v);
        }

        #[test]
        fn prop_div_rem_limbs_matches_biguint(
            u_w in prop::collection::vec(any::<u64>(), 0..24),
            v_w in prop::collection::vec(any::<u64>(), 1..16),
            shift in 0_u32..64,
        ) {
            let u = to_big(&u_w);
            let mut v = to_big(&v_w);
            if v.is_zero() {
                v = num_bigint::BigUint::one();
            }
            v <<= shift;
            check_div_rem(&u, &v);
            if !u.is_zero() {
                check_div_rem(&(&u * &v), &v);
                check_div_rem(&(&u * &v + (&v - 1_u64)), &v);
            }
        }
    }
}
