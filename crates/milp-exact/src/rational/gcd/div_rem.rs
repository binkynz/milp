//! Multi-limb Euclidean division and remainder on `u64` limbs (Knuth Algorithm D).
//!
//! Follows Donald E. Knuth (1997), *The Art of Computer Programming*, Volume 2: Seminumerical
//! Algorithms, 3rd edition, Section 4.3.1, Algorithm D, avoiding the `u32`-limb conversion and
//! per-step allocations of `num-bigint` inside repeated GCD reductions.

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
    let u_len = u.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
    let v_len = v.iter().rposition(|&w| w != 0).map_or(0, |i| i + 1);
    let (Some(u), Some(v)) = (u.get(..u_len), v.get(..v_len)) else {
        rem_out.clear();
        return;
    };
    debug_assert!(!v.is_empty());
    if v.is_empty() {
        rem_out.clear();
        return;
    }
    if super::cmp_limbs(u, v) == Ordering::Less {
        rem_out.clear();
        rem_out.extend_from_slice(u);
        return;
    }
    if let [d] = *v {
        let d_u = u128::from(d);
        let mut rem = 0_u128;
        for &ui in u.iter().rev() {
            let cur = (rem << 64) | u128::from(ui);
            rem = cur % d_u;
        }
        rem_out.clear();
        if rem != 0 {
            rem_out.push(rem as u64);
        }
        return;
    }

    let n = v.len();
    let m = u.len() - n;
    let shift = v.last().copied().unwrap_or(0).leading_zeros();

    scratch.vn.resize(n, 0);
    scratch.un.resize(m + n + 1, 0);
    if shift == 0 {
        scratch.vn.copy_from_slice(v);
        if let Some(dst) = scratch.un.get_mut(..u.len()) {
            dst.copy_from_slice(u);
        }
        if let Some(top) = scratch.un.get_mut(u.len()) {
            *top = 0;
        }
    } else {
        let rshift = 64 - shift;
        let mut carry = 0_u64;
        for (dst, &vi) in scratch.vn.iter_mut().zip(v) {
            *dst = (vi << shift) | carry;
            carry = vi >> rshift;
        }
        carry = 0;
        for (dst, &ui) in scratch.un.iter_mut().zip(u) {
            *dst = (ui << shift) | carry;
            carry = ui >> rshift;
        }
        if let Some(top) = scratch.un.get_mut(u.len()) {
            *top = carry;
        }
    }

    let v_top = scratch.vn.get(n - 1).copied().unwrap_or(0);
    let v_next = scratch.vn.get(n - 2).copied().unwrap_or(0);
    let v_top_u = u128::from(v_top);
    let v_next_u = u128::from(v_next);

    for j in (0..=m).rev() {
        let u_hi = scratch.un.get(j + n).copied().unwrap_or(0);
        let u_mid = scratch.un.get(j + n - 1).copied().unwrap_or(0);
        let u_lo = scratch.un.get(j + n - 2).copied().unwrap_or(0);

        let (mut qhat, mut rhat) = if u_hi >= v_top {
            (u64::MAX, u128::from(u_mid) + v_top_u)
        } else {
            let num = (u128::from(u_hi) << 64) | u128::from(u_mid);
            let q = (num / v_top_u) as u64;
            let r = num - u128::from(q) * v_top_u;
            (q, r)
        };
        while rhat <= u128::from(u64::MAX)
            && u128::from(qhat) * v_next_u > ((rhat << 64) | u128::from(u_lo))
        {
            qhat = qhat.wrapping_sub(1);
            rhat += v_top_u;
        }

        let qhat_u = u128::from(qhat);
        let mut borrow = 0_u128;
        if let Some(u_win) = scratch.un.get_mut(j..j + n) {
            for (dst, &vi) in u_win.iter_mut().zip(&scratch.vn) {
                let p = qhat_u * u128::from(vi) + borrow;
                let (diff, b) = dst.overflowing_sub(p as u64);
                *dst = diff;
                borrow = (p >> 64) + u128::from(b);
            }
        }
        let underflow = if let Some(top) = scratch.un.get_mut(j + n) {
            let (diff, b) = top.overflowing_sub(borrow as u64);
            *top = diff;
            b || (borrow >> 64) != 0
        } else {
            borrow != 0
        };
        if underflow {
            let mut carry = 0_u64;
            if let Some(u_win) = scratch.un.get_mut(j..j + n) {
                for (dst, &vi) in u_win.iter_mut().zip(&scratch.vn) {
                    let s = u128::from(*dst) + u128::from(vi) + u128::from(carry);
                    *dst = s as u64;
                    carry = (s >> 64) as u64;
                }
            }
            if let Some(top) = scratch.un.get_mut(j + n) {
                *top = top.wrapping_add(carry);
            }
        }
    }

    rem_out.clear();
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

    proptest! {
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
