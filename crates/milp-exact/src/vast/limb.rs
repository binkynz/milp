//! Active-limb unsigned 64-bit arithmetic and Lehmer GCD helpers for [`super::Vast`].
//!
//! Multi-limb GCD accelerates elimination using Derrick H. Lehmer (1938), "Euclid's algorithm for
//! large numbers", The American Mathematical Monthly 45(4):227-233, operating strictly over active
//! limbs.

use std::cmp::Ordering;

// Unsigned arithmetic on little-endian limb arrays of the wide integer's width, each loop over
// the active limbs only.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limbs;

impl Limbs {
    // Active limb count up to `limit`, trimming trailing zeros.
    #[inline]
    pub(super) fn trim(limbs: &[u64; super::LIMBS], limit: usize) -> usize {
        limbs
            .get(..limit)
            .and_then(|slice| slice.iter().rposition(|&limb| limb != 0))
            .map_or(0, |at| at + 1)
    }

    #[inline]
    pub(super) fn length_within(limbs: &[u64; super::LIMBS], used: usize) -> u32 {
        let Some(top_idx) = used.checked_sub(1) else {
            return 0;
        };
        let top = limbs
            .get(top_idx)
            .map_or(0, |limb| 64 - limb.leading_zeros());
        u32::try_from(top_idx).map_or(0, |below| below * 64) + top
    }

    // product += first[..used_first] · second[..used_second]; caller ensures `product[..used_first+used_second]` is zeroed.
    #[inline]
    pub(super) fn accumulate(
        product: &mut [u64; super::LIMBS + 1],
        first: &[u64; super::LIMBS],
        used_first: usize,
        second: &[u64; super::LIMBS],
        used_second: usize,
    ) {
        for (offset, &limb) in first.iter().enumerate().take(used_first) {
            if limb == 0 {
                continue;
            }
            let mut carry: u128 = 0;
            let slots = product.iter_mut().skip(offset);
            for (slot, &digit) in slots.zip(second.iter().take(used_second)) {
                let total = u128::from(limb) * u128::from(digit) + u128::from(*slot) + carry;
                *slot = total as u64;
                carry = total >> 64;
            }
            if let Some(slot) = product.get_mut(offset + used_second) {
                *slot = carry as u64;
            }
        }
    }

    // product[..words] += first[..used_first] · second[..used_second] modulo 2^(64·words).
    #[inline]
    pub(super) fn accumulate_low_bounded(
        product: &mut [u64; super::LIMBS],
        first: &[u64; super::LIMBS],
        used_first: usize,
        second: &[u64; super::LIMBS],
        used_second: usize,
        words: usize,
    ) {
        let lim_a = used_first.min(words);
        for (offset, &limb) in first.iter().enumerate().take(lim_a) {
            if limb == 0 {
                continue;
            }
            let lim_b = used_second.min(words - offset);
            let mut carry: u128 = 0;
            let slots = product.iter_mut().skip(offset);
            for (slot, &digit) in slots.zip(second.iter().take(lim_b)) {
                let total = u128::from(limb) * u128::from(digit) + u128::from(*slot) + carry;
                *slot = total as u64;
                carry = total >> 64;
            }
            if offset + lim_b < words
                && let Some(slot) = product.get_mut(offset + lim_b)
            {
                *slot = carry as u64;
            }
        }
    }

    // Two's-complement negation of `limbs[..words]` modulo 2^(64·words), in place.
    #[inline]
    pub(super) fn negate_low(limbs: &mut [u64; super::LIMBS], words: usize) {
        let mut carry = true;
        for limb in limbs.iter_mut().take(words) {
            let (sum, over) = (!*limb).overflowing_add(u64::from(carry));
            *limb = sum;
            carry = over;
        }
    }

    // Adds `first[..len_a]` and `second[..len_b]` into `out`, returning `(len, carry_out_of_LIMBS)`.
    #[inline]
    pub(super) fn add_unsigned(
        first: &[u64; super::LIMBS],
        len_a: usize,
        second: &[u64; super::LIMBS],
        len_b: usize,
    ) -> ([u64; super::LIMBS], usize, bool) {
        let limit = len_a.max(len_b);
        let mut out = [0_u64; super::LIMBS];
        let mut carry = false;
        for ((slot, &a), &b) in out.iter_mut().zip(first).zip(second).take(limit) {
            let (sum, one) = a.overflowing_add(b);
            let (sum, two) = sum.overflowing_add(u64::from(carry));
            *slot = sum;
            carry = one || two;
        }
        if carry {
            if let Some(slot) = out.get_mut(limit) {
                *slot = 1;
                return (out, limit + 1, false);
            }
            return (out, super::LIMBS, true);
        }
        (out, limit, false)
    }

    // Subtracts `small[..len_s]` from `large[..len_l]` where `large >= small`, returning `(out, len)`.
    #[inline]
    pub(super) fn sub_unsigned(
        large: &[u64; super::LIMBS],
        len_l: usize,
        small: &[u64; super::LIMBS],
        len_s: usize,
    ) -> ([u64; super::LIMBS], usize) {
        let mut out = [0_u64; super::LIMBS];
        let mut borrow = false;
        for (i, slot) in out.iter_mut().enumerate().take(len_l) {
            let a = large.get(i).copied().unwrap_or(0);
            let b = if i < len_s {
                small.get(i).copied().unwrap_or(0)
            } else {
                0
            };
            let (diff, one) = a.overflowing_sub(b);
            let (diff, two) = diff.overflowing_sub(u64::from(borrow));
            *slot = diff;
            borrow = one || two;
        }
        let len = Limbs::trim(&out, len_l);
        (out, len)
    }

    pub(super) fn shift_left_within(
        limbs: &[u64; super::LIMBS],
        used: usize,
        bits: u32,
    ) -> ([u64; super::LIMBS], usize) {
        let words = (bits / 64) as usize;
        let rest = bits % 64;
        let mut shifted = [0_u64; super::LIMBS];
        let mut below = 0_u64;
        for (out, &limb) in shifted.iter_mut().skip(words).zip(limbs.iter().take(used)) {
            *out = if rest == 0 {
                limb
            } else {
                (limb << rest) | below
            };
            below = if rest == 0 { 0 } else { limb >> (64 - rest) };
        }
        if rest != 0
            && below != 0
            && let Some(slot) = shifted.get_mut(words + used)
        {
            *slot = below;
        }
        let max_len = (words + used + usize::from(rest != 0)).min(super::LIMBS);
        let len = Limbs::trim(&shifted, max_len);
        (shifted, len)
    }

    // Shifts `limbs[..used]` right by `bits`, returning `(shifted, new_len, dropped_nonzero)`.
    pub(super) fn shift_right_unsigned(
        limbs: &[u64; super::LIMBS],
        used: usize,
        bits: u32,
    ) -> ([u64; super::LIMBS], usize, bool) {
        let words = (bits / 64) as usize;
        let rest = bits % 64;
        let mut dropped = false;
        for &limb in limbs.iter().take(words.min(used)) {
            if limb != 0 {
                dropped = true;
                break;
            }
        }
        if !dropped
            && rest != 0
            && words < used
            && let Some(&limb) = limbs.get(words)
            && (limb & ((1_u64 << rest) - 1)) != 0
        {
            dropped = true;
        }
        if words >= used {
            return ([0_u64; super::LIMBS], 0, dropped);
        }
        let out_len = used - words;
        let mut shifted = [0_u64; super::LIMBS];
        for idx in 0..out_len {
            let low = limbs.get(idx + words).copied().unwrap_or(0);
            let high = if idx + words + 1 < used {
                limbs.get(idx + words + 1).copied().unwrap_or(0)
            } else {
                0
            };
            if let Some(slot) = shifted.get_mut(idx) {
                *slot = if rest == 0 {
                    low
                } else {
                    (low >> rest) | (high << (64 - rest))
                };
            }
        }
        let len = Limbs::trim(&shifted, out_len);
        (shifted, len, dropped)
    }

    // first against second where both lie below 2^(64·used).
    #[inline]
    pub(super) fn compare_within(
        first: &[u64; super::LIMBS],
        second: &[u64; super::LIMBS],
        used: usize,
    ) -> Ordering {
        first
            .iter()
            .take(used)
            .rev()
            .zip(second.iter().take(used).rev())
            .map(|(a, b)| a.cmp(b))
            .find(|ordering| ordering.is_ne())
            .unwrap_or(Ordering::Equal)
    }

    // first −= second over the first `used` limbs, for first ≥ second < 2^(64·used).
    pub(super) fn subtract_within(
        first: &mut [u64; super::LIMBS],
        second: &[u64; super::LIMBS],
        used: usize,
    ) {
        let mut borrow = false;
        for (a, &b) in first.iter_mut().zip(second).take(used) {
            let (difference, one) = a.overflowing_sub(b);
            let (difference, two) = difference.overflowing_sub(u64::from(borrow));
            *a = difference;
            borrow = one || two;
        }
    }

    // limbs >>= bits for a magnitude below 2^(64·used), in place.
    pub(super) fn shift_right_within(limbs: &mut [u64; super::LIMBS], bits: u32, used: usize) {
        let words = (bits / 64) as usize;
        let rest = bits % 64;
        if words >= used {
            if let Some(sl) = limbs.get_mut(..used) {
                sl.fill(0);
            }
            return;
        }
        let rem = used - words;
        if rest == 0 {
            limbs.copy_within(words..used, 0);
        } else {
            let inv = 64 - rest;
            for index in 0..rem {
                let low = limbs.get(index + words).copied().unwrap_or(0);
                let high = if index + words + 1 < used {
                    limbs.get(index + words + 1).copied().unwrap_or(0)
                } else {
                    0
                };
                if let Some(limb) = limbs.get_mut(index) {
                    *limb = (low >> rest) | (high << inv);
                }
            }
        }
        if let Some(tail) = limbs.get_mut(rem..used) {
            tail.fill(0);
        }
    }

    // first −= second modulo 2^3584.
    pub(super) fn subtract(first: &mut [u64; super::LIMBS], second: &[u64; super::LIMBS]) {
        let mut borrow = false;
        for (a, &b) in first.iter_mut().zip(second) {
            let (difference, one) = a.overflowing_sub(b);
            let (difference, two) = difference.overflowing_sub(u64::from(borrow));
            *a = difference;
            borrow = one || two;
        }
    }

    // Computes `a_new = ca * a - cb * b` and `b_new = db * b - da * a` (both guaranteed >= 0)
    // in place over `used` limbs, returning the new active limb count `max(len_a, len_b)`.
    pub(super) fn lehmer_combine(
        a: &mut [u64; super::LIMBS],
        b: &mut [u64; super::LIMBS],
        used: usize,
        (ca, cb, da, db): (u64, u64, u64, u64),
    ) -> usize {
        let mut na = [0_u64; super::LIMBS];
        let mut nb = [0_u64; super::LIMBS];
        let mut carry_a = 0_i64;
        let mut carry_b = 0_i64;
        let ca_u = u128::from(ca);
        let cb_u = u128::from(cb);
        let da_u = u128::from(da);
        let db_u = u128::from(db);
        if let (Some(a_sl), Some(b_sl), Some(na_sl), Some(nb_sl)) = (
            a.get(..used),
            b.get(..used),
            na.get_mut(..used),
            nb.get_mut(..used),
        ) {
            for (((&av, &bv), da_slot), db_slot) in a_sl
                .iter()
                .zip(b_sl)
                .zip(na_sl.iter_mut())
                .zip(nb_sl.iter_mut())
            {
                let av_u = u128::from(av);
                let bv_u = u128::from(bv);
                let ta = (ca_u * av_u) as i128 - (cb_u * bv_u) as i128 + i128::from(carry_a);
                let tb = (db_u * bv_u) as i128 - (da_u * av_u) as i128 + i128::from(carry_b);
                *da_slot = ta as u64;
                *db_slot = tb as u64;
                carry_a = (ta >> 64) as i64;
                carry_b = (tb >> 64) as i64;
            }
        }
        if let (Some(dst), Some(src)) = (a.get_mut(..used), na.get(..used)) {
            dst.copy_from_slice(src);
        }
        if let (Some(dst), Some(src)) = (b.get_mut(..used), nb.get(..used)) {
            dst.copy_from_slice(src);
        }
        Limbs::trim(a, used).max(Limbs::trim(b, used))
    }

    // Lehmer's paired-step 63-bit cofactor extraction for `a >= b > 0` (`used > 2`).
    pub(super) fn lehmer_step(
        a: &[u64; super::LIMBS],
        b: &[u64; super::LIMBS],
        used: usize,
    ) -> Option<(u64, u64, u64, u64)> {
        let top_a = a.get(used - 1).copied().unwrap_or(0);
        let shift = top_a.leading_zeros();
        let extract = |limbs: &[u64; super::LIMBS]| -> u64 {
            let hi = limbs.get(used - 1).copied().unwrap_or(0);
            let lo = limbs.get(used - 2).copied().unwrap_or(0);
            let full = if shift == 0 {
                hi
            } else {
                (hi << shift) | (lo >> (64 - shift))
            };
            full >> 1
        };
        let mut u = extract(a);
        let mut v = extract(b);
        if v == 0 {
            return None;
        }
        let (mut ca, mut cb, mut da, mut db) = (1_u64, 0_u64, 0_u64, 1_u64);
        const LIMIT: u64 = 1_u64 << 61;
        loop {
            if v <= da || u < cb {
                break;
            }
            let u1 = u - cb;
            let v1 = v + db;
            let u2 = u + ca;
            let v2 = v - da;
            let q1 = if u1 >= v1 && u2 - v2 < v2 {
                1
            } else {
                let q1 = u1 / v1;
                if q1 == 0 {
                    break;
                }
                let Some(pv) = q1.checked_mul(v2) else {
                    break;
                };
                if pv > u2 || u2 - pv >= v2 {
                    break;
                }
                q1
            };
            let next_ca = ca.saturating_add(q1.saturating_mul(da));
            let next_cb = cb.saturating_add(q1.saturating_mul(db));
            if next_ca >= LIMIT || next_cb >= LIMIT {
                break;
            }
            let next_u = u - q1 * v;

            if next_u <= next_cb || v < da {
                break;
            }
            let x1 = v - da;
            let y1 = next_u + next_ca;
            let x2 = v + db;
            let y2 = next_u - next_cb;
            let r1 = if x1 >= y1 && x2 - y2 < y2 {
                1
            } else {
                let r1 = x1 / y1;
                if r1 == 0 {
                    break;
                }
                let Some(py) = r1.checked_mul(y2) else {
                    break;
                };
                if py > x2 || x2 - py >= y2 {
                    break;
                }
                r1
            };
            let next_da = da.saturating_add(r1.saturating_mul(next_ca));
            let next_db = db.saturating_add(r1.saturating_mul(next_cb));
            if next_da >= LIMIT || next_db >= LIMIT {
                break;
            }
            u = next_u;
            v -= r1 * u;
            ca = next_ca;
            cb = next_cb;
            da = next_da;
            db = next_db;
        }
        (cb != 0 && da != 0).then_some((ca, cb, da, db))
    }

    // Subtracts `b << shift` from `a` where `a >= b << shift` in place over `used` limbs.
    pub(super) fn sub_shifted_within(
        a: &mut [u64; super::LIMBS],
        b: &[u64; super::LIMBS],
        used: usize,
        b_len: usize,
        shift: u32,
    ) {
        let words = (shift / 64) as usize;
        let rest = shift % 64;
        let mut borrow = false;
        let mut below = 0_u64;
        let span = b_len.min(used.saturating_sub(words));
        if let (Some(a_sl), Some(b_sl)) = (a.get_mut(words..words + span), b.get(..span)) {
            if rest == 0 {
                for (slot, &b_limb) in a_sl.iter_mut().zip(b_sl) {
                    let (diff, one) = slot.overflowing_sub(b_limb);
                    let (diff, two) = diff.overflowing_sub(u64::from(borrow));
                    *slot = diff;
                    borrow = one || two;
                }
            } else {
                let inv = 64 - rest;
                for (slot, &b_limb) in a_sl.iter_mut().zip(b_sl) {
                    let shifted = (b_limb << rest) | below;
                    below = b_limb >> inv;
                    let (diff, one) = slot.overflowing_sub(shifted);
                    let (diff, two) = diff.overflowing_sub(u64::from(borrow));
                    *slot = diff;
                    borrow = one || two;
                }
            }
        }
        if (below != 0 || borrow)
            && let Some(tail) = a.get_mut(words + span..used)
        {
            for slot in tail {
                let (diff, one) = slot.overflowing_sub(below);
                below = 0;
                let (diff, two) = diff.overflowing_sub(u64::from(borrow));
                *slot = diff;
                borrow = one || two;
                if !borrow {
                    break;
                }
            }
        }
    }

    // Greatest common divisor of two positive magnitudes with active lengths `len_a`, `len_b`
    // and trailing zero counts `tz_a`, `tz_b`, returning `(limbs, len)`.
    pub(super) fn gcd(
        a: &[u64; super::LIMBS],
        (len_a, tz_a): (usize, u32),
        b: &[u64; super::LIMBS],
        (len_b, tz_b): (usize, u32),
    ) -> ([u64; super::LIMBS], usize) {
        let twos = tz_a.min(tz_b);
        let (mut first, len_first, _) = Limbs::shift_right_unsigned(a, len_a, tz_a);
        let (mut second, len_second, _) = Limbs::shift_right_unsigned(b, len_b, tz_b);
        let mut used = len_first.max(len_second);
        let strip_twos = |limbs: &mut [u64; super::LIMBS], used: usize| {
            let mut shift = 0_u32;
            for &limb in limbs.iter().take(used) {
                if limb != 0 {
                    shift += limb.trailing_zeros();
                    break;
                }
                shift += 64;
            }
            if shift != 0 && shift < u32::try_from(used * 64).unwrap_or(u32::MAX) {
                Limbs::shift_right_within(limbs, shift, used);
            }
        };
        while used > 2 {
            match Limbs::compare_within(&first, &second, used) {
                Ordering::Less => std::mem::swap(&mut first, &mut second),
                Ordering::Equal => return Limbs::shift_left_within(&first, used, twos),
                Ordering::Greater => {}
            }
            let len_s = Limbs::trim(&second, used);
            if len_s == 0 {
                return Limbs::shift_left_within(&first, used, twos);
            }
            if let Some(co) = Limbs::lehmer_step(&first, &second, used) {
                used = Limbs::lehmer_combine(&mut first, &mut second, used, co);
                if first[0] == 0 {
                    strip_twos(&mut first, used);
                }
                if second[0] == 0 {
                    strip_twos(&mut second, used);
                }
                used = Limbs::trim(&first, used).max(Limbs::trim(&second, used));
                continue;
            }
            let bits_first = Limbs::length_within(&first, Limbs::trim(&first, used));
            let bits_second = Limbs::length_within(&second, len_s);
            let diff = bits_first.saturating_sub(bits_second);
            if diff > 1 {
                Limbs::sub_shifted_within(&mut first, &second, used, len_s, diff - 1);
            } else {
                Limbs::subtract_within(&mut first, &second, used);
            }
            if first[0] == 0 {
                strip_twos(&mut first, used);
            }
            used = Limbs::trim(&first, used).max(Limbs::trim(&second, used));
        }

        let small =
            |limbs: &[u64; super::LIMBS]| u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
        let (mut u, mut v) = (small(&first), small(&second));
        if u == 0 {
            u = v;
        } else if v != 0 {
            u >>= u.trailing_zeros();
            v >>= v.trailing_zeros();
            loop {
                if u > v {
                    std::mem::swap(&mut u, &mut v);
                }
                v -= u;
                if v == 0 {
                    break;
                }
                v >>= v.trailing_zeros();
            }
        }
        let mut limbs = [0_u64; super::LIMBS];
        limbs[0] = u as u64;
        limbs[1] = (u >> 64) as u64;
        let len_uv = if limbs[1] != 0 { 2 } else { 1 };
        Limbs::shift_left_within(&limbs, len_uv, twos)
    }

    // Exact unsigned division of `limbs[..len]` by odd `divisor` with precomputed inverse mod 2^64.
    #[inline]
    pub(super) fn exact_div_odd_u64(
        limbs: &[u64; super::LIMBS],
        len: usize,
        divisor: u64,
        inv: u64,
    ) -> Option<([u64; super::LIMBS], usize)> {
        let d = u128::from(divisor);
        let mut out = [0_u64; super::LIMBS];
        let mut borrow = 0_u64;
        for (dst, &limb) in out.iter_mut().zip(limbs.iter()).take(len) {
            let (diff, b1) = limb.overflowing_sub(borrow);
            let q = diff.wrapping_mul(inv);
            *dst = q;
            let hi = ((u128::from(q) * d) >> 64) as u64;
            borrow = hi + u64::from(b1);
        }
        if borrow != 0 {
            return None;
        }
        let q_len = Limbs::trim(&out, len);
        Some((out, q_len))
    }
}
