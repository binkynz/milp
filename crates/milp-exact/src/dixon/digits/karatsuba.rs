//! Little-endian Karatsuba and schoolbook polynomial multiplication modulo `P^k`.

use super::modular;

/// Largest operand handled by schoolbook leaves. Each output digit then sums at most 64 products
/// of digits at most `2^61 - 2`, so `64 (2^61 - 2)^2 = 2^128 - 2^69 + 2^8` plus a carry below
/// `2^67` never overflows a `u128` accumulator.
const KARA_LEAF: usize = 64;

pub(crate) fn mul_mod_pk_le_into<P: modular::PrimeSpec>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut Vec<u64>,
) {
    let k = out.len();
    if k == 0 {
        return;
    }
    if let [1] = b {
        let copy = k.min(a.len());
        if let (Some(dst), Some(src)) = (out.get_mut(..copy), a.get(..copy)) {
            dst.copy_from_slice(src);
        }
        if let Some(tail) = out.get_mut(copy..) {
            tail.fill(0);
        }
        return;
    }
    if let [d0] = b {
        let copy = k.min(a.len());
        let d0_u = u128::from(*d0);
        let mut carry = 0_u128;
        if let (Some(dst), Some(src)) = (out.get_mut(..copy), a.get(..copy)) {
            for (slot, &av) in dst.iter_mut().zip(src) {
                let (q, rem) = super::div_rem_p::<P>(u128::from(av) * d0_u + carry);
                *slot = rem;
                carry = q;
            }
        }
        if let Some(tail) = out.get_mut(copy..) {
            for slot in tail {
                if carry == 0 {
                    *slot = 0;
                } else {
                    let (q, rem) = super::div_rem_p::<P>(carry);
                    *slot = rem;
                    carry = q;
                }
            }
        }
        return;
    }
    let a_clamped = a.get(..k.min(a.len())).unwrap_or(a);
    let b_clamped = b.get(..k.min(b.len())).unwrap_or(b);
    let (lhs, rhs) = if a_clamped.len() >= b_clamped.len() {
        (a_clamped, b_clamped)
    } else {
        (b_clamped, a_clamped)
    };
    if rhs.is_empty() {
        out.fill(0);
        return;
    }
    if rhs.len() <= KARA_LEAF || k <= KARA_LEAF {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    }
    let needed = k.saturating_mul(6).max(256);
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }
    mul_mod_pk_le_scratch::<P>(lhs, rhs, out, scratch);
}

fn mul_mod_pk_le_scratch<P: modular::PrimeSpec>(
    lhs: &[u64],
    rhs: &[u64],
    out: &mut [u64],
    scratch: &mut [u64],
) {
    let k = out.len();
    if k == 0 {
        return;
    }
    let a_len = trim_len(lhs.get(..k.min(lhs.len())).unwrap_or(lhs));
    let b_len = trim_len(rhs.get(..k.min(rhs.len())).unwrap_or(rhs));
    let a_clamped = lhs.get(..a_len).unwrap_or(&[]);
    let b_clamped = rhs.get(..b_len).unwrap_or(&[]);
    let (lhs, rhs) = if a_clamped.len() >= b_clamped.len() {
        (a_clamped, b_clamped)
    } else {
        (b_clamped, a_clamped)
    };
    if rhs.is_empty() {
        out.fill(0);
        return;
    }
    if rhs.len() <= KARA_LEAF || k <= KARA_LEAF {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    }
    // Short product split of Thom Mulders (2000), "On short multiplications and divisions",
    // AAECC 10(2):141-150. Requiring `k > 2 * KARA_LEAF` (128) keeps the low product above the
    // leaf threshold and the extra `p0_buf` copy worthwhile; `rhs.len() > mulders_h` ensures the
    // high slices are non-empty and `2 * mulders_h > k` skips the `a1 * b1` cross term.
    let mulders_h = (k * 3) / 5;
    let h = if k > KARA_LEAF * 2 && rhs.len() > mulders_h {
        mulders_h
    } else {
        k / 2
    };
    let hi_len = k - h;
    let a_mid = h.min(lhs.len());
    let b_mid = h.min(rhs.len());
    let (a0, a1) = lhs.split_at(a_mid);
    let (b0, b1) = rhs.split_at(b_mid);
    let p0_len = a0.len() + b0.len();
    if p0_len <= k {
        let Some((hi, rest)) = scratch.split_at_mut_checked(hi_len) else {
            schoolbook_base_p_le::<P>(lhs, rhs, out);
            return;
        };
        if let Some(p0_out) = out.get_mut(..p0_len) {
            mul_base_p_full_scratch::<P>(a0, b0, p0_out, rest);
        }
        if let Some(tail) = out.get_mut(p0_len..) {
            tail.fill(0);
        }
        if !b1.is_empty() {
            mul_mod_pk_le_scratch::<P>(a0, b1, hi, rest);
            add_base_p_at::<P>(out, h, hi);
        }
        if !a1.is_empty() {
            mul_mod_pk_le_scratch::<P>(a1, b0, hi, rest);
            add_base_p_at::<P>(out, h, hi);
        }
        if k & 1 == 1
            && let (Some(&a_top), Some(&b_top), Some(last)) =
                (a1.first(), b1.first(), out.last_mut())
        {
            let prod = u128::from(a_top) * u128::from(b_top);
            let (_, term) = super::div_rem_p::<P>(prod);
            let mut sum = *last + term;
            if sum >= P::PRIME {
                sum -= P::PRIME;
            }
            *last = sum;
        }
    } else {
        // Mulders 3/5 split: `a0 * b0` overflows `k`, so compute it in `scratch` and end its
        // borrow before carving `hi` so peak scratch stays within `k * 6`.
        let Some((p0_buf, rest)) = scratch.split_at_mut_checked(p0_len) else {
            schoolbook_base_p_le::<P>(lhs, rhs, out);
            return;
        };
        mul_base_p_full_scratch::<P>(a0, b0, p0_buf, rest);
        if let Some(src) = p0_buf.get(..k) {
            out.copy_from_slice(src);
        }
        let Some((hi, rest)) = scratch.split_at_mut_checked(hi_len) else {
            schoolbook_base_p_le::<P>(lhs, rhs, out);
            return;
        };
        if !b1.is_empty() {
            mul_mod_pk_le_scratch::<P>(a0, b1, hi, rest);
            add_base_p_at::<P>(out, h, hi);
        }
        if !a1.is_empty() {
            mul_mod_pk_le_scratch::<P>(a1, b0, hi, rest);
            add_base_p_at::<P>(out, h, hi);
        }
    }
}

/// Folds accumulated base-`P` sums (each `< 2^128 - 2^68 + 64`) into canonical digits in
/// `[0, P)` with incoming `carry_in <= 2^67 + 4096`, returning the outgoing carry.
///
/// Exploiting `2^61 = P + c` breaks the serial `u128` dependency across digits: the first fold
/// reduces `sum` into `t = lo1 + c * hi1 + prev_hi1 < 2^73`, and the second reduces `t` into
/// `v = lo2 + c * hi2 + prev_hi2 + carry < 2 * P`, leaving only a single-bit `u64` carry chain.
#[inline]
fn carry_fold<P: modular::PrimeSpec>(acc: &[u128], out: &mut [u64], carry_in: u128) -> u128 {
    const {
        assert!(P::COMPLEMENT <= 31);
    }
    let mut prev_hi1 = carry_in;
    let mut prev_hi2 = 0_u64;
    let mut carry = 0_u64;
    for (slot, &sum) in out.iter_mut().zip(acc) {
        let hi1 = sum >> modular::PRIME_BITS;
        let lo1 = sum & modular::MASK61;
        let t = lo1 + P::COMPLEMENT * hi1 + prev_hi1;
        prev_hi1 = hi1;
        let hi2 = (t >> modular::PRIME_BITS) as u64;
        let lo2 = (t & modular::MASK61) as u64;
        let v = lo2 + (P::COMPLEMENT as u64) * hi2 + prev_hi2 + carry;
        prev_hi2 = hi2;
        let extra = u64::from(v >= P::PRIME);
        *slot = v.wrapping_sub(extra * P::PRIME);
        carry = extra;
    }
    prev_hi1 + u128::from(prev_hi2) + u128::from(carry)
}

fn schoolbook_small_le<P: modular::PrimeSpec, const CAP: usize>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
) {
    let mut acc = [0_u128; CAP];
    let out_len = out.len();
    let b_len = b.len();
    let a_lim = a.len().min(out_len);
    for (ai, &av) in a.iter().take(a_lim).enumerate() {
        if av == 0 {
            continue;
        }
        let a_u = u128::from(av);
        let limit = (out_len - ai).min(b_len);
        if let (Some(dst), Some(bs)) = (acc.get_mut(ai..ai + limit), b.get(..limit)) {
            for (d, &bv) in dst.iter_mut().zip(bs) {
                *d += a_u * u128::from(bv);
            }
        }
    }
    let _ = carry_fold::<P>(&acc, out, 0);
}

fn schoolbook_base_p_le<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
    if b.len() <= KARA_LEAF {
        let out_len = out.len();
        if out_len <= 64 {
            schoolbook_small_le::<P, 64>(a, b, out);
            return;
        }
        if out_len <= 128 {
            schoolbook_small_le::<P, 128>(a, b, out);
            return;
        }
        const BLOCK: usize = 128;
        let mut acc = [0_u128; BLOCK + KARA_LEAF];
        let mut carry = 0_u128;
        let b_len = b.len();
        let mut off = 0_usize;
        while off < out_len {
            let chunk_len = (out_len - off).min(BLOCK);
            if let Some(a_chunk) = a.get(off..(off + chunk_len).min(a.len())) {
                for (ai, &av) in a_chunk.iter().enumerate() {
                    if av == 0 {
                        continue;
                    }
                    let a_u = u128::from(av);
                    let limit = (out_len - off - ai).min(b_len);
                    if let (Some(dst), Some(bs)) = (acc.get_mut(ai..ai + limit), b.get(..limit)) {
                        for (d, &bv) in dst.iter_mut().zip(bs) {
                            *d += a_u * u128::from(bv);
                        }
                    }
                }
            }
            if let Some(dst_out) = out.get_mut(off..off + chunk_len) {
                carry = carry_fold::<P>(&acc, dst_out, carry);
            }
            off += chunk_len;
            if off < out_len {
                acc.copy_within(chunk_len..chunk_len + b_len, 0);
                if let Some(rest) = acc.get_mut(b_len..chunk_len + b_len) {
                    rest.fill(0);
                }
            }
        }
        return;
    }
    let mut carry = 0_u128;
    for (t, slot) in out.iter_mut().enumerate() {
        let j_lo = (t + 1).saturating_sub(a.len());
        let j_hi = (t + 1).min(b.len());
        if j_lo >= j_hi {
            let (q, rem) = super::div_rem_p::<P>(carry);
            *slot = rem;
            carry = q;
            continue;
        }
        let i_lo = (t + 1) - j_hi;
        let i_hi = (t + 1) - j_lo;
        let mut acc = carry;
        let mut next_carry = 0_u128;
        if let (Some(a_sl), Some(b_sl)) = (a.get(i_lo..i_hi), b.get(j_lo..j_hi)) {
            for (a_chunk, b_chunk) in a_sl.rchunks(64).zip(b_sl.chunks(64)) {
                let mut block = 0_u128;
                for (&av, &bv) in a_chunk.iter().rev().zip(b_chunk) {
                    block += u128::from(av) * u128::from(bv);
                }
                let (q, r) = super::div_rem_p::<P>(block);
                next_carry += q;
                acc += u128::from(r);
            }
        }
        let (q, rem) = super::div_rem_p::<P>(acc);
        *slot = rem;
        carry = next_carry + q;
    }
}

fn trim_len(xs: &[u64]) -> usize {
    xs.iter().rposition(|&d| d != 0).map_or(0, |i| i + 1)
}

pub(crate) fn mul_base_p_full_scratch<P: modular::PrimeSpec>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut [u64],
) {
    let a_len = trim_len(a);
    let b_len = trim_len(b);
    let a = a.get(..a_len).unwrap_or(&[]);
    let b = b.get(..b_len).unwrap_or(&[]);
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        out.fill(0);
        return;
    }
    let prod_len = a.len() + b.len();
    if b.len() <= KARA_LEAF {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        if let Some(tail) = out.get_mut(prod_len..) {
            tail.fill(0);
        }
        return;
    }
    let h = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(h);
    if b.len() <= h {
        let p0_len = a0.len() + b.len();
        if let Some(dst) = out.get_mut(..p0_len) {
            mul_base_p_full_scratch::<P>(a0, b, dst, scratch);
        }
        if let Some(tail) = out.get_mut(p0_len..) {
            tail.fill(0);
        }
        let p1_len = a1.len() + b.len();
        let Some((p1, rest)) = scratch.split_at_mut_checked(p1_len) else {
            if let Some(dst) = out.get_mut(..prod_len) {
                schoolbook_base_p_le::<P>(a, b, dst);
            }
            return;
        };
        mul_base_p_full_scratch::<P>(a1, b, p1, rest);
        add_base_p_at::<P>(out, h, p1);
        return;
    }
    let (b0, b1) = b.split_at(h);
    let z0_len = 2 * h;
    if let Some(dst0) = out.get_mut(..z0_len) {
        mul_base_p_full_scratch::<P>(a0, b0, dst0, scratch);
    }
    let z2_len = a1.len() + b1.len();
    if let Some(dst2) = out.get_mut(z0_len..z0_len + z2_len) {
        mul_base_p_full_scratch::<P>(a1, b1, dst2, scratch);
    }
    if let Some(tail) = out.get_mut(z0_len + z2_len..) {
        tail.fill(0);
    }

    let sa_cap = a0.len().max(a1.len()) + 1;
    let sb_cap = b0.len().max(b1.len()) + 1;
    let Some((sum_a_buf, rest1)) = scratch.split_at_mut_checked(sa_cap) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    let sa_len = add_base_p_buf::<P>(a0, a1, sum_a_buf);
    let Some((sum_b_buf, rest2)) = rest1.split_at_mut_checked(sb_cap) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    let sb_len = add_base_p_buf::<P>(b0, b1, sum_b_buf);
    let Some((z1_buf, rest3)) = rest2.split_at_mut_checked(sa_len + sb_len) else {
        if let Some(dst) = out.get_mut(..prod_len) {
            schoolbook_base_p_le::<P>(a, b, dst);
        }
        return;
    };
    mul_base_p_full_scratch::<P>(
        sum_a_buf.get(..sa_len).unwrap_or(&[]),
        sum_b_buf.get(..sb_len).unwrap_or(&[]),
        z1_buf,
        rest3,
    );
    if let Some(z0) = out.get(..z0_len) {
        sub_base_p_in_place::<P>(z1_buf, z0);
    }
    if let Some(z2) = out.get(z0_len..z0_len + z2_len) {
        sub_base_p_in_place::<P>(z1_buf, z2);
    }
    add_base_p_at::<P>(out, h, z1_buf);
}

fn add_base_p_buf<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) -> usize {
    let common = a.len().min(b.len());
    let mut carry = 0_u64;
    let mut written = 0_usize;
    if let (Some(a_lo), Some(b_lo), Some(out_lo)) =
        (a.get(..common), b.get(..common), out.get_mut(..common))
    {
        for ((&av, &bv), slot) in a_lo.iter().zip(b_lo).zip(out_lo.iter_mut()) {
            let mut sum = av + bv + carry;
            if sum >= P::PRIME {
                sum -= P::PRIME;
                carry = 1;
            } else {
                carry = 0;
            }
            *slot = sum;
        }
        written = common;
    }
    let tail = if a.len() >= b.len() {
        a.get(common..).unwrap_or(&[])
    } else {
        b.get(common..).unwrap_or(&[])
    };
    if let Some(out_hi) = out.get_mut(written..) {
        for (&tv, slot) in tail.iter().zip(out_hi.iter_mut()) {
            let mut sum = tv + carry;
            if sum >= P::PRIME {
                sum -= P::PRIME;
                carry = 1;
            } else {
                carry = 0;
            }
            *slot = sum;
            written += 1;
        }
    }
    if carry != 0
        && let Some(slot) = out.get_mut(written)
    {
        *slot = carry;
        written += 1;
    }
    trim_len(out.get(..written).unwrap_or(&[]))
}

fn add_base_p_at<P: modular::PrimeSpec>(acc: &mut [u64], offset: usize, term: &[u64]) {
    let term_len = trim_len(term);
    let Some(dst) = acc.get_mut(offset..) else {
        return;
    };
    let Some(src) = term.get(..term_len) else {
        return;
    };
    let mut carry = 0_u64;
    let split = src.len().min(dst.len());
    if let Some(dst_lo) = dst.get_mut(..split) {
        for (slot, &tv) in dst_lo.iter_mut().zip(src) {
            let mut sum = *slot + tv + carry;
            if sum >= P::PRIME {
                sum -= P::PRIME;
                carry = 1;
            } else {
                carry = 0;
            }
            *slot = sum;
        }
    }
    if carry != 0
        && let Some(dst_hi) = dst.get_mut(split..)
    {
        for slot in dst_hi {
            let mut sum = *slot + carry;
            if sum >= P::PRIME {
                sum -= P::PRIME;
                carry = 1;
            } else {
                carry = 0;
            }
            *slot = sum;
            if carry == 0 {
                break;
            }
        }
    }
}

fn sub_base_p_in_place<P: modular::PrimeSpec>(acc: &mut [u64], rhs: &[u64]) {
    let rhs_len = trim_len(rhs);
    let Some(src) = rhs.get(..rhs_len) else {
        return;
    };
    let mut borrow = 0_u64;
    let split = src.len().min(acc.len());
    if let Some(acc_lo) = acc.get_mut(..split) {
        for (slot, &rv) in acc_lo.iter_mut().zip(src) {
            let sub = rv + borrow;
            if *slot >= sub {
                *slot -= sub;
                borrow = 0;
            } else {
                *slot = *slot + P::PRIME - sub;
                borrow = 1;
            }
        }
    }
    if borrow != 0
        && let Some(acc_hi) = acc.get_mut(split..)
    {
        for slot in acc_hi {
            if *slot >= borrow {
                *slot -= borrow;
                break;
            }
            *slot = *slot + P::PRIME - borrow;
        }
    }
}
