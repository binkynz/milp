//! Little-endian Karatsuba and schoolbook polynomial multiplication modulo `P^k`.

use super::modular;

const KARA_LEAF: usize = 32;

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
    if rhs.len() <= KARA_LEAF || k < 2 * KARA_LEAF {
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
    let a_clamped = lhs.get(..k.min(lhs.len())).unwrap_or(lhs);
    let b_clamped = rhs.get(..k.min(rhs.len())).unwrap_or(rhs);
    let (lhs, rhs) = if a_clamped.len() >= b_clamped.len() {
        (a_clamped, b_clamped)
    } else {
        (b_clamped, a_clamped)
    };
    if rhs.is_empty() {
        out.fill(0);
        return;
    }
    if rhs.len() <= KARA_LEAF || k < 2 * KARA_LEAF {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    }
    let h = k / 2;
    let hi_len = k - h;
    let Some((hi, rest)) = scratch.split_at_mut_checked(hi_len) else {
        schoolbook_base_p_le::<P>(lhs, rhs, out);
        return;
    };
    let a_mid = h.min(lhs.len());
    let b_mid = h.min(rhs.len());
    let (a0, a1) = lhs.split_at(a_mid);
    let (b0, b1) = rhs.split_at(b_mid);
    let p0_len = a0.len() + b0.len();
    if let Some(p0_out) = out.get_mut(..p0_len) {
        mul_base_p_full_scratch::<P>(a0, b0, p0_out, rest);
    }
    if let Some(tail) = out.get_mut(p0_len..) {
        tail.fill(0);
    }
    if !b1.is_empty() {
        hi.fill(0);
        mul_mod_pk_le_scratch::<P>(a0, b1, hi, rest);
        add_base_p_at::<P>(out, h, hi);
    }
    if !a1.is_empty() {
        hi.fill(0);
        mul_mod_pk_le_scratch::<P>(a1, b0, hi, rest);
        add_base_p_at::<P>(out, h, hi);
    }
    if k & 1 == 1
        && let (Some(&a_top), Some(&b_top), Some(last)) = (a1.first(), b1.first(), out.last_mut())
    {
        let prod = u128::from(a_top) * u128::from(b_top);
        let (_, term) = super::div_rem_p::<P>(prod);
        let mut sum = *last + term;
        if sum >= P::PRIME {
            sum -= P::PRIME;
        }
        *last = sum;
    }
}

fn schoolbook_base_p_le<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
    if out.len() <= 128 && b.len() <= KARA_LEAF {
        let mut acc = [0_u128; 128];
        let out_len = out.len();
        for (i, &av) in a.iter().take(out_len).enumerate() {
            if av == 0 {
                continue;
            }
            let a_u = u128::from(av);
            let limit = (out_len - i).min(b.len());
            if let (Some(dst), Some(bs)) = (acc.get_mut(i..i + limit), b.get(..limit)) {
                for (d, &bv) in dst.iter_mut().zip(bs) {
                    *d += a_u * u128::from(bv);
                }
            }
        }
        let mut carry = 0_u128;
        for (slot, &sum) in out.iter_mut().zip(&acc) {
            let (q, rem) = super::div_rem_p::<P>(sum + carry);
            *slot = rem;
            carry = q;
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
        if let (Some(a_sl), Some(b_sl)) = (a.get(i_lo..i_hi), b.get(j_lo..j_hi)) {
            for (&av, &bv) in a_sl.iter().rev().zip(b_sl) {
                acc += u128::from(av) * u128::from(bv);
            }
        }
        let (q, rem) = super::div_rem_p::<P>(acc);
        *slot = rem;
        carry = q;
    }
}

fn trim_len(xs: &[u64]) -> usize {
    xs.iter().rposition(|&d| d != 0).map_or(0, |i| i + 1)
}

pub(super) fn mul_base_p_full_scratch<P: modular::PrimeSpec>(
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
    let max_len = a.len().max(b.len());
    let mut carry = 0_u64;
    let mut written = 0_usize;
    for i in 0..max_len {
        let av = a.get(i).copied().unwrap_or(0);
        let bv = b.get(i).copied().unwrap_or(0);
        let mut sum = av + bv + carry;
        if sum >= P::PRIME {
            sum -= P::PRIME;
            carry = 1;
        } else {
            carry = 0;
        }
        if let Some(slot) = out.get_mut(i) {
            *slot = sum;
            written = i + 1;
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
    let mut carry = 0_u64;
    let Some(dst) = acc.get_mut(offset..) else {
        return;
    };
    for (idx, slot) in dst.iter_mut().enumerate() {
        let tv = if idx < term_len {
            term.get(idx).copied().unwrap_or(0)
        } else {
            if carry == 0 {
                break;
            }
            0
        };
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

fn sub_base_p_in_place<P: modular::PrimeSpec>(acc: &mut [u64], rhs: &[u64]) {
    let rhs_len = trim_len(rhs);
    let mut borrow = 0_u64;
    for (idx, slot) in acc.iter_mut().enumerate() {
        let rv = if idx < rhs_len {
            rhs.get(idx).copied().unwrap_or(0)
        } else {
            if borrow == 0 {
                break;
            }
            0
        };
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
