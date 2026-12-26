//! Division-free base-`P` to binary conversion in radix `2^61` with lazily carried slots and
//! radix-`2^61` Karatsuba divide-and-conquer for longer Mersenne digit runs.
//!
//! With `P = 2^61 - c`, one Horner step `v * P + d` maps slot `i` to `s[i - 1] - c * s[i]` (slot
//! `-1` holds `d`), so each step costs one subtract-and-scale per slot and no word products or
//! divisions. Slots are carried back into `[0, 2^61)` every few steps. Runs above `DC_LEAF`
//! split recursively at `n / 2` and combine via cached `(2^61 - 1)^mid` powers.

use num_traits::Zero as _;

use super::modular;
use crate::integer::MERSENNE_61;

/// Largest digit run converted here; longer runs are split by the binary-splitting caller.
pub(super) const LEAF: usize = 512;

/// Smallest Mersenne run split by radix-`2^61` Karatsuba divide-and-conquer.
const DC_LEAF: usize = 160;
/// Exact `u128` overflow limit for radix-`2^61` schoolbook column sums (`64*(2^61-1)^2 < 2^128`).
const R61_KARA_LEAF: usize = 64;
const _: () = assert!(R61_KARA_LEAF <= 64);

const SLOT_MASK: i128 = modular::MASK61 as i128;
const STACK_SLOTS: usize = LEAF + 64;
const DC_LEAF_SLOTS: usize = DC_LEAF + 64;

/// Reusable scratch buffers and cached powers of `2^61 - 1` in radix `2^61` for repeated
/// division-free Mersenne digit evaluations within a single reconstruction pass.
#[derive(Default)]
pub(crate) struct EvalCache {
    powers: Vec<(usize, Vec<u64>)>,
    scratch: Vec<u64>,
    out: Vec<u64>,
}

impl EvalCache {
    fn eval_dc(&mut self, digits: &[u64]) -> Option<usize> {
        let n = digits.len();
        let need_scratch = n.saturating_mul(10).max(512);
        if self.scratch.len() < need_scratch {
            self.scratch.resize(need_scratch, 0);
        }
        let need_out = n.saturating_add(16);
        if self.out.len() < need_out {
            self.out.resize(need_out, 0);
        }
        ensure_dc_powers(n, &mut self.powers, &mut self.scratch)?;
        let EvalCache {
            powers,
            scratch,
            out,
        } = self;
        eval_dc_r61(digits, powers, out, scratch)
    }
}

/// Returns `sum_i digits[i] * P^i` for little-endian base-`P` digits, reusing `cache` to split
/// longer Mersenne runs via radix-`2^61` Karatsuba divide-and-conquer.
pub(super) fn eval_cached<P: modular::PrimeSpec>(
    digits: &[u64],
    cache: &mut EvalCache,
) -> num_bigint::BigInt {
    const {
        assert!(P::COMPLEMENT < (1_u128 << 60));
    }
    let Some(last_nz) = digits.iter().rposition(|&d| d != 0) else {
        return num_bigint::BigInt::zero();
    };
    let trimmed = digits.get(..=last_nz).unwrap_or(digits);
    debug_assert!(trimmed.len() <= LEAF);
    if P::COMPLEMENT != 1 || trimmed.len() <= DC_LEAF {
        return eval::<P>(trimmed);
    }
    let Some(used) = cache.eval_dc(trimmed) else {
        return eval::<P>(trimmed);
    };
    pack_words_u64(cache.out.get(..used).unwrap_or(&[]))
}

/// Steps between carries. A step maps slot bounds `M` to `(c + 1) M + 2^64` with
/// `c + 1 <= 2^b`, `b = bit_len(c)`, and carried slots start below `2^61`, so after `60 / b`
/// steps every slot stays below `2^126`.
const fn carry_interval(complement: u128) -> usize {
    let bits = (u128::BITS - complement.leading_zeros()) as usize;
    60 / if bits == 0 { 1 } else { bits }
}

/// Returns `sum_i digits[i] * P^i` for little-endian base-`P` digits.
pub(super) fn eval<P: modular::PrimeSpec>(digits: &[u64]) -> num_bigint::BigInt {
    const {
        assert!(P::COMPLEMENT < (1_u128 << 60));
    }
    let Some(last_nz) = digits.iter().rposition(|&d| d != 0) else {
        return num_bigint::BigInt::zero();
    };
    let trimmed = digits.get(..=last_nz).unwrap_or(digits);
    debug_assert!(trimmed.len() <= LEAF);
    let mut buf = [0_i128; STACK_SLOTS];
    let used = if P::COMPLEMENT == 1 {
        eval_mersenne(trimmed, &mut buf)
    } else {
        eval_general::<P>(trimmed, &mut buf)
    };
    pack_words(buf.get(..used).unwrap_or(&[]))
}

/// Evaluates `sum_i digits[i] * (2^61 - 1)^i` in a caller-supplied radix-`2^61` buffer with zero
/// multiplies and lazy carries every 60 steps.
fn eval_mersenne<const N: usize>(digits: &[u64], buf: &mut [i128; N]) -> usize {
    const CARRY_INTERVAL: usize = 60;
    let mut used = 0_usize;
    let mut since_carry = 0_usize;
    for &digit in digits.iter().rev() {
        let mut prev = i128::from(digit);
        for slot in buf.iter_mut().take(used) {
            let old = *slot;
            *slot = prev - old;
            prev = old;
        }
        if let Some(slot) = buf.get_mut(used) {
            *slot = prev;
            used += 1;
        }
        since_carry += 1;
        if since_carry == CARRY_INTERVAL {
            used = carry_slice(buf, used);
            since_carry = 0;
        }
    }
    carry_slice(buf, used)
}

fn eval_dc_r61(
    digits: &[u64],
    powers: &[(usize, Vec<u64>)],
    out: &mut [u64],
    scratch: &mut [u64],
) -> Option<usize> {
    let n = digits.len();
    if n <= DC_LEAF {
        let mut buf = [0_i128; DC_LEAF_SLOTS];
        let used = eval_mersenne(digits, &mut buf);
        for (dst, &src) in out.iter_mut().zip(buf.iter().take(used)) {
            *dst = src as u64;
        }
        return Some(used);
    }
    let mid = n / 2;
    let (lo_d, hi_d) = digits.split_at_checked(mid)?;
    let (_, pm) = powers.iter().find(|(exp, _)| *exp == mid)?;
    let (hi_buf, rest) = scratch.split_at_mut_checked(n + 16)?;
    let lo_len = eval_dc_r61(lo_d, powers, out, rest)?;
    let hi_len = eval_dc_r61(hi_d, powers, hi_buf, rest)?;
    if hi_len == 0 {
        return Some(lo_len);
    }
    let prod_len = hi_len + pm.len();
    let (prod, rest2) = rest.split_at_mut_checked(prod_len)?;
    mul_r61_full(hi_buf.get(..hi_len)?, pm, prod, rest2)?;
    let out_len = prod_len.max(lo_len);
    out.get_mut(lo_len..=out_len)?.fill(0);
    let dst = out.get_mut(..=out_len)?;
    add_r61_at(dst, 0, prod);
    Some(trim_len(dst))
}

fn ensure_dc_powers(
    n: usize,
    powers: &mut Vec<(usize, Vec<u64>)>,
    scratch: &mut Vec<u64>,
) -> Option<()> {
    if n <= DC_LEAF {
        return Some(());
    }
    let mid = n / 2;
    if !powers.iter().any(|(exp, _)| *exp == mid) {
        let pm = pow_mersenne_r61(mid, scratch)?;
        powers.push((mid, pm));
    }
    ensure_dc_powers(mid, powers, scratch)?;
    ensure_dc_powers(n - mid, powers, scratch)
}

fn pow_mersenne_r61(mut exp: usize, scratch: &mut Vec<u64>) -> Option<Vec<u64>> {
    let need = exp.saturating_mul(8).max(512);
    if scratch.len() < need {
        scratch.resize(need, 0);
    }
    let mut buf = vec![0_u64; exp.saturating_add(4)];
    let mut acc = vec![1_u64];
    let mut base = vec![MERSENNE_61];
    while exp > 0 {
        if exp & 1 == 1 {
            let prod_len = acc.len() + base.len();
            if buf.len() < prod_len {
                buf.resize(prod_len, 0);
            }
            let dst = buf.get_mut(..prod_len)?;
            mul_r61_full(&acc, &base, dst, scratch)?;
            let used = trim_len(dst);
            acc.clear();
            acc.extend_from_slice(dst.get(..used)?);
        }
        exp >>= 1;
        if exp > 0 {
            let prod_len = base.len() * 2;
            if buf.len() < prod_len {
                buf.resize(prod_len, 0);
            }
            let dst = buf.get_mut(..prod_len)?;
            mul_r61_full(&base, &base, dst, scratch)?;
            let used = trim_len(dst);
            base.clear();
            base.extend_from_slice(dst.get(..used)?);
        }
    }
    Some(acc)
}

#[inline]
fn trim_len(xs: &[u64]) -> usize {
    xs.iter().rposition(|&d| d != 0).map_or(0, |i| i + 1)
}

fn add_r61_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> usize {
    let common = a.len().min(b.len());
    let mut carry = 0_u64;
    let mut written = 0_usize;
    if let (Some(a_lo), Some(b_lo), Some(out_lo)) =
        (a.get(..common), b.get(..common), out.get_mut(..common))
    {
        for ((&av, &bv), slot) in a_lo.iter().zip(b_lo).zip(out_lo.iter_mut()) {
            let sum = av + bv + carry;
            *slot = sum & MERSENNE_61;
            carry = sum >> modular::PRIME_BITS;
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
            let sum = tv + carry;
            *slot = sum & MERSENNE_61;
            carry = sum >> modular::PRIME_BITS;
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

fn add_r61_at(acc: &mut [u64], offset: usize, term: &[u64]) {
    let tlen = trim_len(term);
    let Some(dst) = acc.get_mut(offset..) else {
        return;
    };
    let Some(src) = term.get(..tlen) else {
        return;
    };
    let mut carry = 0_u64;
    let split = src.len().min(dst.len());
    if let Some(dst_lo) = dst.get_mut(..split) {
        for (slot, &tv) in dst_lo.iter_mut().zip(src) {
            let sum = *slot + tv + carry;
            *slot = sum & MERSENNE_61;
            carry = sum >> modular::PRIME_BITS;
        }
    }
    if carry != 0
        && let Some(dst_hi) = dst.get_mut(split..)
    {
        for slot in dst_hi {
            let sum = *slot + carry;
            *slot = sum & MERSENNE_61;
            carry = sum >> modular::PRIME_BITS;
            if carry == 0 {
                break;
            }
        }
    }
}

fn sub_r61_in_place(acc: &mut [u64], rhs: &[u64]) {
    let rlen = trim_len(rhs);
    let Some(src) = rhs.get(..rlen) else {
        return;
    };
    let mut borrow = 0_u64;
    let split = src.len().min(acc.len());
    if let Some(acc_lo) = acc.get_mut(..split) {
        for (slot, &rv) in acc_lo.iter_mut().zip(src) {
            let diff = slot.wrapping_sub(rv).wrapping_sub(borrow);
            *slot = diff & MERSENNE_61;
            borrow = diff >> 63;
        }
    }
    if borrow != 0
        && let Some(acc_hi) = acc.get_mut(split..)
    {
        for slot in acc_hi {
            let diff = slot.wrapping_sub(borrow);
            *slot = diff & MERSENNE_61;
            borrow = diff >> 63;
            if borrow == 0 {
                break;
            }
        }
    }
}

fn schoolbook_r61_small<const CAP: usize>(a: &[u64], b: &[u64], out: &mut [u64]) {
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
    let mut carry = 0_u128;
    for (slot, &sum) in out.iter_mut().zip(&acc) {
        let val = sum + carry;
        *slot = (val & modular::MASK61) as u64;
        carry = val >> modular::PRIME_BITS;
    }
}

fn schoolbook_r61(a: &[u64], b: &[u64], out: &mut [u64]) {
    let out_len = out.len();
    if out_len <= 64 {
        schoolbook_r61_small::<64>(a, b, out);
        return;
    }
    if out_len <= 128 {
        schoolbook_r61_small::<128>(a, b, out);
        return;
    }
    const BLOCK: usize = 128;
    let mut acc = [0_u128; BLOCK + R61_KARA_LEAF];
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
            for (slot, &sum) in dst_out.iter_mut().zip(&acc) {
                let val = sum + carry;
                *slot = (val & modular::MASK61) as u64;
                carry = val >> modular::PRIME_BITS;
            }
        }
        off += chunk_len;
        if off < out_len {
            acc.copy_within(chunk_len..chunk_len + b_len, 0);
            if let Some(rest) = acc.get_mut(b_len..chunk_len + b_len) {
                rest.fill(0);
            }
        }
    }
}

fn mul_r61_full(a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> Option<()> {
    let a = a.get(..trim_len(a)).unwrap_or(&[]);
    let b = b.get(..trim_len(b)).unwrap_or(&[]);
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        out.fill(0);
        return Some(());
    }
    let prod_len = a.len() + b.len();
    if b.len() <= R61_KARA_LEAF {
        schoolbook_r61(a, b, out.get_mut(..prod_len)?);
        out.get_mut(prod_len..)?.fill(0);
        return Some(());
    }
    let h = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(h);
    if b.len() <= h {
        let p0_len = a0.len() + b.len();
        mul_r61_full(a0, b, out.get_mut(..p0_len)?, scratch)?;
        out.get_mut(p0_len..)?.fill(0);
        let (p1, rest) = scratch.split_at_mut_checked(a1.len() + b.len())?;
        mul_r61_full(a1, b, p1, rest)?;
        add_r61_at(out, h, p1);
        return Some(());
    }
    let (b0, b1) = b.split_at(h);
    let z0_len = 2 * h;
    mul_r61_full(a0, b0, out.get_mut(..z0_len)?, scratch)?;
    let z2_len = a1.len() + b1.len();
    mul_r61_full(a1, b1, out.get_mut(z0_len..z0_len + z2_len)?, scratch)?;
    out.get_mut(z0_len + z2_len..)?.fill(0);
    let (sum_a, rest1) = scratch.split_at_mut_checked(a0.len().max(a1.len()) + 1)?;
    let sa_len = add_r61_buf(a0, a1, sum_a);
    let (sum_b, rest2) = rest1.split_at_mut_checked(b0.len().max(b1.len()) + 1)?;
    let sb_len = add_r61_buf(b0, b1, sum_b);
    let (z1, rest3) = rest2.split_at_mut_checked(sa_len + sb_len)?;
    mul_r61_full(sum_a.get(..sa_len)?, sum_b.get(..sb_len)?, z1, rest3)?;
    sub_r61_in_place(z1, out.get(..z0_len)?);
    sub_r61_in_place(z1, out.get(z0_len..z0_len + z2_len)?);
    add_r61_at(out, h, z1);
    Some(())
}

fn eval_general<P: modular::PrimeSpec>(digits: &[u64], buf: &mut [i128; STACK_SLOTS]) -> usize {
    let c = P::COMPLEMENT as i128;
    let interval = carry_interval(P::COMPLEMENT);
    let mut used = 0_usize;
    let mut since_carry = 0_usize;
    for &digit in digits.iter().rev() {
        let mut prev = i128::from(digit);
        for slot in buf.iter_mut().take(used) {
            let old = *slot;
            *slot = prev - c * old;
            prev = old;
        }
        if let Some(slot) = buf.get_mut(used) {
            *slot = prev;
            used += 1;
        }
        since_carry += 1;
        if since_carry == interval {
            used = carry_slice(buf, used);
            since_carry = 0;
        }
    }
    carry_slice(buf, used)
}

// Every partial Horner value of non-negative digits is non-negative, so the final carry is too.
fn carry_slice(slots: &mut [i128], mut used: usize) -> usize {
    let mut carry = 0_i128;
    for slot in slots.iter_mut().take(used) {
        let val = *slot + carry;
        *slot = val & SLOT_MASK;
        carry = val >> modular::PRIME_BITS;
    }
    while carry > 0 {
        if let Some(slot) = slots.get_mut(used) {
            *slot = carry & SLOT_MASK;
            used += 1;
            carry >>= modular::PRIME_BITS;
        } else {
            break;
        }
    }
    used
}

fn pack_words(slots: &[i128]) -> num_bigint::BigInt {
    let mut words = Vec::with_capacity(slots.len() * 2 + 1);
    let mut acc = 0_u128;
    let mut bits = 0_u32;
    for &slot in slots {
        acc |= (slot as u128) << bits;
        bits += modular::PRIME_BITS;
        while bits >= u32::BITS {
            words.push(acc as u32);
            acc >>= u32::BITS;
            bits -= u32::BITS;
        }
    }
    if acc != 0 {
        words.push(acc as u32);
    }
    num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, num_bigint::BigUint::new(words))
}

fn pack_words_u64(slots: &[u64]) -> num_bigint::BigInt {
    let mut words = Vec::with_capacity(slots.len() * 2 + 1);
    let mut acc = 0_u128;
    let mut bits = 0_u32;
    for &slot in slots {
        acc |= u128::from(slot) << bits;
        bits += modular::PRIME_BITS;
        while bits >= u32::BITS {
            words.push(acc as u32);
            acc >>= u32::BITS;
            bits -= u32::BITS;
        }
    }
    if acc != 0 {
        words.push(acc as u32);
    }
    num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, num_bigint::BigUint::new(words))
}

#[cfg(test)]
mod tests {
    use num_traits::Zero as _;

    use crate::dixon::{digits, modular};
    use crate::integer::MERSENNE_61;

    // Independent oracle: plain big-integer Horner.
    fn naive<P: modular::PrimeSpec>(digits: &[u64]) -> num_bigint::BigInt {
        let p = num_bigint::BigInt::from(P::PRIME);
        digits
            .iter()
            .rev()
            .fold(num_bigint::BigInt::zero(), |acc, &d| acc * &p + d)
    }

    fn check<P: modular::PrimeSpec>(digits: &[u64], p_powers: &[num_bigint::BigInt]) {
        let want = naive::<P>(digits);
        let mut cache = super::EvalCache::default();
        if digits.len() <= super::LEAF {
            assert_eq!(super::eval::<P>(digits), want, "leaf {digits:?}");
            assert_eq!(
                super::eval_cached::<P>(digits, &mut cache),
                want,
                "cached leaf len={}",
                digits.len()
            );
        }
        assert_eq!(
            digits::eval_slice_cached::<P>(digits, p_powers, &mut cache),
            want,
            "cached split {}",
            digits.len()
        );
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn powers<P: modular::PrimeSpec>(len: usize) -> Vec<num_bigint::BigInt> {
        let mut p_powers = vec![num_bigint::BigInt::from(P::PRIME)];
        digits::ensure_p_powers(len, &mut p_powers);
        p_powers
    }

    fn edge_cases_for<P: modular::PrimeSpec>() {
        let top = P::PRIME - 1;
        let p_powers = powers::<P>(2_100);
        for digits in [
            vec![],
            vec![0],
            vec![1],
            vec![top],
            vec![0, 0, 0],
            vec![0, 0, 1],
            vec![1, 0, 0],
            vec![u64::MAX],
            vec![u64::MAX; 3],
        ] {
            check::<P>(&digits, &p_powers);
        }
        // All-max runs carry through every slot; lengths straddle carry intervals, `u32`/`u64`
        // word packing, the DC and Horner leaf sizes, and the binary-splitting midpoints.
        for len in (1..=130).chain([
            159, 160, 161, 255, 256, 257, 283, 293, 319, 320, 321, 385, 395, 416, 418, 511, 512,
            513, 1_023, 1_024, 1_025, 2_049,
        ]) {
            check::<P>(&vec![top; len], &p_powers);
            let mut power = vec![0_u64; len];
            if let Some(last) = power.last_mut() {
                *last = 1;
            }
            check::<P>(&power, &p_powers);
            let alternating: Vec<u64> =
                (0..len).map(|i| if i % 2 == 0 { top } else { 0 }).collect();
            check::<P>(&alternating, &p_powers);
            let mut low_zeros = vec![top; len];
            for d in low_zeros.iter_mut().take(len / 2) {
                *d = 0;
            }
            check::<P>(&low_zeros, &p_powers);
        }
        check::<P>(&vec![u64::MAX; super::LEAF], &p_powers);
    }

    fn random_for<P: modular::PrimeSpec>(seed: u64) {
        let p_powers = powers::<P>(1_600);
        let mut state = seed;
        for round in 0..200 {
            let len = (xorshift(&mut state) % 1_500) as usize;
            let digits: Vec<u64> = (0..len)
                .map(|_| match round % 4 {
                    0 => xorshift(&mut state) % P::PRIME,
                    1 => P::PRIME - 1 - xorshift(&mut state) % 3,
                    2 => xorshift(&mut state) % 2,
                    _ => xorshift(&mut state),
                })
                .collect();
            check::<P>(&digits, &p_powers);
        }
    }

    #[test]
    fn horner_matches_naive_on_edge_cases() {
        edge_cases_for::<modular::PrimaryPrime>();
        edge_cases_for::<modular::SecondaryPrime>();
    }

    #[test]
    fn horner_matches_naive_on_random_digits() {
        random_for::<modular::PrimaryPrime>(0x9e37_79b9_7f4a_7c15);
        random_for::<modular::SecondaryPrime>(0xd1b5_4a32_d192_ed03);
    }

    proptest::proptest! {
        #[test]
        fn horner_matches_naive_for_any_digits(
            digits in proptest::collection::vec(proptest::prelude::any::<u64>(), 0..700),
            reduce in proptest::prelude::any::<bool>(),
        ) {
            let p1 = powers::<modular::PrimaryPrime>(700);
            let p2 = powers::<modular::SecondaryPrime>(700);
            let reduced = |p: u64| -> Vec<u64> {
                digits.iter().map(|&d| if reduce { d % p } else { d }).collect()
            };
            check::<modular::PrimaryPrime>(&reduced(MERSENNE_61), &p1);
            check::<modular::SecondaryPrime>(&reduced(modular::SECONDARY_PRIME), &p2);
        }
    }
}
