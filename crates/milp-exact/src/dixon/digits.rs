//! Base-`P` binary-splitting digit evaluation and 4-way blocked modular polynomial arithmetic.
//!
//! Supports p-adic lifting following John D. Dixon (1982), "Exact solution of linear equations
//! using p-adic expansions", Numerische Mathematik 40(1):137-141, with stack-buffered 64-digit
//! leaves, division-free radix-`2^61` `eval_slice_cached` leaves up to 512 digits, and 4-way output-blocked
//! multiplication modulo 61-bit primes `P_1 = 2^61 - 1` and `P_2 = 2^61 - 31`.

pub(super) mod horner;
pub(super) mod karatsuba;

use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use super::modular;

const MUL_CHUNK: usize = 64;
const EVAL_LEAF: usize = 64;

pub(super) fn ensure_p_powers(len: usize, p_powers: &mut Vec<num_bigint::BigInt>) {
    while (1_usize << p_powers.len()) <= len {
        let Some(last) = p_powers.last() else {
            break;
        };
        let next = last * last;
        p_powers.push(next);
    }
}

pub(super) fn modulus_pow(
    len: usize,
    p_powers: &mut Vec<num_bigint::BigInt>,
) -> num_bigint::BigInt {
    ensure_p_powers(len, p_powers);
    let mut acc = num_bigint::BigInt::one();
    for (bit, power) in p_powers.iter().enumerate() {
        if (len >> bit) & 1 == 1 {
            acc *= power;
        }
    }

    acc
}

pub(super) fn eval_coord<P: modular::PrimeSpec>(
    digits: &[Vec<u64>],
    col: usize,
    p_powers: &[num_bigint::BigInt],
) -> num_bigint::BigInt {
    eval_range::<P>(digits, 0, digits.len(), col, p_powers)
}

fn eval_range<P: modular::PrimeSpec>(
    digits: &[Vec<u64>],
    start: usize,
    end: usize,
    col: usize,
    p_powers: &[num_bigint::BigInt],
) -> num_bigint::BigInt {
    let len = end.saturating_sub(start);
    if len == 0 {
        return num_bigint::BigInt::zero();
    }
    if len == 1 {
        let d0 = digits
            .get(start)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        return num_bigint::BigInt::from(d0);
    }
    if len == 2 {
        let d0 = digits
            .get(start)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        let d1 = digits
            .get(start + 1)
            .and_then(|step| step.get(col))
            .copied()
            .unwrap_or(0);
        if d1 == 0 {
            return num_bigint::BigInt::from(d0);
        }
        return num_bigint::BigInt::from(i128::from(d1) * P::P_I128 + i128::from(d0));
    }
    if len <= EVAL_LEAF {
        let mut leaf = [0_u64; EVAL_LEAF];
        let mut used = 0_usize;
        if let (Some(dst_slice), Some(src_slice)) = (leaf.get_mut(..len), digits.get(start..end)) {
            for (idx, (dst, step)) in dst_slice.iter_mut().zip(src_slice).enumerate() {
                let d = step.get(col).copied().unwrap_or(0);
                *dst = d;
                if d != 0 {
                    used = idx + 1;
                }
            }
        }
        return eval_slice_leaf::<P>(leaf.get(..used).unwrap_or(&[]));
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = start + (1_usize << bit);
    let low = eval_range::<P>(digits, start, mid, col, p_powers);
    let high = eval_range::<P>(digits, mid, end, col, p_powers);
    if high.is_zero() {
        return low;
    }
    let Some(power) = p_powers.get(bit) else {
        return num_bigint::BigInt::zero();
    };
    let shifted = high * power;
    if low.is_zero() {
        shifted
    } else {
        low + shifted
    }
}

// Computes `(x / P, (x % P) as u64)` via two pseudo-Mersenne folds without hardware division.
#[inline]
pub(super) fn div_rem_p<P: modular::PrimeSpec>(x: u128) -> (u128, u64) {
    let q0 = x >> modular::PRIME_BITS;
    let r0 = x & modular::MASK61;
    let s0 = P::COMPLEMENT * q0 + r0;
    let q1 = s0 >> modular::PRIME_BITS;
    let r1 = s0 & modular::MASK61;
    let s1 = (P::COMPLEMENT * q1 + r1) as u64;
    let extra = u64::from(s1 >= P::PRIME);
    let rem = s1.wrapping_sub(extra * P::PRIME);
    (q0 + q1 + u128::from(extra), rem)
}

pub(super) fn base_p_len<P: modular::PrimeSpec>(
    value: &num_bigint::BigInt,
    p_powers: &mut Vec<num_bigint::BigInt>,
    p_big: &num_bigint::BigInt,
) -> usize {
    if value.is_zero() || value.is_negative() {
        return 1;
    }
    if let Some(mut v) = value.to_u128() {
        let mut len = 0_usize;
        while v > 0 {
            let (q, _) = div_rem_p::<P>(v);
            len += 1;
            v = q;
        }
        return len.max(1);
    }
    let bits = value.bits();
    let p_bits = u64::from(modular::PRIME_BITS);
    let mut len = usize::try_from((bits - 1) / p_bits).unwrap_or(0) + 1;
    // Since P >= 2^61 - 31, Bernoulli's inequality yields P^len > 2^(61*len - 1) for all
    // len <= 1_000_000_000. Thus whenever bits < 61 * len, value < P^len is unconditional.
    if len <= 1_000_000_000 && !bits.is_multiple_of(p_bits) {
        return len;
    }
    let mut p_pow = modulus_pow(len, p_powers);
    while *value >= p_pow {
        len += 1;
        p_pow *= p_big;
    }
    len
}

pub(super) fn to_base_p<P: modular::PrimeSpec>(
    value: &num_bigint::BigInt,
    _p_big: &num_bigint::BigInt,
) -> Vec<u64> {
    let mut out = Vec::new();
    to_base_p_into::<P>(value, &mut out);
    out
}

pub(super) fn to_base_p_into<P: modular::PrimeSpec>(
    value: &num_bigint::BigInt,
    out: &mut Vec<u64>,
) {
    out.clear();
    if value.is_zero() || value.is_negative() {
        return;
    }
    if let Some(mut v) = value.to_u128() {
        while v > 0 {
            let (q, r) = div_rem_p::<P>(v);
            out.push(r);
            v = q;
        }
        return;
    }

    let mut limbs: Vec<u64> = value.iter_u64_digits().collect();
    let est = usize::try_from(value.bits() / u64::from(modular::PRIME_BITS))
        .unwrap_or(0)
        .saturating_add(2);
    out.reserve(est);
    while !limbs.is_empty() {
        let mut rem = 0_u128;
        for limb in limbs.iter_mut().rev() {
            let cur = (rem << 64) | u128::from(*limb);
            let (q, r) = div_rem_p::<P>(cur);
            *limb = q as u64;
            rem = u128::from(r);
        }
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        out.push(rem as u64);
    }
}

pub(super) fn gather_col_digits_rev(digits: &[Vec<u64>], col: usize, col_rev: &mut [u64]) -> bool {
    let mut nonzero = false;
    for (slot, step) in col_rev.iter_mut().rev().zip(digits) {
        let val = step.get(col).copied().unwrap_or(0);
        *slot = val;
        if val != 0 {
            nonzero = true;
        }
    }
    nonzero
}

pub(super) fn mul_mod_pk<P: modular::PrimeSpec>(
    col_rev: &[u64],
    den_digits: &[u64],
    out: &mut [u64],
) {
    let k = col_rev.len();
    if let [1] = den_digits {
        for (slot, &digit) in out.iter_mut().zip(col_rev.iter().rev()) {
            *slot = digit;
        }
        return;
    }
    if den_digits.is_empty() {
        out.fill(0);
        return;
    }

    let m = den_digits.len();
    let mut carry = 0_u128;
    let mut t = 0_usize;

    while t + 4 <= out.len() && t + 4 <= k {
        let start3 = k - 4 - t;
        let lim0 = (t + 1).min(m);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (0_u128, 0_u128, 0_u128, 0_u128);
        let (mut nc0, mut nc1, mut nc2, mut nc3) = (0_u128, 0_u128, 0_u128, 0_u128);

        let mut offset = 0_usize;
        while offset < lim0 {
            let end = (offset + MUL_CHUNK).min(lim0);
            let den_chunk = den_digits.get(offset..end).unwrap_or(&[]);
            let col_chunk = col_rev
                .get(start3 + offset..start3 + end + 3)
                .unwrap_or(&[]);
            let (mut b0, mut b1, mut b2, mut b3) = (0_u128, 0_u128, 0_u128, 0_u128);
            for (&den_d, col_w) in den_chunk.iter().zip(col_chunk.windows(4)) {
                if let [c3, c2, c1, c0] = *col_w {
                    let d = u128::from(den_d);
                    b0 += d * u128::from(c0);
                    b1 += d * u128::from(c1);
                    b2 += d * u128::from(c2);
                    b3 += d * u128::from(c3);
                }
            }
            let (q0, r0) = div_rem_p::<P>(b0);
            let (q1, r1) = div_rem_p::<P>(b1);
            let (q2, r2) = div_rem_p::<P>(b2);
            let (q3, r3) = div_rem_p::<P>(b3);
            nc0 += q0;
            nc1 += q1;
            nc2 += q2;
            nc3 += q3;
            acc0 += u128::from(r0);
            acc1 += u128::from(r1);
            acc2 += u128::from(r2);
            acc3 += u128::from(r3);
            offset = end;
        }

        let mut accs = [acc0, acc1, acc2, acc3];
        let ncs = [nc0, nc1, nc2, nc3];
        for lane in 1..4_usize {
            let lim_l = (t + 1 + lane).min(m);
            let start_l = k - 1 - (t + lane);
            for j in lim0..lim_l {
                let den_d = den_digits.get(j).copied().unwrap_or(0);
                let a_d = col_rev.get(start_l + j).copied().unwrap_or(0);
                if let Some(slot) = accs.get_mut(lane) {
                    *slot += u128::from(den_d) * u128::from(a_d);
                }
            }
        }

        for lane in 0..4_usize {
            let acc_l = accs.get(lane).copied().unwrap_or(0);
            let nc_l = ncs.get(lane).copied().unwrap_or(0);
            let (q, rem) = div_rem_p::<P>(acc_l + carry);
            if let Some(slot) = out.get_mut(t + lane) {
                *slot = rem;
            }
            carry = nc_l + q;
        }
        t += 4;
    }

    for (idx, slot) in out.iter_mut().enumerate().skip(t) {
        let lim = (idx + 1).min(m);
        let Some(start) = k.checked_sub(1 + idx) else {
            break;
        };
        let den_slice = den_digits.get(..lim).unwrap_or(&[]);
        let col_slice = col_rev.get(start..start + lim).unwrap_or(&[]);
        let mut digit_acc = carry;
        let mut next_carry = 0_u128;

        for (den_chunk, col_chunk) in den_slice.chunks(MUL_CHUNK).zip(col_slice.chunks(MUL_CHUNK)) {
            let mut block = 0_u128;
            for (&den_d, &a_d) in den_chunk.iter().zip(col_chunk) {
                block += u128::from(a_d) * u128::from(den_d);
            }
            let (q, r) = div_rem_p::<P>(block);
            next_carry += q;
            digit_acc += u128::from(r);
        }

        let (q, rem) = div_rem_p::<P>(digit_acc);
        *slot = rem;
        carry = next_carry + q;
    }
}

pub(super) fn eval_slice_cached<P: modular::PrimeSpec>(
    digits: &[u64],
    p_powers: &[num_bigint::BigInt],
    cache: &mut horner::EvalCache,
) -> num_bigint::BigInt {
    let Some(last) = digits.iter().rposition(|&d| d != 0) else {
        return num_bigint::BigInt::zero();
    };
    digits
        .get(..=last)
        .map_or_else(num_bigint::BigInt::zero, |slice| {
            eval_slice_range::<P>(slice, p_powers, cache)
        })
}

fn eval_slice_range<P: modular::PrimeSpec>(
    digits: &[u64],
    p_powers: &[num_bigint::BigInt],
    cache: &mut horner::EvalCache,
) -> num_bigint::BigInt {
    let len = digits.len();
    if len == 0 {
        return num_bigint::BigInt::zero();
    }
    if len == 1 {
        return num_bigint::BigInt::from(digits.first().copied().unwrap_or(0));
    }
    if len == 2 {
        let d0 = digits.first().copied().unwrap_or(0);
        let d1 = digits.get(1).copied().unwrap_or(0);
        if d1 == 0 {
            return num_bigint::BigInt::from(d0);
        }
        return num_bigint::BigInt::from(i128::from(d1) * P::P_I128 + i128::from(d0));
    }
    if len <= EVAL_LEAF {
        return eval_slice_leaf::<P>(digits);
    }
    if len <= horner::LEAF {
        return horner::eval_cached::<P>(digits, cache);
    }

    let bit = (usize::BITS - 1 - (len - 1).leading_zeros()) as usize;
    let mid = 1_usize << bit;
    let (low_slice, high_slice) = digits.split_at(mid);
    let low = eval_slice_range::<P>(low_slice, p_powers, cache);
    let high = eval_slice_range::<P>(high_slice, p_powers, cache);
    if high.is_zero() {
        return low;
    }
    let Some(power) = p_powers.get(bit) else {
        return num_bigint::BigInt::zero();
    };
    let shifted = high * power;
    if low.is_zero() {
        shifted
    } else {
        low + shifted
    }
}

fn eval_slice_leaf<P: modular::PrimeSpec>(digits: &[u64]) -> num_bigint::BigInt {
    let mut limbs = [0_u64; EVAL_LEAF];
    let mut used = 0_usize;
    for &digit in digits.iter().rev() {
        if used == 0 && digit == 0 {
            continue;
        }
        // `P < 2^61` and `digit < 2^61`, so `slot * P + carry < 2^125` and `carry >> 64 < 2^61` fits in `u64`.
        let mut carry = digit;
        for slot in limbs.iter_mut().take(used) {
            let val = u128::from(*slot) * P::P_U128 + u128::from(carry);
            *slot = val as u64;
            carry = (val >> 64) as u64;
        }
        if carry != 0
            && let Some(slot) = limbs.get_mut(used)
        {
            *slot = carry;
            used += 1;
        }
    }
    if used == 0 {
        return num_bigint::BigInt::zero();
    }
    let mut words = [0_u32; EVAL_LEAF * 2];
    for (pair, &limb) in words.chunks_exact_mut(2).zip(limbs.iter().take(used)) {
        if let [lo, hi] = pair {
            *lo = limb as u32;
            *hi = (limb >> 32) as u32;
        }
    }
    num_bigint::BigInt::from_slice(num_bigint::Sign::Plus, words.get(..used * 2).unwrap_or(&[]))
}

pub(super) fn gather_col_digits_le(digits: &[Vec<u64>], col: usize, col_le: &mut [u64]) -> bool {
    let mut nonzero = false;
    for (slot, step) in col_le.iter_mut().zip(digits) {
        let val = step.get(col).copied().unwrap_or(0);
        *slot = val;
        if val != 0 {
            nonzero = true;
        }
    }
    nonzero
}

pub(super) fn transpose_digits_le(digits: &[Vec<u64>], unknowns: usize) -> Vec<u64> {
    let k = digits.len();
    let mut out = vec![0_u64; unknowns.saturating_mul(k)];
    const STRIP: usize = 64;
    for col_start in (0..unknowns).step_by(STRIP) {
        let col_end = (col_start + STRIP).min(unknowns);
        for (step_idx, step_row) in digits.iter().enumerate() {
            let Some(src_strip) = step_row.get(col_start..col_end) else {
                continue;
            };
            for (offset, &val) in src_strip.iter().enumerate() {
                if val != 0
                    && let Some(slot) = out.get_mut((col_start + offset) * k + step_idx)
                {
                    *slot = val;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

    use crate::dixon::{digits, modular};

    fn mul_mod_pk_le<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
        let mut scratch = Vec::new();
        super::karatsuba::mul_mod_pk_le_into::<P>(a, b, out, &mut scratch);
    }

    fn mul_base_p_full<P: modular::PrimeSpec>(a: &[u64], b: &[u64], out: &mut [u64]) {
        let mut scratch = vec![0_u64; (a.len() + b.len()).saturating_mul(6).max(256)];
        super::karatsuba::mul_base_p_full_scratch::<P>(a, b, out, &mut scratch);
    }

    fn eval_slice<P: modular::PrimeSpec>(
        digits: &[u64],
        p_powers: &[num_bigint::BigInt],
    ) -> num_bigint::BigInt {
        let mut cache = super::horner::EvalCache::default();
        digits::eval_slice_cached::<P>(digits, p_powers, &mut cache)
    }

    fn check_karatsuba_for_prime<P: modular::PrimeSpec>() {
        let p_big = num_bigint::BigInt::from(P::PRIME);
        let mut p_powers = vec![p_big];
        for (n, m) in [(65_usize, 40_usize), (101, 85), (201, 185), (396, 386)] {
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(m);
            let mut state = (n as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for _ in 0..n {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                a.push(state % P::PRIME);
            }
            for _ in 0..m {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                b.push(state % P::PRIME);
            }
            let mut out = vec![0_u64; n + m];
            mul_base_p_full::<P>(&a, &b, &mut out);
            digits::modulus_pow(n + m + 2, &mut p_powers);
            assert_eq!(
                eval_slice::<P>(&out, &p_powers),
                eval_slice::<P>(&a, &p_powers) * eval_slice::<P>(&b, &p_powers),
                "mul_base_p_full failed at ({n}, {m})"
            );
        }
        for (len_a, len_b, k) in [
            (45, 41, 45),
            (120, 95, 110),
            (128, 128, 128),
            (129, 77, 129),
            (129, 78, 129),
            (130, 125, 130),
            (131, 131, 131),
            (290, 283, 290),
            (395, 385, 395),
            (396, 386, 402),
            (418, 385, 418),
            (385, 418, 418),
        ] {
            let mut a = Vec::with_capacity(len_a);
            let mut b = Vec::with_capacity(len_b);
            let mut state = (len_a as u64)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(1);
            for _ in 0..len_a {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                a.push(state % P::PRIME);
            }
            for _ in 0..len_b {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                b.push(state % P::PRIME);
            }
            let mut out = vec![0_u64; k];
            mul_mod_pk_le::<P>(&a, &b, &mut out);

            let modulus = digits::modulus_pow(k, &mut p_powers);
            let a_big = eval_slice::<P>(&a, &p_powers);
            let b_big = eval_slice::<P>(&b, &p_powers);
            let out_big = eval_slice::<P>(&out, &p_powers);
            assert_eq!(
                out_big,
                (a_big * b_big) % &modulus,
                "case ({len_a}, {len_b}, {k})"
            );
        }
        // Maximal digits on both sides of the leaf and first-split sizes.
        for (len_a, len_b, k) in [
            (64, 64, 64),
            (65, 64, 128),
            (129, 65, 129),
            (200, 128, 130),
            (256, 64, 256),
            (418, 385, 418),
        ] {
            let a = vec![P::PRIME - 1; len_a];
            let b = vec![P::PRIME - 1; len_b];
            let mut out = vec![0_u64; k];
            mul_mod_pk_le::<P>(&a, &b, &mut out);
            let modulus = digits::modulus_pow(k, &mut p_powers);
            assert_eq!(
                eval_slice::<P>(&out, &p_powers),
                (eval_slice::<P>(&a, &p_powers) * eval_slice::<P>(&b, &p_powers)) % modulus,
                "leaf boundary ({len_a}, {len_b}, {k})"
            );
        }
        // Zero run straddling the 3/5 split (`h = 250` at `k = 418`).
        let mut za = vec![0_u64; 418];
        let mut zb = vec![0_u64; 385];
        for i in (0..220).chain(290..418) {
            if let Some(slot) = za.get_mut(i) {
                *slot = P::PRIME - 1 - (i as u64);
            }
        }
        for i in (0..220).chain(290..385) {
            if let Some(slot) = zb.get_mut(i) {
                *slot = (i as u64 * 97 + 13) % P::PRIME;
            }
        }
        let mut zout = vec![0_u64; 418];
        mul_mod_pk_le::<P>(&za, &zb, &mut zout);
        let zmod = digits::modulus_pow(418, &mut p_powers);
        assert_eq!(
            eval_slice::<P>(&zout, &p_powers),
            (eval_slice::<P>(&za, &p_powers) * eval_slice::<P>(&zb, &p_powers)) % zmod,
            "zero run across 3/5 cut"
        );
        // Carry cascade of all PRIME - 1 digits.
        let a = vec![P::PRIME - 1; 100];
        let b = vec![P::PRIME - 1; 90];
        let mut out = vec![0_u64; 105];
        mul_mod_pk_le::<P>(&a, &b, &mut out);
        let modulus = digits::modulus_pow(105, &mut p_powers);
        assert_eq!(
            eval_slice::<P>(&out, &p_powers),
            (eval_slice::<P>(&a, &p_powers) * eval_slice::<P>(&b, &p_powers)) % modulus
        );
    }

    #[test]
    fn karatsuba_mul_mod_pk_matches_bigint() {
        check_karatsuba_for_prime::<modular::PrimaryPrime>();
        check_karatsuba_for_prime::<modular::SecondaryPrime>();
    }

    fn check_base_p_conversion<P: modular::PrimeSpec>() {
        let p_big = num_bigint::BigInt::from(P::PRIME);
        let one = num_bigint::BigInt::one();
        let mut p_powers = vec![p_big.clone()];
        let mut values = vec![
            num_bigint::BigInt::zero(),
            num_bigint::BigInt::from(-1_i64),
            one.clone(),
            num_bigint::BigInt::from(P::PRIME - 1),
            p_big.clone(),
            &p_big + &one,
            (&one << 61_u32) - &one,
            &one << 61_u32,
        ];
        for exp in [2_usize, 3, 4, 31, 32, 64, 128] {
            let pk = digits::modulus_pow(exp, &mut p_powers);
            values.push(&pk - &one);
            values.push(pk.clone());
            values.push(&pk + &one);
            let pow2 = &one << (61 * exp as u32);
            values.push(&pow2 - &one);
            values.push(pow2);
        }
        for val in &values {
            let got_digits = digits::to_base_p::<P>(val, &p_big);
            let mut ref_digits = Vec::new();
            let mut cur = val.clone();
            while cur.is_positive() {
                ref_digits.push((&cur % &p_big).to_u64().unwrap_or(0));
                cur /= &p_big;
            }
            assert_eq!(got_digits, ref_digits, "to_base_p mismatch for val={val}");
            let got_len = digits::base_p_len::<P>(val, &mut p_powers, &p_big);
            assert_eq!(
                got_len,
                ref_digits.len().max(1),
                "base_p_len mismatch for val={val}"
            );
        }
    }

    #[test]
    fn base_p_len_and_to_base_p_match_reference_at_boundaries() {
        check_base_p_conversion::<modular::PrimaryPrime>();
        check_base_p_conversion::<modular::SecondaryPrime>();
    }
}
