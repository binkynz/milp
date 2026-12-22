//! P-adic rational reconstruction with common-denominator scaling and asymmetric hint seeding.
//!
//! Follows Paul S. Wang (1981), "A p-adic algorithm for univariate partial fractions", Proc.
//! SYMSAC '81, ACM, pp. 212-217, and John D. Dixon (1982), "Exact solution of linear equations
//! using p-adic expansions", Numerische Mathematik 40(1):137-141, using an 8-coordinate probe,
//! dual denominator hint seeding, and prefix-truncated multiplication before exact row checks.

use std::cmp::Ordering;
use std::mem;

use num_traits::{One as _, Signed as _, Zero as _};

use super::{digits, modular};
use crate::rational;

const MIN_HINT_MARGIN: usize = 8;
const MIN_SUB_DIGITS: usize = 2;
const PREFIX_MARGIN_DIGITS: usize = 2;
const PROBE_COORDS: usize = 8;
const TRANSPOSE_CELL_THRESHOLD: usize = 16_384;
const TRANSPOSE_MIN_STEPS: usize = 16;

struct Bounds {
    modulus: num_bigint::BigInt,
    num_bound: num_bigint::BigInt,
    sub_bound: num_bigint::BigInt,
    bound_digits_len: usize,
    prefix_len: usize,
}

pub(super) fn try_small_centered<P: modular::PrimeSpec>(
    u_digits: &[u64],
    bound: &num_bigint::BigInt,
    bound_digits_len: usize,
    p_powers: &[num_bigint::BigInt],
    scratch: &mut Vec<u64>,
) -> Option<num_bigint::BigInt> {
    let head_len = bound_digits_len.min(u_digits.len());
    let (head, tail) = u_digits.split_at(head_len);

    if tail.iter().all(|&d| d == 0) {
        let val = digits::eval_slice::<P>(head, p_powers);
        if val <= *bound {
            return Some(val);
        }
    }

    if tail.iter().all(|&d| d == P::PRIME - 1)
        && let Some(first_nz) = head.iter().position(|&d| d != 0)
    {
        scratch.clear();
        scratch.resize(first_nz, 0);
        if let Some(&first_val) = head.get(first_nz) {
            scratch.push(P::PRIME - first_val);
        }
        for &d in head.get(first_nz + 1..).unwrap_or(&[]) {
            scratch.push((P::PRIME - 1) - d);
        }
        let val = digits::eval_slice::<P>(scratch, p_powers);
        if val <= *bound {
            return Some(-val);
        }
    }

    None
}

pub(super) fn reconstruct_scaled<P: modular::PrimeSpec>(
    unknowns: usize,
    p_digits: &[Vec<u64>],
    p_powers: &mut Vec<num_bigint::BigInt>,
    p_big: &num_bigint::BigInt,
    hint_den: Option<&num_bigint::BigInt>,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let k = p_digits.len();
    let modulus = digits::modulus_pow(k, p_powers);
    let bound = (&modulus >> 1_u32).sqrt();
    let bound_digits_len = digits::to_base_p::<P>(&bound, p_big).len().max(1);
    let prefix_len = bound_digits_len.saturating_add(PREFIX_MARGIN_DIGITS).min(k);
    let bounds = Bounds {
        modulus,
        num_bound: bound.clone(),
        sub_bound: bound,
        bound_digits_len,
        prefix_len,
    };

    reconstruct_loop::<P>(
        unknowns,
        p_digits,
        p_powers,
        p_big,
        &bounds,
        num_bigint::BigInt::one(),
        hint_den,
    )
}

// Asymmetric hint-seeded reconstruction: given a known denominator factor `hint` (typically the
// primal system's common denominator when lifting the dual system), multiplies the p-adic digits
// by `hint` first and recovers any remaining denominator factor via asymmetric Wang
// reconstruction without capping `sub_digits` at `16`, allowing reconstruction in ~half the
// lifting steps of unseeded lifting even for large unshared denominator factors.
pub(super) fn reconstruct_with_hint<P: modular::PrimeSpec>(
    unknowns: usize,
    p_digits: &[Vec<u64>],
    p_powers: &mut Vec<num_bigint::BigInt>,
    p_big: &num_bigint::BigInt,
    hint: &num_bigint::BigInt,
    hint_digits_len: usize,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let k = p_digits.len();
    let margin = k.checked_sub(hint_digits_len)?;
    if margin < MIN_HINT_MARGIN {
        return None;
    }
    let sub_digits = (margin / 2).max(MIN_SUB_DIGITS);
    let num_digits = k.saturating_sub(sub_digits + PREFIX_MARGIN_DIGITS);
    if num_digits <= hint_digits_len {
        return None;
    }
    let modulus = digits::modulus_pow(k, p_powers);
    let sub_bound = digits::modulus_pow(sub_digits, p_powers);
    let num_bound = (&modulus >> 1_u32) / &sub_bound;
    let bound_digits_len = digits::to_base_p::<P>(&num_bound, p_big).len().max(1);
    let prefix_len = bound_digits_len.saturating_add(PREFIX_MARGIN_DIGITS).min(k);
    let bounds = Bounds {
        modulus,
        num_bound,
        sub_bound,
        bound_digits_len,
        prefix_len,
    };

    reconstruct_loop::<P>(
        unknowns,
        p_digits,
        p_powers,
        p_big,
        &bounds,
        hint.clone(),
        None,
    )
}

fn reconstruct_loop<P: modular::PrimeSpec>(
    unknowns: usize,
    p_digits: &[Vec<u64>],
    p_powers: &[num_bigint::BigInt],
    p_big: &num_bigint::BigInt,
    bounds: &Bounds,
    initial_den: num_bigint::BigInt,
    lazy_hint: Option<&num_bigint::BigInt>,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let k = p_digits.len();
    let prefix_len = bounds.prefix_len;
    let mut common_den = initial_den;
    let mut extra_den = num_bigint::BigInt::one();
    let mut den_digits = digits::to_base_p::<P>(&common_den, p_big);
    let mut col_rev = vec![0_u64; k];
    let mut col_prefix_rev = vec![0_u64; prefix_len];
    let mut u_digits = vec![0_u64; k];
    let mut mul_scratch = Vec::new();
    let mut next_den_digits = Vec::new();
    let mut scratch = Vec::with_capacity(bounds.bound_digits_len);
    let mut hint_tried = false;

    // Fast probe on up to `PROBE_COORDS` spread-out coordinates before assembling all columns.
    let stride = (unknowns / PROBE_COORDS).max(1);
    for col in (0..unknowns).step_by(stride).take(PROBE_COORDS) {
        if !digits::gather_col_digits_rev(p_digits.get(..prefix_len)?, col, &mut col_prefix_rev) {
            continue;
        }
        let u_prefix = u_digits.get_mut(..prefix_len)?;
        digits::mul_mod_pk::<P>(&col_prefix_rev, &den_digits, u_prefix);
        if try_small_centered::<P>(
            u_prefix,
            &bounds.num_bound,
            bounds.bound_digits_len,
            p_powers,
            &mut scratch,
        )
        .is_some()
        {
            continue;
        }
        if !hint_tried
            && common_den.is_one()
            && let Some(hint) = lazy_hint
            && *hint <= bounds.sub_bound
        {
            hint_tried = true;
            let hint_digits = digits::to_base_p::<P>(hint, p_big);
            let u_prefix = u_digits.get_mut(..prefix_len)?;
            digits::mul_mod_pk::<P>(&col_prefix_rev, &hint_digits, u_prefix);
            if try_small_centered::<P>(
                u_prefix,
                &bounds.num_bound,
                bounds.bound_digits_len,
                p_powers,
                &mut scratch,
            )
            .is_some()
            {
                common_den = hint.clone();
                extra_den = hint.clone();
                den_digits = hint_digits;
                continue;
            }
        }
        digits::gather_col_digits_rev(p_digits, col, &mut col_rev);
        digits::mul_mod_pk::<P>(&col_rev, &den_digits, &mut u_digits);
        let u = digits::eval_slice::<P>(&u_digits, p_powers);
        let (_, sub_den) =
            reconstruct_bounded(&u, &bounds.modulus, &bounds.num_bound, &bounds.sub_bound)?;
        extra_den *= &sub_den;
        if extra_den > bounds.sub_bound {
            return None;
        }
        common_den *= &sub_den;
        mul_den_digits_incremental::<P>(
            &mut den_digits,
            &sub_den,
            p_big,
            &mut next_den_digits,
            &mut mul_scratch,
        );
    }

    let transposed = (unknowns.saturating_mul(k) >= TRANSPOSE_CELL_THRESHOLD
        && k >= TRANSPOSE_MIN_STEPS)
        .then(|| digits::transpose_digits_le(p_digits, unknowns));
    let mut nums = Vec::with_capacity(unknowns);
    let mut step_dens = Vec::with_capacity(unknowns);
    for col in 0..unknowns {
        let col_digits: &[u64] = match &transposed {
            Some(table) => table.get(col * k..(col + 1) * k)?,
            None => {
                digits::gather_col_digits_le(p_digits, col, &mut col_rev);
                &col_rev
            }
        };
        let col_prefix = col_digits.get(..prefix_len)?;
        if col_prefix.iter().all(|&d| d == 0) {
            nums.push(num_bigint::BigInt::zero());
            step_dens.push(None);
            continue;
        }
        let u_prefix = u_digits.get_mut(..prefix_len)?;
        digits::karatsuba::mul_mod_pk_le_into::<P>(
            col_prefix,
            &den_digits,
            u_prefix,
            &mut mul_scratch,
        );
        if let Some(centered) = try_small_centered::<P>(
            u_prefix,
            &bounds.num_bound,
            bounds.bound_digits_len,
            p_powers,
            &mut scratch,
        ) {
            nums.push(centered);
            step_dens.push(None);
            continue;
        }

        digits::karatsuba::mul_mod_pk_le_into::<P>(
            col_digits,
            &den_digits,
            &mut u_digits,
            &mut mul_scratch,
        );
        if let Some(centered) = try_small_centered::<P>(
            &u_digits,
            &bounds.num_bound,
            bounds.bound_digits_len,
            p_powers,
            &mut scratch,
        ) {
            nums.push(centered);
            step_dens.push(None);
            continue;
        }
        let u = digits::eval_slice::<P>(&u_digits, p_powers);
        let (sub_num, sub_den) =
            reconstruct_bounded(&u, &bounds.modulus, &bounds.num_bound, &bounds.sub_bound)?;
        let next_extra = &extra_den * &sub_den;
        if next_extra > bounds.sub_bound {
            return None;
        }
        extra_den = next_extra;
        common_den *= &sub_den;
        mul_den_digits_incremental::<P>(
            &mut den_digits,
            &sub_den,
            p_big,
            &mut next_den_digits,
            &mut mul_scratch,
        );
        nums.push(sub_num);
        step_dens.push(Some(sub_den));
    }

    let mut mult = num_bigint::BigInt::one();
    for (num, factor) in nums.iter_mut().zip(step_dens.iter()).rev() {
        if !mult.is_one() && !num.is_zero() {
            *num *= &mult;
        }
        if let Some(sub_den) = factor {
            mult *= sub_den;
        }
    }

    Some((nums, common_den))
}

pub(super) fn mul_den_digits_incremental<P: modular::PrimeSpec>(
    den_digits: &mut Vec<u64>,
    sub_den: &num_bigint::BigInt,
    p_big: &num_bigint::BigInt,
    next_digits: &mut Vec<u64>,
    mul_scratch: &mut Vec<u64>,
) {
    debug_assert!(!sub_den.is_negative());
    if sub_den.is_one() || den_digits.is_empty() {
        return;
    }
    let sub_digits = digits::to_base_p::<P>(sub_den, p_big);
    if sub_digits.is_empty() {
        den_digits.clear();
        return;
    }
    if let [1] = den_digits.as_slice() {
        *den_digits = sub_digits;
        return;
    }
    let prod_len = den_digits.len().saturating_add(sub_digits.len());
    next_digits.resize(prod_len, 0);
    let need_scratch = prod_len.saturating_mul(6).max(256);
    if mul_scratch.len() < need_scratch {
        mul_scratch.resize(need_scratch, 0);
    }
    digits::karatsuba::mul_base_p_full_scratch::<P>(
        den_digits,
        &sub_digits,
        next_digits,
        mul_scratch,
    );
    while next_digits.last() == Some(&0) {
        next_digits.pop();
    }
    mem::swap(den_digits, next_digits);
}

// Asymmetric Wang rational reconstruction: finds `(num, den)` with `|num| <= num_bound`,
// `0 < den <= den_bound`, and `num ≡ residue * den (mod modulus)`.
//
// Uses 127-bit `u128` Lehmer steps with the `u64`-limb fused multiply-add/sub kernels from
// `rational::gcd`, tracking non-negative `(r0, r1)` and alternating-sign `(|t0|, |t1|)` so every
// cofactor update operates in place without per-step `BigInt` allocations.
pub(super) fn reconstruct_bounded(
    residue: &num_bigint::BigInt,
    modulus: &num_bigint::BigInt,
    num_bound: &num_bigint::BigInt,
    den_bound: &num_bigint::BigInt,
) -> Option<(num_bigint::BigInt, num_bigint::BigInt)> {
    if residue.is_negative()
        || !modulus.is_positive()
        || num_bound.is_negative()
        || den_bound.is_negative()
    {
        return None;
    }

    let reduced_storage;
    let residue = if residue >= modulus {
        reduced_storage = residue % modulus;
        &reduced_storage
    } else {
        residue
    };

    let mut r0 = Vec::new();
    let mut r1 = Vec::new();
    let mut bound_limbs = Vec::new();
    rational::gcd::load_shifted_limbs(modulus.magnitude(), 0, &mut r0);
    rational::gcd::load_shifted_limbs(residue.magnitude(), 0, &mut r1);
    rational::gcd::load_shifted_limbs(num_bound.magnitude(), 0, &mut bound_limbs);
    let bound_bits = rational::gcd::limbs_bit_len(&bound_limbs);

    let mut t0 = Vec::new();
    let mut t1 = vec![1_u64];
    let mut nr0 = Vec::new();
    let mut nr1 = Vec::new();
    let mut nt0 = Vec::new();
    let mut nt1 = Vec::new();
    let mut t1_neg = false;

    while rational::gcd::cmp_limbs(&r1, &bound_limbs) == Ordering::Greater {
        let r0_bits = rational::gcd::limbs_bit_len(&r0);
        let r1_bits = rational::gcd::limbs_bit_len(&r1);
        if r0_bits > 128
            && r0_bits.saturating_sub(r1_bits) <= 64
            && let Some(m) =
                rational::gcd::lehmer_cofactors_limbs_bounded(&r0, &r1, r0_bits, bound_bits)
        {
            if m.even {
                rational::gcd::fused_sub_mul_limbs(&r0, m.a, &r1, m.b, &mut nr0);
                rational::gcd::fused_sub_mul_limbs(&r1, m.d, &r0, m.c, &mut nr1);
                rational::gcd::fused_add_mul_limbs(&t0, m.a, &t1, m.b, &mut nt0);
                rational::gcd::fused_add_mul_limbs(&t1, m.d, &t0, m.c, &mut nt1);
            } else {
                rational::gcd::fused_sub_mul_limbs(&r1, m.b, &r0, m.a, &mut nr0);
                rational::gcd::fused_sub_mul_limbs(&r0, m.c, &r1, m.d, &mut nr1);
                rational::gcd::fused_add_mul_limbs(&t1, m.b, &t0, m.a, &mut nt0);
                rational::gcd::fused_add_mul_limbs(&t0, m.c, &t1, m.d, &mut nt1);
                t1_neg = !t1_neg;
            }
            debug_assert!(rational::gcd::cmp_limbs(&nr1, &bound_limbs) == Ordering::Greater);
            mem::swap(&mut r0, &mut nr0);
            mem::swap(&mut r1, &mut nr1);
            mem::swap(&mut t0, &mut nt0);
            mem::swap(&mut t1, &mut nt1);
        } else if r0_bits == r1_bits && rational::gcd::cmp_limbs(&r0, &r1) != Ordering::Less {
            rational::gcd::fused_sub_mul_limbs(&r0, 1, &r1, 1, &mut nr1);
            rational::gcd::fused_add_mul_limbs(&t0, 1, &t1, 1, &mut nt1);
            mem::swap(&mut r0, &mut r1);
            mem::swap(&mut r1, &mut nr1);
            mem::swap(&mut t0, &mut t1);
            mem::swap(&mut t1, &mut nt1);
            t1_neg = !t1_neg;
        } else {
            let r0_big = rational::gcd::limbs_to_biguint(&r0);
            let r1_big = rational::gcd::limbs_to_biguint(&r1);
            let q = &r0_big / &r1_big;
            let r2 = r0_big - &q * &r1_big;
            let t0_big = rational::gcd::limbs_to_biguint(&t0);
            let t1_big = rational::gcd::limbs_to_biguint(&t1);
            let t2 = t0_big + &q * &t1_big;
            mem::swap(&mut r0, &mut r1);
            rational::gcd::load_shifted_limbs(&r2, 0, &mut r1);
            mem::swap(&mut t0, &mut t1);
            rational::gcd::load_shifted_limbs(&t2, 0, &mut t1);
            t1_neg = !t1_neg;
        }
    }

    if r1.is_empty() || t1.is_empty() {
        return None;
    }
    let den_u = rational::gcd::limbs_to_biguint(&t1);
    if den_u > *den_bound.magnitude() {
        return None;
    }
    let num_u = rational::gcd::limbs_to_biguint(&r1);
    if num_u > *num_bound.magnitude() {
        return None;
    }
    let num_sign = if t1_neg {
        num_bigint::Sign::Minus
    } else {
        num_bigint::Sign::Plus
    };
    let num = num_bigint::BigInt::from_biguint(num_sign, num_u);
    let den = num_bigint::BigInt::from_biguint(num_bigint::Sign::Plus, den_u);

    Some((num, den))
}

pub(super) fn shift_right_u64(val: &num_bigint::BigInt, shift: u64) -> u64 {
    let word = (shift / 64) as usize;
    let bit = (shift % 64) as u32;
    let mut digits = val.iter_u64_digits();
    let lo = digits.nth(word).unwrap_or(0);
    if bit == 0 {
        lo
    } else {
        let hi = digits.next().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Signed as _, Zero as _};

    use crate::dixon::{digits, modular};

    fn euclid_reconstruct(
        residue: &num_bigint::BigInt,
        modulus: &num_bigint::BigInt,
        num_bound: &num_bigint::BigInt,
        den_bound: &num_bigint::BigInt,
    ) -> Option<(num_bigint::BigInt, num_bigint::BigInt)> {
        let mut r0 = modulus.clone();
        let mut r1 = residue.clone();
        let mut t0 = num_bigint::BigInt::zero();
        let mut t1 = num_bigint::BigInt::one();
        while r1 > *num_bound {
            let q = &r0 / &r1;
            let r2 = r0 - &q * &r1;
            let t2 = t0 - &q * &t1;
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
        }
        let (num, den) = if t1.is_negative() {
            (-r1, -t1)
        } else {
            (r1, t1)
        };
        if num.is_zero() || !den.is_positive() || den > *den_bound || num.abs() > *num_bound {
            return None;
        }
        Some((num, den))
    }

    fn mod_inv(a: &num_bigint::BigInt, modulus: &num_bigint::BigInt) -> Option<num_bigint::BigInt> {
        let (mut r0, mut r1) = (modulus.clone(), a.clone());
        let (mut t0, mut t1) = (num_bigint::BigInt::zero(), num_bigint::BigInt::one());
        while !r1.is_zero() {
            let q = &r0 / &r1;
            let r2 = r0 - &q * &r1;
            let t2 = t0 - &q * &t1;
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
        }
        r0.is_one().then(|| ((t0 % modulus) + modulus) % modulus)
    }

    #[test]
    fn reconstruct_bounded_u128_lehmer_matches_euclidean_across_bit_sizes() {
        let one = num_bigint::BigInt::one();
        let p_big = num_bigint::BigInt::from(modular::PRIME);
        for bits in [64_u32, 127, 128, 129, 256, 512, 1024, 2048, 4096] {
            let steps = usize::try_from(bits.div_ceil(61)).unwrap_or(1).max(2);
            let modulus = p_big.pow(u32::try_from(steps).unwrap_or(2));
            let mod_bits = u32::try_from(modulus.bits()).unwrap_or(bits);
            let sym_bound = (&modulus >> 1_u32).sqrt();
            let half = mod_bits / 2;
            let cases = [
                (
                    num_bigint::BigInt::from(1_i64),
                    num_bigint::BigInt::from(1_i64),
                ),
                (
                    num_bigint::BigInt::from(-17_i64),
                    num_bigint::BigInt::from(29_i64),
                ),
                (
                    (&one << half.saturating_sub(4)) + 12345_u64,
                    (&one << half.saturating_sub(4)) + 67891_u64,
                ),
                (
                    -((&one << half.saturating_sub(6)) + 99991_u64),
                    (&one << half.saturating_sub(5)) + 104_729_u64,
                ),
            ];
            for (num, den) in cases {
                if den.is_zero() || den > sym_bound || num.abs() > sym_bound {
                    continue;
                }
                let Some(inv) = mod_inv(&den, &modulus) else {
                    continue;
                };
                let residue = (((&num * &inv) % &modulus) + &modulus) % &modulus;
                let expected = euclid_reconstruct(&residue, &modulus, &sym_bound, &sym_bound);
                let got = super::reconstruct_bounded(&residue, &modulus, &sym_bound, &sym_bound);
                assert_eq!(got, expected, "bits={bits}, num={num}, den={den}");
                if let Some((gn, gd)) = got {
                    assert_eq!(
                        num_rational::BigRational::new(gn, gd),
                        num_rational::BigRational::new(num, den),
                        "exact recovery bits={bits}"
                    );
                } else {
                    panic!("expected recovery bits={bits}");
                }
            }
            // Out-of-bound residue must return None identically.
            let near_third = (&modulus / 3_u32) + 1_u32;
            assert_eq!(
                super::reconstruct_bounded(&near_third, &modulus, &sym_bound, &sym_bound),
                euclid_reconstruct(&near_third, &modulus, &sym_bound, &sym_bound),
                "near_third bits={bits}"
            );
            // Asymmetric bounds.
            let small_den_bound = (&one << (mod_bits / 4).max(4)) + 7_u64;
            let big_num_bound = (&modulus >> 1_u32) / &small_den_bound;
            let asym_num = (&one << (mod_bits / 2)) + 313_u64;
            let asym_den = (&one << (mod_bits / 4).max(2)) + 17_u64;
            if asym_den <= small_den_bound
                && asym_num <= big_num_bound
                && let Some(inv) = mod_inv(&asym_den, &modulus)
            {
                let residue = (((&asym_num * &inv) % &modulus) + &modulus) % &modulus;
                assert_eq!(
                    super::reconstruct_bounded(
                        &residue,
                        &modulus,
                        &big_num_bound,
                        &small_den_bound
                    ),
                    euclid_reconstruct(&residue, &modulus, &big_num_bound, &small_den_bound),
                    "asymmetric bits={bits}"
                );
            }
        }
        // Residue already <= num_bound, zero residue, and invalid bounds.
        let modulus = (&one << 200_u32) + 17_u64;
        let bound = (&modulus >> 1_u32).sqrt();
        assert_eq!(
            super::reconstruct_bounded(&num_bigint::BigInt::from(42_i64), &modulus, &bound, &bound),
            Some((num_bigint::BigInt::from(42_i64), one.clone()))
        );
        assert_eq!(
            super::reconstruct_bounded(&num_bigint::BigInt::zero(), &modulus, &bound, &bound),
            None
        );
        assert_eq!(
            super::reconstruct_bounded(&num_bigint::BigInt::from(-1_i64), &modulus, &bound, &bound),
            None
        );
        // residue == modulus reduces to 0 -> None.
        assert_eq!(
            super::reconstruct_bounded(&modulus, &modulus, &bound, &bound),
            None
        );
        // residue > modulus with the same bit length (both small reduced residue and > bound).
        let hi_modulus = ((&one << 199_u32) * 3_u32) + 17_u64;
        let hi_bound = (&hi_modulus >> 1_u32).sqrt();
        let small_shifted = &hi_modulus + 42_u64;
        assert_eq!(small_shifted.bits(), hi_modulus.bits());
        assert_eq!(
            super::reconstruct_bounded(&small_shifted, &hi_modulus, &hi_bound, &hi_bound),
            Some((num_bigint::BigInt::from(42_i64), one.clone()))
        );
        let one_shifted = &hi_modulus + 1_u64;
        assert_eq!(one_shifted.bits(), hi_modulus.bits());
        assert_eq!(
            super::reconstruct_bounded(&one_shifted, &hi_modulus, &hi_bound, &hi_bound),
            Some((one.clone(), one.clone()))
        );
        let neg_num = num_bigint::BigInt::from(1_i64);
        let big_den = num_bigint::BigInt::from(5_i64);
        let inv5 = mod_inv(&big_den, &hi_modulus).expect("5 invertible mod hi_modulus");
        let raw_res = (&neg_num * &inv5) % &hi_modulus;
        // Ensure raw_res < 2^199 so raw_res + hi_modulus stays at hi_modulus.bits().
        let adjusted_num = if raw_res < (&one << 199_u32) {
            neg_num
        } else {
            -neg_num
        };
        let raw_res = (((&adjusted_num * &inv5) % &hi_modulus) + &hi_modulus) % &hi_modulus;
        assert!(raw_res > hi_bound);
        let same_bits_shifted = &raw_res + &hi_modulus;
        assert_eq!(same_bits_shifted.bits(), hi_modulus.bits());
        assert_eq!(
            super::reconstruct_bounded(&same_bits_shifted, &hi_modulus, &hi_bound, &hi_bound),
            euclid_reconstruct(&same_bits_shifted, &hi_modulus, &hi_bound, &hi_bound)
        );
        assert_eq!(
            super::reconstruct_bounded(&same_bits_shifted, &hi_modulus, &hi_bound, &hi_bound),
            Some((adjusted_num, big_den))
        );
        // residue > 2 * modulus.
        let wide_shifted = (&hi_modulus * 2_u32) + 42_u64;
        assert_eq!(
            super::reconstruct_bounded(&wide_shifted, &hi_modulus, &hi_bound, &hi_bound),
            Some((num_bigint::BigInt::from(42_i64), one))
        );
    }

    fn check_incremental_den_digits<P: modular::PrimeSpec>() {
        let p_big = num_bigint::BigInt::from(P::PRIME);
        let one = num_bigint::BigInt::one();
        let factors = [
            one.clone(),
            num_bigint::BigInt::from(3_u64),
            num_bigint::BigInt::from(P::PRIME - 1),
            p_big.pow(1) + 7_u64,
            p_big.pow(31) + 19_u64,
            p_big.pow(32) + 23_u64,
            p_big.pow(33) + 29_u64,
            p_big.pow(65) + 37_u64,
            num_bigint::BigInt::from(1_000_000_007_u64),
        ];
        let mut common_den = one;
        let mut den_digits = digits::to_base_p::<P>(&common_den, &p_big);
        let mut next_digits = Vec::new();
        let mut mul_scratch = Vec::new();
        for factor in &factors {
            common_den *= factor;
            super::mul_den_digits_incremental::<P>(
                &mut den_digits,
                factor,
                &p_big,
                &mut next_digits,
                &mut mul_scratch,
            );
            let expected = digits::to_base_p::<P>(&common_den, &p_big);
            assert_eq!(den_digits, expected, "factor bits={}", factor.bits());
        }
        // Zero clears den_digits cleanly.
        super::mul_den_digits_incremental::<P>(
            &mut den_digits,
            &num_bigint::BigInt::zero(),
            &p_big,
            &mut next_digits,
            &mut mul_scratch,
        );
        assert!(den_digits.is_empty());
    }

    #[test]
    fn incremental_den_digits_matches_full_base_p_encoding_for_both_primes() {
        check_incremental_den_digits::<modular::PrimaryPrime>();
        check_incremental_den_digits::<modular::SecondaryPrime>();
    }
}
