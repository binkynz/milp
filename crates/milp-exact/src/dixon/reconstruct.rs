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

#[derive(Default)]
pub(super) struct ReconstructScratch {
    r0: Vec<u64>,
    r1: Vec<u64>,
    bound_limbs: Vec<u64>,
    t0: Vec<u64>,
    t1: Vec<u64>,
    nr0: Vec<u64>,
    nr1: Vec<u64>,
    nt0: Vec<u64>,
    nt1: Vec<u64>,
    sub_digits: Vec<u64>,
}

pub(super) fn try_small_centered_cached<P: modular::PrimeSpec>(
    u_digits: &[u64],
    bound: &num_bigint::BigInt,
    bound_digits_len: usize,
    p_powers: &[num_bigint::BigInt],
    scratch: &mut Vec<u64>,
    eval_cache: &mut digits::horner::EvalCache,
) -> Option<num_bigint::BigInt> {
    let head_len = bound_digits_len.min(u_digits.len());
    let (head, tail) = u_digits.split_at(head_len);

    if tail.iter().all(|&d| d == 0) {
        let val = digits::eval_slice_cached::<P>(head, p_powers, eval_cache);
        if val <= *bound {
            return Some(val);
        }
    }

    if tail.iter().all(|&d| d == P::PRIME - 1)
        && let Some(first_nz) = head.iter().position(|&d| d != 0)
        && let Some((_, nonzero_tail)) = head.split_at_checked(first_nz)
        && let Some((&first_val, rest)) = nonzero_tail.split_first()
    {
        scratch.clear();
        scratch.resize(first_nz, 0);
        scratch.push(P::PRIME - first_val);
        for &d in rest {
            scratch.push((P::PRIME - 1) - d);
        }
        let val = digits::eval_slice_cached::<P>(scratch, p_powers, eval_cache);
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
    let bound_digits_len = digits::base_p_len::<P>(&bound, p_powers, p_big);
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
    let bound_digits_len = digits::base_p_len::<P>(&num_bound, p_powers, p_big);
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

/// Running common denominator and reusable buffers of one [`reconstruct_loop`].
struct Reconstruction<'a> {
    p_digits: &'a [Vec<u64>],
    p_powers: &'a [num_bigint::BigInt],
    p_big: &'a num_bigint::BigInt,
    bounds: &'a Bounds,
    common_den: num_bigint::BigInt,
    /// Factor of `common_den` recovered here, kept within `bounds.sub_bound`.
    extra_den: num_bigint::BigInt,
    /// Base-`P` digits of `common_den`.
    den_digits: Vec<u64>,
    /// Digits of the current column multiplied by `common_den`.
    u_digits: Vec<u64>,
    mul_scratch: Vec<u64>,
    next_den_digits: Vec<u64>,
    centered_scratch: Vec<u64>,
    eval_cache: digits::horner::EvalCache,
    rec_scratch: ReconstructScratch,
}

impl Reconstruction<'_> {
    /// Grows the denominator until column `col` reconstructs, trying `lazy_hint` once before a
    /// full reconstruction. `col_digits` is a scratch buffer with one slot per lifting step.
    fn probe_column<P: modular::PrimeSpec>(
        &mut self,
        col: usize,
        col_digits: &mut [u64],
        lazy_hint: &mut Option<&num_bigint::BigInt>,
    ) -> Option<()> {
        let prefix_len = self.bounds.prefix_len;
        let prefix_rows = self.p_digits.get(..prefix_len)?;
        let col_prefix = col_digits.get_mut(..prefix_len)?;
        if self.den_digits.len() <= 32 {
            if !digits::gather_col_digits_rev(prefix_rows, col, col_prefix) {
                return Some(());
            }
            let dst = self.u_digits.get_mut(..prefix_len)?;
            digits::mul_mod_pk::<P>(col_prefix, &self.den_digits, dst);
        } else {
            if !digits::gather_col_digits_le(prefix_rows, col, col_prefix) {
                return Some(());
            }
            self.scale_by_den::<P>(col_prefix)?;
        }
        if self.small_centered::<P>(prefix_len).is_some() {
            return Some(());
        }

        let sub_bound = &self.bounds.sub_bound;
        let hint = if self.common_den.is_one() {
            lazy_hint.take_if(|hint| **hint <= *sub_bound)
        } else {
            None
        };
        if let Some(hint) = hint {
            digits::gather_col_digits_le(prefix_rows, col, col_prefix);
            let hint_digits = digits::to_base_p::<P>(hint, self.p_big);
            let den_digits = mem::replace(&mut self.den_digits, hint_digits);
            self.scale_by_den::<P>(col_prefix)?;
            if self.small_centered::<P>(prefix_len).is_some() {
                self.common_den = hint.clone();
                self.extra_den = hint.clone();
                return Some(());
            }
            self.den_digits = den_digits;
        }
        if prefix_len < self.p_digits.len() || hint.is_some() {
            digits::gather_col_digits_le(self.p_digits, col, col_digits);
            self.scale_by_den::<P>(col_digits)?;
        }

        self.recover_fraction::<P>().map(|_| ())
    }

    /// Returns one column's numerator over the current common denominator, with the factor that
    /// denominator had to grow by, if any.
    fn solve_column<P: modular::PrimeSpec>(
        &mut self,
        col_digits: &[u64],
    ) -> Option<(num_bigint::BigInt, Option<num_bigint::BigInt>)> {
        let prefix_len = self.bounds.prefix_len;
        let col_prefix = col_digits.get(..prefix_len)?;
        if col_prefix.iter().all(|&d| d == 0) {
            return Some((num_bigint::BigInt::zero(), None));
        }
        self.scale_by_den::<P>(col_prefix)?;
        if let Some(centered) = self.small_centered::<P>(prefix_len) {
            return Some((centered, None));
        }
        if prefix_len < col_digits.len() {
            self.scale_by_den::<P>(col_digits)?;
            if let Some(centered) = self.small_centered::<P>(col_digits.len()) {
                return Some((centered, None));
            }
        }
        let (num, den) = self.recover_fraction::<P>()?;

        Some((num, Some(den)))
    }

    /// Sets the leading `u_digits` to `col_digits * common_den`, truncated to their length.
    #[inline]
    fn scale_by_den<P: modular::PrimeSpec>(&mut self, col_digits: &[u64]) -> Option<()> {
        digits::karatsuba::mul_mod_pk_le_into::<P>(
            col_digits,
            &self.den_digits,
            self.u_digits.get_mut(..col_digits.len())?,
            &mut self.mul_scratch,
        );
        Some(())
    }

    #[inline]
    fn small_centered<P: modular::PrimeSpec>(&mut self, len: usize) -> Option<num_bigint::BigInt> {
        try_small_centered_cached::<P>(
            self.u_digits.get(..len)?,
            &self.bounds.num_bound,
            self.bounds.bound_digits_len,
            self.p_powers,
            &mut self.centered_scratch,
            &mut self.eval_cache,
        )
    }

    /// Reconstructs `u_digits` as a bounded fraction and multiplies its denominator into
    /// `common_den`.
    fn recover_fraction<P: modular::PrimeSpec>(
        &mut self,
    ) -> Option<(num_bigint::BigInt, num_bigint::BigInt)> {
        let u = digits::eval_slice_cached::<P>(&self.u_digits, self.p_powers, &mut self.eval_cache);
        let (num, den) = reconstruct_bounded(
            &u,
            &self.bounds.modulus,
            &self.bounds.num_bound,
            &self.bounds.sub_bound,
            &mut self.rec_scratch,
        )?;
        self.extra_den *= &den;
        if self.extra_den > self.bounds.sub_bound {
            return None;
        }
        self.common_den *= &den;
        mul_den_digits_incremental_with_buf::<P>(
            &mut self.den_digits,
            &den,
            &mut self.next_den_digits,
            &mut self.mul_scratch,
            &mut self.rec_scratch.sub_digits,
        );

        Some((num, den))
    }
}

fn reconstruct_loop<P: modular::PrimeSpec>(
    unknowns: usize,
    p_digits: &[Vec<u64>],
    p_powers: &[num_bigint::BigInt],
    p_big: &num_bigint::BigInt,
    bounds: &Bounds,
    initial_den: num_bigint::BigInt,
    mut lazy_hint: Option<&num_bigint::BigInt>,
) -> Option<(Vec<num_bigint::BigInt>, num_bigint::BigInt)> {
    let k = p_digits.len();
    let mut state = Reconstruction {
        p_digits,
        p_powers,
        p_big,
        bounds,
        den_digits: digits::to_base_p::<P>(&initial_den, p_big),
        common_den: initial_den,
        extra_den: num_bigint::BigInt::one(),
        u_digits: vec![0; k],
        mul_scratch: Vec::new(),
        next_den_digits: Vec::new(),
        centered_scratch: Vec::with_capacity(bounds.bound_digits_len),
        eval_cache: digits::horner::EvalCache::default(),
        rec_scratch: ReconstructScratch::default(),
    };
    let mut col_le = vec![0_u64; k];

    // Fast probe on up to `PROBE_COORDS` spread-out coordinates before assembling all columns.
    let stride = (unknowns / PROBE_COORDS).max(1);
    for col in (0..unknowns).step_by(stride).take(PROBE_COORDS) {
        state.probe_column::<P>(col, &mut col_le, &mut lazy_hint)?;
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
                digits::gather_col_digits_le(p_digits, col, &mut col_le);
                &col_le
            }
        };
        let (num, step_den) = state.solve_column::<P>(col_digits)?;
        nums.push(num);
        step_dens.push(step_den);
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

    Some((nums, state.common_den))
}

fn mul_den_digits_incremental_with_buf<P: modular::PrimeSpec>(
    den_digits: &mut Vec<u64>,
    sub_den: &num_bigint::BigInt,
    next_digits: &mut Vec<u64>,
    mul_scratch: &mut Vec<u64>,
    sub_digits: &mut Vec<u64>,
) {
    debug_assert!(!sub_den.is_negative());
    if sub_den.is_one() || den_digits.is_empty() {
        return;
    }
    digits::to_base_p_into::<P>(sub_den, sub_digits);
    if sub_digits.is_empty() {
        den_digits.clear();
        return;
    }
    if let [1] = den_digits.as_slice() {
        mem::swap(den_digits, sub_digits);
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
        sub_digits,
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
    sc: &mut ReconstructScratch,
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

    rational::gcd::load_shifted_limbs(modulus.magnitude(), 0, &mut sc.r0);
    rational::gcd::load_shifted_limbs(residue.magnitude(), 0, &mut sc.r1);
    rational::gcd::load_shifted_limbs(num_bound.magnitude(), 0, &mut sc.bound_limbs);
    let bound_bits = rational::gcd::limbs_bit_len(&sc.bound_limbs);

    sc.t0.clear();
    sc.t1.clear();
    sc.t1.push(1_u64);
    let mut t1_neg = false;

    while rational::gcd::cmp_limbs(&sc.r1, &sc.bound_limbs) == Ordering::Greater {
        let r0_bits = rational::gcd::limbs_bit_len(&sc.r0);
        let r1_bits = rational::gcd::limbs_bit_len(&sc.r1);
        if r0_bits > 128
            && r0_bits.saturating_sub(r1_bits) <= 64
            && let Some(m) =
                rational::gcd::lehmer_cofactors_limbs_bounded(&sc.r0, &sc.r1, r0_bits, bound_bits)
        {
            if m.even {
                rational::gcd::fused_sub_mul_limbs(&sc.r0, m.a, &sc.r1, m.b, &mut sc.nr0);
                rational::gcd::fused_sub_mul_limbs(&sc.r1, m.d, &sc.r0, m.c, &mut sc.nr1);
                rational::gcd::fused_add_mul_limbs(&sc.t0, m.a, &sc.t1, m.b, &mut sc.nt0);
                rational::gcd::fused_add_mul_limbs(&sc.t1, m.d, &sc.t0, m.c, &mut sc.nt1);
            } else {
                rational::gcd::fused_sub_mul_limbs(&sc.r1, m.b, &sc.r0, m.a, &mut sc.nr0);
                rational::gcd::fused_sub_mul_limbs(&sc.r0, m.c, &sc.r1, m.d, &mut sc.nr1);
                rational::gcd::fused_add_mul_limbs(&sc.t1, m.b, &sc.t0, m.a, &mut sc.nt0);
                rational::gcd::fused_add_mul_limbs(&sc.t0, m.c, &sc.t1, m.d, &mut sc.nt1);
                t1_neg = !t1_neg;
            }
            debug_assert!(rational::gcd::cmp_limbs(&sc.nr1, &sc.bound_limbs) == Ordering::Greater);
            mem::swap(&mut sc.r0, &mut sc.nr0);
            mem::swap(&mut sc.r1, &mut sc.nr1);
            mem::swap(&mut sc.t0, &mut sc.nt0);
            mem::swap(&mut sc.t1, &mut sc.nt1);
        } else if r0_bits == r1_bits && rational::gcd::cmp_limbs(&sc.r0, &sc.r1) != Ordering::Less {
            rational::gcd::fused_sub_mul_limbs(&sc.r0, 1, &sc.r1, 1, &mut sc.nr1);
            rational::gcd::fused_add_mul_limbs(&sc.t0, 1, &sc.t1, 1, &mut sc.nt1);
            mem::swap(&mut sc.r0, &mut sc.r1);
            mem::swap(&mut sc.r1, &mut sc.nr1);
            mem::swap(&mut sc.t0, &mut sc.t1);
            mem::swap(&mut sc.t1, &mut sc.nt1);
            t1_neg = !t1_neg;
        } else {
            let r0_big = rational::gcd::limbs_to_biguint(&sc.r0);
            let r1_big = rational::gcd::limbs_to_biguint(&sc.r1);
            let q = &r0_big / &r1_big;
            let r2 = r0_big - &q * &r1_big;
            let t0_big = rational::gcd::limbs_to_biguint(&sc.t0);
            let t1_big = rational::gcd::limbs_to_biguint(&sc.t1);
            let t2 = t0_big + &q * &t1_big;
            mem::swap(&mut sc.r0, &mut sc.r1);
            rational::gcd::load_shifted_limbs(&r2, 0, &mut sc.r1);
            mem::swap(&mut sc.t0, &mut sc.t1);
            rational::gcd::load_shifted_limbs(&t2, 0, &mut sc.t1);
            t1_neg = !t1_neg;
        }
    }

    if sc.r1.is_empty() || sc.t1.is_empty() {
        return None;
    }
    let den_u = rational::gcd::limbs_to_biguint(&sc.t1);
    if den_u > *den_bound.magnitude() {
        return None;
    }
    let num_u = rational::gcd::limbs_to_biguint(&sc.r1);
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
    use crate::integer::MERSENNE_61;

    fn mul_den_digits_incremental<P: modular::PrimeSpec>(
        den_digits: &mut Vec<u64>,
        sub_den: &num_bigint::BigInt,
        next_digits: &mut Vec<u64>,
        mul_scratch: &mut Vec<u64>,
    ) {
        let mut sub_digits = Vec::new();
        super::mul_den_digits_incremental_with_buf::<P>(
            den_digits,
            sub_den,
            next_digits,
            mul_scratch,
            &mut sub_digits,
        );
    }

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
        let p_big = num_bigint::BigInt::from(MERSENNE_61);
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
                let got = super::reconstruct_bounded(
                    &residue,
                    &modulus,
                    &sym_bound,
                    &sym_bound,
                    &mut Default::default(),
                );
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
                super::reconstruct_bounded(
                    &near_third,
                    &modulus,
                    &sym_bound,
                    &sym_bound,
                    &mut Default::default()
                ),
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
                        &small_den_bound,
                        &mut Default::default()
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
            super::reconstruct_bounded(
                &num_bigint::BigInt::from(42_i64),
                &modulus,
                &bound,
                &bound,
                &mut Default::default()
            ),
            Some((num_bigint::BigInt::from(42_i64), one.clone()))
        );
        assert_eq!(
            super::reconstruct_bounded(
                &num_bigint::BigInt::zero(),
                &modulus,
                &bound,
                &bound,
                &mut Default::default()
            ),
            None
        );
        assert_eq!(
            super::reconstruct_bounded(
                &num_bigint::BigInt::from(-1_i64),
                &modulus,
                &bound,
                &bound,
                &mut Default::default()
            ),
            None
        );
        // residue == modulus reduces to 0 -> None.
        assert_eq!(
            super::reconstruct_bounded(&modulus, &modulus, &bound, &bound, &mut Default::default()),
            None
        );
        // residue > modulus with the same bit length (both small reduced residue and > bound).
        let hi_modulus = ((&one << 199_u32) * 3_u32) + 17_u64;
        let hi_bound = (&hi_modulus >> 1_u32).sqrt();
        let small_shifted = &hi_modulus + 42_u64;
        assert_eq!(small_shifted.bits(), hi_modulus.bits());
        assert_eq!(
            super::reconstruct_bounded(
                &small_shifted,
                &hi_modulus,
                &hi_bound,
                &hi_bound,
                &mut Default::default()
            ),
            Some((num_bigint::BigInt::from(42_i64), one.clone()))
        );
        let one_shifted = &hi_modulus + 1_u64;
        assert_eq!(one_shifted.bits(), hi_modulus.bits());
        assert_eq!(
            super::reconstruct_bounded(
                &one_shifted,
                &hi_modulus,
                &hi_bound,
                &hi_bound,
                &mut Default::default()
            ),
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
            super::reconstruct_bounded(
                &same_bits_shifted,
                &hi_modulus,
                &hi_bound,
                &hi_bound,
                &mut Default::default()
            ),
            euclid_reconstruct(&same_bits_shifted, &hi_modulus, &hi_bound, &hi_bound)
        );
        assert_eq!(
            super::reconstruct_bounded(
                &same_bits_shifted,
                &hi_modulus,
                &hi_bound,
                &hi_bound,
                &mut Default::default()
            ),
            Some((adjusted_num, big_den))
        );
        // residue > 2 * modulus.
        let wide_shifted = (&hi_modulus * 2_u32) + 42_u64;
        assert_eq!(
            super::reconstruct_bounded(
                &wide_shifted,
                &hi_modulus,
                &hi_bound,
                &hi_bound,
                &mut Default::default()
            ),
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
            mul_den_digits_incremental::<P>(
                &mut den_digits,
                factor,
                &mut next_digits,
                &mut mul_scratch,
            );
            let expected = digits::to_base_p::<P>(&common_den, &p_big);
            assert_eq!(den_digits, expected, "factor bits={}", factor.bits());
        }
        // Zero clears den_digits cleanly.
        mul_den_digits_incremental::<P>(
            &mut den_digits,
            &num_bigint::BigInt::zero(),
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

    fn check_nonmatching_lazy_hint_when_prefix_equals_k<P: modular::PrimeSpec>() {
        let p_big = num_bigint::BigInt::from(P::PRIME);
        let mut p_powers = vec![p_big.clone()];
        let k = 4_usize;
        let modulus = digits::modulus_pow(k, &mut p_powers);
        let bound = (&modulus >> 1_u32).sqrt();
        // Verify prefix_len == k for this configuration.
        let bound_digits_len = digits::base_p_len::<P>(&bound, &mut p_powers, &p_big);
        assert_eq!(bound_digits_len.saturating_add(2).min(k), k);

        // Choose hints <= bound that fail try_small_centered_cached for x[0] = 7/5:
        // (a) divisible by 5 so (7/5) * hint is an exact integer > bound, and
        // (b) non-divisible by 5 so (7/5) * hint mod P^4 is a large residue.
        let base_hint = (&bound * 4_u32) / 5_u32;
        let div5_hint = &base_hint - (&base_hint % 5_u32);
        let non_div5_hint = &div5_hint + 1_u32;
        assert!(div5_hint <= bound && (&div5_hint * 7_u32) / 5_u32 > bound);
        assert!(non_div5_hint <= bound && (&non_div5_hint % 5_u32) == num_bigint::BigInt::one());

        let num = num_bigint::BigInt::from(7_i64);
        let den = num_bigint::BigInt::from(5_i64);
        let inv5 = mod_inv(&den, &modulus).expect("5 invertible mod P^4");
        let residue = ((&num * &inv5) % &modulus + &modulus) % &modulus;
        let col_digits = digits::to_base_p::<P>(&residue, &p_big);
        let mut p_digits = vec![vec![0_u64]; k];
        for (step, &d) in col_digits.iter().enumerate() {
            if let Some(slot) = p_digits.get_mut(step).and_then(|row| row.first_mut()) {
                *slot = d;
            }
        }

        let got_baseline =
            super::reconstruct_scaled::<P>(1, &p_digits, &mut p_powers, &p_big, None)
                .expect("baseline reconstruction must succeed");
        assert_eq!(got_baseline, (vec![num], den));
        for hint in [&div5_hint, &non_div5_hint] {
            let got_with_hint =
                super::reconstruct_scaled::<P>(1, &p_digits, &mut p_powers, &p_big, Some(hint))
                    .expect("reconstruction with non-matching lazy_hint must succeed");
            assert_eq!(got_with_hint, got_baseline);
        }
    }

    #[test]
    fn reconstruct_scaled_recovers_after_failed_lazy_hint_when_prefix_equals_k() {
        check_nonmatching_lazy_hint_when_prefix_equals_k::<modular::PrimaryPrime>();
        check_nonmatching_lazy_hint_when_prefix_equals_k::<modular::SecondaryPrime>();
    }
}
