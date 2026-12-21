//! P-adic rational reconstruction with common-denominator scaling and asymmetric hint seeding.
//!
//! Follows Paul S. Wang (1981), "A p-adic algorithm for univariate partial fractions", Proc.
//! SYMSAC '81, ACM, pp. 212-217, and John D. Dixon (1982), "Exact solution of linear equations
//! using p-adic expansions", Numerische Mathematik 40(1):137-141, using an 8-coordinate probe,
//! dual denominator hint seeding, and prefix-truncated multiplication before exact row checks.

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
        common_den *= sub_den;
        den_digits = digits::to_base_p::<P>(&common_den, p_big);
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
        den_digits = digits::to_base_p::<P>(&common_den, p_big);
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

const LEHMER_LIMIT: u128 = 1_u128 << 61;

// Asymmetric Wang rational reconstruction: finds `(num, den)` with `|num| <= num_bound`,
// `0 < den <= den_bound`, and `num ≡ residue * den (mod modulus)`.
pub(super) fn reconstruct_bounded(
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
        if let Some(m) = lehmer_cofactors(&r0, &r1, num_bound) {
            let (nr0, nr1, nt0, nt1) = if m.even {
                (
                    &r0 * m.a - &r1 * m.b,
                    &r1 * m.d - &r0 * m.c,
                    &t0 * m.a - &t1 * m.b,
                    &t1 * m.d - &t0 * m.c,
                )
            } else {
                (
                    &r1 * m.b - &r0 * m.a,
                    &r0 * m.c - &r1 * m.d,
                    &t1 * m.b - &t0 * m.a,
                    &t0 * m.c - &t1 * m.d,
                )
            };
            r0 = nr0;
            r1 = nr1;
            t0 = nt0;
            t1 = nt1;
            debug_assert!(r1 > *num_bound);
        } else {
            let q = &r0 / &r1;
            let r2 = r0 - &q * &r1;
            let t2 = t0 - &q * &t1;
            r0 = r1;
            r1 = r2;
            t0 = t1;
            t1 = t2;
        }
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

fn lehmer_cofactors(
    r0: &num_bigint::BigInt,
    r1: &num_bigint::BigInt,
    bound: &num_bigint::BigInt,
) -> Option<rational::gcd::LehmerMatrix> {
    let bits = r0.bits();
    if bits <= 64 {
        return None;
    }
    let shift = bits - 62;
    let mut u = shift_right_u64(r0, shift);
    let mut v = shift_right_u64(r1, shift);
    let b_ceil = if bound.bits() <= shift {
        1_u64
    } else {
        shift_right_u64(bound, shift).saturating_add(1)
    };
    if v <= b_ceil {
        return None;
    }

    let (mut a, mut b, mut c, mut d) = (1_u64, 0_u64, 0_u64, 1_u64);
    let mut even = true;
    let mut steps = 0_u32;

    loop {
        let (q_lo, q_hi) = if even {
            if u < b || v <= c {
                break;
            }
            ((u - b) / (v + d), (u + a) / (v - c))
        } else {
            if u < a || v <= d {
                break;
            }
            ((u - a) / (v + c), (u + b) / (v - d))
        };
        if q_lo != q_hi || q_lo == 0 {
            break;
        }
        let q = q_lo;
        let na = u128::from(a) + u128::from(q) * u128::from(c);
        let nb = u128::from(b) + u128::from(q) * u128::from(d);
        if na >= LEHMER_LIMIT || nb >= LEHMER_LIMIT {
            break;
        }
        let na = na as u64;
        let nb = nb as u64;
        let nu = u - q * v;
        let min_rem = if even { nb } else { na };
        if nu <= min_rem.saturating_add(b_ceil) {
            break;
        }
        a = c;
        b = d;
        c = na;
        d = nb;
        u = v;
        v = nu;
        even = !even;
        steps += 1;
    }

    (steps > 0).then_some(rational::gcd::LehmerMatrix { a, b, c, d, even })
}
