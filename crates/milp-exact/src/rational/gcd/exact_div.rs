//! Hensel/Jebelean exact multi-limb division (`dividend / divisor` when `divisor | dividend`).
//!
//! Computes the exact quotient word-by-word from the least-significant limbs using the Newton
//! inverse of the odd divisor modulo `2^64` (Tudor Jebelean 1993, "An algorithm for exact
//! division", *Journal of Symbolic Computation* 15(2):169-180). Only touches the lowest
//! `len(quotient)` limbs of both operands, avoiding trial quotients, normalization shifts, and
//! upper-limb multiplications when the quotient is shorter than the divisor.

use num_traits::{One as _, Zero as _};

use crate::integer;

/// Minimum quotient limb count to use Hensel exact division over `num_bigint` division.
const MIN_Q_LIMBS: usize = 2;

/// Maximum quotient limb count to run quadratic Hensel exact division before delegating to
/// `num_bigint`'s division.
const MAX_Q_LIMBS: usize = 512;

/// Reusable limb workspace for Hensel exact division.
#[derive(Clone, Debug, Default)]
pub(crate) struct ExactDivScratch {
    rem: Vec<u64>,
    div: Vec<u64>,
    quot: Vec<u64>,
}

impl ExactDivScratch {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            rem: Vec::new(),
            div: Vec::new(),
            quot: Vec::new(),
        }
    }
}

/// Computes exact `dividend / divisor` assuming `divisor > 0` divides `dividend` exactly.
///
/// Falls back cleanly to `dividend / divisor` outside the sweet spot where Hensel exact division
/// beats `num_bigint` division.
#[must_use]
pub(crate) fn exact_div_biguint(
    dividend: &num_bigint::BigUint,
    divisor: &num_bigint::BigUint,
    scratch: &mut ExactDivScratch,
) -> num_bigint::BigUint {
    if divisor.is_one() || dividend.is_zero() {
        return dividend.clone();
    }
    if divisor.is_zero() {
        return num_bigint::BigUint::zero();
    }
    if dividend == divisor {
        return num_bigint::BigUint::one();
    }
    let tz = divisor.trailing_zeros().unwrap_or(0);
    let n_bits = dividend.bits();
    let d_bits = divisor.bits();
    let q_bits = n_bits.saturating_sub(d_bits).saturating_add(1);
    let q_limbs = usize::try_from(q_bits.div_ceil(64)).unwrap_or(usize::MAX);
    if !(MIN_Q_LIMBS..=MAX_Q_LIMBS).contains(&q_limbs) {
        return dividend / divisor;
    }
    let d_odd_bits = d_bits.saturating_sub(tz);
    let d_odd_limbs = usize::try_from(d_odd_bits.div_ceil(64)).unwrap_or(usize::MAX);
    // Delegate to `num_bigint` only when both quotient and divisor are beyond the quadratic
    // Hensel sweet spot (where subquadratic division wins).
    if q_limbs > d_odd_limbs && d_odd_limbs > 320 {
        return dividend / divisor;
    }

    let g_cap = d_odd_limbs.min(q_limbs);
    load_low_shifted_limbs(dividend, tz, q_limbs, &mut scratch.rem);
    load_low_shifted_limbs(divisor, tz, g_cap, &mut scratch.div);
    let Some(&g0) = scratch.div.first() else {
        return dividend / divisor;
    };
    if g0 & 1 == 0 {
        return dividend / divisor;
    }
    let inv = integer::inv_mod_2_64(g0);
    scratch.quot.resize(q_limbs, 0);

    for i in 0..q_limbs {
        let Some(&r_i) = scratch.rem.get(i) else {
            break;
        };
        let q_i = r_i.wrapping_mul(inv);
        if let Some(q_slot) = scratch.quot.get_mut(i) {
            *q_slot = q_i;
        }
        if q_i == 0 {
            continue;
        }
        let q_u = u128::from(q_i);
        let rem_len = (q_limbs - i).min(g_cap);
        let mut borrow = 0_u128;
        if let (Some(rem_sl), Some(div_sl)) = (
            scratch.rem.get_mut(i..i + rem_len),
            scratch.div.get(..rem_len),
        ) {
            for (r_slot, &d_limb) in rem_sl.iter_mut().zip(div_sl) {
                let prod = q_u * u128::from(d_limb) + borrow;
                let sub_lo = prod as u64;
                borrow = prod >> 64;
                let (diff, b) = r_slot.overflowing_sub(sub_lo);
                *r_slot = diff;
                borrow += u128::from(b);
            }
        }
        if borrow != 0
            && let Some(tail) = scratch.rem.get_mut(i + rem_len..q_limbs)
        {
            for r_slot in tail {
                let sub_lo = borrow as u64;
                borrow >>= 64;
                let (diff, b) = r_slot.overflowing_sub(sub_lo);
                *r_slot = diff;
                borrow += u128::from(b);
                if borrow == 0 {
                    break;
                }
            }
        }
    }

    let q_used = scratch
        .quot
        .iter()
        .rposition(|&w| w != 0)
        .map_or(0, |idx| idx + 1);
    let out = super::limbs_to_biguint(scratch.quot.get(..q_used).unwrap_or(&[]));
    debug_assert_eq!(&out * divisor, *dividend);
    out
}

fn load_low_shifted_limbs(
    val: &num_bigint::BigUint,
    shift: u64,
    max_limbs: usize,
    out: &mut Vec<u64>,
) {
    out.clear();
    out.reserve(max_limbs);
    let word_shift = usize::try_from(shift / 64).unwrap_or(usize::MAX);
    let bit_shift = u32::try_from(shift % 64).unwrap_or(0);
    let mut digits = val.iter_u64_digits().skip(word_shift);
    if bit_shift == 0 {
        for _ in 0..max_limbs {
            out.push(digits.next().unwrap_or(0));
        }
    } else {
        let mut prev = digits.next().unwrap_or(0);
        let carry_shift = 64 - bit_shift;
        for _ in 0..max_limbs {
            let cur = digits.next().unwrap_or(0);
            out.push((prev >> bit_shift) | (cur << carry_shift));
            prev = cur;
        }
    }
}

#[cfg(test)]
mod tests {
    use num_traits::{One as _, Zero as _};

    #[test]
    fn exact_div_biguint_matches_division_across_shifts_and_shapes() {
        let mut scratch = super::ExactDivScratch::new();
        let one = num_bigint::BigUint::one();
        let shifts = [0_u32, 1, 7, 63, 64, 65, 130];
        let q_bits_list = [1_u32, 63, 64, 65, 128, 300, 1024, 4096, 8192];
        let d_bits_list = [1_u32, 63, 128, 512, 4096, 16_384, 23_500];
        for &s in &shifts {
            for &qb in &q_bits_list {
                let q = (&one << qb) - 123_457_u64.min((1_u64 << qb.min(20)) - 1) - 1_u64;
                let q = if q.is_zero() { one.clone() } else { q };
                for &db in &d_bits_list {
                    let d_odd = (&one << db) + 37_u64;
                    let d = d_odd << s;
                    let n = &q * &d;
                    let got = super::exact_div_biguint(&n, &d, &mut scratch);
                    assert_eq!(got, q, "shift={s} qb={qb} db={db}");
                }
            }
        }
    }
}
