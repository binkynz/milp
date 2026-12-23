//! Division-free base-`P` to binary conversion in radix `2^61` with lazily carried slots.
//!
//! With `P = 2^61 - c`, one Horner step `v * P + d` maps slot `i` to `s[i - 1] - c * s[i]` (slot
//! `-1` holds `d`), so each step costs one subtract-and-scale per slot and no word products or
//! divisions. Slots are carried back into `[0, 2^61)` every few steps.

use num_traits::Zero as _;

use super::modular;

/// Largest digit run converted here; longer runs are split by the binary-splitting caller.
pub(super) const LEAF: usize = 512;

const SLOT_MASK: i128 = modular::MASK61 as i128;
const STACK_SLOTS: usize = LEAF + 64;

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

/// Evaluates `sum_i digits[i] * (2^61 - 1)^i` in a stack-allocated radix-`2^61` buffer with zero
/// multiplies and lazy carries every 60 steps.
fn eval_mersenne(digits: &[u64], buf: &mut [i128; STACK_SLOTS]) -> usize {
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

#[cfg(test)]
mod tests {
    use num_traits::Zero as _;

    use crate::dixon::{digits, modular};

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
        if digits.len() <= super::LEAF {
            assert_eq!(super::eval::<P>(digits), want, "leaf {digits:?}");
        }
        assert_eq!(
            digits::eval_slice::<P>(digits, p_powers),
            want,
            "split {}",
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
        // word packing, the leaf size, and the binary-splitting midpoints.
        for len in (1..=130).chain([255, 256, 257, 511, 512, 513, 1_023, 1_024, 1_025, 2_049]) {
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
            check::<modular::PrimaryPrime>(&reduced(modular::PRIME), &p1);
            check::<modular::SecondaryPrime>(&reduced(modular::SECONDARY_PRIME), &p2);
        }
    }
}
