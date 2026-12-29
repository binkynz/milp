//! Conversion of base-`p` digits to integers.
//!
//! In radix `2^61`, multiplying by `p = 2^61 - c` and adding a digit maps slot `i` to
//! `s[i - 1] - c * s[i]`, with the digit entering at the bottom. One Horner step thus needs no word
//! products or divisions, and signed double-word slots absorb many steps before their carries must
//! be resolved. Longer runs of digits split in two and combine with one multiplication by a cached
//! power of `p`.

use std::marker::PhantomData;

use num_bigint::BigInt;

use super::field::{DIGIT_BITS, DIGIT_MASK, Field};
use crate::integer::word;
use crate::rational::gcd::from_limbs;

/// Digits converted by Horner steps alone.
pub(super) const LEAF: usize = 128;

/// Reusable buffers and powers of the prime.
pub(super) struct Evaluator<F> {
    /// Radix-`2^61` slots.
    slots: Vec<i128>,
    /// The packed result.
    limbs: Vec<u64>,
    /// `p^(LEAF * 2^i)`.
    powers: Vec<BigInt>,
    field: PhantomData<F>,
}

impl<F: Field> Evaluator<F> {
    /// Horner steps between carries. A step grows slots by a factor of at most `c + 1`, a power of
    /// two, so slots that start below `2^61` stay below `2^122`.
    const CARRY_INTERVAL: u16 = {
        let interval = 60 / (F::COMPLEMENT + 1).ilog2();
        let [b0, b1, ..] = interval.to_le_bytes();
        u16::from_le_bytes([b0, b1])
    };

    pub(super) fn new() -> Self {
        Self {
            slots: Vec::new(),
            limbs: Vec::new(),
            powers: Vec::new(),
            field: PhantomData,
        }
    }

    /// The value of little-endian base-`p` `digits`.
    pub(super) fn evaluate(&mut self, digits: &[F]) -> BigInt {
        let mut level = 0;
        while LEAF << (level + 1) < digits.len() {
            level += 1;
        }
        // At most `LEAF` digits have no upper part.
        match digits.split_at_checked(LEAF << level) {
            Some((low, high)) if !high.is_empty() => {
                let high = self.evaluate(high) * self.power(level);
                high + self.evaluate(low)
            }
            _ => self.horner(digits),
        }
    }

    /// `p^(LEAF * 2^level)`.
    fn power(&mut self, level: usize) -> &BigInt {
        while self.powers.len() <= level {
            let next = match self.powers.last() {
                Some(last) => last * last,
                None => (0..LEAF).fold(BigInt::from(1), |power, _| power * F::MODULUS),
            };
            self.powers.push(next);
        }
        self.powers.get(level).unwrap_or(&BigInt::ZERO)
    }

    fn horner(&mut self, digits: &[F]) -> BigInt {
        let complement = i128::from(F::COMPLEMENT);
        self.slots.clear();
        for block in digits.rchunks(usize::from(Self::CARRY_INTERVAL)) {
            for digit in block.iter().rev() {
                let mut below = i128::from(digit.value());
                for slot in &mut self.slots {
                    (*slot, below) = (below - complement * *slot, *slot);
                }
                self.slots.push(below);
            }
            self.carry();
        }
        self.pack()
    }

    /// Brings every slot back into `[0, 2^61)` and drops high zeros.
    fn carry(&mut self) {
        let mask = i128::from(DIGIT_MASK);
        let mut carry = 0;
        for slot in &mut self.slots {
            let total = *slot + carry;
            *slot = total & mask;
            carry = total >> DIGIT_BITS;
        }
        // The value so far is a sum of non-negative digits, so the carry is not negative.
        while carry > 0 {
            self.slots.push(carry & mask);
            carry >>= DIGIT_BITS;
        }
        while self.slots.last() == Some(&0) {
            self.slots.pop();
        }
    }

    /// Repacks the carried slots into words.
    fn pack(&mut self) -> BigInt {
        self.limbs.clear();
        let mut pending = 0_u128;
        let mut bits = 0;
        for &slot in &self.slots {
            pending |= word::to_bits(slot) << bits;
            bits += DIGIT_BITS;
            if bits >= word::BITS {
                self.limbs.push(word::low(pending));
                pending >>= word::BITS;
                bits -= word::BITS;
            }
        }
        self.limbs.push(word::low(pending));
        BigInt::from(from_limbs(&self.limbs))
    }
}
