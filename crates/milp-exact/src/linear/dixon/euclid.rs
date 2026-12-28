//! Recovery of a fraction from its residue.
//!
//! Euclid's algorithm on the modulus and the residue `u` produces remainders `r` with cofactors
//! `t` such that `r == t * u` modulo the modulus. The first remainder within the numerator bound
//! belongs to the smallest possible denominator, so the fraction comes out in lowest terms. When
//! twice the product of the bounds is at most the modulus, no other fraction within them has the
//! same residue.
//!
//! Remainders and cofactors are advanced in word-sized batches by the kernels of the greatest
//! common divisor. Signs of the cofactors alternate, so only magnitudes are stored.
//!
//! # References
//!
//! - P. S. Wang (1981), "A *p*-adic algorithm for univariate partial fractions", *Proceedings of
//!   the ACM Symposium on Symbolic and Algebraic Computation*, 212-217.
//! - D. H. Lehmer (1938), "Euclid's algorithm for large numbers", *The American Mathematical
//!   Monthly* 45(4):227-233.

use std::cmp::Ordering;
use std::mem;

use num_bigint::{BigInt, BigUint};

use crate::rational::gcd::{cofactors, from_limbs};
use crate::wide::gcd::combine;
use crate::wide::limb;

/// Reusable buffers, all of the same length during a run.
#[derive(Default)]
pub(super) struct Euclid {
    /// The last two remainders, in descending order.
    larger: Vec<u64>,
    smaller: Vec<u64>,
    /// Magnitudes of their cofactors, in ascending order.
    previous: Vec<u64>,
    current: Vec<u64>,
    quotient: Vec<u64>,
    product: Vec<u64>,
}

impl Euclid {
    /// Finds `(numerator, denominator)` with `numerator == denominator * residue` modulo `modulus`,
    /// `|numerator| <= numerator_bound`, and `0 < denominator <= denominator_bound`.
    ///
    /// Requires `residue < modulus`.
    pub(super) fn fraction(
        &mut self,
        residue: &BigUint,
        modulus: &BigUint,
        numerator_bound: &BigUint,
        denominator_bound: &BigUint,
    ) -> Option<(BigInt, BigInt)> {
        let bound = numerator_bound.to_u64_digits();
        // A batch divides the larger remainder by less than `2^63`, so above this length it cannot
        // skip past the first remainder within the bound.
        let batched = limb::bit_length(&bound) + 64;
        let negative = self.run(residue, modulus, &bound, batched)?;

        let denominator = from_limbs(&self.current);
        if denominator > *denominator_bound {
            return None;
        }
        let numerator = BigInt::from(from_limbs(&self.smaller));
        let numerator = if negative { -numerator } else { numerator };
        Some((numerator, BigInt::from(denominator)))
    }

    /// Runs until the smaller remainder is within `bound`; returns whether its cofactor is
    /// negative.
    fn run(
        &mut self,
        residue: &BigUint,
        modulus: &BigUint,
        bound: &[u64],
        batched: u32,
    ) -> Option<bool> {
        load(&mut self.larger, modulus);
        // Long division needs a spare limb. Cofactors never exceed the modulus.
        let length = self.larger.len() + 1;
        self.larger.resize(length, 0);
        load(&mut self.smaller, residue);
        self.smaller.resize(length, 0);
        for (buffer, value) in [(&mut self.previous, 0), (&mut self.current, 1)] {
            buffer.clear();
            buffer.push(value);
            buffer.resize(length, 0);
        }

        let mut negative = false;
        while limb::compare(&self.smaller, bound) == Ordering::Greater {
            let used = limb::significant(&self.larger);
            let rows = if used >= 3 && limb::bit_length(&self.larger) >= batched {
                cofactors(&self.larger, &self.smaller, used)
            } else {
                None
            };
            if let Some(rows) = rows {
                combine(&mut self.larger, &mut self.smaller, used, &rows);
                let used = limb::significant(&self.current) + 1;
                let magnitudes = rows.map(|row| row.map(i64::abs));
                combine(&mut self.previous, &mut self.current, used, &magnitudes);
                // The last entry is negative after an odd number of steps.
                let [_, [_, last]] = rows;
                negative ^= last < 0;
            } else {
                self.divide()?;
                negative = !negative;
            }
        }
        Some(negative)
    }

    /// Performs one step of Euclid's algorithm.
    fn divide(&mut self) -> Option<()> {
        let length = self.larger.len();
        self.quotient.clear();
        self.quotient.resize(length, 0);
        limb::divide(&mut self.larger, &mut self.smaller, &mut self.quotient)?;
        mem::swap(&mut self.larger, &mut self.smaller);

        self.product.clear();
        self.product.resize(length, 0);
        let factors = (limb::trim(&self.quotient), limb::trim(&self.current));
        limb::multiply(&mut self.product, factors.0, factors.1);
        limb::add_assign(&mut self.previous, &self.product);
        mem::swap(&mut self.previous, &mut self.current);
        Some(())
    }
}

/// Replaces `limbs` by the limbs of `value`.
fn load(limbs: &mut Vec<u64>, value: &BigUint) {
    limbs.clear();
    limbs.extend(value.iter_u64_digits());
}
