//! Arithmetic modulo the Mersenne prime `2^61 - 1`, where a carry out of the low 61 bits adds back
//! in as one, so no reduction needs a division.

/// Bit width of [`MERSENNE_61`].
pub(crate) const PRIME_BITS: u32 = 61;

/// Mersenne prime `2^61 - 1` used for division-free modular checks and contradiction screening.
pub const MERSENNE_61: u64 = (1_u64 << PRIME_BITS) - 1;

/// The low [`PRIME_BITS`] bits of a double word.
pub(crate) const MASK61: u128 = MERSENNE_61 as u128;

/// Returns `(a * b) mod (2^61 - 1)` for residues `a, b < 2^61 - 1` without hardware division.
#[inline]
pub fn mul_mod_mersenne(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    let low = (product as u64) & MERSENNE_61;
    let high = (product >> PRIME_BITS) as u64;
    let sum = low + high;
    let folded = (sum & MERSENNE_61) + (sum >> PRIME_BITS);
    if folded >= MERSENNE_61 {
        folded - MERSENNE_61
    } else {
        folded
    }
}

/// Returns the residue modulo `2^61 - 1` of the integer with the little-endian magnitude `limbs`,
/// negated if `is_negative`.
#[inline]
pub(crate) fn residue<'a>(
    limbs: impl DoubleEndedIterator<Item = &'a u64>,
    is_negative: bool,
) -> u64 {
    let mut acc = 0_u128;
    for &limb in limbs.rev() {
        // `2^64 mod (2^61 - 1) == 2^3`.
        acc = (acc << 3) + u128::from(limb);
        acc = (acc & MASK61) + (acc >> PRIME_BITS);
    }
    acc = (acc & MASK61) + (acc >> PRIME_BITS);
    let rest = if acc >= MASK61 {
        (acc - MASK61) as u64
    } else {
        acc as u64
    };
    if is_negative && rest != 0 {
        MERSENNE_61 - rest
    } else {
        rest
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use crate::integer::{MERSENNE_61, mersenne, mul_mod_mersenne};

    #[test]
    fn products_of_the_largest_residues_stay_reduced() {
        let most = MERSENNE_61 - 1;

        assert_eq!(mul_mod_mersenne(most, most), 1);
        assert_eq!(mul_mod_mersenne(most, 1), most);
        assert_eq!(mul_mod_mersenne(most, 0), 0);
        assert_eq!(mersenne::residue([MERSENNE_61].iter(), false), 0);
        assert_eq!(mersenne::residue([MERSENNE_61].iter(), true), 0);
    }

    proptest! {
        #[test]
        fn folding_agrees_with_division(
            a in 0..MERSENNE_61,
            b in 0..MERSENNE_61,
            limbs in any::<[u64; 2]>(),
        ) {
            let prime = u128::from(MERSENNE_61);
            let product = u128::from(a) * u128::from(b) % prime;
            prop_assert_eq!(u128::from(mul_mod_mersenne(a, b)), product);

            let value = u128::from(limbs[0]) | (u128::from(limbs[1]) << 64);
            let rest = value % prime;
            prop_assert_eq!(u128::from(mersenne::residue(limbs.iter(), false)), rest);
            let negated = (prime - rest) % prime;
            prop_assert_eq!(u128::from(mersenne::residue(limbs.iter(), true)), negated);
        }
    }
}
