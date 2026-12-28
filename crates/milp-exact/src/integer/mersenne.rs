//! Arithmetic modulo the Mersenne prime `2^61 - 1`.
//!
//! Because `2^61 == 1` modulo the prime, bits above the low 61 fold back by addition and no
//! reduction needs a division. Residues serve as cheap necessary conditions: unequal residues prove
//! two integers differ, while equal residues prove nothing.

use std::ops::{Add, Mul, Neg, Sub};

use super::word;

/// A residue modulo `2^61 - 1`, always stored in `[0, 2^61 - 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Mersenne61(u64);

impl Mersenne61 {
    /// The prime `2^61 - 1`.
    pub const MODULUS: u64 = (1 << 61) - 1;
    /// Residue of zero.
    pub const ZERO: Self = Self(0);
    /// Residue of one.
    pub const ONE: Self = Self(1);
    /// Weight of one limb: `2^64 == 2^3`.
    const LIMB: Self = Self(8);

    /// Reduces `value`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        let folded = (value & Self::MODULUS) + (value >> 61);
        if folded >= Self::MODULUS {
            Self(folded - Self::MODULUS)
        } else {
            Self(folded)
        }
    }

    /// Reduces the unsigned integer with little-endian `limbs`.
    #[must_use]
    pub fn from_limbs(limbs: &[u64]) -> Self {
        limbs.iter().rev().fold(Self::ZERO, |residue, &limb| {
            residue * Self::LIMB + Self::new(limb)
        })
    }

    /// The representative in `[0, 2^61 - 1)`.
    #[must_use]
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Reduces a product of two residues, which is below `2^122`.
    fn reduce(product: u128) -> Self {
        Self::new((word::low(product) & Self::MODULUS) + word::low(product >> 61))
    }
}

impl Add for Mersenne61 {
    type Output = Self;

    fn add(self, other: Self) -> Self {
        Self::new(self.0 + other.0)
    }
}

impl Neg for Mersenne61 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(Self::MODULUS - self.0)
    }
}

impl Sub for Mersenne61 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }
}

impl Mul for Mersenne61 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::reduce(u128::from(self.0) * u128::from(other.0))
    }
}
