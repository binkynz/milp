//! The two prime fields used for lifting.
//!
//! Both primes have the form `2^61 - c` with a small `c`. Since `2^61 == c`, the bits above the low
//! 61 fold back with one small multiplication, and the same folds yield quotients without a
//! hardware division.

use std::ops::{Mul, Neg, Sub};

use num_bigint::BigInt;

use crate::integer::{Mersenne61, word};

/// Bits in one digit.
pub(super) const DIGIT_BITS: u32 = 61;

/// Low bits kept by one fold.
pub(super) const DIGIT_MASK: u64 = (1 << DIGIT_BITS) - 1;

/// Residues modulo a prime `2^61 - c`.
pub(crate) trait Field:
    Copy + PartialEq + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// The offset `c`, which is at most `31`.
    const COMPLEMENT: u64;
    /// The prime.
    const MODULUS: u64 = (1 << DIGIT_BITS) - Self::COMPLEMENT;
    /// Residue of zero.
    const ZERO: Self;
    /// Residue of one.
    const ONE: Self;

    /// Wraps a representative below the prime.
    fn from_reduced(value: u64) -> Self;

    /// The representative in `[0, p)`.
    fn value(self) -> u64;

    /// Divides by the prime, returning the quotient and the residue.
    fn div_rem(value: u128) -> (u128, Self) {
        let mask = u128::from(DIGIT_MASK);
        let complement = u128::from(Self::COMPLEMENT);
        // `value == quotient * 2^61 + rest == quotient * p + (c * quotient + rest)`. The first
        // fold leaves less than `2^73`, the second less than `2^61 + 2^17`, below `2 p`.
        let first = value >> DIGIT_BITS;
        let folded = (value & mask) + complement * first;
        let second = folded >> DIGIT_BITS;
        let rest = word::low((folded & mask) + complement * second);
        let (last, rest) = match rest.checked_sub(Self::MODULUS) {
            Some(rest) => (1, rest),
            None => (0, rest),
        };
        (first + second + last, Self::from_reduced(rest))
    }

    /// Reduces an unsigned double word.
    fn reduce(value: u128) -> Self {
        Self::div_rem(value).1
    }

    /// Reduces a signed double word.
    fn from_i128(value: i128) -> Self {
        let residue = Self::reduce(value.unsigned_abs());
        if value < 0 { -residue } else { residue }
    }

    /// Reduces an integer of any size.
    fn from_bigint(value: &BigInt) -> Self {
        let limbs = value.iter_u64_digits().rev();
        let residue = limbs.fold(Self::ZERO, |high, limb| {
            Self::reduce(word::join(limb, high.value()))
        });
        if *value < BigInt::ZERO {
            -residue
        } else {
            residue
        }
    }

    /// The inverse, or `None` for zero.
    fn inverse(self) -> Option<Self> {
        if self == Self::ZERO {
            return None;
        }
        // Fermat: `a^(p - 2) == a^-1`.
        let mut power = Self::ONE;
        let mut square = self;
        let mut exponent = Self::MODULUS - 2;
        while exponent > 0 {
            if exponent & 1 == 1 {
                power = power * square;
            }
            square = square * square;
            exponent >>= 1;
        }
        Some(power)
    }
}

impl Field for Mersenne61 {
    const COMPLEMENT: u64 = 1;
    const ZERO: Self = Self::ZERO;
    const ONE: Self = Self::ONE;

    fn from_reduced(value: u64) -> Self {
        Self::new(value)
    }

    fn value(self) -> u64 {
        self.value()
    }
}

/// A residue modulo `2^61 - 31`, always stored in `[0, 2^61 - 31)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Prime31(u64);

impl Field for Prime31 {
    const COMPLEMENT: u64 = 31;
    const ZERO: Self = Self(0);
    const ONE: Self = Self(1);

    fn from_reduced(value: u64) -> Self {
        Self(value)
    }

    fn value(self) -> u64 {
        self.0
    }
}

impl Neg for Prime31 {
    type Output = Self;

    fn neg(self) -> Self {
        Self::ZERO - self
    }
}

impl Sub for Prime31 {
    type Output = Self;

    fn sub(self, other: Self) -> Self {
        Self(match self.0.checked_sub(other.0) {
            Some(difference) => difference,
            None => self.0 + Self::MODULUS - other.0,
        })
    }
}

impl Mul for Prime31 {
    type Output = Self;

    fn mul(self, other: Self) -> Self {
        Self::reduce(u128::from(self.0) * u128::from(other.0))
    }
}
