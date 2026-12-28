//! Solutions over a common denominator.

use num_bigint::BigInt;

use crate::rational::Rational;
use crate::rational::gcd::gcd;

/// A solution with the elimination work it took.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct SolveResult<T> {
    /// The exact solution.
    pub solution: T,
    /// Word operations spent in sparse elimination, `0` when lifting succeeded.
    pub markowitz_ops: u64,
}

/// Rational values stored as integer numerators over their least common denominator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledSolution {
    numerators: Vec<BigInt>,
    denominator: BigInt,
}

impl ScaledSolution {
    /// Stores numerators over `denominator`, which must be the positive least common denominator.
    pub(super) fn new(numerators: Vec<BigInt>, denominator: BigInt) -> Self {
        Self {
            numerators,
            denominator,
        }
    }

    /// Cancels the factor shared by `numerators` and any positive common `denominator`.
    pub(super) fn reduce(mut numerators: Vec<BigInt>, mut denominator: BigInt) -> Self {
        let one = BigInt::from(1);
        let mut common = denominator.clone();
        for numerator in &numerators {
            if common == one {
                break;
            }
            common = gcd(&common, numerator);
        }
        if common != one {
            denominator /= &common;
            for numerator in &mut numerators {
                *numerator /= &common;
            }
        }
        Self::new(numerators, denominator)
    }

    /// Brings `values` over their least common denominator.
    pub(super) fn from_rationals(values: &[Rational]) -> Self {
        let denominator = values.iter().fold(BigInt::from(1), |common, value| {
            lcm(common, &value.denominator())
        });
        let numerators = values
            .iter()
            .map(|value| &*value.numerator() * (&denominator / &*value.denominator()))
            .collect();
        Self::new(numerators, denominator)
    }

    /// Numerators in the order of the unknowns.
    #[must_use]
    pub fn numerators(&self) -> &[BigInt] {
        &self.numerators
    }

    /// The positive common denominator.
    #[must_use]
    pub const fn denominator(&self) -> &BigInt {
        &self.denominator
    }

    /// The numerators and the denominator.
    #[must_use]
    pub fn into_parts(self) -> (Vec<BigInt>, BigInt) {
        (self.numerators, self.denominator)
    }

    /// The values in lowest terms.
    #[must_use]
    pub fn to_rationals(&self) -> Vec<Rational> {
        self.numerators
            .iter()
            .map(|numerator| Rational::reduce(numerator.clone(), self.denominator.clone()))
            .collect()
    }
}

/// Solutions of a system and of its transpose.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ScaledPair {
    /// Solution of `A x = b`.
    pub primal: ScaledSolution,
    /// Solution of `A^T y = c`.
    pub dual: ScaledSolution,
}

/// Least common multiple of two positive integers.
pub(super) fn lcm(first: BigInt, second: &BigInt) -> BigInt {
    if first == *second {
        return first;
    }
    let common = gcd(&first, second);
    first * (second / common)
}
