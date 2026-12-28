//! Solution of integer systems by *p*-adic lifting.
//!
//! With a factorization of `A` modulo a prime `p`, each lifting step solves `A d = r (mod p)` for
//! the next base-`p` digits `d` of the solution and replaces the residual `r` by `(r - A d) / p`,
//! which stays about as small as the entries of `A`. After `k` steps the solution is known modulo
//! `p^k`. Once `p^k` exceeds twice the product of the numerator and denominator bounds, each value
//! is the unique small fraction with that residue, and Euclid's algorithm finds it.
//!
//! The number of steps needed is only bounded in advance, so reconstruction is attempted at
//! growing intervals and every candidate is checked against the system in exact arithmetic. A
//! wrong guess costs time and never correctness.
//!
//! A prime that divides the determinant yields no factorization. Two primes are tried, `2^61 - 1`
//! and `2^61 - 31`; when both fail, or the bound on the number of steps is hit, the caller falls
//! back to elimination. Failures are therefore plain `None`s here, and the only error is
//! [`Error::Cancelled`].
//!
//! All buffers whose size depends on the system or on the number of digits are heap-allocated and
//! reused across steps.
//!
//! # References
//!
//! - J. D. Dixon (1982), "Exact solution of linear equations using *p*-adic expansions",
//!   *Numerische Mathematik* 40(1):137-141.

mod bound;
mod euclid;
mod evaluate;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod factor;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod field;
mod lift;
mod reconstruct;
mod residual;

use num_bigint::BigInt;

use self::factor::Factor;
pub(super) use self::factor::Side;
use self::field::Prime31;
use super::matrix::Matrix;
use super::solution::ScaledSolution;
use super::{Error, Options};
use crate::integer::Mersenne61;

/// One system to lift.
#[derive(Clone, Copy)]
pub(super) struct Problem<'a> {
    /// The matrix, already transposed when solving with [`Side::Transposed`].
    pub(super) matrix: &'a Matrix,
    pub(super) constants: &'a [BigInt],
    /// A guess at a multiple of the solution's denominator; a good one halves the steps needed.
    pub(super) hint: Option<&'a BigInt>,
}

/// A factorization modulo the first prime that does not divide the determinant.
pub(super) enum Factorization {
    First(Factor<Mersenne61>),
    Second(Factor<Prime31>),
}

impl Factorization {
    /// Factors `matrix`, or returns `None` when it is singular modulo both primes.
    pub(super) fn new(matrix: &Matrix, options: &mut Options<'_>) -> Result<Option<Self>, Error> {
        if let Some(factor) = Factor::new(matrix, options)? {
            return Ok(Some(Self::First(factor)));
        }
        Ok(Factor::new(matrix, options)?.map(Self::Second))
    }

    /// Lifts and verifies the solution of `problem`, or returns `None` when the step bound is hit.
    pub(super) fn lift(
        &self,
        side: Side,
        problem: &Problem<'_>,
        options: &mut Options<'_>,
    ) -> Result<Option<ScaledSolution>, Error> {
        match self {
            Self::First(factor) => lift::lift(factor, side, problem, options),
            Self::Second(factor) => lift::lift(factor, side, problem, options),
        }
    }
}

#[cfg(test)]
mod tests;
