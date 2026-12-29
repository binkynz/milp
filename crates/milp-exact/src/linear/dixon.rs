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

mod euclid;
mod evaluate;
mod factor;
mod field;
mod lift;
mod reconstruct;

use num_bigint::BigInt;

use self::factor::Factor;
pub(super) use self::factor::Side;
use self::field::Prime31;
use super::matrix::Matrix;
use super::{Error, Options, ScaledSolution};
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

use num_bigint::BigUint;

use self::field::{DIGIT_BITS, Field};

/// Most digits to store, over all unknowns.
const MAX_DIGITS: usize = 1 << 25;

/// Range that [`MAX_DIGITS`] is clamped to per unknown, trading memory against giving up on very
/// large systems and quadratic work on tiny ones with huge solutions.
const STEP_CAP: (usize, usize) = (1_024, 8_192);

/// Steps after which the solution is determined, capped to keep memory and work reasonable.
pub(super) fn max_steps<F: Field>(matrix: &Matrix, constants: &[BigInt]) -> usize {
    let dimension = matrix.dimension();
    let mut column_squares = vec![BigUint::ZERO; dimension];
    let mut row_bits = 0_u64;
    for row in matrix.rows() {
        let mut row_square = BigUint::ZERO;
        let mut add = |column: usize, square: &BigUint| {
            row_square += square;
            if let Some(total) = column_squares.get_mut(column) {
                *total += square;
            }
        };
        for &(column, value) in row.narrow() {
            let magnitude = u128::from(value.unsigned_abs());
            add(column, &BigUint::from(magnitude * magnitude));
        }
        for (column, value) in row.wide() {
            add(*column, &(value.magnitude() * value.magnitude()));
        }
        row_bits = row_bits.saturating_add(row_square.bits());
    }
    let column_bits = column_squares
        .iter()
        .map(BigUint::bits)
        .fold(0, u64::saturating_add);
    let total: BigUint = constants.iter().map(BigInt::magnitude).sum();

    // The square of the bound is below `2^squared`. Reconstruction needs `p^k > 2 * bound^2`, and
    // each digit contributes more than `DIGIT_BITS - 1` bits.
    let squared = row_bits
        .min(column_bits)
        .saturating_add(total.bits().saturating_mul(2));
    let needed = (squared + 2).div_ceil(u64::from(DIGIT_BITS) - 1);
    let (low, high) = STEP_CAP;
    let cap = (MAX_DIGITS / dimension.max(1)).clamp(low, high);
    debug_assert!(F::MODULUS > 1 << (DIGIT_BITS - 1));
    match usize::try_from(needed) {
        Ok(needed) => needed.min(cap),
        Err(_) => cap,
    }
}

use std::mem;

use num_integer::Integer as _;

use crate::linear::matrix::Row;

/// The exact residual of every equation.
pub(super) struct Residuals {
    values: Vec<Residual>,
}

enum Residual {
    Narrow(i128),
    Wide(BigInt),
}

impl From<BigInt> for Residual {
    fn from(value: BigInt) -> Self {
        match i128::try_from(&value) {
            Ok(small) => Self::Narrow(small),
            Err(_) => Self::Wide(value),
        }
    }
}

impl Residuals {
    /// Residuals of the zero vector.
    pub(super) fn new(constants: &[BigInt]) -> Self {
        Self {
            values: constants.iter().cloned().map(Residual::from).collect(),
        }
    }

    /// Whether the digits so far solve the system exactly.
    pub(super) fn is_zero(&self) -> bool {
        self.values
            .iter()
            .all(|value| matches!(value, Residual::Narrow(0)))
    }

    /// Writes the residuals modulo the prime.
    pub(super) fn reduce<F: Field>(&self, residues: &mut [F]) {
        for (slot, value) in residues.iter_mut().zip(&self.values) {
            *slot = match value {
                Residual::Narrow(value) => F::from_i128(*value),
                Residual::Wide(value) => F::from_bigint(value),
            };
        }
    }

    /// Replaces each residual `r` by `(r - A d) / p`, or returns `None` when a division is inexact
    /// because `digits` does not solve the system modulo the prime.
    pub(super) fn advance<F: Field>(&mut self, matrix: &Matrix, digits: &[F]) -> Option<()> {
        for (value, row) in self.values.iter_mut().zip(matrix.rows()) {
            let next = match value {
                Residual::Narrow(value) if row.wide().is_empty() => {
                    advance_narrow(*value, row, digits)
                }
                Residual::Narrow(_) | Residual::Wide(_) => None,
            };
            *value = if let Some(next) = next {
                Residual::Narrow(next)
            } else {
                let total = match mem::replace(value, Residual::Narrow(0)) {
                    Residual::Narrow(value) => BigInt::from(value),
                    Residual::Wide(value) => value,
                };
                advance_wide(total, row, digits)?
            };
        }
        Some(())
    }
}

/// Advances one residual in double words, or returns `None` on overflow or inexact division.
fn advance_narrow<F: Field>(value: i128, row: &Row, digits: &[F]) -> Option<i128> {
    let mut total = value;
    for &(column, coefficient) in row.narrow() {
        // The product of a word and a digit always fits.
        let product = i128::from(coefficient) * i128::from(digits.get(column)?.value());
        total = total.checked_sub(product)?;
    }
    let (quotient, remainder) = F::div_rem(total.unsigned_abs());
    if remainder != F::ZERO {
        return None;
    }
    let quotient = i128::try_from(quotient).ok()?;
    Some(if total < 0 { -quotient } else { quotient })
}

/// Advances one residual in arbitrary precision, or returns `None` on inexact division.
fn advance_wide<F: Field>(mut total: BigInt, row: &Row, digits: &[F]) -> Option<Residual> {
    for &(column, coefficient) in row.narrow() {
        total -= i128::from(coefficient) * i128::from(digits.get(column)?.value());
    }
    for (column, coefficient) in row.wide() {
        total -= coefficient * digits.get(*column)?.value();
    }
    let (quotient, remainder) = total.div_rem(&BigInt::from(F::MODULUS));
    (remainder == BigInt::ZERO).then(|| Residual::from(quotient))
}
