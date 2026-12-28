//! Residuals of a partially lifted solution.
//!
//! Residuals shrink to about the size of the matrix entries after a few steps, so each one is kept
//! in a double word whenever it fits and in arbitrary precision otherwise.

use std::mem;

use num_bigint::BigInt;
use num_integer::Integer as _;

use super::field::Field;
use crate::linear::matrix::{Matrix, Row};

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
