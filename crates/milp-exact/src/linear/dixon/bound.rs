//! Upper bound on the number of lifting steps.
//!
//! By Hadamard's inequality the determinant is at most the product of the row norms, and likewise
//! of the column norms. By Cramer's rule every numerator is a combination of cofactors weighted by
//! the constants, and the same products bound the cofactors because nonzero integer rows and
//! columns have norm at least one. So numerators and denominators are all at most that product times
//! the sum of the magnitudes of the constants, or one if that is zero.

use num_bigint::{BigInt, BigUint};

use super::field::{DIGIT_BITS, Field};
use crate::linear::matrix::Matrix;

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
