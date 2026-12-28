//! Euclidean cofactors from a double-word window of leading bits.
//!
//! A first run of single-word steps works on the leading 62 of 126 window bits. Applying it to the
//! whole window yields the leading bits of the reduced operands, off by at most the size of the
//! cofactors, and a second run continues from there. Both runs keep only steps shared by every pair
//! of operands consistent with the window, so the combined rows are exact Euclidean steps.
//!
//! # References
//!
//! - D. H. Lehmer (1938), "Euclid's algorithm for large numbers", *The American Mathematical
//!   Monthly* 45(4):227-233.
//! - T. Jebelean (1995), "A double-digit Lehmer-Euclid algorithm for finding the GCD of long
//!   integers", *Journal of Symbolic Computation* 19(1-3):145-157.

use crate::integer::word;
use crate::wide::gcd::{Cofactors, euclid};

/// Bits handed to the second run, which leaves room for its wider spread.
const SECOND_BITS: u32 = 60;

/// Largest cofactor magnitude the full-length combination accepts.
const LIMIT: u128 = 1 << 62;

/// Runs Euclid's algorithm on the leading bits of `first >= second`, where `first` has `used >= 3`
/// significant limbs, or returns `None` when they determine no step.
pub(crate) fn cofactors(first: &[u64], second: &[u64], used: usize) -> Option<Cofactors> {
    let shift = first.get(..used)?.last()?.leading_zeros();
    let x = leading_bits(first, used, shift)?;
    let y = leading_bits(second, used, shift)?;
    let head = |value: i128| i64::try_from(value >> 64).ok();
    let rows = euclid(head(x)?, head(y)?, 1)?;
    Some(extend(&rows, x, y).unwrap_or(rows))
}

/// Continues `rows` with the steps that the full window still determines, if any.
fn extend(rows: &Cofactors, x: i128, y: i128) -> Option<Cofactors> {
    // The discarded low bits of each operand are worth less than one window unit, so they move a
    // reduced value by less than the largest cofactor.
    let error = rows
        .iter()
        .flatten()
        .map(|entry| entry.unsigned_abs())
        .max()?;
    let error = i128::from(error);
    let [low_x, low_y] = rows.map(|row| {
        // The products may wrap, but the reduced value is within the window, so the sum is exact.
        let [a, b] = row.map(i128::from);
        a.wrapping_mul(x).wrapping_add(b.wrapping_mul(y)) - error
    });
    if low_y < 0 {
        return None;
    }
    let length = i128::BITS - low_x.leading_zeros();
    let scale = length.saturating_sub(SECOND_BITS);
    // With the error interval no wider than one scaled unit, each scaled value is within two units
    // above its truncation.
    if 1 << scale < 2 * error {
        return None;
    }
    let scaled = |value: i128| i64::try_from(value >> scale).ok();
    let next = euclid(scaled(low_x)?, scaled(low_y)?, 2)?;
    compose(&next, rows)
}

/// The matrix product `next * rows`, or `None` when an entry exceeds [`LIMIT`].
fn compose(next: &Cofactors, rows: &Cofactors) -> Option<Cofactors> {
    let [upper, lower] = rows.map(|row| row.map(i128::from));
    let row = |factors: [i64; 2]| {
        let [p, q] = factors.map(i128::from);
        let entry = |above: i128, below: i128| {
            let total = p * above + q * below;
            (total.unsigned_abs() <= LIMIT)
                .then(|| i64::try_from(total).ok())
                .flatten()
        };
        Some([entry(upper[0], lower[0])?, entry(upper[1], lower[1])?])
    };
    Some([row(next[0])?, row(next[1])?])
}

/// Bits of the top three limbs below `used`, shifted left by `shift` and cut to the leading 126.
fn leading_bits(limbs: &[u64], used: usize, shift: u32) -> Option<i128> {
    let [.., low, middle, high] = *limbs.get(..used)? else {
        return None;
    };
    let below = word::high(u128::from(low) << shift);
    let window = (word::join(middle, high) << shift) | u128::from(below);
    i128::try_from(window >> 2).ok()
}
