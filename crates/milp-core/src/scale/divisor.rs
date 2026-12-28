//! Binary magnitudes and integer-grid conversion of rationals.

use milp_exact::Rational;
use milp_exact::integer::Integer;

/// Binary shape of a nonzero integer: `2^twos` times an odd number of at most `2^odd_bits`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Magnitude {
    pub(super) twos: i64,
    pub(super) odd_bits: i64,
}

impl Magnitude {
    /// Measures an integer, or returns `None` for zero.
    pub(super) fn of(integer: &Rational) -> Option<Magnitude> {
        let numerator = integer.numerator();
        let twos = i64::from(Integer::trailing_zeros(&*numerator)?);
        let width = i64::from(Integer::bit_length(&*numerator)).checked_sub(twos)?;
        Some(Magnitude {
            twos,
            // An odd number above one stays strictly below the next power of two.
            odd_bits: if width == 1 { 0 } else { width },
        })
    }
}

/// Symmetric magnitude cap for exact grid conversion.
#[derive(Clone, Copy, Debug)]
pub(super) struct GridLimit(pub(super) i64);

impl GridLimit {
    /// Converts an integer whose magnitude is at most `self.0`.
    pub(super) fn convert(self, value: &Rational) -> Option<i64> {
        let word = i64::try_from(value.to_i128()?).ok()?;
        (word.unsigned_abs() <= self.0.unsigned_abs()).then_some(word)
    }
}
