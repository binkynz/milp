//! Common divisors, binary magnitudes, and grid conversion of rationals.

use milp_exact::Rational;
use milp_exact::integer::Integer;

use crate::invariant::{self, Origin};

/// Greatest rational of which every value is an integer multiple, zero if all values are zero.
///
/// For reduced fractions this is the greatest common divisor of the numerators over the least
/// common multiple of the denominators.
pub(super) fn common_divisor<'a>(
    values: impl IntoIterator<Item = &'a Rational>,
) -> Result<Rational, invariant::Error> {
    values
        .into_iter()
        .filter(|value| !value.is_zero())
        .try_fold(None, |divisor, value| match divisor {
            None => Some(Some(value.abs())),
            Some(divisor) => pair_divisor(&divisor, value).map(Some),
        })
        .map(Option::unwrap_or_default)
        .ok_or_else(|| invariant::Error::new(Origin::Exact, "common divisor out of range"))
}

/// Common divisor of two nonzero values.
fn pair_divisor(first: &Rational, second: &Rational) -> Option<Rational> {
    let numerator = Integer::gcd(&*first.numerator(), &*second.numerator())?;
    let (left, right) = (first.denominator(), second.denominator());
    let shared = Integer::gcd(&*left, &*right)?;
    let (cofactor, _) = Integer::div_rem(&*right, &shared)?;
    let denominator = Integer::checked_mul(&*left, &cofactor)?;
    Rational::from_bigints(numerator, denominator).ok()
}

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
        let width = i64::from(Integer::bit_length(&*numerator)) - twos;
        Some(Magnitude {
            twos,
            // An odd number above one stays strictly below the next power of two.
            odd_bits: if width == 1 { 0 } else { width },
        })
    }
}

/// Converts an integer of magnitude at most `limit`.
pub(super) fn to_grid(value: &Rational, limit: i64) -> Option<i64> {
    let word = i64::try_from(value.to_i128()?).ok()?;
    (word.unsigned_abs() <= limit.unsigned_abs()).then_some(word)
}
