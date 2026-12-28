//! Coefficient types of a system and their conversion to integer rows.

use num_bigint::BigInt;

use super::matrix::Row;
use crate::rational::Rational;
use crate::rational::gcd::lcm;

mod sealed {
    /// Prevents implementations of [`super::Coefficient`] outside this crate.
    pub trait Sealed {}
}

impl sealed::Sealed for i64 {}
impl sealed::Sealed for BigInt {}
impl sealed::Sealed for Rational {}

/// A coefficient of a [`SquareSystem`](super::SquareSystem): `i64`, [`BigInt`], or [`Rational`].
///
/// Sealed: systems are stored with integer coefficients, and only these types convert to them.
pub trait Coefficient: sealed::Sealed + Sized {
    /// Type of the right-hand side.
    type Constant;

    /// Multiplies an equation by the least positive integer that makes it integral.
    #[doc(hidden)]
    fn integer_row(terms: &[(usize, Self)], constant: &Self::Constant) -> (Row, BigInt);
}

impl Coefficient for i64 {
    type Constant = BigInt;

    fn integer_row(terms: &[(usize, Self)], constant: &BigInt) -> (Row, BigInt) {
        (Row::from_words(terms.iter().copied()), constant.clone())
    }
}

impl Coefficient for BigInt {
    type Constant = Self;

    fn integer_row(terms: &[(usize, Self)], constant: &Self) -> (Row, Self) {
        (Row::from_integers(terms.iter().cloned()), constant.clone())
    }
}

impl Coefficient for Rational {
    type Constant = Self;

    fn integer_row(terms: &[(usize, Self)], constant: &Self) -> (Row, BigInt) {
        let scale = terms
            .iter()
            .fold(constant.denominator().into_owned(), |scale, (_, value)| {
                lcm(&scale, &value.denominator())
            });
        let scaled = |value: &Self| &*value.numerator() * (&scale / &*value.denominator());
        let row = Row::from_integers(terms.iter().map(|(column, value)| (*column, scaled(value))));
        (row, scaled(constant))
    }
}
