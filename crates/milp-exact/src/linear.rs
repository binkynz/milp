//! Exact solution of square sparse linear systems.
//!
//! [`SquareSystem`] checks its shape once, at construction, and stores the matrix with integer
//! coefficients; rational rows are multiplied by their common denominator. Two methods solve it:
//!
//! - *p*-adic lifting factors the matrix modulo a 61-bit prime, extends the solution one base-*p*
//!   digit at a time, and recovers the fractions from the digits. It is by far the faster method on
//!   large systems. A second prime is tried when the first divides the determinant.
//! - Sparse elimination over [`Rational`] needs no prime and has an exact, deterministic step
//!   count that a [`Limit`] can cap. It also decides whether the matrix is singular.
//!
//! A lifted candidate is returned only after `A x = b` has been checked in exact arithmetic, and
//! elimination runs whenever lifting yields nothing. Both methods return the same values: solutions
//! are unique, and a scaled solution always carries the least common denominator.
//!
//! Solves poll a cancellation flag and report the work they do, see [`Options`].
//!
//! # References
//!
//! - J. D. Dixon (1982), "Exact solution of linear equations using *p*-adic expansions",
//!   *Numerische Mathematik* 40(1):137-141.
//! - H. M. Markowitz (1957), "The elimination form of the inverse and its application to linear
//!   programming", *Management Science* 3(3):255-269.

pub(crate) mod dixon;
mod markowitz;
mod matrix;
mod options;

use std::fmt;
use std::marker::PhantomData;

use num_bigint::BigInt;

use self::dixon::{Factorization, Problem, Side};
use self::matrix::Matrix;
pub use self::options::{DixonPolicy, Limit, Options, WorkCounter};
use crate::rational::Rational;

/// Reasons a system is rejected or left unsolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The system has no unknowns.
    Empty,
    /// The number of rows differs from the number of unknowns.
    NotSquare {
        /// Declared number of unknowns.
        unknowns: usize,
        /// Number of rows supplied.
        rows: usize,
    },
    /// The number of right-hand side values differs from the number of unknowns.
    ConstantCount {
        /// Number of unknowns.
        unknowns: usize,
        /// Number of right-hand side values supplied.
        constants: usize,
    },
    /// An entry refers to an unknown that does not exist.
    ColumnOutOfRange {
        /// Row of the entry.
        row: usize,
        /// Column of the entry.
        column: usize,
    },
    /// A row has two entries for the same unknown.
    DuplicateEntry {
        /// Row of the entries.
        row: usize,
        /// Column they share.
        column: usize,
    },
    /// The matrix is singular, so there is no unique solution.
    Singular,
    /// Elimination reached its [`Limit`].
    LimitReached,
    /// The cancellation flag was raised.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("the system has no unknowns"),
            Self::NotSquare { unknowns, rows } => {
                write!(formatter, "{rows} rows for {unknowns} unknowns")
            }
            Self::ConstantCount {
                unknowns,
                constants,
            } => write!(formatter, "{constants} constants for {unknowns} unknowns"),
            Self::ColumnOutOfRange { row, column } => {
                write!(formatter, "row {row} refers to missing column {column}")
            }
            Self::DuplicateEntry { row, column } => {
                write!(formatter, "row {row} repeats column {column}")
            }
            Self::Singular => formatter.write_str("the matrix is singular"),
            Self::LimitReached => formatter.write_str("the elimination step limit was reached"),
            Self::Cancelled => formatter.write_str("the solve was cancelled"),
        }
    }
}

impl std::error::Error for Error {}

/// A validated system `A x = b` with as many equations as unknowns.
///
/// `T` is the type of the coefficients: `i64`, [`BigInt`], or [`Rational`].
///
/// ```
/// use milp_exact::Rational;
/// use milp_exact::linear::{Options, SquareSystem};
///
/// let rows = [vec![(0, 2_i64), (1, 1)], vec![(1, 3)]];
/// let system = SquareSystem::new(2, &rows, &[5.into(), 6.into()])?;
/// let solved = system.solve(Options::new())?;
/// assert_eq!(solved.solution, [Rational::new(3, 2)?, Rational::from(2)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct SquareSystem<T> {
    matrix: Matrix,
    constants: Vec<BigInt>,
    /// Keeps systems whose rows may have been rescaled apart from integer ones.
    coefficients: PhantomData<T>,
}

impl<T: Coefficient> SquareSystem<T> {
    /// Validates sparse `rows` of `(column, coefficient)` entries and their right-hand sides.
    ///
    /// Entries may come in any order, and zero coefficients are allowed.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Empty`], [`Error::NotSquare`], [`Error::ConstantCount`],
    /// [`Error::ColumnOutOfRange`], or [`Error::DuplicateEntry`] for the first defect found.
    pub fn new(
        unknowns: usize,
        rows: &[Vec<(usize, T)>],
        constants: &[T::Constant],
    ) -> Result<Self, Error> {
        if unknowns == 0 {
            return Err(Error::Empty);
        }
        if rows.len() != unknowns {
            return Err(Error::NotSquare {
                unknowns,
                rows: rows.len(),
            });
        }
        check_constants(unknowns, constants.len())?;

        let mut columns = Vec::new();
        let mut integer_rows = Vec::with_capacity(unknowns);
        let mut integer_constants = Vec::with_capacity(unknowns);
        for (index, (row, constant)) in rows.iter().zip(constants).enumerate() {
            columns.clear();
            columns.extend(row.iter().map(|&(column, _)| column));
            check_columns(index, &mut columns, unknowns)?;
            let (row, constant) = T::integer_row(row, constant);
            integer_rows.push(row);
            integer_constants.push(constant);
        }
        Ok(Self {
            matrix: Matrix::new(integer_rows),
            constants: integer_constants,
            coefficients: PhantomData,
        })
    }

    /// Number of unknowns.
    #[must_use]
    pub fn unknowns(&self) -> usize {
        self.constants.len()
    }

    /// Solves `A x = b`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Singular`], [`Error::LimitReached`], or [`Error::Cancelled`].
    pub fn solve(&self, options: Options<'_>) -> Result<SolveResult<Vec<Rational>>, Error> {
        let scaled = self.solve_scaled(options)?;
        Ok(SolveResult {
            solution: scaled.solution.to_rationals(),
            markowitz_ops: scaled.markowitz_ops,
        })
    }

    /// Solves `A x = b` over one common denominator.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Singular`], [`Error::LimitReached`], or [`Error::Cancelled`].
    pub fn solve_scaled(
        &self,
        mut options: Options<'_>,
    ) -> Result<SolveResult<ScaledSolution>, Error> {
        options.spend(0)?;
        let factors = self.factorize(&mut options)?;
        let problem = Problem {
            matrix: &self.matrix,
            constants: &self.constants,
            hint: None,
        };
        solve_side(factors.as_ref(), Side::Primal, &problem, &mut options)
    }

    /// Factors the matrix modulo a prime, or returns `None` when lifting is not to be used.
    fn factorize(&self, options: &mut Options<'_>) -> Result<Option<Factorization>, Error> {
        if options.lifts() {
            Factorization::new(&self.matrix, options)
        } else {
            Ok(None)
        }
    }
}

impl<T: Coefficient<Constant = BigInt>> SquareSystem<T> {
    /// Clears denominators of a rational right-hand side and constructs an integer-RHS system
    /// alongside the positive least common denominator `scale` such that `A (scale * x) = scale * b`.
    ///
    /// Divide solved values by `scale` (or use [`ScaledSolution::to_rationals_div`]) to recover
    /// `x`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Empty`], [`Error::NotSquare`], [`Error::ConstantCount`],
    /// [`Error::ColumnOutOfRange`], or [`Error::DuplicateEntry`] for the first defect found.
    pub fn from_rational_rhs(
        unknowns: usize,
        rows: &[Vec<(usize, T)>],
        constants: &[Rational],
    ) -> Result<(Self, BigInt), Error> {
        check_constants(unknowns, constants.len())?;
        let (int_constants, denom) = ScaledSolution::from_rationals(constants).into_parts();
        let system = Self::new(unknowns, rows, &int_constants)?;
        Ok((system, denom))
    }

    /// Clears denominators of `constants`, solves `A x = constants`, and returns unscaled exact
    /// rationals.
    ///
    /// # Errors
    ///
    /// Returns shape validation errors from [`Self::new`] or [`Error::Singular`],
    /// [`Error::LimitReached`], or [`Error::Cancelled`].
    pub fn solve_with_rational_rhs(
        unknowns: usize,
        rows: &[Vec<(usize, T)>],
        constants: &[Rational],
        options: Options<'_>,
    ) -> Result<SolveResult<Vec<Rational>>, Error> {
        let (system, denom) = Self::from_rational_rhs(unknowns, rows, constants)?;
        let solved = system.solve_scaled(options)?;
        Ok(SolveResult {
            solution: unscale_positive(&solved.solution, &denom),
            markowitz_ops: solved.markowitz_ops,
        })
    }

    /// Clears denominators of `primal_rhs` and `dual_rhs`, solves `A x = primal_rhs` and
    /// `A^T y = dual_rhs` sharing one modular factorization, and returns unscaled exact rationals.
    ///
    /// # Errors
    ///
    /// Returns shape validation errors from [`Self::new`] or [`Error::Singular`],
    /// [`Error::LimitReached`], or [`Error::Cancelled`].
    pub fn solve_pair_with_rational_rhs(
        unknowns: usize,
        rows: &[Vec<(usize, T)>],
        primal_rhs: &[Rational],
        dual_rhs: &[Rational],
        options: Options<'_>,
    ) -> Result<SolveResult<RationalPair>, Error> {
        let (system, p_denom) = Self::from_rational_rhs(unknowns, rows, primal_rhs)?;
        check_constants(unknowns, dual_rhs.len())?;
        let (d_ints, d_denom) = ScaledSolution::from_rationals(dual_rhs).into_parts();
        let solved = system.solve_pair(&d_ints, options)?;
        Ok(SolveResult {
            solution: RationalPair {
                primal: unscale_positive(&solved.solution.primal, &p_denom),
                dual: unscale_positive(&solved.solution.dual, &d_denom),
            },
            markowitz_ops: solved.markowitz_ops,
        })
    }

    /// Solves `A x = b` and the transposed system `A^T y = c`, where `c` is `dual_constants`.
    ///
    /// Both share one modular factorization, and one [`Limit`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ConstantCount`], [`Error::Singular`], [`Error::LimitReached`], or
    /// [`Error::Cancelled`].
    pub fn solve_pair(
        &self,
        dual_constants: &[BigInt],
        mut options: Options<'_>,
    ) -> Result<SolveResult<ScaledPair>, Error> {
        check_constants(self.unknowns(), dual_constants.len())?;
        options.spend(0)?;
        let factors = self.factorize(&mut options)?;
        let problem = Problem {
            matrix: &self.matrix,
            constants: &self.constants,
            hint: None,
        };
        let primal = solve_side(factors.as_ref(), Side::Primal, &problem, &mut options)?;

        let problem = Problem {
            matrix: &self.matrix.transpose(),
            constants: dual_constants,
            hint: Some(primal.solution.denominator()),
        };
        let dual = solve_side(factors.as_ref(), Side::Transposed, &problem, &mut options)?;
        Ok(SolveResult {
            solution: ScaledPair {
                primal: primal.solution,
                dual: dual.solution,
            },
            markowitz_ops: primal.markowitz_ops.saturating_add(dual.markowitz_ops),
        })
    }
}

/// Lifts a solution from `factors` if possible and eliminates otherwise, charging the steps to the
/// limit in `options`.
fn solve_side(
    factors: Option<&Factorization>,
    side: Side,
    problem: &Problem<'_>,
    options: &mut Options<'_>,
) -> Result<SolveResult<ScaledSolution>, Error> {
    if let Some(factors) = factors
        && let Some(solution) = factors.lift(side, problem, options)?
    {
        return Ok(SolveResult {
            solution,
            markowitz_ops: 0,
        });
    }
    markowitz::solve(problem.matrix, problem.constants, options)
}

/// Checks the length of a right-hand side.
fn check_constants(unknowns: usize, constants: usize) -> Result<(), Error> {
    if constants == unknowns {
        Ok(())
    } else {
        Err(Error::ConstantCount {
            unknowns,
            constants,
        })
    }
}

/// Checks that the `columns` of one row are distinct and in range; sorts them.
fn check_columns(row: usize, columns: &mut [usize], unknowns: usize) -> Result<(), Error> {
    if let Some(&column) = columns.iter().find(|&&column| column >= unknowns) {
        return Err(Error::ColumnOutOfRange { row, column });
    }
    columns.sort_unstable();
    for (&column, next) in columns.iter().zip(columns.iter().skip(1)) {
        if column == *next {
            return Err(Error::DuplicateEntry { row, column });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;

use self::matrix::Row;
use crate::rational::gcd::lcm;

mod sealed {
    /// Prevents implementations of [`super::Coefficient`] outside this crate.
    pub trait Sealed {}
}

impl sealed::Sealed for i64 {}
impl sealed::Sealed for BigInt {}
impl sealed::Sealed for Rational {}

/// A coefficient of a [`SquareSystem`]: `i64`, [`BigInt`], or [`Rational`].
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
    #[must_use]
    pub fn from_rationals(values: &[Rational]) -> Self {
        let denominator = values.iter().fold(BigInt::from(1), |common, value| {
            lcm(&common, &value.denominator())
        });
        let numerators = values
            .iter()
            .map(|value| &*value.numerator() * (&denominator / &*value.denominator()))
            .collect();
        Self::new(numerators, denominator)
    }

    /// Returns the values divided by nonzero `divisor`, reduced to lowest terms.
    ///
    /// # Errors
    ///
    /// Returns [`crate::rational::Error::ZeroDenominator`] when `divisor` is zero.
    pub fn to_rationals_div(
        &self,
        divisor: &BigInt,
    ) -> Result<Vec<Rational>, crate::rational::Error> {
        if *divisor == BigInt::ZERO {
            return Err(crate::rational::Error::ZeroDenominator);
        }
        Ok(self
            .numerators
            .iter()
            .map(|numerator| Rational::reduce(numerator.clone(), &self.denominator * divisor))
            .collect())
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

/// Unscales a [`ScaledSolution`] by a strictly positive RHS denominator.
fn unscale_positive(solution: &ScaledSolution, rhs_denom: &BigInt) -> Vec<Rational> {
    let combined = solution.denominator() * rhs_denom;
    solution
        .numerators()
        .iter()
        .map(|numerator| Rational::reduce(numerator.clone(), combined.clone()))
        .collect()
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

/// Rational solutions of a system and of its transpose.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct RationalPair {
    /// Solution of `A x = b`.
    pub primal: Vec<Rational>,
    /// Solution of `A^T y = c`.
    pub dual: Vec<Rational>,
}
