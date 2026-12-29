//! Exact scaling of rational models onto an integer grid.
//!
//! [`scale_problem`] turns a [`RawProblem`](crate::raw::RawProblem) into a
//! [`Problem`] whose coefficients are integers within [`COEFFICIENT_LIMIT`] and whose finite bounds
//! and sides are integers within [`BOUND_LIMIT`]. No step rounds a coefficient, a side, or a
//! continuous bound: [`ScaleFactors`] holds the exact positive factors that undo the scaling. The
//! only change to the model is that integral columns get their bounds rounded inward, which removes
//! no integer point. Identical input gives identical output.
//!
//! # Method
//!
//! 1. Integral columns keep a scale of one, so integrality carries over unchanged. A continuous
//!    column starts from the scale that clears the denominators of its bounds.
//! 2. For fixed column scales, every multiplier that makes a row integral is a multiple of the
//!    *primitive* one, the least common denominator over the greatest common divisor of the
//!    numerators. The primitive multiplier gives the smallest integers, so it is always used.
//! 3. If some entry is still too large, continuous columns are rescaled by powers of two. "Every
//!    entry is an integer within its limit" is then a system of difference constraints over the
//!    exponents of the columns and rows, which shortest paths solve or refute. The search is
//!    therefore complete: it fails only when no choice of powers of two works.
//!
//! # References
//!
//! - R. Bellman (1958), "On a routing problem", *Quarterly of Applied Mathematics* 16(1):87-90
//!   (shortest paths and difference constraints).

mod line;
mod pipeline;
mod shifts;
#[cfg(test)]
mod tests;
mod unscale;

#[expect(
    clippy::module_name_repetitions,
    reason = "canonical scaling entry point required at crate::scale"
)]
pub use self::pipeline::scale_problem;
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical factor bundle name required at crate::scale"
)]
pub use self::unscale::ScaleFactors;
use crate::coord::{OrigCol, OrigRow};
use crate::index::CapacityError;
use crate::invariant;
use crate::problem::{self, Problem};

/// Greatest magnitude of a finite column bound or row side.
pub const BOUND_LIMIT: i64 = 1_i64 << 56;

/// Greatest magnitude of a row or objective coefficient.
pub const COEFFICIENT_LIMIT: i64 = 1_i64 << 49;

/// Reasons a raw problem cannot be scaled or mapped back between spaces.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The bounds of an integral column contain no integer.
    #[error("the bounds of integral column `{name}` ({col}) contain no integer")]
    EmptyInterval {
        /// Index of the column.
        col: OrigCol,
        /// Name of the column.
        name: String,
    },
    /// The lower side of a rational range exceeds its upper side.
    #[error("range `{name}` ({row}) is inverted")]
    InvertedRange {
        /// Index of the row.
        row: OrigRow,
        /// Name of the row.
        name: String,
    },
    /// No admissible scaling brings a row coefficient within [`COEFFICIENT_LIMIT`].
    #[error("the coefficient of {col} in `{name}` ({row}) does not fit the integer grid")]
    UnrepresentableCoefficient {
        /// Index of the row.
        row: OrigRow,
        /// Name of the row.
        name: String,
        /// Column of the coefficient.
        col: OrigCol,
    },
    /// No admissible scaling brings an objective coefficient within [`COEFFICIENT_LIMIT`].
    #[error("the coefficient of {col} in objective `{name}` does not fit the integer grid")]
    UnrepresentableCost {
        /// Position of the objective.
        index: usize,
        /// Name of the objective.
        name: String,
        /// Column of the coefficient.
        col: OrigCol,
    },
    /// No admissible scaling brings a row side within [`BOUND_LIMIT`].
    #[error("a side of `{name}` ({row}) does not fit the integer grid")]
    UnrepresentableRhs {
        /// Index of the row.
        row: OrigRow,
        /// Name of the row.
        name: String,
    },
    /// No admissible scaling brings a column bound within [`BOUND_LIMIT`].
    #[error("a bound of `{name}` ({col}) does not fit the integer grid")]
    UnrepresentableBound {
        /// Index of the column.
        col: OrigCol,
        /// Name of the column.
        name: String,
    },
    /// A conversion was asked for a column that does not exist.
    #[error("unknown column {col}")]
    UnknownCol {
        /// Column asked for.
        col: OrigCol,
    },
    /// A conversion was asked for a row that does not exist.
    #[error("unknown row {row}")]
    UnknownRow {
        /// Row asked for.
        row: OrigRow,
    },
    /// Model validation or builder error shared with [`problem::Error`].
    #[error(transparent)]
    Problem(#[from] problem::Error),
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

impl From<CapacityError> for Error {
    fn from(error: CapacityError) -> Error {
        Error::Problem(problem::Error::Capacity(error))
    }
}

/// Integer problem together with the factors that map it back to the raw one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaledProblem {
    /// Scaled problem. Each row's origin is the raw row it came from; free raw rows are left out.
    pub problem: Problem,
    /// Exact scale factors.
    pub factors: ScaleFactors,
}

use milp_exact::Rational;
use milp_exact::integer::Integer;

/// Binary shape of a nonzero integer: `2^twos` times an odd number of at most `2^odd_bits`.
#[derive(Clone, Copy, Debug)]
struct Magnitude {
    twos: i64,
    odd_bits: i64,
}

impl Magnitude {
    /// Measures an integer, or returns `None` for zero.
    fn of(integer: &Rational) -> Option<Magnitude> {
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
struct GridLimit(i64);

impl GridLimit {
    /// Converts an integer whose magnitude is at most `self.0`.
    fn convert(self, value: &Rational) -> Option<i64> {
        let word = i64::try_from(value.to_i128()?).ok()?;
        (word.unsigned_abs() <= self.0.unsigned_abs()).then_some(word)
    }
}
