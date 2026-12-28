//! Canonical integer problem and its validating [`Builder`].
//!
//! A [`Problem`] can only come from [`Builder::build`], so every instance satisfies:
//!
//! - coefficients are nonzero and within [`COEFFICIENT_LIMIT`](crate::scale::COEFFICIENT_LIMIT);
//! - terms are in ascending column order, without repeats, and refer to existing columns;
//! - finite column bounds and row sides are within [`BOUND_LIMIT`](crate::scale::BOUND_LIMIT);
//! - binary columns stay within `[0, 1]` and ranges are not inverted;
//! - levels are in descending priority, with positive weights and existing objectives.
//!
//! Activities, objective values, and feasibility are evaluated over [`Rational`], so they neither
//! round nor overflow. [`Error`] is the one error type for building and evaluating problems.

mod builder;
mod linear;
#[cfg(test)]
mod tests;

use milp_exact::Rational;

pub use self::builder::Builder;
pub use self::linear::{Constraint, ConstraintKind, Objective};
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{Interval, VarKind};
use crate::index::IndexVec;
use crate::invariant;

/// Reasons a problem cannot be built or evaluated.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A row or objective refers to a column that does not exist.
    #[error("`{name}` refers to unknown column {col}")]
    InvalidColIndex {
        /// Name of the row or objective.
        name: String,
        /// Column it refers to.
        col: OrigCol,
    },
    /// A level refers to an objective that does not exist.
    #[error("no objective at position {index}")]
    InvalidObjectiveIndex {
        /// Position the level refers to.
        index: usize,
    },
    /// The weight of a level is zero or negative.
    #[error("the weight of level {index} is not positive")]
    NonPositiveWeight {
        /// Position of the level in insertion order.
        index: usize,
    },
    /// The bounds of a binary column leave `[0, 1]`.
    #[error("the bounds of binary column `{name}` leave [0, 1]")]
    InvalidBinaryBound {
        /// Name of the column.
        name: String,
    },
    /// A column bound or row side is outside the integer grid.
    #[error("bound {value} of `{name}` is out of range")]
    BoundLimit {
        /// Name of the column or row.
        name: String,
        /// Offending value.
        value: i64,
    },
    /// A merged coefficient is outside the integer grid.
    #[error("coefficient {value} of {col} in `{name}` is out of range")]
    CoefficientLimit {
        /// Name of the row or objective.
        name: String,
        /// Column of the coefficient.
        col: OrigCol,
        /// Offending value.
        value: i128,
    },
    /// The lower side of a range exceeds its upper side.
    #[error("range `{name}` is inverted: {lower} > {upper}")]
    InvertedRange {
        /// Name of the row.
        name: String,
        /// Lower side.
        lower: i64,
        /// Upper side.
        upper: i64,
    },
    /// A table has more entries than `u32` can index.
    #[error("the problem has more entries than a 32-bit index can address")]
    CapacityExceeded,
    /// A point does not have one value per column.
    #[error("expected a point with {expected} values, got {actual}")]
    PointLength {
        /// Number of columns.
        expected: usize,
        /// Number of values given.
        actual: usize,
    },
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Decision variable on the integer grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Column {
    /// Symbolic name.
    pub name: String,
    /// Integrality kind.
    pub kind: VarKind,
    /// Domain of the variable.
    pub bounds: Interval<i64>,
}

impl Column {
    /// Returns `true` if `value` satisfies the bounds and the integrality of this column.
    #[must_use]
    pub fn contains(&self, value: &Rational) -> bool {
        let lower = self.bounds.lower().map(Rational::from);
        let upper = self.bounds.upper().map(Rational::from);
        (!self.kind.is_integral() || value.is_integer())
            && lower.as_finite().is_none_or(|lower| value >= lower)
            && upper.as_finite().is_none_or(|upper| value <= upper)
    }
}

/// Membership of an objective in a priority level of a hierarchical model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    /// Priority of the level; higher priorities are optimized first.
    pub priority: u32,
    /// Positive weight of the objective among those that share its priority.
    pub weight: Rational,
    /// Position of the objective in [`Problem::objectives`].
    pub objective_index: usize,
}

/// Name and dimensions of a [`Problem`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metadata {
    /// Symbolic name.
    pub name: String,
    /// Number of columns.
    pub col_count: usize,
    /// Number of rows.
    pub row_count: usize,
    /// Number of objectives.
    pub obj_count: usize,
}

/// Validated mixed-integer linear problem with integer data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Problem {
    metadata: Metadata,
    cols: IndexVec<OrigCol, Column>,
    rows: IndexVec<OrigRow, Constraint>,
    objectives: Vec<Objective>,
    levels: Vec<Level>,
}

impl Problem {
    /// Returns the name and dimensions.
    #[must_use]
    pub const fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    /// Returns the columns.
    #[must_use]
    pub const fn cols(&self) -> &IndexVec<OrigCol, Column> {
        &self.cols
    }

    /// Returns the rows.
    #[must_use]
    pub const fn rows(&self) -> &IndexVec<OrigRow, Constraint> {
        &self.rows
    }

    /// Returns the objectives in insertion order.
    #[must_use]
    pub fn objectives(&self) -> &[Objective] {
        &self.objectives
    }

    /// Returns the levels in descending priority; empty without an objective hierarchy.
    #[must_use]
    pub fn levels(&self) -> &[Level] {
        &self.levels
    }

    /// Checks `point` against every bound, integrality requirement, and row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::PointLength`] unless `point` has one value per column.
    pub fn is_feasible(&self, point: &IndexVec<OrigCol, Rational>) -> Result<bool, Error> {
        if point.len() != self.cols.len() {
            return Err(Error::PointLength {
                expected: self.cols.len(),
                actual: point.len(),
            });
        }
        let mut columns = self.cols.iter().zip(point.iter());
        if !columns.all(|((_, column), (_, value))| column.contains(value)) {
            return Ok(false);
        }
        for (_, row) in self.rows.iter() {
            if !row.is_satisfied(point)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}
