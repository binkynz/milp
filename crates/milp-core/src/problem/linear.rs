//! Constraints and objectives with integer coefficients.

use milp_exact::Rational;

use super::Error;
use crate::coord::OrigCol;
use crate::domain::{Endpoint, ObjSense, RelSense};
use crate::index::IndexVec;
use crate::row_origin::RowRef;

/// Admissible activities of a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ConstraintKind {
    /// `activity <= rhs`.
    Le(i64),
    /// `activity = rhs`.
    Eq(i64),
    /// `activity >= rhs`.
    Ge(i64),
    /// `lower <= activity <= upper`.
    Range {
        /// Least admissible activity.
        lower: i64,
        /// Greatest admissible activity.
        upper: i64,
    },
}

impl ConstraintKind {
    /// Returns the relation of a one-sided or equality row, `None` for a range.
    #[must_use]
    pub const fn sense(self) -> Option<RelSense> {
        match self {
            ConstraintKind::Le(_) => Some(RelSense::Le),
            ConstraintKind::Eq(_) => Some(RelSense::Eq),
            ConstraintKind::Ge(_) => Some(RelSense::Ge),
            ConstraintKind::Range { .. } => None,
        }
    }

    /// Returns the right-hand side that goes with [`sense`](Self::sense).
    #[must_use]
    pub const fn rhs(self) -> Option<i64> {
        match self {
            ConstraintKind::Le(rhs) | ConstraintKind::Eq(rhs) | ConstraintKind::Ge(rhs) => {
                Some(rhs)
            }
            ConstraintKind::Range { .. } => None,
        }
    }

    /// Returns the lower and upper activity limits.
    #[must_use]
    pub const fn sides(self) -> (Endpoint<i64>, Endpoint<i64>) {
        match self {
            ConstraintKind::Le(rhs) => (Endpoint::Unbounded, Endpoint::Finite(rhs)),
            ConstraintKind::Eq(rhs) => (Endpoint::Finite(rhs), Endpoint::Finite(rhs)),
            ConstraintKind::Ge(rhs) => (Endpoint::Finite(rhs), Endpoint::Unbounded),
            ConstraintKind::Range { lower, upper } => {
                (Endpoint::Finite(lower), Endpoint::Finite(upper))
            }
        }
    }

    /// Returns `true` if an integer `activity` is admissible.
    #[must_use]
    pub fn contains(self, activity: i128) -> bool {
        self.admits(&activity)
    }

    /// Compares an activity of any exact type that holds the sides.
    fn admits<T: PartialOrd + From<i64>>(self, activity: &T) -> bool {
        match self {
            ConstraintKind::Le(rhs) => *activity <= T::from(rhs),
            ConstraintKind::Eq(rhs) => *activity == T::from(rhs),
            ConstraintKind::Ge(rhs) => *activity >= T::from(rhs),
            ConstraintKind::Range { lower, upper } => {
                *activity >= T::from(lower) && *activity <= T::from(upper)
            }
        }
    }
}

/// Linear constraint on the integer grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Constraint {
    /// Symbolic name.
    pub name: String,
    /// Where the row came from.
    pub origin: RowRef,
    /// Admissible activities.
    pub kind: ConstraintKind,
    /// Coefficients by column.
    pub terms: Vec<(OrigCol, i64)>,
}

impl Constraint {
    /// Returns the exact activity of this row at `point`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidColIndex`] when `point` has no value for a column of the row.
    pub fn activity(&self, point: &IndexVec<OrigCol, Rational>) -> Result<Rational, Error> {
        dot(&self.name, &self.terms, point)
    }

    /// Returns `true` if the activity at `point` is admissible.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidColIndex`] when `point` has no value for a column of the row.
    pub fn is_satisfied(&self, point: &IndexVec<OrigCol, Rational>) -> Result<bool, Error> {
        Ok(self.kind.admits(&self.activity(point)?))
    }
}

/// Linear objective on the integer grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Objective {
    /// Symbolic name.
    pub name: String,
    /// Optimization direction.
    pub sense: ObjSense,
    /// Exact constant added to the linear part.
    pub offset: Rational,
    /// Coefficients by column.
    pub terms: Vec<(OrigCol, i64)>,
}

impl Objective {
    /// Returns the exact objective value at `point`, offset included.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidColIndex`] when `point` has no value for a column of the objective.
    pub fn value(&self, point: &IndexVec<OrigCol, Rational>) -> Result<Rational, Error> {
        Ok(&self.offset + dot(&self.name, &self.terms, point)?)
    }
}

/// Exact product of `terms` with `point`.
fn dot(
    name: &str,
    terms: &[(OrigCol, i64)],
    point: &IndexVec<OrigCol, Rational>,
) -> Result<Rational, Error> {
    let mut sum = Rational::ZERO;
    for &(col, coefficient) in terms {
        let value = point.get(col).ok_or_else(|| Error::InvalidColIndex {
            name: name.to_owned(),
            col,
        })?;
        sum += Rational::from(coefficient) * value;
    }
    Ok(sum)
}
