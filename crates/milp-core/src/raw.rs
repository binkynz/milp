//! Unscaled exact rational model, as read from a file or assembled by a caller.
//!
//! [`RawProblem`] keeps every coefficient, bound, and side as the exact [`Rational`] it was given
//! as. It is plain data: terms may be unsorted, repeated, or zero, and nothing is checked until
//! [`RawProblem::validate`]. [`scale_problem`](crate::scale::scale_problem) validates a raw problem
//! and turns it into the integer [`Problem`](crate::problem::Problem) that the solver works on.
//!
//! Validation failures are reported as [`scale::Error`](crate::scale::Error), the one error type of
//! the path from raw to scaled problems.
//!
//! [`Rational`]: milp_exact::Rational

#![expect(
    clippy::module_name_repetitions,
    reason = "canonical raw model type names required at crate::raw"
)]

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use milp_exact::Rational;

use crate::coord::{ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Endpoint, Interval, ObjSense, RelSense, VarKind};
use crate::index::{CapacityError, IndexVec, TableKind};
use crate::problem;
use crate::scale::Error;

/// Decision variable with exact rational bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawColumn {
    /// Symbolic name.
    pub name: String,
    /// Integrality kind.
    pub kind: VarKind,
    /// Domain of the variable.
    pub bounds: Interval<Rational>,
}

/// Admissible activities of a raw row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RawConstraint {
    /// `activity <= rhs`.
    Le(Rational),
    /// `activity = rhs`.
    Eq(Rational),
    /// `activity >= rhs`.
    Ge(Rational),
    /// `lower <= activity <= upper`.
    Range {
        /// Least admissible activity.
        lower: Rational,
        /// Greatest admissible activity.
        upper: Rational,
    },
    /// Any activity.
    Free,
}

impl RawConstraint {
    /// Returns the relation of a one-sided or equality row, `None` for ranges and free rows.
    #[must_use]
    pub const fn sense(&self) -> Option<RelSense> {
        match self {
            RawConstraint::Le(_) => Some(RelSense::Le),
            RawConstraint::Eq(_) => Some(RelSense::Eq),
            RawConstraint::Ge(_) => Some(RelSense::Ge),
            RawConstraint::Range { .. } | RawConstraint::Free => None,
        }
    }

    /// Returns the right-hand side that goes with [`sense`](Self::sense).
    #[must_use]
    pub const fn rhs(&self) -> Option<&Rational> {
        match self {
            RawConstraint::Le(rhs) | RawConstraint::Eq(rhs) | RawConstraint::Ge(rhs) => Some(rhs),
            RawConstraint::Range { .. } | RawConstraint::Free => None,
        }
    }

    /// Returns the lower and upper activity limits.
    #[must_use]
    pub const fn sides(&self) -> (Endpoint<&Rational>, Endpoint<&Rational>) {
        match self {
            RawConstraint::Le(rhs) => (Endpoint::Unbounded, Endpoint::Finite(rhs)),
            RawConstraint::Eq(rhs) => (Endpoint::Finite(rhs), Endpoint::Finite(rhs)),
            RawConstraint::Ge(rhs) => (Endpoint::Finite(rhs), Endpoint::Unbounded),
            RawConstraint::Range { lower, upper } => {
                (Endpoint::Finite(lower), Endpoint::Finite(upper))
            }
            RawConstraint::Free => (Endpoint::Unbounded, Endpoint::Unbounded),
        }
    }
}

/// Linear constraint with exact rational coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawRow {
    /// Symbolic name.
    pub name: String,
    /// Admissible activities.
    pub constraint: RawConstraint,
    /// Coefficients in any order; repeated columns add up.
    pub terms: Vec<(OrigCol, Rational)>,
}

/// Linear objective with exact rational coefficients.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawObjective {
    /// Symbolic name.
    pub name: String,
    /// Optimization direction.
    pub sense: ObjSense,
    /// Constant added to the linear part.
    pub offset: Rational,
    /// Coefficients in any order; repeated columns add up.
    pub terms: Vec<(OrigCol, Rational)>,
}

/// Membership of an objective in a priority level of a hierarchical model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawLevel {
    /// Priority of the level; higher priorities are optimized first.
    pub priority: u32,
    /// Positive weight of the objective among those that share its priority.
    pub weight: Rational,
    /// Identifier of the objective in [`RawProblem::objectives`].
    pub objective: ObjectiveId,
}

/// Mixed-integer linear model over exact rationals.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawProblem {
    /// Symbolic name.
    pub name: String,
    /// Decision variables.
    pub cols: IndexVec<OrigCol, RawColumn>,
    /// Constraints, free rows included.
    pub rows: IndexVec<OrigRow, RawRow>,
    /// Objectives in input order.
    pub objectives: Vec<RawObjective>,
    /// Priority levels; empty when the model has no objective hierarchy.
    pub levels: Vec<RawLevel>,
}

impl RawProblem {
    /// Creates a problem without columns, rows, or objectives.
    #[must_use]
    pub fn new(name: impl Into<String>) -> RawProblem {
        RawProblem {
            name: name.into(),
            cols: IndexVec::new(),
            rows: IndexVec::new(),
            objectives: Vec::new(),
            levels: Vec::new(),
        }
    }

    /// Adds up repeated columns and drops zeros, in ascending column order.
    pub(crate) fn merge_terms(terms: &[(OrigCol, Rational)]) -> Vec<(OrigCol, Rational)> {
        let mut merged: BTreeMap<OrigCol, Rational> = BTreeMap::new();
        for (col, value) in terms {
            *merged.entry(*col).or_default() += value;
        }
        merged.retain(|_, value| !value.is_zero());
        merged.into_iter().collect()
    }

    /// Appends a column and returns its index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Problem`] with [`problem::Error::Capacity`] when the index does not fit in `u32`.
    pub fn add_col(&mut self, column: RawColumn) -> Result<OrigCol, Error> {
        Ok(self
            .cols
            .push(column)
            .map_err(|err| err.with_kind(TableKind::Columns))?)
    }

    /// Appends a row and returns its index.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Problem`] with [`problem::Error::Capacity`] when the index does not fit in `u32`.
    pub fn add_row(&mut self, row: RawRow) -> Result<OrigRow, Error> {
        Ok(self
            .rows
            .push(row)
            .map_err(|err| err.with_kind(TableKind::Rows))?)
    }

    /// Appends an objective and returns its identifier.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Problem`] with [`problem::Error::Capacity`] when the index does not fit in `u32`.
    pub fn add_objective(&mut self, objective: RawObjective) -> Result<ObjectiveId, Error> {
        let len = self.objectives.len();
        let next_len = len
            .checked_add(1)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Objectives, usize::MAX))?;
        u32::try_from(next_len)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Objectives, next_len))?;
        let raw = u32::try_from(len)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Objectives, next_len))?;
        self.objectives.push(objective);
        Ok(ObjectiveId::new(raw))
    }

    /// Checks column references, ranges, binary bounds, and levels.
    ///
    /// # Errors
    ///
    /// Returns the first violation in the order columns, rows, objectives, levels.
    pub fn validate(&self) -> Result<(), Error> {
        for (_, column) in self.cols.iter() {
            let (lower, upper) = (column.bounds.lower(), column.bounds.upper());
            if column.kind == VarKind::Binary
                && !(lower.as_finite().is_some_and(|lower| !lower.is_negative())
                    && upper
                        .as_finite()
                        .is_some_and(|upper| *upper <= Rational::ONE))
            {
                return Err(problem::Error::InvalidBinaryBound {
                    name: column.name.clone(),
                }
                .into());
            }
        }
        for (row, entry) in self.rows.iter() {
            self.check_terms(&entry.name, &entry.terms)?;
            if matches!(&entry.constraint, RawConstraint::Range { lower, upper } if lower > upper) {
                return Err(Error::InvertedRange {
                    row,
                    name: entry.name.clone(),
                });
            }
        }
        for objective in &self.objectives {
            self.check_terms(&objective.name, &objective.terms)?;
        }
        for (index, level) in self.levels.iter().enumerate() {
            if level.objective.index() >= self.objectives.len() {
                return Err(problem::Error::InvalidObjectiveIndex {
                    index: level.objective.index(),
                }
                .into());
            }
            if !level.weight.is_positive() {
                return Err(problem::Error::NonPositiveWeight { index }.into());
            }
        }
        Ok(())
    }

    fn check_terms(&self, name: &str, terms: &[(OrigCol, Rational)]) -> Result<(), Error> {
        match terms.iter().find(|(col, _)| col.index() >= self.cols.len()) {
            Some(&(col, _)) => Err(problem::Error::InvalidColIndex {
                name: name.to_owned(),
                col,
            }
            .into()),
            None => Ok(()),
        }
    }
}
