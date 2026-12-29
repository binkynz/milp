//! Incremental, validating construction of a [`Problem`].

use std::cmp::Reverse;
use std::collections::BTreeMap;

use super::{Column, Constraint, ConstraintKind, Error, Level, Metadata, Objective, Problem};
use crate::coord::{ObjectiveId, OrigCol, OrigRow};
use crate::domain::{Endpoint, VarKind};
use crate::index::{CapacityError, IndexVec, TableKind};
use crate::scale::{BOUND_LIMIT, COEFFICIENT_LIMIT};

/// Collects and checks the parts of a [`Problem`].
///
/// Columns must be added before the rows and objectives that use them. Levels may be added at any
/// time and are checked by [`build`](Self::build). A rejected part leaves the builder unchanged.
#[derive(Clone, Debug)]
pub struct Builder {
    name: String,
    cols: IndexVec<OrigCol, Column>,
    rows: IndexVec<OrigRow, Constraint>,
    objectives: Vec<Objective>,
    levels: Vec<Level>,
}

impl Builder {
    /// Starts an empty problem.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Builder {
        Builder {
            name: name.into(),
            cols: IndexVec::new(),
            rows: IndexVec::new(),
            objectives: Vec::new(),
            levels: Vec::new(),
        }
    }

    /// Adds a column and returns its index.
    ///
    /// # Errors
    ///
    /// Returns an error when a bound is past [`BOUND_LIMIT`], a binary column leaves `[0, 1]`, or
    /// the column table is full.
    pub fn add_col(&mut self, column: Column) -> Result<OrigCol, Error> {
        let (lower, upper) = (column.bounds.lower(), column.bounds.upper());
        for value in [lower, upper].into_iter().filter_map(Endpoint::as_finite) {
            Self::check_bound(&column.name, *value)?;
        }
        if column.kind == VarKind::Binary
            && !(lower.as_finite().is_some_and(|&lower| lower >= 0)
                && upper.as_finite().is_some_and(|&upper| upper <= 1))
        {
            return Err(Error::InvalidBinaryBound { name: column.name });
        }
        Ok(self
            .cols
            .push(column)
            .map_err(|err| err.with_kind(TableKind::Columns))?)
    }

    /// Adds a row, merging repeated columns and dropping zeros, and returns its index.
    ///
    /// # Errors
    ///
    /// Returns an error when a column is unknown, a merged coefficient is past
    /// [`COEFFICIENT_LIMIT`], a side is past [`BOUND_LIMIT`], a range is inverted, or the row table
    /// is full.
    pub fn add_row(&mut self, mut row: Constraint) -> Result<OrigRow, Error> {
        match row.kind {
            ConstraintKind::Le(rhs) | ConstraintKind::Eq(rhs) | ConstraintKind::Ge(rhs) => {
                Self::check_bound(&row.name, rhs)?;
            }
            ConstraintKind::Range { lower, upper } => {
                Self::check_bound(&row.name, lower)?;
                Self::check_bound(&row.name, upper)?;
                if lower > upper {
                    return Err(Error::InvertedRange {
                        name: row.name,
                        lower,
                        upper,
                    });
                }
            }
        }
        row.terms = self.merge_terms(&row.name, &row.terms)?;
        Ok(self
            .rows
            .push(row)
            .map_err(|err| err.with_kind(TableKind::Rows))?)
    }

    /// Adds an objective, merging repeated columns and dropping zeros, and returns its ID.
    ///
    /// # Errors
    ///
    /// Returns an error when a column is unknown, a merged coefficient is past
    /// [`COEFFICIENT_LIMIT`], or the objective count would exceed `u32::MAX`.
    pub fn add_objective(&mut self, mut objective: Objective) -> Result<ObjectiveId, Error> {
        objective.terms = self.merge_terms(&objective.name, &objective.terms)?;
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

    /// Adds an objective to a priority level.
    pub fn add_level(&mut self, level: Level) {
        self.levels.push(level);
    }

    /// Checks the levels, orders them by descending priority, and returns the finished problem.
    ///
    /// # Errors
    ///
    /// Returns an error when a level refers to an unknown objective or has a weight that is not
    /// positive.
    pub fn build(mut self) -> Result<Problem, Error> {
        for (index, level) in self.levels.iter().enumerate() {
            if level.objective.index() >= self.objectives.len() {
                return Err(Error::InvalidObjectiveIndex {
                    index: level.objective.index(),
                });
            }
            if !level.weight.is_positive() {
                return Err(Error::NonPositiveWeight { index });
            }
        }
        self.levels.sort_by_key(|level| Reverse(level.priority));
        Ok(Problem {
            metadata: Metadata { name: self.name },
            cols: self.cols,
            rows: self.rows,
            objectives: self.objectives,
            levels: self.levels,
        })
    }

    /// Sums repeated columns in `i128`, which cannot overflow for any slice of words.
    fn merge_terms(
        &self,
        name: &str,
        terms: &[(OrigCol, i64)],
    ) -> Result<Vec<(OrigCol, i64)>, Error> {
        let mut merged: BTreeMap<OrigCol, i128> = BTreeMap::new();
        for &(col, value) in terms {
            if col.index() >= self.cols.len() {
                return Err(Error::InvalidColIndex {
                    name: name.to_owned(),
                    col,
                });
            }
            *merged.entry(col).or_default() += i128::from(value);
        }
        merged
            .into_iter()
            .filter(|&(_, value)| value != 0)
            .map(|(col, value)| match i64::try_from(value) {
                Ok(word) if word.unsigned_abs() <= COEFFICIENT_LIMIT.unsigned_abs() => {
                    Ok((col, word))
                }
                Ok(_) | Err(_) => Err(Error::CoefficientLimit {
                    name: name.to_owned(),
                    col,
                    value,
                }),
            })
            .collect()
    }
    fn check_bound(name: &str, value: i64) -> Result<(), Error> {
        if value.unsigned_abs() > BOUND_LIMIT.unsigned_abs() {
            return Err(Error::BoundLimit {
                name: name.to_owned(),
                value,
            });
        }
        Ok(())
    }
}
