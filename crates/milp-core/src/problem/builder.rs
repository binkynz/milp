//! Incremental, validating construction of a [`Problem`].

use std::cmp::Reverse;
use std::collections::BTreeMap;

use super::{Column, Constraint, ConstraintKind, Error, Level, Metadata, Objective, Problem};
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{Endpoint, VarKind};
use crate::index::IndexVec;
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
            check_bound(&column.name, *value)?;
        }
        if column.kind == VarKind::Binary
            && !(lower.as_finite().is_some_and(|&lower| lower >= 0)
                && upper.as_finite().is_some_and(|&upper| upper <= 1))
        {
            return Err(Error::InvalidBinaryBound { name: column.name });
        }
        check_slot(self.cols.len())?;
        Ok(self.cols.push(column)?)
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
                check_bound(&row.name, rhs)?;
            }
            ConstraintKind::Range { lower, upper } => {
                check_bound(&row.name, lower)?;
                check_bound(&row.name, upper)?;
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
        check_slot(self.rows.len())?;
        Ok(self.rows.push(row)?)
    }

    /// Adds an objective, merging repeated columns and dropping zeros, and returns its position.
    ///
    /// # Errors
    ///
    /// Returns an error when a column is unknown or a merged coefficient is past
    /// [`COEFFICIENT_LIMIT`].
    pub fn add_objective(&mut self, mut objective: Objective) -> Result<usize, Error> {
        objective.terms = self.merge_terms(&objective.name, &objective.terms)?;
        self.objectives.push(objective);
        Ok(self.objectives.len() - 1)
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
            if level.objective_index >= self.objectives.len() {
                return Err(Error::InvalidObjectiveIndex {
                    index: level.objective_index,
                });
            }
            if !level.weight.is_positive() {
                return Err(Error::NonPositiveWeight { index });
            }
        }
        self.levels.sort_by_key(|level| Reverse(level.priority));
        Ok(Problem {
            metadata: Metadata {
                name: self.name,
                col_count: self.cols.len(),
                row_count: self.rows.len(),
                obj_count: self.objectives.len(),
            },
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
                _ => Err(Error::CoefficientLimit {
                    name: name.to_owned(),
                    col,
                    value,
                }),
            })
            .collect()
    }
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

/// Checks that the next slot of a table of `len` entries has a `u32` index.
fn check_slot(len: usize) -> Result<(), Error> {
    crate::util::checked_u32(len)
        .map(|_| ())
        .ok_or(Error::CapacityExceeded)
}
