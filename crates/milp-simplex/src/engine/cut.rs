//! Global cut appending errors and batch accounting modes.
//!
//! Validate every row in a cut batch before mutating state and optionally charge batched appends as individual rows, so callers get atomic refusal and stable counter-based paths.

use crate::engine::{self, cut};
use crate::index::Key as _;
use crate::model::{
    self, column, row, term, {activity, builder},
};
use crate::slot;

/// Controls how [`crate::engine::Engine::append_rows`] charges deterministic work counters and
/// advances the row-set version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charge {
    /// Charge the batch as one refactorization, one weight pass over the new positions, and one
    /// advance of the row-set version.
    Batch,
    /// Refactorize once while recording the same work debt, refactorization counts, scans, and
    /// row-set version advances as appending each row individually with
    /// [`crate::engine::Engine::append_row`].
    Rows,
}

/// Errors returned when appending a cut row via [`crate::engine::Engine::append_row`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// A cut term referenced a column identifier not present in the model.
    #[error("{0} is not in the model")]
    UnknownColumn(column::Id),
    /// The cut's requested range does not intersect its activity range over built column boxes.
    #[error(
        "range {range:?} cannot meet the row's activity range [{activity_lower}, {activity_upper}]"
    )]
    UnreachableRange {
        /// The requested row range.
        range: row::Range,
        /// Minimum attainable row activity over built column bounds.
        activity_lower: i128,
        /// Maximum attainable row activity over built column bounds.
        activity_upper: i128,
    },
    /// The cut's clipped range exceeds [`column::Bounds::LIMIT`].
    #[error(
        "range {range:?} clipped to the row's activity range [{activity_lower}, {activity_upper}] is beyond the model's magnitude limit"
    )]
    RowNotRepresentable {
        /// The requested row range.
        range: row::Range,
        /// Minimum attainable row activity over built column bounds.
        activity_lower: i128,
        /// Maximum attainable row activity over built column bounds.
        activity_upper: i128,
    },
    /// Appending the cut would exceed a model dimension or nonzero limit.
    #[error("too many {quantity:?}")]
    TooMany {
        /// The exceeded model dimension.
        quantity: builder::Quantity,
    },
    /// An internal engine invariant failed while appending the cut.
    #[error(transparent)]
    Invariant(#[from] engine::InvariantError),
}

// A cut goes through the builder's own row checks; the errors only a whole model can raise
// cannot come from them.
impl From<builder::Error> for Error {
    fn from(error: builder::Error) -> Error {
        match error {
            builder::Error::UnknownColumn { column } => Error::UnknownColumn(column),
            builder::Error::UnreachableRange {
                range,
                activity_lower,
                activity_upper,
            } => Error::UnreachableRange {
                range,
                activity_lower,
                activity_upper,
            },
            builder::Error::RowNotRepresentable {
                range,
                activity_lower,
                activity_upper,
            } => Error::RowNotRepresentable {
                range,
                activity_lower,
                activity_upper,
            },
            builder::Error::TooMany { quantity } => Error::TooMany { quantity },
            builder::Error::ObjectiveNotRepresentable { .. } | builder::Error::NoObjective => {
                Error::Invariant(engine::InvariantError {
                    at: "cut from builder",
                })
            }
        }
    }
}

/// Errors returned by [`crate::engine::Engine::append_rows`].
///
/// Every row in the batch is validated before mutating the engine; a [`BatchError::Refused`]
/// leaves the engine untouched.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum BatchError {
    /// A row in the batch failed validation before any cut was applied.
    #[error("row {at} of the batch: {error}")]
    Refused {
        /// Zero-based index of the first rejected row in the input batch.
        at: usize,
        /// Why that row was rejected.
        error: Error,
    },
    /// An internal engine invariant failed while applying the validated batch.
    #[error(transparent)]
    Invariant(#[from] engine::InvariantError),
}

// A batch of rows each checked as `Builder::row` checks one, against the model with the
// batch's earlier rows already in it, so the limits hold once every row is added. Every row is
// checked before any is appended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Accepted {
    rows: Vec<Checked>,
}

impl Accepted {
    pub(crate) fn new(
        model: &model::Model,
        rows: impl IntoIterator<Item = (term::Terms, row::Range)>,
    ) -> Result<Accepted, cut::BatchError> {
        let mut added = vec![0_u32; model.columns() as usize];
        let mut nonzeros = model.nonzeros();
        let mut accepted = Vec::new();

        for (at, (terms, range)) in rows.into_iter().enumerate() {
            let count = u32::try_from(accepted.len())
                .ok()
                .and_then(|count| model.rows().checked_add(count))
                .unwrap_or(u32::MAX);
            let appearances = |var: slot::Var| {
                let extra = added.get(var.slot()).copied().unwrap_or(0);
                model.appearances(var).saturating_add(extra)
            };
            let checked = Checked::extending(model, &terms, range, count, nonzeros, appearances)
                .map_err(|error| cut::BatchError::Refused { at, error })?;

            let entries = checked.entries().as_slice();
            nonzeros = nonzeros.saturating_add(u64::try_from(entries.len()).unwrap_or(u64::MAX));
            for &(var, _) in entries {
                if let Some(count) = added.get_mut(var.slot()) {
                    *count = count.saturating_add(1);
                }
            }
            accepted.push(checked);
        }
        Ok(Accepted { rows: accepted })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub(crate) fn len(&self) -> usize {
        self.rows.len()
    }

    // The batch's entries, every row's together.
    pub(crate) fn nonzeros(&self) -> u64 {
        self.rows
            .iter()
            .map(|row| u64::try_from(row.entries().as_slice().len()).unwrap_or(u64::MAX))
            .fold(0, u64::saturating_add)
    }

    // Each row's logical box, in order.
    pub(crate) fn bounds(&self) -> impl Iterator<Item = column::Bounds> + '_ {
        self.rows.iter().map(Checked::bounds)
    }

    pub(crate) fn into_rows(self) -> Vec<Checked> {
        self.rows
    }
}

// A row that passed the checks `Builder::row` makes, against the model it will extend: its
// columns exist, the limits hold once it is added, and its range is clipped to its activity
// range over the model's boxes, so it is valid whatever the current bounds are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Checked {
    range: row::Clipped,
    entries: model::Entries,
}

impl Checked {
    pub(crate) fn new(
        model: &model::Model,
        terms: &term::Terms,
        range: row::Range,
    ) -> Result<Checked, cut::Error> {
        let limits = builder::Limits::STANDARD;
        limits.row(model.rows())?;
        let line = activity::Line::resolve((model.boxes(), model.column_steering()), terms)?;
        limits.nonzeros(model.nonzeros(), line.entries().len())?;
        for &(var, _) in line.entries().as_slice() {
            limits.column_nonzeros(model.appearances(var))?;
        }
        let range = line.activity().clip(range)?;

        Ok(Checked {
            range,
            entries: line.into_entries(),
        })
    }

    // The same checks against the model with earlier rows of a batch added to it: `rows` rows,
    // `nonzeros` nonzeros, and `appearances` of each column.
    pub(crate) fn extending(
        model: &model::Model,
        terms: &term::Terms,
        range: row::Range,
        rows: u32,
        nonzeros: u64,
        appearances: impl Fn(slot::Var) -> u32,
    ) -> Result<Checked, cut::Error> {
        let limits = builder::Limits::STANDARD;
        limits.row(rows)?;
        let line = activity::Line::resolve((model.boxes(), model.column_steering()), terms)?;
        limits.nonzeros(nonzeros, line.entries().len())?;
        for &(var, _) in line.entries().as_slice() {
            limits.column_nonzeros(appearances(var))?;
        }
        let range = line.activity().clip(range)?;

        Ok(Checked {
            range,
            entries: line.into_entries(),
        })
    }

    pub(crate) fn entries(&self) -> &model::Entries {
        &self.entries
    }

    // The box of the new row's logical.
    pub(crate) fn bounds(&self) -> column::Bounds {
        self.range.bounds()
    }

    pub(crate) fn into_parts(self) -> (row::Clipped, model::Entries) {
        (self.range, self.entries)
    }
}
