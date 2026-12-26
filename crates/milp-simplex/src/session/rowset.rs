//! Appending rows with basic logicals, row deactivation, and session compaction.

use milp_core::index::Key as _;

use crate::bound::proof;
use crate::model::{self, activity, builder, column, row, term};
use crate::session::{self, driver, engine, rebuilt, snapshot};
use crate::{basis as shared_basis, scale, slot};

impl super::Session {
    /// Appends one global cut row (`terms ∈ range`) valid across the entire search, advancing the
    /// row-set version and invalidating any held hot start.
    ///
    /// Not trailed: [`Session::undo`](session::Session::undo) never removes appended rows, and
    /// existing marks stay valid. Validated before mutating state; fails with [`Error`]
    /// without changing the engine.
    pub fn append_row(&mut self, terms: term::Terms, range: row::Range) -> Result<row::Id, Error> {
        let checked = Checked::new(self.spec.problem.model(), &terms, range)?;

        Ok(self.append_checked(checked)?)
    }

    /// Appends a batch of global cut rows in order with a single refactorization, charging work
    /// and advancing the row-set version according to `charge`.
    ///
    /// Every row is validated before mutating state; fails with [`BatchError::Refused`]
    /// naming the first rejected row without changing the engine. An empty iterator is a no-op.
    pub fn append_rows(
        &mut self,
        rows: impl IntoIterator<Item = (term::Terms, row::Range)>,
        charge: Charge,
    ) -> Result<Vec<row::Id>, BatchError> {
        let accepted = Accepted::new(self.spec.problem.model(), rows)?;
        if accepted.is_empty() {
            return Ok(Vec::new());
        }
        if charge == Charge::Rows && self.spec.problem.model().rows() == 0 {
            return accepted
                .into_rows()
                .into_iter()
                .map(|checked| Ok(self.append_checked(checked)?))
                .collect();
        }
        let bounds: Vec<column::Bounds> = accepted.bounds().collect();
        let nonzeros = accepted.nonzeros();
        let count = u32::try_from(accepted.len()).map_err(|_| session::InvariantError {
            at: &"engine::append_rows",
        })?;
        check_append_scaling(
            self.spec.problem.model(),
            &self.body.scaling,
            count,
            &"rowset::append_rows logical",
            &"rowset::append_rows scaling",
        )?;
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        let body = &mut *self.body;
        let ids = self.spec.problem.extend(&mut body.scaling, accepted);
        let scaling = &body.scaling;

        let logicals: Vec<(column::Bounds, f64, f64)> = ids
            .iter()
            .zip(bounds)
            .map(|(&row, bounds)| {
                let row = slot::Row::from(row);
                let logical = scaling.logical_of(row).ok_or(session::InvariantError {
                    at: &"rowset::append_rows logical",
                })?;
                let strict = scaling.strict(logical);
                let factor = scaling.factor(row).ok_or(session::InvariantError {
                    at: &"rowset::append_rows scaling",
                })?;
                Ok((bounds, factor, strict))
            })
            .collect::<Result<Vec<_>, session::InvariantError>>()?;
        body.state.extend(&logicals, scaling, charge)?;
        self.proofs.proof.forget(&mut self.stats.counters);
        *self.proofs.proof = proof::Proof::new();
        self.history.hot.forget();
        self.history.version = match charge {
            Charge::Batch => self.history.version.following(),
            Charge::Rows => (0..count).fold(self.history.version, |version, _| version.following()),
        };
        body.engines.dual_mut().extend(
            &mut body.basis,
            &mut body.state,
            scaling,
            &mut self.stats.counters,
            (count, nonzeros),
            charge,
        )?;
        body.engines
            .apply_change(engine::StateChange::RowsGrown { scaling });
        self.tally();
        Ok(ids)
    }

    /// Deactivates `rows` by freeing their logical bounds to their implied activity ranges and
    /// skipping them during pricing, without removing them from the model.
    ///
    /// Not trailed. Advances [`Session::version`](session::Session::version) only when at least one
    /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] or
    /// [`row::DeactivationError::Unrepresentable`] (without mutating the engine) if a row's
    /// activity range exceeds [`column::Bounds::LIMIT`].
    pub fn deactivate(&mut self, rows: &[row::Id]) -> Result<row::Version, row::DeactivationError> {
        let (model, body) = (self.spec.problem.model(), &mut *self.body);

        if body.state.deactivate(model, &body.scaling, rows)? {
            self.reshaped();
        }
        Ok(self.history.version)
    }

    /// Restores the active ranges of previously deactivated `rows` (including any box changes
    /// unwound by [`Session::undo`](session::Session::undo) in the meantime).
    ///
    /// Not trailed. Advances [`Session::version`](session::Session::version) only when at least one
    /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] if any row is unknown.
    pub fn reactivate(&mut self, rows: &[row::Id]) -> Result<row::Version, row::DeactivationError> {
        let (model, body) = (self.spec.problem.model(), &mut *self.body);

        if body.state.reactivate(model, &body.scaling, rows)? {
            self.reshaped();
        }
        Ok(self.history.version)
    }

    /// Builds a compacted engine containing only active rows not listed in `drop`, returning the
    /// new engine, row [`crate::model::row::Renumbering`], and basis start status.
    ///
    /// Carries the basis (repairing dropped nonbasic logicals when possible) and optionally
    /// preserves pricing weights per `weights`. Fails with
    /// [`RebuildError::UnknownRow`](session::RebuildError::UnknownRow) if any row in `drop` is
    /// unknown.
    pub fn rebuild(
        &self,
        drop: &[row::Id],
        weights: snapshot::Weights,
    ) -> Result<rebuilt::Rebuilt, session::RebuildError> {
        rebuilt::Rebuilt::of(self, drop, weights)
    }

    // A checked row appended: the model and the state grow by it and its new logical is basic,
    // its refactorisation and weight owed to the next solve.
    fn append_checked(&mut self, checked: Checked) -> Result<row::Id, session::InvariantError> {
        let bounds = checked.bounds();
        check_append_scaling(
            self.spec.problem.model(),
            &self.body.scaling,
            1,
            &"rowset::append_checked logical",
            &"rowset::append_checked scaling",
        )?;
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        let body = &mut *self.body;
        let row = self.spec.problem.append(&mut body.scaling, checked);
        let scaling = &body.scaling;

        let row_slot = slot::Row::from(row);
        let logical = scaling
            .logical_of(row_slot)
            .ok_or(session::InvariantError {
                at: &"rowset::append_checked logical",
            })?;
        let strict = scaling.strict(logical);
        let factor = scaling.factor(row_slot).ok_or(session::InvariantError {
            at: &"rowset::append_checked scaling",
        })?;
        body.state.append(bounds, factor, strict, scaling)?;
        self.proofs.proof.forget(&mut self.stats.counters);
        *self.proofs.proof = proof::Proof::new();
        self.history.hot.forget();
        self.history.version = self.history.version.following();
        body.engines.dual_mut().append(
            &mut body.basis,
            &mut body.state,
            scaling,
            &mut self.stats.counters,
        )?;
        body.engines
            .apply_change(engine::StateChange::RowsGrown { scaling });
        self.tally();
        Ok(row)
    }

    // After rows were deactivated or reactivated: the boxes changed under any continuation,
    // tableau, held start or settled optimum, and the row set has a new version.
    fn reshaped(&mut self) {
        self.history.continuation = driver::Continuation::Fresh;
        self.conclude(shared_basis::Optimum::Lost);
        self.proofs.proof.forget(&mut self.stats.counters);
        self.proofs.proof.unbind();
        self.history.hot.forget();
        self.history.version = self.history.version.following();
        self.body
            .engines
            .apply_change(engine::StateChange::BoxChanged);
    }
}

fn check_append_scaling(
    model: &model::Model,
    scaling: &scale::Scaling,
    count: u32,
    at_logical: &'static &'static str,
    at_scaling: &'static &'static str,
) -> Result<(), session::InvariantError> {
    let old_rows = model.rows();
    let structurals = model.columns();
    if scaling.rows() != old_rows || scaling.structurals() != structurals {
        return Err(session::InvariantError { at: at_scaling });
    }
    let new_rows = old_rows
        .checked_add(count)
        .ok_or(session::InvariantError { at: at_logical })?;
    if new_rows.checked_add(structurals).is_none() {
        return Err(session::InvariantError { at: at_logical });
    }
    Ok(())
}

/// Controls how [`crate::session::Session::append_rows`] charges deterministic work counters and
/// advances the row-set version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Charge {
    /// Charge the batch as one refactorization, one weight pass over the new positions, and one
    /// advance of the row-set version.
    Batch,
    /// Refactorize once while recording the same work debt, refactorization counts, scans, and
    /// row-set version advances as appending each row individually with
    /// [`crate::session::Session::append_row`].
    Rows,
}

/// Errors returned when appending a cut row via [`crate::session::Session::append_row`].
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
    Invariant(#[from] crate::session::InvariantError),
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
            builder::Error::NoObjective => Error::Invariant(session::InvariantError {
                at: &"cut from builder",
            }),
        }
    }
}

/// Errors returned by [`crate::session::Session::append_rows`].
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
    Invariant(#[from] crate::session::InvariantError),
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
    ) -> Result<Accepted, BatchError> {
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
                .map_err(|error| BatchError::Refused { at, error })?;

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
    ) -> Result<Checked, Error> {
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
    ) -> Result<Checked, Error> {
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
