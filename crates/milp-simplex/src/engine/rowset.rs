//! Appending rows with basic logicals and a dual simplex warm restart, beside row deactivation and engine compaction.
//!
//! Batch checked against the model before any change (cut/accepted.rs); one transpose, rescale and refactorisation and one version move per batch; weights carried; not trailed.
//!
//! # References
//!
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use crate::bound::proof;
use crate::engine::{self, basis, cut, rebuilt, run};
use crate::model::{column, row, term};
use crate::{dual, slot};

impl engine::Engine {
    /// Appends one global cut row (`terms ∈ range`) valid across the entire search, advancing the
    /// row-set version and invalidating any held hot start.
    ///
    /// Not trailed: [`Engine::undo`](engine::Engine::undo) never removes appended rows, and
    /// existing marks stay valid. Validated before mutating state; fails with [`cut::Error`]
    /// without changing the engine.
    pub fn append_row(
        &mut self,
        terms: term::Terms,
        range: row::Range,
    ) -> Result<row::Id, cut::Error> {
        let checked = cut::Checked::new(self.spec.problem.model(), &terms, range)?;

        Ok(self.append_checked(checked)?)
    }

    /// Appends a batch of global cut rows in order with a single refactorization, charging work
    /// and advancing the row-set version according to `charge`.
    ///
    /// Every row is validated before mutating state; fails with [`cut::BatchError::Refused`]
    /// naming the first rejected row without changing the engine. An empty iterator is a no-op.
    pub fn append_rows(
        &mut self,
        rows: impl IntoIterator<Item = (term::Terms, row::Range)>,
        charge: cut::Charge,
    ) -> Result<Vec<row::Id>, cut::BatchError> {
        let accepted = cut::Accepted::new(self.spec.problem.model(), rows)?;
        if accepted.is_empty() {
            return Ok(Vec::new());
        }
        if charge == cut::Charge::Rows && self.spec.problem.model().rows() == 0 {
            return accepted
                .into_rows()
                .into_iter()
                .map(|checked| Ok(self.append_checked(checked)?))
                .collect();
        }
        let bounds: Vec<column::Bounds> = accepted.bounds().collect();
        let nonzeros = accepted.nonzeros();
        let count = u32::try_from(accepted.len()).map_err(|_| engine::InvariantError {
            at: "engine::append_rows",
        })?;
        self.history.continuation = run::Continuation::Fresh;
        self.dual.conclude(dual::Optimum::Lost);
        let ids = self.spec.problem.extend(accepted);
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

        let logicals: Vec<(column::Bounds, f64, f64)> = ids
            .iter()
            .zip(bounds)
            .map(|(&row, bounds)| {
                let row = slot::Row::from(row);
                let strict = scaling
                    .logical_of(row)
                    .map_or(1.0, |var| scaling.strict(var));
                (bounds, scaling.factor(row).unwrap_or(1.0), strict)
            })
            .collect();
        self.state.extend(&logicals, scaling, charge)?;
        self.proofs.proof.forget(&mut self.stats.counters);
        self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
        self.history.hot.forget();
        self.history.version = match charge {
            cut::Charge::Batch => self.history.version.following(),
            cut::Charge::Rows => {
                (0..count).fold(self.history.version, |version, _| version.following())
            }
        };
        self.dual.extend(
            &mut self.state,
            scaling,
            &mut self.stats.counters,
            (count, nonzeros),
            charge,
        )?;
        self.tally();
        Ok(ids)
    }

    /// Deactivates `rows` by freeing their logical bounds to their implied activity ranges and
    /// skipping them during pricing, without removing them from the model.
    ///
    /// Not trailed. Advances [`Engine::version`](engine::Engine::version) only when at least one
    /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] or
    /// [`row::DeactivationError::Unrepresentable`] (without mutating the engine) if a row's
    /// activity range exceeds [`column::Bounds::LIMIT`].
    pub fn deactivate(&mut self, rows: &[row::Id]) -> Result<row::Version, row::DeactivationError> {
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

        if self.state.deactivate(model, scaling, rows)? {
            self.reshaped();
        }
        Ok(self.history.version)
    }

    /// Restores the active ranges of previously deactivated `rows` (including any box changes
    /// unwound by [`Engine::undo`](engine::Engine::undo) in the meantime).
    ///
    /// Not trailed. Advances [`Engine::version`](engine::Engine::version) only when at least one
    /// row changes state. Fails with [`row::DeactivationError::UnknownRow`] if any row is unknown.
    pub fn reactivate(&mut self, rows: &[row::Id]) -> Result<row::Version, row::DeactivationError> {
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

        if self.state.reactivate(model, scaling, rows)? {
            self.reshaped();
        }
        Ok(self.history.version)
    }

    /// Builds a compacted engine containing only active rows not listed in `drop`, returning the
    /// new engine, row [`crate::model::row::Renumbering`], and basis start status.
    ///
    /// Carries the basis (repairing dropped nonbasic logicals when possible) and optionally
    /// preserves pricing weights per `weights`. Fails with
    /// [`RebuildError::UnknownRow`](engine::RebuildError::UnknownRow) if any row in `drop` is
    /// unknown.
    pub fn rebuild(
        &self,
        drop: &[row::Id],
        weights: basis::Weights,
    ) -> Result<rebuilt::Rebuilt, engine::RebuildError> {
        rebuilt::Rebuilt::of(self, drop, weights)
    }

    // A checked row appended: the model and the state grow by it and its new logical is basic,
    // its refactorisation and weight owed to the next solve.
    fn append_checked(&mut self, checked: cut::Checked) -> Result<row::Id, engine::InvariantError> {
        let bounds = checked.bounds();
        self.history.continuation = run::Continuation::Fresh;
        self.dual.conclude(dual::Optimum::Lost);
        let row = self.spec.problem.append(checked);
        let (model, scaling) = (self.spec.problem.model(), self.spec.problem.scaling());

        let strict = scaling
            .logical_of(slot::Row::from(row))
            .map_or(1.0, |var| scaling.strict(var));
        self.state.append(
            bounds,
            scaling.factor(slot::Row::from(row)).unwrap_or(1.0),
            strict,
            scaling,
        )?;
        self.proofs.proof.forget(&mut self.stats.counters);
        self.proofs.proof = proof::Proof::new(model.rows(), model.columns());
        self.history.hot.forget();
        self.history.version = self.history.version.following();
        self.dual
            .append(&mut self.state, scaling, &mut self.stats.counters)?;
        self.tally();
        Ok(row)
    }

    // After rows were deactivated or reactivated: the boxes changed under any continuation,
    // tableau, held start or settled optimum, and the row set has a new version.
    fn reshaped(&mut self) {
        self.history.continuation = run::Continuation::Fresh;
        self.dual.conclude(dual::Optimum::Lost);
        self.proofs.proof.forget(&mut self.stats.counters);
        self.proofs.proof.unbind();
        self.history.hot.forget();
        self.history.version = self.history.version.following();
    }
}
