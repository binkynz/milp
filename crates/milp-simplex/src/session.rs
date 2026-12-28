//! Incremental warm-start LP session over an unpresolved working [`Model`].
//!
//! [`Session`] never presolves silently so caller [`Var`] and [`Row`] handles and warm
//! bases stay stable across tighten/solve/restore cycles. Every bound update mutates both
//! `core.state_mut()` and `self.model` so exact certification and barrier always observe
//! the active working bounds.

use milp_core::domain::{BoundSide, Endpoint};

use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::SimplexPolicy;
use crate::slot::{Row, Var};
use crate::solve::SolveContext;
use crate::{bound, solve};

/// Incremental single-owner LP solving session supporting warm-started bound updates.
#[derive(Clone, Debug)]
pub struct Session {
    model: Model,
    core: SimplexCore,
}

impl Session {
    /// Creates a new incremental session from `model` and validated `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `policy` is invalid or basis initialization fails.
    pub fn new(model: Model, policy: SimplexPolicy) -> Result<Session, Error> {
        let core = SimplexCore::new(&model, policy)?;
        Ok(Session { model, core })
    }

    /// Solves the current working model using the warm-start basis in [`SimplexCore`].
    ///
    /// # Errors
    ///
    /// Returns [`Error`] on numerical failure, dimension mismatch, or internal invariants.
    pub fn solve(&mut self, control: &mut RunControl<'_>) -> Result<LpOutcome, Error> {
        solve::solve_core(&self.model, &mut self.core, control, SolveContext::Session)
    }

    /// Tightens one endpoint of variable `var` and synchronizes the working model.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `var` is invalid, the bound is unsupported, or the domain empties.
    pub fn tighten_var(
        &mut self,
        var: Var,
        side: BoundSide,
        bound_value: Endpoint<i64>,
    ) -> Result<Option<bound::Change>, Error> {
        let change = bound::tighten_var(self.core.state_mut(), var, side, bound_value)?;
        if change.is_some()
            && let Some(&updated) = self.core.state().bounds().get(var)
        {
            self.model.set_var_bound(var, updated)?;
        }
        Ok(change)
    }

    /// Tightens one endpoint of row `row` and synchronizes the working model.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `row` is invalid, the bound is unsupported, or the domain empties.
    pub fn tighten_row(
        &mut self,
        row: Row,
        side: BoundSide,
        bound_value: Endpoint<i64>,
    ) -> Result<Option<bound::Change>, Error> {
        let change = bound::tighten_row(self.core.state_mut(), row, side, bound_value)?;
        if change.is_some()
            && let Some(&updated) = self.core.state().row_bounds().get(row)
        {
            self.model.set_row_bound(row, updated)?;
        }
        Ok(change)
    }

    /// Restores a previous bound tightening record on both working state and model.
    ///
    /// # Errors
    ///
    /// Returns [`Error`] if `change` references an out-of-range variable or row.
    pub fn restore(&mut self, change: &bound::Change) -> Result<(), Error> {
        bound::restore(self.core.state_mut(), change)?;
        match change.target {
            bound::Target::Var(var) => {
                if let Some(&updated) = self.core.state().bounds().get(var) {
                    self.model.set_var_bound(var, updated)?;
                }
            }
            bound::Target::Row(row) => {
                if let Some(&updated) = self.core.state().row_bounds().get(row) {
                    self.model.set_row_bound(row, updated)?;
                }
            }
        }
        Ok(())
    }

    /// Borrows the synchronized working [`Model`].
    #[must_use]
    pub const fn model(&self) -> &Model {
        &self.model
    }

    /// Borrows the underlying [`SimplexCore`].
    #[must_use]
    pub const fn core(&self) -> &SimplexCore {
        &self.core
    }
}

#[cfg(test)]
mod tests;
