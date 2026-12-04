//! Read-only floating-point view of the iterate from the most recent solve.
//!
//! A read-only view of the last solve's iterate that borrows the engine, so a caller can steer by it while reading changes nothing a later solve looks at.

use crate::{basis, column, engine, row, solution};

/// Read-only view of the primal values, row activities, and basis statuses at the end of the
/// most recent optimal or budget-stopped solve.
///
/// Returned by [`engine::Engine::iterate`] while no state-mutating call has intervened. Values
/// are floating-point and for steering only (and need not be primal feasible after a budget stop);
/// reading through this view never alters solver state or continuation.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct Iterate<'e> {
    view: solution::View<'e>,
}

impl<'e> Iterate<'e> {
    pub(crate) fn new(engine: &'e engine::Engine) -> Iterate<'e> {
        Iterate {
            view: solution::View::new(engine),
        }
    }

    /// Returns the basis [`basis::Status`] of structural `column`, or `None` if unknown.
    pub fn status(&self, column: column::Id) -> Option<basis::Status> {
        self.view.status(column)
    }

    /// Returns the basis [`basis::Status`] of `row`'s logical variable, or `None` if unknown.
    pub fn row_status(&self, row: row::Id) -> Option<basis::Status> {
        self.view.row_status(row)
    }

    /// Returns the floating-point primal value of `column` in model units, or `None` if unknown.
    pub fn value(&self, column: column::Id) -> Option<f64> {
        self.view.value(column)
    }

    /// Iterates over all structural columns and their floating-point primal values in model units.
    pub fn values(&self) -> impl Iterator<Item = (column::Id, f64)> + '_ {
        self.view.values()
    }

    /// Returns the floating-point activity `a^T x` of `row` in model units, or `None` if unknown.
    pub fn activity(&self, row: row::Id) -> Option<f64> {
        self.view.activity(row)
    }
}
