//! Single-column bound tightenings on a node LP.

use milp_simplex::bound;

use crate::lp::{column, formulation};

/// One bound tightening on a node LP column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Change {
    column: column::Id,
    side: bound::Side,
    value: i64,
}

impl Change {
    /// Creates a bound change on `column` for `side` at `value`.
    pub fn new(column: column::Id, side: bound::Side, value: i64) -> Change {
        Change {
            column,
            side,
            value,
        }
    }

    /// Returns the node LP column targeted by this bound change.
    pub fn column(&self) -> column::Id {
        self.column
    }

    /// Returns which side of the column box is tightened.
    pub fn side(&self) -> bound::Side {
        self.side
    }

    /// Returns the new bound value.
    pub fn value(&self) -> i64 {
        self.value
    }

    /// Returns whether a column box `[lower, upper]` already satisfies this bound.
    pub fn met(&self, lower: i64, upper: i64) -> bool {
        match self.side {
            bound::Side::Lower => lower >= self.value,
            bound::Side::Upper => upper <= self.value,
        }
    }

    /// Translates a problem-level bound change onto the matching node LP column slot.
    ///
    /// Returns `None` if `formulation` has no column at `change.column()`.
    pub fn of(
        formulation: &formulation::Formulation,
        change: crate::space::change::Change,
    ) -> Option<Change> {
        Some(Change::new(
            formulation.column(change.column())?,
            change.side(),
            change.value(),
        ))
    }

    /// Returns the equivalent problem-level bound change.
    pub fn problem(&self) -> crate::space::change::Change {
        crate::space::change::Change::new(self.column.problem(), self.side, self.value)
    }
}
