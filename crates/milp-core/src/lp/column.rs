//! Node LP column identifiers.

use milp_simplex::column;

/// Identifier of a column in the node LP.
///
/// Shares the same zero-based slot index as the corresponding [`crate::model::column::Id`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(column::Id);

impl Id {
    /// Wraps an engine column identifier as a node LP column identifier.
    pub fn new(column: column::Id) -> Id {
        Id(column)
    }

    /// Returns the underlying LP engine column identifier.
    pub fn column(self) -> column::Id {
        self.0
    }

    /// Returns the corresponding problem column identifier at the same slot.
    pub fn problem(self) -> crate::model::column::Id {
        crate::model::column::Id::new(self.0.get())
    }

    /// Returns the zero-based dense slot index of this column.
    pub fn slot(self) -> usize {
        self.0.get() as usize
    }
}
