//! Objective identifiers and objective-activation errors.

use std::fmt;

/// Identifier of a linear minimization objective stored in a [`crate::model::Model`].
///
/// Models may hold multiple objectives for lexicographic solves;
/// [`crate::session::Session::activate`] switches the active objective in place while preserving
/// the current basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    pub(crate) fn new(value: u32) -> Id {
        Id(value)
    }

    /// Returns the zero-based objective index.
    pub fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Id {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "objective {}", self.0)
    }
}

impl From<Id> for u32 {
    fn from(id: Id) -> u32 {
        id.0
    }
}

/// Errors returned when activating or replacing an objective via [`crate::session::Session`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The objective identifier does not belong to the engine's model.
    #[error("{0} is unknown")]
    Unknown(Id),
    /// An objective term referenced a column identifier not present in the model.
    #[error("{0} is not in the model")]
    UnknownColumn(crate::model::column::Id),
    /// An internal engine invariant failed while switching objectives.
    #[error(transparent)]
    Invariant(#[from] crate::session::InvariantError),
}
