//! Objective identifiers and objective-activation errors.

use std::fmt;

use crate::engine;

/// Identifier of a linear minimization objective stored in a [`crate::model::Model`].
///
/// Models may hold multiple objectives for lexicographic solves; [`crate::engine::Engine::activate`]
/// switches the active objective in place while preserving the current basis.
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

/// Errors returned when activating or replacing an objective via [`crate::engine::Engine`].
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
    Invariant(#[from] engine::InvariantError),
}

#[cfg(test)]
mod tests {
    use std::fmt;

    use crate::engine;
    use crate::model::objective;

    fn assert_clone_eq<T: Clone + PartialEq + fmt::Debug>(value: &T, expected: &T) {
        assert_eq!(value.clone(), *expected);
    }

    fn assert_copy_eq<T: Copy + Eq>() {}

    #[test]
    fn error_is_copy_and_comparable() {
        assert_copy_eq::<objective::Error>();
        let unknown = objective::Error::Unknown(objective::Id::new(2));
        let copied = unknown;
        assert_eq!(unknown, copied);
        assert_clone_eq(&unknown, &copied);

        let fault = objective::Error::Invariant(engine::InvariantError { at: "test" });
        let fault_copy = fault;
        assert_eq!(fault, fault_copy);
        assert_clone_eq(&fault, &fault_copy);
        assert_ne!(unknown, fault);
    }
}
