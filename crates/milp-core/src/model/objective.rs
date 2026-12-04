//! Linear objectives, objective identifiers, and the problem's objective-and-level collection.

use crate::model::{column, level};

/// One linear objective's minimized cost terms.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Objective {
    terms: Vec<(column::Id, i64)>,
}

impl Objective {
    /// Creates an objective from canonical `(column::Id, i64)` cost terms.
    pub fn new(terms: Vec<(column::Id, i64)>) -> Objective {
        Objective { terms }
    }

    /// Returns the objective's cost terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }
}

/// Collection of a problem's linear [`Objective`]s and ordered lexicographic [`level::Level`]s.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Objectives {
    objectives: Vec<Objective>,
    levels: Vec<level::Level>,
}

impl Objectives {
    /// Builds an objectives-and-levels store.
    pub fn new(objectives: Vec<Objective>, levels: Vec<level::Level>) -> Objectives {
        Objectives { objectives, levels }
    }

    /// Returns all objectives in canonical [`Id`] order.
    pub fn objectives(&self) -> &[Objective] {
        &self.objectives
    }

    /// Looks up an objective by its [`Id`].
    pub fn objective(&self, id: Id) -> Option<&Objective> {
        self.objectives.get(id.slot())
    }

    /// Iterates over all `(level::Id, &level::Level)` pairs in lexicographic priority order.
    pub fn levels(&self) -> impl Iterator<Item = (level::Id, &level::Level)> + '_ {
        (0_u32..)
            .zip(&self.levels)
            .map(|(slot, level)| (level::Id::new(slot), level))
    }

    /// Looks up a level by its [`level::Id`].
    pub fn level(&self, id: level::Id) -> Option<&level::Level> {
        self.levels.get(id.slot())
    }
}

/// Dense objective identifier assigned in insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Id(u32);

impl Id {
    /// Wraps a zero-based objective slot index.
    pub fn new(slot: u32) -> Id {
        Id(slot)
    }

    /// Returns the raw `u32` slot index.
    pub fn get(self) -> u32 {
        self.0
    }

    /// Returns the slot index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}
