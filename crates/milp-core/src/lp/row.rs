//! Node LP row metadata and origins.

use milp_simplex::row;

use crate::lp::{column, domain};
use crate::model::level;
use crate::model::row as core_row;
use crate::space::validity;

/// Metadata for a row present in the node LP engine.
///
/// Stores exact integer terms, the requested range prior to engine clipping, the row's
/// [`Origin`], its clipped logical range (for cut rows), and its [`validity::Validity`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    id: row::Id,
    terms: Vec<(column::Id, i64)>,
    origin: Origin,
    range: row::Range,
    clipped: Option<domain::Interval>,
    validity: validity::Validity,
}

impl Row {
    /// Creates metadata for a node LP row with no clipped cut interval.
    pub fn new(
        id: row::Id,
        terms: Vec<(column::Id, i64)>,
        origin: Origin,
        range: row::Range,
        validity: validity::Validity,
    ) -> Row {
        Row {
            id,
            terms,
            origin,
            range,
            clipped: None,
            validity,
        }
    }

    /// Returns the LP engine row identifier.
    pub fn id(&self) -> row::Id {
        self.id
    }

    /// Returns the row's exact `(column, coefficient)` terms.
    pub fn terms(&self) -> &[(column::Id, i64)] {
        &self.terms
    }

    /// Returns whether the row came from the problem or from a cut.
    pub fn origin(&self) -> Origin {
        self.origin
    }

    /// Returns the row's requested range prior to engine clipping.
    pub fn range(&self) -> row::Range {
        self.range
    }

    /// Returns the clipped logical interval for a cut row, or `None` for a problem row.
    pub fn clipped(&self) -> Option<domain::Interval> {
        self.clipped
    }

    /// Returns the validity scope over which this row holds.
    pub fn validity(&self) -> validity::Validity {
        self.validity
    }

    /// Returns whether this row's validity reaches `level`.
    pub fn holds_at(&self, level: level::Id) -> bool {
        self.validity.reach().holds_at(level)
    }

    // A cut the engine took, with the range it clipped it to.
    pub(crate) fn cut(
        id: row::Id,
        terms: Vec<(column::Id, i64)>,
        range: row::Range,
        clipped: domain::Interval,
        validity: validity::Validity,
    ) -> Row {
        Row {
            id,
            terms,
            origin: Origin::Cut,
            range,
            clipped: Some(clipped),
            validity,
        }
    }

    // The same row holding where `validity` says: a local row attached at a node holds there as
    // the proof of its nearest listed ancestor says.
    pub(crate) fn rescoped(&self, validity: validity::Validity) -> Row {
        Row {
            validity,
            ..self.clone()
        }
    }

    // The same row at another id, in an engine rebuilt over it.
    pub(crate) fn moved(&self, id: row::Id) -> Row {
        Row { id, ..self.clone() }
    }
}

/// Source of a node LP row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Origin {
    /// Lowered from a row of the [`crate::model::problem::MipProblem`].
    Problem(core_row::Id),
    /// Appended as a cutting plane.
    Cut,
}
