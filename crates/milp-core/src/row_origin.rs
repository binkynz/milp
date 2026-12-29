//! Provenance of constraint rows.
//!
//! [`RowRef`] records where a row came from: the input problem, a separated cut, the cut pool, a
//! branching decision, a lazy constraint family, or solver bookkeeping. Every reference is a small
//! `Copy` value whose payload exists only for the variants it applies to, so diagnostics and
//! certificates can name a row without holding on to it.

use std::fmt;

use crate::coord::{CutId, FamilyId, NodeId, OrigRow};

/// Separator family that derived a cutting plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutFamily {
    /// Gomory mixed-integer cut read from a tableau row.
    Gomory,
    /// Mixed-integer rounding of an aggregated row.
    Mir,
    /// Knapsack cover inequality.
    Cover,
    /// Clique inequality over conflicting binaries.
    Clique,
    /// Flow cover inequality.
    FlowCover,
    /// Implied bound inequality.
    ImpliedBound,
    /// Lift-and-project (disjunctive) cut.
    LiftAndProject,
    /// Pure integer rounding of a combination of rows.
    Rounding,
    /// Cut supplied by the caller while solving.
    UserLazy,
    /// Any other family, by its registered identifier.
    Other(FamilyId),
}

impl fmt::Display for CutFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            CutFamily::Gomory => "gomory",
            CutFamily::Mir => "mir",
            CutFamily::Cover => "cover",
            CutFamily::Clique => "clique",
            CutFamily::FlowCover => "flow-cover",
            CutFamily::ImpliedBound => "implied-bound",
            CutFamily::LiftAndProject => "lift-and-project",
            CutFamily::Rounding => "rounding",
            CutFamily::UserLazy => "user-lazy",
            CutFamily::Other(family) => return fmt::Display::fmt(family, formatter),
        })
    }
}

/// Reference to a cut pool entry, valid only while the pool still holds the same stamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StampedPoolRef {
    /// Cut stored in the pool.
    pub cut: CutId,
    /// Pool generation in which the reference was taken.
    pub stamp: u64,
}

/// Origin of a constraint row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowRef {
    /// Row of the input problem.
    Original(OrigRow),
    /// Separated cutting plane.
    Cut {
        /// Identifier of the cut.
        id: CutId,
        /// Separator family that derived it.
        family: CutFamily,
    },
    /// Cut taken from the pool.
    Pool(StampedPoolRef),
    /// Row added by the branching decision of a search node.
    Branch {
        /// Node that owns the decision.
        node: NodeId,
    },
    /// Row generated on demand by a lazy constraint family.
    Lazy {
        /// Family that generated the row.
        family: FamilyId,
        /// Identifier of the generated row.
        id: CutId,
    },
    /// Row introduced by the solver itself.
    Auxiliary,
}

impl RowRef {
    /// Returns `true` for a row of the input problem.
    #[must_use]
    pub const fn is_original(&self) -> bool {
        matches!(self, RowRef::Original(_))
    }

    /// Returns `true` for a row with a cut identifier: separated, pooled, or lazy.
    #[must_use]
    pub const fn is_cut(&self) -> bool {
        self.cut_id().is_some()
    }

    /// Returns the input row, or `None` for a generated row.
    #[must_use]
    pub const fn as_orig_row(&self) -> Option<OrigRow> {
        match self {
            RowRef::Original(row) => Some(*row),
            RowRef::Cut { .. }
            | RowRef::Pool(_)
            | RowRef::Branch { .. }
            | RowRef::Lazy { .. }
            | RowRef::Auxiliary => None,
        }
    }

    /// Returns the cut identifier of a separated, pooled, or lazy row.
    #[must_use]
    pub const fn cut_id(&self) -> Option<CutId> {
        match self {
            RowRef::Cut { id, .. } | RowRef::Lazy { id, .. } => Some(*id),
            RowRef::Pool(entry) => Some(entry.cut),
            RowRef::Original(_) | RowRef::Branch { .. } | RowRef::Auxiliary => None,
        }
    }
}

impl fmt::Display for RowRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RowRef::Original(row) => fmt::Display::fmt(row, formatter),
            RowRef::Cut { id, family } => write!(formatter, "{family} {id}"),
            RowRef::Pool(entry) => write!(formatter, "pool {}@{}", entry.cut, entry.stamp),
            RowRef::Branch { node } => write!(formatter, "branch {node}"),
            RowRef::Lazy { family, id } => write!(formatter, "lazy {family} {id}"),
            RowRef::Auxiliary => formatter.write_str("auxiliary"),
        }
    }
}

#[cfg(test)]
mod tests;
