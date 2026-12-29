//! Scopes of derived claims, solution ranks, and lazy constraint families.
//!
//! Coordinates and identifiers come from [`coord`](crate::coord); this module adds what search
//! needs around them:
//!
//! - [`node`]: which search nodes descend from which, and which subtrees were withdrawn;
//! - [`hold`]: limits that keep finished objective levels from getting worse;
//! - [`validity`]: the [`HoldValidity`](validity::HoldValidity) state machine, the only source of
//!   the [`ValidityGuard`](validity::ValidityGuard) that says where a cut, fixing, or proof holds;
//! - [`lazy`]: constraint families whose rows are generated on demand;
//! - [`Rank`]: exact lexicographic comparison of solutions.
//!
//! Everything here is plain data and pure transitions: no I/O, clocks, or shared state. [`Error`]
//! is the one error type of the module, and a refused transition leaves its state unchanged.

pub mod hold;
pub mod lazy;
pub mod node;
#[cfg(test)]
mod tests;
pub mod validity;

use std::cmp::Ordering;
use std::fmt;

use milp_exact::Rational;

use crate::coord::{FamilyId, NodeId, OrigCol};
use crate::domain::ObjSense;
use crate::index::{self, IndexVec};
use crate::invariant;
use crate::problem::{self, Problem};

index::define_index_id! {
    /// Position of an objective level, counted from the most important one.
    pub struct LevelId;
}

impl fmt::Display for LevelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "level#{}", self.get())
    }
}

/// Reasons a scope transition, rank, or lazy separation is refused.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The node was never created.
    #[error("unknown search node {node}")]
    UnknownNode {
        /// Node asked for.
        node: NodeId,
    },
    /// A split names a node that already exists or once existed.
    #[error("search node {node} already exists")]
    DuplicateNode {
        /// Repeated node.
        node: NodeId,
    },
    /// The node lies in a withdrawn subtree.
    #[error("search node {node} was withdrawn")]
    WithdrawnNode {
        /// Withdrawn node.
        node: NodeId,
    },
    /// The root cannot be withdrawn, since it stands for the whole tree.
    #[error("the root node cannot be withdrawn")]
    RootNode,
    /// Neither node descends from the other, so no node lies below both.
    #[error("{first} and {second} lie on different branches")]
    UnrelatedNodes {
        /// Node of the first scope.
        first: NodeId,
        /// Node of the second scope.
        second: NodeId,
    },
    /// The hold was never placed.
    #[error("unknown hold {hold}")]
    UnknownHold {
        /// Hold asked for.
        hold: hold::HoldId,
    },
    /// The hold is no longer in force.
    #[error("hold {hold} was released")]
    ReleasedHold {
        /// Released hold.
        hold: hold::HoldId,
    },
    /// Holds must be placed in order of importance, at most one per level.
    #[error("{level} cannot be held after {held}")]
    LevelOrder {
        /// Level of the refused hold.
        level: LevelId,
        /// Last level already held.
        held: LevelId,
    },
    /// A hold in force may only be tightened.
    #[error("the limit of hold {hold} would rise")]
    LoosenedHold {
        /// Hold whose limit would rise.
        hold: hold::HoldId,
    },
    /// An absolute hold tolerance is negative.
    #[error("the hold tolerance is negative")]
    NegativeTolerance,
    /// A validity guard belongs to a different [`validity::HoldValidity`] machine.
    #[error("validity guard belongs to machine {guard}, not {machine}")]
    ForeignGuard {
        /// Machine that issued the guard.
        guard: validity::MachineId,
        /// Machine asked to check or join the guard.
        machine: validity::MachineId,
    },
    /// Two lazy families share an identifier.
    #[error("lazy family {family} is registered twice")]
    DuplicateFamily {
        /// Repeated identifier.
        family: FamilyId,
    },
    /// A lazy family's support slice is not strictly ascending.
    #[error("lazy family {family} has unsorted or duplicate support columns")]
    UnsortedFamilySupport {
        /// Family at fault.
        family: FamilyId,
    },
    /// A lazy family rejected a point without giving a usable row.
    ///
    /// Every row must cut off the point, use only supported columns, and name its family.
    #[error("lazy family {family} rejected a point without a valid row")]
    InvalidLazyRow {
        /// Family at fault.
        family: FamilyId,
    },
    /// More identifiers were requested than `u32` can count.
    #[error("more entries than a 32-bit index can address")]
    CapacityExceeded,
    /// A row or objective could not be evaluated.
    #[error(transparent)]
    Problem(#[from] problem::Error),
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Exact objective values of a solution, compared lexicographically from the most important level.
///
/// Every value is stated for minimization, so a smaller rank is a better solution.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rank {
    levels: IndexVec<LevelId, Rational>,
}

impl Rank {
    /// Ranks `point`.
    ///
    /// Objectives that share a priority form one level, whose value is their weighted sum with
    /// maximized objectives negated. Without a hierarchy the first objective is the only level.
    ///
    /// # Errors
    ///
    /// Returns an error when `point` lacks a value that an objective needs.
    pub fn of(problem: &Problem, point: &IndexVec<OrigCol, Rational>) -> Result<Rank, Error> {
        let minimized = |index: usize| -> Result<Rational, Error> {
            let objective = problem
                .objectives()
                .get(index)
                .ok_or(problem::Error::InvalidObjectiveIndex { index })?;
            let value = objective.value(point)?;
            Ok(match objective.sense {
                ObjSense::Minimize => value,
                ObjSense::Maximize => -value,
            })
        };
        let mut levels = IndexVec::new();
        if problem.levels().is_empty() && !problem.objectives().is_empty() {
            levels
                .push(minimized(0)?)
                .map_err(|_| Error::CapacityExceeded)?;
        }
        for group in problem.levels().chunk_by(|a, b| a.priority == b.priority) {
            let mut value = Rational::ZERO;
            for level in group {
                value += &level.weight * minimized(level.objective.index())?;
            }
            levels.push(value).map_err(|_| Error::CapacityExceeded)?;
        }
        Ok(Rank { levels })
    }

    /// Returns the minimized value of every level.
    #[must_use]
    pub const fn levels(&self) -> &IndexVec<LevelId, Rational> {
        &self.levels
    }
}

impl Ord for Rank {
    fn cmp(&self, other: &Rank) -> Ordering {
        self.levels.as_slice().cmp(other.levels.as_slice())
    }
}

impl PartialOrd for Rank {
    fn partial_cmp(&self, other: &Rank) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
