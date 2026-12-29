//! Where derived claims hold: the hold and split state machine and its sealed guards.
//!
//! A cut, fixing, or proof is only as general as the premises behind it. [`HoldValidity`] records
//! which level holds are in force and which search nodes exist; a [`ValidityGuard`] records the
//! deepest hold and the deepest node that one claim rests on. A guard can only be obtained from the
//! state machine:
//!
//! 1. [`HoldValidity::mint`] issues the guard of a single [`Premise`] that is in force right now;
//! 2. [`HoldValidity::join`] intersects the guards of several premises, all of them still valid.
//!
//! Its fields are private and no function takes a scope on trust:
//!
//! ```compile_fail,E0451
//! use milp_core::coord::NodeId;
//! use milp_core::space::validity::ValidityGuard;
//!
//! let forged = ValidityGuard { hold: None, node: NodeId::ROOT, is_symmetry_dependent: false };
//! ```
//!
//! # Invariants
//!
//! - Holds form a stack ordered by level. Releasing one also releases every later one, so a guard
//!   that rests on several holds is valid exactly when the latest of them is in force.
//! - Expiry is permanent: hold and node identifiers are never reused, so once
//!   [`HoldValidity::is_valid`] turns false for a guard it stays false.
//! - Joining only narrows. No sequence of joins drops a hold, a node, or a symmetry dependence.
//! - Tightening a hold keeps its guards, because whatever holds up to a limit also holds up to a
//!   smaller one.
//!
//! The machine is a plain value without I/O. Each instance (including every [`Clone`]) carries a
//! unique [`MachineId`], and guards issued by one instance are rejected by every other.

use std::fmt;
use std::hash::{Hash, Hasher};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};

use milp_exact::Rational;

use super::Error;
use super::hold::{Hold, HoldId};
use super::node::Ancestry;
use crate::coord::NodeId;

/// Unique identifier assigned to each [`HoldValidity`] instance (refreshed on [`Clone`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct MachineId(NonZeroU64);

impl MachineId {
    /// Returns the raw non-zero identifier.
    #[must_use]
    pub const fn get(self) -> NonZeroU64 {
        self.0
    }
}

impl fmt::Display for MachineId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "machine#{}", self.0)
    }
}

fn next_machine_id() -> MachineId {
    static NEXT_MACHINE_ID: AtomicU64 = AtomicU64::new(1);
    loop {
        let raw = NEXT_MACHINE_ID.fetch_add(1, Ordering::Relaxed);
        if let Some(id) = NonZeroU64::new(raw) {
            return MachineId(id);
        }
    }
}

/// Single fact that a claim can rest on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Premise {
    /// The input model alone.
    Model,
    /// A level hold, which implies all holds placed before it.
    Hold(HoldId),
    /// The branching decisions on the path from the root to a node.
    Node(NodeId),
    /// A symmetry argument, which keeps some optimal solution but not every one.
    Symmetry,
}

/// Proof that a claim was derived from premises in force, and the scope in which it holds.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical guard name required at crate::space::validity"
)]
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValidityGuard {
    machine: MachineId,
    hold: Option<HoldId>,
    node: NodeId,
    is_symmetry_dependent: bool,
}

impl ValidityGuard {
    /// Returns the identifier of the machine that issued this guard.
    #[must_use]
    pub const fn machine(&self) -> MachineId {
        self.machine
    }

    /// Returns the latest hold the claim rests on.
    #[must_use]
    pub const fn hold(&self) -> Option<HoldId> {
        self.hold
    }

    /// Returns the node below which the claim holds; the root stands for the whole tree.
    #[must_use]
    pub const fn node(&self) -> NodeId {
        self.node
    }

    /// Returns `true` if a premise was a symmetry argument.
    #[must_use]
    pub const fn is_symmetry_dependent(&self) -> bool {
        self.is_symmetry_dependent
    }

    /// Returns `true` if the claim follows from the input model alone.
    #[must_use]
    pub fn is_global(&self) -> bool {
        self.hold.is_none() && self.node == NodeId::ROOT && !self.is_symmetry_dependent
    }
}

/// Hold in force together with its identifier.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Placed {
    id: HoldId,
    hold: Hold,
}

/// State machine of level holds, node splits, and withdrawals.
///
/// Cloning creates an independent machine with a fresh [`MachineId`] so guards issued by the
/// source cannot be presented to the clone. Equality and hashing compare logical state only.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical state machine name required at crate::space::validity"
)]
#[derive(Debug)]
pub struct HoldValidity {
    id: MachineId,
    ancestry: Ancestry,
    holds: Vec<Placed>,
    /// Number of holds ever placed, which is the next free identifier.
    next_hold: u32,
}

impl Clone for HoldValidity {
    fn clone(&self) -> HoldValidity {
        HoldValidity {
            id: next_machine_id(),
            ancestry: self.ancestry.clone(),
            holds: self.holds.clone(),
            next_hold: self.next_hold,
        }
    }
}

impl Default for HoldValidity {
    fn default() -> HoldValidity {
        HoldValidity::new()
    }
}

impl PartialEq for HoldValidity {
    fn eq(&self, other: &HoldValidity) -> bool {
        self.ancestry == other.ancestry
            && self.holds == other.holds
            && self.next_hold == other.next_hold
    }
}

impl Eq for HoldValidity {}

impl Hash for HoldValidity {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.ancestry.hash(state);
        self.holds.hash(state);
        self.next_hold.hash(state);
    }
}

impl HoldValidity {
    /// Starts with an unsplit root, no holds, and a unique [`MachineId`].
    #[must_use]
    pub fn new() -> HoldValidity {
        HoldValidity {
            id: next_machine_id(),
            ancestry: Ancestry::new(),
            holds: Vec::new(),
            next_hold: 0,
        }
    }

    /// Returns this machine's unique identifier.
    #[must_use]
    pub const fn id(&self) -> MachineId {
        self.id
    }

    /// Returns the search tree.
    #[must_use]
    pub const fn ancestry(&self) -> &Ancestry {
        &self.ancestry
    }

    /// Iterates over the holds in force from the first placed to the last.
    pub fn holds(&self) -> impl Iterator<Item = (HoldId, &Hold)> + '_ {
        self.holds.iter().map(|placed| (placed.id, &placed.hold))
    }

    /// Places a hold on a level after all levels already held.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LevelOrder`] unless the level comes after every held one, and
    /// [`Error::CapacityExceeded`] when identifiers run out.
    pub fn hold(&mut self, hold: Hold) -> Result<HoldId, Error> {
        if let Some(last) = self.holds.last()
            && hold.level <= last.hold.level
        {
            return Err(Error::LevelOrder {
                level: hold.level,
                held: last.hold.level,
            });
        }
        let next = self
            .next_hold
            .checked_add(1)
            .ok_or(Error::CapacityExceeded)?;
        let id = HoldId::new(self.next_hold);
        self.next_hold = next;
        self.holds.push(Placed { id, hold });
        Ok(id)
    }

    /// Lowers the limit of a hold in force; guards that rest on it stay valid.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LoosenedHold`] when `limit` is above the present one, and
    /// [`Error::UnknownHold`] or [`Error::ReleasedHold`] when the hold is not in force.
    pub fn tighten(&mut self, id: HoldId, limit: Rational) -> Result<(), Error> {
        let position = self.position(id)?;
        if let Some(placed) = self.holds.get_mut(position) {
            if limit > placed.hold.limit {
                return Err(Error::LoosenedHold { hold: id });
            }
            placed.hold.limit = limit;
        }
        Ok(())
    }

    /// Releases a hold and every hold placed after it, expiring all guards that rest on them.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownHold`] or [`Error::ReleasedHold`] when the hold is not in force.
    pub fn release(&mut self, id: HoldId) -> Result<(), Error> {
        let position = self.position(id)?;
        self.holds.truncate(position);
        Ok(())
    }

    /// Creates a search node below `parent`.
    ///
    /// # Errors
    ///
    /// Returns an error when `parent` is unknown or withdrawn or `child` was used before.
    pub fn split(&mut self, parent: NodeId, child: NodeId) -> Result<(), Error> {
        self.ancestry.split(parent, child)
    }

    /// Withdraws a subtree, expiring all guards that rest on its nodes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::RootNode`] for the root and [`Error::UnknownNode`] for an unknown node.
    pub fn invalidate(&mut self, node: NodeId) -> Result<(), Error> {
        self.ancestry.withdraw(node)
    }

    /// Issues the guard of one premise.
    ///
    /// # Errors
    ///
    /// Returns an error when the premise names a hold or node that is not in force.
    pub fn mint(&self, premise: Premise) -> Result<ValidityGuard, Error> {
        let global = ValidityGuard {
            machine: self.id,
            hold: None,
            node: NodeId::ROOT,
            is_symmetry_dependent: false,
        };
        match premise {
            Premise::Model => Ok(global),
            Premise::Hold(id) => {
                self.position(id)?;
                Ok(ValidityGuard {
                    hold: Some(id),
                    ..global
                })
            }
            Premise::Node(node) => {
                self.ancestry.check_live(node)?;
                Ok(ValidityGuard { node, ..global })
            }
            Premise::Symmetry => Ok(ValidityGuard {
                is_symmetry_dependent: true,
                ..global
            }),
        }
    }

    /// Issues the guard of a claim derived from the claims behind two guards.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ForeignGuard`] when either guard belongs to another machine, another
    /// error when either guard has expired, and [`Error::UnrelatedNodes`] when no node lies in
    /// both scopes.
    pub fn join(
        &self,
        first: &ValidityGuard,
        second: &ValidityGuard,
    ) -> Result<ValidityGuard, Error> {
        self.check(first)?;
        self.check(second)?;
        let node = self
            .ancestry
            .deeper(first.node, second.node)?
            .ok_or(Error::UnrelatedNodes {
                first: first.node,
                second: second.node,
            })?;
        Ok(ValidityGuard {
            machine: self.id,
            // `None` sorts first, and of two holds in force the later one implies the earlier one.
            hold: first.hold.max(second.hold),
            node,
            is_symmetry_dependent: first.is_symmetry_dependent || second.is_symmetry_dependent,
        })
    }

    /// Checks that `guard` was issued by this machine and every premise behind it is in force.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ForeignGuard`] for guards from another machine, or an error naming the
    /// hold or node that is no longer in force.
    pub fn check(&self, guard: &ValidityGuard) -> Result<(), Error> {
        if guard.machine != self.id {
            return Err(Error::ForeignGuard {
                guard: guard.machine,
                machine: self.id,
            });
        }
        if let Some(id) = guard.hold {
            self.position(id)?;
        }
        self.ancestry.check_live(guard.node)
    }

    /// Returns `true` if every premise behind `guard` is still in force.
    #[must_use]
    pub fn is_valid(&self, guard: &ValidityGuard) -> bool {
        self.check(guard).is_ok()
    }

    /// Returns `true` if the claim behind `guard` may be used at `node`.
    #[must_use]
    pub fn is_valid_at(&self, guard: &ValidityGuard, node: NodeId) -> bool {
        self.is_valid(guard)
            && self.ancestry.check_live(node).is_ok()
            && self.ancestry.is_ancestor(guard.node, node) == Ok(true)
    }

    /// Finds a hold in force in the stack, which is sorted by identifier.
    fn position(&self, id: HoldId) -> Result<usize, Error> {
        if id.get() >= self.next_hold {
            return Err(Error::UnknownHold { hold: id });
        }
        self.holds
            .binary_search_by_key(&id, |placed| placed.id)
            .map_err(|_| Error::ReleasedHold { hold: id })
    }
}
