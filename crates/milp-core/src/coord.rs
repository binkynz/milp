//! Space-tagged column/row coordinates, stable entity IDs, and typed mapping tables.
//!
//! All coordinates and identifiers are `#[repr(transparent)]` wrappers so column and row
//! spaces can never be accidentally interchanged at compile time.

use std::fmt;

use crate::index::{self, CapacityError, IndexVec, Key, TableKind};

index::define_index_id! {
    /// Column index in the original input problem space.
    pub struct OrigCol;
}

index::define_index_id! {
    /// Column index in the post-presolve reduced space.
    pub struct PresolvedCol;
}

index::define_index_id! {
    /// Column index within a decomposed independent block.
    pub struct BlockCol;
}

index::define_index_id! {
    /// Column index in the LP relaxation tableau/basis space.
    pub struct LpCol;
}

index::define_index_id! {
    /// Row index in the original input problem space.
    pub struct OrigRow;
}

index::define_index_id! {
    /// Row index in the post-presolve reduced space.
    pub struct PresolvedRow;
}

index::define_index_id! {
    /// Row index within a decomposed independent block.
    pub struct BlockRow;
}

index::define_index_id! {
    /// Row index in the LP relaxation tableau/basis space.
    pub struct LpRow;
}

index::define_index_id! {
    /// Row index in the active cutting-plane pool.
    pub struct CutRow;
}

index::define_index_id! {
    /// Stable identifier of a presolve, branching, or heuristic rule.
    pub struct RuleId;
}

index::define_index_id! {
    /// Stable identifier of a constraint or lazy-cut family.
    pub struct FamilyId;
}

index::define_index_id! {
    /// Identifier of an objective within a model.
    pub struct ObjectiveId;
}

macro_rules! impl_id_display {
    ($($ty:ty => $prefix:literal),+ $(,)?) => {
        $(
            impl fmt::Display for $ty {
                fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                    write!(formatter, concat!($prefix, "#{}"), self.get())
                }
            }
        )+
    };
}

impl_id_display! {
    OrigCol => "ocol",
    PresolvedCol => "pcol",
    BlockCol => "bcol",
    LpCol => "lcol",
    OrigRow => "orow",
    PresolvedRow => "prow",
    BlockRow => "brow",
    LpRow => "lrow",
    CutRow => "crow",
    RuleId => "rule",
    FamilyId => "fam",
    ObjectiveId => "obj",
}

/// Stable 64-bit identifier of a branch-and-bound search node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct NodeId(u64);

impl NodeId {
    /// Identifier reserved for the root search node (`0`).
    pub const ROOT: NodeId = NodeId(0);

    /// Wraps a raw `u64` node identifier.
    #[must_use]
    pub const fn new(id: u64) -> NodeId {
        NodeId(id)
    }

    /// Returns the raw `u64` node identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "node#{}", self.0)
    }
}

/// Dense identifier of a logical solver worker (`0` is [`WorkerId::MAIN`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct WorkerId(u16);

impl WorkerId {
    /// Logical identifier of the coordinator worker running inline on the caller thread.
    pub const MAIN: WorkerId = WorkerId(0);

    /// Wraps a raw `u16` worker index.
    #[must_use]
    pub const fn new(id: u16) -> WorkerId {
        WorkerId(id)
    }

    /// Returns the raw `u16` worker index.
    #[must_use]
    pub const fn get(self) -> u16 {
        self.0
    }

    /// Returns the worker index as `usize`.
    #[must_use]
    pub fn index(self) -> usize {
        crate::util::u16_to_usize(self.0)
    }
}

impl fmt::Display for WorkerId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "worker#{}", self.0)
    }
}

/// Stable 64-bit identifier of a generated cutting plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CutId(u64);

impl CutId {
    /// Wraps a raw `u64` cut identifier.
    #[must_use]
    pub const fn new(id: u64) -> CutId {
        CutId(id)
    }

    /// Returns the raw `u64` cut identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for CutId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "cut#{}", self.0)
    }
}

/// Typed partial mapping from index space `Src` to index space `Dst`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SpaceMap<Src, Dst> {
    entries: IndexVec<Src, Option<Dst>>,
}

impl<Src: Key, Dst: Key> SpaceMap<Src, Dst> {
    /// Creates an empty space map.
    #[must_use]
    pub fn new() -> SpaceMap<Src, Dst> {
        SpaceMap {
            entries: IndexVec::new(),
        }
    }

    /// Creates an empty space map preallocated for `capacity` source entries.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> SpaceMap<Src, Dst> {
        SpaceMap {
            entries: IndexVec::with_capacity(capacity),
        }
    }

    /// Wraps a dense index vector of optional target indices.
    #[must_use]
    pub fn from_entries(entries: IndexVec<Src, Option<Dst>>) -> SpaceMap<Src, Dst> {
        SpaceMap { entries }
    }

    /// Appends the next source entry's optional target index.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] if the map length would exceed `u32::MAX`.
    pub fn push(&mut self, target: Option<Dst>) -> Result<Src, CapacityError> {
        self.entries
            .push(target)
            .map_err(|err| err.with_kind(TableKind::SpaceMap))
    }

    /// Looks up the target index for `src`, returning `None` if unmapped or out of bounds.
    #[must_use]
    pub fn get(&self, src: Src) -> Option<Dst> {
        self.entries.get(src).copied().flatten()
    }

    /// Returns the number of source slots recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no source slots are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates over all `(src, Option<dst>)` entries in ascending source order.
    pub fn iter(&self) -> impl Iterator<Item = (Src, Option<Dst>)> + '_ {
        self.entries.iter().map(|(src, dst)| (src, *dst))
    }

    /// Composes `self: Src -> Dst` with `next: Dst -> Out` into `Src -> Out`.
    #[must_use]
    pub fn compose<Out: Key>(&self, next: &SpaceMap<Dst, Out>) -> SpaceMap<Src, Out> {
        SpaceMap {
            entries: self
                .entries
                .map_values(|target| target.and_then(|mid| next.get(mid))),
        }
    }
}

impl<Src: Key, Dst: Key> Default for SpaceMap<Src, Dst> {
    fn default() -> SpaceMap<Src, Dst> {
        SpaceMap::new()
    }
}

/// Typed partial mapping between column spaces.
pub type ColMap<Src, Dst> = SpaceMap<Src, Dst>;

/// Typed partial mapping between row spaces.
pub type RowMap<Src, Dst> = SpaceMap<Src, Dst>;

impl crate::rng::DeterministicRng {
    /// Creates a deterministic stream keyed by `(seed, level, restart, worker)`.
    #[must_use]
    pub fn from_context(
        seed: u64,
        level: u32,
        restart: u32,
        worker: WorkerId,
    ) -> crate::rng::DeterministicRng {
        crate::rng::DeterministicRng::from_worker_coords(seed, level, restart, worker.get())
    }
}
