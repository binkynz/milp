//! Space-tagged column/row coordinates, stable entity IDs, and typed mapping tables.
//!
//! All coordinates and identifiers are `#[repr(transparent)]` wrappers so column and row
//! spaces can never be accidentally interchanged at compile time.

use std::fmt;

use crate::index::{self, IndexVec};
use crate::invariant;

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
    pub const fn index(self) -> usize {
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

mod sealed {
    pub trait ColSpaceSealed {}
    pub trait RowSpaceSealed {}
}

/// Marker trait sealing column index spaces accepted by [`ColMap`].
pub trait ColSpace: sealed::ColSpaceSealed + index::Key {}

/// Marker trait sealing row index spaces accepted by [`RowMap`].
pub trait RowSpace: sealed::RowSpaceSealed + index::Key {}

impl sealed::ColSpaceSealed for OrigCol {}
impl sealed::ColSpaceSealed for PresolvedCol {}
impl sealed::ColSpaceSealed for BlockCol {}
impl sealed::ColSpaceSealed for LpCol {}
impl ColSpace for OrigCol {}
impl ColSpace for PresolvedCol {}
impl ColSpace for BlockCol {}
impl ColSpace for LpCol {}

impl sealed::RowSpaceSealed for OrigRow {}
impl sealed::RowSpaceSealed for PresolvedRow {}
impl sealed::RowSpaceSealed for BlockRow {}
impl sealed::RowSpaceSealed for LpRow {}
impl sealed::RowSpaceSealed for CutRow {}
impl RowSpace for OrigRow {}
impl RowSpace for PresolvedRow {}
impl RowSpace for BlockRow {}
impl RowSpace for LpRow {}
impl RowSpace for CutRow {}

/// Typed partial mapping from column space `Src` to column space `Dst`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ColMap<Src, Dst> {
    entries: IndexVec<Src, Option<Dst>>,
}

impl<Src: ColSpace, Dst: ColSpace> ColMap<Src, Dst> {
    /// Creates an empty column map.
    #[must_use]
    pub fn new() -> ColMap<Src, Dst> {
        ColMap {
            entries: IndexVec::new(),
        }
    }

    /// Creates an empty column map preallocated for `capacity` source columns.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> ColMap<Src, Dst> {
        ColMap {
            entries: IndexVec::with_capacity(capacity),
        }
    }

    /// Wraps a dense index vector of optional target columns.
    #[must_use]
    pub fn from_entries(entries: IndexVec<Src, Option<Dst>>) -> ColMap<Src, Dst> {
        ColMap { entries }
    }

    /// Appends the next source column's optional target column.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if the map length would exceed `u32::MAX`.
    pub fn push(&mut self, target: Option<Dst>) -> Result<Src, invariant::Error> {
        self.entries.push(target)
    }

    /// Looks up the target column for `src`, returning `None` if unmapped or out of bounds.
    #[must_use]
    pub fn get(&self, src: Src) -> Option<Dst> {
        self.entries.get(src).copied().flatten()
    }

    /// Returns the number of source column slots recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no source column slots are recorded.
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
    pub fn compose<Out: ColSpace>(&self, next: &ColMap<Dst, Out>) -> ColMap<Src, Out> {
        let entries = self
            .entries
            .iter()
            .map(|(_, target)| target.and_then(|mid| next.get(mid)))
            .collect();
        ColMap { entries }
    }
}

impl<Src: ColSpace, Dst: ColSpace> Default for ColMap<Src, Dst> {
    fn default() -> ColMap<Src, Dst> {
        ColMap::new()
    }
}

/// Typed partial mapping from row space `Src` to row space `Dst`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RowMap<Src, Dst> {
    entries: IndexVec<Src, Option<Dst>>,
}

impl<Src: RowSpace, Dst: RowSpace> RowMap<Src, Dst> {
    /// Creates an empty row map.
    #[must_use]
    pub fn new() -> RowMap<Src, Dst> {
        RowMap {
            entries: IndexVec::new(),
        }
    }

    /// Creates an empty row map preallocated for `capacity` source rows.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> RowMap<Src, Dst> {
        RowMap {
            entries: IndexVec::with_capacity(capacity),
        }
    }

    /// Wraps a dense index vector of optional target rows.
    #[must_use]
    pub fn from_entries(entries: IndexVec<Src, Option<Dst>>) -> RowMap<Src, Dst> {
        RowMap { entries }
    }

    /// Appends the next source row's optional target row.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if the map length would exceed `u32::MAX`.
    pub fn push(&mut self, target: Option<Dst>) -> Result<Src, invariant::Error> {
        self.entries.push(target)
    }

    /// Looks up the target row for `src`, returning `None` if unmapped or out of bounds.
    #[must_use]
    pub fn get(&self, src: Src) -> Option<Dst> {
        self.entries.get(src).copied().flatten()
    }

    /// Returns the number of source row slots recorded.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no source row slots are recorded.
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
    pub fn compose<Out: RowSpace>(&self, next: &RowMap<Dst, Out>) -> RowMap<Src, Out> {
        let entries = self
            .entries
            .iter()
            .map(|(_, target)| target.and_then(|mid| next.get(mid)))
            .collect();
        RowMap { entries }
    }
}

impl<Src: RowSpace, Dst: RowSpace> Default for RowMap<Src, Dst> {
    fn default() -> RowMap<Src, Dst> {
        RowMap::new()
    }
}
