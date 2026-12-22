//! Lightweight row origin identifiers and separator family enums.
//!
//! Decouples LP row tracking from cutting-plane storage implementations by providing pure `Copy`
//! indices (`PoolRef`, `LocalRef`, `ConflictRef`, `RowRef`), generation-stamped references
//! (`StampedPoolRef`), and separator family identifiers (`CutFamily`).

use std::fmt;

/// Dense, monotonically assigned reference to a global or level-scoped cut-pool record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PoolRef(u32);

impl PoolRef {
    /// Creates a pool reference from a sequence index.
    pub const fn new(sequence: u32) -> PoolRef {
        PoolRef(sequence)
    }

    /// Returns the raw `u32` sequence index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl fmt::Display for PoolRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "pool#{}", self.0)
    }
}

/// Dense, monotonically assigned reference to a node-local cut record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalRef(u32);

impl LocalRef {
    /// Creates a local cut reference from a sequence index.
    pub const fn new(sequence: u32) -> LocalRef {
        LocalRef(sequence)
    }

    /// Returns the raw `u32` sequence index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl fmt::Display for LocalRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "local#{}", self.0)
    }
}

/// Dense, monotonically assigned reference to a learned conflict row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConflictRef(u32);

impl ConflictRef {
    /// Creates a conflict reference from a sequence index.
    pub const fn new(sequence: u32) -> ConflictRef {
        ConflictRef(sequence)
    }

    /// Returns the raw `u32` sequence index.
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Returns the index as `usize` for slice lookup.
    pub fn slot(self) -> usize {
        usize::try_from(self.0).unwrap_or(usize::MAX)
    }
}

impl fmt::Display for ConflictRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "conflict#{}", self.0)
    }
}

/// Unified reference to a derived row across global pool, node-local store, and conflict store.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowRef {
    /// Global or level-scoped cut-pool row.
    Pool(PoolRef),
    /// Subtree-local cut row.
    Local(LocalRef),
    /// Learned conflict row.
    Conflict(ConflictRef),
}

impl RowRef {
    /// Extracts the [`PoolRef`] if this is a pool row.
    pub const fn pool(self) -> Option<PoolRef> {
        match self {
            RowRef::Pool(at) => Some(at),
            RowRef::Local(_) | RowRef::Conflict(_) => None,
        }
    }

    /// Extracts the [`LocalRef`] if this is a local row.
    pub const fn local(self) -> Option<LocalRef> {
        match self {
            RowRef::Local(at) => Some(at),
            RowRef::Pool(_) | RowRef::Conflict(_) => None,
        }
    }

    /// Extracts the [`ConflictRef`] if this is a conflict row.
    pub const fn conflict(self) -> Option<ConflictRef> {
        match self {
            RowRef::Conflict(at) => Some(at),
            RowRef::Pool(_) | RowRef::Local(_) => None,
        }
    }
}

impl fmt::Display for RowRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RowRef::Pool(at) => write!(formatter, "{at}"),
            RowRef::Local(at) => write!(formatter, "{at}"),
            RowRef::Conflict(at) => write!(formatter, "{at}"),
        }
    }
}

/// [`RowRef`] paired with the generation of the record it named when stamped.
///
/// A reused or modified record carries a newer generation, so a stale reference compares unequal.
/// Orders by `row_ref`, then `generation`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StampedPoolRef {
    /// Referenced derived row.
    pub row_ref: RowRef,
    /// Generation of the record when this reference was taken.
    pub generation: u64,
}

impl StampedPoolRef {
    /// Pairs `row_ref` with its record `generation`.
    #[must_use]
    pub const fn new(row_ref: RowRef, generation: u64) -> StampedPoolRef {
        StampedPoolRef {
            row_ref,
            generation,
        }
    }
}

impl fmt::Display for StampedPoolRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.row_ref, self.generation)
    }
}

/// Cutting-plane separator family in canonical root-loop execution order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CutFamily {
    /// Lifted knapsack cover cuts.
    Knapsack,
    /// Mixed-integer rounding cuts.
    Mir,
    /// Conflict-graph clique cuts.
    Clique,
    /// `{0, 1/2}` Chvatal-Gomory cuts.
    ZeroHalf,
    /// Lifted simple generalized flow cover cuts.
    Flow,
    /// Strong Chvatal-Gomory cuts.
    StrongCg,
    /// Gomory mixed-integer tableau cuts.
    Gomory,
    /// Implied-bound cuts.
    Implied,
}

impl CutFamily {
    /// Total number of cut families.
    pub const COUNT: usize = 8;

    /// All eight cut families in canonical execution order.
    pub const ALL: [CutFamily; CutFamily::COUNT] = [
        CutFamily::Knapsack,
        CutFamily::Mir,
        CutFamily::Clique,
        CutFamily::ZeroHalf,
        CutFamily::Flow,
        CutFamily::StrongCg,
        CutFamily::Gomory,
        CutFamily::Implied,
    ];

    /// The four default-enabled standard cut families.
    pub const STANDARD: [CutFamily; 4] = [
        CutFamily::Knapsack,
        CutFamily::Mir,
        CutFamily::Clique,
        CutFamily::ZeroHalf,
    ];

    /// First family executed in a standard cut round.
    pub const FIRST: CutFamily = CutFamily::Knapsack;

    /// Returns the dense zero-based index (`0..CutFamily::COUNT`).
    pub const fn index(self) -> usize {
        match self {
            CutFamily::Knapsack => 0,
            CutFamily::Mir => 1,
            CutFamily::Clique => 2,
            CutFamily::ZeroHalf => 3,
            CutFamily::Flow => 4,
            CutFamily::StrongCg => 5,
            CutFamily::Gomory => 6,
            CutFamily::Implied => 7,
        }
    }

    /// Resolves a dense index back to its [`CutFamily`], or `None` if out of range.
    pub const fn from_index(index: usize) -> Option<CutFamily> {
        match index {
            0 => Some(CutFamily::Knapsack),
            1 => Some(CutFamily::Mir),
            2 => Some(CutFamily::Clique),
            3 => Some(CutFamily::ZeroHalf),
            4 => Some(CutFamily::Flow),
            5 => Some(CutFamily::StrongCg),
            6 => Some(CutFamily::Gomory),
            7 => Some(CutFamily::Implied),
            _ => None,
        }
    }

    /// Returns the canonical lowercase family name.
    pub const fn name(self) -> &'static str {
        match self {
            CutFamily::Knapsack => "knapsack",
            CutFamily::Mir => "mir",
            CutFamily::Clique => "clique",
            CutFamily::ZeroHalf => "zerohalf",
            CutFamily::Flow => "flow",
            CutFamily::StrongCg => "strong_cg",
            CutFamily::Gomory => "gomory",
            CutFamily::Implied => "implied",
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use crate::row_origin;

    #[test]
    fn row_refs_round_trip_and_order_deterministically() {
        let p = row_origin::PoolRef::new(3);
        let l = row_origin::LocalRef::new(5);
        let c = row_origin::ConflictRef::new(7);
        assert_eq!(p.get(), 3);
        assert_eq!(p.slot(), 3);
        assert_eq!(l.get(), 5);
        assert_eq!(c.get(), 7);

        let rp = row_origin::RowRef::Pool(p);
        let rl = row_origin::RowRef::Local(l);
        let rc = row_origin::RowRef::Conflict(c);
        assert_eq!(rp.pool(), Some(p));
        assert_eq!(rp.local(), None);
        assert_eq!(rp.conflict(), None);
        assert_eq!(rl.local(), Some(l));
        assert_eq!(rc.conflict(), Some(c));
        assert!(rp < rl && rl < rc);
    }

    #[test]
    fn stamped_refs_distinguish_generations_and_order_by_row_first() {
        let pool = row_origin::RowRef::Pool(row_origin::PoolRef::new(3));
        let local = row_origin::RowRef::Local(row_origin::LocalRef::new(0));
        let old = row_origin::StampedPoolRef::new(pool, 7);
        let new = row_origin::StampedPoolRef::new(pool, 8);
        assert_eq!((old.row_ref, old.generation), (pool, 7));
        assert_ne!(old, new);
        assert!(old < new);
        assert!(new < row_origin::StampedPoolRef::new(local, 0));
        assert_eq!(old.to_string(), "pool#3@7");
        assert_eq!(BTreeSet::from([new, old, old]).len(), 2);
    }

    #[test]
    fn cut_family_indices_and_names_are_bijective() {
        let mut names = BTreeSet::new();
        for (idx, &family) in row_origin::CutFamily::ALL.iter().enumerate() {
            assert_eq!(family.index(), idx);
            assert_eq!(row_origin::CutFamily::from_index(idx), Some(family));
            assert!(names.insert(family.name()));
        }
        assert_eq!(
            row_origin::CutFamily::from_index(row_origin::CutFamily::COUNT),
            None
        );
        assert_eq!(
            row_origin::CutFamily::FIRST,
            row_origin::CutFamily::Knapsack
        );
        assert_eq!(row_origin::CutFamily::STANDARD.len(), 4);
    }
}
