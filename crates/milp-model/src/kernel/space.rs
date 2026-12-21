//! Boundary-only phantom coordinate-space tags and typed index maps.
//!
//! Distinguishes original problem coordinates ([`Orig`]), presolved working
//! coordinates ([`Working`]), and projected sub-MIP coordinates ([`SubMip`]) at
//! subsystem boundaries without monomorphizing hot inner engines over `<S>`.

use std::marker::PhantomData;

use milp_core::index;
use milp_core::problem::{column, constraint};

/// Coordinate space of the original user-submitted problem before presolve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Orig;

/// Coordinate space of the active presolved working model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Working;

/// Coordinate space of a projected auxiliary sub-MIP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubMip;

/// A column index tagged with its owning coordinate space `S`.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Col<S> {
    id: column::Id,
    space: PhantomData<fn() -> S>,
}

impl<S> Clone for Col<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for Col<S> {}

impl<S> Col<S> {
    /// Tags a raw [`column::Id`] as belonging to space `S`.
    #[must_use]
    pub const fn new(id: column::Id) -> Self {
        Self {
            id,
            space: PhantomData,
        }
    }

    /// Returns the underlying raw [`column::Id`].
    #[must_use]
    pub const fn raw(self) -> column::Id {
        self.id
    }

    /// Returns the zero-based `u32` slot index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.id.get()
    }
}

impl<S> index::Key for Col<S> {
    fn slot(self) -> usize {
        self.id.slot()
    }

    fn from_slot(slot: u32) -> Self {
        Self::new(column::Id::new(slot))
    }
}

/// A row index tagged with its owning coordinate space `S`.
#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row<S> {
    id: constraint::Id,
    space: PhantomData<fn() -> S>,
}

impl<S> Clone for Row<S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for Row<S> {}

impl<S> Row<S> {
    /// Tags a raw [`constraint::Id`] as belonging to space `S`.
    #[must_use]
    pub const fn new(id: constraint::Id) -> Self {
        Self {
            id,
            space: PhantomData,
        }
    }

    /// Returns the underlying raw [`constraint::Id`].
    #[must_use]
    pub const fn raw(self) -> constraint::Id {
        self.id
    }

    /// Returns the zero-based `u32` slot index.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.id.get()
    }
}

impl<S> index::Key for Row<S> {
    fn slot(self) -> usize {
        self.id.slot()
    }

    fn from_slot(slot: u32) -> Self {
        Self::new(constraint::Id::new(slot))
    }
}

/// Dense partial mapping from keys in space `A` to optional keys in space `B`.
///
/// Backed directly by [`index::Vec`] for deterministic slot-ordered storage and
/// O(1) lookup without hashing.
#[derive(Debug, PartialEq, Eq)]
pub struct SpaceMap<A, B> {
    entries: index::Vec<A, Option<B>>,
}

impl<A: index::Key, B: Copy> Default for SpaceMap<A, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A, B: Clone> Clone for SpaceMap<A, B> {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
        }
    }
}

impl<A: index::Key, B: Copy> SpaceMap<A, B> {
    /// Creates an empty mapping.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: index::Vec::new(),
        }
    }

    /// Creates an empty mapping with preallocated slot capacity.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            entries: index::Vec::with_capacity(capacity),
        }
    }

    /// Fills `count` slots with `None` (unmapped).
    pub fn fill_unmapped(&mut self, count: u32) {
        self.entries.fill(count, None);
    }

    /// Appends a single mapping entry and returns its assigned key in space `A`.
    pub fn push(&mut self, target: Option<B>) -> A {
        self.entries.push(target)
    }

    /// Sets the mapping for existing slot `key` if in bounds, returning `false` otherwise.
    pub fn set(&mut self, key: A, target: Option<B>) -> bool {
        if let Some(slot) = self.entries.get_mut(key) {
            *slot = target;
            true
        } else {
            false
        }
    }

    /// Returns the mapped key in space `B`, or `None` if unmapped or out of bounds.
    #[must_use]
    pub fn get(&self, key: A) -> Option<B> {
        self.entries.get(key).copied().flatten()
    }

    /// Number of slots stored in this mapping.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when this mapping has zero slots.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterates `(key_a, key_b)` over all mapped entries in ascending slot order.
    pub fn iter_mapped(&self) -> impl Iterator<Item = (A, B)> + '_ {
        self.entries
            .iter()
            .filter_map(|(k, v)| v.map(|target| (k, target)))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;
    use milp_core::problem::{column, constraint};

    #[test]
    fn col_and_row_preserve_raw_ids_and_slots() {
        let orig_c: super::Col<super::Orig> = super::Col::new(column::Id::new(3));
        let work_c: super::Col<super::Working> = super::Col::from_slot(1);
        let sub_r: super::Row<super::SubMip> = super::Row::new(constraint::Id::new(7));

        assert_eq!(orig_c.raw(), column::Id::new(3));
        assert_eq!(orig_c.get(), 3);
        assert_eq!(orig_c.slot(), 3);
        assert_eq!(work_c.raw(), column::Id::new(1));
        assert_eq!(sub_r.raw(), constraint::Id::new(7));
        assert_eq!(sub_r.slot(), 7);
    }

    #[test]
    fn space_map_round_trips_and_iterates_in_slot_order() {
        let mut map: super::SpaceMap<super::Col<super::Orig>, super::Col<super::Working>> =
            super::SpaceMap::with_capacity(4);
        let k0 = map.push(Some(super::Col::new(column::Id::new(10))));
        let k1 = map.push(None);
        let k2 = map.push(Some(super::Col::new(column::Id::new(12))));
        assert_eq!(map.len(), 3);
        assert!(!map.is_empty());
        assert_eq!(map.get(k0), Some(super::Col::new(column::Id::new(10))));
        assert_eq!(map.get(k1), None);
        assert_eq!(map.get(k2), Some(super::Col::new(column::Id::new(12))));
        assert!(map.set(k1, Some(super::Col::new(column::Id::new(11)))));
        assert!(!map.set(super::Col::new(column::Id::new(99)), None));

        let collected: Vec<(u32, u32)> =
            map.iter_mapped().map(|(a, b)| (a.get(), b.get())).collect();
        assert_eq!(collected, vec![(0, 10), (1, 11), (2, 12)]);
    }
}
