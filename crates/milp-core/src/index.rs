//! Sealed dense index keys, checked [`IndexVec`] tables, typed [`BitSet`] masks, and
//! [`define_index_id!`].
//!
//! [`IndexVec`] exposes only checked lookups and iterators; panicking indexing operators
//! (`Index` / `IndexMut`) are intentionally absent so out-of-range keys can never panic.

mod bitset;

use std::hash::Hash;
use std::marker::PhantomData;

pub use self::bitset::BitSet;
#[doc(inline)]
pub use crate::define_index_id;
use crate::invariant::{self, Origin};

/// Implementation detail sealing [`Key`] to types created by [`define_index_id!`].
#[doc(hidden)]
pub mod sealed {
    /// Marker trait restricting external implementations of [`super::Key`].
    pub trait Sealed {}
}

/// Sealed dense `u32`-backed identifier that keys an [`IndexVec`].
pub trait Key: sealed::Sealed + Copy + Eq + Ord + Hash {
    /// Returns the zero-based slot index as `usize`.
    fn index(self) -> usize;

    /// Returns the raw `u32` slot index.
    fn get(self) -> u32;

    /// Constructs a key from a zero-based `u32` slot index.
    fn from_index(index: u32) -> Self;

    /// Converts a `usize` slot index into a typed key when it fits in `u32`.
    #[must_use]
    fn try_from_usize(index: usize) -> Option<Self> {
        u32::try_from(index).ok().map(Self::from_index)
    }
}

/// Defines a `#[repr(transparent)]` `u32` identifier implementing [`Key`].
///
/// ```
/// use milp_core::index::{define_index_id, IndexVec, Key};
///
/// define_index_id! {
///     /// Identifier for a table slot.
///     pub struct Slot;
/// }
///
/// let mut table: IndexVec<Slot, i32> = IndexVec::new();
/// let slot = table.push(42).expect("fits in u32");
/// assert_eq!(table.get(slot), Some(&42));
/// assert_eq!(slot.get(), 0);
/// ```
#[macro_export]
macro_rules! define_index_id {
    ($(#[$meta:meta])* $vis:vis struct $name:ident;) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        $vis struct $name(u32);

        impl $name {
            /// Wraps a zero-based `u32` slot index.
            #[must_use]
            pub const fn new(index: u32) -> Self {
                Self(index)
            }

            /// Returns the raw `u32` slot index.
            #[must_use]
            pub const fn get(self) -> u32 {
                self.0
            }

            /// Returns the zero-based slot index as `usize` for checked slice lookup.
            #[must_use]
            pub const fn index(self) -> usize {
                $crate::util::u32_to_usize(self.0)
            }
        }

        impl $crate::index::sealed::Sealed for $name {}

        impl $crate::index::Key for $name {
            fn index(self) -> usize {
                Self::index(self)
            }

            fn get(self) -> u32 {
                Self::get(self)
            }

            fn from_index(index: u32) -> Self {
                Self::new(index)
            }
        }
    };
}

/// Dense vector keyed by a sealed [`Key`] with exclusively checked accessors.
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical type name required at crate::index"
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct IndexVec<K, V> {
    values: Vec<V>,
    marker: PhantomData<fn(K)>,
}

impl<K, V: Clone> Clone for IndexVec<K, V> {
    fn clone(&self) -> IndexVec<K, V> {
        IndexVec {
            values: self.values.clone(),
            marker: PhantomData,
        }
    }

    fn clone_from(&mut self, source: &IndexVec<K, V>) {
        self.values.clone_from(&source.values);
    }
}

impl<K: Key, V> IndexVec<K, V> {
    /// Creates an empty table.
    #[must_use]
    pub fn new() -> IndexVec<K, V> {
        IndexVec {
            values: Vec::new(),
            marker: PhantomData,
        }
    }

    /// Creates an empty table with preallocated storage for at least `capacity` items.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> IndexVec<K, V> {
        IndexVec {
            values: Vec::with_capacity(capacity),
            marker: PhantomData,
        }
    }

    /// Returns a shared reference to the element at `key`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, key: K) -> Option<&V> {
        self.values.get(key.index())
    }

    /// Returns a mutable reference to the element at `key`, or `None` if out of bounds.
    #[must_use]
    pub fn get_mut(&mut self, key: K) -> Option<&mut V> {
        self.values.get_mut(key.index())
    }

    /// Returns a shared reference to the element at `key`.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if `key` is out of bounds.
    pub fn get_checked(&self, key: K) -> Result<&V, invariant::Error> {
        self.values
            .get(key.index())
            .ok_or_else(|| invariant::Error::new(Origin::Core, "index key out of bounds"))
    }

    /// Returns a mutable reference to the element at `key`.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if `key` is out of bounds.
    pub fn get_checked_mut(&mut self, key: K) -> Result<&mut V, invariant::Error> {
        self.values
            .get_mut(key.index())
            .ok_or_else(|| invariant::Error::new(Origin::Core, "index key out of bounds"))
    }

    /// Returns the number of stored elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when the table holds no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Returns the allocated element capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.values.capacity()
    }

    /// Appends `value` and returns its newly assigned key.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if the table length would exceed `u32::MAX`.
    pub fn push(&mut self, value: V) -> Result<K, invariant::Error> {
        let raw = u32::try_from(self.values.len())
            .map_err(|_| invariant::Error::new(Origin::Core, "index table exceeded u32::MAX"))?;
        self.values.push(value);
        Ok(K::from_index(raw))
    }

    /// Removes and returns the last `(key, value)` pair, or `None` if empty.
    pub fn pop(&mut self) -> Option<(K, V)> {
        let value = self.values.pop()?;
        let raw = u32::try_from(self.values.len()).ok()?;
        Some((K::from_index(raw), value))
    }

    /// Removes all elements while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.values.clear();
    }

    /// Reserves capacity for at least `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        self.values.reserve(additional);
    }

    /// Shrinks backing storage to fit the current length.
    pub fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
    }

    /// Truncates the table to at most `len` elements.
    pub fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }

    /// Replaces the table contents with `count` clones of `value`, reusing capacity.
    pub fn fill(&mut self, count: usize, value: V)
    where
        V: Clone,
    {
        self.values.clear();
        self.values.resize(count, value);
    }

    /// Constructs a table holding `count` clones of `value`.
    #[must_use]
    pub fn constant(count: usize, value: V) -> IndexVec<K, V>
    where
        V: Clone,
    {
        let mut out = IndexVec::with_capacity(count);
        out.fill(count, value);
        out
    }

    /// Swaps the entries stored at `a` and `b`.
    ///
    /// # Errors
    ///
    /// Returns [`invariant::Error`] if either key is out of bounds.
    pub fn swap(&mut self, a: K, b: K) -> Result<(), invariant::Error> {
        let len = self.values.len();
        let ia = a.index();
        let ib = b.index();
        if ia >= len || ib >= len {
            return Err(invariant::Error::new(
                Origin::Core,
                "index swap key out of bounds",
            ));
        }
        self.values.swap(ia, ib);
        Ok(())
    }

    /// Returns the underlying dense slice in key order.
    #[must_use]
    pub fn as_slice(&self) -> &[V] {
        &self.values
    }

    /// Returns a mutable view of the underlying dense slice in key order.
    #[must_use]
    pub fn as_mut_slice(&mut self) -> &mut [V] {
        &mut self.values
    }

    /// Iterates over all stored keys in ascending order.
    pub fn keys(&self) -> impl Iterator<Item = K> + '_ {
        (0_u32..).take(self.values.len()).map(K::from_index)
    }

    /// Iterates over `(key, &value)` pairs in ascending key order.
    pub fn iter(&self) -> impl Iterator<Item = (K, &V)> + '_ {
        (0_u32..)
            .zip(self.values.iter())
            .map(|(slot, value)| (K::from_index(slot), value))
    }

    /// Iterates over `(key, &mut value)` pairs in ascending key order.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (K, &mut V)> + '_ {
        (0_u32..)
            .zip(self.values.iter_mut())
            .map(|(slot, value)| (K::from_index(slot), value))
    }
}

impl<K: Key> IndexVec<K, f64> {
    /// Returns the inner product with `other`, or `None` if lengths disagree.
    #[must_use]
    pub fn dot(&self, other: &IndexVec<K, f64>) -> Option<f64> {
        if self.values.len() != other.values.len() {
            return None;
        }
        Some(
            self.values
                .iter()
                .zip(&other.values)
                .map(|(a, b)| a * b)
                .sum(),
        )
    }

    /// Adds `alpha * other` to `self`, returning `false` if lengths disagree.
    #[must_use]
    pub fn axpy(&mut self, alpha: f64, other: &IndexVec<K, f64>) -> bool {
        if self.values.len() != other.values.len() {
            return false;
        }
        for (slot, delta) in self.values.iter_mut().zip(&other.values) {
            *slot += alpha * delta;
        }
        true
    }

    /// Returns the largest absolute entry (`0.0` when empty, `NaN` if any entry is `NaN`).
    #[must_use]
    pub fn norm_inf(&self) -> f64 {
        let mut peak = crate::units::Peak::ZERO;
        for &value in &self.values {
            peak.raise_abs(value);
        }
        peak.get()
    }
}

impl<K: Key, V> Default for IndexVec<K, V> {
    fn default() -> IndexVec<K, V> {
        IndexVec::new()
    }
}

impl<K, V> FromIterator<V> for IndexVec<K, V> {
    fn from_iter<I: IntoIterator<Item = V>>(iter: I) -> IndexVec<K, V> {
        IndexVec {
            values: iter.into_iter().collect(),
            marker: PhantomData,
        }
    }
}
