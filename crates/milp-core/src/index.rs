//! Sealed dense index keys, checked [`IndexVec`] tables, typed [`BitSet`] masks, and
//! [`define_index_id!`].
//!
//! [`IndexVec`] exposes only checked lookups and iterators; panicking indexing operators
//! (`Index` / `IndexMut`) are intentionally absent so out-of-range keys can never panic.

mod bitset;
mod range;

use std::collections::VecDeque;
use std::fmt;
use std::hash::Hash;
use std::marker::PhantomData;

pub use self::bitset::BitSet;
pub use self::range::KeyRange;
#[doc(inline)]
pub use crate::define_index_id;
use crate::invariant::{self, Origin};

/// Closed set of dense tables and index spaces bounded by `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableKind {
    /// Dense [`IndexVec`] table.
    IndexTable,
    /// Compressed sparse major line table.
    Lines,
    /// Compressed sparse nonzero storage.
    Nonzeros,
    /// Partial mapping between typed index spaces.
    SpaceMap,
    /// Problem column table.
    Columns,
    /// Problem constraint table.
    Rows,
    /// Problem objective table.
    Objectives,
    /// Certificate fact table.
    Facts,
    /// Level hold stack.
    Holds,
}

impl TableKind {
    /// Returns the stable lowercase label for this table kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            TableKind::IndexTable => "index table",
            TableKind::Lines => "lines",
            TableKind::Nonzeros => "nonzeros",
            TableKind::SpaceMap => "space map",
            TableKind::Columns => "columns",
            TableKind::Rows => "rows",
            TableKind::Objectives => "objectives",
            TableKind::Facts => "facts",
            TableKind::Holds => "holds",
        }
    }

    /// Converts `value` to a `u32` slot count, returning [`CapacityError`] on overflow.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] when `value > u32::MAX`.
    pub fn check_u32(self, value: usize) -> Result<u32, CapacityError> {
        u32::try_from(value).map_err(|_| CapacityError::u32_overflow(self, value))
    }
}

impl fmt::Display for TableKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Error returned when a `u32`-indexed table or sparse offset array would exceed `u32::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("{kind} count {count} exceeds maximum {max}")]
pub struct CapacityError {
    /// Table or index space that overflowed.
    pub kind: TableKind,
    /// Observed element count.
    pub count: usize,
    /// Maximum supported count (`u32::MAX`).
    pub max: u32,
}

impl CapacityError {
    /// Constructs a `u32::MAX` capacity overflow error for `kind` at observed `count`.
    #[must_use]
    pub const fn u32_overflow(kind: TableKind, count: usize) -> CapacityError {
        CapacityError {
            kind,
            count,
            max: u32::MAX,
        }
    }

    /// Returns a copy of this error attributed to `kind`.
    #[must_use]
    pub const fn with_kind(self, kind: TableKind) -> CapacityError {
        CapacityError { kind, ..self }
    }
}

/// Error returned when two dense [`IndexVec`] operands have incompatible lengths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, thiserror::Error)]
#[error("vector length mismatch: expected {expected}, got {actual}")]
pub struct DimensionError {
    /// Length of the destination operand.
    pub expected: usize,
    /// Length of the source operand.
    pub actual: usize,
}

fn checked_len(kind: TableKind, count: usize) -> Result<(), CapacityError> {
    u32::try_from(count).map_err(|_| CapacityError::u32_overflow(kind, count))?;
    Ok(())
}

fn checked_next_slot(kind: TableKind, len: usize) -> Result<u32, CapacityError> {
    let overflow = || CapacityError::u32_overflow(kind, len.saturating_add(1));
    let next_len = len.checked_add(1).ok_or_else(overflow)?;
    u32::try_from(next_len).map_err(|_| overflow())?;
    u32::try_from(len).map_err(|_| overflow())
}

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

    /// Iterates over all keys in `0..count` in ascending order.
    #[must_use]
    fn range(count: u32) -> KeyRange<Self> {
        KeyRange::new(0, count)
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
    /// Returns [`CapacityError`] if the table length would exceed `u32::MAX`.
    pub fn push(&mut self, value: V) -> Result<K, CapacityError> {
        let raw = checked_next_slot(TableKind::IndexTable, self.values.len())?;
        self.values.push(value);
        Ok(K::from_index(raw))
    }

    /// Appends `value` without returning its newly assigned key.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] if the table length would exceed `u32::MAX`.
    pub fn push_discard(&mut self, value: V) -> Result<(), CapacityError> {
        self.push(value).map(|_| ())
    }

    /// Collects items from `iter`, failing cleanly if the element count would exceed `u32::MAX`.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] if `iter` yields more than `u32::MAX` elements.
    pub fn try_from_iter(
        iter: impl IntoIterator<Item = V>,
    ) -> Result<IndexVec<K, V>, CapacityError> {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let max_len = {
            #[cfg(target_pointer_width = "64")]
            {
                let [b0, b1, b2, b3] = u32::MAX.to_le_bytes();
                usize::from_le_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
            }
            #[cfg(target_pointer_width = "32")]
            {
                usize::from_le_bytes(u32::MAX.to_le_bytes())
            }
        };
        let mut values = Vec::with_capacity(lower.min(max_len));
        for value in iter {
            checked_next_slot(TableKind::IndexTable, values.len())?;
            values.push(value);
        }
        Ok(IndexVec {
            values,
            marker: PhantomData,
        })
    }

    /// Removes and returns the last `(key, value)` pair, or `None` if empty or if
    /// `self.len() > u32::MAX` (without mutating the table).
    pub fn pop(&mut self) -> Option<(K, V)> {
        let len = self.values.len();
        if len == 0 || u32::try_from(len).is_err() {
            return None;
        }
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
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] if `count` exceeds `u32::MAX`.
    pub fn try_fill(&mut self, count: usize, value: V) -> Result<(), CapacityError>
    where
        V: Clone,
    {
        checked_len(TableKind::IndexTable, count)?;
        self.values.clear();
        self.values.resize(count, value);
        Ok(())
    }

    /// Constructs a table holding `count` clones of `value`.
    ///
    /// # Errors
    ///
    /// Returns [`CapacityError`] if `count` exceeds `u32::MAX`.
    pub fn try_constant(count: usize, value: V) -> Result<IndexVec<K, V>, CapacityError>
    where
        V: Clone,
    {
        checked_len(TableKind::IndexTable, count)?;
        let mut out = IndexVec::with_capacity(count);
        out.values.resize(count, value);
        Ok(out)
    }

    /// Replaces the table contents with `count` clones of `value`, reusing capacity.
    ///
    /// Callers with untrusted lengths should prefer [`IndexVec::try_fill`] so counts exceeding
    /// `u32::MAX` are rejected explicitly.
    pub fn fill(&mut self, count: usize, value: V)
    where
        V: Clone,
    {
        self.values.clear();
        self.values.resize(count, value);
    }

    /// Constructs a table holding `count` clones of `value`.
    ///
    /// Callers with untrusted lengths should prefer [`IndexVec::try_constant`] so counts
    /// exceeding `u32::MAX` are rejected explicitly.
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

    /// Transforms every entry in place of key order, preserving the table length invariant.
    #[must_use]
    pub fn map_values<U>(&self, f: impl FnMut(&V) -> U) -> IndexVec<K, U> {
        IndexVec {
            values: self.values.iter().map(f).collect(),
            marker: PhantomData,
        }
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

    /// Adds `alpha * other` to `self`.
    ///
    /// # Errors
    ///
    /// Returns [`DimensionError`] if lengths disagree.
    pub fn axpy(&mut self, alpha: f64, other: &IndexVec<K, f64>) -> Result<(), DimensionError> {
        if self.values.len() != other.values.len() {
            return Err(DimensionError {
                expected: self.values.len(),
                actual: other.values.len(),
            });
        }
        for (slot, delta) in self.values.iter_mut().zip(&other.values) {
            *slot += alpha * delta;
        }
        Ok(())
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

/// Deduplicated first-in first-out worklist holding each key in `0..len` at most once.
#[derive(Clone, Debug)]
pub struct Worklist<K: Key> {
    queue: VecDeque<K>,
    queued: BitSet<K>,
}

impl<K: Key> Worklist<K> {
    /// Creates an empty worklist covering keys `0..len`.
    #[must_use]
    pub fn new(len: u32) -> Self {
        Self {
            queue: VecDeque::new(),
            queued: BitSet::new(len),
        }
    }

    /// Creates an empty worklist covering keys `0..len` with preallocated queue storage for at
    /// least `queue_capacity` entries.
    #[must_use]
    pub fn with_capacity(len: u32, queue_capacity: usize) -> Self {
        Self {
            queue: VecDeque::with_capacity(queue_capacity),
            queued: BitSet::new(len),
        }
    }

    /// Enqueues `key` if it is in `0..len` and not already present.
    ///
    /// Returns `true` when `key` was newly enqueued.
    pub fn push(&mut self, key: K) -> bool {
        if self.queued.insert(key) {
            self.queue.push_back(key);
            true
        } else {
            false
        }
    }

    /// Removes and returns the oldest queued key, or `None` when empty.
    pub fn pop(&mut self) -> Option<K> {
        let key = self.queue.pop_front()?;
        self.queued.remove(key);
        Some(key)
    }

    /// Returns `true` when no keys are currently queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Returns the number of keys currently queued.
    #[must_use]
    pub fn len(&self) -> usize {
        self.queue.len()
    }

    /// Removes all queued keys while keeping allocated capacity.
    pub fn clear(&mut self) {
        self.queue.clear();
        self.queued.clear();
    }
}
