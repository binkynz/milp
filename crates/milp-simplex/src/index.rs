//! Dense typed-key tables (`index::Key` and `index::Vec`).

use std::marker::PhantomData;

use crate::{column, row};

/// A dense identifier that indexes an [`index::Vec`](Vec) by its zero-based slot.
pub trait Key: Copy {
    /// Returns the zero-based slot index.
    fn slot(self) -> usize;

    /// Constructs a key from a zero-based `u32` slot index.
    fn from_slot(slot: u32) -> Self;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Var(u32);

impl Key for Var {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Var {
        Var(slot)
    }
}

impl From<column::Id> for Var {
    fn from(column: column::Id) -> Var {
        Var(column.get())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Row(u32);

impl Key for Row {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Row {
        Row(slot)
    }
}

impl From<row::Id> for Row {
    fn from(row: row::Id) -> Row {
        Row(row.get())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Position(u32);

impl Key for Position {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Position {
        Position(slot)
    }
}

// An eta's place in its file: the order etas were created in, which is the order solves apply
// them in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct Eta(u32);

impl Key for Eta {
    fn slot(self) -> usize {
        self.0 as usize
    }

    fn from_slot(slot: u32) -> Eta {
        Eta(slot)
    }
}

/// A dense table keyed by a typed [`Key`] in slot order.
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct Vec<I, T> {
    values: std::vec::Vec<T>,
    key: PhantomData<fn(I)>,
}

// Copying into an existing vector reuses its allocation, which a hot start's copy back relies on.
impl<I, T: Clone> Clone for Vec<I, T> {
    fn clone(&self) -> Vec<I, T> {
        Vec {
            values: self.values.clone(),
            key: PhantomData,
        }
    }

    fn clone_from(&mut self, source: &Vec<I, T>) {
        self.values.clone_from(&source.values);
    }
}

impl<I: Key, T> Vec<I, T> {
    /// Creates an empty dense table.
    pub fn new() -> Vec<I, T> {
        Vec {
            values: std::vec::Vec::new(),
            key: PhantomData,
        }
    }

    /// Looks up the entry at `key`, or `None` if out of range.
    pub fn get(&self, key: I) -> Option<&T> {
        self.values.get(key.slot())
    }

    /// Returns a mutable reference to the entry at `key`, or `None` if out of range.
    pub fn get_mut(&mut self, key: I) -> Option<&mut T> {
        self.values.get_mut(key.slot())
    }

    /// Returns the number of stored entries, saturating at `u32::MAX`.
    pub fn count(&self) -> u32 {
        u32::try_from(self.values.len()).unwrap_or(u32::MAX)
    }

    /// Returns the next slot index if it still fits in `u32`.
    pub fn next(&self) -> Option<u32> {
        u32::try_from(self.values.len()).ok()
    }

    /// Iterates over `(key, &value)` pairs in slot order.
    pub fn iter(&self) -> impl Iterator<Item = (I, &T)> + '_ {
        (0_u32..)
            .zip(self.values.iter())
            .map(|(slot, value)| (I::from_slot(slot), value))
    }

    /// Returns the underlying dense slice in slot order.
    pub fn values(&self) -> &[T] {
        &self.values
    }

    /// Returns a mutable view of the underlying dense slice in slot order.
    pub fn values_mut(&mut self) -> &mut [T] {
        &mut self.values
    }

    /// Replaces the table with `count` clones of `value`, reusing existing capacity.
    pub fn fill(&mut self, count: u32, value: T)
    where
        T: Clone,
    {
        self.values.clear();
        self.values.resize(count as usize, value);
    }

    /// Appends `value` at the next slot and returns its key.
    pub fn push(&mut self, value: T) -> I {
        let key = I::from_slot(self.count());

        self.values.push(value);
        key
    }

    /// Releases excess capacity held by the backing vector.
    pub fn shrink_to_fit(&mut self) {
        self.values.shrink_to_fit();
    }
}

impl<I, T> FromIterator<T> for Vec<I, T> {
    fn from_iter<V: IntoIterator<Item = T>>(values: V) -> Vec<I, T> {
        Vec {
            values: values.into_iter().collect(),
            key: PhantomData,
        }
    }
}

impl<I: Key, T> Default for Vec<I, T> {
    fn default() -> Vec<I, T> {
        Vec::new()
    }
}
