//! Sparse accumulator workspace supporting O(nnz) reset and deterministic sorted extraction.

use super::Error;
use crate::index::{BitSet, IndexVec, Key};
use crate::util::u32_to_usize;

/// Dense workspace tracking a sparse subset of touched keys for O(nnz) scatter/gather passes.
#[derive(Clone, Debug)]
pub struct Scattered<K, V = f64> {
    values: IndexVec<K, V>,
    marked: BitSet<K>,
    touched: Vec<K>,
}

impl<K: Key, V: Copy + Default> Scattered<K, V> {
    /// Creates an empty workspace covering keys `0..len`.
    #[must_use]
    pub fn new(len: u32) -> Self {
        let mut values = IndexVec::with_capacity(u32_to_usize(len));
        values.fill(u32_to_usize(len), V::default());
        Self {
            values,
            marked: BitSet::new(len),
            touched: Vec::new(),
        }
    }

    /// Returns the total addressable key count.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.marked.len()
    }

    /// Returns `true` when the workspace has zero addressable keys.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.marked.is_empty()
    }

    /// Returns the number of currently touched keys.
    #[must_use]
    pub fn touched_count(&self) -> usize {
        self.touched.len()
    }

    /// Returns the currently touched keys in insertion order.
    #[must_use]
    pub fn touched(&self) -> &[K] {
        &self.touched
    }

    /// Returns `true` if `key` has been touched since the last clear or drain.
    #[must_use]
    pub fn is_marked(&self, key: K) -> bool {
        self.marked.contains(key)
    }

    /// Returns the current value stored at `key`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, key: K) -> Option<V> {
        self.values.get(key).copied()
    }

    /// Writes `value` to `key`, marking `key` as touched if not already marked.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `key` is outside `0..self.len()`.
    pub fn set(&mut self, key: K, value: V) -> Result<(), Error> {
        let slot = self.values.get_mut(key).ok_or(Error::IndexOutOfRange {
            index: key.get(),
            limit: self.marked.len(),
        })?;
        if self.marked.insert(key) {
            self.touched.push(key);
        }
        *slot = value;
        Ok(())
    }

    /// Combines `delta` into the current entry at `key`, marking it touched if absent.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `key` is outside `0..self.len()`.
    pub fn accumulate(
        &mut self,
        key: K,
        delta: V,
        combine: impl FnOnce(V, V) -> V,
    ) -> Result<(), Error> {
        let slot = self.values.get_mut(key).ok_or(Error::IndexOutOfRange {
            index: key.get(),
            limit: self.marked.len(),
        })?;
        if self.marked.insert(key) {
            self.touched.push(key);
            *slot = combine(V::default(), delta);
        } else {
            *slot = combine(*slot, delta);
        }
        Ok(())
    }

    /// Extracts all touched `(key, value)` pairs sorted by ascending key and resets in O(nnz).
    pub fn drain_sorted(&mut self) -> Vec<(K, V)> {
        self.touched.sort_unstable();
        let mut out = Vec::with_capacity(self.touched.len());
        for key in self.touched.drain(..) {
            if let Some(slot) = self.values.get_mut(key) {
                out.push((key, *slot));
                *slot = V::default();
            }
            self.marked.remove(key);
        }
        out
    }

    /// Clears all touched entries back to `V::default()` in O(nnz) time.
    pub fn clear(&mut self) {
        for key in self.touched.drain(..) {
            if let Some(slot) = self.values.get_mut(key) {
                *slot = V::default();
            }
            self.marked.remove(key);
        }
    }

    /// Resizes and clears the workspace to cover keys `0..len` when the current length differs.
    ///
    /// Leaves existing entries and touched state unchanged when `self.len() == len`.
    pub fn ensure_len(&mut self, len: u32) {
        if self.marked.len() == len {
            return;
        }
        self.touched.clear();
        self.marked.clear();
        self.marked.resize(len);
        self.values.fill(u32_to_usize(len), V::default());
    }
}
