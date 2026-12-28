//! Reusable dense scatter accumulator with `O(nnz)` clearing and deterministic ordering.
//!
//! Tracks touched indices in a [`Bitmap`] plus compact `Vec<I>` while keeping dense
//! `f64` values in an [`IndexVec<I, f64>`]. Intentionally omits `PartialEq` because
//! raw `f64` values are stored directly.

use milp_core::index::{IndexVec, Key};

use super::Bitmap;
use crate::error::Error;

/// Sparse floating-point accumulator keyed by typed index `I`.
#[derive(Clone, Debug)]
pub struct Scattered<I: Key> {
    values: IndexVec<I, f64>,
    marked: Bitmap,
    indices: Vec<I>,
}

impl<I: Key> Scattered<I> {
    /// Creates a zeroed accumulator covering `0..len`.
    #[must_use]
    pub fn new(len: usize) -> Scattered<I> {
        let mut values = IndexVec::with_capacity(len);
        values.fill(len, 0.0);
        Scattered {
            values,
            marked: Bitmap::new(len),
            indices: Vec::new(),
        }
    }

    /// Resets and resizes the accumulator to cover `0..len`.
    pub fn resize(&mut self, len: usize) {
        self.indices.clear();
        self.marked.clear_all();
        self.marked.resize(len);
        self.values.fill(len, 0.0);
    }

    /// Returns the dense domain length.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` when no keys are currently marked in the support.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Returns the number of currently marked support entries.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` when `key` is currently marked in the active support.
    #[must_use]
    pub fn contains(&self, key: I) -> bool {
        self.marked.contains_key(key)
    }

    /// Returns the accumulated value at `key`, or `0.0` if absent or out of range.
    #[must_use]
    pub fn get(&self, key: I) -> f64 {
        self.values.get(key).copied().unwrap_or(0.0)
    }

    /// Returns the active support indices in current order.
    #[must_use]
    pub fn indices(&self) -> &[I] {
        &self.indices
    }

    /// Returns the underlying dense value table.
    #[must_use]
    pub const fn values(&self) -> &IndexVec<I, f64> {
        &self.values
    }

    /// Marks `key` in the support without modifying its stored value.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `key` is outside `0..self.len()`.
    pub fn mark(&mut self, key: I) -> Result<(), Error> {
        if key.index() >= self.values.len() {
            return Err(Error::DimensionMismatch);
        }
        if self.marked.set_key(key) {
            self.indices.push(key);
        }
        Ok(())
    }

    /// Adds `delta` to `key`, marking it in the support if not already present.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `key` is outside `0..self.len()`.
    pub fn add(&mut self, key: I, delta: f64) -> Result<(), Error> {
        let slot = self.values.get_mut(key).ok_or(Error::DimensionMismatch)?;
        if self.marked.set_key(key) {
            self.indices.push(key);
        }
        *slot += delta;
        Ok(())
    }

    /// Overwrites the value at `key`, marking it in the support if not already present.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `key` is outside `0..self.len()`.
    pub fn set(&mut self, key: I, value: f64) -> Result<(), Error> {
        let slot = self.values.get_mut(key).ok_or(Error::DimensionMismatch)?;
        if self.marked.set_key(key) {
            self.indices.push(key);
        }
        *slot = value;
        Ok(())
    }

    /// Iterates over `(key, value)` pairs for all marked support entries.
    pub fn iter(&self) -> impl Iterator<Item = (I, f64)> + '_ {
        self.indices.iter().copied().map(|key| (key, self.get(key)))
    }

    /// Sorts the active support indices in ascending key order.
    pub fn sort_indices(&mut self) {
        self.indices.sort();
    }

    /// Drops marked entries whose magnitude does not exceed `zero_tol`.
    pub fn tidy(&mut self, zero_tol: f64) {
        let values = &mut self.values;
        let marked = &mut self.marked;
        self.indices.retain(|&key| {
            let keep = values
                .get(key)
                .is_some_and(|val| val.abs().total_cmp(&zero_tol).is_gt());
            if !keep {
                if let Some(slot) = values.get_mut(key) {
                    *slot = 0.0;
                }
                marked.clear_key(key);
            }
            keep
        });
    }

    /// Clears only the touched entries in `O(nnz)` time.
    pub fn clear(&mut self) {
        for key in self.indices.drain(..) {
            if let Some(slot) = self.values.get_mut(key) {
                *slot = 0.0;
            }
            self.marked.clear_key(key);
        }
    }

    /// Tidies, sorts, copies surviving `(key, value)` pairs into `out`, and clears `self`.
    pub fn drain_sorted(&mut self, zero_tol: f64, out: &mut Vec<(I, f64)>) {
        out.clear();
        self.tidy(zero_tol);
        self.sort_indices();
        out.reserve(self.indices.len());
        for key in self.indices.drain(..) {
            let value = self.values.get(key).copied().unwrap_or(0.0);
            out.push((key, value));
            if let Some(slot) = self.values.get_mut(key) {
                *slot = 0.0;
            }
            self.marked.clear_key(key);
        }
    }
}
