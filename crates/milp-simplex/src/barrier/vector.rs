//! Checked access and dense kernels over typed [`IndexVec`] tables.
//!
//! Every operation reports [`Error::DimensionMismatch`] instead of truncating or
//! substituting a default when two tables disagree in length.

use milp_core::index::{IndexVec, Key};

use crate::error::Error;

/// Fallible element access returning [`Error::DimensionMismatch`] on a bad key.
pub(crate) trait Table<K, V> {
    /// Copies the entry stored at `key`.
    fn at(&self, key: K) -> Result<V, Error>;

    /// Borrows the entry stored at `key` mutably.
    fn at_mut(&mut self, key: K) -> Result<&mut V, Error>;
}

impl<K: Key, V: Copy> Table<K, V> for IndexVec<K, V> {
    fn at(&self, key: K) -> Result<V, Error> {
        self.get(key).copied().ok_or(Error::DimensionMismatch)
    }

    fn at_mut(&mut self, key: K) -> Result<&mut V, Error> {
        self.get_mut(key).ok_or(Error::DimensionMismatch)
    }
}

/// Dense floating-point vector kernels.
pub(crate) trait Dense: Sized {
    /// Creates a vector of `len` copies of `value`.
    fn constant(len: usize, value: f64) -> Self;

    /// Returns the inner product with `other`.
    fn dot(&self, other: &Self) -> Result<f64, Error>;

    /// Adds `alpha * other` to `self`.
    fn axpy(&mut self, alpha: f64, other: &Self) -> Result<(), Error>;

    /// Returns the largest absolute entry (`0.0` when empty, `NaN` if any entry is `NaN`).
    fn norm_inf(&self) -> f64;
}

impl<K: Key> Dense for IndexVec<K, f64> {
    fn constant(len: usize, value: f64) -> Self {
        let mut out = IndexVec::with_capacity(len);
        out.fill(len, value);
        out
    }

    fn dot(&self, other: &Self) -> Result<f64, Error> {
        if self.len() != other.len() {
            return Err(Error::DimensionMismatch);
        }
        Ok(self
            .as_slice()
            .iter()
            .zip(other.as_slice())
            .map(|(a, b)| a * b)
            .sum())
    }

    fn axpy(&mut self, alpha: f64, other: &Self) -> Result<(), Error> {
        if self.len() != other.len() {
            return Err(Error::DimensionMismatch);
        }
        for (slot, delta) in self.as_mut_slice().iter_mut().zip(other.as_slice()) {
            *slot += alpha * delta;
        }
        Ok(())
    }

    fn norm_inf(&self) -> f64 {
        self.as_slice().iter().fold(0.0, |acc, value| {
            let mag = value.abs();
            if mag.total_cmp(&acc).is_gt() {
                mag
            } else {
                acc
            }
        })
    }
}
