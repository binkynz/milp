//! Checked access and dense kernels over typed [`IndexVec`] tables.
//!
//! Every operation reports [`Error::DimensionMismatch`] instead of truncating or
//! substituting a default when two tables disagree in length. [`Peak`] tracks maxima
//! without the `NaN` loss of [`f64::max`].

use milp_core::index::{IndexVec, Key};

use crate::error::Error;

/// Fallible element access returning [`Error::DimensionMismatch`] on a bad key.
pub(crate) trait Table<K, V> {
    /// Copies the entry stored at `key`.
    #[must_use = "reading an entry has no side effect"]
    fn at(&self, key: K) -> Result<V, Error>
    where
        V: Copy;

    /// Borrows the entry stored at `key` mutably.
    fn at_mut(&mut self, key: K) -> Result<&mut V, Error>;
}

impl<K: Key, V> Table<K, V> for IndexVec<K, V> {
    fn at(&self, key: K) -> Result<V, Error>
    where
        V: Copy,
    {
        self.get(key).copied().ok_or(Error::DimensionMismatch)
    }

    fn at_mut(&mut self, key: K) -> Result<&mut V, Error> {
        self.get_mut(key).ok_or(Error::DimensionMismatch)
    }
}

/// Running maximum of nonnegative magnitudes that keeps `NaN` once it has seen one.
///
/// Neither [`f64::max`], which discards `NaN`, nor [`f64::total_cmp`] alone, which orders
/// a negative `NaN` below every number, is safe for error measurement.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Peak(f64);

impl Peak {
    /// Peak of no values.
    pub(crate) const ZERO: Peak = Peak(0.0);

    /// Raises the peak to `value` when larger, or to `NaN` when `value` is `NaN`.
    pub(crate) fn raise(&mut self, value: f64) {
        if value.is_nan() {
            self.0 = f64::NAN;
        } else if value.total_cmp(&self.0).is_gt() {
            self.0 = value;
        }
    }

    /// Returns the largest value seen, `0.0` if none was positive, or a positive `NaN`.
    #[must_use]
    pub(crate) const fn get(self) -> f64 {
        self.0
    }
}

/// Dense floating-point vector kernels.
pub(crate) trait Dense: Sized {
    /// Creates a vector of `len` copies of `value`.
    #[must_use]
    fn constant(len: usize, value: f64) -> Self;

    /// Returns the inner product with `other`.
    #[must_use = "computing an inner product has no side effect"]
    fn dot(&self, other: &Self) -> Result<f64, Error>;

    /// Adds `alpha * other` to `self`.
    fn axpy(&mut self, alpha: f64, other: &Self) -> Result<(), Error>;

    /// Returns the largest absolute entry (`0.0` when empty, `NaN` if any entry is `NaN`).
    #[must_use]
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
        let mut peak = Peak::ZERO;
        for value in self.as_slice() {
            peak.raise(value.abs());
        }
        peak.get()
    }
}

#[cfg(test)]
mod tests {
    use milp_core::index::IndexVec;
    use milp_testkit::numeric::IEEE_EDGE_F64;

    use super::{Dense, Peak};
    use crate::slot::Var;

    #[test]
    fn peak_and_norm_inf_preserve_nan_and_handle_ieee_edges() {
        for &a in IEEE_EDGE_F64 {
            for &b in IEEE_EDGE_F64 {
                let mut peak = Peak::ZERO;
                peak.raise(a.abs());
                peak.raise(b.abs());
                let got = peak.get();
                if a.is_nan() || b.is_nan() {
                    assert!(got.is_nan(), "expected NaN for ({a:?}, {b:?}), got {got:?}");
                } else {
                    let want = a.abs().max(b.abs()).max(0.0);
                    assert_eq!(got.total_cmp(&want), std::cmp::Ordering::Equal);
                }
            }
        }

        let mut vec: IndexVec<Var, f64> = IndexVec::with_capacity(IEEE_EDGE_F64.len());
        for &value in IEEE_EDGE_F64 {
            let _ = vec.push(value).unwrap();
        }
        assert!(vec.norm_inf().is_nan());
    }
}
