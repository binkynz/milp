//! Checked access over typed [`IndexVec`] tables.
//!
//! Every operation reports [`Error::DimensionMismatch`] instead of truncating or
//! substituting a default when a key is out of range.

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

#[cfg(test)]
mod tests {
    use milp_core::index::IndexVec;
    use milp_core::units::Peak;
    use milp_core::util::f64_max;
    use milp_testkit::numeric::IEEE_EDGE_F64;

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
                    let want = f64_max(f64_max(a.abs(), b.abs()), 0.0);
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
