//! Barrier-folded deterministic logical memory ledger.
//!
//! Tracks logical byte estimates purely from element counts (`.len()`) and fixed
//! per-element byte constants. Never inspects allocator metadata, `Vec::capacity()`,
//! or mid-epoch atomics, ensuring identical values across thread counts and allocators.

use std::mem;

/// Subsystem categories accounted inside [`MemoryLedger`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryBucket {
    /// Working model sparse matrices and column/row descriptors.
    Model,
    /// Reversible bound trail and propagation watch lists.
    Trail,
    /// Learned conflict clauses and conflict watch structures.
    Conflict,
    /// Cutting-plane pool entries and proof premises.
    CutPool,
    /// Open branch-and-bound nodes and domain delta lists.
    Tree,
    /// Heuristic candidate pool and auxiliary sub-MIP buffers.
    Heuristics,
    /// Certification DAG steps and proof artifacts.
    Certification,
}

impl MemoryBucket {
    /// All canonical memory buckets in deterministic fold order.
    pub const ALL: [Self; 7] = [
        Self::Model,
        Self::Trail,
        Self::Conflict,
        Self::CutPool,
        Self::Tree,
        Self::Heuristics,
        Self::Certification,
    ];

    /// Dense array index matching [`MemoryBucket::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Model => 0,
            Self::Trail => 1,
            Self::Conflict => 2,
            Self::CutPool => 3,
            Self::Tree => 4,
            Self::Heuristics => 5,
            Self::Certification => 6,
        }
    }
}

/// Deterministic logical byte estimate for a slice or sequence of `len` elements of `T`.
///
/// Uses `len` and `size_of::<T>()` exclusively (never `capacity()`).
#[must_use]
pub const fn logical_bytes_for_slice<T>(len: usize) -> u64 {
    (len as u64).saturating_mul(mem::size_of::<T>() as u64)
}

/// Deterministic logical byte estimate from an explicit element count and fixed stride.
#[must_use]
pub const fn logical_bytes_for_count(len: usize, bytes_per_item: u64) -> u64 {
    (len as u64).saturating_mul(bytes_per_item)
}

/// Per-worker signed logical byte delta accumulated during one deterministic epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryDelta {
    bytes: [i128; MemoryBucket::ALL.len()],
}

impl MemoryDelta {
    /// Creates an all-zero delta.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            bytes: [0; MemoryBucket::ALL.len()],
        }
    }

    /// Records a logical allocation of `n_bytes` in `bucket`.
    pub fn record_alloc(&mut self, bucket: MemoryBucket, n_bytes: u64) {
        if let Some(slot) = self.bytes.get_mut(bucket.index()) {
            *slot = slot.saturating_add(i128::from(n_bytes));
        }
    }

    /// Records a logical release of `n_bytes` in `bucket`.
    pub fn record_free(&mut self, bucket: MemoryBucket, n_bytes: u64) {
        if let Some(slot) = self.bytes.get_mut(bucket.index()) {
            *slot = slot.saturating_sub(i128::from(n_bytes));
        }
    }

    /// Returns the signed delta recorded for `bucket`.
    #[must_use]
    pub fn get(&self, bucket: MemoryBucket) -> i128 {
        self.bytes.get(bucket.index()).copied().unwrap_or(0)
    }

    /// Adds another delta elementwise.
    pub fn add_assign(&mut self, other: &Self) {
        for bucket in MemoryBucket::ALL {
            if let Some(slot) = self.bytes.get_mut(bucket.index()) {
                *slot = slot.saturating_add(other.get(bucket));
            }
        }
    }

    /// Returns `true` when every bucket delta is zero.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.bytes.iter().all(|&b| b == 0)
    }
}

/// Canonical barrier-folded deterministic logical memory ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLedger {
    bucket_bytes: [u64; MemoryBucket::ALL.len()],
    peak_total_bytes: u64,
    soft_limit_bytes: Option<u64>,
}

impl Default for MemoryLedger {
    fn default() -> Self {
        Self::new(None)
    }
}

impl MemoryLedger {
    /// Creates an empty ledger with an optional deterministic soft byte limit.
    #[must_use]
    pub const fn new(soft_limit_bytes: Option<u64>) -> Self {
        Self {
            bucket_bytes: [0; MemoryBucket::ALL.len()],
            peak_total_bytes: 0,
            soft_limit_bytes,
        }
    }

    /// Returns the configured optional soft limit in logical bytes.
    #[must_use]
    pub const fn soft_limit_bytes(&self) -> Option<u64> {
        self.soft_limit_bytes
    }

    /// Returns current logical bytes in `bucket`.
    #[must_use]
    pub fn bucket_bytes(&self, bucket: MemoryBucket) -> u64 {
        self.bucket_bytes.get(bucket.index()).copied().unwrap_or(0)
    }

    /// Returns the sum of logical bytes across all buckets.
    #[must_use]
    pub fn total_bytes(&self) -> u64 {
        self.bucket_bytes
            .iter()
            .copied()
            .fold(0_u64, u64::saturating_add)
    }

    /// Returns the highest barrier-folded total logical byte count observed.
    #[must_use]
    pub const fn peak_total_bytes(&self) -> u64 {
        self.peak_total_bytes
    }

    /// Returns `true` when a soft limit is configured and `total_bytes() > limit`.
    #[must_use]
    pub fn is_over_soft_limit(&self) -> bool {
        self.soft_limit_bytes
            .is_some_and(|limit| self.total_bytes() > limit)
    }

    /// Deterministically folds a slice of per-worker deltas at a synchronization barrier.
    ///
    /// Sums signed deltas across workers before clamping each bucket at zero, so the
    /// result is independent of worker arrival order (commutative and associative up to
    /// saturation).
    pub fn fold_barrier(&mut self, deltas: &[MemoryDelta]) {
        let mut combined = MemoryDelta::zero();
        for delta in deltas {
            combined.add_assign(delta);
        }
        for bucket in MemoryBucket::ALL {
            if let Some(slot) = self.bucket_bytes.get_mut(bucket.index()) {
                let updated = i128::from(*slot).saturating_add(combined.get(bucket));
                *slot = if updated <= 0 {
                    0
                } else {
                    u64::try_from(updated).unwrap_or(u64::MAX)
                };
            }
        }
        let total = self.total_bytes();
        if total > self.peak_total_bytes {
            self.peak_total_bytes = total;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MemoryBucket, MemoryDelta, MemoryLedger, logical_bytes_for_count, logical_bytes_for_slice,
    };

    #[test]
    fn logical_bytes_use_len_and_fixed_stride() {
        assert_eq!(logical_bytes_for_slice::<u64>(5), 40);
        assert_eq!(logical_bytes_for_count(10, 24), 240);
        assert_eq!(logical_bytes_for_count(0, 64), 0);
    }

    #[test]
    fn fold_barrier_is_order_independent_and_tracks_peak() {
        let mut d0 = MemoryDelta::zero();
        d0.record_alloc(MemoryBucket::CutPool, 1_000);
        d0.record_free(MemoryBucket::Tree, 200);

        let mut d1 = MemoryDelta::zero();
        d1.record_alloc(MemoryBucket::Tree, 500);
        d1.record_free(MemoryBucket::CutPool, 400);

        let mut l_ab = MemoryLedger::new(Some(800));
        l_ab.fold_barrier(&[d0, d1]);

        let mut l_ba = MemoryLedger::new(Some(800));
        l_ba.fold_barrier(&[d1, d0]);

        assert_eq!(l_ab, l_ba);
        assert_eq!(l_ab.bucket_bytes(MemoryBucket::CutPool), 600);
        assert_eq!(l_ab.bucket_bytes(MemoryBucket::Tree), 300);
        assert_eq!(l_ab.total_bytes(), 900);
        assert_eq!(l_ab.peak_total_bytes(), 900);
        assert!(l_ab.is_over_soft_limit());

        let mut release = MemoryDelta::zero();
        release.record_free(MemoryBucket::CutPool, 9_999);
        release.record_free(MemoryBucket::Tree, 300);
        l_ab.fold_barrier(&[release]);
        assert_eq!(l_ab.total_bytes(), 0);
        assert_eq!(l_ab.peak_total_bytes(), 900);
        assert!(!l_ab.is_over_soft_limit());
    }
}
