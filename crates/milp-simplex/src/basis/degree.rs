//! Typed intrusive doubly-linked degree lists backed by `u32` sentinels.

use milp_core::index::{IndexVec, Key};
use milp_core::util::u32_to_usize;

use super::peer::ABSENT;
use crate::types::Error;

/// Typed intrusive doubly-linked degree lists backed by `u32` sentinels (`ABSENT`).
#[derive(Clone, Debug)]
pub(super) struct DegreeList<K> {
    head: Vec<u32>,
    prev: IndexVec<K, u32>,
    next: IndexVec<K, u32>,
    cur_deg: IndexVec<K, u32>,
}

impl<K: Key> Default for DegreeList<K> {
    fn default() -> Self {
        Self {
            head: Vec::new(),
            prev: IndexVec::new(),
            next: IndexVec::new(),
            cur_deg: IndexVec::new(),
        }
    }
}

impl<K: Key> DegreeList<K> {
    /// Resets all degree buckets for keys `0..dim`.
    pub(super) fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.head.clear();
        self.head.resize(dim.saturating_add(1), ABSENT);
        self.prev.clear();
        self.prev.try_fill(dim, ABSENT)?;
        self.next.clear();
        self.next.try_fill(dim, ABSENT)?;
        self.cur_deg.clear();
        self.cur_deg.try_fill(dim, 0)?;
        Ok(())
    }

    /// Removes `key` from its current degree bucket, if present.
    pub(super) fn remove(&mut self, key: K) {
        let Some(&deg) = self.cur_deg.get(key) else {
            return;
        };
        if deg == 0 {
            return;
        }
        let prev_raw = self.prev.get(key).copied().unwrap_or(ABSENT);
        let next_raw = self.next.get(key).copied().unwrap_or(ABSENT);
        if prev_raw == ABSENT {
            if let Some(slot) = self.head.get_mut(u32_to_usize(deg)) {
                *slot = next_raw;
            }
        } else if let Some(slot) = self.next.get_mut(K::from_index(prev_raw)) {
            *slot = next_raw;
        }
        if next_raw != ABSENT
            && let Some(slot) = self.prev.get_mut(K::from_index(next_raw))
        {
            *slot = prev_raw;
        }
        if let Some(slot) = self.prev.get_mut(key) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.next.get_mut(key) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.cur_deg.get_mut(key) {
            *slot = 0;
        }
    }

    /// Moves `key` to degree bucket `deg` (or removes it when `deg == 0`).
    pub(super) fn set(&mut self, key: K, deg: usize) {
        self.remove(key);
        if deg == 0 {
            return;
        }
        let Ok(deg_u32) = u32::try_from(deg) else {
            return;
        };
        let Some(head_slot) = self.head.get_mut(deg) else {
            return;
        };
        let old_head = *head_slot;
        *head_slot = key.get();
        if let Some(slot) = self.prev.get_mut(key) {
            *slot = ABSENT;
        }
        if let Some(slot) = self.next.get_mut(key) {
            *slot = old_head;
        }
        if old_head != ABSENT
            && let Some(slot) = self.prev.get_mut(K::from_index(old_head))
        {
            *slot = key.get();
        }
        if let Some(slot) = self.cur_deg.get_mut(key) {
            *slot = deg_u32;
        }
    }

    /// Pops one key from degree bucket `1`, if non-empty.
    #[cfg(test)]
    pub(super) fn pop_singleton(&mut self) -> Option<K> {
        let raw = self.head.get(1).copied().unwrap_or(ABSENT);
        if raw == ABSENT {
            return None;
        }
        let key = K::from_index(raw);
        self.remove(key);
        Some(key)
    }

    /// Head key of degree bucket `deg`, if non-empty.
    #[must_use]
    pub(super) fn head(&self, deg: usize) -> Option<K> {
        let raw = self.head.get(deg).copied().unwrap_or(ABSENT);
        (raw != ABSENT).then(|| K::from_index(raw))
    }

    /// Next key after `key` in its degree bucket, if any.
    #[must_use]
    pub(super) fn next(&self, key: K) -> Option<K> {
        let raw = self.next.get(key).copied().unwrap_or(ABSENT);
        (raw != ABSENT).then(|| K::from_index(raw))
    }

    /// Smallest non-empty degree `>= 1`, or `key_cap` when all buckets are empty.
    #[must_use]
    pub(super) fn min_live_deg(&self) -> usize {
        for (deg, &head_raw) in self.head.iter().enumerate().skip(1) {
            if head_raw != ABSENT {
                return deg;
            }
        }
        self.next.len()
    }

    /// Upper exclusive bound on valid degree bucket indices (`dim + 1`).
    #[must_use]
    pub(super) fn max_bucket(&self) -> usize {
        self.head.len()
    }

    /// Returns `true` when degree bucket `1` is non-empty.
    #[cfg(test)]
    #[must_use]
    pub(super) fn has_singleton(&self) -> bool {
        self.head(1).is_some()
    }
}
