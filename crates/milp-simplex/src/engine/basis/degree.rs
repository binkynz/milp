//! Typed intrusive doubly-linked degree lists backed by `u32` sentinels.

use milp_core::index::{IndexVec, Key};
use milp_core::util::u32_to_usize;

use super::peer::ABSENT;
use crate::engine::types::Error;

/// Typed intrusive doubly-linked degree lists backed by `u32` sentinels (`ABSENT`).
#[derive(Clone, Debug)]
pub(super) struct DegreeList<K> {
    head: Vec<u32>,
    prev: IndexVec<K, u32>,
    next: IndexVec<K, u32>,
    cur_deg: IndexVec<K, u32>,
    min_deg: usize,
}

impl<K: Key> Default for DegreeList<K> {
    fn default() -> Self {
        Self {
            head: Vec::new(),
            prev: IndexVec::new(),
            next: IndexVec::new(),
            cur_deg: IndexVec::new(),
            min_deg: 1,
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
        self.min_deg = self.head.len();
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
        let Some(&prev_raw) = self.prev.get(key) else {
            return;
        };
        let Some(&next_raw) = self.next.get(key) else {
            return;
        };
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
        if deg < self.min_deg {
            self.min_deg = deg;
        }
    }

    /// Head key of degree bucket `deg`, if non-empty.
    #[must_use]
    pub(super) fn head(&self, deg: usize) -> Option<K> {
        let raw = self.head.get(deg).copied()?;
        (raw != ABSENT).then(|| K::from_index(raw))
    }

    /// Next key after `key` in its degree bucket, if any.
    #[must_use]
    pub(super) fn next(&self, key: K) -> Option<K> {
        let raw = self.next.get(key).copied()?;
        (raw != ABSENT).then(|| K::from_index(raw))
    }

    /// Smallest non-empty degree `>= 1`, or `key_cap` when all buckets are empty.
    #[must_use]
    pub(super) fn min_live_deg(&mut self) -> usize {
        let mut deg = self.min_deg.max(1);
        while let Some(&head_raw) = self.head.get(deg) {
            if head_raw != ABSENT {
                self.min_deg = deg;
                return deg;
            }
            deg = deg.saturating_add(1);
        }
        self.min_deg = self.head.len();
        self.next.len()
    }

    /// Upper exclusive bound on valid degree bucket indices (`dim + 1`).
    #[must_use]
    pub(super) fn max_bucket(&self) -> usize {
        self.head.len()
    }
}
