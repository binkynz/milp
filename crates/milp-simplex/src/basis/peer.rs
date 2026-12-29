//! Encapsulated paired row/column swap-remove sparse matrix and typed intrusive degree lists.
//!
//! All cross-peer offsets are packed as `u32` and maintained strictly inside [`PeerMatrix`]; no
//! peer index or raw removal tuple ever escapes this module.

use milp_core::index::{CapacityError, IndexVec, Key, TableKind};
use milp_core::util::u32_to_usize;

use crate::types::Error;

/// Sentinel stored in packed `u32` lookup tables and intrusive degree lists.
pub(super) const ABSENT: u32 = u32::MAX;

type RemovedSlot<E> = (E, f64, usize, Option<(E, usize)>);

#[derive(Clone, Copy, Debug, Default)]
struct SlotSpan {
    start: u32,
    len: u32,
    cap: u32,
}

impl SlotSpan {
    const fn new(start: u32, len: u32, cap: u32) -> Self {
        Self { start, len, cap }
    }

    fn range(self) -> std::ops::Range<usize> {
        let s = u32_to_usize(self.start);
        s..s.saturating_add(u32_to_usize(self.len))
    }

    const fn end(self) -> usize {
        u32_to_usize(self.start).saturating_add(u32_to_usize(self.len))
    }

    const fn cap_end(self) -> usize {
        u32_to_usize(self.start).saturating_add(u32_to_usize(self.cap))
    }
}

#[derive(Clone, Debug)]
struct PeerSide<K, E> {
    indices: Vec<E>,
    values: Vec<f64>,
    peers: Vec<u32>,
    spans: IndexVec<K, SlotSpan>,
    live_nnz: usize,
}

impl<K: Key, E: Key> Default for PeerSide<K, E> {
    fn default() -> Self {
        Self {
            indices: Vec::new(),
            values: Vec::new(),
            peers: Vec::new(),
            spans: IndexVec::new(),
            live_nnz: 0,
        }
    }
}

impl<K: Key, E: Key> PeerSide<K, E> {
    fn reset_with_counts(&mut self, counts: &[usize]) -> Result<(), Error> {
        let mut total = 0_u32;
        self.spans.clear();
        self.spans.reserve(counts.len());
        for &count in counts {
            let cap = u32::try_from(count)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, count))?;
            let _ = self.spans.push(SlotSpan::new(total, 0, cap))?;
            total = total
                .checked_add(cap)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        }
        let len = u32_to_usize(total);
        self.indices.clear();
        self.values.clear();
        self.peers.clear();
        self.extend_zeros(len);
        self.live_nnz = 0;
        Ok(())
    }

    #[cfg(test)]
    fn reset_empty(&mut self, slot_count: usize) -> Result<(), Error> {
        self.spans.clear();
        self.spans.try_fill(slot_count, SlotSpan::default())?;
        self.indices.clear();
        self.values.clear();
        self.peers.clear();
        self.live_nnz = 0;
        Ok(())
    }

    fn slot_len(&self, slot: K) -> usize {
        self.spans.get(slot).map_or(0, |sp| u32_to_usize(sp.len))
    }

    fn entries(&self, slot: K) -> Option<(&[E], &[f64])> {
        let range = self.spans.get(slot)?.range();
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    fn entry(&self, slot: K, off: usize) -> Option<(E, f64)> {
        let span = *self.spans.get(slot)?;
        if off >= u32_to_usize(span.len) {
            return None;
        }
        let idx = u32_to_usize(span.start).checked_add(off)?;
        Some((*self.indices.get(idx)?, *self.values.get(idx)?))
    }

    fn slot_idx(&self, slot: K, off: usize) -> Result<usize, Error> {
        let span = *self.spans.get(slot).ok_or(Error::DimensionMismatch)?;
        if off >= u32_to_usize(span.len) {
            return Err(Error::DimensionMismatch);
        }
        u32_to_usize(span.start)
            .checked_add(off)
            .ok_or(Error::DimensionMismatch)
    }

    fn set_value(&mut self, slot: K, off: usize, val: f64) -> Result<(E, usize), Error> {
        let idx = self.slot_idx(slot, off)?;
        *self.values.get_mut(idx).ok_or(Error::DimensionMismatch)? = val;
        Ok((
            *self.indices.get(idx).ok_or(Error::DimensionMismatch)?,
            u32_to_usize(*self.peers.get(idx).ok_or(Error::DimensionMismatch)?),
        ))
    }

    fn set_peer(&mut self, slot: K, off: usize, peer_off: u32) -> Result<(), Error> {
        let idx = self.slot_idx(slot, off)?;
        *self.peers.get_mut(idx).ok_or(Error::DimensionMismatch)? = peer_off;
        Ok(())
    }

    fn push_within_cap(
        &mut self,
        slot: K,
        entry: E,
        val: f64,
        peer_off: u32,
    ) -> Result<u32, Error> {
        let span = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        if span.len >= span.cap {
            return Err(Error::DimensionMismatch);
        }
        let off = span.len;
        let dst = span.end();
        *self.indices.get_mut(dst).ok_or(Error::DimensionMismatch)? = entry;
        *self.values.get_mut(dst).ok_or(Error::DimensionMismatch)? = val;
        *self.peers.get_mut(dst).ok_or(Error::DimensionMismatch)? = peer_off;
        span.len = span.len.saturating_add(1);
        self.live_nnz = self.live_nnz.saturating_add(1);
        Ok(off)
    }

    fn extend_zeros(&mut self, extra: usize) {
        let new_len = self.indices.len().saturating_add(extra);
        self.indices.resize(new_len, E::from_index(0));
        self.values.resize(new_len, 0.0);
        self.peers.resize(new_len, 0);
    }

    fn rollback_last(&mut self, slot: K) {
        if let Some(span) = self.spans.get_mut(slot)
            && span.len > 0
        {
            span.len = span.len.saturating_sub(1);
            self.live_nnz = self.live_nnz.saturating_sub(1);
        }
    }

    fn push(&mut self, slot: K, entry: E, val: f64, peer_off: u32) -> Result<u32, Error> {
        let span = *self.spans.get(slot).ok_or(Error::DimensionMismatch)?;
        if span.len < span.cap {
            return self.push_within_cap(slot, entry, val, peer_off);
        }
        let new_cap = span
            .cap
            .saturating_mul(2)
            .max(4)
            .max(span.len.saturating_add(1));
        if span.cap_end() == self.indices.len() {
            let extra = u32_to_usize(new_cap.saturating_sub(span.cap));
            let _ = u32::try_from(self.indices.len().saturating_add(extra))
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
            self.extend_zeros(extra);
            self.spans
                .get_mut(slot)
                .ok_or(Error::DimensionMismatch)?
                .cap = new_cap;
        } else {
            let new_start = u32::try_from(self.indices.len())
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
            let _ = new_start
                .checked_add(new_cap)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
            let old_range = span.range();
            let pad = u32_to_usize(new_cap.saturating_sub(span.len));
            self.indices.reserve(u32_to_usize(new_cap));
            self.values.reserve(u32_to_usize(new_cap));
            self.peers.reserve(u32_to_usize(new_cap));
            self.indices.extend_from_within(old_range.clone());
            self.values.extend_from_within(old_range.clone());
            self.peers.extend_from_within(old_range);
            self.extend_zeros(pad);
            *self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)? =
                SlotSpan::new(new_start, span.len, new_cap);
        }
        self.push_within_cap(slot, entry, val, peer_off)
    }

    fn swap_remove_at(&mut self, slot: K, off: usize) -> Result<RemovedSlot<E>, Error> {
        let span = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        let len = u32_to_usize(span.len);
        if off >= len {
            return Err(Error::DimensionMismatch);
        }
        let start = u32_to_usize(span.start);
        let target = start.checked_add(off).ok_or(Error::DimensionMismatch)?;
        let last = start
            .checked_add(len.saturating_sub(1))
            .ok_or(Error::DimensionMismatch)?;

        let removed_entry = *self.indices.get(target).ok_or(Error::DimensionMismatch)?;
        let removed_val = *self.values.get(target).ok_or(Error::DimensionMismatch)?;
        let removed_peer = u32_to_usize(*self.peers.get(target).ok_or(Error::DimensionMismatch)?);

        let moved = if target == last {
            None
        } else {
            let (me, mv, mp) = (
                *self.indices.get(last).ok_or(Error::DimensionMismatch)?,
                *self.values.get(last).ok_or(Error::DimensionMismatch)?,
                *self.peers.get(last).ok_or(Error::DimensionMismatch)?,
            );
            *self
                .indices
                .get_mut(target)
                .ok_or(Error::DimensionMismatch)? = me;
            *self
                .values
                .get_mut(target)
                .ok_or(Error::DimensionMismatch)? = mv;
            *self.peers.get_mut(target).ok_or(Error::DimensionMismatch)? = mp;
            Some((me, u32_to_usize(mp)))
        };

        span.len = span.len.saturating_sub(1);
        self.live_nnz = self.live_nnz.saturating_sub(1);
        Ok((removed_entry, removed_val, removed_peer, moved))
    }

    fn needs_compaction(&self) -> bool {
        let cap_len = self.indices.len();
        cap_len > 256 && cap_len > self.live_nnz.saturating_mul(4)
    }

    fn compact(&mut self) -> Result<(), Error> {
        let mut new_indices = Vec::with_capacity(self.live_nnz);
        let mut new_values = Vec::with_capacity(self.live_nnz);
        let mut new_peers = Vec::with_capacity(self.live_nnz);
        for (_, span) in self.spans.iter_mut() {
            let start = u32::try_from(new_indices.len())
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
            let range = span.range();
            if let (Some(idxs), Some(vals), Some(prs)) = (
                self.indices.get(range.clone()),
                self.values.get(range.clone()),
                self.peers.get(range),
            ) {
                new_indices.extend_from_slice(idxs);
                new_values.extend_from_slice(vals);
                new_peers.extend_from_slice(prs);
            }
            *span = SlotSpan::new(start, span.len, span.len);
        }
        self.indices = new_indices;
        self.values = new_values;
        self.peers = new_peers;
        Ok(())
    }
}

/// Paired row/column swap-remove sparse matrix with fully encapsulated peer pointers.
///
/// Callers must maintain at most one live entry per `(row, col)` coordinate.
#[derive(Clone, Debug)]
pub(super) struct PeerMatrix<R, C> {
    rows: PeerSide<R, C>,
    cols: PeerSide<C, R>,
}

impl<R: Key, C: Key> Default for PeerMatrix<R, C> {
    fn default() -> Self {
        Self {
            rows: PeerSide::default(),
            cols: PeerSide::default(),
        }
    }
}

impl<R: Key, C: Key> PeerMatrix<R, C> {
    /// Resets storage to exact preallocated row and column capacities, reusing allocations.
    pub(super) fn reset_with_counts(
        &mut self,
        row_counts: &[usize],
        col_counts: &[usize],
    ) -> Result<(), Error> {
        self.rows.reset_with_counts(row_counts)?;
        self.cols.reset_with_counts(col_counts)
    }

    /// Resets storage to `row_count x col_count` with zero initial entries.
    #[cfg(test)]
    pub(super) fn reset_empty(&mut self, row_count: usize, col_count: usize) -> Result<(), Error> {
        self.rows.reset_empty(row_count)?;
        self.cols.reset_empty(col_count)
    }

    /// Number of live nonzero entries.
    #[must_use]
    pub(super) const fn nnz(&self) -> usize {
        self.rows.live_nnz
    }

    /// Number of entries currently stored in `row`.
    #[must_use]
    pub(super) fn row_len(&self, row: R) -> usize {
        self.rows.slot_len(row)
    }

    /// Number of entries currently stored in `col`.
    #[must_use]
    pub(super) fn col_len(&self, col: C) -> usize {
        self.cols.slot_len(col)
    }

    /// `(cols, values)` slices currently stored in `row`.
    #[must_use]
    pub(super) fn row_entries(&self, row: R) -> Option<(&[C], &[f64])> {
        self.rows.entries(row)
    }

    /// `(rows, values)` slices currently stored in `col`.
    #[must_use]
    pub(super) fn col_entries(&self, col: C) -> Option<(&[R], &[f64])> {
        self.cols.entries(col)
    }

    /// Returns `(col, value)` at offset `off` inside `row`.
    #[must_use]
    pub(super) fn row_entry(&self, row: R, off: usize) -> Option<(C, f64)> {
        self.rows.entry(row, off)
    }

    /// Inserts `(row, col, val)` into pre-sized row/column spans.
    pub(super) fn insert_within_cap(&mut self, row: R, col: C, val: f64) -> Result<(), Error> {
        let r_off = self.rows.push_within_cap(row, col, val, 0)?;
        let c_off = self.cols.push_within_cap(col, row, val, r_off)?;
        self.rows.set_peer(row, u32_to_usize(r_off), c_off)
    }

    /// Inserts `(row, col, val)`, dynamically growing backing spans when full, and returns the
    /// new entry's offset inside `row`. Rolls back the row append if column growth overflows.
    pub(super) fn insert(&mut self, row: R, col: C, val: f64) -> Result<u32, Error> {
        let r_off = self.rows.push(row, col, val, 0)?;
        let c_off = match self.cols.push(col, row, val, r_off) {
            Ok(off) => off,
            Err(err) => {
                self.rows.rollback_last(row);
                return Err(err);
            }
        };
        self.rows.set_peer(row, u32_to_usize(r_off), c_off)?;
        Ok(r_off)
    }

    /// Updates the numerical value of the entry at offset `off` in `row` and its paired column.
    pub(super) fn set_value_in_row(&mut self, row: R, off: usize, val: f64) -> Result<(), Error> {
        let (col, c_off) = self.rows.set_value(row, off, val)?;
        let _ = self.cols.set_value(col, c_off, val)?;
        Ok(())
    }

    fn remove_side<K: Key, E: Key>(
        primary: &mut PeerSide<K, E>,
        secondary: &mut PeerSide<E, K>,
        slot: K,
        off: usize,
    ) -> Result<(E, f64), Error> {
        let (entry, val, peer_off, moved_p) = primary.swap_remove_at(slot, off)?;
        let off_u = u32::try_from(off)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
        if let Some((me, mp)) = moved_p {
            secondary.set_peer(me, mp, off_u)?;
        }
        let (_, _, _, moved_s) = secondary.swap_remove_at(entry, peer_off)?;
        let p_u = u32::try_from(peer_off)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, peer_off))?;
        if let Some((mk, mp)) = moved_s {
            primary.set_peer(mk, mp, p_u)?;
        }
        Ok((entry, val))
    }

    /// Removes the entry at offset `off` in `row` while keeping a caller's column-to-offset
    /// `lookup` table synchronized with any swapped-in entry. Assumes unique `(row, col)` keys.
    pub(super) fn remove_in_row_sync(
        &mut self,
        row: R,
        off: usize,
        lookup: &mut IndexVec<C, u32>,
    ) -> Result<(C, f64), Error> {
        let last_off = self.row_len(row).saturating_sub(1);
        if off != last_off
            && let Some((moved_col, _)) = self.row_entry(row, last_off)
        {
            let off_u32 = u32::try_from(off)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
            *lookup.get_mut(moved_col).ok_or(Error::DimensionMismatch)? = off_u32;
        }
        let (col, val) = Self::remove_side(&mut self.rows, &mut self.cols, row, off)?;
        *lookup.get_mut(col).ok_or(Error::DimensionMismatch)? = ABSENT;
        Ok((col, val))
    }

    fn pop_side<K: Key, E: Key>(
        primary: &mut PeerSide<K, E>,
        secondary: &mut PeerSide<E, K>,
        slot: K,
    ) -> Result<Option<(E, f64)>, Error> {
        let len = primary.slot_len(slot);
        if len == 0 {
            return Ok(None);
        }
        Self::remove_side(primary, secondary, slot, len.saturating_sub(1)).map(Some)
    }

    /// Pops and removes the last entry stored in `row` and its mirrored column entry in O(1).
    pub(super) fn pop_row_entry(&mut self, row: R) -> Result<Option<(C, f64)>, Error> {
        Self::pop_side(&mut self.rows, &mut self.cols, row)
    }

    /// Pops and removes the last entry stored in `col` and its mirrored row entry in O(1).
    pub(super) fn pop_col_entry(&mut self, col: C) -> Result<Option<(R, f64)>, Error> {
        Self::pop_side(&mut self.cols, &mut self.rows, col)
    }

    /// Compacts row and column arenas when slab fragmentation exceeds threshold.
    pub(super) fn compact_if_fragmented(&mut self) -> Result<(), Error> {
        if self.rows.needs_compaction() {
            self.rows.compact()?;
        }
        if self.cols.needs_compaction() {
            self.cols.compact()?;
        }
        Ok(())
    }

    /// Checks symmetry and cross-pointer integrity of every live entry (tests only).
    #[cfg(test)]
    pub(super) fn verify_invariants(&self) -> Result<(), Error> {
        fn at<T: Copy>(slice: &[T], idx: usize) -> Result<T, Error> {
            slice.get(idx).copied().ok_or(Error::DimensionMismatch)
        }
        if self.rows.live_nnz != self.cols.live_nnz {
            return Err(Error::DimensionMismatch);
        }
        let mut seen = 0_usize;
        for (row, &span) in self.rows.spans.iter() {
            for off in 0..u32_to_usize(span.len) {
                let r_idx = u32_to_usize(span.start).saturating_add(off);
                let col = at(&self.rows.indices, r_idx)?;
                let val = at(&self.rows.values, r_idx)?;
                let c_off = u32_to_usize(at(&self.rows.peers, r_idx)?);
                let c_span = *self.cols.spans.get(col).ok_or(Error::DimensionMismatch)?;
                if c_off >= u32_to_usize(c_span.len) {
                    return Err(Error::DimensionMismatch);
                }
                let c_idx = u32_to_usize(c_span.start).saturating_add(c_off);
                if at(&self.cols.indices, c_idx)? != row
                    || u32_to_usize(at(&self.cols.peers, c_idx)?) != off
                    || at(&self.cols.values, c_idx)?.total_cmp(&val).is_ne()
                {
                    return Err(Error::DimensionMismatch);
                }
                seen = seen.saturating_add(1);
            }
        }
        if seen != self.rows.live_nnz {
            return Err(Error::DimensionMismatch);
        }
        Ok(())
    }
}
