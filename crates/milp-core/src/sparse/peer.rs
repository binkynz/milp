//! Generic paired row/column swap-remove sparse matrix with flat-arena storage.
//!
//! All cross-peer offsets are stored as 4-byte [`PackedOpt<SlotOffset>`] entries and maintained
//! strictly inside [`PeerMatrix`]; no raw sentinel values or internal peer indices escape this
//! module.

use std::ops::Range;

use super::Error;
use crate::define_index_id;
use crate::index::{CapacityError, IndexVec, Key, PackedOpt, TableKind};
use crate::util::u32_to_usize;

define_index_id! {
    /// Zero-based offset within a row or column span of a [`PeerMatrix`].
    pub struct SlotOffset;
}

type RemovedSlot<E, V> = (E, V, usize, Option<(E, usize)>);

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

    fn range(self) -> Range<usize> {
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
struct PeerSide<K, E, V> {
    indices: Vec<E>,
    values: Vec<V>,
    peers: Vec<PackedOpt<SlotOffset>>,
    spans: IndexVec<K, SlotSpan>,
    live_nnz: usize,
}

impl<K: Key, E: Key, V: Copy + Default> Default for PeerSide<K, E, V> {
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

impl<K: Key, E: Key, V: Copy + Default> PeerSide<K, E, V> {
    fn slot_oob(&self, slot: K) -> Error {
        match Error::checked_u32(TableKind::Lines, self.spans.len()) {
            Ok(limit) => Error::IndexOutOfRange {
                index: slot.get(),
                limit,
            },
            Err(cap) => cap,
        }
    }

    fn off_oob(off: usize, len: u32) -> Error {
        match Error::checked_u32(TableKind::Nonzeros, off) {
            Ok(index) => Error::IndexOutOfRange { index, limit: len },
            Err(cap) => cap,
        }
    }

    fn reset_with_counts(&mut self, counts: &[usize]) -> Result<(), Error> {
        let mut total = 0_u32;
        self.spans.clear();
        self.spans.reserve(counts.len());
        for &count in counts {
            let cap = Error::checked_u32(TableKind::Nonzeros, count)?;
            let _ = self.spans.push(SlotSpan::new(total, 0, cap))?;
            total = total
                .checked_add(cap)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        }
        let len = u32_to_usize(total);
        self.indices.clear();
        self.values.clear();
        self.peers.clear();
        self.extend_empty(len);
        self.live_nnz = 0;
        Ok(())
    }

    fn slot_len(&self, slot: K) -> usize {
        self.spans.get(slot).map_or(0, |sp| u32_to_usize(sp.len))
    }

    fn entries(&self, slot: K) -> Option<(&[E], &[V])> {
        let range = self.spans.get(slot)?.range();
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    fn entry(&self, slot: K, off: usize) -> Option<(E, V)> {
        let span = *self.spans.get(slot)?;
        if off >= u32_to_usize(span.len) {
            return None;
        }
        let idx = u32_to_usize(span.start).checked_add(off)?;
        Some((*self.indices.get(idx)?, *self.values.get(idx)?))
    }

    fn slot_idx(&self, slot: K, off: usize) -> Result<usize, Error> {
        let span = *self.spans.get(slot).ok_or_else(|| self.slot_oob(slot))?;
        if off >= u32_to_usize(span.len) {
            return Err(Self::off_oob(off, span.len));
        }
        u32_to_usize(span.start)
            .checked_add(off)
            .ok_or_else(|| Self::off_oob(off, span.len))
    }

    fn set_value(&mut self, slot: K, off: usize, val: V) -> Result<(E, usize), Error> {
        let idx = self.slot_idx(slot, off)?;
        *self
            .values
            .get_mut(idx)
            .ok_or_else(|| Self::off_oob(off, 0))? = val;
        let entry = *self.indices.get(idx).ok_or_else(|| Self::off_oob(off, 0))?;
        let peer = self
            .peers
            .get(idx)
            .and_then(PackedOpt::get)
            .ok_or_else(|| Self::off_oob(off, 0))?;
        Ok((entry, peer.index()))
    }

    fn set_peer(&mut self, slot: K, off: usize, peer_off: SlotOffset) -> Result<(), Error> {
        let packed = PackedOpt::some(peer_off)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, peer_off.index()))?;
        let idx = self.slot_idx(slot, off)?;
        *self
            .peers
            .get_mut(idx)
            .ok_or_else(|| Self::off_oob(off, 0))? = packed;
        Ok(())
    }

    fn push_within_cap(
        &mut self,
        slot: K,
        entry: E,
        val: V,
        peer_off: PackedOpt<SlotOffset>,
    ) -> Result<SlotOffset, Error> {
        let slot_oob = self.slot_oob(slot);
        let span = self.spans.get_mut(slot).ok_or(slot_oob)?;
        if span.len >= span.cap {
            return Err(Self::off_oob(u32_to_usize(span.len), span.cap));
        }
        let off = span.len;
        let dst = span.end();
        let cap = span.cap;
        let off_slot = SlotOffset::new(off);
        let _ = PackedOpt::some(off_slot)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, u32_to_usize(off)))?;
        *self
            .indices
            .get_mut(dst)
            .ok_or_else(|| Self::off_oob(dst, cap))? = entry;
        *self
            .values
            .get_mut(dst)
            .ok_or_else(|| Self::off_oob(dst, cap))? = val;
        *self
            .peers
            .get_mut(dst)
            .ok_or_else(|| Self::off_oob(dst, cap))? = peer_off;
        span.len = span.len.saturating_add(1);
        self.live_nnz = self.live_nnz.saturating_add(1);
        Ok(off_slot)
    }

    fn extend_empty(&mut self, extra: usize) {
        let new_len = self.indices.len().saturating_add(extra);
        self.indices.resize(new_len, E::from_index(0));
        self.values.resize(new_len, V::default());
        self.peers.resize(new_len, PackedOpt::NONE);
    }

    fn rollback_last(&mut self, slot: K) {
        if let Some(span) = self.spans.get_mut(slot)
            && span.len > 0
        {
            span.len = span.len.saturating_sub(1);
            self.live_nnz = self.live_nnz.saturating_sub(1);
        }
    }

    fn push(
        &mut self,
        slot: K,
        entry: E,
        val: V,
        peer_off: PackedOpt<SlotOffset>,
    ) -> Result<SlotOffset, Error> {
        let span = *self.spans.get(slot).ok_or_else(|| self.slot_oob(slot))?;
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
            let _ = Error::checked_u32(
                TableKind::Nonzeros,
                self.indices.len().saturating_add(extra),
            )?;
            self.extend_empty(extra);
            let slot_oob = self.slot_oob(slot);
            self.spans.get_mut(slot).ok_or(slot_oob)?.cap = new_cap;
        } else {
            let new_start = Error::checked_u32(TableKind::Nonzeros, self.indices.len())?;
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
            self.extend_empty(pad);
            let slot_oob = self.slot_oob(slot);
            *self.spans.get_mut(slot).ok_or(slot_oob)? =
                SlotSpan::new(new_start, span.len, new_cap);
        }
        self.push_within_cap(slot, entry, val, peer_off)
    }

    fn swap_remove_at(&mut self, slot: K, off: usize) -> Result<RemovedSlot<E, V>, Error> {
        let slot_oob = self.slot_oob(slot);
        let span = self.spans.get_mut(slot).ok_or(slot_oob)?;
        let len = u32_to_usize(span.len);
        if off >= len {
            return Err(Self::off_oob(off, span.len));
        }
        let span_len = span.len;
        let start = u32_to_usize(span.start);
        let target = start
            .checked_add(off)
            .ok_or_else(|| Self::off_oob(off, span_len))?;
        let last = start
            .checked_add(len.saturating_sub(1))
            .ok_or_else(|| Self::off_oob(off, span_len))?;

        let removed_entry = *self
            .indices
            .get(target)
            .ok_or_else(|| Self::off_oob(off, span_len))?;
        let removed_val = *self
            .values
            .get(target)
            .ok_or_else(|| Self::off_oob(off, span_len))?;
        let removed_peer = self
            .peers
            .get(target)
            .and_then(PackedOpt::get)
            .ok_or_else(|| Self::off_oob(off, span_len))?
            .index();

        let moved = if target == last {
            None
        } else {
            let me = *self
                .indices
                .get(last)
                .ok_or_else(|| Self::off_oob(last, span_len))?;
            let mv = *self
                .values
                .get(last)
                .ok_or_else(|| Self::off_oob(last, span_len))?;
            let mp = *self
                .peers
                .get(last)
                .ok_or_else(|| Self::off_oob(last, span_len))?;
            let mp_slot = mp.get().ok_or_else(|| Self::off_oob(last, span_len))?;
            *self
                .indices
                .get_mut(target)
                .ok_or_else(|| Self::off_oob(off, span_len))? = me;
            *self
                .values
                .get_mut(target)
                .ok_or_else(|| Self::off_oob(off, span_len))? = mv;
            *self
                .peers
                .get_mut(target)
                .ok_or_else(|| Self::off_oob(off, span_len))? = mp;
            Some((me, mp_slot.index()))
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
            let start = Error::checked_u32(TableKind::Nonzeros, new_indices.len())?;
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

/// Generic paired row/column swap-remove sparse matrix with flat-arena storage and fully
/// encapsulated cross-peer pointers.
///
/// Callers must maintain at most one live entry per `(row, col)` coordinate.
#[derive(Clone, Debug)]
pub struct PeerMatrix<R, C, V> {
    rows: PeerSide<R, C, V>,
    cols: PeerSide<C, R, V>,
}

impl<R: Key, C: Key, V: Copy + Default> Default for PeerMatrix<R, C, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: Key, C: Key, V: Copy + Default> PeerMatrix<R, C, V> {
    /// Creates an empty matrix with zero rows, columns, and entries.
    #[must_use]
    pub fn new() -> Self {
        Self {
            rows: PeerSide::default(),
            cols: PeerSide::default(),
        }
    }

    /// Resets storage to exact preallocated row and column capacities, reusing allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if any count or total span length overflows `u32`.
    pub fn reset_with_counts(
        &mut self,
        row_counts: &[usize],
        col_counts: &[usize],
    ) -> Result<(), Error> {
        self.rows.reset_with_counts(row_counts)?;
        self.cols.reset_with_counts(col_counts)
    }

    /// Number of live nonzero entries.
    #[must_use]
    pub const fn nnz(&self) -> usize {
        self.rows.live_nnz
    }

    /// Returns `true` when zero live entries are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rows.live_nnz == 0
    }

    /// Number of entries currently stored in `row`.
    #[must_use]
    pub fn row_len(&self, row: R) -> usize {
        self.rows.slot_len(row)
    }

    /// Number of entries currently stored in `col`.
    #[must_use]
    pub fn col_len(&self, col: C) -> usize {
        self.cols.slot_len(col)
    }

    /// `(cols, values)` slices currently stored in `row`.
    #[must_use]
    pub fn row_entries(&self, row: R) -> Option<(&[C], &[V])> {
        self.rows.entries(row)
    }

    /// `(rows, values)` slices currently stored in `col`.
    #[must_use]
    pub fn col_entries(&self, col: C) -> Option<(&[R], &[V])> {
        self.cols.entries(col)
    }

    /// Returns `(col, value)` at offset `off` inside `row`.
    #[must_use]
    pub fn row_entry(&self, row: R, off: usize) -> Option<(C, V)> {
        self.rows.entry(row, off)
    }

    /// Returns `(row, value)` at offset `off` inside `col`.
    #[must_use]
    pub fn col_entry(&self, col: C, off: usize) -> Option<(R, V)> {
        self.cols.entry(col, off)
    }

    /// Inserts `(row, col, val)` into pre-sized row/column spans.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `row`/`col` is invalid or its span is full, or
    /// [`Error::Capacity`] if an offset would reach `u32::MAX`.
    pub fn insert_within_cap(&mut self, row: R, col: C, val: V) -> Result<(), Error> {
        let r_off = self.rows.push_within_cap(row, col, val, PackedOpt::NONE)?;
        let r_packed = PackedOpt::some(r_off)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, r_off.index()))?;
        let c_off = match self.cols.push_within_cap(col, row, val, r_packed) {
            Ok(off) => off,
            Err(err) => {
                self.rows.rollback_last(row);
                return Err(err);
            }
        };
        self.rows.set_peer(row, r_off.index(), c_off)
    }

    /// Inserts `(row, col, val)`, dynamically growing backing spans when full, and returns the
    /// new entry's offset inside `row`. Rolls back the row append if column growth fails.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `row`/`col` is out of range, or [`Error::Capacity`]
    /// if arena offsets overflow `u32`.
    pub fn insert(&mut self, row: R, col: C, val: V) -> Result<SlotOffset, Error> {
        let r_off = self.rows.push(row, col, val, PackedOpt::NONE)?;
        let r_packed = PackedOpt::some(r_off)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, r_off.index()))?;
        let c_off = match self.cols.push(col, row, val, r_packed) {
            Ok(off) => off,
            Err(err) => {
                self.rows.rollback_last(row);
                return Err(err);
            }
        };
        self.rows.set_peer(row, r_off.index(), c_off)?;
        Ok(r_off)
    }

    /// Updates the value of the entry at offset `off` in `row` and its paired column.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `row` or `off` is out of range.
    pub fn set_value_in_row(&mut self, row: R, off: usize, val: V) -> Result<(), Error> {
        let (col, c_off) = self.rows.set_value(row, off, val)?;
        let _ = self.cols.set_value(col, c_off, val)?;
        Ok(())
    }

    fn remove_side<K: Key, E: Key>(
        primary: &mut PeerSide<K, E, V>,
        secondary: &mut PeerSide<E, K, V>,
        slot: K,
        off: usize,
    ) -> Result<(E, V), Error> {
        let (entry, val, peer_off, moved_p) = primary.swap_remove_at(slot, off)?;
        let off_slot = SlotOffset::new(Error::checked_u32(TableKind::Nonzeros, off)?);
        if let Some((me, mp)) = moved_p {
            secondary.set_peer(me, mp, off_slot)?;
        }
        let (_, _, _, moved_s) = secondary.swap_remove_at(entry, peer_off)?;
        let p_slot = SlotOffset::new(Error::checked_u32(TableKind::Nonzeros, peer_off)?);
        if let Some((mk, mp)) = moved_s {
            primary.set_peer(mk, mp, p_slot)?;
        }
        Ok((entry, val))
    }

    /// Removes the entry at offset `off` in `row` while keeping a caller's column-to-offset
    /// `lookup` table synchronized with any swapped-in entry. Assumes unique `(row, col)` keys.
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] if `row`, `off`, or `lookup` entries are out of range,
    /// or [`Error::Capacity`] if an offset overflows `u32`.
    pub fn remove_in_row_sync<O: Key>(
        &mut self,
        row: R,
        off: usize,
        lookup: &mut IndexVec<C, PackedOpt<O>>,
    ) -> Result<(C, V), Error> {
        let last_off = self.row_len(row).saturating_sub(1);
        if off != last_off
            && let Some((moved_col, _)) = self.row_entry(row, last_off)
        {
            let off_u32 = Error::checked_u32(TableKind::Nonzeros, off)?;
            let packed = PackedOpt::some(O::from_index(off_u32))
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
            let limit = Error::checked_u32(TableKind::IndexTable, lookup.len())?;
            *lookup.get_mut(moved_col).ok_or(Error::IndexOutOfRange {
                index: moved_col.get(),
                limit,
            })? = packed;
        }
        let (col, val) = Self::remove_side(&mut self.rows, &mut self.cols, row, off)?;
        let limit = Error::checked_u32(TableKind::IndexTable, lookup.len())?;
        *lookup.get_mut(col).ok_or(Error::IndexOutOfRange {
            index: col.get(),
            limit,
        })? = PackedOpt::NONE;
        Ok((col, val))
    }

    fn pop_side<K: Key, E: Key>(
        primary: &mut PeerSide<K, E, V>,
        secondary: &mut PeerSide<E, K, V>,
        slot: K,
    ) -> Result<Option<(E, V)>, Error> {
        let len = primary.slot_len(slot);
        if len == 0 {
            return Ok(None);
        }
        Self::remove_side(primary, secondary, slot, len.saturating_sub(1)).map(Some)
    }

    /// Pops and removes the last entry stored in `row` and its mirrored column entry in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] or [`Error::Capacity`] if internal spans are corrupted.
    pub fn pop_row_entry(&mut self, row: R) -> Result<Option<(C, V)>, Error> {
        Self::pop_side(&mut self.rows, &mut self.cols, row)
    }

    /// Pops and removes the last entry stored in `col` and its mirrored row entry in O(1).
    ///
    /// # Errors
    ///
    /// Returns [`Error::IndexOutOfRange`] or [`Error::Capacity`] if internal spans are corrupted.
    pub fn pop_col_entry(&mut self, col: C) -> Result<Option<(R, V)>, Error> {
        Self::pop_side(&mut self.cols, &mut self.rows, col)
    }

    /// Compacts row and column arenas when slab fragmentation exceeds threshold.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Capacity`] if compacted offsets overflow `u32`.
    pub fn compact_if_fragmented(&mut self) -> Result<(), Error> {
        if self.rows.needs_compaction() {
            self.rows.compact()?;
        }
        if self.cols.needs_compaction() {
            self.cols.compact()?;
        }
        Ok(())
    }
}
