//! Contiguous flat sparse arenas for factor storage, refactor scratch, and row etas.
//!
//! Avoids per-row and per-column heap allocations by packing adjacency indices,
//! numerical values, and cross-peer offsets into contiguous `Vec` buffers addressed
//! through typed [`Span`] and [`SlotSpan`] metadata tables.

use milp_core::index::{IndexVec, Key};

use crate::error::{Error, TableKind};

pub(super) type RemovedEntry<E> = (E, f64, usize, Option<(E, usize)>);
use crate::slot::Position;

/// Contiguous slice range inside a packed flat sparse arena.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Span {
    start: usize,
    len: usize,
}

impl Span {
    /// Creates a span covering `start..start + len`.
    #[inline]
    pub(super) const fn new(start: usize, len: usize) -> Span {
        Span { start, len }
    }

    /// Returns the starting offset in the arena.
    #[inline]
    pub(super) const fn start(self) -> usize {
        self.start
    }

    /// Returns the exclusive ending offset (`start + len`).
    #[inline]
    pub(super) const fn end(self) -> usize {
        self.start.saturating_add(self.len)
    }
}

/// Contiguous slice range with slack capacity for dynamic slot updates.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct SlotSpan {
    start: usize,
    len: usize,
    cap: usize,
}

impl SlotSpan {
    /// Creates a slot span covering live entries `start..start + len` within capacity `cap`.
    #[inline]
    pub(super) const fn new(start: usize, len: usize, cap: usize) -> SlotSpan {
        SlotSpan { start, len, cap }
    }

    /// Returns the exclusive ending offset of the reserved slab (`start + cap`).
    #[inline]
    const fn cap_end(self) -> usize {
        self.start.saturating_add(self.cap)
    }

    /// Returns the exclusive ending offset of the live entries (`start + len`).
    #[inline]
    const fn end(self) -> usize {
        self.start.saturating_add(self.len)
    }
}

/// Packed immutable sparse adjacency arena keyed by [`Position`].
#[derive(Clone, Debug)]
pub(super) struct SparseSlots {
    indices: Vec<Position>,
    values: Vec<f64>,
    spans: IndexVec<Position, Span>,
}

impl SparseSlots {
    /// Allocates a packed arena whose slot capacities match `counts` exactly.
    pub(super) fn with_counts(counts: &[usize]) -> Result<SparseSlots, Error> {
        let dim = counts.len();
        let mut total = 0_usize;
        let mut spans = IndexVec::with_capacity(dim);
        for &count in counts {
            spans
                .push(Span::new(total, 0))
                .map_err(|_| Error::CapacityExceeded {
                    kind: TableKind::FactorDim,
                    count: dim,
                    max: u32::MAX,
                })?;
            total = total.checked_add(count).ok_or(Error::CapacityExceeded {
                kind: TableKind::Nonzeros,
                count: usize::MAX,
                max: u32::MAX,
            })?;
        }
        let indices = vec![Position::new(0); total];
        let values = vec![0.0_f64; total];
        Ok(SparseSlots {
            indices,
            values,
            spans,
        })
    }

    /// Builds a packed arena sequentially with exact slot spans from `values_len` entries.
    pub(super) fn from_parts(
        indices: Vec<Position>,
        values: Vec<f64>,
        spans: IndexVec<Position, Span>,
    ) -> Result<SparseSlots, Error> {
        if indices.len() != values.len() {
            return Err(Error::DimensionMismatch);
        }
        Ok(SparseSlots {
            indices,
            values,
            spans,
        })
    }

    /// Appends `(idx, val)` into the pre-allocated span for `slot`.
    #[inline]
    pub(super) fn push_within_cap(
        &mut self,
        slot: Position,
        idx: Position,
        val: f64,
    ) -> Result<(), Error> {
        let span = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        let dst = span.end();
        *self.indices.get_mut(dst).ok_or(Error::DimensionMismatch)? = idx;
        *self.values.get_mut(dst).ok_or(Error::DimensionMismatch)? = val;
        span.len = span.len.saturating_add(1);
        Ok(())
    }

    /// Returns total nonzero entries stored in this packed arena.
    #[inline]
    pub(super) const fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `(indices, values)` for `slot`.
    #[inline]
    pub(super) fn slot(&self, slot: Position) -> Option<(&[Position], &[f64])> {
        let span = self.spans.get(slot).copied()?;
        let range = span.start()..span.end();
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    /// Returns the index slice for `slot`.
    #[inline]
    pub(super) fn slot_indices(&self, slot: Position) -> Option<&[Position]> {
        let span = self.spans.get(slot).copied()?;
        self.indices.get(span.start()..span.end())
    }

    /// Iterates over `(slot, indices, values)` across all slots in order.
    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = (Position, &[Position], &[f64])> + '_ {
        self.spans.iter().filter_map(|(slot, span)| {
            let range = span.start()..span.end();
            Some((
                slot,
                self.indices.get(range.clone())?,
                self.values.get(range)?,
            ))
        })
    }
}

/// Reusable sequentially appended flat scratch arena for raw LU elimination output.
#[derive(Clone, Debug)]
pub(super) struct FlatLines<E: Key> {
    indices: Vec<E>,
    values: Vec<f64>,
    spans: IndexVec<Position, Span>,
    active_start: usize,
}

impl<E: Key> Default for FlatLines<E> {
    fn default() -> FlatLines<E> {
        FlatLines {
            indices: Vec::new(),
            values: Vec::new(),
            spans: IndexVec::new(),
            active_start: 0,
        }
    }
}

impl<E: Key> FlatLines<E> {
    /// Clears entries while retaining backing capacities and reserving `dim` slot headers.
    pub(super) fn reset(&mut self, dim: usize) {
        self.indices.clear();
        self.values.clear();
        self.spans.clear();
        self.spans.fill(dim, Span::default());
        self.active_start = 0;
    }

    /// Starts recording entries for `slot` at the current tail.
    #[inline]
    pub(super) fn begin_slot(&mut self, slot: Position) -> Result<(), Error> {
        let _ = self.spans.get(slot).ok_or(Error::DimensionMismatch)?;
        self.active_start = self.indices.len();
        Ok(())
    }

    /// Appends one entry to the currently open slot.
    #[inline]
    pub(super) fn push_entry(&mut self, idx: E, val: f64) {
        self.indices.push(idx);
        self.values.push(val);
    }

    /// Finalizes the span for the currently open `slot`.
    #[inline]
    pub(super) fn finish_slot(&mut self, slot: Position) -> Result<(), Error> {
        let len = self.indices.len().saturating_sub(self.active_start);
        *self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)? =
            Span::new(self.active_start, len);
        Ok(())
    }

    /// Returns total entries stored across all slots.
    #[inline]
    pub(super) const fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `(indices, values)` for `slot`.
    #[inline]
    pub(super) fn slot(&self, slot: Position) -> Option<(&[E], &[f64])> {
        let span = self.spans.get(slot).copied()?;
        let range = span.start()..span.end();
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    /// Returns all span descriptors.
    #[inline]
    pub(super) const fn spans(&self) -> &IndexVec<Position, Span> {
        &self.spans
    }

    /// Returns the flat index slice.
    #[inline]
    pub(super) fn indices(&self) -> &[E] {
        &self.indices
    }

    /// Returns the flat value slice.
    #[inline]
    pub(super) fn values(&self) -> &[f64] {
        &self.values
    }
}

/// Dynamic flat sparse arena carrying cross-peer offsets for O(1) linked removal.
#[derive(Clone, Debug)]
pub(super) struct PeerSlots<S: Key, E: Key> {
    indices: Vec<E>,
    values: Vec<f64>,
    peers: Vec<usize>,
    spans: IndexVec<S, SlotSpan>,
    live_nnz: usize,
}

impl<S: Key, E: Key> Default for PeerSlots<S, E> {
    fn default() -> PeerSlots<S, E> {
        PeerSlots {
            indices: Vec::new(),
            values: Vec::new(),
            peers: Vec::new(),
            spans: IndexVec::new(),
            live_nnz: 0,
        }
    }
}

impl<S: Key, E: Key> PeerSlots<S, E> {
    /// Allocates a packed peer arena whose slot capacities match `counts` exactly.
    pub(super) fn with_counts(counts: &[usize]) -> Result<PeerSlots<S, E>, Error> {
        let mut slots = PeerSlots::default();
        slots.reset_with_counts(counts)?;
        Ok(slots)
    }

    /// Reuses existing allocations and partitions contiguous slabs matching `counts`.
    pub(super) fn reset_with_counts(&mut self, counts: &[usize]) -> Result<(), Error> {
        let dim = counts.len();
        let mut total = 0_usize;
        self.spans.clear();
        self.spans.reserve(dim);
        for &count in counts {
            self.spans
                .push(SlotSpan::new(total, 0, count))
                .map_err(|_| Error::CapacityExceeded {
                    kind: TableKind::FactorDim,
                    count: dim,
                    max: u32::MAX,
                })?;
            total = total.checked_add(count).ok_or(Error::CapacityExceeded {
                kind: TableKind::Nonzeros,
                count: usize::MAX,
                max: u32::MAX,
            })?;
        }
        self.indices.clear();
        self.values.clear();
        self.peers.clear();
        self.indices.resize(total, E::from_index(0));
        self.values.resize(total, 0.0);
        self.peers.resize(total, 0);
        self.live_nnz = 0;
        Ok(())
    }

    /// Returns the number of live nonzero entries across all slots.
    #[inline]
    pub(super) const fn nnz(&self) -> usize {
        self.live_nnz
    }

    /// Returns the number of live entries in `slot`.
    #[inline]
    pub(super) fn slot_len(&self, slot: S) -> usize {
        self.spans.get(slot).map_or(0, |span| span.len)
    }

    /// Returns `(indices, values)` for `slot`.
    #[inline]
    pub(super) fn slot(&self, slot: S) -> Option<(&[E], &[f64])> {
        let span = self.spans.get(slot).copied()?;
        let range = span.start..span.end();
        Some((self.indices.get(range.clone())?, self.values.get(range)?))
    }

    /// Returns `(index, value, peer)` at relative offset `off` inside `slot`.
    #[inline]
    pub(super) fn entry(&self, slot: S, off: usize) -> Result<(E, f64, usize), Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if off >= span.len {
            return Err(Error::DimensionMismatch);
        }
        let abs = span.start.saturating_add(off);
        let idx = self
            .indices
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let val = self
            .values
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let peer = self
            .peers
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        Ok((idx, val, peer))
    }

    /// Updates the stored value at relative offset `off` inside `slot`.
    #[inline]
    pub(super) fn set_value(&mut self, slot: S, off: usize, val: f64) -> Result<(), Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if off >= span.len {
            return Err(Error::DimensionMismatch);
        }
        let abs = span.start.saturating_add(off);
        *self.values.get_mut(abs).ok_or(Error::DimensionMismatch)? = val;
        Ok(())
    }

    /// Updates the cross-peer offset stored at relative offset `off` inside `slot`.
    #[inline]
    pub(super) fn set_peer(&mut self, slot: S, off: usize, peer: usize) -> Result<(), Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if off >= span.len {
            return Err(Error::DimensionMismatch);
        }
        let abs = span.start.saturating_add(off);
        *self.peers.get_mut(abs).ok_or(Error::DimensionMismatch)? = peer;
        Ok(())
    }

    /// Appends `(idx, val, peer)` into a pre-allocated slot span, returning its offset.
    #[inline]
    pub(super) fn push_within_cap(
        &mut self,
        slot: S,
        idx: E,
        val: f64,
        peer: usize,
    ) -> Result<usize, Error> {
        let span = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        if span.len >= span.cap {
            return Err(Error::DimensionMismatch);
        }
        let off = span.len;
        let abs = span.end();
        *self.indices.get_mut(abs).ok_or(Error::DimensionMismatch)? = idx;
        *self.values.get_mut(abs).ok_or(Error::DimensionMismatch)? = val;
        *self.peers.get_mut(abs).ok_or(Error::DimensionMismatch)? = peer;
        span.len = span.len.saturating_add(1);
        self.live_nnz = self.live_nnz.saturating_add(1);
        Ok(off)
    }

    /// Appends `(idx, val, peer)` to `slot`, relocating to the tail if slab capacity is full.
    pub(super) fn push(&mut self, slot: S, idx: E, val: f64, peer: usize) -> Result<usize, Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if span.len < span.cap {
            return self.push_within_cap(slot, idx, val, peer);
        }
        if span.cap_end() == self.indices.len() {
            self.indices.push(idx);
            self.values.push(val);
            self.peers.push(peer);
            let span_mut = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
            span_mut.len = span_mut.len.saturating_add(1);
            span_mut.cap = span_mut.cap.saturating_add(1);
            self.live_nnz = self.live_nnz.saturating_add(1);
            return Ok(span.len);
        }
        let new_start = self.indices.len();
        let next_len = span.len.saturating_add(1);
        let new_cap = span.cap.saturating_mul(2).max(4).max(next_len);
        let old_range = span.start..span.end();
        self.indices.reserve(new_cap);
        self.values.reserve(new_cap);
        self.peers.reserve(new_cap);
        self.indices.extend_from_within(old_range.clone());
        self.values.extend_from_within(old_range.clone());
        self.peers.extend_from_within(old_range);
        self.indices.push(idx);
        self.values.push(val);
        self.peers.push(peer);
        let target_len = new_start.saturating_add(new_cap);
        if self.indices.len() < target_len {
            self.indices.resize(target_len, E::from_index(0));
            self.values.resize(target_len, 0.0);
            self.peers.resize(target_len, 0);
        }
        let span_mut = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        span_mut.start = new_start;
        span_mut.len = next_len;
        span_mut.cap = new_cap;
        self.live_nnz = self.live_nnz.saturating_add(1);
        Ok(span.len)
    }

    /// Removes and returns the last entry in `slot` in O(1), keeping slab capacity.
    #[inline]
    pub(super) fn pop_last(&mut self, slot: S) -> Result<Option<(E, f64, usize)>, Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if span.len == 0 {
            return Ok(None);
        }
        let new_len = span.len.saturating_sub(1);
        let abs = span.start.saturating_add(new_len);
        let idx = self
            .indices
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let val = self
            .values
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let peer = self
            .peers
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let span_mut = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        span_mut.len = new_len;
        self.live_nnz = self.live_nnz.saturating_sub(1);
        Ok(Some((idx, val, peer)))
    }

    /// Swap-removes relative offset `off` from `slot` in O(1).
    ///
    /// Returns `(removed_idx, removed_val, removed_peer, moved_peer_fixup)`, where
    /// `moved_peer_fixup` is `Some((moved_idx, moved_peer))` when the tail entry moved to `off`.
    #[inline]
    pub(super) fn swap_remove_at(&mut self, slot: S, off: usize) -> Result<RemovedEntry<E>, Error> {
        let span = self
            .spans
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if off >= span.len {
            return Err(Error::DimensionMismatch);
        }
        let last_off = span.len.saturating_sub(1);
        let abs = span.start.saturating_add(off);
        let removed_idx = self
            .indices
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let removed_val = self
            .values
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let removed_peer = self
            .peers
            .get(abs)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let moved = if off == last_off {
            None
        } else {
            let last_abs = span.start.saturating_add(last_off);
            let m_idx = self
                .indices
                .get(last_abs)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let m_val = self
                .values
                .get(last_abs)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let m_peer = self
                .peers
                .get(last_abs)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *self.indices.get_mut(abs).ok_or(Error::DimensionMismatch)? = m_idx;
            *self.values.get_mut(abs).ok_or(Error::DimensionMismatch)? = m_val;
            *self.peers.get_mut(abs).ok_or(Error::DimensionMismatch)? = m_peer;
            Some((m_idx, m_peer))
        };
        let span_mut = self.spans.get_mut(slot).ok_or(Error::DimensionMismatch)?;
        span_mut.len = last_off;
        self.live_nnz = self.live_nnz.saturating_sub(1);
        Ok((removed_idx, removed_val, removed_peer, moved))
    }

    /// Compacts dead slab regions when backing storage exceeds `2 * live_nnz + 64`.
    ///
    /// Relative offsets within every slot stay unchanged, so cross-peer offsets remain valid.
    pub(super) fn compact_if_fragmented(&mut self) -> Result<(), Error> {
        let threshold = self.live_nnz.saturating_mul(2).saturating_add(64);
        if self.indices.len() <= threshold {
            return Ok(());
        }
        let mut new_indices = Vec::with_capacity(self.live_nnz);
        let mut new_values = Vec::with_capacity(self.live_nnz);
        let mut new_peers = Vec::with_capacity(self.live_nnz);
        for (_, span) in self.spans.iter_mut() {
            let start = new_indices.len();
            let range = span.start..span.end();
            new_indices.extend_from_slice(
                self.indices
                    .get(range.clone())
                    .ok_or(Error::DimensionMismatch)?,
            );
            new_values.extend_from_slice(
                self.values
                    .get(range.clone())
                    .ok_or(Error::DimensionMismatch)?,
            );
            new_peers.extend_from_slice(self.peers.get(range).ok_or(Error::DimensionMismatch)?);
            span.start = start;
            span.cap = span.len;
        }
        self.indices = new_indices;
        self.values = new_values;
        self.peers = new_peers;
        Ok(())
    }
}

/// Read-only view of one elementary row matrix `E = I - e_target * m^T` inside [`EtaArena`].
#[derive(Clone, Copy, Debug)]
pub(super) struct RowEta<'a> {
    target: Position,
    src_mask: u64,
    indices: &'a [Position],
    values: &'a [f64],
}

impl<'a> RowEta<'a> {
    /// Returns the pivot slot row modified by this elementary matrix.
    #[inline]
    #[must_use]
    pub(super) const fn target(&self) -> Position {
        self.target
    }

    /// Returns the 64-bit modulo support mask over source slots for O(1) FTRAN skipping.
    #[inline]
    #[must_use]
    pub(super) const fn src_mask(&self) -> u64 {
        self.src_mask
    }

    /// Returns the contiguous source slot slice.
    #[inline]
    #[must_use]
    pub(super) const fn indices(&self) -> &'a [Position] {
        self.indices
    }

    /// Returns the contiguous multiplier value slice.
    #[inline]
    #[must_use]
    pub(super) const fn values(&self) -> &'a [f64] {
        self.values
    }

    /// Returns `true` when this eta has no off-diagonal multipliers.
    #[cfg(test)]
    #[inline]
    #[must_use]
    pub(super) const fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Applies `E * w` in place (`w[target] -= sum mult * w[j]`).
    pub(super) fn apply_forward(&self, work: &mut IndexVec<Position, f64>) {
        let mut delta = 0.0_f64;
        for (&source, &mult) in self.indices.iter().zip(self.values) {
            if let Some(&val) = work.get(source)
                && val != 0.0
            {
                delta += mult * val;
            }
        }
        if delta != 0.0
            && let Some(target_slot) = work.get_mut(self.target)
        {
            *target_slot -= delta;
        }
    }

    /// Applies `E^T * w` in place (`w[j] -= mult * w[target]`).
    pub(super) fn apply_transpose(&self, work: &mut IndexVec<Position, f64>) {
        let Some(&target_val) = work.get(self.target) else {
            return;
        };
        if target_val == 0.0 {
            return;
        }
        for (&source, &mult) in self.indices.iter().zip(self.values) {
            if let Some(slot_val) = work.get_mut(source) {
                *slot_val -= mult * target_val;
            }
        }
    }
}

/// Contiguous arena storing all Forrest-Tomlin row-eta updates since refactorization.
#[derive(Clone, Debug, Default)]
pub(super) struct EtaArena {
    targets: Vec<Position>,
    spans: Vec<Span>,
    src_masks: Vec<u64>,
    indices: Vec<Position>,
    values: Vec<f64>,
}

impl EtaArena {
    /// Computes the 64-bit modulo signature bit for `pos`.
    #[inline]
    pub(super) const fn slot_bit(pos: Position) -> u64 {
        1_u64 << (pos.get() & 63)
    }

    /// Checks that `next_count` fits in the `u32` eta limit.
    pub(super) fn check_capacity(next_count: usize) -> Result<u32, Error> {
        u32::try_from(next_count).map_err(|_| Error::CapacityExceeded {
            kind: TableKind::FactorEtas,
            count: next_count,
            max: u32::MAX,
        })
    }

    /// Appends one elementary row eta from `entries` with zero per-eta heap allocations.
    pub(super) fn push_slice(
        &mut self,
        target: Position,
        entries: &[(Position, f64)],
    ) -> Result<(), Error> {
        let next = self.targets.len().saturating_add(1);
        let _ = Self::check_capacity(next)?;
        let start = self.indices.len();
        let mut mask = 0_u64;
        self.indices.reserve(entries.len());
        self.values.reserve(entries.len());
        for &(source, mult) in entries {
            mask |= Self::slot_bit(source);
            self.indices.push(source);
            self.values.push(mult);
        }
        self.targets.push(target);
        self.spans.push(Span::new(start, entries.len()));
        self.src_masks.push(mask);
        Ok(())
    }

    /// Returns the number of stored row etas.
    #[inline]
    pub(super) const fn len(&self) -> usize {
        self.targets.len()
    }

    /// Returns total off-diagonal nonzero entries across all stored etas.
    #[inline]
    pub(super) const fn nnz(&self) -> usize {
        self.indices.len()
    }

    /// Iterates forward over stored row etas (supports `.rev()` for BTRAN).
    pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = RowEta<'_>> + '_ {
        self.targets
            .iter()
            .zip(&self.spans)
            .zip(&self.src_masks)
            .filter_map(|((&target, &span), &src_mask)| {
                let range = span.start()..span.end();
                Some(RowEta {
                    target,
                    src_mask,
                    indices: self.indices.get(range.clone())?,
                    values: self.values.get(range)?,
                })
            })
    }
}
