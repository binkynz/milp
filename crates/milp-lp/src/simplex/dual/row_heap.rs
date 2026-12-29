//! Indexed binary max-heap over basis positions for dual infeasible-row selection, with
//! deterministic `(score, Reverse(col))` ordering, `PackedOpt<HeapIdx>` slot storage, and a
//! per-factorization rejected-row skip list.

use milp_core::index::{BitSet, CapacityError, IndexVec, PackedOpt, TableKind, define_index_id};
use milp_core::units::{FiniteF64, PositiveFiniteF64};
use milp_core::util::{f64_max, u32_to_usize};

use crate::error::{Error, Stage};
use crate::lp::{Col, Position};

define_index_id! {
    /// Zero-based slot index inside [`InfeasibleRowHeap`]'s binary heap vector.
    pub(crate) struct HeapIdx;
}

const MIN_TOL_FLOOR: f64 = 1e-12;

/// One scored infeasible basic row stored in [`InfeasibleRowHeap`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct HeapEntry {
    pub(crate) pos: Position,
    pub(crate) col: Col,
    pub(crate) score: FiniteF64,
}

impl HeapEntry {
    /// Returns `true` when `self` strictly outranks `other` (higher score, then smaller `col`).
    #[inline]
    fn beats(self, other: Self) -> bool {
        self.score
            .cmp(&other.score)
            .then_with(|| other.col.cmp(&self.col))
            .is_gt()
    }
}

/// Computes `(infeas_sq, weighted_score)` for a violated basic row.
/// # Errors
/// Returns [`Error::NumericalFailure`] if `score` is non-finite.
#[inline]
pub(super) fn dual_row_score(
    violation: PositiveFiniteF64,
    tol: f64,
    weight: f64,
    floor: PositiveFiniteF64,
) -> Result<(f64, FiniteF64), Error> {
    let ratio = violation.get() / f64_max(tol, MIN_TOL_FLOOR);
    let infeas_sq = ratio * ratio;
    let raw_score = infeas_sq / f64_max(weight, floor.get());
    let score = FiniteF64::new(raw_score).map_err(|_| Error::NumericalFailure {
        stage: Stage::Solve,
    })?;
    Ok((infeas_sq, score))
}

/// Indexed binary max-heap tracking primal-infeasible basis positions alongside a
/// per-factorization rejected-row skip list.
#[derive(Clone, Debug)]
pub(crate) struct InfeasibleRowHeap {
    heap: Vec<HeapEntry>,
    slot_of: IndexVec<Position, PackedOpt<HeapIdx>>,
    rejected: BitSet<Position>,
}

impl Default for InfeasibleRowHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl InfeasibleRowHeap {
    /// Creates an empty heap sized lazily via [`Self::ensure_dim`].
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            heap: Vec::new(),
            slot_of: IndexVec::new(),
            rejected: BitSet::new(0),
        }
    }

    /// Ensures internal index tables cover `0..row_count` without clearing active entries when
    /// already sized.
    pub(crate) fn ensure_dim(&mut self, row_count: u32) -> Result<(), Error> {
        let needed = u32_to_usize(row_count);
        if self.slot_of.len() >= needed {
            return Ok(());
        }
        self.heap.clear();
        self.slot_of.clear();
        self.slot_of.try_fill(needed, PackedOpt::NONE)?;
        self.rejected.resize(row_count);
        self.rejected.clear();
        Ok(())
    }

    /// Removes all queued entries in O(len) time without clearing rejected-row marks.
    pub(super) fn clear(&mut self) {
        for entry in self.heap.drain(..) {
            if let Some(slot) = self.slot_of.get_mut(entry.pos) {
                *slot = PackedOpt::NONE;
            }
        }
    }

    /// Clears the per-factorization rejected-row skip list (called on refactorization).
    pub(super) fn clear_rejected(&mut self) {
        self.rejected.clear();
    }

    /// Marks `pos` rejected for the current factorization and removes it from the heap.
    pub(super) fn reject(&mut self, pos: Position) {
        if pos.get() < self.rejected.len() {
            let _ = self.rejected.insert(pos);
        }
        self.remove(pos);
    }

    /// Returns `true` when `pos` is currently skipped for this factorization.
    #[inline]
    #[must_use]
    pub(super) fn is_rejected(&self, pos: Position) -> bool {
        self.rejected.contains(pos)
    }

    /// Returns `true` when at least one row is currently marked rejected.
    #[must_use]
    pub(super) fn has_rejected(&self) -> bool {
        self.rejected.iter().next().is_some()
    }

    /// Returns `true` when the heap contains no candidate rows.
    #[must_use]
    pub(super) fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    /// Inserts or updates `(pos, col, score)` in O(log n) time unless `pos` is rejected.
    pub(super) fn update(
        &mut self,
        pos: Position,
        col: Col,
        score: FiniteF64,
    ) -> Result<(), Error> {
        if self.rejected.contains(pos) {
            self.remove(pos);
            return Ok(());
        }
        let existing = self
            .slot_of
            .get(pos)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let entry = HeapEntry { pos, col, score };
        if let Some(heap_idx) = existing.get() {
            let idx = heap_idx.index();
            let old = *self.heap.get(idx).ok_or(Error::DimensionMismatch)?;
            if let Some(slot) = self.heap.get_mut(idx) {
                *slot = entry;
            }
            if entry.beats(old) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        } else {
            let idx = self.heap.len();
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let packed = PackedOpt::some(HeapIdx::new(raw))
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            self.heap.push(entry);
            *self.slot_of.get_mut(pos).ok_or(Error::DimensionMismatch)? = packed;
            self.sift_up(idx);
        }
        Ok(())
    }

    /// Removes `pos` from the heap in O(log n) time if present.
    pub(super) fn remove(&mut self, pos: Position) {
        let Some(slot_ref) = self.slot_of.get_mut(pos) else {
            return;
        };
        let Some(heap_idx) = slot_ref.take() else {
            return;
        };
        let idx = heap_idx.index();
        let Some(last) = self.heap.pop() else {
            return;
        };
        if idx < self.heap.len() {
            let old = self.heap.get(idx).copied();
            if let Some(cell) = self.heap.get_mut(idx) {
                *cell = last;
            }
            if let Some(packed) = PackedOpt::some(heap_idx)
                && let Some(slot) = self.slot_of.get_mut(last.pos)
            {
                *slot = packed;
            }
            if old.is_some_and(|prev| last.beats(prev)) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
    }

    /// Pops and returns the highest-ranked candidate entry in O(log n) time.
    pub(super) fn pop_best(&mut self) -> Option<HeapEntry> {
        let best = *self.heap.first()?;
        self.remove(best.pos);
        Some(best)
    }

    /// Iterates currently queued entries in arbitrary heap order (used by Bland / fallback scans).
    pub(crate) fn entries(&self) -> &[HeapEntry] {
        &self.heap
    }

    fn sift_up(&mut self, mut idx: usize) {
        while idx > 0 {
            let parent = (idx - 1) / 2;
            let (Some(&cur), Some(&par)) = (self.heap.get(idx), self.heap.get(parent)) else {
                break;
            };
            if !cur.beats(par) {
                break;
            }
            self.swap_slots(idx, parent);
            idx = parent;
        }
    }

    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        loop {
            let left = idx.saturating_mul(2).saturating_add(1);
            if left >= len {
                break;
            }
            let right = left.saturating_add(1);
            let mut best_child = left;
            if right < len
                && let (Some(&r), Some(&l)) = (self.heap.get(right), self.heap.get(left))
                && r.beats(l)
            {
                best_child = right;
            }
            let (Some(&cur), Some(&child)) = (self.heap.get(idx), self.heap.get(best_child)) else {
                break;
            };
            if !child.beats(cur) {
                break;
            }
            self.swap_slots(idx, best_child);
            idx = best_child;
        }
    }

    fn swap_slots(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        if let (Some(&ea), Some(&eb)) = (self.heap.get(a), self.heap.get(b))
            && let (Some(&slot_b), Some(&slot_a)) =
                (self.slot_of.get(ea.pos), self.slot_of.get(eb.pos))
        {
            if let Some(cell) = self.slot_of.get_mut(ea.pos) {
                *cell = slot_a;
            }
            if let Some(cell) = self.slot_of.get_mut(eb.pos) {
                *cell = slot_b;
            }
        }
    }
}
