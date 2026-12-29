//! Flat contiguous Forrest-Tomlin row-eta arena with 64-bit modulo support masks.

use std::ops::Range;

use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::util::u32_to_usize;

use crate::types::{Error, Position};

/// Read-only view of a single Forrest-Tomlin row eta `x[target] -= sum(mult_i * x[source_i])`.
#[derive(Clone, Copy, Debug)]
pub(super) struct RowEta<'a> {
    target: Position,
    src_mask: u64,
    indices: &'a [Position],
    values: &'a [f64],
}

impl<'a> RowEta<'a> {
    #[must_use]
    pub(super) const fn target(self) -> Position {
        self.target
    }

    #[must_use]
    pub(super) const fn src_mask(self) -> u64 {
        self.src_mask
    }

    #[must_use]
    pub(super) const fn indices(self) -> &'a [Position] {
        self.indices
    }

    #[must_use]
    pub(super) const fn values(self) -> &'a [f64] {
        self.values
    }

    /// Applies `E * work` in place using dense indexing.
    pub(super) fn apply_forward(self, work: &mut IndexVec<Position, f64>) {
        let mut delta = 0.0_f64;
        for (&source, &mult) in self.indices.iter().zip(self.values) {
            if let Some(&val) = work.get(source)
                && val != 0.0
            {
                delta += mult * val;
            }
        }
        if delta != 0.0
            && let Some(slot) = work.get_mut(self.target)
        {
            *slot -= delta;
        }
    }

    /// Applies `E^T * work` in place using dense indexing.
    pub(super) fn apply_transpose(self, work: &mut IndexVec<Position, f64>) {
        let Some(&val) = work.get(self.target) else {
            return;
        };
        if val == 0.0 {
            return;
        }
        for (&source, &mult) in self.indices.iter().zip(self.values) {
            if let Some(slot) = work.get_mut(source) {
                *slot -= mult * val;
            }
        }
    }
}

/// Flat contiguous arena storing Forrest-Tomlin row etas with 64-bit modulo support masks.
#[derive(Clone, Debug)]
pub(super) struct EtaArena {
    targets: Vec<Position>,
    src_masks: Vec<u64>,
    starts: Vec<u32>,
    indices: Vec<Position>,
    values: Vec<f64>,
}

impl Default for EtaArena {
    fn default() -> Self {
        Self::new()
    }
}

impl EtaArena {
    /// Creates an empty eta arena.
    #[must_use]
    pub(super) fn new() -> Self {
        Self {
            targets: Vec::new(),
            src_masks: Vec::new(),
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Maps a factor step position to its modulo-64 bit in an eta `src_mask`.
    #[must_use]
    pub(super) const fn slot_bit(step: Position) -> u64 {
        1_u64 << (step.get() & 63)
    }

    /// Number of stored row etas.
    #[must_use]
    pub(super) fn len(&self) -> usize {
        self.targets.len()
    }

    /// Total stored nonzero eta multipliers.
    #[must_use]
    pub(super) fn eta_nnz(&self) -> usize {
        self.indices.len()
    }

    /// Returns `true` when zero row etas are stored.
    #[cfg(test)]
    #[must_use]
    pub(super) fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }

    /// Removes all stored row etas while retaining allocated capacity.
    #[cfg(test)]
    pub(super) fn clear(&mut self) {
        self.targets.clear();
        self.src_masks.clear();
        self.starts.clear();
        self.starts.push(0);
        self.indices.clear();
        self.values.clear();
    }

    /// Verifies that appending one more row eta will not overflow the `u32` eta index.
    pub(super) fn ensure_can_push(&self) -> Result<(), Error> {
        let _ = u32::try_from(self.targets.len().saturating_add(1))
            .map_err(|_| CapacityError::u32_overflow(TableKind::Lines, self.targets.len()))?;
        Ok(())
    }

    /// Appends one row eta targeting `target` with `(source, mult)` entries.
    pub(super) fn push_slice(
        &mut self,
        target: Position,
        entries: &[(Position, f64)],
    ) -> Result<(), Error> {
        self.ensure_can_push()?;
        let new_nnz = u32::try_from(self.indices.len().saturating_add(entries.len()))
            .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        let mut mask = 0_u64;
        for &(src, mult) in entries {
            mask |= Self::slot_bit(src);
            self.indices.push(src);
            self.values.push(mult);
        }
        self.targets.push(target);
        self.src_masks.push(mask);
        self.starts.push(new_nnz);
        Ok(())
    }

    fn eta_range(&self, idx: usize) -> Option<Range<usize>> {
        let begin = *self.starts.get(idx)?;
        let end = *self.starts.get(idx.checked_add(1)?)?;
        Some(u32_to_usize(begin)..u32_to_usize(end))
    }

    /// Iterates stored row etas in application (oldest-to-newest) order.
    pub(super) fn iter(&self) -> impl DoubleEndedIterator<Item = RowEta<'_>> + '_ {
        (0..self.targets.len()).filter_map(move |idx| {
            let range = self.eta_range(idx)?;
            Some(RowEta {
                target: *self.targets.get(idx)?,
                src_mask: *self.src_masks.get(idx)?,
                indices: self.indices.get(range.clone())?,
                values: self.values.get(range)?,
            })
        })
    }
}
