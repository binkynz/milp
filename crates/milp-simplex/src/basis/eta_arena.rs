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

/// Cached post-`L`/eta spike vector (`f_vec`) captured during `ftran_for_pivot` and reused in
/// `eta::push_update_cached` to skip duplicate column extraction and `L^-1`/eta solves.
#[derive(Clone, Debug)]
pub(super) struct CachedSpike {
    col: crate::types::Col,
    factor_gen: u64,
    valid: bool,
    is_sparse: bool,
    touched: Vec<Position>,
    work: IndexVec<Position, f64>,
    marked: milp_core::index::BitSet<Position>,
}

impl Default for CachedSpike {
    fn default() -> Self {
        Self {
            col: crate::types::Col::new(0),
            factor_gen: 0,
            valid: false,
            is_sparse: false,
            touched: Vec::new(),
            work: IndexVec::new(),
            marked: milp_core::index::BitSet::new(0),
        }
    }
}

impl CachedSpike {
    pub(super) const fn invalidate(&mut self) {
        self.valid = false;
    }

    pub(super) fn matches(&self, col: crate::types::Col, factor_gen: u64) -> bool {
        self.valid && self.col == col && self.factor_gen == factor_gen
    }

    pub(super) const fn is_sparse(&self) -> bool {
        self.is_sparse
    }

    pub(super) fn touched(&self) -> &[Position] {
        &self.touched
    }

    pub(super) fn get(&self, slot: Position) -> Result<f64, Error> {
        if !self.is_sparse || self.marked.contains(slot) {
            self.work.get(slot).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

    pub(super) fn work(&self) -> &IndexVec<Position, f64> {
        &self.work
    }

    pub(super) fn capture_from(
        &mut self,
        col: crate::types::Col,
        factor_gen: u64,
        is_sparse: bool,
        marks: &milp_core::sparse::Scattered<Position, f64>,
        src_work: &IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let dim = src_work.len();
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        self.col = col;
        self.factor_gen = factor_gen;
        self.is_sparse = is_sparse;
        if self.marked.len() != dim_u32 {
            self.marked.resize(dim_u32);
        }
        if is_sparse {
            for old in self.touched.drain(..) {
                self.marked.remove(old);
                if let Some(cell) = self.work.get_mut(old) {
                    *cell = 0.0;
                }
            }
            if self.work.len() != dim {
                self.work.try_fill(dim, 0.0)?;
            }
            for &slot in marks.touched() {
                let val = src_work
                    .get(slot)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let _ = self.marked.insert(slot);
                self.touched.push(slot);
                *self.work.get_mut(slot).ok_or(Error::DimensionMismatch)? = val;
            }
        } else {
            for old in self.touched.drain(..) {
                self.marked.remove(old);
            }
            if self.work.len() != dim {
                self.work.try_fill(dim, 0.0)?;
            }
            self.work
                .as_mut_slice()
                .copy_from_slice(src_work.as_slice());
        }
        self.valid = true;
        Ok(())
    }
}
