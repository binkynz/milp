//! O(1) monotonic-rank Forrest-Tomlin updates with `PeerMatrix`-backed upper-core row/column
//! replacements, flat row-eta arena, and cached post-`L`/eta spike storage.

use std::ops::Range;

use milp_core::index::{BitSet, CapacityError, IndexVec, TableKind};
use milp_core::sparse::Scattered;
use milp_core::util::u32_to_usize;

use super::types::{FactorGen, LuStep, SpikeSparsity};
use crate::error::Error;
use crate::lp::{Col, Position};

/// Read-only view of a single Forrest-Tomlin row eta `x[target] -= sum(mult_i * x[source_i])`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RowEta<'a> {
    target: LuStep,
    src_mask: u64,
    indices: &'a [LuStep],
    values: &'a [f64],
}

impl<'a> RowEta<'a> {
    #[must_use]
    pub(crate) const fn target(self) -> LuStep {
        self.target
    }

    #[must_use]
    pub(crate) const fn src_mask(self) -> u64 {
        self.src_mask
    }

    #[must_use]
    pub(crate) const fn indices(self) -> &'a [LuStep] {
        self.indices
    }

    #[must_use]
    pub(crate) const fn values(self) -> &'a [f64] {
        self.values
    }

    /// Applies `E * work` in place using dense indexing.
    pub(crate) fn apply_forward(self, work: &mut IndexVec<LuStep, f64>) {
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
    pub(crate) fn apply_transpose(self, work: &mut IndexVec<LuStep, f64>) {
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
pub(crate) struct EtaArena {
    targets: Vec<LuStep>,
    src_masks: Vec<u64>,
    starts: Vec<u32>,
    indices: Vec<LuStep>,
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
    pub(crate) fn new() -> Self {
        Self {
            targets: Vec::new(),
            src_masks: Vec::new(),
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }

    /// Maps a factor step index to its modulo-64 bit in an eta `src_mask`.
    #[must_use]
    pub(crate) const fn slot_bit(step: LuStep) -> u64 {
        1_u64 << (step.get() & 63)
    }

    /// Number of stored row etas.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.targets.len()
    }

    /// Total stored nonzero eta multipliers.
    #[must_use]
    pub(crate) fn eta_nnz(&self) -> usize {
        self.indices.len()
    }

    /// Verifies that appending one more row eta will not overflow the `u32` eta index.
    pub(crate) fn ensure_can_push(&self) -> Result<(), Error> {
        let _ = u32::try_from(self.targets.len().saturating_add(1))
            .map_err(|_| CapacityError::u32_overflow(TableKind::Lines, self.targets.len()))?;
        Ok(())
    }

    /// Appends one row eta targeting `target` with `(source, mult)` entries.
    pub(crate) fn push_slice(
        &mut self,
        target: LuStep,
        entries: &[(LuStep, f64)],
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
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = RowEta<'_>> + '_ {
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

/// Validated metadata identifying a cached post-`L`/eta spike vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedSpikeMeta {
    col: Col,
    factor_gen: FactorGen,
    sparsity: SpikeSparsity,
}

/// Cached post-`L`/eta spike vector (`f_vec`) captured during `ftran_for_pivot` and reused in
/// `Factorization::push_update_cached` to skip duplicate column extraction and `L^-1`/eta solves.
#[derive(Clone, Debug)]
pub(crate) struct CachedSpike {
    meta: Option<CachedSpikeMeta>,
    touched: Vec<LuStep>,
    work: IndexVec<LuStep, f64>,
    marked: BitSet<LuStep>,
}

impl Default for CachedSpike {
    fn default() -> Self {
        Self {
            meta: None,
            touched: Vec::new(),
            work: IndexVec::new(),
            marked: BitSet::new(0),
        }
    }
}

impl CachedSpike {
    pub(crate) const fn invalidate(&mut self) {
        self.meta = None;
    }

    pub(crate) fn matches(&self, col: Col, factor_gen: FactorGen) -> bool {
        self.meta
            .is_some_and(|meta| meta.col == col && meta.factor_gen == factor_gen)
    }

    pub(crate) fn is_sparse(&self) -> bool {
        self.meta
            .is_some_and(|meta| meta.sparsity == SpikeSparsity::Sparse)
    }

    pub(crate) fn touched(&self) -> &[LuStep] {
        &self.touched
    }

    pub(crate) fn get(&self, slot: LuStep) -> Result<f64, Error> {
        if !self.is_sparse() || self.marked.contains(slot) {
            self.work.get(slot).copied().ok_or(Error::DimensionMismatch)
        } else {
            Ok(0.0)
        }
    }

    pub(crate) fn work(&self) -> &IndexVec<LuStep, f64> {
        &self.work
    }

    pub(crate) fn capture_from(
        &mut self,
        col: Col,
        factor_gen: FactorGen,
        sparsity: SpikeSparsity,
        marks: &Scattered<Position, f64>,
        src_work: &IndexVec<LuStep, f64>,
    ) -> Result<(), Error> {
        let dim = src_work.len();
        let dim_u32 =
            u32::try_from(dim).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, dim))?;
        if self.marked.len() != dim_u32 {
            self.marked.resize(dim_u32);
        }
        match sparsity {
            SpikeSparsity::Sparse => {
                for old in self.touched.drain(..) {
                    self.marked.remove(old);
                    if let Some(cell) = self.work.get_mut(old) {
                        *cell = 0.0;
                    }
                }
                if self.work.len() != dim {
                    self.work.try_fill(dim, 0.0)?;
                }
                for &key in marks.touched() {
                    let slot = LuStep::new(key.get());
                    let val = src_work
                        .get(slot)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    let _ = self.marked.insert(slot);
                    self.touched.push(slot);
                    *self.work.get_mut(slot).ok_or(Error::DimensionMismatch)? = val;
                }
            }
            SpikeSparsity::Dense => {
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
        }
        self.meta = Some(CachedSpikeMeta {
            col,
            factor_gen,
            sparsity,
        });
        Ok(())
    }
}
