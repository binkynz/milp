//! O(1) monotonic-rank Forrest-Tomlin updates with `PeerMatrix`-backed upper-core row/column
//! replacements, flat row-eta arena, and cached post-`L`/eta spike storage.

use std::ops::Range;

use milp_core::coord::LpRow;
use milp_core::index::{BitSet, CapacityError, IndexVec, PackedOpt, TableKind};
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, u32_to_usize};

use super::lu::{ElimRank, Factorization, LuStep, PivotDiag};
use super::solve::{EtaElimScratch, SolveScratch};
use super::{FactorGen, SpikeSparsity};
use crate::error::{Error, Stage};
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

enum SpikeSrc<'a> {
    Live {
        marks: &'a Scattered<LuStep, f64>,
        work: &'a IndexVec<LuStep, f64>,
        sparsity: SpikeSparsity,
    },
    Cached(&'a CachedSpike),
}

struct SpikeView<'a>(SpikeSrc<'a>);

impl SpikeView<'_> {
    fn is_sparse(&self) -> bool {
        match self.0 {
            SpikeSrc::Live { sparsity, .. } => sparsity == SpikeSparsity::Sparse,
            SpikeSrc::Cached(c) => c.is_sparse(),
        }
    }

    fn work(&self) -> &IndexVec<LuStep, f64> {
        match self.0 {
            SpikeSrc::Live { work, .. } => work,
            SpikeSrc::Cached(c) => c.work(),
        }
    }

    fn touched(&self) -> &[LuStep] {
        match self.0 {
            SpikeSrc::Live { marks, .. } => marks.touched(),
            SpikeSrc::Cached(c) => c.touched(),
        }
    }

    fn get(&self, slot: LuStep) -> Result<f64, Error> {
        match self.0 {
            SpikeSrc::Live {
                marks,
                work,
                sparsity,
            } => {
                if sparsity == SpikeSparsity::Dense || marks.is_marked(slot) {
                    work.get(slot).copied().ok_or(Error::DimensionMismatch)
                } else {
                    Ok(0.0)
                }
            }
            SpikeSrc::Cached(c) => c.get(slot),
        }
    }

    fn validate_off_diag(&self, skip: LuStep) -> Result<f64, Error> {
        let mut max_mag = 0.0_f64;
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot == skip {
                    continue;
                }
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                max_mag = f64_max(max_mag, val.abs());
            }
        }
        Ok(max_mag)
    }

    fn for_each_nonzero(
        &self,
        skip: LuStep,
        zero_tol: f64,
        mut f: impl FnMut(LuStep, f64) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if self.is_sparse() {
            let work = self.work();
            for &slot in self.touched() {
                if slot == skip {
                    continue;
                }
                let val = work.get(slot).copied().ok_or(Error::DimensionMismatch)?;
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        } else {
            for (slot, &val) in self.work().iter() {
                if slot != skip && val.abs().total_cmp(&zero_tol).is_gt() {
                    f(slot, val)?;
                }
            }
        }
        Ok(())
    }
}

impl Factorization {
    /// Performs an O(1) monotonic-rank Forrest-Tomlin update using a cached post-`L`/eta spike
    /// vector captured during `ftran_for_pivot`, skipping duplicate extraction and solves.
    pub(crate) fn push_update_cached(
        &mut self,
        leaving: Position,
        cached: &CachedSpike,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if leaving.index() >= dim || cached.work().len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let view = SpikeView(SpikeSrc::Cached(cached));
        self.apply_transformed_update(leaving, &view, pivot_tol, zero_tol, eta_elim)
    }

    /// Performs an O(1) monotonic-rank Forrest-Tomlin update replacing basis column `leaving` with
    /// `spike`, mutating `self` only once the new diagonal pivot passes numerical checks.
    pub(crate) fn push_update(
        &mut self,
        leaving: Position,
        spike: &Scattered<LpRow, f64>,
        pivot_tol: f64,
        zero_tol: f64,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let dim = self.dim();
        if u32_to_usize(spike.len()) != dim || leaving.index() >= dim {
            return Err(Error::DimensionMismatch);
        }
        scratch.ensure_dim(dim)?;
        let sparsity = self.ftran_lower_and_etas(
            spike,
            &mut scratch.marks_pos,
            &mut scratch.work,
            &mut scratch.dfs,
        )?;
        let view = SpikeView(SpikeSrc::Live {
            marks: &scratch.marks_pos,
            work: &scratch.work,
            sparsity,
        });
        let res = self.apply_transformed_update(
            leaving,
            &view,
            pivot_tol,
            zero_tol,
            &mut scratch.eta_elim,
        );
        if sparsity == SpikeSparsity::Sparse {
            for &slot in scratch.marks_pos.touched() {
                if let Some(cell) = scratch.work.get_mut(slot) {
                    *cell = 0.0;
                }
            }
        } else {
            scratch.work.fill(dim, 0.0);
        }
        scratch.marks_pos.clear();
        res
    }

    fn apply_transformed_update(
        &mut self,
        leaving: Position,
        f_vec: &SpikeView<'_>,
        pivot_tol: f64,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        let slot = self
            .core
            .col_perm
            .inv
            .get(leaving)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let old_rank = self
            .upper
            .rank
            .get(slot)
            .copied()
            .ok_or(Error::DimensionMismatch)?;

        self.eliminate_leaving_row(slot, zero_tol, eta_elim)?;

        let mut new_diag = f_vec.get(slot)?;
        for &(source, mult) in eta_elim.entries() {
            new_diag -= mult * f_vec.get(source)?;
        }
        if !new_diag.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        if new_diag.abs().total_cmp(&pivot_tol).is_lt() {
            return Err(Error::SingularBasis);
        }
        let diag = PivotDiag::new(new_diag)?;
        let off_diag_max = f_vec.validate_off_diag(slot)?;
        self.etas.ensure_can_push()?;

        self.replace_upper_slot(slot, old_rank, f_vec, zero_tol)?;
        *self
            .upper
            .diag
            .get_mut(slot)
            .ok_or(Error::DimensionMismatch)? = diag;
        let mag = f64_max(new_diag.abs(), off_diag_max);
        if mag.total_cmp(&self.max_pivot_entry).is_gt() {
            self.max_pivot_entry = mag;
        }
        self.etas.push_slice(slot, eta_elim.entries())
    }

    fn eliminate_leaving_row(
        &self,
        slot: LuStep,
        zero_tol: f64,
        eta_elim: &mut EtaElimScratch,
    ) -> Result<(), Error> {
        eta_elim.clear_entries();
        let (row_cols, row_vals) = self
            .upper
            .mat
            .row_entries(slot)
            .ok_or(Error::DimensionMismatch)?;
        if row_cols.is_empty() {
            return Ok(());
        }

        eta_elim.begin(self.upper.order.len())?;
        eta_elim.reserve_heap(row_cols.len());

        let res = (|| -> Result<(), Error> {
            for (&col, &val) in row_cols.iter().zip(row_vals) {
                let r = self
                    .upper
                    .rank
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                eta_elim.add(r, val)?;
            }
            while let Some((rank_j, val)) = eta_elim.pop_next()? {
                if val == 0.0 {
                    continue;
                }
                let entry = self
                    .upper
                    .order
                    .get(rank_j.index())
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let Some(j) = entry.get() else {
                    continue;
                };
                let mult = val
                    * self
                        .upper
                        .diag
                        .get(j)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?
                        .inv();
                if !mult.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                let row_entries = self.upper.mat.row_entries(j);
                let row_scale = row_entries.map_or(1.0_f64, |(_, j_vals)| {
                    j_vals.iter().fold(1.0_f64, |acc, &v| f64_max(acc, v.abs()))
                });
                if (mult.abs() * row_scale).total_cmp(&zero_tol).is_le() {
                    continue;
                }
                eta_elim.push_entry(j, mult);
                if let Some((j_cols, j_vals)) = row_entries {
                    for (&k, &u_jk) in j_cols.iter().zip(j_vals) {
                        let rank_k = self
                            .upper
                            .rank
                            .get(k)
                            .copied()
                            .ok_or(Error::DimensionMismatch)?;
                        eta_elim.add(rank_k, -mult * u_jk)?;
                    }
                }
            }
            Ok(())
        })();
        eta_elim.clear();
        if res.is_err() {
            eta_elim.clear_entries();
        }
        res
    }

    fn replace_upper_slot(
        &mut self,
        slot: LuStep,
        old_rank: ElimRank,
        f_vec: &SpikeView<'_>,
        zero_tol: f64,
    ) -> Result<(), Error> {
        let dim = self.dim();
        while self.upper.mat.pop_row_entry(slot)?.is_some() {}
        while self.upper.mat.pop_col_entry(slot)?.is_some() {}

        let order_len = self.upper.order.len();
        if old_rank.index() < order_len.saturating_sub(1) {
            let new_rank_raw = u32::try_from(order_len)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, order_len))?;
            let packed_slot = PackedOpt::some(slot)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, slot.index()))?;
            *self
                .upper
                .order
                .get_mut(old_rank.index())
                .ok_or(Error::DimensionMismatch)? = PackedOpt::NONE;
            self.upper.order.push(packed_slot);
            *self
                .upper
                .rank
                .get_mut(slot)
                .ok_or(Error::DimensionMismatch)? = ElimRank::new(new_rank_raw);
            if self.upper.order.len() > dim.saturating_mul(2).max(64) {
                self.upper.compact_order()?;
            }
        }

        f_vec.for_each_nonzero(slot, zero_tol, |row, val| {
            let _ = self.upper.mat.insert(row, slot, val)?;
            Ok(())
        })?;
        self.upper.mat.compact_if_fragmented().map_err(Into::into)
    }
}
