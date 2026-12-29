//! Peer-indexed active submatrix for Markowitz LU elimination: loading, lazy column-maximum
//! tracking, pivot extraction, and Schur-complement updates.

use milp_core::coord::LpRow;
use milp_core::index::{BitSet, CapacityError, IndexVec, Key, PackedOpt, TableKind};
use milp_core::invariant::{self, Origin};
use milp_core::sparse::{PeerMatrix, SlotOffset};
use milp_core::units::Peak;
use milp_core::util::u32_to_usize;

use super::DenseCol;
use super::build::RawLines;
use crate::error::{Error, Stage};
use crate::lp::Position;

/// Lazily refreshed column-maximum magnitudes during active elimination.
#[derive(Clone, Debug, Default)]
pub(crate) struct ColMaxCache {
    values: IndexVec<Position, f64>,
    dirty: Vec<Position>,
    is_dirty: BitSet<Position>,
}

impl ColMaxCache {
    fn reset(&mut self, dim: usize, dim_u32: u32) -> Result<(), Error> {
        self.values.clear();
        self.values.try_fill(dim, 0.0)?;
        self.dirty.clear();
        self.is_dirty.resize(dim_u32);
        self.is_dirty.clear();
        Ok(())
    }

    pub(super) fn get(&self, col: Position) -> Result<f64, Error> {
        self.values
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    pub(super) fn set(&mut self, col: Position, value: f64) -> Result<(), Error> {
        *self.values.get_mut(col).ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    pub(super) fn raise(&mut self, col: Position, mag: f64) -> Result<(), Error> {
        let slot = self.values.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if mag.total_cmp(slot).is_gt() {
            *slot = mag;
        }
        Ok(())
    }

    pub(super) fn mark_dirty(&mut self, col: Position) -> Result<(), Error> {
        if col.get() >= self.is_dirty.len() {
            return Err(Error::DimensionMismatch);
        }
        if self.is_dirty.insert(col) {
            self.dirty.push(col);
        }
        Ok(())
    }
}

/// Peak initial and intermediate Schur-complement element magnitudes.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct GrowthTracker {
    pub(super) max_initial: f64,
    pub(super) max_seen: f64,
}

impl GrowthTracker {
    pub(super) fn observe(&mut self, mag: f64) {
        if mag.total_cmp(&self.max_seen).is_gt() {
            self.max_seen = mag;
        }
    }
}

/// Reusable active loading scratch buffers.
#[derive(Clone, Debug, Default)]
pub(crate) struct LoadScratch {
    pub(crate) touched_rows: Vec<LpRow>,
    pub(crate) touched_cols: Vec<Position>,
    pub(crate) row_counts: Vec<usize>,
    pub(crate) col_counts: Vec<usize>,
    pub(crate) row_stamp: IndexVec<LpRow, PackedOpt<Position>>,
    pub(crate) col_map: IndexVec<Position, PackedOpt<DenseCol>>,
}

/// Numerical bounds applied to Schur-complement updates.
#[derive(Clone, Copy)]
pub(crate) struct SchurLimits {
    pub(super) zero_tol: f64,
    pub(super) growth_abs_cap: f64,
}

/// RAII guard clearing `row_lookup` entries for `row` on both normal return and early `?`.
struct RowLookupGuard<'a> {
    matrix: &'a mut PeerMatrix<LpRow, Position, f64>,
    row_lookup: &'a mut IndexVec<Position, PackedOpt<SlotOffset>>,
    row: LpRow,
}

impl Drop for RowLookupGuard<'_> {
    fn drop(&mut self) {
        if let Some((r_cols, _)) = self.matrix.row_entries(self.row) {
            for &col in r_cols {
                if let Some(slot) = self.row_lookup.get_mut(col) {
                    *slot = PackedOpt::NONE;
                }
            }
        }
    }
}

/// Reusable peer-indexed active submatrix for Markowitz LU elimination.
#[derive(Clone, Debug)]
pub(crate) struct Active {
    pub(crate) matrix: PeerMatrix<LpRow, Position, f64>,
    pub(crate) row_done: BitSet<LpRow>,
    pub(crate) col_done: BitSet<Position>,
    pub(crate) col_max: ColMaxCache,
    pub(crate) row_deg: DegreeList<LpRow>,
    pub(crate) col_deg: DegreeList<Position>,
    pub(crate) row_lookup: IndexVec<Position, PackedOpt<SlotOffset>>,
    pub(crate) growth: GrowthTracker,
}

impl Default for Active {
    fn default() -> Self {
        Self {
            matrix: PeerMatrix::default(),
            row_done: BitSet::new(0),
            col_done: BitSet::new(0),
            col_max: ColMaxCache::default(),
            row_deg: DegreeList::default(),
            col_deg: DegreeList::default(),
            row_lookup: IndexVec::new(),
            growth: GrowthTracker::default(),
        }
    }
}

impl Active {
    #[must_use]
    pub(crate) const fn live_nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Loads `columns` into reusable active peer storage, validating finiteness and uniqueness.
    pub(crate) fn load_from_columns(
        &mut self,
        dim: usize,
        columns: &RawLines<LpRow>,
        zero_tol: f64,
        scratch: &mut LoadScratch,
    ) -> Result<(), Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        let dim_u32 = columns.line_count();
        scratch.row_counts.clear();
        scratch.row_counts.resize(dim, 0);
        scratch.col_counts.clear();
        scratch.col_counts.resize(dim, 0);
        scratch.row_stamp.clear();
        scratch.row_stamp.try_fill(dim, PackedOpt::NONE)?;
        self.col_max.reset(dim, dim_u32)?;

        let mut max_initial = Peak::ZERO;
        for col_u in 0..columns.line_count() {
            let Some((rows, vals)) = columns.line(col_u) else {
                continue;
            };
            let pos = Position::new(col_u);
            let packed_pos = PackedOpt::some(pos)
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, pos.index()))?;
            let mut local_max = Peak::ZERO;
            let mut col_nnz = 0_usize;
            for (&row, &val) in rows.iter().zip(vals) {
                if row.index() >= dim {
                    return Err(Error::DimensionMismatch);
                }
                let stamp = scratch
                    .row_stamp
                    .get_mut(row)
                    .ok_or(Error::DimensionMismatch)?;
                if stamp.get() == Some(pos) {
                    return Err(invariant::Error::new(
                        Origin::Simplex,
                        "duplicate entry in basis column",
                    )
                    .into());
                }
                *stamp = packed_pos;
                if !val.is_finite() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Factorization,
                    });
                }
                let mag = val.abs();
                if mag.total_cmp(&zero_tol).is_le() {
                    continue;
                }
                local_max.raise(mag);
                max_initial.raise(mag);
                col_nnz = col_nnz.saturating_add(1);
                if let Some(rc) = scratch.row_counts.get_mut(row.index()) {
                    *rc = rc.saturating_add(1);
                }
            }
            if let Some(cc) = scratch.col_counts.get_mut(pos.index()) {
                *cc = col_nnz;
            }
            self.col_max.set(pos, local_max.get())?;
        }

        self.matrix
            .reset_with_counts(&scratch.row_counts, &scratch.col_counts)?;
        self.row_done.resize(dim_u32);
        self.row_done.clear();
        self.col_done.resize(dim_u32);
        self.col_done.clear();
        self.row_lookup.clear();
        self.row_lookup.try_fill(dim, PackedOpt::NONE)?;

        for col_u in 0..columns.line_count() {
            let Some((rows, vals)) = columns.line(col_u) else {
                continue;
            };
            let pos = Position::new(col_u);
            for (&row, &val) in rows.iter().zip(vals) {
                if val.abs().total_cmp(&zero_tol).is_gt() {
                    self.matrix.insert_within_cap(row, pos, val)?;
                }
            }
        }

        self.row_deg.reset(dim)?;
        self.col_deg.reset(dim)?;
        for (idx, &deg) in scratch.row_counts.iter().enumerate() {
            if deg > 0 {
                let raw = u32::try_from(idx)
                    .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
                self.row_deg.set(LpRow::new(raw), deg);
            }
        }
        for (idx, &deg) in scratch.col_counts.iter().enumerate() {
            if deg > 0 {
                let raw = u32::try_from(idx)
                    .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, idx))?;
                self.col_deg.set(Position::new(raw), deg);
            }
        }
        let init = max_initial.get();
        self.growth = GrowthTracker {
            max_initial: init,
            max_seen: init,
        };
        Ok(())
    }

    pub(crate) fn flush_dirty_col_max(&mut self) -> Result<(), Error> {
        while let Some(col) = self.col_max.dirty.pop() {
            let _ = self.col_max.is_dirty.remove(col);
            if self.col_done.contains(col) {
                continue;
            }
            let mut peak = Peak::ZERO;
            if let Some((_, vals)) = self.matrix.col_entries(col) {
                for &val in vals {
                    peak.raise_abs(val);
                }
            }
            self.col_max.set(col, peak.get())?;
        }
        Ok(())
    }

    pub(crate) fn take_pivot_row(
        &mut self,
        piv_row: LpRow,
        piv_col: Position,
        out: &mut Vec<(Position, f64)>,
        touched_cols: &mut Vec<Position>,
    ) -> Result<(), Error> {
        if piv_row.get() >= self.row_done.len() {
            return Err(Error::DimensionMismatch);
        }
        let _ = self.row_done.insert(piv_row);
        self.row_deg.remove(piv_row);
        out.clear();
        touched_cols.clear();
        while let Some((col, val)) = self.matrix.pop_row_entry(piv_row)? {
            if col != piv_col {
                out.push((col, val));
                touched_cols.push(col);
                if val.abs().total_cmp(&self.col_max.get(col)?).is_ge() {
                    self.col_max.mark_dirty(col)?;
                }
            }
        }
        Ok(())
    }

    pub(crate) fn take_pivot_col(
        &mut self,
        piv_row: LpRow,
        piv_col: Position,
        out: &mut Vec<(LpRow, f64)>,
        touched_rows: &mut Vec<LpRow>,
    ) -> Result<(), Error> {
        if piv_col.get() >= self.col_done.len() {
            return Err(Error::DimensionMismatch);
        }
        let _ = self.col_done.insert(piv_col);
        self.col_deg.remove(piv_col);
        out.clear();
        touched_rows.clear();
        while let Some((row, val)) = self.matrix.pop_col_entry(piv_col)? {
            if row != piv_row {
                out.push((row, val));
                touched_rows.push(row);
            }
        }
        Ok(())
    }

    pub(crate) fn apply_schur_update(
        &mut self,
        row: LpRow,
        mult: f64,
        row_entries: &[(Position, f64)],
        limits: SchurLimits,
    ) -> Result<(), Error> {
        let guard = RowLookupGuard {
            matrix: &mut self.matrix,
            row_lookup: &mut self.row_lookup,
            row,
        };
        let (r_cols, _) = guard
            .matrix
            .row_entries(row)
            .ok_or(Error::DimensionMismatch)?;
        for (off, &col) in r_cols.iter().enumerate() {
            let off_u32 = u32::try_from(off)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
            let packed = PackedOpt::some(SlotOffset::new(off_u32))
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
            *guard
                .row_lookup
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = packed;
        }
        let mut row_max = self.growth.max_seen;
        for &(col, u_kj) in row_entries {
            let lookup_opt = guard
                .row_lookup
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?
                .get();
            let prev = match lookup_opt {
                None => 0.0,
                Some(off) => {
                    guard
                        .matrix
                        .row_entry(row, off.index())
                        .ok_or(Error::DimensionMismatch)?
                        .1
                }
            };
            let next = prev - mult * u_kj;
            let mag = next.abs();
            if !mag.is_finite() || mag.total_cmp(&limits.growth_abs_cap).is_gt() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            if mag.total_cmp(&row_max).is_gt() {
                row_max = mag;
            }
            if mag.total_cmp(&limits.zero_tol).is_le() {
                if let Some(off) = lookup_opt {
                    let _ = guard
                        .matrix
                        .remove_in_row_sync(row, off.index(), guard.row_lookup)?;
                    if prev.abs().total_cmp(&self.col_max.get(col)?).is_ge() {
                        self.col_max.mark_dirty(col)?;
                    }
                }
            } else if let Some(off) = lookup_opt {
                guard.matrix.set_value_in_row(row, off.index(), next)?;
                let cur_max = self.col_max.get(col)?;
                if mag.total_cmp(&cur_max).is_gt() {
                    self.col_max.set(col, mag)?;
                } else if prev.abs().total_cmp(&cur_max).is_ge()
                    && mag.total_cmp(&prev.abs()).is_lt()
                {
                    self.col_max.mark_dirty(col)?;
                }
            } else {
                let r_off = guard.matrix.insert(row, col, next)?;
                let packed = PackedOpt::some(r_off).ok_or_else(|| {
                    CapacityError::u32_overflow(TableKind::Nonzeros, r_off.index())
                })?;
                *guard
                    .row_lookup
                    .get_mut(col)
                    .ok_or(Error::DimensionMismatch)? = packed;
                self.col_max.raise(col, mag)?;
            }
        }
        self.growth.observe(row_max);
        drop(guard);
        Ok(())
    }

    pub(crate) fn update_degrees(&mut self, rows: &[LpRow], cols: &[Position]) {
        for &row in rows {
            if !self.row_done.contains(row) {
                self.row_deg.set(row, self.matrix.row_len(row));
            }
        }
        for &col in cols {
            if !self.col_done.contains(col) {
                self.col_deg.set(col, self.matrix.col_len(col));
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DegreeNode<K> {
    prev: PackedOpt<K>,
    next: PackedOpt<K>,
    deg: u32,
}

impl<K> Default for DegreeNode<K> {
    fn default() -> Self {
        Self {
            prev: PackedOpt::NONE,
            next: PackedOpt::NONE,
            deg: 0,
        }
    }
}

/// Typed intrusive doubly-linked degree lists backed by compact [`PackedOpt`] links.
#[derive(Clone, Debug)]
pub(crate) struct DegreeList<K> {
    head: Vec<PackedOpt<K>>,
    nodes: IndexVec<K, DegreeNode<K>>,
    min_deg: usize,
}

impl<K: Key> Default for DegreeList<K> {
    fn default() -> Self {
        Self {
            head: Vec::new(),
            nodes: IndexVec::new(),
            min_deg: 1,
        }
    }
}

impl<K: Key> DegreeList<K> {
    /// Resets all degree buckets for keys `0..dim`.
    pub(crate) fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.head.clear();
        self.head.resize(dim.saturating_add(1), PackedOpt::NONE);
        self.nodes.clear();
        self.nodes.try_fill(dim, DegreeNode::default())?;
        self.min_deg = self.head.len();
        Ok(())
    }

    /// Removes `key` from its current degree bucket, if present.
    pub(crate) fn remove(&mut self, key: K) {
        let Some(node) = self.nodes.get(key).copied() else {
            return;
        };
        if node.deg == 0 {
            return;
        }
        match node.prev.get() {
            None => {
                if let Some(slot) = self.head.get_mut(u32_to_usize(node.deg)) {
                    *slot = node.next;
                }
            }
            Some(prev_key) => {
                if let Some(prev_node) = self.nodes.get_mut(prev_key) {
                    prev_node.next = node.next;
                }
            }
        }
        if let Some(next_key) = node.next.get()
            && let Some(next_node) = self.nodes.get_mut(next_key)
        {
            next_node.prev = node.prev;
        }
        if let Some(slot) = self.nodes.get_mut(key) {
            *slot = DegreeNode::default();
        }
    }

    /// Moves `key` to degree bucket `deg` (or removes it when `deg == 0`).
    pub(crate) fn set(&mut self, key: K, deg: usize) {
        self.remove(key);
        if deg == 0 {
            return;
        }
        let Ok(deg_u32) = u32::try_from(deg) else {
            return;
        };
        let Some(packed_key) = PackedOpt::some(key) else {
            return;
        };
        let Some(head_slot) = self.head.get_mut(deg) else {
            return;
        };
        let old_head = *head_slot;
        *head_slot = packed_key;
        if let Some(node) = self.nodes.get_mut(key) {
            *node = DegreeNode {
                prev: PackedOpt::NONE,
                next: old_head,
                deg: deg_u32,
            };
        }
        if let Some(old_key) = old_head.get()
            && let Some(old_node) = self.nodes.get_mut(old_key)
        {
            old_node.prev = packed_key;
        }
        if deg < self.min_deg {
            self.min_deg = deg;
        }
    }

    /// Head key of degree bucket `deg`, if non-empty.
    #[must_use]
    pub(crate) fn head(&self, deg: usize) -> Option<K> {
        self.head.get(deg).copied().and_then(|opt| opt.get())
    }

    /// Next key after `key` in its degree bucket, if any.
    #[must_use]
    pub(crate) fn next(&self, key: K) -> Option<K> {
        self.nodes.get(key).and_then(|node| node.next.get())
    }

    /// Smallest non-empty degree `>= 1`, or `key_cap` when all buckets are empty.
    #[must_use]
    pub(crate) fn min_live_deg(&mut self) -> usize {
        let mut deg = self.min_deg.max(1);
        while let Some(head_opt) = self.head.get(deg).copied() {
            if head_opt.is_some() {
                self.min_deg = deg;
                return deg;
            }
            deg = deg.saturating_add(1);
        }
        self.min_deg = self.head.len();
        self.nodes.len()
    }

    /// Upper exclusive bound on valid degree bucket indices (`dim + 1`).
    #[must_use]
    pub(crate) fn max_bucket(&self) -> usize {
        self.head.len()
    }
}
