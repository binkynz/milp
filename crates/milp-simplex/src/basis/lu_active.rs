//! Peer-indexed active submatrix for Markowitz LU elimination: loading, lazy column-maximum
//! tracking, pivot extraction, and Schur-complement updates.

use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::units::Peak;
use milp_core::util::u32_to_usize;

use super::degree::DegreeList;
use super::lu_build::RawLines;
use super::peer::{ABSENT, PeerMatrix};
use crate::types::{Error, LpRow, Position, Stage};

/// Lazily refreshed column-maximum magnitudes during active elimination.
#[derive(Clone, Debug, Default)]
pub(super) struct ColMaxCache {
    values: IndexVec<Position, f64>,
    dirty: Vec<Position>,
    is_dirty: IndexVec<Position, bool>,
}

impl ColMaxCache {
    fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.values.clear();
        self.values.try_fill(dim, 0.0)?;
        self.dirty.clear();
        self.is_dirty.clear();
        self.is_dirty.try_fill(dim, false)?;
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
        let flag = self.is_dirty.get_mut(col).ok_or(Error::DimensionMismatch)?;
        if !*flag {
            *flag = true;
            self.dirty.push(col);
        }
        Ok(())
    }
}

/// Peak initial and intermediate Schur-complement element magnitudes.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GrowthTracker {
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
pub(super) struct LoadScratch {
    pub(super) touched_rows: Vec<LpRow>,
    pub(super) touched_cols: Vec<Position>,
    pub(super) row_counts: Vec<usize>,
    pub(super) col_counts: Vec<usize>,
    pub(super) row_stamp: IndexVec<LpRow, u32>,
    pub(super) col_map: IndexVec<Position, u32>,
}

/// Numerical bounds applied to Schur-complement updates.
#[derive(Clone, Copy)]
pub(super) struct SchurLimits {
    pub(super) zero_tol: f64,
    pub(super) max_initial: f64,
    pub(super) growth_limit: f64,
}

/// Reusable peer-indexed active submatrix for Markowitz LU elimination.
#[derive(Clone, Debug)]
pub(super) struct Active {
    pub(super) matrix: PeerMatrix<LpRow, Position>,
    pub(super) row_done: IndexVec<LpRow, bool>,
    pub(super) col_done: IndexVec<Position, bool>,
    pub(super) col_max: ColMaxCache,
    pub(super) row_deg: DegreeList<LpRow>,
    pub(super) col_deg: DegreeList<Position>,
    pub(super) row_lookup: IndexVec<Position, u32>,
    pub(super) growth: GrowthTracker,
}

impl Default for Active {
    fn default() -> Self {
        Self {
            matrix: PeerMatrix::default(),
            row_done: IndexVec::new(),
            col_done: IndexVec::new(),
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
    pub(super) const fn live_nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Loads `columns` into reusable active peer storage, validating finiteness and uniqueness.
    pub(super) fn load_from_columns(
        &mut self,
        dim: usize,
        columns: &RawLines<LpRow>,
        zero_tol: f64,
        scratch: &mut LoadScratch,
    ) -> Result<(), Error> {
        if u32_to_usize(columns.line_count()) != dim {
            return Err(Error::DimensionMismatch);
        }
        scratch.row_counts.clear();
        scratch.row_counts.resize(dim, 0);
        scratch.col_counts.clear();
        scratch.col_counts.resize(dim, 0);
        scratch.row_stamp.clear();
        scratch.row_stamp.try_fill(dim, ABSENT)?;
        self.col_max.reset(dim)?;

        let mut max_initial = Peak::ZERO;
        for col_u in 0..columns.line_count() {
            let Some((rows, vals)) = columns.line(col_u) else {
                continue;
            };
            let pos = Position::new(col_u);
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
                if *stamp == col_u {
                    return Err(Error::InvalidModel("duplicate entry in basis column"));
                }
                *stamp = col_u;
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
        self.row_done.clear();
        self.row_done.try_fill(dim, false)?;
        self.col_done.clear();
        self.col_done.try_fill(dim, false)?;
        self.row_lookup.clear();
        self.row_lookup.try_fill(dim, ABSENT)?;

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

    pub(super) fn flush_dirty_col_max(&mut self) -> Result<(), Error> {
        while let Some(col) = self.col_max.dirty.pop() {
            *self
                .col_max
                .is_dirty
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = false;
            if self.col_done.get(col).copied().unwrap_or(true) {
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

    pub(super) fn take_pivot_row(
        &mut self,
        piv_row: LpRow,
        piv_col: Position,
        out: &mut Vec<(Position, f64)>,
        touched_cols: &mut Vec<Position>,
    ) -> Result<(), Error> {
        *self
            .row_done
            .get_mut(piv_row)
            .ok_or(Error::DimensionMismatch)? = true;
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

    pub(super) fn take_pivot_col(
        &mut self,
        piv_row: LpRow,
        piv_col: Position,
        out: &mut Vec<(LpRow, f64)>,
        touched_rows: &mut Vec<LpRow>,
    ) -> Result<(), Error> {
        *self
            .col_done
            .get_mut(piv_col)
            .ok_or(Error::DimensionMismatch)? = true;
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

    pub(super) fn apply_schur_update(
        &mut self,
        row: LpRow,
        mult: f64,
        row_entries: &[(Position, f64)],
        limits: SchurLimits,
    ) -> Result<(), Error> {
        let (r_cols, _) = self
            .matrix
            .row_entries(row)
            .ok_or(Error::DimensionMismatch)?;
        for (off, &col) in r_cols.iter().enumerate() {
            let off_u32 = u32::try_from(off)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, off))?;
            *self
                .row_lookup
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = off_u32;
        }
        for &(col, u_kj) in row_entries {
            let lookup_raw = self
                .row_lookup
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let prev = if lookup_raw == ABSENT {
                0.0
            } else {
                self.matrix
                    .row_entry(row, u32_to_usize(lookup_raw))
                    .ok_or(Error::DimensionMismatch)?
                    .1
            };
            let next = prev - mult * u_kj;
            if !next.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            let mag = next.abs();
            if limits.max_initial.total_cmp(&0.0).is_gt()
                && mag.total_cmp(&limits.max_initial).is_gt()
                && (mag / limits.max_initial)
                    .total_cmp(&limits.growth_limit)
                    .is_gt()
            {
                return Err(Error::NumericalFailure {
                    stage: Stage::Factorization,
                });
            }
            self.growth.observe(mag);
            if mag.total_cmp(&limits.zero_tol).is_le() {
                if lookup_raw != ABSENT {
                    let _ = self.matrix.remove_in_row_sync(
                        row,
                        u32_to_usize(lookup_raw),
                        &mut self.row_lookup,
                    )?;
                    if prev.abs().total_cmp(&self.col_max.get(col)?).is_ge() {
                        self.col_max.mark_dirty(col)?;
                    }
                }
            } else if lookup_raw != ABSENT {
                self.matrix
                    .set_value_in_row(row, u32_to_usize(lookup_raw), next)?;
                let cur_max = self.col_max.get(col)?;
                if mag.total_cmp(&cur_max).is_gt() {
                    self.col_max.set(col, mag)?;
                } else if prev.abs().total_cmp(&cur_max).is_ge()
                    && mag.total_cmp(&prev.abs()).is_lt()
                {
                    self.col_max.mark_dirty(col)?;
                }
            } else {
                let r_off = self.matrix.insert(row, col, next)?;
                *self
                    .row_lookup
                    .get_mut(col)
                    .ok_or(Error::DimensionMismatch)? = r_off;
                self.col_max.raise(col, mag)?;
            }
        }
        let (r_cols, _) = self
            .matrix
            .row_entries(row)
            .ok_or(Error::DimensionMismatch)?;
        for &col in r_cols {
            *self
                .row_lookup
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = ABSENT;
        }
        Ok(())
    }

    pub(super) fn update_degrees(&mut self, rows: &[LpRow], cols: &[Position]) {
        for &row in rows {
            if !self.row_done.get(row).copied().unwrap_or(true) {
                self.row_deg.set(row, self.matrix.row_len(row));
            }
        }
        for &col in cols {
            if !self.col_done.get(col).copied().unwrap_or(true) {
                self.col_deg.set(col, self.matrix.col_len(col));
            }
        }
    }
}
