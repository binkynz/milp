//! Reusable raw elimination scratch lines and finalization helpers converting them into
//! `LowerFactor` and `UpperCore`.

use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::sparse::Lines;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, u32_to_usize, usize_to_u64};

use super::active::{LoadScratch, SchurLimits};
use super::{LowerFactor, LuWork, PermPair, UpperCore};
use crate::engine::basis::peer::PeerMatrix;
use crate::engine::types::{Error, LpRow, Position, Stage};

/// Reusable compressed-line scratch buffer (`milp_core::sparse::Lines` is immutable once built).
#[derive(Clone, Debug)]
pub(in crate::engine::basis) struct RawLines<I> {
    starts: Vec<u32>,
    indices: Vec<I>,
    values: Vec<f64>,
}

impl<I> Default for RawLines<I> {
    fn default() -> Self {
        Self {
            starts: vec![0],
            indices: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<I> RawLines<I> {
    pub(in crate::engine::basis) fn reset(&mut self, line_cap: usize, nnz_cap: usize) {
        self.starts.clear();
        self.starts.reserve(line_cap.saturating_add(1));
        self.starts.push(0);
        self.indices.clear();
        self.indices.reserve(nnz_cap);
        self.values.clear();
        self.values.reserve(nnz_cap);
    }

    #[must_use]
    pub(in crate::engine::basis) fn line_count(&self) -> u32 {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "push_line validates line count <= u32::MAX"
        )]
        {
            self.starts.len().saturating_sub(1) as u32
        }
    }

    #[must_use]
    pub(in crate::engine::basis) fn nnz(&self) -> usize {
        self.indices.len()
    }

    pub(in crate::engine::basis) fn push_line(&mut self, entries: &[(I, f64)]) -> Result<(), Error>
    where
        I: Copy,
    {
        let _ = u32::try_from(self.starts.len())
            .map_err(|_| CapacityError::u32_overflow(TableKind::Lines, self.starts.len()))?;
        let new_nnz = u32::try_from(self.indices.len().saturating_add(entries.len()))
            .map_err(|_| CapacityError::u32_overflow(TableKind::Nonzeros, usize::MAX))?;
        for &(idx, val) in entries {
            self.indices.push(idx);
            self.values.push(val);
        }
        self.starts.push(new_nnz);
        Ok(())
    }

    #[must_use]
    pub(in crate::engine::basis) fn line(&self, idx: u32) -> Option<(&[I], &[f64])> {
        let i = u32_to_usize(idx);
        let begin = u32_to_usize(*self.starts.get(i)?);
        let end = u32_to_usize(*self.starts.get(i.checked_add(1)?)?);
        Some((self.indices.get(begin..end)?, self.values.get(begin..end)?))
    }
}

#[derive(Clone, Debug)]
pub(in crate::engine::basis) struct PivotState {
    pub(in crate::engine::basis) row_perm: PermPair<LpRow>,
    pub(in crate::engine::basis) col_perm: PermPair<Position>,
    pub(in crate::engine::basis) upper_diag: IndexVec<Position, f64>,
    pub(in crate::engine::basis) upper_diag_inv: IndexVec<Position, f64>,
}

impl Default for PivotState {
    fn default() -> Self {
        Self {
            row_perm: PermPair::default(),
            col_perm: PermPair::default(),
            upper_diag: IndexVec::new(),
            upper_diag_inv: IndexVec::new(),
        }
    }
}

impl PivotState {
    pub(in crate::engine::basis) fn reset(&mut self, dim: usize) -> Result<(), Error> {
        self.row_perm.fwd.clear();
        self.row_perm.inv.clear();
        self.col_perm.fwd.clear();
        self.col_perm.inv.clear();
        self.row_perm.fwd.reserve(dim);
        self.row_perm.inv.reserve(dim);
        self.col_perm.fwd.reserve(dim);
        self.col_perm.inv.reserve(dim);
        for idx in 0..dim {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let _ = self.row_perm.fwd.push(LpRow::new(raw))?;
            let _ = self.row_perm.inv.push(Position::new(raw))?;
            let _ = self.col_perm.fwd.push(Position::new(raw))?;
            let _ = self.col_perm.inv.push(Position::new(raw))?;
        }
        self.upper_diag.clear();
        self.upper_diag.try_fill(dim, 0.0)?;
        self.upper_diag_inv.clear();
        self.upper_diag_inv.try_fill(dim, 0.0)?;
        Ok(())
    }

    pub(in crate::engine::basis) fn record_pivot(
        &mut self,
        step: Position,
        piv_row: LpRow,
        piv_col: Position,
        piv_val: f64,
    ) -> Result<(), Error> {
        let inv_piv = 1.0 / piv_val;
        if !inv_piv.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        *self
            .row_perm
            .fwd
            .get_mut(step)
            .ok_or(Error::DimensionMismatch)? = piv_row;
        *self
            .row_perm
            .inv
            .get_mut(piv_row)
            .ok_or(Error::DimensionMismatch)? = step;
        *self
            .col_perm
            .fwd
            .get_mut(step)
            .ok_or(Error::DimensionMismatch)? = piv_col;
        *self
            .col_perm
            .inv
            .get_mut(piv_col)
            .ok_or(Error::DimensionMismatch)? = step;
        *self
            .upper_diag
            .get_mut(step)
            .ok_or(Error::DimensionMismatch)? = piv_val;
        *self
            .upper_diag_inv
            .get_mut(step)
            .ok_or(Error::DimensionMismatch)? = inv_piv;
        Ok(())
    }

    pub(in crate::engine::basis) fn diag_spread(&self) -> f64 {
        if self.upper_diag.is_empty() {
            return 1.0;
        }
        let mut peak = Peak::ZERO;
        let mut min_val = f64::INFINITY;
        for (_, &val) in self.upper_diag.iter() {
            let mag = val.abs();
            peak.raise(mag);
            min_val = f64_min(min_val, mag);
        }
        if min_val.total_cmp(&0.0).is_le() {
            f64::INFINITY
        } else {
            peak.get() / min_val
        }
    }
}

pub(in crate::engine::basis) fn build_lower_factor(
    dim_u32: u32,
    row_perm_inv: &IndexVec<LpRow, Position>,
    raw_lower: &RawLines<LpRow>,
    mapped: &mut Vec<(Position, f64)>,
) -> Result<LowerFactor, Error> {
    let mut cols = Lines::with_capacity(dim_u32, u32_to_usize(dim_u32), raw_lower.nnz());
    for step_u in 0..dim_u32 {
        mapped.clear();
        if let Some((rows, vals)) = raw_lower.line(step_u) {
            mapped.reserve(rows.len());
            for (&orig_row, &val) in rows.iter().zip(vals) {
                let row_step = row_perm_inv
                    .get(orig_row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                mapped.push((row_step, val));
            }
        }
        let _ = cols.push_line(mapped.iter().copied())?;
    }
    let rows = cols.transpose::<Position>()?;
    Ok(LowerFactor { cols, rows })
}

pub(in crate::engine::basis) fn build_upper_core(
    dim: usize,
    pivots: &PivotState,
    raw_upper: &RawLines<Position>,
    load: &mut LoadScratch,
    spare_upper: &mut Option<PeerMatrix<Position, Position>>,
) -> Result<UpperCore, Error> {
    load.row_counts.clear();
    load.row_counts.resize(dim, 0);
    load.col_counts.clear();
    load.col_counts.resize(dim, 0);

    for step in 0..dim {
        let step_u =
            u32::try_from(step).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
        let (orig_cols, _) = raw_upper.line(step_u).ok_or(Error::DimensionMismatch)?;
        if let Some(rc) = load.row_counts.get_mut(step) {
            *rc = orig_cols.len();
        }
        for &orig_col in orig_cols {
            let col_step = pivots
                .col_perm
                .inv
                .get(orig_col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if let Some(cc) = load.col_counts.get_mut(col_step.index()) {
                *cc = cc.saturating_add(1);
            }
        }
    }

    let mut mat = spare_upper.take().unwrap_or_default();
    mat.reset_with_counts(&load.row_counts, &load.col_counts)?;
    for step in 0..dim {
        let step_u =
            u32::try_from(step).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
        let step_pos = Position::new(step_u);
        let (orig_cols, vals) = raw_upper.line(step_u).ok_or(Error::DimensionMismatch)?;
        for (&orig_col, &val) in orig_cols.iter().zip(vals) {
            let col_step = pivots
                .col_perm
                .inv
                .get(orig_col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            mat.insert_within_cap(step_pos, col_step, val)?;
        }
    }

    let mut order = Vec::with_capacity(dim);
    let mut rank = IndexVec::with_capacity(dim);
    for idx in 0..dim {
        let raw =
            u32::try_from(idx).map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
        order.push(Position::new(raw));
        let _ = rank.push(idx)?;
    }

    Ok(UpperCore {
        mat,
        diag: pivots.upper_diag.clone(),
        diag_inv: pivots.upper_diag_inv.clone(),
        order,
        rank,
    })
}

pub(super) fn run_sparse_pivot(
    work: &mut LuWork,
    piv_row: LpRow,
    piv_col: Position,
    piv_val: f64,
    limits: SchurLimits,
    ops: &mut u64,
) -> Result<(), Error> {
    work.active.take_pivot_row(
        piv_row,
        piv_col,
        &mut work.row_buf,
        &mut work.load.touched_cols,
    )?;
    work.active.take_pivot_col(
        piv_row,
        piv_col,
        &mut work.col_buf,
        &mut work.load.touched_rows,
    )?;
    let inv_piv = 1.0 / piv_val;
    if !inv_piv.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Factorization,
        });
    }
    let row_scale = work
        .row_buf
        .iter()
        .fold(1.0_f64, |acc, &(_, v)| f64_max(acc, v.abs()));
    work.emit_lower.clear();
    let row_len = usize_to_u64(work.row_buf.len());
    let row_flops = row_len.saturating_mul(2);
    for &(row, a_ik) in &work.col_buf {
        let mult = a_ik * inv_piv;
        if !mult.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Factorization,
            });
        }
        if (mult.abs() * row_scale).total_cmp(&limits.zero_tol).is_le() {
            continue;
        }
        work.emit_lower.push((row, mult));
        if !work.row_buf.is_empty() {
            work.active
                .apply_schur_update(row, mult, &work.row_buf, limits)?;
            *ops = ops.saturating_add(row_flops);
        }
    }
    work.raw_lower.push_line(&work.emit_lower)?;
    work.raw_upper.push_line(&work.row_buf)?;
    work.active
        .update_degrees(&work.load.touched_rows, &work.load.touched_cols);
    work.active.flush_dirty_col_max()
}
