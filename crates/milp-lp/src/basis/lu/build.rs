//! Reusable raw elimination scratch lines and finalization helpers converting them into
//! `LowerFactor` and `UpperCore`.

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::index::{CapacityError, IndexVec, PackedOpt, TableKind};
use milp_core::kernel::KernelDispatch;
use milp_core::sparse::{Lines, PeerMatrix};
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, u32_to_usize, usize_to_u64};

use super::super::types::{ElimRank, LuStep, PivotDiag, RawLines};
use super::active::SchurLimits;
use super::{Factorization, LowerFactor, LuWork, PermPair, UpperCore};
use crate::error::Error;
use crate::lp::{Position, charge_factor_flops};

const STACK_IDX_CAP: usize = 64;

pub(crate) fn sparse_axpy_steps(
    kd: KernelDispatch,
    work: &mut IndexVec<LuStep, f64>,
    steps: &[LuStep],
    mults: &[f64],
    val: f64,
    idx_buf: &mut Vec<usize>,
) -> Result<(), Error> {
    if steps.is_empty() {
        return Ok(());
    }
    let ok = if steps.len() <= STACK_IDX_CAP {
        let mut stack = [0_usize; STACK_IDX_CAP];
        if let Some(dst) = stack.get_mut(..steps.len()) {
            for (slot, &step) in dst.iter_mut().zip(steps) {
                *slot = step.index();
            }
            kd.sparse_axpy_sub_checked(work.as_mut_slice(), dst, mults, val)
        } else {
            false
        }
    } else {
        idx_buf.clear();
        idx_buf.extend(steps.iter().map(|s| s.index()));
        kd.sparse_axpy_sub_checked(work.as_mut_slice(), idx_buf, mults, val)
    };
    if ok {
        Ok(())
    } else {
        Err(Error::DimensionMismatch)
    }
}

pub(crate) trait Adjacency {
    fn slot(&self, step: LuStep) -> Option<(&[LuStep], &[f64])>;
}

impl Adjacency for Lines<LuStep, f64> {
    fn slot(&self, step: LuStep) -> Option<(&[LuStep], &[f64])> {
        self.line(step.get())
    }
}

pub(crate) struct UpperCols<'a>(pub(crate) &'a PeerMatrix<LuStep, LuStep, f64>);
pub(crate) struct UpperRows<'a>(pub(crate) &'a PeerMatrix<LuStep, LuStep, f64>);

impl Adjacency for UpperCols<'_> {
    fn slot(&self, step: LuStep) -> Option<(&[LuStep], &[f64])> {
        self.0.col_entries(step)
    }
}

impl Adjacency for UpperRows<'_> {
    fn slot(&self, step: LuStep) -> Option<(&[LuStep], &[f64])> {
        self.0.row_entries(step)
    }
}

/// Reusable probe buffers for [`Factorization::check_probe_residual`].
pub(super) struct ProbeBufs<'a> {
    pub(super) probe: &'a mut IndexVec<LuStep, f64>,
    pub(super) resid: &'a mut Vec<f64>,
}

impl Factorization {
    pub(crate) fn sweep_lower(
        &self,
        work: &mut IndexVec<LuStep, f64>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let kd = KernelDispatch::new();
        let dim = self.dim();
        for idx in 0..dim {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let step = LuStep::new(raw);
            let val = work.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if val == 0.0 {
                continue;
            }
            let (rows, mults) = self
                .core
                .lower
                .by_col()
                .line(raw)
                .ok_or(Error::DimensionMismatch)?;
            sparse_axpy_steps(kd, work, rows, mults, val, idx_buf)?;
        }
        Ok(())
    }

    pub(crate) fn sweep_upper(
        &self,
        work: &mut IndexVec<LuStep, f64>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let kd = KernelDispatch::new();
        let u_cols = UpperCols(&self.upper.mat);
        for &entry in self.upper.order.iter().rev() {
            if let Some(step) = entry.get() {
                self.sweep_pivot(kd, step, &u_cols, work, idx_buf)?;
            }
        }
        Ok(())
    }

    pub(crate) fn sweep_pivot(
        &self,
        kd: KernelDispatch,
        step: LuStep,
        edges: &impl Adjacency,
        work: &mut IndexVec<LuStep, f64>,
        idx_buf: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let slot_val = work.get_mut(step).ok_or(Error::DimensionMismatch)?;
        if *slot_val == 0.0 {
            return Ok(());
        }
        *slot_val *= self
            .upper
            .diag
            .get(step)
            .copied()
            .ok_or(Error::DimensionMismatch)?
            .inv();
        let val = *slot_val;
        let (others, mults) = edges.slot(step).ok_or(Error::DimensionMismatch)?;
        sparse_axpy_steps(kd, work, others, mults, val, idx_buf)
    }

    /// Checks whether a freshly factored matrix's residual on a deterministic probe vector stays
    /// within tolerance, avoiding unnecessary Markowitz re-factorizations on well-behaved
    /// ill-conditioned bases.
    pub(super) fn check_probe_residual(
        &self,
        dim: usize,
        basis_cols: &RawLines<LpRow>,
        max_initial: f64,
        bufs: ProbeBufs<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let ProbeBufs { probe, resid } = bufs;
        if dim == 0 {
            return Ok(true);
        }
        if probe.len() == dim {
            probe.fill(dim, 0.0);
        } else {
            probe.try_fill(dim, 0.0)?;
        }
        resid.clear();
        resid.resize(dim, 0.0);
        for r in 0..dim {
            let sign = if (r & 1) == 0 { 1.0 } else { -1.0 };
            if let Some(slot) = resid.get_mut(r) {
                *slot = -sign;
            }
            let inv_raw = self
                .core
                .row_perm
                .inv
                .get(LpRow::new(u32::try_from(r).map_err(|_| {
                    CapacityError::u32_overflow(TableKind::Rows, r)
                })?))
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *probe.get_mut(inv_raw).ok_or(Error::DimensionMismatch)? = sign;
        }
        let mut idx_buf = Vec::new();
        self.sweep_lower(probe, &mut idx_buf)?;
        for eta in self.etas.iter() {
            eta.apply_forward(probe);
        }
        self.sweep_upper(probe, &mut idx_buf)?;
        let mut probe_flops = usize_to_u64(self.current_nnz().saturating_mul(2).max(dim));
        let mut x_norm = 0.0_f64;
        for col_u in 0..basis_cols.line_count() {
            let pos = Position::new(col_u);
            let step = self
                .core
                .col_perm
                .inv
                .get(pos)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let xv = probe.get(step).copied().ok_or(Error::DimensionMismatch)?;
            if !xv.is_finite() {
                charge_factor_flops(probe_flops, control)?;
                return Ok(false);
            }
            x_norm = f64_max(x_norm, xv.abs());
            if let Some((rows, vals)) = basis_cols.line(col_u) {
                probe_flops =
                    probe_flops.saturating_add(usize_to_u64(rows.len().saturating_mul(2)));
                for (&row, &val) in rows.iter().zip(vals) {
                    if let Some(slot) = resid.get_mut(row.index()) {
                        *slot += val * xv;
                    }
                }
            }
        }
        let mut r_norm = 0.0_f64;
        for &rv in resid.iter() {
            if !rv.is_finite() {
                charge_factor_flops(probe_flops, control)?;
                return Ok(false);
            }
            r_norm = f64_max(r_norm, rv.abs());
        }
        charge_factor_flops(probe_flops, control)?;
        let tol = 1e-7 * f64_max(1.0, max_initial * x_norm);
        Ok(r_norm.total_cmp(&tol).is_le())
    }
}

#[derive(Clone, Debug)]
pub(crate) struct PivotState {
    pub(super) row_perm: PermPair<LpRow>,
    pub(super) col_perm: PermPair<Position>,
    pub(super) upper_diag: IndexVec<LuStep, PivotDiag>,
}

impl Default for PivotState {
    fn default() -> Self {
        Self {
            row_perm: PermPair::default(),
            col_perm: PermPair::default(),
            upper_diag: IndexVec::new(),
        }
    }
}

impl PivotState {
    pub(super) fn reset(&mut self, dim: usize) -> Result<(), Error> {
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
            let _ = self.row_perm.inv.push(LuStep::new(raw))?;
            let _ = self.col_perm.fwd.push(Position::new(raw))?;
            let _ = self.col_perm.inv.push(LuStep::new(raw))?;
        }
        self.upper_diag.clear();
        self.upper_diag.try_fill(dim, PivotDiag::default())?;
        Ok(())
    }

    pub(super) fn record_pivot(
        &mut self,
        step: LuStep,
        piv_row: LpRow,
        piv_col: Position,
        piv_val: f64,
    ) -> Result<(), Error> {
        let diag = PivotDiag::new(piv_val)?;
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
            .ok_or(Error::DimensionMismatch)? = diag;
        Ok(())
    }

    pub(super) fn diag_spread(&self) -> f64 {
        if self.upper_diag.is_empty() {
            return 1.0;
        }
        let mut peak = Peak::ZERO;
        let mut min_val = f64::INFINITY;
        for (_, &diag) in self.upper_diag.iter() {
            let mag = diag.val().abs();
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

impl LuWork {
    pub(super) fn build_lower_factor(&mut self, dim_u32: u32) -> Result<LowerFactor, Error> {
        let mut cols = Lines::with_capacity(dim_u32, u32_to_usize(dim_u32), self.raw_lower.nnz());
        for step_u in 0..dim_u32 {
            self.mapped_lower.clear();
            if let Some((rows, vals)) = self.raw_lower.line(step_u) {
                self.mapped_lower.reserve(rows.len());
                for (&orig_row, &val) in rows.iter().zip(vals) {
                    let row_step = self
                        .pivots
                        .row_perm
                        .inv
                        .get(orig_row)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    self.mapped_lower.push((row_step, val));
                }
            }
            let _ = cols.push_line(self.mapped_lower.iter().copied())?;
        }
        LowerFactor::from_columns(cols).map_err(Into::into)
    }

    pub(super) fn build_upper_core(&mut self, dim: usize) -> Result<UpperCore, Error> {
        self.load.row_counts.clear();
        self.load.row_counts.resize(dim, 0);
        self.load.col_counts.clear();
        self.load.col_counts.resize(dim, 0);

        for step in 0..dim {
            let step_u = u32::try_from(step)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
            let (orig_cols, _) = self
                .raw_upper
                .line(step_u)
                .ok_or(Error::DimensionMismatch)?;
            if let Some(rc) = self.load.row_counts.get_mut(step) {
                *rc = orig_cols.len();
            }
            for &orig_col in orig_cols {
                let col_step = self
                    .pivots
                    .col_perm
                    .inv
                    .get(orig_col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                if let Some(cc) = self.load.col_counts.get_mut(col_step.index()) {
                    *cc = cc.saturating_add(1);
                }
            }
        }

        let mut mat = self.spare_upper.take().unwrap_or_default();
        mat.reset_with_counts(&self.load.row_counts, &self.load.col_counts)?;
        for step in 0..dim {
            let step_u = u32::try_from(step)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, step))?;
            let step_id = LuStep::new(step_u);
            let (orig_cols, vals) = self
                .raw_upper
                .line(step_u)
                .ok_or(Error::DimensionMismatch)?;
            for (&orig_col, &val) in orig_cols.iter().zip(vals) {
                let col_step = self
                    .pivots
                    .col_perm
                    .inv
                    .get(orig_col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                mat.insert_within_cap(step_id, col_step, val)?;
            }
        }

        let mut order = Vec::with_capacity(dim);
        let mut rank = IndexVec::with_capacity(dim);
        for idx in 0..dim {
            let raw = u32::try_from(idx)
                .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            let packed = PackedOpt::some(LuStep::new(raw))
                .ok_or_else(|| CapacityError::u32_overflow(TableKind::Rows, idx))?;
            order.push(packed);
            let _ = rank.push(ElimRank::new(raw))?;
        }

        Ok(UpperCore {
            mat,
            diag: self.pivots.upper_diag.clone(),
            order,
            rank,
        })
    }

    pub(super) fn run_sparse_pivot(
        &mut self,
        piv_row: LpRow,
        piv_col: Position,
        piv_val: f64,
        limits: SchurLimits,
        ops: &mut u64,
    ) -> Result<(), Error> {
        self.active.take_pivot_row(
            piv_row,
            piv_col,
            &mut self.row_buf,
            &mut self.load.touched_cols,
        )?;
        self.active.take_pivot_col(
            piv_row,
            piv_col,
            &mut self.col_buf,
            &mut self.load.touched_rows,
        )?;
        let inv_piv = PivotDiag::new(piv_val)?.inv();
        let row_scale = self
            .row_buf
            .iter()
            .fold(1.0_f64, |acc, &(_, v)| f64_max(acc, v.abs()));
        self.emit_lower.clear();
        let row_len = usize_to_u64(self.row_buf.len());
        let row_flops = row_len.saturating_mul(2);
        for &(row, a_ik) in &self.col_buf {
            let mult = a_ik * inv_piv;
            if !mult.is_finite() {
                return Err(crate::error::Error::NumericalFailure {
                    stage: crate::error::Stage::Factorization,
                });
            }
            if (mult.abs() * row_scale).total_cmp(&limits.zero_tol).is_le() {
                continue;
            }
            self.emit_lower.push((row, mult));
            if !self.row_buf.is_empty() {
                self.active
                    .apply_schur_update(row, mult, &self.row_buf, limits)?;
                *ops = ops.saturating_add(row_flops);
            }
        }
        self.raw_lower.push_line(&self.emit_lower)?;
        self.raw_upper.push_line(&self.row_buf)?;
        self.active
            .update_degrees(&self.load.touched_rows, &self.load.touched_cols);
        self.active.flush_dirty_col_max()
    }
}
