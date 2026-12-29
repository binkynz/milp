//! Dense Sherman-Morrison-Woodbury (SMW) complement for columns split out of the sparse
//! barrier normal equations: `W = M_s^{-1} A_d` (computed in batched multi-RHS solves) and
//! `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T` with `d[k]` stored alongside `d_inv[k]`.

use milp_core::clock::RunControl;
use milp_core::index::{IndexVec, TableKind};
use milp_core::kernel::{self, KernelDispatch};
use milp_core::util::{f64_max, usize_to_u64};

use super::super::ordering::DenseColIdx;
use super::super::standard::StandardForm;
use super::super::supernode::FactorStats;
use super::super::symbolic::SymbolicFactor;
use super::{
    CholeskyWork, FactorCtx, FactorParams, RHS_BATCH, solve_supernodal_batch,
    solve_supernodal_single,
};
use crate::error::Error;
use crate::lp::charge_factor_flops;

/// Borrowed supernodal factor slices passed into [`DenseSmw::build`].
#[derive(Clone, Copy)]
pub(super) struct FactorSlices<'a> {
    pub(super) l_val: &'a [f64],
    pub(super) d_inv: &'a [f64],
    pub(super) kd: KernelDispatch,
}

/// Dense Sherman-Morrison-Woodbury complement stored in flat row-major/column-major buffers.
#[derive(Clone, Debug)]
pub(super) struct DenseSmw {
    kd: usize,
    dim: usize,
    w_cols: Vec<f64>,
    l_dense: Vec<f64>,
    d: IndexVec<DenseColIdx, f64>,
    d_inv: IndexVec<DenseColIdx, f64>,
}

impl DenseSmw {
    /// Allocates SMW buffers when `symbolic.dense.cols` is non-empty.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Option<Self> {
        let kd = symbolic.dense.cols().len();
        let dim = symbolic.dim;
        (kd > 0).then(|| Self {
            kd,
            dim,
            w_cols: vec![0.0; kd.saturating_mul(dim)],
            l_dense: vec![0.0; kd.saturating_mul(kd)],
            d: IndexVec::constant(kd, 1.0),
            d_inv: IndexVec::constant(kd, 1.0),
        })
    }

    /// Assembles `W = M_s^{-1} A_d` in batches of up to [`RHS_BATCH`] RHS columns and factors
    /// `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T`.
    ///
    /// Returns `Ok(None)` when singular.
    pub(super) fn build(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        work: &mut CholeskyWork,
        factor: FactorSlices<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FactorStats>, Error> {
        let FactorParams {
            diag_d,
            pivot_floor,
            ..
        } = params;
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        debug_assert_eq!(self.w_cols.len(), self.kd.saturating_mul(self.dim));
        debug_assert_eq!(self.l_dense.len(), self.kd.saturating_mul(self.kd));
        debug_assert_eq!(self.d.len(), self.kd);
        debug_assert_eq!(self.d_inv.len(), self.kd);

        if !self.solve_w_columns(ctx, diag_d, work, factor, control)? {
            return Ok(None);
        }
        self.assemble_complement(std_lp, symbolic, diag_d, control)?;
        self.factor_complement(pivot_floor.get(), factor.kd, control)
    }

    fn solve_w_columns(
        &mut self,
        ctx: FactorCtx<'_>,
        diag_d: &[f64],
        work: &mut CholeskyWork,
        factor: FactorSlices<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        let FactorSlices {
            l_val,
            d_inv,
            kd: kd_disp,
        } = factor;
        let (kd, dim) = (self.kd, self.dim);
        let dense_cols = symbolic.dense.cols();
        for &std_col in dense_cols {
            let dj = *diag_d
                .get(std_col.index())
                .ok_or(Error::DimensionMismatch)?;
            if !dj.is_finite() || dj.total_cmp(&0.0).is_le() {
                return Ok(false);
            }
        }
        let solve_flops = usize_to_u64(symbolic.supernodes.panel_nnz().saturating_mul(2).max(dim));
        let kd_u32 = TableKind::Columns.check_u32(kd)?;
        if kd == 1 || work.batch_tmp.len() != dim {
            for a in 0..kd_u32 {
                let d_idx = DenseColIdx::new(a);
                let std_col = symbolic.dense.col(d_idx).ok_or(Error::DimensionMismatch)?;
                work.smw_rhs.fill(0.0);
                let (rows, vals) = std_lp.col(std_col)?;
                for (&r, &v) in rows.iter().zip(vals) {
                    *work
                        .smw_rhs
                        .get_mut(r.index())
                        .ok_or(Error::DimensionMismatch)? = v;
                }
                let start = d_idx.index().saturating_mul(dim);
                let w_col = self
                    .w_cols
                    .get_mut(start..start.saturating_add(dim))
                    .ok_or(Error::DimensionMismatch)?;
                solve_supernodal_single(symbolic, factor, &work.smw_rhs, w_col, &mut work.tmp)?;
                charge_factor_flops(solve_flops, control)?;
            }
            return Ok(true);
        }

        let inv_perm = symbolic.ordering.inv_perm();
        let perm_raw: Vec<usize> = symbolic
            .ordering
            .perm()
            .as_slice()
            .iter()
            .map(|r| r.index())
            .collect();
        let mut a0 = 0_usize;
        while a0 < kd {
            let active = (kd - a0).min(RHS_BATCH);
            work.batch_tmp.fill([0.0; RHS_BATCH]);
            for lane in 0..active {
                let std_col = *dense_cols.get(a0 + lane).ok_or(Error::DimensionMismatch)?;
                let (rows, vals) = std_lp.col(std_col)?;
                for (&r, &v) in rows.iter().zip(vals) {
                    let new_r = inv_perm.get(r).ok_or(Error::DimensionMismatch)?.index();
                    if let Some(slot) = work
                        .batch_tmp
                        .get_mut(new_r)
                        .and_then(|arr| arr.get_mut(lane))
                    {
                        *slot = v;
                    }
                }
            }
            solve_supernodal_batch(symbolic, l_val, d_inv, &mut work.batch_tmp, active, kd_disp)?;
            for lane in 0..active {
                let start = (a0 + lane).saturating_mul(dim);
                let w_col = self
                    .w_cols
                    .get_mut(start..start.saturating_add(dim))
                    .ok_or(Error::DimensionMismatch)?;
                if !kernel::scatter_batch_lane(&work.batch_tmp, &perm_raw, lane, w_col) {
                    return Err(Error::DimensionMismatch);
                }
            }
            charge_factor_flops(solve_flops.saturating_mul(usize_to_u64(active)), control)?;
            a0 = a0.saturating_add(active);
        }
        Ok(true)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "w_cols, l_dense, and dense column lengths are guaranteed by DenseSmw::new"
    )]
    fn assemble_complement(
        &mut self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        diag_d: &[f64],
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let (kd, dim) = (self.kd, self.dim);
        self.l_dense.fill(0.0);
        let mut flops_acc = 0_u64;
        for (a, &col_a) in symbolic.dense.cols().iter().enumerate() {
            let da = *diag_d.get(col_a.index()).ok_or(Error::DimensionMismatch)?;
            let (rows_a, vals_a) = std_lp.col(col_a)?;
            let row_flops = usize_to_u64(rows_a.len().saturating_mul(2).max(1));
            let row_dst = &mut self.l_dense[a * kd..(a + 1) * kd];
            for (b, slot) in row_dst[..=a].iter_mut().enumerate() {
                let w_b = &self.w_cols[b * dim..(b + 1) * dim];
                let mut acc = if a == b { 1.0 / da } else { 0.0 };
                for (&r, &va) in rows_a.iter().zip(vals_a) {
                    acc += va * w_b[r.index()];
                }
                *slot = acc;
                flops_acc = flops_acc.saturating_add(row_flops);
            }
            if flops_acc >= 8192 {
                let charge = flops_acc;
                flops_acc = 0;
                charge_factor_flops(charge, control)?;
            }
        }
        charge_factor_flops(flops_acc, control)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "l_dense, d, and d_inv dimensions guaranteed by DenseSmw::new"
    )]
    fn factor_complement(
        &mut self,
        pivot_floor: f64,
        kd_disp: KernelDispatch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FactorStats>, Error> {
        let kd = self.kd;
        let mut stats = FactorStats::new();
        let mut flops_acc = 0_u64;

        for j in 0..kd {
            let row_j_start = j * kd;
            let diag_raw = self.l_dense[row_j_start + j];
            let sum = diag_raw
                - kd_disp.dot_weighted_det(
                    &self.l_dense[row_j_start..row_j_start + j],
                    &self.l_dense[row_j_start..row_j_start + j],
                    &self.d.as_slice()[..j],
                );
            flops_acc = flops_acc.saturating_add(usize_to_u64(j.saturating_mul(3).max(1)));
            if !sum.is_finite() {
                return Ok(None);
            }
            let min_piv = f64_max(pivot_floor, 1e-14 * diag_raw.abs());
            let mut dj = sum;
            if dj.total_cmp(&min_piv).is_le() {
                if min_piv.total_cmp(&0.0).is_le() {
                    return Ok(None);
                }
                stats.record_shift((min_piv - dj).abs());
                dj = min_piv;
            }
            let inv_dj = 1.0 / dj;
            if dj.total_cmp(&0.0).is_le() || !inv_dj.is_finite() {
                return Ok(None);
            }
            let d_key = DenseColIdx::new(TableKind::Columns.check_u32(j)?);
            *self.d.get_mut(d_key).ok_or(Error::DimensionMismatch)? = dj;
            *self.d_inv.get_mut(d_key).ok_or(Error::DimensionMismatch)? = inv_dj;
            stats.record_diag(dj);

            let (upper, lower) = self.l_dense.split_at_mut((j + 1) * kd);
            let row_j = &upper[row_j_start..row_j_start + j];
            let d_prefix = &self.d.as_slice()[..j];
            for row_i in lower.chunks_exact_mut(kd) {
                let acc = row_i[j] - kd_disp.dot_weighted_det(&row_i[..j], row_j, d_prefix);
                let l_ij = acc * inv_dj;
                if !l_ij.is_finite() {
                    return Ok(None);
                }
                row_i[j] = l_ij;
                flops_acc =
                    flops_acc.saturating_add(usize_to_u64(j.saturating_mul(3).saturating_add(1)));
            }
            if flops_acc >= 8192 {
                let charge = flops_acc;
                flops_acc = 0;
                charge_factor_flops(charge, control)?;
            }
        }
        charge_factor_flops(flops_acc, control)?;
        Ok(Some(stats))
    }

    /// Applies the SMW correction `out -= W C^{-1} A_d^T out` with contiguous row-major `L^T`
    /// backward substitution.
    #[expect(
        clippy::indexing_slicing,
        reason = "internal DenseSmw and work buffer lengths match symbolic dimensions"
    )]
    pub(super) fn apply(
        &self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        out: &mut [f64],
        work: &mut CholeskyWork,
        kd_disp: KernelDispatch,
    ) -> Result<(), Error> {
        let (kd, dim) = (self.kd, self.dim);
        debug_assert_eq!(self.l_dense.len(), kd.saturating_mul(kd));
        debug_assert_eq!(self.w_cols.len(), kd.saturating_mul(dim));
        debug_assert_eq!(self.d_inv.len(), kd);
        debug_assert_eq!(work.smw_t.len(), kd);
        debug_assert_eq!(work.smw_u.len(), kd);
        if out.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let smw_t = work.smw_t.as_mut_slice();
        let smw_u = work.smw_u.as_mut_slice();
        for (a, &std_col) in symbolic.dense.cols().iter().enumerate() {
            let (rows, vals) = std_lp.col(std_col)?;
            let mut acc = 0.0_f64;
            for (&r, &v) in rows.iter().zip(vals) {
                acc += v * out[r.index()];
            }
            smw_t[a] = acc;
        }
        for i in 0..kd {
            let row_i = &self.l_dense[i * kd..i * kd + i];
            smw_u[i] = smw_t[i] - kd_disp.dot_det(row_i, &smw_u[..i]);
        }
        for (u, &inv_d) in smw_u.iter_mut().zip(self.d_inv.as_slice()) {
            *u *= inv_d;
        }
        // Contiguous row-major L^T backward substitution: u[0..k] -= L[k, 0..k] * u[k].
        for k in (0..kd).rev() {
            let uk = smw_u[k];
            if uk.total_cmp(&0.0).is_ne() {
                let row_k = &self.l_dense[k * kd..k * kd + k];
                kd_disp.axpy_sub(&mut smw_u[..k], row_k, uk);
            }
        }
        for (a, &ua) in smw_u.iter().enumerate().take(kd) {
            if ua.total_cmp(&0.0).is_eq() {
                continue;
            }
            kd_disp.axpy_sub(out, &self.w_cols[a * dim..(a + 1) * dim], ua);
        }
        Ok(())
    }
}
