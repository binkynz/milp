//! Dense Sherman-Morrison-Woodbury (SMW) complement for columns split out of the sparse
//! barrier normal equations: `W = M_s^{-1} A_d` (computed in batched multi-RHS solves) and
//! `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T` with `d[k]` stored alongside `d_inv[k]`.

use milp_core::clock::RunControl;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::super::standard::StandardForm;
use super::super::symbolic::SymbolicFactor;
use super::solve::{RHS_BATCH, solve_supernodal_batch, solve_supernodal_single};
use super::{CholeskyWork, FactorCtx, FactorParams, FactorStatus};
use crate::error::{Error, charge_factor_flops};

/// Borrowed supernodal factor slices passed into [`DenseSmw::build`].
#[derive(Clone, Copy)]
pub(super) struct FactorSlices<'a> {
    pub(super) l_val: &'a [f64],
    pub(super) d_inv: &'a [f64],
}

/// Dense Sherman-Morrison-Woodbury complement stored in flat row-major/column-major buffers.
#[derive(Clone, Debug)]
pub(super) struct DenseSmw {
    kd: usize,
    dim: usize,
    w_cols: Vec<f64>,
    l_dense: Vec<f64>,
    d: Vec<f64>,
    d_inv: Vec<f64>,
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
            d: vec![1.0; kd],
            d_inv: vec![1.0; kd],
        })
    }

    /// Assembles `W = M_s^{-1} A_d` in batches of up to [`RHS_BATCH`] RHS columns and factors
    /// `C = D_d^{-1} + A_d^T W = L_c D_c L_c^T`.
    pub(super) fn build(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        work: &mut CholeskyWork,
        factor: FactorSlices<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        let FactorParams {
            diag_d,
            pivot_floor,
            ..
        } = params;
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        let (kd, dim) = (self.kd, self.dim);
        if self.w_cols.len() != kd.saturating_mul(dim)
            || self.l_dense.len() != kd.saturating_mul(kd)
            || self.d.len() != kd
            || self.d_inv.len() != kd
        {
            return Err(Error::DimensionMismatch);
        }

        if let Some(singular) = self.solve_w_columns(ctx, diag_d, work, factor, control)? {
            return Ok(singular);
        }
        self.assemble_complement(std_lp, symbolic, diag_d, control)?;
        self.factor_complement(pivot_floor, control)
    }

    fn solve_w_columns(
        &mut self,
        ctx: FactorCtx<'_>,
        diag_d: &[f64],
        work: &mut CholeskyWork,
        factor: FactorSlices<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FactorStatus>, Error> {
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        let FactorSlices { l_val, d_inv } = factor;
        let (kd, dim) = (self.kd, self.dim);
        let dense_cols = symbolic.dense.cols();
        for &col_idx in dense_cols {
            let dj = *diag_d.get(col_idx).ok_or(Error::DimensionMismatch)?;
            if !dj.is_finite() || dj.total_cmp(&0.0).is_le() {
                return Ok(Some(FactorStatus::Singular));
            }
        }
        let solve_flops = usize_to_u64(symbolic.supernodes.panel_nnz().saturating_mul(2).max(dim));
        if kd == 1 || work.batch_tmp.len() != dim {
            for (a, &col_idx) in dense_cols.iter().enumerate() {
                work.smw_rhs.fill(0.0);
                let (rows, vals) = std_lp.col(col_idx)?;
                for (&r, &v) in rows.iter().zip(vals) {
                    *work
                        .smw_rhs
                        .get_mut(r.index())
                        .ok_or(Error::DimensionMismatch)? = v;
                }
                let start = a.saturating_mul(dim);
                let w_col = self
                    .w_cols
                    .get_mut(start..start.saturating_add(dim))
                    .ok_or(Error::DimensionMismatch)?;
                solve_supernodal_single(
                    symbolic,
                    l_val,
                    d_inv,
                    &work.smw_rhs,
                    w_col,
                    &mut work.tmp,
                )?;
                charge_factor_flops(solve_flops, control)?;
            }
            return Ok(None);
        }

        let inv_perm = symbolic.ordering.inv_perm();
        let perm = symbolic.ordering.perm();
        let mut a0 = 0_usize;
        while a0 < kd {
            let active = (kd - a0).min(RHS_BATCH);
            work.batch_tmp.fill([0.0; RHS_BATCH]);
            for lane in 0..active {
                let col_idx = *dense_cols.get(a0 + lane).ok_or(Error::DimensionMismatch)?;
                let (rows, vals) = std_lp.col(col_idx)?;
                for (&r, &v) in rows.iter().zip(vals) {
                    let new_r = *inv_perm.get(r.index()).ok_or(Error::DimensionMismatch)?;
                    if let Some(slot) = work
                        .batch_tmp
                        .get_mut(new_r)
                        .and_then(|arr| arr.get_mut(lane))
                    {
                        *slot = v;
                    }
                }
            }
            solve_supernodal_batch(symbolic, l_val, d_inv, &mut work.batch_tmp, active)?;
            for lane in 0..active {
                let start = (a0 + lane).saturating_mul(dim);
                let w_col = self
                    .w_cols
                    .get_mut(start..start.saturating_add(dim))
                    .ok_or(Error::DimensionMismatch)?;
                scatter_batch_lane(&work.batch_tmp, perm, lane, w_col)?;
            }
            charge_factor_flops(solve_flops.saturating_mul(usize_to_u64(active)), control)?;
            a0 = a0.saturating_add(active);
        }
        Ok(None)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "w_cols, l_dense, and dense column lengths are validated in build"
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
            let da = *diag_d.get(col_a).ok_or(Error::DimensionMismatch)?;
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
        reason = "l_dense, d, and d_inv dimensions validated in build"
    )]
    fn factor_complement(
        &mut self,
        pivot_floor: f64,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        let kd = self.kd;
        let mut num_shifts = 0_usize;
        let mut max_shift = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        let mut flops_acc = 0_u64;

        for j in 0..kd {
            let row_j_start = j * kd;
            let diag_raw = self.l_dense[row_j_start + j];
            let sum = diag_raw
                - dot_weighted_u8(
                    &self.l_dense[row_j_start..row_j_start + j],
                    &self.l_dense[row_j_start..row_j_start + j],
                    &self.d[..j],
                );
            flops_acc = flops_acc.saturating_add(usize_to_u64(j.saturating_mul(3).max(1)));
            if !sum.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            let min_piv = f64_max(pivot_floor, 1e-14 * diag_raw.abs());
            let mut dj = sum;
            if dj.total_cmp(&min_piv).is_le() {
                if min_piv.total_cmp(&0.0).is_le() {
                    return Ok(FactorStatus::Singular);
                }
                num_shifts = num_shifts.saturating_add(1);
                max_shift = f64_max(max_shift, (min_piv - dj).abs());
                dj = min_piv;
            }
            let inv_dj = 1.0 / dj;
            if dj.total_cmp(&0.0).is_le() || !inv_dj.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            self.d[j] = dj;
            self.d_inv[j] = inv_dj;
            min_diag = f64_min(min_diag, dj);
            max_diag = f64_max(max_diag, dj);

            let (upper, lower) = self.l_dense.split_at_mut((j + 1) * kd);
            let row_j = &upper[row_j_start..row_j_start + j];
            let d_prefix = &self.d[..j];
            for row_i in lower.chunks_exact_mut(kd) {
                let acc = row_i[j] - dot_weighted_u8(&row_i[..j], row_j, d_prefix);
                let l_ij = acc * inv_dj;
                if !l_ij.is_finite() {
                    return Ok(FactorStatus::Singular);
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
        Ok(FactorStatus::Ok {
            num_shifts,
            max_shift,
            min_diag,
            max_diag,
        })
    }

    /// Applies the SMW correction `out -= W C^{-1} A_d^T out`.
    #[expect(
        clippy::indexing_slicing,
        reason = "smw buffer lengths and column slices validated once at entry"
    )]
    pub(super) fn apply(
        &self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        out: &mut [f64],
        work: &mut CholeskyWork,
    ) -> Result<(), Error> {
        let (kd, dim) = (self.kd, self.dim);
        if out.len() != dim
            || work.smw_t.len() != kd
            || work.smw_u.len() != kd
            || self.l_dense.len() != kd.saturating_mul(kd)
            || self.w_cols.len() != kd.saturating_mul(dim)
            || self.d_inv.len() != kd
        {
            return Err(Error::DimensionMismatch);
        }
        for (a, &col_idx) in symbolic.dense.cols().iter().enumerate() {
            let (rows, vals) = std_lp.col(col_idx)?;
            let mut acc = 0.0_f64;
            for (&r, &v) in rows.iter().zip(vals) {
                acc += v * out[r.index()];
            }
            work.smw_t[a] = acc;
        }
        for i in 0..kd {
            let row_i = &self.l_dense[i * kd..i * kd + i];
            work.smw_u[i] = work.smw_t[i] - dot_u8(row_i, &work.smw_u[..i]);
        }
        for (u, &inv_d) in work.smw_u.iter_mut().zip(&self.d_inv) {
            *u *= inv_d;
        }
        for i in (0..kd).rev() {
            let mut acc = work.smw_u[i];
            for k in i + 1..kd {
                acc -= self.l_dense[k * kd + i] * work.smw_u[k];
            }
            work.smw_u[i] = acc;
        }
        for a in 0..kd {
            let ua = work.smw_u[a];
            if ua.total_cmp(&0.0).is_eq() {
                continue;
            }
            sub_rank1_u8(out, &self.w_cols[a * dim..(a + 1) * dim], ua);
        }
        Ok(())
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "perm values validated against w_col.len()"
)]
fn scatter_batch_lane(
    batch: &[[f64; RHS_BATCH]],
    perm: &[usize],
    lane: usize,
    w_col: &mut [f64],
) -> Result<(), Error> {
    if batch.len() != perm.len() || perm.len() != w_col.len() || lane >= RHS_BATCH {
        return Err(Error::DimensionMismatch);
    }
    for (arr, &old_i) in batch.iter().zip(perm) {
        *w_col.get_mut(old_i).ok_or(Error::DimensionMismatch)? = arr[lane];
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "loop bound is min length across all three slices"
)]
#[inline]
fn dot_weighted_u8(lhs: &[f64], rhs: &[f64], diag: &[f64]) -> f64 {
    let len = lhs.len().min(rhs.len()).min(diag.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut idx = 0_usize;
    while idx + 8 <= len {
        s0 += (lhs[idx] * rhs[idx]) * diag[idx] + (lhs[idx + 4] * rhs[idx + 4]) * diag[idx + 4];
        s1 += (lhs[idx + 1] * rhs[idx + 1]) * diag[idx + 1]
            + (lhs[idx + 5] * rhs[idx + 5]) * diag[idx + 5];
        s2 += (lhs[idx + 2] * rhs[idx + 2]) * diag[idx + 2]
            + (lhs[idx + 6] * rhs[idx + 6]) * diag[idx + 6];
        s3 += (lhs[idx + 3] * rhs[idx + 3]) * diag[idx + 3]
            + (lhs[idx + 7] * rhs[idx + 7]) * diag[idx + 7];
        idx += 8;
    }
    while idx < len {
        s0 += (lhs[idx] * rhs[idx]) * diag[idx];
        idx += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[expect(
    clippy::indexing_slicing,
    reason = "loop bound is min(a.len(), b.len())"
)]
#[inline]
fn dot_u8(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let mut i = 0_usize;
    while i + 8 <= n {
        s0 += a[i] * b[i] + a[i + 4] * b[i + 4];
        s1 += a[i + 1] * b[i + 1] + a[i + 5] * b[i + 5];
        s2 += a[i + 2] * b[i + 2] + a[i + 6] * b[i + 6];
        s3 += a[i + 3] * b[i + 3] + a[i + 7] * b[i + 7];
        i += 8;
    }
    while i < n {
        s0 += a[i] * b[i];
        i += 1;
    }
    (s0 + s1) + (s2 + s3)
}

#[expect(
    clippy::indexing_slicing,
    reason = "loop bound is min(dst.len(), src.len())"
)]
#[inline]
fn sub_rank1_u8(dst: &mut [f64], src: &[f64], alpha: f64) {
    let n = dst.len().min(src.len());
    let mut i = 0_usize;
    while i + 8 <= n {
        dst[i] -= src[i] * alpha;
        dst[i + 1] -= src[i + 1] * alpha;
        dst[i + 2] -= src[i + 2] * alpha;
        dst[i + 3] -= src[i + 3] * alpha;
        dst[i + 4] -= src[i + 4] * alpha;
        dst[i + 5] -= src[i + 5] * alpha;
        dst[i + 6] -= src[i + 6] * alpha;
        dst[i + 7] -= src[i + 7] * alpha;
        i += 8;
    }
    while i < n {
        dst[i] -= src[i] * alpha;
        i += 1;
    }
}
