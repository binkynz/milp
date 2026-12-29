//! Sparse left-looking supernodal `LDL^T` numeric factorization with single-pass lower-triangle
//! `A_s D_s A_s^T + reg_d I` assembly, explicit pivot-shift accounting, and dense
//! Sherman-Morrison-Woodbury (SMW) updates delegated to [`smw::DenseSmw`].
//!
//! Iterative refinement is deliberately kept out of this module so the outer HSD step owns a
//! single KKT refinement layer without redundant nested solves.

mod assemble;
mod smw;

use milp_core::clock::RunControl;
use milp_core::util::{f64_max, f64_min};

use self::smw::{DenseSmw, FactorSlices};
use super::standard::StandardForm;
use super::supernode::{PanelPivotCfg, factor_panel_ldlt};
use super::symbolic::SymbolicFactor;
use crate::error::{Error, FACTOR_CHARGE_FLUSH_FLOPS, charge_factor_flops};

/// Shared immutable standard-form and symbolic-factor context across barrier Cholesky calls.
#[derive(Clone, Copy)]
pub(super) struct FactorCtx<'a> {
    pub(super) std_lp: &'a StandardForm,
    pub(super) symbolic: &'a SymbolicFactor,
}

/// Shared numeric parameters for sparse `LDL^T` and dense SMW factorization.
#[derive(Clone, Copy)]
pub(super) struct FactorParams<'a> {
    pub(super) diag_d: &'a [f64],
    pub(super) reg_d: f64,
    pub(super) pivot_floor: f64,
}

/// Non-cloneable numeric `LDL^T` solver pairing factor storage with its reusable scratch buffers.
#[derive(Debug)]
pub(super) struct CholeskySolver {
    numeric: NumericFactor,
    work: CholeskyWork,
}

impl CholeskySolver {
    /// Allocates numeric storage and scratch buffers matching `symbolic`.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Self {
        Self {
            numeric: NumericFactor::new(symbolic),
            work: CholeskyWork::new(symbolic),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and optional dense SMW complement).
    pub(super) fn factorize(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        self.numeric.factorize(ctx, params, &mut self.work, control)
    }

    /// Solves the factorized normal equations using the paired scratch buffers.
    pub(super) fn solve(
        &mut self,
        ctx: FactorCtx<'_>,
        rhs: &[f64],
        sol: &mut [f64],
    ) -> Result<(), Error> {
        self.numeric
            .solve(ctx.std_lp, ctx.symbolic, rhs, sol, &mut self.work)
    }

    #[cfg(test)]
    pub(super) fn row_map_is_clear(&self) -> bool {
        self.work.row_map.iter().all(|&v| v == usize::MAX)
    }
}

/// Outcome metadata returned by numeric `LDL^T` + SMW factorization.
#[derive(Clone, Copy, Debug)]
pub(super) enum FactorStatus {
    /// Factorization completed; shifts are reported explicitly for outer regularization control.
    Ok {
        /// Number of sparse or dense pivots clamped/shifted above zero.
        num_shifts: usize,
        /// Largest diagonal shift applied during factorization.
        max_shift: f64,
        /// Smallest post-shift pivot diagonal observed.
        min_diag: f64,
        /// Largest post-shift pivot diagonal observed.
        max_diag: f64,
    },
    /// Non-finite entry or unrecoverable zero pivot encountered.
    Singular,
}

/// Reusable scratch buffers separated from [`NumericFactor`] state.
#[derive(Clone, Debug)]
struct CholeskyWork {
    tmp: Vec<f64>,
    row_map: Vec<usize>,
    sup_head: Vec<usize>,
    sup_next: Vec<usize>,
    sup_pos: Vec<usize>,
    col_head: Vec<usize>,
    col_next: Vec<usize>,
    col_pos: Vec<usize>,
    diag_orig: Vec<f64>,
    scaled_col: Vec<f64>,
    upd_map: Vec<usize>,
    upd_cols: Vec<usize>,
    upd_col: Vec<f64>,
    smw_rhs: Vec<f64>,
    smw_t: Vec<f64>,
    smw_u: Vec<f64>,
    batch_tmp: Vec<[f64; RHS_BATCH]>,
}

impl CholeskyWork {
    /// Allocates reusable scratch sized for `symbolic`.
    #[must_use]
    fn new(symbolic: &SymbolicFactor) -> Self {
        let dim = symbolic.dim;
        let n_sup = symbolic.supernodes.count();
        let n_cols = symbolic.sparse_col_ptr.len().saturating_sub(1);
        let kd = symbolic.dense.cols().len();
        let max_w = symbolic.supernodes.max_width;
        let max_ld = symbolic.supernodes.max_ld;
        let max_off = symbolic.supernodes.max_off_rows;
        Self {
            tmp: vec![0.0; dim],
            row_map: vec![usize::MAX; dim],
            sup_head: vec![usize::MAX; n_sup],
            sup_next: vec![usize::MAX; n_sup],
            sup_pos: vec![0; n_sup],
            col_head: vec![usize::MAX; n_sup],
            col_next: vec![usize::MAX; n_cols],
            col_pos: vec![0; n_cols],
            diag_orig: vec![0.0; max_w],
            scaled_col: vec![0.0; max_w],
            upd_map: vec![0; max_off],
            upd_cols: vec![0; max_w],
            upd_col: vec![0.0; max_ld],
            smw_rhs: vec![0.0; dim],
            smw_t: vec![0.0; kd],
            smw_u: vec![0.0; kd],
            batch_tmp: if kd >= 2 {
                vec![[0.0; RHS_BATCH]; dim]
            } else {
                Vec::new()
            },
        }
    }
}

/// Numeric supernodal `LDL^T` factor and optional dense SMW complement.
#[derive(Clone, Debug)]
struct NumericFactor {
    l_val: Vec<f64>,
    d: Vec<f64>,
    d_inv: Vec<f64>,
    smw: Option<DenseSmw>,
}

impl NumericFactor {
    /// Allocates storage matching `symbolic` once before the IPM loop begins.
    #[must_use]
    fn new(symbolic: &SymbolicFactor) -> Self {
        let dim = symbolic.dim;
        Self {
            l_val: vec![0.0; symbolic.supernodes.panel_nnz()],
            d: vec![1.0; dim],
            d_inv: vec![1.0; dim],
            smw: DenseSmw::new(symbolic),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and dense SMW complement when `dense.cols` is
    /// non-empty) directly into preallocated supernodal panel buffers.
    ///
    /// # Errors
    ///
    /// Returns [`Error::LimitReached`] on cooperative stop or [`Error::DimensionMismatch`] on
    /// incompatible slice lengths.
    fn factorize(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        work: &mut CholeskyWork,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        let FactorParams {
            diag_d,
            reg_d,
            pivot_floor,
        } = params;
        let symbolic = ctx.symbolic;
        let dim = symbolic.dim;
        let sup = &symbolic.supernodes;
        let n_sup = sup.count();
        let n_cols = symbolic.sparse_col_ptr.len().saturating_sub(1);
        if diag_d.len() != ctx.std_lp.col_count()
            || n_cols != ctx.std_lp.col_count()
            || !reg_d.is_finite()
            || reg_d.total_cmp(&0.0).is_lt()
            || self.l_val.len() != sup.panel_nnz()
            || self.d.len() != dim
            || self.d_inv.len() != dim
        {
            return Err(Error::DimensionMismatch);
        }

        work.sup_head.fill(usize::MAX);
        work.sup_next.fill(usize::MAX);
        work.sup_pos.fill(0);
        work.col_head.fill(usize::MAX);
        work.col_next.fill(usize::MAX);
        work.link_initial_columns(symbolic)?;

        let mut cfg = PanelPivotCfg {
            c_start: 0,
            w: 0,
            ld: 0,
            pivot_floor,
            num_shifts: 0,
            max_shift: 0.0,
            min_diag: f64::INFINITY,
            max_diag: 0.0,
        };
        let mut flop_acc = 0_u64;

        for s in 0..n_sup {
            let geom = sup.bounds(s)?;
            let off_rows = sup
                .sup_rows
                .get(geom.r0..geom.r1)
                .ok_or(Error::DimensionMismatch)?;

            work.set_row_map(geom.c0, geom.w, off_rows)?;
            let flops_asm = self.assemble_panel(symbolic, diag_d, reg_d, geom, work)?;
            flop_acc = flop_acc.saturating_add(flops_asm);

            self.save_panel_diag(geom.p0, geom.w, geom.ld, &mut work.diag_orig)?;
            self.apply_pending_updates(symbolic, geom, work, &mut flop_acc, control)?;

            cfg.c_start = geom.c0;
            cfg.w = geom.w;
            cfg.ld = geom.ld;
            let dst_panel = self
                .l_val
                .get_mut(geom.p0..geom.p1)
                .ok_or(Error::DimensionMismatch)?;
            let (singular, flops_fac) = factor_panel_ldlt(
                dst_panel,
                &mut self.d,
                &mut self.d_inv,
                &work.diag_orig,
                &mut work.scaled_col,
                &mut cfg,
            )?;
            flop_acc = flop_acc.saturating_add(flops_fac);
            work.clear_row_map(geom.c0, geom.w, off_rows);
            if singular {
                return Ok(FactorStatus::Singular);
            }

            if let Some(&first_row) = off_rows.first() {
                let target = *sup
                    .col_to_sup
                    .get(first_row)
                    .ok_or(Error::DimensionMismatch)?;
                let head = work
                    .sup_head
                    .get_mut(target)
                    .ok_or(Error::DimensionMismatch)?;
                *work.sup_next.get_mut(s).ok_or(Error::DimensionMismatch)? = *head;
                *head = s;
                *work.sup_pos.get_mut(s).ok_or(Error::DimensionMismatch)? = 0;
            }

            if flop_acc >= FACTOR_CHARGE_FLUSH_FLOPS || (s & 63) == 63 {
                let charge = flop_acc;
                flop_acc = 0;
                charge_factor_flops(charge, control)?;
            }
        }
        charge_factor_flops(flop_acc, control)?;

        if let Some(mut smw) = self.smw.take() {
            let slices = FactorSlices {
                l_val: &self.l_val,
                d_inv: &self.d_inv,
            };
            let smw_status = smw.build(ctx, params, work, slices, control)?;
            self.smw = Some(smw);
            match smw_status {
                FactorStatus::Ok {
                    num_shifts: s_num,
                    max_shift: s_max,
                    min_diag: s_min,
                    max_diag: s_max_d,
                } => {
                    cfg.num_shifts = cfg.num_shifts.saturating_add(s_num);
                    cfg.max_shift = f64_max(cfg.max_shift, s_max);
                    cfg.min_diag = f64_min(cfg.min_diag, s_min);
                    cfg.max_diag = f64_max(cfg.max_diag, s_max_d);
                }
                singular @ FactorStatus::Singular => return Ok(singular),
            }
        }

        Ok(FactorStatus::Ok {
            num_shifts: cfg.num_shifts,
            max_shift: cfg.max_shift,
            min_diag: if dim == 0 { 0.0 } else { cfg.min_diag },
            max_diag: cfg.max_diag,
        })
    }

    /// Solves `(A D A^T + reg_d I) out = rhs` using supernodal `LDL^T` and optional dense SMW.
    fn solve(
        &self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        rhs: &[f64],
        out: &mut [f64],
        work: &mut CholeskyWork,
    ) -> Result<(), Error> {
        solve_supernodal_single(symbolic, &self.l_val, &self.d_inv, rhs, out, &mut work.tmp)?;
        if let Some(smw) = self.smw.as_ref() {
            smw.apply(std_lp, symbolic, out, work)?;
        }
        Ok(())
    }
}

/// Maximum number of RHS columns solved together to amortize `L` panel memory traffic.
const RHS_BATCH: usize = 8;

/// Solves a single RHS against the supernodal `LDL^T` factor.
#[expect(
    clippy::indexing_slicing,
    reason = "dimensions validated at entry and symbolic panel ranges are strictly in bounds"
)]
fn solve_supernodal_single(
    symbolic: &SymbolicFactor,
    l_val: &[f64],
    d_inv: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    tmp: &mut [f64],
) -> Result<(), Error> {
    let dim = symbolic.dim;
    let sup = &symbolic.supernodes;
    let perm = symbolic.ordering.perm();
    if rhs.len() != dim
        || out.len() != dim
        || tmp.len() != dim
        || d_inv.len() != dim
        || l_val.len() != sup.panel_nnz()
    {
        return Err(Error::DimensionMismatch);
    }
    for (slot, &old_i) in tmp.iter_mut().zip(perm) {
        *slot = *rhs.get(old_i).ok_or(Error::DimensionMismatch)?;
    }
    let n_sup = sup.count();
    for s in 0..n_sup {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in 0..w {
            let zk = tmp[c0 + k];
            if zk.total_cmp(&0.0).is_eq() {
                continue;
            }
            let col = &panel[k * ld..(k + 1) * ld];
            for i in k + 1..w {
                tmp[c0 + i] -= col[i] * zk;
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                tmp[row] -= lv * zk;
            }
        }
    }
    for (slot, &inv_d) in tmp.iter_mut().zip(d_inv) {
        *slot *= inv_d;
    }
    for s in (0..n_sup).rev() {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = tmp[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                xk -= lv * tmp[row];
            }
            for i in k + 1..w {
                xk -= col[i] * tmp[c0 + i];
            }
            tmp[c0 + k] = xk;
        }
    }
    for (&val, &old_i) in tmp.iter().zip(perm) {
        *out.get_mut(old_i).ok_or(Error::DimensionMismatch)? = val;
    }
    Ok(())
}

/// Solves up to [`RHS_BATCH`] RHS columns simultaneously so each `L` panel is streamed once.
#[expect(
    clippy::indexing_slicing,
    reason = "dimensions validated at entry and symbolic panel ranges are strictly in bounds"
)]
fn solve_supernodal_batch(
    symbolic: &SymbolicFactor,
    l_val: &[f64],
    d_inv: &[f64],
    batch: &mut [[f64; RHS_BATCH]],
    active: usize,
) -> Result<(), Error> {
    let dim = symbolic.dim;
    let sup = &symbolic.supernodes;
    if batch.len() != dim
        || d_inv.len() != dim
        || l_val.len() != sup.panel_nnz()
        || active == 0
        || active > RHS_BATCH
    {
        return Err(Error::DimensionMismatch);
    }
    let n_sup = sup.count();
    for s in 0..n_sup {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in 0..w {
            let zk = batch[c0 + k];
            let col = &panel[k * ld..(k + 1) * ld];
            for i in k + 1..w {
                sub_lane_scaled(&mut batch[c0 + i], &zk, col[i], active);
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                sub_lane_scaled(&mut batch[row], &zk, lv, active);
            }
        }
    }
    for (dst, &inv_d) in batch.iter_mut().zip(d_inv) {
        for slot in &mut dst[..active] {
            *slot *= inv_d;
        }
    }
    for s in (0..n_sup).rev() {
        let (c0, c1) = (sup.sup_ptr[s], sup.sup_ptr[s + 1]);
        let w = c1 - c0;
        let off_rows = &sup.sup_rows[sup.sup_row_ptr[s]..sup.sup_row_ptr[s + 1]];
        let ld = w + off_rows.len();
        let panel = &l_val[sup.panel_ptr[s]..sup.panel_ptr[s + 1]];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = batch[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                sub_lane_scaled(&mut xk, &batch[row], lv, active);
            }
            for i in k + 1..w {
                sub_lane_scaled(&mut xk, &batch[c0 + i], col[i], active);
            }
            batch[c0 + k] = xk;
        }
    }
    Ok(())
}

#[expect(
    clippy::indexing_slicing,
    reason = "active <= RHS_BATCH checked at entry"
)]
#[inline]
fn sub_lane_scaled(dst: &mut [f64; RHS_BATCH], src: &[f64; RHS_BATCH], lv: f64, active: usize) {
    for lane in 0..active {
        dst[lane] -= lv * src[lane];
    }
}
