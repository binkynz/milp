//! Sparse left-looking supernodal `LDL^T` numeric factorization with single-pass lower-triangle
//! `A_s D_s A_s^T + reg_d I` assembly, explicit pivot-shift accounting, and dense
//! Sherman-Morrison-Woodbury (SMW) updates delegated to [`smw::DenseSmw`].
//!
//! Iterative refinement is deliberately kept out of this module so the outer HSD step owns a
//! single KKT refinement layer without redundant nested solves.

mod assemble;
mod smw;

use milp_core::clock::RunControl;
use milp_core::index::{IndexVec, PackedOpt, TableKind, define_index_id};
use milp_core::kernel::KernelDispatch;
use milp_core::units::NonNegFiniteF64;

use self::assemble::{AssembleState, RowMapGuard};
use self::smw::{DenseSmw, FactorSlices};
use super::ordering::{DenseColIdx, PermRow};
use super::standard::{StandardForm, StdCol};
use super::supernode::{FactorStats, PanelFactorResult, PanelGeom, PanelOut, SupId};
use super::symbolic::SymbolicFactor;
use crate::error::Error;
use crate::lp::{FACTOR_CHARGE_FLUSH_FLOPS, charge_factor_flops};

define_index_id! {
    /// Local row offset inside an active supernode panel during numeric assembly.
    struct PanelSlot;
}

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
    pub(super) reg_d: NonNegFiniteF64,
    pub(super) pivot_floor: NonNegFiniteF64,
}

/// Outcome returned by [`CholeskySolver::factorize`], statically preventing solves against
/// unfactored or singular factors.
#[cfg(test)]
pub(super) enum FactorResult<'a> {
    /// Factorization succeeded; only this token grants `solve()` access.
    Factored(FactoredCholesky<'a>),
    /// Non-finite entry or unrecoverable zero pivot encountered.
    Singular,
}

/// Proof token witnessing a successful numeric `LDL^T` (+ optional SMW) factorization.
///
/// Borrows the numeric factor immutably and scratch mutably so factors cannot be modified or
/// re-queried in an unfactored state.
pub(super) struct FactoredCholesky<'a> {
    numeric: &'a NumericFactor,
    work: &'a mut CholeskyWork,
    stats: FactorStats,
    kd: KernelDispatch,
}

impl FactoredCholesky<'_> {
    /// Solves the factorized normal equations using the paired scratch buffers.
    pub(super) fn solve(
        &mut self,
        ctx: FactorCtx<'_>,
        rhs: &[f64],
        sol: &mut [f64],
    ) -> Result<(), Error> {
        self.numeric.solve(ctx, rhs, sol, self.work, self.kd)
    }

    /// Returns the hoisted safe-SIMD dispatcher paired with this factor.
    #[must_use]
    pub(super) const fn kd(&self) -> KernelDispatch {
        self.kd
    }

    /// Number of sparse or dense pivots clamped/shifted above zero.
    #[must_use]
    pub(super) const fn num_shifts(&self) -> usize {
        self.stats.num_shifts
    }
}

/// RAII guard temporarily taking ownership of `NumericFactor::smw` and restoring it on drop so
/// early `?` or singular exits can never leave `smw` permanently missing.
struct SmwGuard<'a> {
    slot: &'a mut Option<DenseSmw>,
    smw: Option<DenseSmw>,
}

impl<'a> SmwGuard<'a> {
    fn take(slot: &'a mut Option<DenseSmw>) -> Option<Self> {
        let smw = slot.take()?;
        Some(Self {
            slot,
            smw: Some(smw),
        })
    }

    fn as_mut(&mut self) -> Option<&mut DenseSmw> {
        self.smw.as_mut()
    }
}

impl Drop for SmwGuard<'_> {
    fn drop(&mut self) {
        if let Some(smw) = self.smw.take() {
            *self.slot = Some(smw);
        }
    }
}

/// Non-cloneable numeric `LDL^T` solver pairing factor storage with its reusable scratch buffers
/// and a hoisted safe-SIMD dispatcher.
#[derive(Debug)]
pub(super) struct CholeskySolver {
    numeric: NumericFactor,
    work: CholeskyWork,
    kd: KernelDispatch,
}

impl CholeskySolver {
    /// Allocates numeric storage and scratch buffers matching `symbolic`.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Self {
        Self {
            numeric: NumericFactor::new(symbolic),
            work: CholeskyWork::new(symbolic),
            kd: KernelDispatch::new(),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and optional dense SMW complement), returning a
    /// [`FactoredCholesky`] token on success.
    #[cfg(test)]
    pub(super) fn factorize<'a>(
        &'a mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorResult<'a>, Error> {
        let Some(stats) = self
            .numeric
            .factorize(ctx, params, &mut self.work, self.kd, control)?
        else {
            return Ok(FactorResult::Singular);
        };
        Ok(FactorResult::Factored(FactoredCholesky {
            numeric: &self.numeric,
            work: &mut self.work,
            stats,
            kd: self.kd,
        }))
    }

    /// Retries factorization up to `max_retries` times using `prepare` to supply the current
    /// diagonal scaling and regularization parameters, returning a [`FactoredCholesky`] token
    /// alongside the accepted metadata `M` on the first non-singular attempt.
    #[expect(
        clippy::too_many_arguments,
        reason = "generic retry state avoids coupling cholesky to step regularization types"
    )]
    pub(super) fn factorize_with_retry<'a, S, M>(
        &'a mut self,
        ctx: FactorCtx<'_>,
        max_retries: usize,
        state: &mut S,
        mut prepare: impl FnMut(&S) -> Result<(M, NonNegFiniteF64, NonNegFiniteF64), Error>,
        diag_d: &mut [f64],
        mut rebuild_diag: impl FnMut(&M, &mut [f64]) -> Result<(), Error>,
        mut on_singular: impl FnMut(&mut S),
        control: &mut RunControl<'_>,
    ) -> Result<Option<(FactoredCholesky<'a>, M)>, Error> {
        for _ in 0..max_retries {
            let (meta, reg_d, pivot_floor) = prepare(state)?;
            rebuild_diag(&meta, diag_d)?;
            let params = FactorParams {
                diag_d,
                reg_d,
                pivot_floor,
            };
            if let Some(stats) =
                self.numeric
                    .factorize(ctx, params, &mut self.work, self.kd, control)?
            {
                return Ok(Some((
                    FactoredCholesky {
                        numeric: &self.numeric,
                        work: &mut self.work,
                        stats,
                        kd: self.kd,
                    },
                    meta,
                )));
            }
            on_singular(state);
        }
        Ok(None)
    }

    #[cfg(test)]
    pub(super) fn row_map_is_clear(&self) -> bool {
        self.work.row_map.iter().all(|(_, v)| v.is_none())
    }
}

/// Linked-list cursors for pending columns and ancestor supernodes during assembly.
#[derive(Clone, Debug)]
struct WorkLists {
    sup_head: IndexVec<SupId, PackedOpt<SupId>>,
    sup_next: IndexVec<SupId, PackedOpt<SupId>>,
    sup_pos: IndexVec<SupId, usize>,
    col_head: IndexVec<SupId, PackedOpt<StdCol>>,
    col_next: IndexVec<StdCol, PackedOpt<StdCol>>,
    col_pos: IndexVec<StdCol, usize>,
}

/// Panel-factorization and supernode-update temporary buffers.
#[derive(Clone, Debug)]
struct PanelScratch {
    diag_orig: Vec<f64>,
    scaled_col: Vec<f64>,
    upd_map: Vec<usize>,
    upd_cols: Vec<usize>,
    upd_col: Vec<f64>,
}

/// Reusable scratch buffers separated from [`NumericFactor`] state.
#[derive(Clone, Debug)]
struct CholeskyWork {
    tmp: Vec<f64>,
    row_map: IndexVec<PermRow, PackedOpt<PanelSlot>>,
    lists: WorkLists,
    panel: PanelScratch,
    smw_rhs: Vec<f64>,
    smw_t: IndexVec<DenseColIdx, f64>,
    smw_u: IndexVec<DenseColIdx, f64>,
    batch_tmp: Vec<[f64; RHS_BATCH]>,
}

impl CholeskyWork {
    /// Allocates reusable scratch sized for `symbolic`.
    #[must_use]
    fn new(symbolic: &SymbolicFactor) -> Self {
        let dim = symbolic.dim;
        let n_sup = symbolic.supernodes.count();
        let n_cols = symbolic.sparse_cols.line_count() as usize;
        let kd = symbolic.dense.cols().len();
        let max_w = symbolic.supernodes.max_width;
        let max_ld = symbolic.supernodes.max_ld;
        let max_off = symbolic.supernodes.max_off_rows;
        Self {
            tmp: vec![0.0; dim],
            row_map: IndexVec::constant(dim, PackedOpt::NONE),
            lists: WorkLists {
                sup_head: IndexVec::constant(n_sup, PackedOpt::NONE),
                sup_next: IndexVec::constant(n_sup, PackedOpt::NONE),
                sup_pos: IndexVec::constant(n_sup, 0),
                col_head: IndexVec::constant(n_sup, PackedOpt::NONE),
                col_next: IndexVec::constant(n_cols, PackedOpt::NONE),
                col_pos: IndexVec::constant(n_cols, 0),
            },
            panel: PanelScratch {
                diag_orig: vec![0.0; max_w],
                scaled_col: vec![0.0; max_w],
                upd_map: vec![0; max_off],
                upd_cols: vec![0; max_w],
                upd_col: vec![0.0; max_ld],
            },
            smw_rhs: vec![0.0; dim],
            smw_t: IndexVec::constant(kd, 0.0),
            smw_u: IndexVec::constant(kd, 0.0),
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
    /// Returns `Ok(None)` when singular.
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
        kd: KernelDispatch,
        control: &mut RunControl<'_>,
    ) -> Result<Option<FactorStats>, Error> {
        let FactorParams {
            diag_d,
            reg_d,
            pivot_floor,
        } = params;
        let symbolic = ctx.symbolic;
        let dim = symbolic.dim;
        let sup = &symbolic.supernodes;
        let n_sup = sup.count();
        let n_cols = symbolic.sparse_cols.line_count() as usize;
        if diag_d.len() != ctx.std_lp.col_count()
            || n_cols != ctx.std_lp.col_count()
            || self.l_val.len() != sup.panel_nnz()
            || self.d.len() != dim
            || self.d_inv.len() != dim
        {
            return Err(Error::DimensionMismatch);
        }

        work.lists.sup_head.as_mut_slice().fill(PackedOpt::NONE);
        work.lists.sup_next.as_mut_slice().fill(PackedOpt::NONE);
        work.lists.sup_pos.as_mut_slice().fill(0);
        work.lists.col_head.as_mut_slice().fill(PackedOpt::NONE);
        work.lists.col_next.as_mut_slice().fill(PackedOpt::NONE);
        work.lists.link_initial_columns(symbolic)?;

        let mut stats = FactorStats::new();
        let reg_d_val = reg_d.get();
        let pivot_floor_val = pivot_floor.get();
        let mut flop_acc = 0_u64;

        for s_idx in 0..n_sup {
            let s = SupId::new(TableKind::IndexTable.check_u32(s_idx)?);
            let geom = sup.bounds(s)?;
            let off_rows = sup
                .sup_rows
                .get(geom.r0..geom.r1)
                .ok_or(Error::DimensionMismatch)?;

            let row_map = RowMapGuard::acquire(&mut work.row_map, geom.c0, geom.w, off_rows)?;
            let mut asm = AssembleState {
                l_val: &mut self.l_val,
                row_map: row_map.as_slice(),
                lists: &mut work.lists,
            };
            let flops_asm = asm.assemble_panel(symbolic, diag_d, reg_d_val, geom)?;
            flop_acc = flop_acc.saturating_add(flops_asm);

            assemble::AssembleState::save_panel_diag(
                &self.l_val,
                geom.p0,
                geom.w,
                geom.ld,
                &mut work.panel.diag_orig,
            )?;
            assemble::AssembleState::apply_pending_updates(
                &mut self.l_val,
                &self.d,
                symbolic,
                geom,
                row_map.as_slice(),
                &mut work.lists,
                &mut work.panel,
                &mut flop_acc,
                kd,
                control,
            )?;

            let panel_geom = PanelGeom {
                c_start: geom.c0,
                w: geom.w,
                ld: geom.ld,
                pivot_floor: pivot_floor_val,
            };
            let dst_panel = self
                .l_val
                .get_mut(geom.p0..geom.p1)
                .ok_or(Error::DimensionMismatch)?;
            let mut panel_out = PanelOut {
                d: &mut self.d,
                d_inv: &mut self.d_inv,
                diag_orig: &work.panel.diag_orig,
                scaled_col: &mut work.panel.scaled_col,
            };
            let panel_res = panel_out.factor_ldlt(dst_panel, panel_geom, &mut stats, kd)?;
            drop(row_map);
            match panel_res {
                PanelFactorResult::Factored { flops } => {
                    flop_acc = flop_acc.saturating_add(flops);
                }
                PanelFactorResult::Singular { .. } => return Ok(None),
            }

            if let Some(&first_row) = off_rows.first() {
                let target = *sup
                    .col_to_sup
                    .get(first_row)
                    .ok_or(Error::DimensionMismatch)?;
                let head = work
                    .lists
                    .sup_head
                    .get_mut(target)
                    .ok_or(Error::DimensionMismatch)?;
                *work
                    .lists
                    .sup_next
                    .get_mut(s)
                    .ok_or(Error::DimensionMismatch)? = *head;
                *head = PackedOpt::try_from(Some(s))?;
                *work
                    .lists
                    .sup_pos
                    .get_mut(s)
                    .ok_or(Error::DimensionMismatch)? = 0;
            }

            if flop_acc >= FACTOR_CHARGE_FLUSH_FLOPS || (s_idx & 63) == 63 {
                let charge = flop_acc;
                flop_acc = 0;
                charge_factor_flops(charge, control)?;
            }
        }
        charge_factor_flops(flop_acc, control)?;

        if let Some(mut smw_guard) = SmwGuard::take(&mut self.smw) {
            let slices = FactorSlices {
                l_val: &self.l_val,
                d_inv: &self.d_inv,
                kd,
            };
            let smw = smw_guard.as_mut().ok_or(Error::DimensionMismatch)?;
            let Some(smw_stats) = smw.build(ctx, params, work, slices, control)? else {
                return Ok(None);
            };
            stats.merge(smw_stats);
        }

        if dim == 0 {
            stats.min_diag = 0.0;
        }
        Ok(Some(stats))
    }

    /// Solves `(A D A^T + reg_d I) out = rhs` using supernodal `LDL^T` and optional dense SMW.
    fn solve(
        &self,
        ctx: FactorCtx<'_>,
        rhs: &[f64],
        out: &mut [f64],
        work: &mut CholeskyWork,
        kd: KernelDispatch,
    ) -> Result<(), Error> {
        let slices = FactorSlices {
            l_val: &self.l_val,
            d_inv: &self.d_inv,
            kd,
        };
        solve_supernodal_single(ctx.symbolic, slices, rhs, out, &mut work.tmp)?;
        if let Some(smw) = self.smw.as_ref() {
            smw.apply(ctx.std_lp, ctx.symbolic, out, work, kd)?;
        }
        Ok(())
    }
}

/// Maximum number of RHS columns solved together to amortize `L` panel memory traffic.
const RHS_BATCH: usize = 8;

/// Solves a single RHS against the supernodal `LDL^T` factor using vectorized triangular blocks.
#[expect(
    clippy::indexing_slicing,
    reason = "dimensions validated at entry and symbolic panel ranges are strictly in bounds"
)]
fn solve_supernodal_single(
    symbolic: &SymbolicFactor,
    factor: FactorSlices<'_>,
    rhs: &[f64],
    out: &mut [f64],
    tmp: &mut [f64],
) -> Result<(), Error> {
    let FactorSlices { l_val, d_inv, kd } = factor;
    let dim = symbolic.dim;
    let sup = &symbolic.supernodes;
    let perm = symbolic.ordering.perm().as_slice();
    if rhs.len() != dim
        || out.len() != dim
        || tmp.len() != dim
        || d_inv.len() != dim
        || l_val.len() != sup.panel_nnz()
    {
        return Err(Error::DimensionMismatch);
    }
    for (slot, &old_row) in tmp.iter_mut().zip(perm) {
        *slot = *rhs.get(old_row.index()).ok_or(Error::DimensionMismatch)?;
    }
    let meta = sup.meta.as_slice();
    for m in meta {
        let c0 = m.c0.index();
        let w = m.c1 - c0;
        let off_rows = &sup.sup_rows[m.r0..m.r1];
        let ld = w + off_rows.len();
        let panel = &l_val[m.p0..m.p1];
        for k in 0..w {
            let zk = tmp[c0 + k];
            if zk.total_cmp(&0.0).is_eq() {
                continue;
            }
            let col = &panel[k * ld..(k + 1) * ld];
            if k + 1 < w {
                kd.axpy_sub(&mut tmp[c0 + k + 1..m.c1], &col[k + 1..w], zk);
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                tmp[row.index()] -= lv * zk;
            }
        }
    }
    for (slot, &inv_d) in tmp.iter_mut().zip(d_inv) {
        *slot *= inv_d;
    }
    for m in meta.iter().rev() {
        let c0 = m.c0.index();
        let w = m.c1 - c0;
        let off_rows = &sup.sup_rows[m.r0..m.r1];
        let ld = w + off_rows.len();
        let panel = &l_val[m.p0..m.p1];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = tmp[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                xk -= lv * tmp[row.index()];
            }
            if k + 1 < w {
                xk -= kd.dot_det(&col[k + 1..w], &tmp[c0 + k + 1..m.c1]);
            }
            tmp[c0 + k] = xk;
        }
    }
    for (&val, &old_row) in tmp.iter().zip(perm) {
        *out.get_mut(old_row.index())
            .ok_or(Error::DimensionMismatch)? = val;
    }
    Ok(())
}

/// Solves up to [`RHS_BATCH`] RHS columns simultaneously using 8-lane safe-SIMD updates.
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
    kd: KernelDispatch,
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
    let meta = sup.meta.as_slice();
    for m in meta {
        let c0 = m.c0.index();
        let w = m.c1 - c0;
        let off_rows = &sup.sup_rows[m.r0..m.r1];
        let ld = w + off_rows.len();
        let panel = &l_val[m.p0..m.p1];
        for k in 0..w {
            let zk = batch[c0 + k];
            let col = &panel[k * ld..(k + 1) * ld];
            for i in k + 1..w {
                kd.batch_axpy_sub(&mut batch[c0 + i], &zk, col[i], active);
            }
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                kd.batch_axpy_sub(&mut batch[row.index()], &zk, lv, active);
            }
        }
    }
    for (dst, &inv_d) in batch.iter_mut().zip(d_inv) {
        for slot in &mut dst[..active] {
            *slot *= inv_d;
        }
    }
    for m in meta.iter().rev() {
        let c0 = m.c0.index();
        let w = m.c1 - c0;
        let off_rows = &sup.sup_rows[m.r0..m.r1];
        let ld = w + off_rows.len();
        let panel = &l_val[m.p0..m.p1];
        for k in (0..w).rev() {
            let col = &panel[k * ld..(k + 1) * ld];
            let mut xk = batch[c0 + k];
            for (&row, &lv) in off_rows.iter().zip(&col[w..ld]) {
                kd.batch_axpy_sub(&mut xk, &batch[row.index()], lv, active);
            }
            for i in k + 1..w {
                kd.batch_axpy_sub(&mut xk, &batch[c0 + i], col[i], active);
            }
            batch[c0 + k] = xk;
        }
    }
    Ok(())
}
