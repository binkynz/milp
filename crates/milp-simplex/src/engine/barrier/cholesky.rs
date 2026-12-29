//! Sparse left-looking supernodal `LDL^T` numeric factorization with single-pass lower-triangle
//! `A_s D_s A_s^T + reg_d I` assembly, explicit pivot-shift accounting, and dense
//! Sherman-Morrison-Woodbury (SMW) updates delegated to [`super::cholesky_smw::DenseSmw`].
//!
//! Iterative refinement is deliberately kept out of this module so the outer HSD step owns a
//! single KKT refinement layer without redundant nested solves.

use milp_core::util::{f64_max, f64_min};

use super::cholesky_smw::{DenseSmw, FactorSlices};
use super::standard::StandardForm;
use super::supernode::assemble::{
    PanelArrays, SupernodeGeom, apply_pending_updates, assemble_panel, clear_row_map,
    link_initial_columns, save_panel_diag, set_row_map, supernode_bounds,
};
use super::supernode::{PanelPivotCfg, RHS_BATCH, factor_panel_ldlt, solve_supernodal_single};
use super::symbolic::SymbolicFactor;
use crate::engine::types::{Error, FACTOR_CHARGE_FLUSH_FLOPS, RunControl};
pub(in crate::engine::barrier) use crate::engine::types::{
    FACTOR_BLOCK_FLOPS, charge_factor_flops,
};

/// Shared immutable standard-form and symbolic-factor context across barrier Cholesky calls.
#[derive(Clone, Copy)]
pub(in crate::engine::barrier) struct FactorCtx<'a> {
    pub(in crate::engine::barrier) std_lp: &'a StandardForm,
    pub(in crate::engine::barrier) symbolic: &'a SymbolicFactor,
}

/// Shared numeric parameters for sparse `LDL^T` and dense SMW factorization.
#[derive(Clone, Copy)]
pub(in crate::engine::barrier) struct FactorParams<'a> {
    pub(in crate::engine::barrier) diag_d: &'a [f64],
    pub(in crate::engine::barrier) reg_d: f64,
    pub(in crate::engine::barrier) pivot_floor: f64,
}

/// Non-cloneable numeric `LDL^T` solver pairing factor storage with its reusable scratch buffers.
#[derive(Debug)]
pub(in crate::engine::barrier) struct CholeskySolver {
    numeric: NumericFactor,
    work: CholeskyWork,
}

impl CholeskySolver {
    /// Allocates numeric storage and scratch buffers matching `symbolic`.
    #[must_use]
    pub(in crate::engine::barrier) fn new(symbolic: &SymbolicFactor) -> Self {
        Self {
            numeric: NumericFactor::new(symbolic),
            work: CholeskyWork::new(symbolic),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and optional dense SMW complement).
    pub(in crate::engine::barrier) fn factorize(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        self.numeric.factorize(ctx, params, &mut self.work, control)
    }

    /// Solves the factorized normal equations using the paired scratch buffers.
    pub(in crate::engine::barrier) fn solve(
        &mut self,
        ctx: FactorCtx<'_>,
        rhs: &[f64],
        sol: &mut [f64],
    ) -> Result<(), Error> {
        self.numeric
            .solve(ctx.std_lp, ctx.symbolic, rhs, sol, &mut self.work)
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
pub(super) struct CholeskyWork {
    pub(super) tmp: Vec<f64>,
    pub(super) row_map: Vec<usize>,
    pub(super) sup_head: Vec<usize>,
    pub(super) sup_next: Vec<usize>,
    pub(super) sup_pos: Vec<usize>,
    pub(super) col_head: Vec<usize>,
    pub(super) col_next: Vec<usize>,
    pub(super) col_pos: Vec<usize>,
    pub(super) diag_orig: Vec<f64>,
    pub(super) scaled_col: Vec<f64>,
    pub(super) upd_map: Vec<usize>,
    pub(super) upd_cols: Vec<usize>,
    pub(super) upd_col: Vec<f64>,
    pub(super) smw_rhs: Vec<f64>,
    pub(super) smw_t: Vec<f64>,
    pub(super) smw_u: Vec<f64>,
    pub(super) batch_tmp: Vec<[f64; RHS_BATCH]>,
}

impl CholeskyWork {
    /// Allocates reusable scratch sized for `symbolic`.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Self {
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
pub(super) struct NumericFactor {
    l_val: Vec<f64>,
    d: Vec<f64>,
    d_inv: Vec<f64>,
    smw: Option<DenseSmw>,
}

impl NumericFactor {
    /// Allocates storage matching `symbolic` once before the IPM loop begins.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Self {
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
    pub(super) fn factorize(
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
        link_initial_columns(symbolic, work)?;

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
            let (geom, r0, r1) = supernode_bounds(sup, s)?;
            let off_rows = sup.sup_rows.get(r0..r1).ok_or(Error::DimensionMismatch)?;
            let ld = geom
                .w
                .checked_add(off_rows.len())
                .ok_or(Error::DimensionMismatch)?;
            let geom = SupernodeGeom { ld, ..geom };

            set_row_map(&mut work.row_map, geom.c0, geom.w, off_rows)?;
            let flops_asm = assemble_panel(symbolic, diag_d, reg_d, geom, &mut self.l_val, work)?;
            flop_acc = flop_acc.saturating_add(flops_asm);

            save_panel_diag(&self.l_val, geom.p0, geom.w, geom.ld, &mut work.diag_orig)?;
            apply_pending_updates(
                symbolic,
                geom,
                PanelArrays {
                    l_val: &mut self.l_val,
                    d: &self.d,
                },
                work,
                &mut flop_acc,
                control,
            )?;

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
            clear_row_map(&mut work.row_map, geom.c0, geom.w, off_rows);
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
    pub(super) fn solve(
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
