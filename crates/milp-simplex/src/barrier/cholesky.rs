//! Sparse up-looking `LDL^T` numeric factorization with explicit shift accounting and dense
//! Sherman-Morrison-Woodbury (SMW) updates delegated to [`super::cholesky_smw::DenseSmw`].
//!
//! Iterative refinement is deliberately kept out of this module so the outer HSD step owns a
//! single KKT refinement layer without redundant nested solves.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::cholesky_smw::DenseSmw;
use super::standard::StandardForm;
use super::symbolic::SymbolicFactor;
use crate::types::{Error, RunControl};

/// Shared immutable standard-form and symbolic-factor context across barrier Cholesky calls.
#[derive(Clone, Copy)]
pub(in crate::barrier) struct FactorCtx<'a> {
    pub(in crate::barrier) std_lp: &'a StandardForm,
    pub(in crate::barrier) symbolic: &'a SymbolicFactor,
}

/// Shared numeric parameters for sparse `LDL^T` and dense SMW factorization.
#[derive(Clone, Copy)]
pub(in crate::barrier) struct FactorParams<'a> {
    pub(in crate::barrier) diag_d: &'a [f64],
    pub(in crate::barrier) reg_d: f64,
    pub(in crate::barrier) pivot_floor: f64,
}

/// Non-cloneable numeric `LDL^T` solver pairing factor storage with its reusable scratch buffers.
#[derive(Debug)]
pub(in crate::barrier) struct CholeskySolver {
    numeric: NumericFactor,
    work: CholeskyWork,
}

impl CholeskySolver {
    /// Allocates numeric storage and scratch buffers matching `symbolic`.
    #[must_use]
    pub(in crate::barrier) fn new(symbolic: &SymbolicFactor) -> Self {
        Self {
            numeric: NumericFactor::new(symbolic),
            work: CholeskyWork::new(symbolic),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and optional dense SMW complement).
    pub(in crate::barrier) fn factorize(
        &mut self,
        ctx: FactorCtx<'_>,
        params: FactorParams<'_>,
        control: &mut RunControl<'_>,
    ) -> Result<FactorStatus, Error> {
        self.numeric.factorize(ctx, params, &mut self.work, control)
    }

    /// Solves the factorized normal equations using the paired scratch buffers.
    pub(in crate::barrier) fn solve(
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
    pub(super) y: Vec<f64>,
    pub(super) mark: Vec<usize>,
    pub(super) pattern: Vec<usize>,
    pub(super) path_stack: Vec<usize>,
    pub(super) next_ptr: Vec<usize>,
    pub(super) tmp: Vec<f64>,
    pub(super) stamp: usize,
    pub(super) smw_rhs: Vec<f64>,
    pub(super) smw_t: Vec<f64>,
    pub(super) smw_u: Vec<f64>,
}

impl CholeskyWork {
    /// Allocates reusable scratch sized for `symbolic`.
    #[must_use]
    pub(super) fn new(symbolic: &SymbolicFactor) -> Self {
        let dim = symbolic.dim;
        let kd = symbolic.dense.cols().len();
        Self {
            y: vec![0.0; dim],
            mark: vec![0; dim],
            pattern: Vec::with_capacity(dim),
            path_stack: Vec::with_capacity(dim),
            next_ptr: vec![0; dim],
            tmp: vec![0.0; dim],
            stamp: 0,
            smw_rhs: vec![0.0; dim],
            smw_t: vec![0.0; kd],
            smw_u: vec![0.0; kd],
        }
    }

    fn next_stamp(&mut self) -> usize {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.mark.fill(0);
            self.stamp = 1;
        }
        self.stamp
    }
}

/// Numeric sparse `LDL^T` factor and optional dense SMW complement.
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
            l_val: vec![0.0; symbolic.l_nnz()],
            d: vec![1.0; dim],
            d_inv: vec![1.0; dim],
            smw: DenseSmw::new(symbolic),
        }
    }

    /// Factorizes `A_s D_s A_s^T + reg_d I` (and dense SMW complement when `dense.cols` is
    /// non-empty) directly into preallocated buffers.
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
        let std_lp = ctx.std_lp;
        let symbolic = ctx.symbolic;
        let dim = symbolic.dim;
        if diag_d.len() != std_lp.col_count() || !reg_d.is_finite() || reg_d.total_cmp(&0.0).is_lt()
        {
            return Err(Error::DimensionMismatch);
        }
        if self.l_val.len() != symbolic.l_nnz() || self.d.len() != dim || self.d_inv.len() != dim {
            return Err(Error::DimensionMismatch);
        }

        work.y.fill(0.0);
        for (j, slot) in work.next_ptr.iter_mut().enumerate() {
            *slot = *symbolic.l_col_ptr.get(j).ok_or(Error::DimensionMismatch)?;
        }

        let mut num_shifts = 0_usize;
        let mut max_shift = 0.0_f64;
        let mut min_diag = f64::INFINITY;
        let mut max_diag = 0.0_f64;
        let mut flop_acc = 0_u64;

        for new_k in 0..dim {
            let (diag_k, flop_asm) =
                Self::assemble_pivot_column(std_lp, symbolic, diag_d, reg_d, new_k, work)?;
            flop_acc = flop_acc.saturating_add(flop_asm);

            let (mut d_k, flop_elim) = self.eliminate_pivot_column(symbolic, diag_k, work)?;
            flop_acc = flop_acc.saturating_add(flop_elim);

            if !d_k.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            let min_piv = f64_max(pivot_floor, 1e-14 * f64_max(diag_k.abs(), max_diag));
            if d_k.total_cmp(&min_piv).is_le() {
                if min_piv.total_cmp(&0.0).is_le() {
                    return Ok(FactorStatus::Singular);
                }
                num_shifts = num_shifts.saturating_add(1);
                max_shift = f64_max(max_shift, (min_piv - d_k).abs());
                d_k = min_piv;
            }
            let inv_d = 1.0 / d_k;
            if d_k.total_cmp(&0.0).is_le() || !inv_d.is_finite() {
                return Ok(FactorStatus::Singular);
            }
            *self.d.get_mut(new_k).ok_or(Error::DimensionMismatch)? = d_k;
            *self.d_inv.get_mut(new_k).ok_or(Error::DimensionMismatch)? = inv_d;
            min_diag = f64_min(min_diag, d_k);
            max_diag = f64_max(max_diag, d_k);

            if flop_acc >= 4096 || (new_k & 63) == 63 {
                let charge = flop_acc.max(1);
                flop_acc = 0;
                control.charge_ops_or_stop(CounterFamily::Factorisation, Ops::new(charge))?;
            }
        }
        if flop_acc > 0 {
            control.charge_ops_or_stop(CounterFamily::Factorisation, Ops::new(flop_acc))?;
        }

        if let Some(mut smw) = self.smw.take() {
            let smw_status = smw.build(
                ctx,
                params,
                work,
                |r, o, t| self.solve_sparse_only(symbolic, r, o, t),
                control,
            )?;
            self.smw = Some(smw);
            match smw_status {
                FactorStatus::Ok {
                    num_shifts: s_num,
                    max_shift: s_max,
                    min_diag: s_min,
                    max_diag: s_max_d,
                } => {
                    num_shifts = num_shifts.saturating_add(s_num);
                    max_shift = f64_max(max_shift, s_max);
                    min_diag = f64_min(min_diag, s_min);
                    max_diag = f64_max(max_diag, s_max_d);
                }
                singular @ FactorStatus::Singular => return Ok(singular),
            }
        }

        Ok(FactorStatus::Ok {
            num_shifts,
            max_shift,
            min_diag: if dim == 0 { 0.0 } else { min_diag },
            max_diag,
        })
    }

    /// Solves `(A D A^T + reg_d I) out = rhs` using sparse `LDL^T` and optional dense SMW.
    pub(super) fn solve(
        &self,
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        rhs: &[f64],
        out: &mut [f64],
        work: &mut CholeskyWork,
    ) -> Result<(), Error> {
        self.solve_sparse_only(symbolic, rhs, out, &mut work.tmp)?;
        if let Some(smw) = self.smw.as_ref() {
            smw.apply(std_lp, symbolic, out, work)?;
        }
        Ok(())
    }

    fn assemble_pivot_column(
        std_lp: &StandardForm,
        symbolic: &SymbolicFactor,
        diag_d: &[f64],
        reg_d: f64,
        new_k: usize,
        work: &mut CholeskyWork,
    ) -> Result<(f64, u64), Error> {
        let stamp = work.next_stamp();
        *work.mark.get_mut(new_k).ok_or(Error::DimensionMismatch)? = stamp;
        work.pattern.clear();
        let old_k = *symbolic
            .ordering
            .perm()
            .get(new_k)
            .ok_or(Error::DimensionMismatch)?;
        let mut diag_k = reg_d;
        let mut flops = 0_u64;
        let (cols, row_vals) = std_lp.row(old_k)?;
        for (&std_col, &a_kj) in cols.iter().zip(row_vals) {
            let col_idx = std_col.index();
            if symbolic.dense.is_dense(col_idx) {
                continue;
            }
            let dj = *diag_d.get(col_idx).ok_or(Error::DimensionMismatch)?;
            let da_kj = dj * a_kj;
            let (rows, col_vals) = std_lp.col(col_idx)?;
            for (&row, &a_ij) in rows.iter().zip(col_vals) {
                let new_i = *symbolic
                    .ordering
                    .inv_perm()
                    .get(row.index())
                    .ok_or(Error::DimensionMismatch)?;
                if new_i == new_k {
                    if da_kj != 0.0 {
                        diag_k += da_kj * a_ij;
                        flops = flops.saturating_add(2);
                    }
                } else if new_i < new_k {
                    if da_kj != 0.0 {
                        *work.y.get_mut(new_i).ok_or(Error::DimensionMismatch)? += da_kj * a_ij;
                        flops = flops.saturating_add(2);
                    }
                    // Gilbert-Peierls reach: push each unmarked path bottom-up onto path_stack,
                    // then append reversed to pattern so ancestors precede descendants. Iterating
                    // pattern in reverse then performs topologically ordered forward substitution.
                    work.path_stack.clear();
                    let mut cur = new_i;
                    loop {
                        let m = work.mark.get_mut(cur).ok_or(Error::DimensionMismatch)?;
                        if *m == stamp {
                            break;
                        }
                        *m = stamp;
                        work.path_stack.push(cur);
                        match symbolic.parent.get(cur).copied().flatten() {
                            Some(p) if p < new_k => cur = p,
                            Some(_) | None => break,
                        }
                    }
                    work.pattern.extend(work.path_stack.iter().rev().copied());
                }
            }
        }
        Ok((diag_k, flops))
    }

    fn eliminate_pivot_column(
        &mut self,
        symbolic: &SymbolicFactor,
        mut d_k: f64,
        work: &mut CholeskyWork,
    ) -> Result<(f64, u64), Error> {
        let mut flops = 0_u64;
        for idx in (0..work.pattern.len()).rev() {
            let i = *work.pattern.get(idx).ok_or(Error::DimensionMismatch)?;
            let yi = *work.y.get(i).ok_or(Error::DimensionMismatch)?;
            *work.y.get_mut(i).ok_or(Error::DimensionMismatch)? = 0.0;

            let col_start = *symbolic.l_col_ptr.get(i).ok_or(Error::DimensionMismatch)?;
            let col_end = *work.next_ptr.get(i).ok_or(Error::DimensionMismatch)?;
            let row_slice = symbolic
                .l_row_idx
                .get(col_start..col_end)
                .ok_or(Error::DimensionMismatch)?;
            let val_slice = self
                .l_val
                .get(col_start..col_end)
                .ok_or(Error::DimensionMismatch)?;

            for (&p, &l_pi) in row_slice.iter().zip(val_slice) {
                *work.y.get_mut(p).ok_or(Error::DimensionMismatch)? -= l_pi * yi;
            }
            flops = flops.saturating_add(usize_to_u64(row_slice.len().saturating_mul(2)));

            let inv_di = *self.d_inv.get(i).ok_or(Error::DimensionMismatch)?;
            let l_ki = yi * inv_di;
            d_k -= l_ki * yi;
            flops = flops.saturating_add(3);

            let dst = self
                .l_val
                .get_mut(col_end)
                .ok_or(Error::DimensionMismatch)?;
            *dst = l_ki;
            *work.next_ptr.get_mut(i).ok_or(Error::DimensionMismatch)? = col_end.saturating_add(1);
        }
        Ok((d_k, flops))
    }

    fn solve_sparse_only(
        &self,
        symbolic: &SymbolicFactor,
        rhs: &[f64],
        out: &mut [f64],
        tmp: &mut [f64],
    ) -> Result<(), Error> {
        let dim = symbolic.dim;
        if rhs.len() != dim || out.len() != dim || tmp.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        for (new_i, slot) in tmp.iter_mut().enumerate() {
            let old_i = *symbolic
                .ordering
                .perm()
                .get(new_i)
                .ok_or(Error::DimensionMismatch)?;
            *slot = *rhs.get(old_i).ok_or(Error::DimensionMismatch)?;
        }
        for j in 0..dim {
            let zj = *tmp.get(j).ok_or(Error::DimensionMismatch)?;
            if zj == 0.0 {
                continue;
            }
            let start = *symbolic.l_col_ptr.get(j).ok_or(Error::DimensionMismatch)?;
            let end = *symbolic
                .l_col_ptr
                .get(j.saturating_add(1))
                .ok_or(Error::DimensionMismatch)?;
            let rows = symbolic
                .l_row_idx
                .get(start..end)
                .ok_or(Error::DimensionMismatch)?;
            let vals = self.l_val.get(start..end).ok_or(Error::DimensionMismatch)?;
            for (&i, &l_ij) in rows.iter().zip(vals) {
                *tmp.get_mut(i).ok_or(Error::DimensionMismatch)? -= l_ij * zj;
            }
        }
        for (slot, &inv_d) in tmp.iter_mut().zip(&self.d_inv) {
            *slot *= inv_d;
        }
        for j in (0..dim).rev() {
            let start = *symbolic.l_col_ptr.get(j).ok_or(Error::DimensionMismatch)?;
            let end = *symbolic
                .l_col_ptr
                .get(j.saturating_add(1))
                .ok_or(Error::DimensionMismatch)?;
            let rows = symbolic
                .l_row_idx
                .get(start..end)
                .ok_or(Error::DimensionMismatch)?;
            let vals = self.l_val.get(start..end).ok_or(Error::DimensionMismatch)?;
            let mut xj = *tmp.get(j).ok_or(Error::DimensionMismatch)?;
            for (&i, &l_ij) in rows.iter().zip(vals) {
                xj -= l_ij * (*tmp.get(i).ok_or(Error::DimensionMismatch)?);
            }
            *tmp.get_mut(j).ok_or(Error::DimensionMismatch)? = xj;
        }
        for (new_i, &val) in tmp.iter().enumerate() {
            let old_i = *symbolic
                .ordering
                .perm()
                .get(new_i)
                .ok_or(Error::DimensionMismatch)?;
            *out.get_mut(old_i).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }
}
