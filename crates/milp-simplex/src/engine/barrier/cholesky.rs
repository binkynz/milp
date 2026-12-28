//! Static CSC `L D L^T` factorization of the normal equations `A D A^T`.
//!
//! Dense columns split out by [`SymbolicPattern`] are handled via a symmetrically scaled
//! Sherman-Morrison-Woodbury Schur complement `C = I_k + U^T M_s^{-1} U`, where
//! `U = A_d D_d^{1/2}` and `M_s = A_s D_s A_s^T + diag(shifts)`. If `C` loses numerical
//! definiteness or becomes non-finite, the factorization falls back cleanly to sparse
//! inclusion of all columns.
//!
//! Diagonal shifts are tracked explicitly without masking negative or collapsed pivots.
//! All sparse CSC arrays and row buffers are allocated during symbolic analysis and
//! reused across barrier iterations.

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::util::{u32_to_usize, usize_to_u64};

use super::ordering::{Elimination, Step};
use super::standard::{StandardForm, StdCol, StdRow};
use super::symbolic::{DenseSplit, MAX_DENSE_COLS, SymbolicPattern};
use crate::counter::{RunControl, StopKind};
use crate::error::{Error, Stage, TableKind};

/// Relative residual at which iterative refinement stops.
const REFINE_TARGET: f64 = 1e-13;

/// Largest number of refinement solves per right-hand side.
const MAX_REFINEMENTS: u32 = 3;

/// Minimum allowed fraction of a positive diagonal shift retained by a pivot.
const PIVOT_SHIFT_FLOOR: f64 = 1e-2;

/// Minimum allowed diagonal pivot of `C = I_k + U^T M_s^{-1} U` (exact eigenvalues are `>= 1`).
const SCHUR_MIN_PIVOT: f64 = 0.5;

/// Outcome of dense Schur-complement factorization.
#[derive(Clone, Copy, Debug)]
enum SchurStatus {
    Ready,
    Indefinite,
    Stopped(StopKind),
}

/// Borrowed operator `A D A^T + S` used during solves and residual evaluation.
#[derive(Clone, Copy)]
struct NormalOperator<'a> {
    form: &'a StandardForm<'a>,
    weights: &'a IndexVec<StdCol, f64>,
    shifts: &'a IndexVec<StdRow, f64>,
}

/// Borrowed numeric factor slices used during solves without conflicting with scratch borrows.
#[derive(Clone, Copy)]
struct FactorSlices<'a> {
    symbolic: &'a SymbolicPattern,
    values: &'a [f64],
    pivot_inv: &'a IndexVec<Step, f64>,
    dense: Option<&'a DenseSchur>,
}

impl FactorSlices<'_> {
    /// Solves once with `M_s` and applies the SMW update when dense columns are active.
    fn solve_once(
        self,
        op: NormalOperator<'_>,
        work: &mut IndexVec<Step, f64>,
        dense_rhs: &mut [f64],
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), Error> {
        NormalFactor::solve_sparse_into(
            self.symbolic,
            self.values,
            self.pivot_inv,
            work,
            rhs,
            out,
        )?;
        let Some(dense) = self.dense else {
            return Ok(());
        };
        let dim = self.symbolic.dim();
        let dense_cols = self.symbolic.split().dense_cols();
        let k = dense_cols.len();
        for (idx, &col) in dense_cols.iter().enumerate() {
            let scale = (*op.weights.get_checked(col)?).sqrt();
            let (rows, coeffs) = op.form.matrix().col(col).ok_or(Error::DimensionMismatch)?;
            let mut sum = 0.0;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let entry = *out
                    .get(u32_to_usize(row.get()))
                    .ok_or(Error::DimensionMismatch)?;
                sum += scale * coeff * entry;
            }
            *dense_rhs.get_mut(idx).ok_or(Error::DimensionMismatch)? = sum;
        }
        dense.solve_in_place(k, dense_rhs)?;
        for (idx, &coeff) in dense_rhs.iter().take(k).enumerate() {
            if coeff == 0.0 {
                continue;
            }
            let basis_col = dense
                .basis
                .get(idx * dim..(idx + 1) * dim)
                .ok_or(Error::DimensionMismatch)?;
            for (dst, &entry) in out.iter_mut().zip(basis_col) {
                *dst -= coeff * entry;
            }
        }
        Ok(())
    }
}

/// Scratch buffers used to evaluate one normal-equation residual without allocating.
#[derive(Clone, Debug)]
struct ResidualScratch {
    image: IndexVec<StdCol, f64>,
    /// Row-length workspace reused as the dense-column RHS buffer during `factorize_schur`.
    product: IndexVec<StdRow, f64>,
    next: IndexVec<StdRow, f64>,
}

impl ResidualScratch {
    /// Computes `rhs - (A D A^T + S) x` into `self.next` and returns its infinity norm.
    fn compute(
        &mut self,
        op: NormalOperator<'_>,
        rhs: &IndexVec<StdRow, f64>,
        x: &IndexVec<StdRow, f64>,
    ) -> Result<f64, Error> {
        if self.next.len() != rhs.len() || self.next.len() != x.len() {
            return Err(Error::DimensionMismatch);
        }
        op.form.mul_transpose_into(x, &mut self.image)?;
        for (col, slot) in self.image.iter_mut() {
            *slot *= *op.weights.get_checked(col)?;
        }
        op.form.mul_into(&self.image, &mut self.product)?;
        self.next.as_mut_slice().copy_from_slice(rhs.as_slice());
        if self.next.axpy(-1.0, &self.product).is_err() {
            return Err(Error::DimensionMismatch);
        }
        for (row, slot) in self.next.iter_mut() {
            *slot -= *op.shifts.get_checked(row)? * *x.get_checked(row)?;
        }
        Ok(self.next.norm_inf())
    }
}

/// Reusable numeric, SMW, and iterative-refinement scratch buffers for [`NormalFactor`].
#[derive(Clone, Debug)]
struct NormalScratch {
    work: IndexVec<Step, f64>,
    visited: IndexVec<Step, Option<Step>>,
    pattern: Vec<Step>,
    col_end: IndexVec<Step, usize>,
    dense_rhs: Vec<f64>,
    trial: IndexVec<StdRow, f64>,
    residual: IndexVec<StdRow, f64>,
    eval: ResidualScratch,
}

impl NormalScratch {
    fn new(dim: usize, col_count: usize, dense_count: usize) -> Self {
        Self {
            work: IndexVec::constant(dim, 0.0),
            visited: IndexVec::constant(dim, None),
            pattern: Vec::new(),
            col_end: IndexVec::constant(dim, 0),
            dense_rhs: vec![0.0; dense_count],
            trial: IndexVec::constant(dim, 0.0),
            residual: IndexVec::constant(dim, 0.0),
            eval: ResidualScratch {
                image: IndexVec::constant(col_count, 0.0),
                product: IndexVec::constant(dim, 0.0),
                next: IndexVec::constant(dim, 0.0),
            },
        }
    }

    fn reset_factor(&mut self, symbolic: &SymbolicPattern) -> Result<(), Error> {
        let dim = symbolic.dim();
        self.visited.fill(dim, None);
        self.work.fill(dim, 0.0);
        self.pattern.clear();
        let starts = symbolic
            .col_ptrs()
            .get(..dim)
            .ok_or(Error::DimensionMismatch)?;
        self.col_end.as_mut_slice().copy_from_slice(starts);
        Ok(())
    }
}

/// Dense Cholesky factor `G` of `C = I_k + U^T M_s^{-1} U` and basis `V = M_s^{-1} U`.
#[derive(Clone, Debug)]
struct DenseSchur {
    /// Row-major `k x k` lower-triangular Cholesky factor `G`.
    chol: Vec<f64>,
    /// Column-major `dim x k` buffer storing columns of `V = M_s^{-1} U`.
    basis: Vec<f64>,
}

impl DenseSchur {
    fn new(dim: usize, dense_count: usize) -> Result<Self, Error> {
        let chol_len = dense_count
            .checked_mul(dense_count)
            .ok_or(Error::DimensionMismatch)?;
        let basis_len = dense_count
            .checked_mul(dim)
            .ok_or(Error::DimensionMismatch)?;
        Ok(Self {
            chol: vec![0.0; chol_len],
            basis: vec![0.0; basis_len],
        })
    }

    /// Runs lower-triangular Cholesky in place on the `k x k` matrix in `self.chol`.
    fn cholesky_in_place(&mut self, k: usize) -> bool {
        for col in 0..k {
            let Some(&initial_diag) = self.chol.get(col * k + col) else {
                return false;
            };
            let mut diag = initial_diag;
            for prev in 0..col {
                let Some(&entry) = self.chol.get(col * k + prev) else {
                    return false;
                };
                diag -= entry * entry;
            }
            if !diag.is_finite() || diag.total_cmp(&SCHUR_MIN_PIVOT).is_lt() {
                return false;
            }
            let root = diag.sqrt();
            let inv = 1.0 / root;
            if !root.is_finite() || !inv.is_finite() {
                return false;
            }
            let Some(slot) = self.chol.get_mut(col * k + col) else {
                return false;
            };
            *slot = root;
            for row in (col + 1)..k {
                let Some(&initial_sum) = self.chol.get(row * k + col) else {
                    return false;
                };
                let mut sum = initial_sum;
                for prev in 0..col {
                    let (Some(&left), Some(&right)) =
                        (self.chol.get(row * k + prev), self.chol.get(col * k + prev))
                    else {
                        return false;
                    };
                    sum -= left * right;
                }
                let value = sum * inv;
                if !value.is_finite() {
                    return false;
                }
                let Some(slot) = self.chol.get_mut(row * k + col) else {
                    return false;
                };
                *slot = value;
            }
        }
        true
    }

    /// Solves `G G^T x = rhs` in place on `rhs`.
    fn solve_in_place(&self, k: usize, rhs: &mut [f64]) -> Result<(), Error> {
        for row in 0..k {
            let mut sum = *rhs.get(row).ok_or(Error::DimensionMismatch)?;
            for col in 0..row {
                sum -= *self
                    .chol
                    .get(row * k + col)
                    .ok_or(Error::DimensionMismatch)?
                    * *rhs.get(col).ok_or(Error::DimensionMismatch)?;
            }
            let diag = *self
                .chol
                .get(row * k + row)
                .ok_or(Error::DimensionMismatch)?;
            *rhs.get_mut(row).ok_or(Error::DimensionMismatch)? = sum / diag;
        }
        for row in (0..k).rev() {
            let mut sum = *rhs.get(row).ok_or(Error::DimensionMismatch)?;
            for col in (row + 1)..k {
                sum -= *self
                    .chol
                    .get(col * k + row)
                    .ok_or(Error::DimensionMismatch)?
                    * *rhs.get(col).ok_or(Error::DimensionMismatch)?;
            }
            let diag = *self
                .chol
                .get(row * k + row)
                .ok_or(Error::DimensionMismatch)?;
            *rhs.get_mut(row).ok_or(Error::DimensionMismatch)? = sum / diag;
        }
        Ok(())
    }
}

/// Symbolic and numeric factorization of `A D A^T + diag(shifts)`.
#[derive(Clone, Debug)]
pub(crate) struct NormalFactor {
    symbolic: SymbolicPattern,
    values: Vec<f64>,
    pivot_inv: IndexVec<Step, f64>,
    shifts: IndexVec<StdRow, f64>,
    dense: Option<DenseSchur>,
    scratch: NormalScratch,
}

impl NormalFactor {
    /// Splits dense columns and analyzes the static CSC pattern of `M_s` under `order`.
    ///
    /// Work is charged and stop conditions are polled after every row.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `order` does not cover the rows of `form`.
    pub(crate) fn analyze(
        form: &StandardForm<'_>,
        order: Elimination,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, NormalFactor>, Error> {
        let split = DenseSplit::classify(form.matrix(), MAX_DENSE_COLS)?;
        Self::from_split(form, split, order, control)
    }

    fn from_split(
        form: &StandardForm<'_>,
        split: DenseSplit,
        order: Elimination,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<StopKind, NormalFactor>, Error> {
        let symbolic = match SymbolicPattern::analyze(form.matrix(), split, order, control)? {
            ControlFlow::Continue(symbolic) => symbolic,
            ControlFlow::Break(stop) => return Ok(ControlFlow::Break(stop)),
        };
        let dim = symbolic.dim();
        let dense_count = symbolic.split().dense_cols().len();
        let nnz = symbolic.nnz();
        let dense = if dense_count > 0 && dim > 0 {
            Some(DenseSchur::new(dim, dense_count)?)
        } else {
            None
        };
        Ok(ControlFlow::Continue(NormalFactor {
            symbolic,
            values: vec![0.0; nnz],
            pivot_inv: IndexVec::constant(dim, 0.0),
            shifts: IndexVec::constant(dim, 0.0),
            dense,
            scratch: NormalScratch::new(dim, form.col_count(), dense_count),
        }))
    }

    /// Returns the number of strictly lower-triangular nonzeros in `L`.
    #[cfg(test)]
    pub(crate) fn fill(&self) -> usize {
        self.symbolic.nnz()
    }

    /// Returns the number of dense columns currently handled by SMW.
    #[cfg(test)]
    pub(crate) fn dense_col_count(&self) -> usize {
        if self.dense.is_some() {
            self.symbolic.split().dense_cols().len()
        } else {
            0
        }
    }

    /// Returns the operations of one solve with the current factor and SMW complement.
    pub(crate) fn solve_ops(&self) -> Ops {
        let dim = self.symbolic.dim();
        let sparse = self.symbolic.nnz().saturating_mul(2).saturating_add(dim);
        let dense = if self.dense.is_some() {
            let k = self.symbolic.split().dense_cols().len();
            k.saturating_mul(dim)
                .saturating_mul(2)
                .saturating_add(k.saturating_mul(k))
        } else {
            0
        };
        Ops::new(usize_to_u64(sparse.saturating_add(dense)))
    }

    /// Returns the actual diagonal shift vector `S` applied during the last factorization.
    pub(crate) const fn shifts(&self) -> &IndexVec<StdRow, f64> {
        &self.shifts
    }

    /// Computes the numeric factorization for column weights `weights` and relative shift
    /// `regularization`.
    ///
    /// Reuses all preallocated CSC storage. If dense Schur factorization becomes
    /// numerically indefinite or non-finite, rebuilds `symbolic` once with all columns
    /// included sparsely and factorizes again.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `weights` has the wrong length, or
    /// [`Error::NumericalFailure`] on a non-finite, negative, or collapsed pivot.
    pub(crate) fn factorize(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        regularization: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        if weights.len() != form.col_count() {
            return Err(Error::DimensionMismatch);
        }
        if self.symbolic.dim() == 0 {
            return Ok(None);
        }
        if let Some(stop) = self.factorize_sparse(form, weights, regularization, control)? {
            return Ok(Some(stop));
        }
        if self.dense.is_some() {
            match self.factorize_schur(form, weights, control)? {
                SchurStatus::Ready => Ok(None),
                SchurStatus::Stopped(stop) => Ok(Some(stop)),
                SchurStatus::Indefinite => {
                    self.fallback_to_sparse(form, weights, regularization, control)
                }
            }
        } else {
            Ok(None)
        }
    }

    fn factorize_sparse(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        regularization: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let dim = self.symbolic.dim();
        self.scratch.reset_factor(&self.symbolic)?;
        for raw in (0_u32..).take(dim) {
            let ops = self.factorize_step(form, weights, regularization, Step::new(raw))?;
            let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
            if let Some(stop) = control.stop_reason() {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Computes step `step` of `L` into the flat static CSC buffer without allocating.
    fn factorize_step(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        regularization: f64,
        step: Step,
    ) -> Result<u64, Error> {
        let mut ops = 1_u64;
        let (diagonal_s, dense_diag) = self.scatter_row(form, weights, step, &mut ops)?;
        let total_diag = diagonal_s + dense_diag;
        let shift = regularization * total_diag;
        if !diagonal_s.is_finite() || !dense_diag.is_finite() || !shift.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierFactor,
            });
        }
        let row = *self.symbolic.order().steps().get_checked(step)?;
        *self.shifts.get_checked_mut(row)? = shift;
        let mut pivot = diagonal_s + shift;
        let row_idx = self.symbolic.row_idx();
        let col_ptrs = self.symbolic.col_ptrs();
        while let Some(source) = self.scratch.pattern.pop() {
            let value = std::mem::replace(self.scratch.work.get_checked_mut(source)?, 0.0);
            let col_pos = u32_to_usize(source.get());
            let start = *col_ptrs.get(col_pos).ok_or(Error::DimensionMismatch)?;
            let end_slot = self.scratch.col_end.get_checked_mut(source)?;
            let end = *end_slot;
            let entries = self
                .values
                .get(start..end)
                .ok_or(Error::DimensionMismatch)?;
            let targets = row_idx.get(start..end).ok_or(Error::DimensionMismatch)?;
            for (&target, &coeff) in targets.iter().zip(entries) {
                *self.scratch.work.get_checked_mut(target)? -= coeff * value;
            }
            ops += usize_to_u64(entries.len()) + 1;
            let multiplier = value * *self.pivot_inv.get_checked(source)?;
            pivot -= multiplier * value;
            let expected = *row_idx.get(end).ok_or(Error::DimensionMismatch)?;
            if expected != step {
                return Err(Error::DimensionMismatch);
            }
            *self.values.get_mut(end).ok_or(Error::DimensionMismatch)? = multiplier;
            *end_slot = end.checked_add(1).ok_or(Error::DimensionMismatch)?;
        }
        let inverse = 1.0 / pivot;
        let collapsed =
            shift.total_cmp(&0.0).is_gt() && pivot.total_cmp(&(PIVOT_SHIFT_FLOOR * shift)).is_lt();
        if !pivot.is_finite() || pivot.total_cmp(&0.0).is_le() || collapsed || !inverse.is_finite()
        {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierFactor,
            });
        }
        *self.pivot_inv.get_checked_mut(step)? = inverse;
        Ok(ops)
    }

    /// Scatters sparse row contributions into `work`, records the `L` pattern, and returns
    /// `(sparse_diagonal, dense_diagonal)`.
    fn scatter_row(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        step: Step,
        ops: &mut u64,
    ) -> Result<(f64, f64), Error> {
        let row = *self.symbolic.order().steps().get_checked(step)?;
        let (cols, coeffs) = form.matrix().row(row).ok_or(Error::DimensionMismatch)?;
        let mut diagonal_s = 0.0;
        let mut dense_diag = 0.0;
        *self.scratch.visited.get_checked_mut(step)? = Some(step);
        self.scratch.pattern.clear();
        let split = self.symbolic.split();
        let has_sparse = !split.sparse_cols().is_empty();
        let ranks = self.symbolic.order().ranks();
        let parents = self.symbolic.parents();
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            let scaled = coeff * *weights.get_checked(col)?;
            if !has_sparse || !split.is_sparse(col) {
                dense_diag += scaled * coeff;
                continue;
            }
            let (rows, others) = form.matrix().col(col).ok_or(Error::DimensionMismatch)?;
            *ops += usize_to_u64(rows.len());
            for (&other, &value) in rows.iter().zip(others) {
                let mut cursor = *ranks.get_checked(other)?;
                if cursor > step {
                    continue;
                }
                if cursor == step {
                    diagonal_s += scaled * value;
                    continue;
                }
                *self.scratch.work.get_checked_mut(cursor)? += scaled * value;
                let start = self.scratch.pattern.len();
                while *self.scratch.visited.get_checked(cursor)? != Some(step) {
                    *self.scratch.visited.get_checked_mut(cursor)? = Some(step);
                    self.scratch.pattern.push(cursor);
                    cursor = parents
                        .get_checked(cursor)?
                        .ok_or(Error::DimensionMismatch)?;
                }
                if let Some(path) = self.scratch.pattern.get_mut(start..) {
                    path.reverse();
                }
            }
        }
        Ok((diagonal_s, dense_diag))
    }

    fn factorize_schur(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<SchurStatus, Error> {
        let Some(mut dense) = self.dense.take() else {
            return Ok(SchurStatus::Ready);
        };
        let dim = self.symbolic.dim();
        let k = self.symbolic.split().dense_cols().len();
        let sparse_ops = Ops::new(usize_to_u64(
            self.symbolic.nnz().saturating_mul(2).saturating_add(dim),
        ));
        let mut status = SchurStatus::Ready;
        for idx in 0..k {
            let col = *self
                .symbolic
                .split()
                .dense_cols()
                .get(idx)
                .ok_or(Error::DimensionMismatch)?;
            let weight = *weights.get_checked(col)?;
            if !weight.is_finite() || weight.total_cmp(&0.0).is_lt() {
                status = SchurStatus::Indefinite;
                break;
            }
            let scale = weight.sqrt();
            self.scratch.eval.product.as_mut_slice().fill(0.0);
            let (rows, coeffs) = form.matrix().col(col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                *self.scratch.eval.product.get_checked_mut(row)? = scale * coeff;
            }
            let dst = dense
                .basis
                .get_mut(idx * dim..(idx + 1) * dim)
                .ok_or(Error::DimensionMismatch)?;
            Self::solve_sparse_into(
                &self.symbolic,
                &self.values,
                &self.pivot_inv,
                &mut self.scratch.work,
                self.scratch.eval.product.as_slice(),
                dst,
            )?;
            if dst.iter().any(|value| !value.is_finite()) {
                status = SchurStatus::Indefinite;
                break;
            }
            let _ = control.record(CounterFamily::Factorisation, sparse_ops);
            if let Some(stop) = control.stop_reason() {
                status = SchurStatus::Stopped(stop);
                break;
            }
        }
        if matches!(status, SchurStatus::Ready) {
            let ok = self.assemble_and_factor_schur(form, weights, &mut dense)?;
            let chol_ops = usize_to_u64(k.saturating_mul(k).saturating_mul(k) / 3 + 1);
            let _ = control.record(CounterFamily::Factorisation, Ops::new(chol_ops));
            if !ok {
                status = SchurStatus::Indefinite;
            }
        }
        self.dense = Some(dense);
        Ok(status)
    }

    fn assemble_and_factor_schur(
        &self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        dense: &mut DenseSchur,
    ) -> Result<bool, Error> {
        let dim = self.symbolic.dim();
        let dense_cols = self.symbolic.split().dense_cols();
        let k = dense_cols.len();
        dense.chol.fill(0.0);
        for (i, &col_i) in dense_cols.iter().enumerate() {
            let scale_i = (*weights.get_checked(col_i)?).sqrt();
            let (rows, coeffs) = form.matrix().col(col_i).ok_or(Error::DimensionMismatch)?;
            for j in 0..=i {
                let basis_j = dense
                    .basis
                    .get(j * dim..(j + 1) * dim)
                    .ok_or(Error::DimensionMismatch)?;
                let mut sum = if i == j { 1.0 } else { 0.0 };
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    let entry = *basis_j
                        .get(u32_to_usize(row.get()))
                        .ok_or(Error::DimensionMismatch)?;
                    sum += scale_i * coeff * entry;
                }
                if !sum.is_finite() {
                    return Ok(false);
                }
                *dense
                    .chol
                    .get_mut(i * k + j)
                    .ok_or(Error::DimensionMismatch)? = sum;
            }
        }
        Ok(dense.cholesky_in_place(k))
    }

    fn fallback_to_sparse(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        regularization: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let order = self.symbolic.order().clone();
        let split = DenseSplit::all_sparse(form.matrix().col_count());
        let symbolic = match SymbolicPattern::analyze(form.matrix(), split, order, control)? {
            ControlFlow::Continue(symbolic) => symbolic,
            ControlFlow::Break(stop) => return Ok(Some(stop)),
        };
        let nnz = symbolic.nnz();
        self.symbolic = symbolic;
        self.values.resize(nnz, 0.0);
        self.dense = None;
        self.scratch.dense_rhs.clear();
        self.factorize_sparse(form, weights, regularization, control)
    }

    fn solve_sparse_into(
        symbolic: &SymbolicPattern,
        values: &[f64],
        pivot_inv: &IndexVec<Step, f64>,
        work: &mut IndexVec<Step, f64>,
        rhs: &[f64],
        out: &mut [f64],
    ) -> Result<(), Error> {
        let dim = symbolic.dim();
        if rhs.len() != dim || out.len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let steps = symbolic.order().steps();
        for (step, &row) in steps.iter() {
            *work.get_checked_mut(step)? = *rhs
                .get(u32_to_usize(row.get()))
                .ok_or(Error::DimensionMismatch)?;
        }
        let row_idx = symbolic.row_idx();
        for raw in (0_u32..).take(dim) {
            let step = Step::new(raw);
            let value = *work.get_checked(step)?;
            if value != 0.0 {
                let range = symbolic.col_range(step).ok_or(Error::DimensionMismatch)?;
                let targets = row_idx.get(range.clone()).ok_or(Error::DimensionMismatch)?;
                let entries = values.get(range).ok_or(Error::DimensionMismatch)?;
                for (&target, &coeff) in targets.iter().zip(entries) {
                    *work.get_checked_mut(target)? -= coeff * value;
                }
            }
        }
        for (step, value) in work.iter_mut() {
            *value *= *pivot_inv.get_checked(step)?;
        }
        let count = TableKind::BarrierSteps.checked_len(dim)?;
        for raw in (0..count).rev() {
            let step = Step::new(raw);
            let mut value = *work.get_checked(step)?;
            let range = symbolic.col_range(step).ok_or(Error::DimensionMismatch)?;
            let targets = row_idx.get(range.clone()).ok_or(Error::DimensionMismatch)?;
            let entries = values.get(range).ok_or(Error::DimensionMismatch)?;
            for (&target, &coeff) in targets.iter().zip(entries) {
                value -= coeff * *work.get_checked(target)?;
            }
            *work.get_checked_mut(step)? = value;
        }
        let ranks = symbolic.order().ranks();
        for (idx, slot) in out.iter_mut().enumerate() {
            let row = TableKind::BarrierRows.key_from_usize(idx)?;
            *slot = *work.get_checked(*ranks.get_checked(row)?)?;
        }
        Ok(())
    }

    /// Solves `(A D A^T + S) x = rhs`, skipping refinement once the relative residual is
    /// already at or below [`REFINE_TARGET`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched vector lengths, or
    /// [`Error::NumericalFailure`] when the solve produces a non-finite value.
    pub(crate) fn solve(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        rhs: &IndexVec<StdRow, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<IndexVec<StdRow, f64>, Error> {
        let dim = self.symbolic.dim();
        if rhs.len() != dim || weights.len() != form.col_count() {
            return Err(Error::DimensionMismatch);
        }
        if dim == 0 {
            return Ok(IndexVec::new());
        }
        let rhs_norm = rhs.norm_inf();
        if rhs_norm.total_cmp(&0.0).is_eq() {
            return Ok(IndexVec::constant(dim, 0.0));
        }
        let solve_ops = self.solve_ops();
        let scan = Ops::new(usize_to_u64(form.matrix().nnz().saturating_mul(2)));
        let op = NormalOperator {
            form,
            weights,
            shifts: &self.shifts,
        };
        let factor = FactorSlices {
            symbolic: &self.symbolic,
            values: &self.values,
            pivot_inv: &self.pivot_inv,
            dense: self.dense.as_ref(),
        };
        let mut best: IndexVec<StdRow, f64> = IndexVec::constant(dim, 0.0);
        factor.solve_once(
            op,
            &mut self.scratch.work,
            &mut self.scratch.dense_rhs,
            rhs.as_slice(),
            best.as_mut_slice(),
        )?;
        let mut norm = self.scratch.eval.compute(op, rhs, &best)?;
        std::mem::swap(&mut self.scratch.residual, &mut self.scratch.eval.next);
        let _ = control.record(CounterFamily::Factorisation, solve_ops);
        let _ = control.record(CounterFamily::Scan, scan);
        if !norm.is_finite() || !best.norm_inf().is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierSolve,
            });
        }
        let target = REFINE_TARGET * rhs_norm;
        if norm.total_cmp(&target).is_le() {
            return Ok(best);
        }
        for _ in 0..MAX_REFINEMENTS {
            if norm.total_cmp(&target).is_le() || control.is_stopped() {
                break;
            }
            factor.solve_once(
                op,
                &mut self.scratch.work,
                &mut self.scratch.dense_rhs,
                self.scratch.residual.as_slice(),
                self.scratch.trial.as_mut_slice(),
            )?;
            if self.scratch.trial.axpy(1.0, &best).is_err() {
                return Err(Error::DimensionMismatch);
            }
            let next_norm = self.scratch.eval.compute(op, rhs, &self.scratch.trial)?;
            let _ = control.record(CounterFamily::Factorisation, solve_ops);
            let _ = control.record(CounterFamily::Scan, scan);
            if !next_norm.is_finite() || next_norm.total_cmp(&(0.5 * norm)).is_gt() {
                break;
            }
            std::mem::swap(&mut best, &mut self.scratch.trial);
            std::mem::swap(&mut self.scratch.residual, &mut self.scratch.eval.next);
            norm = next_norm;
        }
        Ok(best)
    }
}
