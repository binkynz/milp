//! Sparse `L D L^T` factorization of the normal equations `A D A^T`.
//!
//! The factorization is up-looking: each row of `L` comes from one sparse triangular
//! solve whose pattern is read off the elimination tree. All tree walks are loops, so
//! stack use does not depend on the problem. A diagonal shift `S`, tiny
//! relative to each row, keeps the system positive definite when rows are dependent.
//! Refinement targets the shifted matrix, and callers account for `S` explicitly, so
//! dependent rows with inconsistent right-hand sides still yield a usable direction.

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::util::{f64_max, usize_to_u64};

use super::ordering::{Elimination, Step};
use super::standard::{StandardForm, StdCol, StdRow};
use crate::counter::{RunControl, StopKind};
use crate::error::{Error, Stage, TableKind};

/// Relative residual at which refinement stops.
const REFINE_TARGET: f64 = 1e-13;

/// Largest number of refinement solves per right-hand side.
const MAX_REFINEMENTS: u32 = 3;

/// Reusable row-scatter and elimination-tree scratch for [`NormalFactor`].
#[derive(Clone, Debug)]
struct NormalScratch {
    work: IndexVec<Step, f64>,
    visited: IndexVec<Step, Option<Step>>,
    pattern: Vec<Step>,
}

impl NormalScratch {
    fn new(dim: usize) -> Self {
        Self {
            work: IndexVec::constant(dim, 0.0),
            visited: IndexVec::constant(dim, None),
            pattern: Vec::new(),
        }
    }

    fn reset(&mut self, dim: usize) {
        self.visited.fill(dim, None);
        self.work.fill(dim, 0.0);
        self.pattern.clear();
    }
}

/// Symbolic and numeric factorization of `A D A^T`.
#[derive(Clone, Debug)]
pub(crate) struct NormalFactor {
    order: Elimination,
    parents: IndexVec<Step, Option<Step>>,
    lower: IndexVec<Step, Vec<(Step, f64)>>,
    /// Reciprocal pivots.
    pivot_inv: IndexVec<Step, f64>,
    /// Diagonal shift added to each row of `A D A^T`.
    shifts: IndexVec<StdRow, f64>,
    scratch: NormalScratch,
    fill: usize,
}

impl NormalFactor {
    /// Analyzes the pattern of `A D A^T` under elimination order `order`.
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
        let dim = form.row_count();
        if order.steps().len() != dim {
            return Err(Error::DimensionMismatch);
        }
        let mut parents: IndexVec<Step, Option<Step>> = IndexVec::constant(dim, None);
        let mut visited: IndexVec<Step, Option<Step>> = IndexVec::constant(dim, None);
        let mut counts: IndexVec<Step, usize> = IndexVec::constant(dim, 0);
        for (step, &row) in order.steps().iter() {
            let mut ops = 1_u64;
            *visited.get_checked_mut(step)? = Some(step);
            let (cols, _) = form.matrix().row(row).ok_or(Error::DimensionMismatch)?;
            for &col in cols {
                let (rows, _) = form.matrix().col(col).ok_or(Error::DimensionMismatch)?;
                ops += usize_to_u64(rows.len());
                for &other in rows {
                    let mut cursor = *order.ranks().get_checked(other)?;
                    if cursor > step {
                        continue;
                    }
                    while *visited.get_checked(cursor)? != Some(step) {
                        *visited.get_checked_mut(cursor)? = Some(step);
                        *counts.get_checked_mut(cursor)? += 1;
                        cursor = *parents.get_checked_mut(cursor)?.get_or_insert(step);
                        ops += 1;
                    }
                }
            }
            let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
            if let Some(stop) = control.stop_reason() {
                return Ok(ControlFlow::Break(stop));
            }
        }
        let fill = counts.as_slice().iter().sum();
        let lower = IndexVec::try_from_iter(
            counts
                .as_slice()
                .iter()
                .map(|&count| Vec::with_capacity(count)),
        )?;
        Ok(ControlFlow::Continue(NormalFactor {
            order,
            parents,
            lower,
            pivot_inv: IndexVec::constant(dim, 0.0),
            shifts: IndexVec::constant(dim, 0.0),
            scratch: NormalScratch::new(dim),
            fill,
        }))
    }

    /// Returns the number of off-diagonal nonzeros in `L`.
    #[cfg(test)]
    pub(crate) const fn fill(&self) -> usize {
        self.fill
    }

    /// Returns the operations of one pair of triangular solves.
    pub(crate) fn solve_ops(&self) -> Ops {
        Ops::new(usize_to_u64(
            self.fill
                .saturating_mul(2)
                .saturating_add(self.pivot_inv.len()),
        ))
    }

    /// Computes the numeric factorization for column weights `weights`, shifting each
    /// diagonal entry up by the fraction `regularization`.
    ///
    /// Work is charged and stop conditions are polled after every pivot. A returned
    /// [`StopKind`] leaves the factorization incomplete and unusable.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `weights` has the wrong length, or
    /// [`Error::NumericalFailure`] on a non-finite or vanishing pivot.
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
        let dim = self.pivot_inv.len();
        self.scratch.reset(dim);
        for column in self.lower.as_mut_slice() {
            column.clear();
        }
        for raw in (0_u32..).take(dim) {
            let ops = self.factorize_step(form, weights, regularization, Step::new(raw))?;
            let _ = control.record(CounterFamily::Factorisation, Ops::new(ops));
            if let Some(stop) = control.stop_reason() {
                return Ok(Some(stop));
            }
        }
        Ok(None)
    }

    /// Computes row `step` of `L` and its pivot, returning the operations spent.
    fn factorize_step(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        regularization: f64,
        step: Step,
    ) -> Result<u64, Error> {
        let mut ops = 1_u64;
        let diagonal = self.scatter_row(form, weights, step, &mut ops)?;
        let shift = regularization * diagonal;
        *self
            .shifts
            .get_checked_mut(*self.order.steps().get_checked(step)?)? = shift;
        let mut pivot = diagonal + shift;
        // Tree paths were stored root first, so reverse order visits children first.
        while let Some(source) = self.scratch.pattern.pop() {
            let value = std::mem::replace(self.scratch.work.get_checked_mut(source)?, 0.0);
            let column = self.lower.get_mut(source).ok_or(Error::DimensionMismatch)?;
            for &(target, coeff) in column.iter() {
                *self.scratch.work.get_checked_mut(target)? -= coeff * value;
            }
            ops += usize_to_u64(column.len()) + 1;
            let multiplier = value * *self.pivot_inv.get_checked(source)?;
            pivot -= multiplier * value;
            column.push((step, multiplier));
        }
        // In exact arithmetic no pivot is smaller than its shift. The maximum would hide a
        // `NaN` pivot, so that is checked separately.
        let denom = f64_max(pivot, shift);
        let inverse = 1.0 / denom;
        if !pivot.is_finite()
            || !denom.is_finite()
            || denom.total_cmp(&0.0).is_le()
            || !inverse.is_finite()
        {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierFactor,
            });
        }
        *self.pivot_inv.get_checked_mut(step)? = inverse;
        Ok(ops)
    }

    /// Scatters row `step` of the permuted `A D A^T` into `work`, collects the pattern of
    /// row `step` of `L`, and returns the diagonal entry.
    fn scatter_row(
        &mut self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        step: Step,
        ops: &mut u64,
    ) -> Result<f64, Error> {
        let row = *self.order.steps().get_checked(step)?;
        let (cols, coeffs) = form.matrix().row(row).ok_or(Error::DimensionMismatch)?;
        let mut diagonal = 0.0;
        *self.scratch.visited.get_checked_mut(step)? = Some(step);
        self.scratch.pattern.clear();
        for (&col, &coeff) in cols.iter().zip(coeffs) {
            let scaled = coeff * *weights.get_checked(col)?;
            let (rows, others) = form.matrix().col(col).ok_or(Error::DimensionMismatch)?;
            *ops += usize_to_u64(rows.len());
            for (&other, &value) in rows.iter().zip(others) {
                let mut cursor = *self.order.ranks().get_checked(other)?;
                if cursor > step {
                    continue;
                }
                if cursor == step {
                    diagonal += scaled * value;
                    continue;
                }
                *self.scratch.work.get_checked_mut(cursor)? += scaled * value;
                let start = self.scratch.pattern.len();
                while *self.scratch.visited.get_checked(cursor)? != Some(step) {
                    *self.scratch.visited.get_checked_mut(cursor)? = Some(step);
                    self.scratch.pattern.push(cursor);
                    cursor = self
                        .parents
                        .get_checked(cursor)?
                        .ok_or(Error::DimensionMismatch)?;
                }
                if let Some(path) = self.scratch.pattern.get_mut(start..) {
                    path.reverse();
                }
            }
        }
        Ok(diagonal)
    }

    /// Solves with the current factors, without refinement.
    fn solve_once(&self, rhs: &IndexVec<StdRow, f64>) -> Result<IndexVec<StdRow, f64>, Error> {
        let mut work: IndexVec<Step, f64> = IndexVec::with_capacity(rhs.len());
        for (_, &row) in self.order.steps().iter() {
            let _ = work.push(*rhs.get_checked(row)?)?;
        }
        for (step, column) in self.lower.iter() {
            let value = *work.get_checked(step)?;
            if value != 0.0 {
                for &(target, coeff) in column {
                    *work.get_checked_mut(target)? -= coeff * value;
                }
            }
        }
        for (step, value) in work.iter_mut() {
            *value *= *self.pivot_inv.get_checked(step)?;
        }
        let count = TableKind::BarrierSteps.checked_len(work.len())?;
        for step in (0..count).rev().map(Step::new) {
            let mut value = *work.get_checked(step)?;
            for &(target, coeff) in self.lower.get(step).ok_or(Error::DimensionMismatch)? {
                value -= coeff * *work.get_checked(target)?;
            }
            *work.get_checked_mut(step)? = value;
        }
        let mut out: IndexVec<StdRow, f64> = IndexVec::constant(rhs.len(), 0.0);
        for (row, slot) in out.iter_mut() {
            *slot = *work.get_checked(*self.order.ranks().get_checked(row)?)?;
        }
        Ok(out)
    }

    /// Returns the diagonal shift `S` of the current factorization.
    pub(crate) const fn shifts(&self) -> &IndexVec<StdRow, f64> {
        &self.shifts
    }

    /// Computes `rhs - (A D A^T + S) x`.
    fn residual(
        &self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        rhs: &IndexVec<StdRow, f64>,
        x: &IndexVec<StdRow, f64>,
    ) -> Result<IndexVec<StdRow, f64>, Error> {
        let mut image = form.mul_transpose(x)?;
        for (col, slot) in image.iter_mut() {
            *slot *= *weights.get_checked(col)?;
        }
        let mut out = rhs.clone();
        if out.axpy(-1.0, &form.mul(&image)?).is_err() {
            return Err(Error::DimensionMismatch);
        }
        for (row, slot) in out.iter_mut() {
            *slot -= *self.shifts.get_checked(row)? * *x.get_checked(row)?;
        }
        Ok(out)
    }

    /// Solves `(A D A^T + S) x = rhs`, refining while the residual is large and still shrinking.
    ///
    /// A stop condition ends refinement early, so callers must poll `control` before relying
    /// on the accuracy of the result.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] on mismatched vector lengths, or
    /// [`Error::NumericalFailure`] when the solve produces a non-finite value.
    pub(crate) fn solve(
        &self,
        form: &StandardForm<'_>,
        weights: &IndexVec<StdCol, f64>,
        rhs: &IndexVec<StdRow, f64>,
        control: &mut RunControl<'_>,
    ) -> Result<IndexVec<StdRow, f64>, Error> {
        if rhs.len() != self.pivot_inv.len() || weights.len() != form.col_count() {
            return Err(Error::DimensionMismatch);
        }
        let scan = Ops::new(usize_to_u64(form.matrix().nnz().saturating_mul(2)));
        let mut best = self.solve_once(rhs)?;
        let mut residual = self.residual(form, weights, rhs, &best)?;
        let _ = control.record(CounterFamily::Factorisation, self.solve_ops());
        let _ = control.record(CounterFamily::Scan, scan);
        let mut norm = residual.norm_inf();
        if !norm.is_finite() || !best.norm_inf().is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::BarrierSolve,
            });
        }
        let target = REFINE_TARGET * rhs.norm_inf();
        for _ in 0..MAX_REFINEMENTS {
            if norm.total_cmp(&target).is_le() || control.is_stopped() {
                break;
            }
            let mut trial = self.solve_once(&residual)?;
            if trial.axpy(1.0, &best).is_err() {
                return Err(Error::DimensionMismatch);
            }
            let next = self.residual(form, weights, rhs, &trial)?;
            let _ = control.record(CounterFamily::Factorisation, self.solve_ops());
            let _ = control.record(CounterFamily::Scan, scan);
            let next_norm = next.norm_inf();
            if !next_norm.is_finite() || next_norm.total_cmp(&(0.5 * norm)).is_gt() {
                break;
            }
            best = trial;
            residual = next;
            norm = next_norm;
        }
        Ok(best)
    }
}
