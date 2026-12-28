//! Single-owner basis manager pairing a [`Partition`] with its optional [`Factorization`]
//! and [`RefactorTrigger`], plus sparse column extraction.

use milp_core::clock::Ops;
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Scattered};
#[cfg(test)]
use milp_core::util::i64_to_f64;
use milp_core::util::usize_to_u64;

use super::partition::{ColumnKind, Partition, Status, classify_col, logical_col};
use super::{EvalEnv, Iterate, SimplexWorkspace};
use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::factor::{DfsScratch, FactorAttempt, Factorization, UpdateScratch};
use crate::engine::scale::Scaling;
use crate::error::{Error, Stage, TableKind};
#[cfg(test)]
use crate::model::Model;
use crate::policy::{Numerics, RefactorReason, RefactorTrigger};
use crate::slot::{Col, LpRow, Position};

/// Escalated Markowitz thresholds tried when factorization hits numerical growth/failure.
const MARKOWITZ_LADDER: [f64; 2] = [0.5, 0.99];

/// Outcome returned by [`Basis::pivot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PivotOutcome {
    /// Eta update and partition exchange succeeded with no refactor trigger.
    Accepted,
    /// Eta update and partition exchange succeeded, and a refactorization is recommended.
    NeedsRefactor(RefactorReason),
    /// Eta update was singular or numerically unstable; basis and partition stayed unchanged.
    SingularUpdate,
}

/// Parameters describing a single basis exchange passed to [`Basis::pivot`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct PivotSpec {
    pub(crate) leaving: Position,
    pub(crate) entering: Col,
    pub(crate) leaving_status: Status,
    pub(crate) residual: f64,
}

/// Disposition of structural columns ejected during basis repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RepairMode {
    /// Place ejected columns at their resting bound.
    RestingBound,
    /// Leave ejected columns free as `SuperBasic` at zero.
    EjectSuperBasic,
}

/// Summary of one [`Basis::refactorize_or_repair`] call.
#[derive(Clone, Debug)]
pub(crate) struct RepairReport {
    /// Basis slots replaced with their uncovered row logicals (`(slot, replaced_col, status)`).
    pub(crate) repaired_slots: Vec<(Position, Col, Status)>,
}

impl RepairReport {
    /// Returns `true` when no basis slot needed replacement.
    #[must_use]
    pub(crate) fn is_intact(&self) -> bool {
        self.repaired_slots.is_empty()
    }
}

/// Single-owner basis manager pairing a [`Partition`] with its optional [`Factorization`]
/// and [`RefactorTrigger`]. Zero `pub *_mut` backdoors exist.
#[derive(Clone, Debug)]
pub(crate) struct Basis {
    partition: Partition,
    factor: Option<Factorization>,
    trigger: RefactorTrigger,
}

impl Basis {
    /// Creates an initial all-logical basis over `view`.
    pub(crate) fn new_logical(view: WorkingView<'_>, numerics: &Numerics) -> Result<Basis, Error> {
        let bounds = view.model().bounds().keys().map(|col| {
            view.col_bounds(col)
                .unwrap_or_else(milp_core::domain::Interval::unbounded)
        });
        let partition = Partition::new_logical(bounds, view.var_count(), view.row_count())?;
        Ok(Basis {
            partition,
            factor: None,
            trigger: numerics.refactor_trigger(),
        })
    }

    /// Creates a basis adopting a pre-built `partition` (for example from postsolve recovery).
    #[must_use]
    pub(crate) fn from_partition(partition: Partition, numerics: &Numerics) -> Basis {
        Basis {
            partition,
            factor: None,
            trigger: numerics.refactor_trigger(),
        }
    }

    /// Borrows the active basis [`Partition`].
    #[must_use]
    pub(crate) const fn partition(&self) -> &Partition {
        &self.partition
    }

    /// Returns `true` when an LU factorization is currently cached.
    #[must_use]
    pub(crate) const fn has_factor(&self) -> bool {
        self.factor.is_some()
    }

    /// Returns the number of Forrest-Tomlin etas applied since the last refactorization,
    /// or `None` when no factorization exists.
    #[must_use]
    pub(crate) fn eta_count(&self) -> Option<usize> {
        self.factor.as_ref().map(Factorization::eta_count)
    }

    /// Returns the current nonzero count of the factorization (at least `1` when missing).
    #[must_use]
    pub(crate) fn factor_nnz_hint(&self) -> usize {
        self.factor
            .as_ref()
            .map_or(1, |factor| factor.current_nnz().max(1))
    }

    /// Clears the cached LU factorization so subsequent solves cannot reuse stale factors.
    pub(crate) fn invalidate_factor(&mut self) {
        self.factor = None;
    }

    /// Updates the nonbasic status of `col` without altering the basis partition.
    pub(crate) fn set_nonbasic_status(&mut self, col: Col, next: Status) -> Result<(), Error> {
        self.partition.set_nonbasic_status(col, next)
    }

    /// Replaces the basis with the all-logical partition and drops stale factors.
    pub(crate) fn reset_to_logical(
        &mut self,
        view: WorkingView<'_>,
        scaling: &Scaling,
        iterate: &mut Iterate,
        numerics: &Numerics,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let bounds = view.model().bounds().keys().map(|col| {
            view.col_bounds(col)
                .unwrap_or_else(milp_core::domain::Interval::unbounded)
        });
        self.partition = Partition::new_logical(bounds, view.var_count(), view.row_count())?;
        self.factor = None;
        iterate.sync_all_nonbasic_primals(view, scaling, &self.partition)?;
        let dim = view.row_count();
        let columns = Self::build_logical_columns(dim)?;
        let ops = Ops::new(usize_to_u64(dim));
        let _ = control.record_refactorization(ops);
        let factor =
            factor_with_escalation(dim, &columns, numerics, numerics.markowitz_tol().get())?;
        self.factor = Some(factor);
        Ok(())
    }

    /// Ensures a factorization is present, building one if missing.
    #[cfg(test)]
    pub(crate) fn ensure_factor(
        &mut self,
        model: &Model,
        scaling: &Scaling,
        numerics: &Numerics,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if self.factor.is_none() {
            self.refactorize(model, scaling, numerics, control)?;
        }
        Ok(())
    }

    /// Ensures a factorization is present using pre-scaled `lp`, building one if missing.
    pub(crate) fn ensure_factor_scaled(
        &mut self,
        lp: &ScaledLp,
        numerics: &Numerics,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if self.factor.is_none() {
            self.refactorize_scaled(lp, numerics, control)?;
        }
        Ok(())
    }

    /// Rebuilds the basis LU factorization from pre-scaled `lp` with Markowitz escalation.
    pub(crate) fn refactorize_scaled(
        &mut self,
        lp: &ScaledLp,
        numerics: &Numerics,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim = lp.row_count();
        let columns = build_basis_columns_scaled(lp, &self.partition)?;
        let ops = Ops::new(usize_to_u64(columns.nnz().max(dim)));
        let _ = control.record_refactorization(ops);
        let factor =
            factor_with_escalation(dim, &columns, numerics, numerics.markowitz_tol().get())?;
        self.factor = Some(factor);
        Ok(())
    }

    /// Rebuilds the basis LU factorization with Markowitz threshold escalation.
    #[cfg(test)]
    pub(crate) fn refactorize(
        &mut self,
        model: &Model,
        scaling: &Scaling,
        numerics: &Numerics,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim = model.row_count();
        let columns = build_basis_columns(model, scaling, &self.partition)?;
        let ops = Ops::new(usize_to_u64(columns.nnz().max(dim)));
        let _ = control.record_refactorization(ops);
        let factor =
            factor_with_escalation(dim, &columns, numerics, numerics.markowitz_tol().get())?;
        self.factor = Some(factor);
        Ok(())
    }

    /// Refactorizes the active basis atomically, replacing singular/dependent slots with
    /// uncovered row logicals when partial rank deficiency occurs.
    ///
    /// Returns a [`RepairReport`] listing any slots ejected; ejected columns are synced
    /// to their resting bound or set to `0.0` (for `SuperBasic`) in `iterate`.
    pub(crate) fn refactorize_or_repair(
        &mut self,
        env: EvalEnv<'_>,
        iterate: &mut Iterate,
        mode: RepairMode,
        control: &mut RunControl<'_>,
    ) -> Result<RepairReport, Error> {
        let view = env.view;
        let lp = env.lp;
        let numerics = env.numerics;
        let eject_to_superbasic = matches!(mode, RepairMode::EjectSuperBasic);
        let dim = lp.row_count();
        let columns = build_basis_columns_scaled(lp, &self.partition)?;
        let ops = Ops::new(usize_to_u64(columns.nnz().max(dim)));
        let _ = control.record_refactorization(ops);
        let base_tol = numerics.markowitz_tol().get();
        let (missing_rows, singular_cols) =
            match Factorization::factorize_attempt(dim, &columns, numerics, base_tol) {
                Ok(FactorAttempt::Factored(factor)) => {
                    self.factor = Some(*factor);
                    return Ok(RepairReport {
                        repaired_slots: Vec::new(),
                    });
                }
                Ok(FactorAttempt::Singular {
                    missing_rows,
                    singular_cols,
                    ..
                }) => (missing_rows, singular_cols),
                Err(err @ Error::NumericalFailure { .. }) => {
                    let factor = escalate_markowitz(dim, &columns, numerics, base_tol, err)?;
                    self.factor = Some(factor);
                    return Ok(RepairReport {
                        repaired_slots: Vec::new(),
                    });
                }
                Err(other) => return Err(other),
            };
        if missing_rows.len() != singular_cols.len() || missing_rows.is_empty() {
            return Err(Error::SingularBasis {
                rank: dim.saturating_sub(missing_rows.len()),
                dim,
            });
        }
        for &row in &missing_rows {
            let logical = logical_col(lp.var_count(), row)?;
            if self.partition.is_basic(logical) {
                return Err(Error::SingularBasis {
                    rank: dim.saturating_sub(missing_rows.len()),
                    dim,
                });
            }
        }
        self.factor = None;
        let mut repaired_slots = Vec::with_capacity(singular_cols.len());
        for (&slot, &row) in singular_cols.iter().zip(&missing_rows) {
            let logical = logical_col(lp.var_count(), row)?;
            let leaving_col = self
                .partition
                .basic_col(slot)
                .ok_or(Error::DimensionMismatch)?;
            let leaving_status = if eject_to_superbasic {
                Status::SuperBasic
            } else {
                Status::default_nonbasic(view.ext_col_bounds(leaving_col)?).0
            };
            let _ = self.partition.pivot(slot, logical, leaving_status)?;
            if leaving_status.is_at_bound() {
                iterate.sync_nonbasic_primal_scaled(lp, &self.partition, leaving_col)?;
            } else if let Some(slot_x) = iterate.primal.get_mut(leaving_col) {
                *slot_x = 0.0;
            }
            repaired_slots.push((slot, leaving_col, leaving_status));
        }
        let repaired_cols = build_basis_columns_scaled(lp, &self.partition)?;
        let repair_ops = Ops::new(usize_to_u64(repaired_cols.nnz().max(dim)));
        let _ = control.record_refactorization(repair_ops);
        let factor = factor_with_escalation(dim, &repaired_cols, numerics, base_tol)?;
        self.factor = Some(factor);
        Ok(RepairReport { repaired_slots })
    }

    /// Performs a basis column replacement with Forrest-Tomlin eta update, feeding real
    /// pivot `residual` drift into [`RefactorTrigger::check`].
    pub(crate) fn pivot(
        &mut self,
        env: EvalEnv<'_>,
        spec: PivotSpec,
        workspace: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PivotOutcome, Error> {
        extract_col_scaled(env.lp, spec.entering, &mut workspace.tableau.spike)?;
        let Some(factor) = self.factor.as_mut() else {
            return Err(Error::NumericalFailure {
                stage: Stage::MissingFactor,
            });
        };
        let update_res = factor.update_sparse(
            spec.leaving,
            &workspace.tableau.spike,
            env.numerics,
            UpdateScratch {
                factor: &mut workspace.factor,
                work: &mut workspace.tableau.work,
            },
        );
        if matches!(
            update_res,
            Err(Error::SingularBasis { .. } | Error::NumericalFailure { .. })
        ) {
            return Ok(PivotOutcome::SingularUpdate);
        }
        update_res?;

        let _ = self
            .partition
            .pivot(spec.leaving, spec.entering, spec.leaving_status)?;
        let ops = Ops::new(usize_to_u64(factor.current_nnz().max(1)));
        let _ = control.record_update(ops);
        Ok(
            match self
                .trigger
                .check(factor.eta_count(), factor.fill_ratio(), spec.residual)
            {
                Some(reason) => PivotOutcome::NeedsRefactor(reason),
                None => PivotOutcome::Accepted,
            },
        )
    }

    /// Solves `B x = rhs` into `out` reusing `dfs`.
    pub(crate) fn ftran_sparse_with(
        &self,
        rhs: &Scattered<LpRow>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: Stage::MissingFactor,
        })?;
        factor.ftran_sparse_with(rhs, out, work, zero_tol, dfs)
    }

    /// Solves `B^T y = rhs` into `out` reusing `dfs`.
    pub(crate) fn btran_sparse_with(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<LpRow>,
        work: &mut IndexVec<Position, f64>,
        zero_tol: f64,
        dfs: &mut DfsScratch,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: Stage::MissingFactor,
        })?;
        factor.btran_sparse_with(rhs, out, work, zero_tol, dfs)
    }

    fn build_logical_columns(dim: usize) -> Result<Lines<LpRow, f64>, Error> {
        let dim_u32 = TableKind::StateRows.checked_len(dim)?;
        let mut columns = Lines::with_capacity(dim_u32, dim, dim);
        for row_idx in 0..dim {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let _ = columns.push_line(core::iter::once((row, -1.0)))?;
        }
        Ok(columns)
    }
}

fn factor_with_escalation(
    dim: usize,
    columns: &Lines<LpRow, f64>,
    numerics: &Numerics,
    base_tol: f64,
) -> Result<Factorization, Error> {
    match Factorization::factorize_with_tol(dim, columns, numerics, base_tol) {
        Ok(factor) => Ok(factor),
        Err(err @ Error::NumericalFailure { .. }) => {
            escalate_markowitz(dim, columns, numerics, base_tol, err)
        }
        Err(other) => Err(other),
    }
}

fn escalate_markowitz(
    dim: usize,
    columns: &Lines<LpRow, f64>,
    numerics: &Numerics,
    base_tol: f64,
    mut last_err: Error,
) -> Result<Factorization, Error> {
    for escalated in MARKOWITZ_LADDER {
        if escalated <= base_tol {
            continue;
        }
        match Factorization::factorize_with_tol(dim, columns, numerics, escalated) {
            Ok(factor) => return Ok(factor),
            Err(err @ Error::NumericalFailure { .. }) => {
                last_err = err;
            }
            Err(other) => return Err(other),
        }
    }
    Err(last_err)
}

fn build_basis_columns_scaled(
    lp: &ScaledLp,
    partition: &Partition,
) -> Result<Lines<LpRow, f64>, Error> {
    let dim = lp.row_count();
    let dim_u32 = TableKind::StateRows.checked_len(dim)?;
    let var_count = lp.var_count();
    let mut columns = Lines::with_capacity(dim_u32, dim, dim);
    let mut line_buf: Vec<(LpRow, f64)> = Vec::new();
    for (_, &col) in partition.basic_cols().iter() {
        line_buf.clear();
        match classify_col(var_count, dim, col)? {
            ColumnKind::Structural(lp_col) => {
                let (rows, vals) = lp.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
                line_buf.reserve(rows.len());
                for (&row, &val) in rows.iter().zip(vals) {
                    if val == 0.0 {
                        continue;
                    }
                    line_buf.push((row, val));
                }
            }
            ColumnKind::Logical(row) => {
                line_buf.push((row, -1.0));
            }
        }
        let _ = columns.push_line(line_buf.iter().copied())?;
    }
    Ok(columns)
}

#[cfg(test)]
fn build_basis_columns(
    model: &Model,
    scaling: &Scaling,
    partition: &Partition,
) -> Result<Lines<LpRow, f64>, Error> {
    let dim = model.row_count();
    let dim_u32 = TableKind::StateRows.checked_len(dim)?;
    let var_count = model.var_count();
    let mut columns = Lines::with_capacity(dim_u32, dim, dim);
    let mut line_buf: Vec<(LpRow, f64)> = Vec::new();
    for (_, &col) in partition.basic_cols().iter() {
        line_buf.clear();
        match classify_col(var_count, dim, col)? {
            ColumnKind::Structural(lp_col) => {
                let (rows, coeffs) = model.col(lp_col).ok_or(Error::DimensionMismatch)?;
                line_buf.reserve(rows.len());
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    if coeff == 0 {
                        continue;
                    }
                    let scaled = scaling.scale_coeff(row, lp_col, i64_to_f64(coeff))?;
                    line_buf.push((row, scaled));
                }
            }
            ColumnKind::Logical(row) => {
                line_buf.push((row, -1.0));
            }
        }
        let _ = columns.push_line(line_buf.iter().copied())?;
    }
    Ok(columns)
}

/// Extracts the pre-scaled column vector of extended column `col` into `out`.
pub(crate) fn extract_col_scaled(
    lp: &ScaledLp,
    col: Col,
    out: &mut Scattered<LpRow>,
) -> Result<(), Error> {
    let dim = lp.row_count();
    out.ensure_len(TableKind::StateRows.checked_len(dim)?);
    out.clear();
    match classify_col(lp.var_count(), dim, col)? {
        ColumnKind::Structural(lp_col) => {
            let (rows, vals) = lp.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
            for (&row, &val) in rows.iter().zip(vals) {
                if val == 0.0 {
                    continue;
                }
                out.accumulate(row, val, |acc, delta| acc + delta)?;
            }
        }
        ColumnKind::Logical(row) => {
            out.set(row, -1.0)?;
        }
    }
    Ok(())
}

/// Extracts the scaled column vector of extended column `col` into `out`.
#[cfg(test)]
pub(crate) fn extract_col_sparse(
    model: &Model,
    scaling: &Scaling,
    col: Col,
    out: &mut Scattered<LpRow>,
) -> Result<(), Error> {
    let dim = model.row_count();
    out.ensure_len(TableKind::StateRows.checked_len(dim)?);
    out.clear();
    match classify_col(model.var_count(), dim, col)? {
        ColumnKind::Structural(lp_col) => {
            let (rows, coeffs) = model.col(lp_col).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let val = scaling.scale_coeff(row, lp_col, i64_to_f64(coeff))?;
                out.accumulate(row, val, |acc, delta| acc + delta)?;
            }
        }
        ColumnKind::Logical(row) => {
            out.set(row, -1.0)?;
        }
    }
    Ok(())
}
