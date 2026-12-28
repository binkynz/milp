//! Basis inverse lifecycle, refactorization triggers, algebraic pricing weights,
//! and the single-owner [`SimplexCore`] engine container.

mod trigger;
mod weights;

use milp_core::clock::Ops;
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Scattered};
use milp_core::units::FiniteF64;
use milp_core::util::{i64_to_f64, u32_to_usize, usize_to_u64};

pub use self::trigger::{RefactorReason, RefactorTrigger};
pub use self::weights::{DEFAULT_DEVEX_RESET_PERIOD, PricingWeights};
use crate::counter::RunControl;
use crate::error::Error;
use crate::factor::{FactorAttempt, Factorization, SolveScratch};
use crate::model::Model;
use crate::policy::SimplexPolicy;
use crate::scale::Scaling;
use crate::slot::{self, Col, Position, Row};
use crate::state::{self, ColumnKind, Partition, State, Status};
use crate::vector::Table;

/// Default residual drift multiplier above `primal_tol` / `dual_tol` triggering refactorization.
const DRIFT_FACTOR: f64 = 100.0;

/// Escalated Markowitz thresholds tried when factorization hits numerical growth/failure.
const MARKOWITZ_LADDER: [f64; 2] = [0.5, 0.99];

/// Single-owner simplex basis core pairing problem state, scaling, LU factors,
/// pricing weights, and refactorization triggers.
#[derive(Clone, Debug)]
pub struct SimplexCore {
    policy: SimplexPolicy,
    scaling: Scaling,
    state: State,
    factor: Option<Factorization>,
    weights: PricingWeights,
    trigger: RefactorTrigger,
    recompute_count: u64,
    pivot_spike: Scattered<Row>,
    pivot_marks: Scattered<Position>,
    pivot_work: IndexVec<Position, f64>,
    pivot_scratch: SolveScratch,
}

impl SimplexCore {
    /// Initializes a validated [`SimplexCore`] from `model` and `policy`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidPolicy`] if `policy` fails validation,
    /// [`Error::DimensionMismatch`] on inconsistent indices, or
    /// [`Error::CapacityExceeded`] if extended column counts exceed `u32::MAX`.
    pub fn new(model: &Model, policy: SimplexPolicy) -> Result<SimplexCore, Error> {
        policy.validate()?;
        let scaling = Scaling::compute(model, policy.scaling());
        let state = State::from_model(model, &scaling)?;
        let row_count_u32 = slot::checked_len("basis.rows", model.row_count())?;
        let weights =
            PricingWeights::new(policy.pricing(), row_count_u32, policy.min_edge_weight());
        let drift_raw =
            milp_core::util::f64_max(policy.primal_tol().get(), policy.dual_tol().get())
                * DRIFT_FACTOR;
        let drift_limit = FiniteF64::new(drift_raw).unwrap_or(FiniteF64::ONE);
        let trigger = RefactorTrigger::new(policy.refactor(), drift_limit);
        let mut pivot_work: IndexVec<Position, f64> = IndexVec::with_capacity(model.row_count());
        pivot_work.fill(model.row_count(), 0.0);
        Ok(SimplexCore {
            policy,
            scaling,
            state,
            factor: None,
            weights,
            trigger,
            recompute_count: 0,
            pivot_spike: Scattered::new(row_count_u32),
            pivot_marks: Scattered::new(row_count_u32),
            pivot_work,
            pivot_scratch: SolveScratch::default(),
        })
    }

    /// Returns the validated [`SimplexPolicy`].
    #[must_use]
    pub const fn policy(&self) -> &SimplexPolicy {
        &self.policy
    }

    /// Returns the active dyadic [`Scaling`].
    #[must_use]
    pub const fn scaling(&self) -> &Scaling {
        &self.scaling
    }

    /// Returns the working [`State`].
    #[must_use]
    pub const fn state(&self) -> &State {
        &self.state
    }

    /// Returns mutable access to the working [`State`].
    #[must_use]
    pub const fn state_mut(&mut self) -> &mut State {
        &mut self.state
    }

    /// Returns the active [`Factorization`], if already built.
    #[must_use]
    pub const fn factor(&self) -> Option<&Factorization> {
        self.factor.as_ref()
    }

    /// Returns the active algebraic [`PricingWeights`].
    #[must_use]
    pub const fn weights(&self) -> &PricingWeights {
        &self.weights
    }

    /// Returns mutable access to the active [`PricingWeights`].
    #[must_use]
    pub const fn weights_mut(&mut self) -> &mut PricingWeights {
        &mut self.weights
    }

    /// Returns the [`RefactorTrigger`] governing basis rebuilds.
    #[must_use]
    pub const fn trigger(&self) -> &RefactorTrigger {
        &self.trigger
    }

    /// Returns the total number of full dual or primal recomputations executed so far.
    #[cfg_attr(not(test), expect(dead_code, reason = "consumed by LP engine modules"))]
    #[must_use]
    pub(crate) const fn recompute_count(&self) -> u64 {
        self.recompute_count
    }

    /// Clears the cached LU factorization so subsequent solves cannot reuse a stale basis.
    pub(crate) fn invalidate_factor(&mut self) {
        self.factor = None;
    }

    /// Installs the solved scaling, state, and factor from a fallback attempt while
    /// preserving the caller's original policy and refactor trigger configuration.
    ///
    /// Pricing weights are reset to match the newly installed basis cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`Error::CapacityExceeded`] if the row count exceeds `u32::MAX`.
    pub(crate) fn install_fallback(&mut self, fallback: SimplexCore) -> Result<(), Error> {
        let row_count = slot::checked_len("basis.rows", fallback.state.row_count())?;
        self.scaling = fallback.scaling;
        self.state = fallback.state;
        self.factor = fallback.factor;
        self.weights.reset(row_count);
        self.recompute_count = self
            .recompute_count
            .saturating_add(fallback.recompute_count);
        Ok(())
    }

    /// Resets the partition to the all-logical basis, resets edge weights, zeroes
    /// superbasic primals while syncing bound primals, invalidates any stale factor,
    /// and refactorizes the fresh logical basis.
    ///
    /// # Errors
    ///
    /// Propagates errors from partition construction, primal sync, or refactorization.
    pub(crate) fn reset_to_logical(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let row_count = model.row_count();
        let row_count_u32 = slot::checked_len("basis.rows", row_count)?;
        let logical = Partition::new_logical(self.state.bounds(), row_count)?;
        *self.state.partition_mut() = logical;
        self.weights.reset(row_count_u32);
        self.state.sync_all_nonbasic_primals(&self.scaling)?;
        self.invalidate_factor();
        self.refactorize(model, control)
    }

    /// Synchronizes a single nonbasic column primal using the internal scaling.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub(crate) fn sync_nonbasic_primal(&mut self, col: Col) -> Result<(), Error> {
        self.state.sync_nonbasic_primal(col, &self.scaling)
    }

    /// Solves `B x = rhs` into `out` via hyper-sparse reach-based FTRAN.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet, or
    /// propagates errors from [`Factorization::ftran_sparse`].
    pub(crate) fn solve_ftran_sparse(
        &self,
        rhs: &Scattered<Row>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.ftran_sparse(rhs, out, work, self.policy.zero_tol().get())
    }

    /// Solves `B x = rhs` into `out` reusing `scratch` to avoid per-call allocations.
    pub(crate) fn solve_ftran_sparse_with(
        &self,
        rhs: &Scattered<Row>,
        out: &mut Scattered<Position>,
        work: &mut IndexVec<Position, f64>,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.ftran_sparse_with(rhs, out, work, self.policy.zero_tol().get(), scratch)
    }

    /// Solves `B^T y = rhs` into `out` via hyper-sparse reach-based BTRAN.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet, or
    /// propagates errors from [`Factorization::btran_sparse`].
    pub(crate) fn solve_btran_sparse(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<Row>,
        work: &mut IndexVec<Position, f64>,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.btran_sparse(rhs, out, work, self.policy.zero_tol().get())
    }

    /// Solves `B^T y = rhs` into `out` reusing `scratch` to avoid per-call allocations.
    pub(crate) fn solve_btran_sparse_with(
        &self,
        rhs: &Scattered<Position>,
        out: &mut Scattered<Row>,
        work: &mut IndexVec<Position, f64>,
        scratch: &mut SolveScratch,
    ) -> Result<(), Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.btran_sparse_with(rhs, out, work, self.policy.zero_tol().get(), scratch)
    }

    /// Extracts the scaled column vector of `col` into reusable sparse buffer `out`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds or `out` has
    /// mismatched dimension.
    pub(crate) fn extract_col_sparse(
        &self,
        model: &Model,
        col: Col,
        out: &mut Scattered<Row>,
    ) -> Result<(), Error> {
        fill_col_sparse(model, &self.scaling, col, out)
    }

    /// Rebuilds the basis LU factorization from the active partition in `self.state`.
    ///
    /// Escalates Markowitz threshold (`policy -> 0.5 -> 0.99`) when factorization hits
    /// numerical growth or pivot failure.
    ///
    /// # Errors
    ///
    /// Returns [`Error::SingularBasis`], [`Error::NumericalFailure`],
    /// [`Error::DimensionMismatch`], or [`Error::CapacityExceeded`].
    pub fn refactorize(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim = model.row_count();
        let columns = build_basis_columns(model, &self.scaling, &self.state)?;
        let ops = Ops::new(usize_to_u64(columns.nnz().max(dim)));
        let _ = control.record_refactorization(ops);
        let factor = self.factor_with_escalation(dim, &columns)?;
        self.factor = Some(factor);
        Ok(())
    }

    /// Refactorizes the active basis, replacing only singular/dependent slots with their
    /// uncovered row logicals when partial rank deficiency occurs.
    ///
    /// Returns `Ok(true)` if the partition stayed intact, `Ok(false)` if one or more
    /// singular slots were repaired with logicals.
    pub(crate) fn refactorize_or_repair(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let dim = model.row_count();
        let columns = build_basis_columns(model, &self.scaling, &self.state)?;
        let ops = Ops::new(usize_to_u64(columns.nnz().max(dim)));
        let _ = control.record_refactorization(ops);
        let base_tol = self.policy.markowitz_tol().get();
        let (missing_rows, singular_cols) =
            match Factorization::factorize_attempt(dim, &columns, &self.policy, base_tol) {
                Ok(FactorAttempt::Factored(factor)) => {
                    self.factor = Some(*factor);
                    return Ok(true);
                }
                Ok(FactorAttempt::Singular {
                    missing_rows,
                    singular_cols,
                    ..
                }) => (missing_rows, singular_cols),
                Err(err @ Error::NumericalFailure { .. }) => {
                    let factor = self.escalate_markowitz(dim, &columns, err)?;
                    self.factor = Some(factor);
                    return Ok(true);
                }
                Err(other) => return Err(other),
            };
        if missing_rows.len() != singular_cols.len() || missing_rows.is_empty() {
            return Err(Error::SingularBasis {
                rank: dim.saturating_sub(missing_rows.len()),
                dim,
            });
        }
        // Validate every replacement logical is currently nonbasic before mutating the partition.
        for &row in &missing_rows {
            let logical = state::logical_col(model.var_count(), row)?;
            if self.state.partition().is_basic(logical) {
                return Err(Error::SingularBasis {
                    rank: dim.saturating_sub(missing_rows.len()),
                    dim,
                });
            }
        }
        // Drop stale factors before mutating the partition so errors never leave a mismatch.
        self.factor = None;
        for (&slot, &row) in singular_cols.iter().zip(&missing_rows) {
            let logical = state::logical_col(model.var_count(), row)?;
            let leaving_col = self
                .state
                .partition()
                .basic_col(slot)
                .ok_or(Error::DimensionMismatch)?;
            let leaving_status = Status::default_nonbasic(self.state.col_bounds(leaving_col)?).0;
            let _ = self
                .state
                .partition_mut()
                .pivot(slot, logical, leaving_status)?;
            if leaving_status.is_at_bound() {
                self.state
                    .sync_nonbasic_primal(leaving_col, &self.scaling)?;
            } else {
                *self.state.primal_mut().at_mut(leaving_col)? = 0.0;
            }
        }
        let repaired_cols = build_basis_columns(model, &self.scaling, &self.state)?;
        let repair_ops = Ops::new(usize_to_u64(repaired_cols.nnz().max(dim)));
        let _ = control.record_refactorization(repair_ops);
        let factor = self.factor_with_escalation(dim, &repaired_cols)?;
        self.factor = Some(factor);
        Ok(false)
    }

    fn factor_with_escalation(
        &self,
        dim: usize,
        columns: &Lines<Row, f64>,
    ) -> Result<Factorization, Error> {
        let base_tol = self.policy.markowitz_tol().get();
        match Factorization::factorize_with_tol(dim, columns, &self.policy, base_tol) {
            Ok(factor) => Ok(factor),
            Err(err @ Error::NumericalFailure { .. }) => self.escalate_markowitz(dim, columns, err),
            Err(other) => Err(other),
        }
    }

    fn escalate_markowitz(
        &self,
        dim: usize,
        columns: &Lines<Row, f64>,
        mut last_err: Error,
    ) -> Result<Factorization, Error> {
        let base_tol = self.policy.markowitz_tol().get();
        for escalated in MARKOWITZ_LADDER {
            if escalated <= base_tol {
                continue;
            }
            match Factorization::factorize_with_tol(dim, columns, &self.policy, escalated) {
                Ok(factor) => return Ok(factor),
                Err(err @ Error::NumericalFailure { .. }) => {
                    last_err = err;
                }
                Err(other) => return Err(other),
            }
        }
        Err(last_err)
    }

    /// Ensures a factorization is present, building one if missing.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SimplexCore::refactorize`].
    pub fn ensure_factor(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if self.factor.is_none() {
            self.refactorize(model, control)?;
        }
        Ok(())
    }

    /// Checks whether the current basis factorization needs rebuilding.
    #[must_use]
    pub fn check_refactor(&self, residual: f64) -> Option<RefactorReason> {
        let Some(factor) = &self.factor else {
            return Some(RefactorReason::Initial);
        };
        self.trigger
            .check(factor.eta_count(), factor.fill_ratio(), residual)
    }

    /// Solves `B x = rhs` using the active basis factorization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet, or
    /// propagates errors from [`Factorization::ftran`].
    pub fn solve_ftran(&self, rhs: &IndexVec<Row, f64>) -> Result<IndexVec<Position, f64>, Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.ftran(rhs)
    }

    /// Solves `B^T y = rhs` using the active basis factorization.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet, or
    /// propagates errors from [`Factorization::btran`].
    pub fn solve_btran(&self, rhs: &IndexVec<Position, f64>) -> Result<IndexVec<Row, f64>, Error> {
        let factor = self.factor.as_ref().ok_or(Error::NumericalFailure {
            stage: "missing_factor",
        })?;
        factor.btran(rhs)
    }

    /// Extracts the scaled column vector of extended column `col` in row space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] when `col` is out of bounds.
    pub fn extract_col(&self, model: &Model, col: Col) -> Result<IndexVec<Row, f64>, Error> {
        let dim = model.row_count();
        let mut spike: IndexVec<Row, f64> = IndexVec::with_capacity(dim);
        spike.fill(dim, 0.0);
        match state::classify_col(model.var_count(), dim, col)? {
            ColumnKind::Structural(var) => {
                let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    if let Some(slot_val) = spike.get_mut(row) {
                        *slot_val = self.scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    }
                }
            }
            ColumnKind::Logical(row) => {
                if let Some(slot_val) = spike.get_mut(row) {
                    *slot_val = -1.0;
                }
            }
        }
        Ok(spike)
    }

    /// Recomputes scaled dual multipliers `y = B^-T c_B` and reduced costs `d = c - A^T y`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet or solve fails,
    /// or [`Error::DimensionMismatch`] on inconsistent indices.
    pub fn recompute_duals(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim = model.row_count();
        let mut c_basic: IndexVec<Position, f64> = IndexVec::with_capacity(dim);
        for (_, &col) in self.state.partition().basic_cols().iter() {
            let cost = self.state.col_cost(col)?;
            let _ = c_basic.push(cost)?;
        }
        let dual = self.solve_btran(&c_basic)?;
        self.recompute_count = self.recompute_count.saturating_add(1);
        let ops = Ops::new(usize_to_u64(model.nnz().max(dim)));
        let _ = control.record_residual_check(ops);

        for (row, &y) in dual.iter() {
            if let Some(slot_y) = self.state.dual_mut().get_mut(row) {
                *slot_y = y;
            }
        }
        for var_idx in 0..model.var_count() {
            let var = slot::key_from_usize::<slot::Var>("basis.vars", var_idx)?;
            let mut rc = self.state.costs().at(var)?;
            if let Some((rows, coeffs)) = model.col(var) {
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    let y = self.state.dual().at(row)?;
                    let a = self.scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    rc -= a * y;
                }
            }
            let col = state::structural_col(var);
            *self.state.reduced_costs_mut().at_mut(col)? = rc;
        }
        for row_idx in 0..dim {
            let row = slot::key_from_usize::<Row>("basis.rows", row_idx)?;
            let col = state::logical_col(model.var_count(), row)?;
            let y = self.state.dual().at(row)?;
            *self.state.reduced_costs_mut().at_mut(col)? = y;
        }
        Ok(())
    }

    /// Recomputes scaled basic primal values `x_B = -B^-1 (N x_N)` from nonbasic values.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] if no factorization exists yet or solve fails,
    /// or [`Error::DimensionMismatch`] on inconsistent indices.
    pub fn recompute_primal_basic(
        &mut self,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let dim = model.row_count();
        let var_count = model.var_count();
        let mut rhs: IndexVec<Row, f64> = IndexVec::with_capacity(dim);
        rhs.fill(dim, 0.0);

        let by_col = model.by_col();
        for var_u32 in 0..by_col.line_count() {
            let Some((rows, coeffs)) = by_col.line(var_u32) else {
                continue;
            };
            let var = slot::Var::new(var_u32);
            let col = state::structural_col(var);
            if self.state.partition().is_basic(col) {
                continue;
            }
            let x = self.state.primal().at(col)?;
            if x == 0.0 {
                continue;
            }
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let a = self.scaling.scale_coeff(row, var, i64_to_f64(coeff));
                *rhs.at_mut(row)? -= a * x;
            }
        }
        for row_idx in 0..dim {
            let row = slot::key_from_usize::<Row>("basis.rows", row_idx)?;
            let col = state::logical_col(var_count, row)?;
            if self.state.partition().is_basic(col) {
                continue;
            }
            let s = self.state.primal().at(col)?;
            if s != 0.0 {
                *rhs.at_mut(row)? += s;
            }
        }

        let x_basic = self.solve_ftran(&rhs)?;
        self.recompute_count = self.recompute_count.saturating_add(1);
        let ops = Ops::new(usize_to_u64(model.nnz().max(dim)));
        let _ = control.record_residual_check(ops);

        for (pos, &val) in x_basic.iter() {
            let col = self
                .state
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            if let Some(slot_x) = self.state.primal_mut().get_mut(col) {
                *slot_x = val;
            }
        }
        Ok(())
    }

    /// Performs a basis column replacement with Forrest-Tomlin eta update.
    ///
    /// If the eta update reports singularity or numerical instability, the partition
    /// is left unchanged and [`RefactorReason::SingularUpdate`] is returned so the caller
    /// can refactorize cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DimensionMismatch`] or [`Error::NumericalFailure`] on invalid
    /// state or missing factorization.
    pub fn pivot(
        &mut self,
        model: &Model,
        leaving: Position,
        entering: Col,
        leaving_status: Status,
        control: &mut RunControl<'_>,
    ) -> Result<Option<RefactorReason>, Error> {
        fill_col_sparse(model, &self.scaling, entering, &mut self.pivot_spike)?;
        let pivot_tol = self.policy.pivot_tol().get();
        let zero_tol = self.policy.zero_tol().get();

        let Some(factor) = self.factor.as_mut() else {
            return Err(Error::NumericalFailure {
                stage: "missing_factor",
            });
        };

        let update_res = factor.update_sparse(
            leaving,
            &self.pivot_spike,
            pivot_tol,
            zero_tol,
            &mut self.pivot_marks,
            &mut self.pivot_work,
            &mut self.pivot_scratch,
        );
        if matches!(
            update_res,
            Err(Error::SingularBasis { .. } | Error::NumericalFailure { .. })
        ) {
            return Ok(Some(RefactorReason::SingularUpdate));
        }
        update_res?;

        let _ = self
            .state
            .partition_mut()
            .pivot(leaving, entering, leaving_status)?;
        let ops = Ops::new(usize_to_u64(factor.current_nnz().max(1)));
        let _ = control.record_update(ops);
        Ok(self
            .trigger
            .check(factor.eta_count(), factor.fill_ratio(), 0.0))
    }

    /// Computes the maximum scaled primal equality residual `max_i |A_i x - s_i|`.
    #[must_use]
    pub fn max_primal_residual(&self, model: &Model) -> f64 {
        let mut peak = milp_core::units::Peak::ZERO;
        for row_idx in 0..model.row_count() {
            let (Ok(row), Ok(log_col)) = (
                slot::key_from_usize::<Row>("basis.rows", row_idx),
                slot::key_from_usize::<Row>("basis.rows", row_idx)
                    .and_then(|r| state::logical_col(model.var_count(), r)),
            ) else {
                peak.raise(f64::NAN);
                break;
            };
            let Some(&logical_val) = self.state.primal().get(log_col) else {
                peak.raise(f64::NAN);
                break;
            };
            let mut sum = -logical_val;
            if let Some((vars, coeffs)) = model.row(row) {
                for (&var, &coeff) in vars.iter().zip(coeffs) {
                    let Some(&x) = self.state.primal().get(state::structural_col(var)) else {
                        peak.raise(f64::NAN);
                        return peak.get();
                    };
                    let a = self.scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    sum += a * x;
                }
            }
            peak.raise_abs(sum);
        }
        peak.get()
    }

    /// Computes the maximum scaled basic dual residual `max_p |c_B[p] - B_p^T y|`.
    #[must_use]
    pub fn max_dual_residual(&self, model: &Model) -> f64 {
        let mut peak = milp_core::units::Peak::ZERO;
        for (_, &col) in self.state.partition().basic_cols().iter() {
            let Some(&rc) = self.state.reduced_costs().get(col) else {
                peak.raise(f64::NAN);
                break;
            };
            let mag = match state::classify_col(model.var_count(), model.row_count(), col) {
                Ok(ColumnKind::Structural(_) | ColumnKind::Logical(_)) => rc.abs(),
                Err(_) => f64::INFINITY,
            };
            peak.raise(mag);
        }
        peak.get()
    }
}

fn fill_col_sparse(
    model: &Model,
    scaling: &Scaling,
    col: Col,
    out: &mut Scattered<Row>,
) -> Result<(), Error> {
    let dim = model.row_count();
    if u32_to_usize(out.len()) != dim {
        return Err(Error::DimensionMismatch);
    }
    out.clear();
    match state::classify_col(model.var_count(), dim, col)? {
        ColumnKind::Structural(var) => {
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                if coeff == 0 {
                    continue;
                }
                let val = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                out.accumulate(row, val, |acc, delta| acc + delta)?;
            }
        }
        ColumnKind::Logical(row) => {
            out.set(row, -1.0)?;
        }
    }
    Ok(())
}

fn build_basis_columns(
    model: &Model,
    scaling: &Scaling,
    state: &State,
) -> Result<Lines<Row, f64>, Error> {
    let dim = model.row_count();
    let dim_u32 = slot::checked_len("basis.rows", dim)?;
    let var_count = model.var_count();
    let mut columns = Lines::with_capacity(dim_u32, dim, dim);
    let mut line_buf: Vec<(Row, f64)> = Vec::new();
    for (_, &col) in state.partition().basic_cols().iter() {
        line_buf.clear();
        match state::classify_col(var_count, dim, col)? {
            ColumnKind::Structural(var) => {
                let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
                line_buf.reserve(rows.len());
                for (&row, &coeff) in rows.iter().zip(coeffs) {
                    if coeff == 0 {
                        continue;
                    }
                    let scaled = scaling.scale_coeff(row, var, i64_to_f64(coeff));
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

#[cfg(test)]
mod tests;
