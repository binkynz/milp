//! Incremental basis exchange, bound flip, and dual updates.
//!
//! Every update here walks only the nonzeros of a transformed column or pivot row.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::util::{i64_to_f64, usize_to_u64};

use super::ratio::Blocking;
use super::weights::{ColWeights, Exchange};
use super::{EnteringCol, Phase, PrimalEngine};
use crate::basis::RefactorReason;
use crate::error::Error;
use crate::slot::Col;
use crate::state::{Status, logical_col, structural_col};

impl PrimalEngine<'_, '_> {
    /// Loads `alpha_col = B^-1 a_q`.
    pub(super) fn transform_entering(&mut self, col: Col) -> Result<(), Error> {
        self.core
            .extract_col_sparse(self.model, col, &mut self.entering_col)?;
        self.core.solve_ftran_sparse_with(
            &self.entering_col,
            &mut self.alpha_col,
            &mut self.pos_work,
            &mut self.solve_scratch,
        )
    }

    /// Recomputes the reduced cost of `col` as `c_q - c_B^T alpha_col`.
    ///
    /// Returns `None` when the corrected value no longer prices the column in.
    pub(super) fn refine_reduced_cost(&mut self, col: Col) -> Result<Option<EnteringCol>, Error> {
        let state = self.core.state();
        let mut rc = match self.phase {
            Phase::Phase1 => 0.0,
            Phase::Phase2 => state.col_cost(col)?,
        };
        for &pos in self.alpha_col.touched() {
            let alpha = self.alpha_col.get(pos).ok_or(Error::DimensionMismatch)?;
            let cost = match self.phase {
                Phase::Phase1 => *self.phase_costs.get(pos).ok_or(Error::DimensionMismatch)?,
                Phase::Phase2 => state.col_cost(self.basic_col(pos)?)?,
            };
            rc -= cost * alpha;
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: "primal_rc_nan",
            });
        }
        let status = state
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        self.set_reduced_cost(col, rc)?;
        let tol = self.core.policy().dual_tol().get();
        Ok(status
            .entering_sign(rc, tol)
            .map(|sign| EnteringCol { col, sign, rc }))
    }

    /// Moves `entering` to its opposite bound without changing the basis.
    pub(super) fn flip(&mut self, entering: EnteringCol, travel: f64) -> Result<(), Error> {
        let side = entering.target_side();
        self.move_basics(entering.sign * travel)?;
        self.set_primal(entering.col, self.bounds.endpoint(entering.col, side)?)?;
        let status = match side {
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        };
        self.core
            .state_mut()
            .partition_mut()
            .set_nonbasic_status(entering.col, status)?;
        self.update_phase_costs()?;
        self.record_step(entering, travel);
        Ok(())
    }

    /// Exchanges `entering` with the blocking basic column.
    ///
    /// Nothing is modified when the pivot proves unreliable: the basis is refactorized,
    /// or the column is rejected if the factorization is already fresh.
    pub(super) fn pivot(&mut self, entering: EnteringCol, blocking: Blocking) -> Result<(), Error> {
        let alpha = self
            .alpha_col
            .get(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        self.btran_rhs.clear();
        self.btran_rhs.set(blocking.pos, 1.0)?;
        self.solve_rho()?;
        let row_alpha = self
            .alpha_row
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        let drift = ((row_alpha - alpha) / alpha).abs();
        if matches!(
            self.core.check_refactor(drift),
            Some(RefactorReason::NumericalDrift { .. } | RefactorReason::SingularUpdate)
        ) {
            return self.refuse_pivot(entering.col);
        }
        let exchange = Exchange {
            entering: entering.col,
            leaving: blocking.col,
            alpha,
        };
        let weight = self.col_weights.entering_weight(
            entering.col,
            &self.alpha_col,
            self.core.state().partition(),
        )?;
        self.compute_edge_dots()?;

        let is_fixed = self.core.state().col_bounds(blocking.col)?.is_fixed();
        let leaving_status = match blocking.side {
            _ if is_fixed => Status::Fixed,
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        };
        let refactor = self.core.pivot(
            self.model,
            blocking.pos,
            entering.col,
            leaving_status,
            self.control,
        )?;
        if !self.core.state().partition().is_basic(entering.col) {
            return self.refuse_pivot(entering.col);
        }
        let _ = self.control.record_primal_pivot();

        self.exchange_primals(entering, blocking)?;
        let dual_step = entering.rc / alpha;
        self.apply_dual_step(dual_step)?;
        let phase_cost = self
            .phase_costs
            .get_mut(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        let leaving_cost = std::mem::replace(phase_cost, 0.0);
        if leaving_cost != 0.0 {
            self.infeasible_count = self.infeasible_count.saturating_sub(1);
        }
        self.set_reduced_cost(entering.col, 0.0)?;
        self.set_reduced_cost(blocking.col, -dual_step - leaving_cost)?;
        self.update_weights(exchange, weight)?;
        self.record_step(entering, blocking.step);
        if refactor.is_some() {
            // Rebuilding recomputes the Phase I costs and duals from scratch.
            return self.rebuild();
        }
        self.update_phase_costs()
    }

    /// Recovers from an unusable pivot in column `col`.
    fn refuse_pivot(&mut self, col: Col) -> Result<(), Error> {
        if self.core.factor().is_some_and(|f| f.eta_count() == 0) {
            self.reject(col);
            return Ok(());
        }
        self.rebuild()
    }

    /// Applies the primal step of a completed basis exchange.
    fn exchange_primals(&mut self, entering: EnteringCol, blocking: Blocking) -> Result<(), Error> {
        let primal = self.core.state().primal();
        let entering_x = *primal.get(entering.col).ok_or(Error::DimensionMismatch)?;
        let leaving_x = *primal.get(blocking.col).ok_or(Error::DimensionMismatch)?;
        let delta = entering.sign * blocking.step;
        self.move_basics(delta)?;
        self.set_primal(entering.col, entering_x + delta)?;
        if blocking.is_past {
            // A zero step leaves the column where it is, so its bound moves instead.
            self.bounds.shift(blocking.col, blocking.side, leaving_x)?;
        }
        let rest = self.bounds.endpoint(blocking.col, blocking.side)?;
        self.set_primal(blocking.col, rest)
    }

    /// Applies `x_B -= delta * alpha_col`.
    fn move_basics(&mut self, delta: f64) -> Result<(), Error> {
        if delta == 0.0 {
            return Ok(());
        }
        for &pos in self.alpha_col.touched() {
            let alpha = self.alpha_col.get(pos).ok_or(Error::DimensionMismatch)?;
            let col = self.basic_col(pos)?;
            let x = self
                .core
                .state_mut()
                .primal_mut()
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)?;
            *x -= delta * alpha;
        }
        Ok(())
    }

    /// Solves `rho = B^-T btran_rhs` and prices it over the nonbasic columns.
    pub(super) fn solve_rho(&mut self) -> Result<(), Error> {
        self.core.solve_btran_sparse_with(
            &self.btran_rhs,
            &mut self.rho,
            &mut self.pos_work,
            &mut self.solve_scratch,
        )?;
        self.alpha_row.clear();
        let partition = self.core.state().partition();
        let scaling = self.core.scaling();
        let mut visited = 0_u64;
        for &row in self.rho.touched() {
            let mult = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
            let (vars, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
            visited = visited.saturating_add(usize_to_u64(vars.len()));
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let col = structural_col(var);
                if !partition.is_basic(col) {
                    let a = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    self.alpha_row
                        .accumulate(col, mult * a, |sum, term| sum + term)?;
                }
            }
            let logical = logical_col(self.model.var_count(), row)?;
            if !partition.is_basic(logical) {
                self.alpha_row.set(logical, -mult)?;
            }
        }
        let _ = self.control.record(CounterFamily::Scan, Ops::new(visited));
        Ok(())
    }

    /// Computes `edge_dots[j] = a_j^T B^-T alpha_col` on the support of `alpha_row` for
    /// steepest-edge pricing.
    fn compute_edge_dots(&mut self) -> Result<(), Error> {
        if !matches!(self.col_weights, ColWeights::SteepestEdge { .. }) {
            return Ok(());
        }
        self.core.solve_btran_sparse_with(
            &self.alpha_col,
            &mut self.edge_rho,
            &mut self.pos_work,
            &mut self.solve_scratch,
        )?;
        self.edge_dots.clear();
        let scaling = self.core.scaling();
        let mut visited = 0_u64;
        for &row in self.edge_rho.touched() {
            let mult = self.edge_rho.get(row).ok_or(Error::DimensionMismatch)?;
            let (vars, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
            visited = visited.saturating_add(usize_to_u64(vars.len()));
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let col = structural_col(var);
                if self.alpha_row.is_marked(col) {
                    let a = scaling.scale_coeff(row, var, i64_to_f64(coeff));
                    self.edge_dots
                        .accumulate(col, mult * a, |sum, term| sum + term)?;
                }
            }
            let logical = logical_col(self.model.var_count(), row)?;
            if self.alpha_row.is_marked(logical) {
                self.edge_dots.set(logical, -mult)?;
            }
        }
        let _ = self.control.record(CounterFamily::Scan, Ops::new(visited));
        Ok(())
    }

    /// Applies `y += step * rho` and `d_j -= step * alpha_row[j]`.
    pub(super) fn apply_dual_step(&mut self, step: f64) -> Result<(), Error> {
        let state = self.core.state_mut();
        for &row in self.rho.touched() {
            let value = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
            let y = state
                .dual_mut()
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)?;
            *y += step * value;
        }
        for &col in self.alpha_row.touched() {
            let value = self.alpha_row.get(col).ok_or(Error::DimensionMismatch)?;
            let rc = state
                .reduced_costs_mut()
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)?;
            *rc -= step * value;
        }
        Ok(())
    }

    /// Updates the pricing weights for a completed exchange.
    fn update_weights(&mut self, exchange: Exchange, entering_weight: f64) -> Result<(), Error> {
        let floor = self.core.policy().min_edge_weight().get();
        self.col_weights.update_steepest_edge(
            exchange,
            entering_weight,
            &self.alpha_row,
            &self.edge_dots,
            floor,
        )?;
        if self
            .col_weights
            .update_devex(exchange, entering_weight, &self.alpha_row, floor)?
        {
            self.col_weights
                .reset_framework(self.core.state().partition());
        }
        Ok(())
    }

    /// Re-prices the Phase I objective after basic columns crossed a bound.
    ///
    /// Only columns on the support of `alpha_col` moved, so one BTRAN of their cost
    /// changes corrects the duals and reduced costs. Overwrites `rho` and `alpha_row`.
    fn update_phase_costs(&mut self) -> Result<(), Error> {
        if self.phase == Phase::Phase2 {
            return Ok(());
        }
        let tol = self.core.policy().primal_tol().get();
        self.btran_rhs.clear();
        let state = self.core.state();
        for &pos in self.alpha_col.touched() {
            let col = state
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = *state.primal().get(col).ok_or(Error::DimensionMismatch)?;
            let next = self.bounds.violation_sign(col, x, tol)?;
            let slot = self
                .phase_costs
                .get_mut(pos)
                .ok_or(Error::DimensionMismatch)?;
            let change = next - *slot;
            if change == 0.0 {
                continue;
            }
            if *slot == 0.0 {
                self.infeasible_count = self.infeasible_count.saturating_add(1);
            } else if next == 0.0 {
                self.infeasible_count = self.infeasible_count.saturating_sub(1);
            }
            *slot = next;
            self.btran_rhs.set(pos, change)?;
        }
        if self.infeasible_count == 0 || self.btran_rhs.touched().is_empty() {
            return Ok(());
        }
        self.solve_rho()?;
        self.apply_dual_step(1.0)
    }

    /// Records a completed step and tracks degeneracy.
    fn record_step(&mut self, entering: EnteringCol, step: f64) {
        self.control.record_iteration();
        let progress = step * entering.rc.abs();
        let state = &mut self.loop_state;
        state.pivots_since_recompute = state.pivots_since_recompute.saturating_add(1);
        if progress
            .total_cmp(&self.core.policy().zero_tol().get())
            .is_gt()
        {
            state.stall_count = 0;
            state.is_bland = false;
        } else {
            state.stall_count = state.stall_count.saturating_add(1);
        }
    }

    /// Overwrites the primal value of `col`.
    fn set_primal(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .core
            .state_mut()
            .primal_mut()
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    /// Overwrites the reduced cost of `col`.
    fn set_reduced_cost(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .core
            .state_mut()
            .reduced_costs_mut()
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }
}
