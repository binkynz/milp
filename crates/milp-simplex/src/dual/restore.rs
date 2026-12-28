//! Full recomputation, phase changes, cost shifts, and recovery.
//!
//! Every path recomputes duals before placing nonbasic columns, because the bound a boxed
//! column rests on depends on the sign of its reduced cost.

use super::bounds::BoxBounds;
use super::{DualEngine, Step};
use crate::basis::PricingWeights;
use crate::error::Error;
use crate::outcome::PhaseOutcome;
use crate::slot::{self, Col};
use crate::state::Status;
use crate::vector::Table;

/// Smallest cost perturbation, as a multiple of the local dual tolerance.
const PERTURB_FACTOR: f64 = 50.0;

impl DualEngine<'_, '_> {
    pub(super) fn start(&mut self) -> Result<Step, Error> {
        if self.core.factor().is_none() {
            let _ = self.rebuild_factor()?;
        }
        // Devex weights only mean something against a framework this solve has recorded.
        if matches!(self.core.weights(), PricingWeights::Devex { .. }) {
            self.restart_weights()?;
        }
        self.settle()?;
        Ok(Step::Continue)
    }

    /// Recomputes the state under original costs, entering Phase I when bound flips
    /// cannot restore dual feasibility.
    pub(super) fn settle(&mut self) -> Result<(), Error> {
        self.clear_shifts();
        self.core.recompute_duals(self.model, self.control)?;
        if self.aux_bounds.is_none() && !self.place_nonbasics()? {
            self.aux_bounds = Some(BoxBounds::RECESSION);
        }
        if self.aux_bounds.is_some() {
            let _ = self.place_nonbasics()?;
        }
        self.recompute_primals()
    }

    /// Rebuilds the factorization mid-solve, keeping cost shifts and absorbing residual
    /// dual infeasibility into new ones. A fallback to the logical basis drops all shifts.
    pub(super) fn refresh(&mut self) -> Result<(), Error> {
        if !self.rebuild_factor()? {
            return self.settle();
        }
        self.core.recompute_duals(self.model, self.control)?;
        self.apply_shifts()?;
        if !self.place_nonbasics()? {
            self.shift_violations()?;
        }
        self.recompute_primals()
    }

    /// Returns from the Phase I boxes to the working bounds. Requires fresh duals.
    pub(super) fn leave_box_phase(&mut self) -> Result<(), Error> {
        self.aux_bounds = None;
        let _ = self.place_nonbasics()?;
        self.recompute_primals()
    }

    /// Retries a failed pivot on a fresh factorization, then from the logical basis.
    pub(super) fn recover(&mut self) -> Result<Step, Error> {
        if !self.progress.begin_retry() {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if self.is_dirty() {
            self.refresh()?;
        } else {
            self.reset_to_logical()?;
            self.settle()?;
        }
        Ok(Step::Continue)
    }

    /// Leaves `core` at original costs and bounds, then returns `outcome`.
    pub(super) fn finish(mut self, outcome: PhaseOutcome) -> Result<PhaseOutcome, Error> {
        let unusable = matches!(outcome, PhaseOutcome::NumericalLimit);
        if unusable || self.aux_bounds.is_some() || self.is_dirty() {
            match self.restore_original() {
                Err(err) if Self::is_recoverable(err) => {
                    self.core.reset_to_logical(self.model, self.control)?;
                    self.restore_original()?;
                }
                result => result?,
            }
        }
        Ok(outcome)
    }

    fn restore_original(&mut self) -> Result<(), Error> {
        self.clear_shifts();
        self.core.recompute_duals(self.model, self.control)?;
        self.leave_box_phase()
    }

    /// Refactorizes the active basis, repairing singular slots or falling back to the
    /// logical basis when singular. Returns `false` when the basis changed (and weights
    /// were restarted).
    pub(super) fn rebuild_factor(&mut self) -> Result<bool, Error> {
        match self.core.refactorize_or_repair(self.model, self.control) {
            Ok(true) => Ok(true),
            Ok(false) => {
                // Singular-slot repair replaced basic columns, so edge norms and Devex
                // reference framework must be restarted against the new basis.
                self.restart_weights()?;
                Ok(false)
            }
            Err(err) if Self::is_recoverable(err) => {
                // The old factors no longer describe the partition.
                self.core.invalidate_factor();
                self.reset_to_logical()?;
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    fn reset_to_logical(&mut self) -> Result<(), Error> {
        if !self.progress.begin_logical_reset() {
            return Err(Error::NumericalFailure {
                stage: "dual_logical_reset",
            });
        }
        self.core.reset_to_logical(self.model, self.control)?;
        self.restart_weights()
    }

    fn recompute_primals(&mut self) -> Result<(), Error> {
        self.core.recompute_primal_basic(self.model, self.control)?;
        self.progress.pivots_since_recompute = 0;
        Ok(())
    }

    /// Rests every nonbasic column on the bound matching its reduced cost. Returns `false`
    /// if some column stays dual infeasible because it has no such bound.
    fn place_nonbasics(&mut self) -> Result<bool, Error> {
        let mut feasible = true;
        for idx in 0..self.core.state().col_count() {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            let next = self.range(col)?.place(status, rc, tol);
            feasible &= next.dual_violation(rc, tol) <= 0.0;
            self.rest_at(col, next)?;
        }
        Ok(feasible)
    }

    /// Returns the column at `idx` and its status when it is nonbasic.
    fn nonbasic(&self, idx: usize) -> Result<Option<(Col, Status)>, Error> {
        let col = slot::key_from_usize::<Col>("dual.cols", idx)?;
        let status = self
            .core
            .state()
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        Ok(status.is_nonbasic().then_some((col, status)))
    }

    /// Moves nonbasic `col` to `status` and to the matching bound of the current phase.
    pub(super) fn rest_at(&mut self, col: Col, status: Status) -> Result<(), Error> {
        self.core
            .state_mut()
            .partition_mut()
            .set_nonbasic_status(col, status)?;
        if self.aux_bounds.is_none() && status.is_at_bound() {
            return self.core.sync_nonbasic_primal(col);
        }
        let value = self.range(col)?.resting(status)?;
        *self.core.state_mut().primal_mut().at_mut(col)? = value;
        Ok(())
    }

    fn clear_shifts(&mut self) {
        if self.progress.is_shifted {
            self.shifts.as_mut_slice().fill(0.0);
            self.progress.is_shifted = false;
        }
    }

    /// Adds `delta` to the working cost of nonbasic `col`.
    fn shift_nonbasic(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        *self.shifts.at_mut(col)? += delta;
        *self.core.state_mut().reduced_costs_mut().at_mut(col)? += delta;
        self.progress.is_shifted = true;
        Ok(())
    }

    /// Moves reduced costs away from zero by random amounts to break degenerate ties.
    pub(super) fn perturb(&mut self) -> Result<(), Error> {
        for idx in 0..self.core.state().col_count() {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            let sign = match status {
                Status::AtLower => 1.0,
                Status::AtUpper => -1.0,
                Status::SuperBasic | Status::Fixed | Status::Basic { .. } => continue,
            };
            let amount = PERTURB_FACTOR * (1.0 + self.progress.rng.next_f64());
            let delta = sign * amount * self.dual_tol(col)?;
            self.shift_nonbasic(col, delta)?;
        }
        Ok(())
    }

    /// Zeroes the reduced cost of every column that no bound can make dual feasible.
    fn shift_violations(&mut self) -> Result<(), Error> {
        for idx in 0..self.core.state().col_count() {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            let rc = self.reduced_cost(col)?;
            if status.dual_violation(rc, self.dual_tol(col)?) > 0.0 {
                self.shift_nonbasic(col, -rc)?;
            }
        }
        Ok(())
    }

    /// Adds the effect of cost shifts to duals just recomputed from original costs:
    /// `dy = B^-T p_B`, `y += dy`, and `rc_N += p_N - N^T dy`.
    fn apply_shifts(&mut self) -> Result<(), Error> {
        if !self.progress.is_shifted {
            return Ok(());
        }
        self.unit.clear();
        for (position, &col) in self.core.state().partition().basic_cols().iter() {
            let shift = self.shifts.at(col)?;
            if shift != 0.0 {
                self.unit.set(position, shift)?;
            }
        }
        self.core.solve_btran_sparse_with(
            &self.unit,
            &mut self.rho,
            &mut self.work,
            &mut self.solve_scratch,
        )?;
        self.price_row()?;
        for &row in self.rho.touched() {
            let delta = self.rho.get(row).ok_or(Error::DimensionMismatch)?;
            *self.core.state_mut().dual_mut().at_mut(row)? += delta;
        }
        for idx in 0..self.core.state().col_count() {
            let Some((col, _)) = self.nonbasic(idx)? else {
                continue;
            };
            let priced = self.row_vals.get(col).ok_or(Error::DimensionMismatch)?;
            let delta = self.shifts.at(col)? - priced;
            *self.core.state_mut().reduced_costs_mut().at_mut(col)? += delta;
        }
        Ok(())
    }
}
