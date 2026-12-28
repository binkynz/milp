//! Full recomputation, phase changes, cost shifts, and recovery for dual simplex.

use milp_core::util::f64_max;

use super::bounds::BoxBounds;
use super::weights::DualWeights;
use super::{DualWork, Engine, PERTURB_GEOM_STEP, SHIFT_CAP_FRACTION, Step};
use crate::engine::phase::PhaseOutcome;
use crate::engine::state::{RepairMode, Status};
use crate::error::{Error, Stage, TableKind};
use crate::slot::Col;

impl Engine<'_, '_> {
    pub(super) fn start(&mut self, work: &mut DualWork<'_>) -> Result<Step, Error> {
        if !self.state.basis.has_factor() {
            let _ = self.rebuild_factor()?;
        }
        let reset_weights = match self.weights {
            DualWeights::Dantzig => false,
            DualWeights::SteepestEdge { .. } => !self.state.basis.partition().is_all_logical(),
            DualWeights::Devex { .. } => true,
        };
        if reset_weights {
            self.weights
                .reset(self.env.lp, self.state.basis.partition())?;
        }
        self.settle(work)?;
        Ok(Step::Continue)
    }

    pub(super) fn settle(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        self.clear_shifts();
        self.state.iterate.recompute_duals(
            self.env.eval(),
            self.env.costs,
            &self.state.basis,
            work.ws,
            self.control,
        )?;
        // Check real working-bound dual feasibility without mutating nonbasic statuses
        // so entering or staying in recession boxes never flips zero-rc columns back and forth.
        self.scope.aux_bounds = if self.is_real_dual_feasible()? {
            None
        } else {
            Some(BoxBounds::RECESSION)
        };
        let _ = self.place_nonbasics()?;
        self.recompute_primals(work)
    }

    pub(super) fn refresh(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        if !self.rebuild_factor()? {
            return self.settle(work);
        }
        self.state.iterate.recompute_duals(
            self.env.eval(),
            self.env.costs,
            &self.state.basis,
            work.ws,
            self.control,
        )?;
        if self.scope.aux_bounds.is_some() && !self.progress.is_shifted() {
            if self.is_real_dual_feasible()? {
                self.scope.aux_bounds = None;
            }
            let _ = self.place_nonbasics()?;
            return self.recompute_primals(work);
        }
        self.apply_shifts(work)?;
        if !self.place_nonbasics()? && !self.shift_violations()? {
            return self.settle(work);
        }
        self.recompute_primals(work)
    }

    /// Returns `true` when every allowed nonbasic column admits a dual-feasible resting
    /// bound under the real working bounds, without mutating any status or primal value.
    fn is_real_dual_feasible(&self) -> Result<bool, Error> {
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            if !self.col_allowed(col) {
                continue;
            }
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            let resting =
                super::bounds::ColumnRange::working(self.env.lp, col)?.place(status, rc, tol);
            if resting.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn leave_box_phase(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        self.scope.aux_bounds = None;
        let _ = self.place_nonbasics()?;
        self.recompute_primals(work)
    }

    pub(super) fn recover(&mut self, work: &mut DualWork<'_>) -> Result<Step, Error> {
        if !self.progress.begin_retry() {
            return Ok(Step::Finish(PhaseOutcome::NumericalLimit));
        }
        if self.is_dirty() {
            self.refresh(work)?;
        } else {
            self.reset_to_logical()?;
            self.settle(work)?;
        }
        Ok(Step::Continue)
    }

    pub(super) fn finish(
        mut self,
        outcome: PhaseOutcome,
        work: &mut DualWork<'_>,
    ) -> Result<PhaseOutcome, Error> {
        let unusable = matches!(outcome, PhaseOutcome::NumericalLimit);
        if unusable || self.scope.aux_bounds.is_some() || self.is_dirty() {
            match self.restore_original(work) {
                Err(err) if Self::is_recoverable(err) => {
                    self.state.basis.reset_to_logical(
                        self.env.view,
                        self.env.scaling,
                        &mut self.state.iterate,
                        self.env.numerics,
                        self.control,
                    )?;
                    self.restore_original(work)?;
                }
                result => result?,
            }
        }
        Ok(outcome)
    }

    fn restore_original(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        self.clear_shifts();
        self.state.iterate.recompute_duals(
            self.env.eval(),
            self.env.costs,
            &self.state.basis,
            work.ws,
            self.control,
        )?;
        self.leave_box_phase(work)
    }

    pub(super) fn rebuild_factor(&mut self) -> Result<bool, Error> {
        match self.state.basis.refactorize_or_repair(
            self.env.eval(),
            &mut self.state.iterate,
            RepairMode::RestingBound,
            self.control,
        ) {
            Ok(report) if report.is_intact() => Ok(true),
            Ok(report) => {
                self.weights.repair_slots(
                    self.env.lp,
                    self.state.basis.partition(),
                    &report.repaired_slots,
                )?;
                Ok(false)
            }
            Err(err) if Self::is_recoverable(err) => {
                self.state.basis.invalidate_factor();
                self.reset_to_logical()?;
                Ok(false)
            }
            Err(err) => Err(err),
        }
    }

    fn reset_to_logical(&mut self) -> Result<(), Error> {
        if !self.progress.begin_logical_reset() {
            return Err(Error::NumericalFailure {
                stage: Stage::DualLogicalReset,
            });
        }
        self.state.basis.reset_to_logical(
            self.env.view,
            self.env.scaling,
            &mut self.state.iterate,
            self.env.numerics,
            self.control,
        )?;
        self.weights
            .reset(self.env.lp, self.state.basis.partition())?;
        Ok(())
    }

    fn recompute_primals(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        self.state.iterate.recompute_primal_basic(
            self.env.eval(),
            &self.state.basis,
            work.ws,
            self.control,
        )?;
        self.rebuild_infeasible_rows(work)?;
        self.progress.reset_recompute();
        Ok(())
    }

    fn place_nonbasics(&mut self) -> Result<bool, Error> {
        let mut feasible = true;
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            if !self.col_allowed(col) {
                self.rest_at(col, status)?;
                continue;
            }
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            let next = self.range(col)?.place(status, rc, tol);
            feasible &= next.dual_violation(rc, tol).total_cmp(&0.0).is_le();
            self.rest_at(col, next)?;
        }
        Ok(feasible)
    }

    fn nonbasic(&self, idx: usize) -> Result<Option<(Col, Status)>, Error> {
        let col = TableKind::DualCols.key_from_usize::<Col>(idx)?;
        let status = self
            .state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        Ok(status.is_nonbasic().then_some((col, status)))
    }

    pub(super) fn rest_at(&mut self, col: Col, status: Status) -> Result<(), Error> {
        self.state.basis.set_nonbasic_status(col, status)?;
        if self.scope.aux_bounds.is_none() && status.is_at_bound() {
            return self.state.iterate.sync_nonbasic_primal_scaled(
                self.env.lp,
                self.state.basis.partition(),
                col,
            );
        }
        let value = self.range(col)?.resting(status)?;
        *self
            .state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    fn clear_shifts(&mut self) {
        if self.progress.is_shifted() {
            self.flip.shifts.as_mut_slice().fill(0.0);
            self.progress.set_shifted(false);
            self.perturb.backoff(PERTURB_GEOM_STEP);
        }
    }

    fn shift_nonbasic(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        *self
            .flip
            .shifts
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? += delta;
        *self
            .state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? += delta;
        self.progress.set_shifted(true);
        Ok(())
    }

    pub(super) fn perturb(&mut self) -> Result<(), Error> {
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            if !self.col_allowed(col) {
                continue;
            }
            let sign = match status {
                Status::AtLower => 1.0,
                Status::AtUpper => -1.0,
                Status::SuperBasic | Status::Fixed | Status::Basic { .. } => continue,
            };
            let delta = sign * self.perturb.next_magnitude(self.dual_tol(col)?);
            self.shift_nonbasic(col, delta)?;
        }
        self.perturb.escalate(PERTURB_GEOM_STEP);
        Ok(())
    }

    /// Shifts small dual-feasibility violations back to zero, returning `false` when any
    /// violation exceeds the capped shift budget so the caller drops shifts and settles.
    fn shift_violations(&mut self) -> Result<bool, Error> {
        let base_cap = SHIFT_CAP_FRACTION * f64_max(1.0, self.flip.cost_norm_inf);
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let Some((col, status)) = self.nonbasic(idx)? else {
                continue;
            };
            if !self.col_allowed(col) {
                continue;
            }
            let rc = self.reduced_cost(col)?;
            let tol = self.dual_tol(col)?;
            if status.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                let prev = self
                    .flip
                    .shifts
                    .get(col)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?;
                let cap = f64_max(base_cap, 1e3 * tol);
                if (prev - rc).abs().total_cmp(&cap).is_gt() {
                    return Ok(false);
                }
                self.shift_nonbasic(col, -rc)?;
            }
        }
        Ok(true)
    }

    fn apply_shifts(&mut self, work: &mut DualWork<'_>) -> Result<(), Error> {
        if !self.progress.is_shifted() {
            return Ok(());
        }
        work.ws.tableau.unit.clear();
        for (position, &col) in self.state.basis.partition().basic_cols().iter() {
            let shift = self
                .flip
                .shifts
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if shift != 0.0 {
                work.ws.tableau.unit.set(position, shift)?;
            }
        }
        self.state.basis.btran_sparse_with(
            &work.ws.tableau.unit,
            &mut work.ws.tableau.rho,
            &mut work.ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut work.ws.factor.dfs,
        )?;
        self.price_row(work)?;
        for &row in work.ws.tableau.rho.touched() {
            let delta = work
                .ws
                .tableau
                .rho
                .get(row)
                .ok_or(Error::DimensionMismatch)?;
            *self
                .state
                .iterate
                .dual
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? += delta;
        }
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let Some((col, _)) = self.nonbasic(idx)? else {
                continue;
            };
            if !self.col_allowed(col) {
                continue;
            }
            let priced = work
                .ws
                .tableau
                .row_vals
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            let shift = self
                .flip
                .shifts
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *self
                .state
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? += shift - priced;
        }
        Ok(())
    }
}
