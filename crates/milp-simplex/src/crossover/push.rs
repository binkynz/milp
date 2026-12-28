//! Primal and dual push phases.
//!
//! The primal push keeps `A x = s` and moves superbasic variables one at a time, so it
//! ends with every bounded nonbasic variable on a bound. The dual push keeps the reduced
//! costs of nonbasic variables on their feasible side while driving those of basic
//! variables to zero, swapping in the nonbasic variable that blocks.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::util::{i64_to_f64, sort_by_score_desc, usize_to_u64};

use super::CrossoverEngine;
use super::ratio::Rule;
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::slot::{self, Col, Position};
use crate::state::{self, Status};
use crate::vector::Table;

/// Nonbasic variable that stops a dual move.
#[derive(Clone, Copy, Debug)]
pub(super) struct DualBlocker {
    pub(super) col: Col,
    /// Move length at which its reduced cost reaches zero, clamped at zero.
    pub(super) ratio: f64,
    pub(super) speed: f64,
}

impl CrossoverEngine<'_> {
    /// Moves every superbasic variable to a bound or into the basis.
    pub(super) fn push_primal(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        let mut pending: Vec<(Col, f64)> = Vec::new();
        for (col, &status) in self.core.state().partition().col_status().iter() {
            if status == Status::SuperBasic {
                let distance = self
                    .nearest_target(col)?
                    .map_or(f64::INFINITY, |(target, _)| target)
                    - self.value(col)?;
                pending.push((col, distance.abs()));
            }
        }
        // The most interior variables claim basis slots first.
        sort_by_score_desc(&mut pending, |&(_, distance)| distance, |&(col, _)| col);
        for (col, _) in pending {
            if let Some(stop) = control.stop_reason() {
                return Ok(Some(stop));
            }
            self.push_primal_col(col, control)?;
        }
        Ok(None)
    }

    /// Returns the nearest finite bound of `col` and its side.
    fn nearest_target(&self, col: Col) -> Result<Option<(f64, BoundSide)>, Error> {
        let value = self.value(col)?;
        let (lower, upper) = self.bounds(col)?;
        Ok(match (lower, upper) {
            (Some(lo), Some(hi)) if (hi - value).total_cmp(&(value - lo)).is_lt() => {
                Some((hi, BoundSide::Upper))
            }
            (Some(lo), _) => Some((lo, BoundSide::Lower)),
            (None, Some(hi)) => Some((hi, BoundSide::Upper)),
            (None, None) => None,
        })
    }

    pub(super) fn push_primal_col(
        &mut self,
        col: Col,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let value = self.value(col)?;
        // Free variables have no bound to reach and are pushed toward zero.
        let (target, status) = match self.nearest_target(col)? {
            Some((bound, side)) => (bound, self.bound_status(col, side)?),
            None => (0.0, Status::SuperBasic),
        };
        let gap = target - value;
        let sign = if gap.total_cmp(&0.0).is_lt() {
            -1.0
        } else {
            1.0
        };
        self.load_image(col, control)?;
        let blocker = self
            .find_blocker(sign, Rule::Face)?
            .filter(|blocker| blocker.step.total_cmp(&gap.abs()).is_lt());
        let Some(blocker) = blocker else {
            self.advance(col, gap)?;
            self.set_value(col, target)?;
            return self
                .core
                .state_mut()
                .partition_mut()
                .set_nonbasic_status(col, status);
        };
        control.record_iteration();
        // A rejected exchange leaves the variable superbasic.
        let is_accepted = self.exchange(
            blocker.position,
            col,
            blocker.status,
            sign * blocker.step,
            control,
        )?;
        if is_accepted {
            let _ = control.record_primal_pivot();
        }
        Ok(())
    }

    /// Drives the reduced costs of basic variables to zero.
    pub(super) fn push_dual(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        self.drop_infeasible_costs()?;
        let rows = slot::checked_len("crossover.rows", self.model.row_count())?;
        for position in (0..rows).map(Position::new) {
            if let Some(stop) = control.stop_reason() {
                return Ok(Some(stop));
            }
            self.push_dual_position(position, control)?;
        }
        self.core.recompute_primal_basic(self.model, control)?;
        Ok(None)
    }

    /// Zeroes nonbasic reduced costs of the wrong sign, as if their costs were shifted.
    fn drop_infeasible_costs(&mut self) -> Result<(), Error> {
        for (col, &status) in self.core.state().partition().col_status().iter() {
            let slot = self.reduced.at_mut(col)?;
            if status.dual_violation(*slot, 0.0).total_cmp(&0.0).is_gt() {
                *slot = 0.0;
            }
        }
        Ok(())
    }

    fn push_dual_position(
        &mut self,
        position: Position,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let leaving = self.basic_col(position)?;
        // A variable away from the bound its reduced cost asks for is not complementary and
        // cannot leave there; the cleanup phase deals with it.
        let Some((bound, side)) = self.pinned_bound(leaving)? else {
            return Ok(());
        };
        let cost = self.reduced.at(leaving)?;
        let sign = match side {
            BoundSide::Lower => 1.0,
            BoundSide::Upper => -1.0,
        };
        let row = self.pivot_row(position, control)?;
        let blocker = self
            .find_dual_blocker(&row, sign)?
            .filter(|blocker| blocker.ratio.total_cmp(&cost.abs()).is_lt());
        let Some(blocker) = blocker else {
            self.shift_costs(&row, cost)?;
            *self.reduced.at_mut(leaving)? = 0.0;
            return Ok(());
        };
        control.record_iteration();
        self.load_image(blocker.col, control)?;
        let status = self.bound_status(leaving, side)?;
        let rate = self.image_at(position)?;
        if rate
            .abs()
            .total_cmp(&self.core.policy().pivot_tol().get())
            .is_le()
        {
            return Ok(());
        }
        let delta = (self.value(leaving)? - bound) / rate;
        if self.exchange(position, blocker.col, status, delta, control)? {
            let _ = control.record_dual_pivot();
            let step = sign * blocker.ratio;
            self.shift_costs(&row, step)?;
            *self.reduced.at_mut(leaving)? = cost - step;
            *self.reduced.at_mut(blocker.col)? = 0.0;
        }
        Ok(())
    }

    /// Computes the nonbasic part of row `position` of `B^-1 [A, -I]`.
    fn pivot_row(
        &mut self,
        position: Position,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(Col, f64)>, Error> {
        // Clearing first drops whatever an earlier failed call left behind.
        self.unit.clear();
        self.unit.set(position, 1.0)?;
        self.core
            .solve_btran_sparse(&self.unit, &mut self.multipliers, &mut self.work)?;
        self.charge_solve(control);

        self.row_values.clear();
        let mut ops = 0_u64;
        for (row, multiplier) in self.multipliers.drain_sorted() {
            let (vars, coeffs) = self.model.row(row).ok_or(Error::DimensionMismatch)?;
            ops = ops.saturating_add(usize_to_u64(vars.len()));
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let scaled = self.core.scaling().scale_coeff(row, var, i64_to_f64(coeff));
                self.row_values.accumulate(
                    state::structural_col(var),
                    scaled * multiplier,
                    |acc, delta| acc + delta,
                )?;
            }
            self.row_values.set(
                state::logical_col(self.model.var_count(), row)?,
                -multiplier,
            )?;
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(ops));
        let mut out = self.row_values.drain_sorted();
        out.retain(|&(col, _)| !self.core.state().partition().is_basic(col));
        Ok(out)
    }

    /// Finds the nonbasic variable whose reduced cost first reaches zero.
    ///
    /// A reduced cost that already has the wrong sign blocks at zero.
    pub(super) fn find_dual_blocker(
        &self,
        row: &[(Col, f64)],
        sign: f64,
    ) -> Result<Option<DualBlocker>, Error> {
        let tol = self.core.policy().dual_tol().get();
        let mut peak = milp_core::units::Peak::ZERO;
        for &(_, value) in row {
            peak.raise_abs(value);
        }
        let largest = peak.get();
        let pivot_tol = self.pivot_floor(largest);
        let mut candidates: Vec<DualBlocker> = Vec::new();
        let mut reach = f64::INFINITY;
        for &(col, value) in row {
            let rate = -sign * value;
            let speed = rate.abs();
            if speed.total_cmp(&pivot_tol).is_le() {
                continue;
            }
            let cost = self.reduced.at(col)?;
            // Distance of the reduced cost from the wrong side of zero.
            let slack = match self.status(col)? {
                Status::AtLower if rate.total_cmp(&0.0).is_lt() => cost,
                Status::AtUpper if rate.total_cmp(&0.0).is_gt() => -cost,
                // Only a zero reduced cost is feasible, so there is no slack to use up.
                Status::SuperBasic => -cost.abs(),
                Status::AtLower | Status::AtUpper | Status::Fixed | Status::Basic { .. } => {
                    continue;
                }
            };
            let signed = slack / speed;
            if !signed.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "crossover_dual_ratio",
                });
            }
            let ratio = milp_core::util::f64_max(signed, 0.0);
            reach = milp_core::util::f64_min(
                reach,
                milp_core::util::f64_max(signed + tol / speed, 0.0),
            );
            candidates.push(DualBlocker { col, ratio, speed });
        }
        Ok(candidates
            .into_iter()
            .filter(|candidate| candidate.ratio.total_cmp(&reach).is_le())
            .min_by(|a, b| b.speed.total_cmp(&a.speed).then_with(|| a.col.cmp(&b.col))))
    }

    /// Applies a dual move of signed length `step` to the nonbasic reduced costs.
    fn shift_costs(&mut self, row: &[(Col, f64)], step: f64) -> Result<(), Error> {
        for &(col, value) in row {
            *self.reduced.at_mut(col)? -= step * value;
        }
        Ok(())
    }
}
