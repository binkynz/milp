//! Primal and batched dual push phases for crossover.

use milp_core::domain::BoundSide;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, sort_by_score_desc};

use super::CrossoverEngine;
use crate::counter::{RunControl, StopKind};
use crate::engine::kernel::price_row_transpose;
use crate::engine::state::Status;
use crate::error::{Error, Stage, TableKind};
use crate::slot::{Col, Position};

/// Absolute stability floor for batched dual-push pivots.
const DUAL_PUSH_ABS_FLOOR: f64 = 1e-8;
/// Relative stability floor for batched dual-push pivots.
const DUAL_PUSH_REL_FLOOR: f64 = 1e-7;
/// Maximum batch size for dual-push candidate ordering.
const DUAL_PUSH_BATCH: usize = 32;

/// Nonbasic variable that stops a dual move.
#[derive(Clone, Copy, Debug)]
pub(super) struct DualBlocker {
    pub(super) col: Col,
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
        for (col, &status) in self.basis.partition().col_status().iter() {
            if status == Status::SuperBasic {
                let distance = self
                    .nearest_target(col)?
                    .map_or(f64::INFINITY, |(target, _)| target)
                    - self.value(col)?;
                pending.push((col, distance.abs()));
            }
        }
        sort_by_score_desc(&mut pending, |&(_, distance)| distance, |&(col, _)| col);
        for (col, _) in pending {
            if let Some(stop) = control.stop_reason() {
                return Ok(Some(stop));
            }
            self.push_primal_col(col, control)?;
        }
        Ok(None)
    }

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
            .find_face_blocker(sign)?
            .filter(|blocker| blocker.step.total_cmp(&gap.abs()).is_lt());
        let Some(blocker) = blocker else {
            self.advance(col, gap)?;
            self.set_value(col, target)?;
            return self.basis.set_nonbasic_status(col, status);
        };
        control.record_iteration();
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

    /// Drives the reduced costs of basic variables to zero in deterministic batches.
    pub(super) fn push_dual(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        self.drop_infeasible_costs()?;
        let row_count = self.view.row_count();
        let mut queue: Vec<(Position, f64)> = Vec::with_capacity(row_count);
        for raw in 0..row_count {
            let pos = TableKind::CrossoverRows.key_from_usize::<Position>(raw)?;
            let col = self.basic_col(pos)?;
            let rc = self.reduced_cost(col)?;
            if rc.abs().total_cmp(&self.numerics.dual_tol().get()).is_gt() {
                queue.push((pos, rc.abs()));
            }
        }
        sort_by_score_desc(&mut queue, |&(_, mag)| mag, |&(pos, _)| pos);
        for batch in queue.chunks(DUAL_PUSH_BATCH) {
            for &(position, _) in batch {
                if let Some(stop) = control.stop_reason() {
                    return Ok(Some(stop));
                }
                self.push_dual_position(position, control)?;
            }
        }
        self.iterate.recompute_primal_basic(
            crate::engine::state::EvalEnv::new(self.view, self.scaling, self.numerics),
            self.basis,
            self.ws,
            control,
        )?;
        Ok(None)
    }

    fn drop_infeasible_costs(&mut self) -> Result<(), Error> {
        for (col, &status) in self.basis.partition().col_status().iter() {
            let slot = self
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)?;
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
        let Some((bound, side)) = self.pinned_bound(leaving)? else {
            return Ok(());
        };
        let cost = self.reduced_cost(leaving)?;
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
            *self
                .iterate
                .reduced_costs
                .get_mut(leaving)
                .ok_or(Error::DimensionMismatch)? = 0.0;
            return Ok(());
        };
        control.record_iteration();
        self.load_image(blocker.col, control)?;
        let status = self.bound_status(leaving, side)?;
        let rate = self.image_at(position)?;
        let min_pivot = f64_max(DUAL_PUSH_ABS_FLOOR, self.numerics.pivot_tol().get());
        if rate.abs().total_cmp(&min_pivot).is_le() {
            return Ok(());
        }
        let delta = (self.value(leaving)? - bound) / rate;
        if self.exchange(position, blocker.col, status, delta, control)? {
            let _ = control.record_dual_pivot();
            let step = sign * blocker.ratio;
            self.shift_costs(&row, step)?;
            *self
                .iterate
                .reduced_costs
                .get_mut(leaving)
                .ok_or(Error::DimensionMismatch)? = cost - step;
            *self
                .iterate
                .reduced_costs
                .get_mut(blocker.col)
                .ok_or(Error::DimensionMismatch)? = 0.0;
        }
        Ok(())
    }

    fn pivot_row(
        &mut self,
        position: Position,
        control: &mut RunControl<'_>,
    ) -> Result<Vec<(Col, f64)>, Error> {
        self.ws.tableau.unit.clear();
        self.ws.tableau.unit.set(position, 1.0)?;
        self.basis.btran_sparse_with(
            &self.ws.tableau.unit,
            &mut self.ws.tableau.rho,
            &mut self.ws.tableau.work,
            self.numerics.zero_tol().get(),
            &mut self.ws.factor.dfs,
        )?;
        self.charge_solve(control);
        let partition = self.basis.partition();
        price_row_transpose(
            self.model(),
            self.scaling,
            &self.ws.tableau.rho,
            &mut self.ws.tableau.row_vals,
            |col| !partition.is_basic(col),
            control,
        )?;
        Ok(self.ws.tableau.row_vals.drain_sorted())
    }

    /// Finds the nonbasic variable whose reduced cost first reaches zero, enforcing the
    /// `1e-8` absolute plus `1e-7 * largest` relative stability floor.
    pub(super) fn find_dual_blocker(
        &self,
        row: &[(Col, f64)],
        sign: f64,
    ) -> Result<Option<DualBlocker>, Error> {
        let tol = self.numerics.dual_tol().get();
        let mut peak = Peak::ZERO;
        for &(_, value) in row {
            peak.raise_abs(value);
        }
        let abs_floor = f64_max(DUAL_PUSH_ABS_FLOOR, self.numerics.pivot_tol().get());
        let pivot_tol = f64_max(DUAL_PUSH_REL_FLOOR * peak.get(), abs_floor);
        let mut candidates: Vec<DualBlocker> = Vec::new();
        let mut reach = f64::INFINITY;
        for &(col, value) in row {
            let rate = -sign * value;
            let speed = rate.abs();
            if speed.total_cmp(&pivot_tol).is_le() {
                continue;
            }
            let cost = self.reduced_cost(col)?;
            let slack = match self.status(col)? {
                Status::AtLower if rate.total_cmp(&0.0).is_lt() => cost,
                Status::AtUpper if rate.total_cmp(&0.0).is_gt() => -cost,
                Status::SuperBasic => -cost.abs(),
                Status::AtLower | Status::AtUpper | Status::Fixed | Status::Basic { .. } => {
                    continue;
                }
            };
            let signed = slack / speed;
            if !signed.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::CrossoverDualRatio,
                });
            }
            let ratio = f64_max(signed, 0.0);
            reach = f64_min(reach, f64_max(signed + tol / speed, 0.0));
            candidates.push(DualBlocker { col, ratio, speed });
        }
        Ok(candidates
            .into_iter()
            .filter(|candidate| candidate.ratio.total_cmp(&reach).is_le())
            .min_by(|a, b| b.speed.total_cmp(&a.speed).then_with(|| a.col.cmp(&b.col))))
    }

    fn shift_costs(&mut self, row: &[(Col, f64)], step: f64) -> Result<(), Error> {
        for &(col, value) in row {
            *self
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? -= step * value;
        }
        Ok(())
    }
}
