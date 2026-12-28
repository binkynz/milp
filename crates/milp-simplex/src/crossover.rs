//! Crossover from an interior-point [`BarrierPoint`] to a basic simplex solution.
//!
//! Reads working bounds from `core.state()` and expects `point` in **unscaled** original
//! model coordinates. All returned rays in [`PhaseOutcome`] are also unscaled.
//!
//! The point is loaded over the all-logical basis with near-bound variables snapped to
//! their bounds. A primal push then moves each remaining superbasic variable to a bound
//! or into the basis, a dual push drives the reduced costs of basic variables to zero,
//! and a bounded primal simplex cleanup removes whatever infeasibility is left.
//!
//! - `ratio`: primal ratio tests over the basic variables.
//! - `push`: primal and dual push phases.
//! - `cleanup`: two-phase primal simplex finish and terminal rays.
//!
//! Reference: N. Megiddo (1991), "On finding primal- and dual-optimal bases", *ORSA
//! Journal on Computing*.

mod cleanup;
mod push;
mod ratio;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Interval};
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::util::usize_to_u64;

use crate::barrier::BarrierPoint;
use crate::barrier::vector::{Dense, Table};
use crate::basis::{RefactorReason, SimplexCore};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;
use crate::slot::{self, Col, Position, Row, Var};
use crate::state::{self, Status};

/// Relative distance from a bound within which a variable always snaps to it.
const SNAP_TOL: f64 = 1e-7;

/// Relative distance within which a variable snaps if its reduced cost dominates.
const SNAP_WITH_COST_TOL: f64 = 1e-3;

/// Pushes an unscaled [`BarrierPoint`] to a basic optimal solution in `core`.
///
/// On return `core` holds a consistent basis partition together with scaled primal
/// values; [`PhaseOutcome::Optimal`] also leaves matching scaled duals and reduced costs.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] when `point` or `core` disagree with `model`.
/// Numerical breakdown is reported as [`PhaseOutcome::NumericalLimit`].
pub(crate) fn crossover(
    model: &Model,
    point: &BarrierPoint,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    let outcome =
        CrossoverEngine::new(model, core).and_then(|mut engine| engine.run(point, control));
    match outcome {
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            Ok(PhaseOutcome::NumericalLimit)
        }
        other => other,
    }
}

/// Crossover working state over a borrowed [`SimplexCore`].
#[derive(Debug)]
struct CrossoverEngine<'a> {
    model: &'a Model,
    core: &'a mut SimplexCore,
    /// Scaled working reduced costs, including those of basic columns while pushing.
    reduced: IndexVec<Col, f64>,
    column: Scattered<Row>,
    /// Basis image `B^-1 a` of the most recently loaded column.
    image: Scattered<Position>,
    work: IndexVec<Position, f64>,
    /// Unit right-hand side of the pivot row solve.
    unit: Scattered<Position>,
    /// Row of `B^-1` found by the pivot row solve.
    multipliers: Scattered<Row>,
    /// Accumulator for the entries of the pivot row.
    row_values: Scattered<Col>,
}

impl<'a> CrossoverEngine<'a> {
    fn new(model: &'a Model, core: &'a mut SimplexCore) -> Result<CrossoverEngine<'a>, Error> {
        let state = core.state();
        if state.var_count() != model.var_count() || state.row_count() != model.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let col_count = state.col_count();
        let rows = slot::checked_len("crossover.rows", model.row_count())?;
        let cols = slot::checked_len("crossover.cols", col_count)?;
        Ok(CrossoverEngine {
            model,
            core,
            reduced: Dense::constant(col_count, 0.0),
            column: Scattered::new(rows),
            image: Scattered::new(rows),
            work: Dense::constant(model.row_count(), 0.0),
            unit: Scattered::new(rows),
            multipliers: Scattered::new(rows),
            row_values: Scattered::new(cols),
        })
    }

    fn run(
        &mut self,
        point: &BarrierPoint,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        self.load_point(point, control)?;
        match self.push(control) {
            Ok(None) => {}
            Ok(Some(stop)) => return Ok(PhaseOutcome::Stopped(stop)),
            Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
                // The pushed basis broke down, so finish from the logical basis instead.
                self.core.reset_to_logical(self.model, control)?;
                self.core.recompute_primal_basic(self.model, control)?;
            }
            Err(other) => return Err(other),
        }
        let outcome = self.clean_up(control)?;
        let rows = slot::checked_len("crossover.rows", self.model.row_count())?;
        self.core.weights_mut().reset(rows);
        Ok(outcome)
    }

    fn push(&mut self, control: &mut RunControl<'_>) -> Result<Option<StopKind>, Error> {
        if let Some(stop) = self.push_primal(control)? {
            return Ok(Some(stop));
        }
        self.push_dual(control)
    }

    /// Installs `point` over the all-logical basis, snapping near-bound variables.
    fn load_point(
        &mut self,
        point: &BarrierPoint,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let var_count = self.model.var_count();
        if point.primal.len() != var_count
            || point.reduced_costs.len() != var_count
            || point.dual.len() != self.model.row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        self.core.reset_to_logical(self.model, control)?;
        for (var, &raw) in point.primal.iter() {
            let raw_cost = point.reduced_costs.at(var)?;
            if !raw.is_finite() || !raw_cost.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "crossover_point",
                });
            }
            let col = state::structural_col(var);
            let value = self.core.scaling().scale_primal(var, raw);
            let cost = self.core.scaling().scale_obj(var, raw_cost);
            *self.reduced.at_mut(col)? = cost;
            let (status, value) = self.resting_place(col, value, cost)?;
            self.core
                .state_mut()
                .partition_mut()
                .set_nonbasic_status(col, status)?;
            self.set_value(col, value)?;
        }
        for (row, &raw) in point.dual.iter() {
            if !raw.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: "crossover_point",
                });
            }
            let col = state::logical_col(var_count, row)?;
            *self.reduced.at_mut(col)? = self.core.scaling().scale_dual(row, raw);
        }
        self.core.recompute_primal_basic(self.model, control)
    }

    /// Chooses the nonbasic status and scaled value that `col` starts from.
    fn resting_place(&self, col: Col, value: f64, cost: f64) -> Result<(Status, f64), Error> {
        let (lower, upper) = self.bounds(col)?;
        // Handles points outside the working bounds as well as points on them.
        if let Some(bound) = lower
            && (value.total_cmp(&bound).is_le() || Self::is_near(value, bound, cost))
        {
            return Ok((self.bound_status(col, BoundSide::Lower)?, bound));
        }
        if let Some(bound) = upper
            && (value.total_cmp(&bound).is_ge() || Self::is_near(value, bound, -cost))
        {
            return Ok((self.bound_status(col, BoundSide::Upper)?, bound));
        }
        Ok((Status::SuperBasic, value))
    }

    /// Returns `true` when `value` is within roundoff of `bound`, or close to it and closer
    /// than the reduced cost `pull` toward it is large.
    fn is_near(value: f64, bound: f64, pull: f64) -> bool {
        let distance = (value - bound).abs();
        let scale = 1.0 + bound.abs();
        distance.total_cmp(&(SNAP_TOL * scale)).is_le()
            || (distance.total_cmp(&pull).is_lt()
                && distance.total_cmp(&(SNAP_WITH_COST_TOL * scale)).is_le())
    }

    fn interval(&self, col: Col) -> Result<Interval<i64>, Error> {
        self.core.state().col_bounds(col)
    }

    /// Returns the scaled working bounds of `col`.
    fn bounds(&self, col: Col) -> Result<(Option<f64>, Option<f64>), Error> {
        self.core
            .state()
            .scaled_col_bounds(col, self.core.scaling())
    }

    /// Returns the nonbasic status of `col` when it rests on `side`.
    fn bound_status(&self, col: Col, side: BoundSide) -> Result<Status, Error> {
        if self.interval(col)?.is_fixed() {
            return Ok(Status::Fixed);
        }
        Ok(match side {
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        })
    }

    fn status(&self, col: Col) -> Result<Status, Error> {
        self.core
            .state()
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)
    }

    fn basic_col(&self, position: Position) -> Result<Col, Error> {
        self.core
            .state()
            .partition()
            .basic_col(position)
            .ok_or(Error::DimensionMismatch)
    }

    fn value(&self, col: Col) -> Result<f64, Error> {
        self.core.state().primal().at(col)
    }

    fn set_value(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self.core.state_mut().primal_mut().at_mut(col)? = value;
        Ok(())
    }

    /// Charges one triangular solve pair with the current factors.
    fn charge_solve(&self, control: &mut RunControl<'_>) {
        let entries = self
            .core
            .factor()
            .map_or(1, |factor| factor.current_nnz().max(1));
        let _ = control.record(CounterFamily::Engine, Ops::new(usize_to_u64(entries)));
    }

    /// Loads `image = B^-1 a[col]`.
    fn load_image(&mut self, col: Col, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.core
            .extract_col_sparse(self.model, col, &mut self.column)?;
        self.core
            .solve_ftran_sparse(&self.column, &mut self.image, &mut self.work)?;
        self.charge_solve(control);
        Ok(())
    }

    /// Returns `image[position]`.
    fn image_at(&self, position: Position) -> Result<f64, Error> {
        self.image.get(position).ok_or(Error::DimensionMismatch)
    }

    /// Moves nonbasic `col` by `delta` and the basic variables along the loaded image.
    fn advance(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        if delta == 0.0 {
            return Ok(());
        }
        for &position in self.image.touched() {
            let rate = self.image.get(position).ok_or(Error::DimensionMismatch)?;
            let basic = self
                .core
                .state()
                .partition()
                .basic_col(position)
                .ok_or(Error::DimensionMismatch)?;
            *self.core.state_mut().primal_mut().at_mut(basic)? -= delta * rate;
        }
        *self.core.state_mut().primal_mut().at_mut(col)? += delta;
        Ok(())
    }

    /// Rebuilds the factors and the basic primal values for the current partition.
    fn rebuild(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.core.refactorize(self.model, control)?;
        self.core.recompute_primal_basic(self.model, control)
    }

    /// Returns `true` when factor updates have accumulated since the last rebuild.
    fn has_updates(&self) -> bool {
        self.core
            .factor()
            .is_none_or(|factor| factor.eta_count() > 0)
    }

    /// Replaces the basic column at `position` with `entering` after moving `entering`
    /// by `delta`, and rests the leaving column at `leaving_status`.
    ///
    /// Returns `false` with the basis and `entering` unchanged when the basis would
    /// become singular even with fresh factors.
    fn exchange(
        &mut self,
        position: Position,
        entering: Col,
        leaving_status: Status,
        delta: f64,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let before = self.value(entering)?;
        let leaving = self.basic_col(position)?;
        self.advance(entering, delta)?;
        let mut reason =
            self.core
                .pivot(self.model, position, entering, leaving_status, control)?;
        let is_retry = reason == Some(RefactorReason::SingularUpdate);
        if is_retry {
            self.core.refactorize(self.model, control)?;
            reason = self
                .core
                .pivot(self.model, position, entering, leaving_status, control)?;
        }
        if reason == Some(RefactorReason::SingularUpdate) {
            self.set_value(entering, before)?;
            self.rebuild(control)?;
            return Ok(false);
        }
        self.core.sync_nonbasic_primal(leaving)?;
        if reason.is_some() {
            self.rebuild(control)?;
        } else if is_retry {
            // The factors are fresh, but the values moved along an image of the stale ones.
            self.core.recompute_primal_basic(self.model, control)?;
        }
        Ok(true)
    }

    /// Unscales a structural direction stored as `(column, scaled value)` pairs.
    fn unscaled_ray(&self, entries: &[(Col, f64)]) -> Result<IndexVec<Var, f64>, Error> {
        let var_count = self.model.var_count();
        let mut ray: IndexVec<Var, f64> = Dense::constant(var_count, 0.0);
        for &(col, value) in entries {
            if let state::ColumnKind::Structural(var) =
                state::classify_col(var_count, self.model.row_count(), col)?
            {
                *ray.at_mut(var)? = self.core.scaling().unscale_primal(var, value);
            }
        }
        Ok(ray)
    }
}

#[cfg(test)]
mod tests;
