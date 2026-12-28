//! Crossover from an interior-point [`BarrierPoint`] to a basic simplex solution.
//!
//! Loads the interior point directly onto the live [`Basis`] and [`Iterate`], runs a
//! primal push and batched dual push (using `refactorize_or_repair` ejecting singular
//! slots to [`Status::SuperBasic`]), and hands the pushed basis straight to
//! [`dual::solve_dual`] (falling back to [`primal::solve_primal`] if needed).

mod push;
mod ratio;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::{BoundSide, Interval};
use milp_core::util::usize_to_u64;

use crate::counter::{RunControl, StopKind};
use crate::engine::barrier::BarrierPoint;
use crate::engine::bound::WorkingView;
use crate::engine::kernel::{SolveEnv, extract_col_sparse};
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, EvalEnv, Iterate, PivotOutcome, PivotSpec, RepairMode, SimplexWorkspace,
    Status,
};
use crate::engine::{dual, primal};
use crate::error::{Error, Stage};
use crate::model::Model;
use crate::policy::Numerics;
use crate::slot::{Col, Position, logical_col, structural_col};

/// Relative distance from a bound within which a variable always snaps to it.
const SNAP_TOL: f64 = 1e-7;

/// Relative distance within which a variable snaps if its reduced cost dominates.
const SNAP_WITH_COST_TOL: f64 = 1e-3;

/// Pushes an unscaled [`BarrierPoint`] to a basic optimal solution using single-owner
/// `state`, finishing directly via dual/primal simplex.
pub(crate) fn crossover(
    env: SolveEnv<'_>,
    point: &BarrierPoint,
    state: &mut EngineState,
    workspace: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    let pushed = {
        let mut engine = CrossoverEngine {
            view: env.view,
            scaling: env.scaling,
            numerics: env.numerics,
            basis: &mut state.basis,
            iterate: &mut state.iterate,
            ws: workspace,
        };
        engine.run_push(point, control)
    };
    match pushed {
        Ok(Some(stop)) => return Ok(PhaseOutcome::Stopped(stop)),
        Ok(None) => {}
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            // Repair only singular slots by ejecting them to SuperBasic instead of full reset.
            let eval = env.eval();
            match state.basis.refactorize_or_repair(
                eval,
                &mut state.iterate,
                RepairMode::EjectSuperBasic,
                control,
            ) {
                Ok(_) => {
                    state
                        .iterate
                        .recompute_primal_basic(eval, &state.basis, workspace, control)?;
                }
                Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
                    return Ok(PhaseOutcome::NumericalLimit);
                }
                Err(other) => return Err(other),
            }
        }
        Err(other) => return Err(other),
    }

    // Hand pushed basis straight to dual simplex; fall back to primal if needed.
    match dual::solve_dual(env, state, workspace, control)? {
        PhaseOutcome::NumericalLimit => primal::solve_primal(env, state, workspace, control),
        other @ (PhaseOutcome::Optimal
        | PhaseOutcome::PrimalInfeasible { .. }
        | PhaseOutcome::DualInfeasible { .. }
        | PhaseOutcome::Stopped(_)) => Ok(other),
    }
}

/// Crossover push engine borrowing single-owner components directly (no mirrored `reduced`).
struct CrossoverEngine<'a> {
    view: WorkingView<'a>,
    scaling: &'a Scaling,
    numerics: &'a Numerics,
    basis: &'a mut Basis,
    iterate: &'a mut Iterate,
    ws: &'a mut SimplexWorkspace,
}

impl<'a> CrossoverEngine<'a> {
    fn model(&self) -> &'a Model {
        self.view.model()
    }

    fn run_push(
        &mut self,
        point: &BarrierPoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<StopKind>, Error> {
        self.load_point(point, control)?;
        if let Some(stop) = self.push_primal(control)? {
            return Ok(Some(stop));
        }
        self.push_dual(control)
    }

    fn load_point(
        &mut self,
        point: &BarrierPoint,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let var_count = self.view.var_count();
        if point.primal.len() != var_count
            || point.reduced_costs.len() != var_count
            || point.dual.len() != self.view.row_count()
        {
            return Err(Error::DimensionMismatch);
        }
        self.basis.reset_to_logical(
            self.view,
            self.scaling,
            self.iterate,
            self.numerics,
            control,
        )?;
        for (lp_col, &raw) in point.primal.iter() {
            let raw_cost = point
                .reduced_costs
                .get(lp_col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if !raw.is_finite() || !raw_cost.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::CrossoverPoint,
                });
            }
            let col = structural_col(lp_col);
            let value = self.scaling.scale_primal(lp_col, raw)?;
            let cost = self.scaling.scale_obj(lp_col, raw_cost)?;
            *self
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = cost;
            let (status, value) = self.resting_place(col, value, cost)?;
            self.basis.set_nonbasic_status(col, status)?;
            self.set_value(col, value)?;
        }
        for (row, &raw) in point.dual.iter() {
            if !raw.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::CrossoverPoint,
                });
            }
            let col = logical_col(var_count, row)?;
            let scaled_dual = self.scaling.scale_dual(row, raw)?;
            *self
                .iterate
                .dual
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? = scaled_dual;
            *self
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = scaled_dual;
        }
        self.iterate.recompute_primal_basic(
            EvalEnv::new(self.view, self.scaling, self.numerics),
            self.basis,
            self.ws,
            control,
        )
    }

    fn resting_place(&self, col: Col, value: f64, cost: f64) -> Result<(Status, f64), Error> {
        let (lower, upper) = self.bounds(col)?;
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

    fn is_near(value: f64, bound: f64, pull: f64) -> bool {
        let distance = (value - bound).abs();
        let scale = 1.0 + bound.abs();
        distance.total_cmp(&(SNAP_TOL * scale)).is_le()
            || (distance.total_cmp(&pull).is_lt()
                && distance.total_cmp(&(SNAP_WITH_COST_TOL * scale)).is_le())
    }

    fn interval(&self, col: Col) -> Result<Interval<i64>, Error> {
        self.view.ext_col_bounds(col)
    }

    fn bounds(&self, col: Col) -> Result<(Option<f64>, Option<f64>), Error> {
        self.view.scaled_col_bounds(col, self.scaling)
    }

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
        self.basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)
    }

    fn basic_col(&self, position: Position) -> Result<Col, Error> {
        self.basis
            .partition()
            .basic_col(position)
            .ok_or(Error::DimensionMismatch)
    }

    fn value(&self, col: Col) -> Result<f64, Error> {
        self.iterate
            .primal
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    fn reduced_cost(&self, col: Col) -> Result<f64, Error> {
        self.iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)
    }

    fn set_value(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    fn charge_solve(&self, control: &mut RunControl<'_>) {
        let entries = self.basis.factor_nnz_hint();
        let _ = control.record(CounterFamily::Engine, Ops::new(usize_to_u64(entries)));
    }

    fn load_image(&mut self, col: Col, control: &mut RunControl<'_>) -> Result<(), Error> {
        extract_col_sparse(self.model(), self.scaling, col, &mut self.ws.tableau.spike)?;
        self.basis.ftran_sparse_with(
            &self.ws.tableau.spike,
            &mut self.ws.tableau.alpha,
            &mut self.ws.tableau.work,
            self.numerics.zero_tol().get(),
            &mut self.ws.factor.dfs,
        )?;
        self.charge_solve(control);
        Ok(())
    }

    fn image_at(&self, position: Position) -> Result<f64, Error> {
        self.ws
            .tableau
            .alpha
            .get(position)
            .ok_or(Error::DimensionMismatch)
    }

    fn advance(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        if delta == 0.0 {
            return Ok(());
        }
        for &position in self.ws.tableau.alpha.touched() {
            let rate = self
                .ws
                .tableau
                .alpha
                .get(position)
                .ok_or(Error::DimensionMismatch)?;
            let basic = self
                .basis
                .partition()
                .basic_col(position)
                .ok_or(Error::DimensionMismatch)?;
            *self
                .iterate
                .primal
                .get_mut(basic)
                .ok_or(Error::DimensionMismatch)? -= delta * rate;
        }
        *self
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? += delta;
        Ok(())
    }

    fn rebuild(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        let env = EvalEnv::new(self.view, self.scaling, self.numerics);
        let _ = self.basis.refactorize_or_repair(
            env,
            self.iterate,
            RepairMode::EjectSuperBasic,
            control,
        )?;
        self.iterate
            .recompute_primal_basic(env, self.basis, self.ws, control)
    }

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
        let env = EvalEnv::new(self.view, self.scaling, self.numerics);
        let mut outcome = self.basis.pivot(
            env,
            PivotSpec {
                leaving: position,
                entering,
                leaving_status,
                residual: 0.0,
            },
            self.ws,
            control,
        )?;
        let is_retry = matches!(outcome, PivotOutcome::SingularUpdate);
        if is_retry {
            let _ = self.basis.refactorize_or_repair(
                env,
                self.iterate,
                RepairMode::EjectSuperBasic,
                control,
            )?;
            outcome = self.basis.pivot(
                env,
                PivotSpec {
                    leaving: position,
                    entering,
                    leaving_status,
                    residual: 0.0,
                },
                self.ws,
                control,
            )?;
        }
        if matches!(outcome, PivotOutcome::SingularUpdate) {
            self.set_value(entering, before)?;
            self.rebuild(control)?;
            return Ok(false);
        }
        self.iterate.sync_nonbasic_primal(
            self.view,
            self.scaling,
            self.basis.partition(),
            leaving,
        )?;
        if matches!(outcome, PivotOutcome::NeedsRefactor(_)) {
            self.rebuild(control)?;
        } else if is_retry {
            self.iterate
                .recompute_primal_basic(env, self.basis, self.ws, control)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
