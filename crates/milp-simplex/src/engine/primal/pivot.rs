//! Incremental basis exchange, bound flip, and dual updates for primal simplex.

use milp_core::domain::BoundSide;
use milp_core::util::f64_max;

use super::ratio::Blocking;
use super::weights::{ColWeights, Exchange};
use super::{Engine, EnteringCol, Phase};
use crate::engine::kernel::{
    WeightUpdate, apply_dual_step, extract_col_scaled, price_row_transpose,
};
use crate::engine::state::{PivotOutcome, PivotSpec, SimplexWorkspace, Status};
use crate::error::{Error, Stage};
use crate::policy::Numerics;
use crate::slot::Col;

impl Engine<'_, '_> {
    pub(super) fn transform_entering(
        &mut self,
        col: Col,
        ws: &mut SimplexWorkspace,
    ) -> Result<(), Error> {
        extract_col_scaled(self.env.lp, col, &mut ws.tableau.spike)?;
        self.state.basis.ftran_sparse_with(
            &ws.tableau.spike,
            &mut ws.tableau.alpha,
            &mut ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut ws.factor.dfs,
        )
    }

    pub(super) fn refine_reduced_cost(
        &mut self,
        col: Col,
        ws: &SimplexWorkspace,
    ) -> Result<Option<EnteringCol>, Error> {
        let mut rc = match self.objective.phase {
            Phase::Phase1 { .. } => 0.0,
            Phase::Phase2 => self.env.lp.min_cost(col).ok_or(Error::DimensionMismatch)?,
        };
        for &pos in ws.tableau.alpha.touched() {
            let alpha = ws.tableau.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let cost = match self.objective.phase {
                Phase::Phase1 { .. } => self
                    .objective
                    .phase_costs
                    .get(pos)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?,
                Phase::Phase2 => self
                    .env
                    .lp
                    .min_cost(self.basic_col(pos)?)
                    .ok_or(Error::DimensionMismatch)?,
            };
            rc -= cost * alpha;
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::PrimalReducedCost,
            });
        }
        let status = self
            .state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        self.set_reduced_cost(col, rc)?;
        let tol = self.env.numerics.dual_tol().get();
        Ok(status
            .entering_sign(rc, tol)
            .map(|sign| EnteringCol { col, sign, rc }))
    }

    pub(super) fn flip(
        &mut self,
        entering: EnteringCol,
        travel: f64,
        ws: &mut SimplexWorkspace,
    ) -> Result<(), Error> {
        let side = entering.target_side();
        self.move_basics(entering.sign * travel, ws)?;
        let rest = self
            .scratch
            .overlay
            .endpoint(self.env.lp, entering.col, side)?;
        self.set_primal(entering.col, rest)?;
        let status = match side {
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        };
        self.state.basis.set_nonbasic_status(entering.col, status)?;
        self.update_phase_costs(ws)?;
        self.record_step(entering, travel);
        Ok(())
    }

    pub(super) fn pivot(
        &mut self,
        entering: EnteringCol,
        blocking: Blocking,
        ws: &mut SimplexWorkspace,
    ) -> Result<(), Error> {
        let alpha = ws
            .tableau
            .alpha
            .get(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        ws.tableau.unit.clear();
        ws.tableau.unit.set(blocking.pos, 1.0)?;
        self.solve_rho(ws)?;
        let row_alpha = ws
            .tableau
            .row_vals
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        if !Numerics::pivots_agree(alpha, row_alpha) {
            return self.refuse_pivot(entering.col, ws);
        }
        let drift = (row_alpha - alpha).abs() / f64_max(alpha.abs(), row_alpha.abs());
        let exchange = Exchange {
            leaving: blocking.col,
            alpha,
        };
        let weight = self.weights.entering_weight(
            entering.col,
            &ws.tableau.alpha,
            self.state.basis.partition(),
        )?;
        self.compute_edge_dots(ws)?;

        let is_fixed = self
            .env
            .lp
            .range(blocking.col)
            .ok_or(Error::DimensionMismatch)?
            .is_fixed();
        let leaving_status = match blocking.side {
            _ if is_fixed => Status::Fixed,
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        };
        let outcome = self.state.basis.pivot(
            self.env.eval(),
            PivotSpec {
                leaving: blocking.pos,
                entering: entering.col,
                leaving_status,
                residual: drift,
            },
            ws,
            self.control,
        )?;
        if matches!(outcome, PivotOutcome::SingularUpdate) {
            return self.refuse_pivot(entering.col, ws);
        }
        let _ = self.control.record_primal_pivot();

        self.exchange_primals(entering, blocking, ws)?;
        self.record_step(entering, blocking.step);
        if matches!(outcome, PivotOutcome::NeedsRefactor(_)) {
            // Rebuilding immediately recomputes Phase I costs, duals, and reduced costs.
            self.update_weights(exchange, weight, ws)?;
            return self.rebuild(ws);
        }
        let dual_step = entering.rc / alpha;
        apply_dual_step(
            &mut self.state.iterate,
            &ws.tableau.rho,
            &ws.tableau.row_vals,
            dual_step,
        )?;
        let phase_cost = self
            .objective
            .phase_costs
            .get_mut(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        let leaving_cost = std::mem::replace(phase_cost, 0.0);
        if leaving_cost != 0.0 {
            self.objective.dec_infeasible();
        }
        self.set_reduced_cost(entering.col, 0.0)?;
        self.set_reduced_cost(blocking.col, -dual_step - leaving_cost)?;
        self.update_weights(exchange, weight, ws)?;
        self.update_phase_costs(ws)
    }

    fn refuse_pivot(&mut self, col: Col, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        if self.state.basis.eta_count() == Some(0) {
            let _ = self.scratch.rejected.insert(col);
            return Ok(());
        }
        self.rebuild(ws)
    }

    fn exchange_primals(
        &mut self,
        entering: EnteringCol,
        blocking: Blocking,
        ws: &SimplexWorkspace,
    ) -> Result<(), Error> {
        let entering_x = self
            .state
            .iterate
            .primal
            .get(entering.col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let leaving_x = self
            .state
            .iterate
            .primal
            .get(blocking.col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let delta = entering.sign * blocking.step;
        self.move_basics(delta, ws)?;
        self.set_primal(entering.col, entering_x + delta)?;
        if blocking.is_past {
            self.scratch
                .overlay
                .shift(self.env.lp, blocking.col, blocking.side, leaving_x)?;
        }
        let rest = self
            .scratch
            .overlay
            .endpoint(self.env.lp, blocking.col, blocking.side)?;
        self.set_primal(blocking.col, rest)
    }

    fn move_basics(&mut self, delta: f64, ws: &SimplexWorkspace) -> Result<(), Error> {
        if delta == 0.0 {
            return Ok(());
        }
        for &pos in ws.tableau.alpha.touched() {
            let alpha = ws.tableau.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let col = self.basic_col(pos)?;
            *self
                .state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? -= delta * alpha;
        }
        Ok(())
    }

    pub(super) fn solve_rho(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        self.state.basis.btran_sparse_with(
            &ws.tableau.unit,
            &mut ws.tableau.rho,
            &mut ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut ws.factor.dfs,
        )?;
        let partition = self.state.basis.partition();
        price_row_transpose(
            self.env.lp,
            &ws.tableau.rho,
            &mut ws.tableau.row_vals,
            |col| !partition.is_basic(col),
            self.control,
        )
    }

    fn compute_edge_dots(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        let ColWeights::SteepestEdge {
            edge_rho,
            edge_dots,
            ..
        } = &mut self.weights
        else {
            return Ok(());
        };
        self.state.basis.btran_sparse_with(
            &ws.tableau.alpha,
            edge_rho,
            &mut ws.tableau.work,
            self.env.numerics.zero_tol().get(),
            &mut ws.factor.dfs,
        )?;
        let row_vals = &ws.tableau.row_vals;
        price_row_transpose(
            self.env.lp,
            edge_rho,
            edge_dots,
            |col| row_vals.is_marked(col),
            self.control,
        )
    }

    fn update_weights(
        &mut self,
        exchange: Exchange,
        entering_weight: f64,
        ws: &mut SimplexWorkspace,
    ) -> Result<(), Error> {
        if matches!(
            self.weights
                .update_steepest_edge(exchange, entering_weight, &ws.tableau.row_vals)?,
            WeightUpdate::ResetRequired
        ) {
            self.weights.reset(
                self.env.lp,
                &self.state.basis,
                ws,
                self.env.numerics.zero_tol().get(),
            )?;
        }
        if matches!(
            self.weights
                .update_devex(exchange, entering_weight, &ws.tableau.row_vals)?,
            WeightUpdate::ResetRequired
        ) {
            self.weights.reset_framework(self.state.basis.partition())?;
        }
        Ok(())
    }

    pub(super) fn update_phase_costs(&mut self, ws: &mut SimplexWorkspace) -> Result<(), Error> {
        if !self.objective.is_phase1() {
            return Ok(());
        }
        let tol = self.env.numerics.primal_tol().get();
        ws.tableau.unit.clear();
        for &pos in ws.tableau.alpha.touched() {
            let col = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let next = self
                .scratch
                .overlay
                .violation_sign(self.env.lp, col, x, tol)?;
            let slot = self
                .objective
                .phase_costs
                .get_mut(pos)
                .ok_or(Error::DimensionMismatch)?;
            let change = next - *slot;
            if change == 0.0 {
                continue;
            }
            if *slot == 0.0 {
                if let Phase::Phase1 { infeasible_count } = &mut self.objective.phase {
                    *infeasible_count = infeasible_count.saturating_add(1);
                }
            } else if next == 0.0
                && let Phase::Phase1 { infeasible_count } = &mut self.objective.phase
            {
                *infeasible_count = infeasible_count.saturating_sub(1);
            }
            *slot = next;
            ws.tableau.unit.set(pos, change)?;
        }
        if self.objective.infeasible_count() == 0 || ws.tableau.unit.touched().is_empty() {
            return Ok(());
        }
        self.solve_rho(ws)?;
        apply_dual_step(
            &mut self.state.iterate,
            &ws.tableau.rho,
            &ws.tableau.row_vals,
            1.0,
        )
    }

    fn record_step(&mut self, entering: EnteringCol, step: f64) {
        self.control.record_iteration();
        let progress = step * entering.rc.abs();
        self.progress
            .record_pivot(progress, self.env.numerics.zero_tol().get());
    }

    fn set_primal(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    fn set_reduced_cost(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }
}
