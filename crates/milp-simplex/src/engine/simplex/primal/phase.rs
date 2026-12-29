//! Primal simplex Phase-I piecewise-linear violation cost management, dual refresh, bound
//! perturbation, and steepest-edge dot-product helpers.

use milp_core::domain::BoundSide;
use milp_core::index::{IndexVec, TableKind};

use super::PrimalDriver;
use super::pricing::EnteringCol;
use crate::engine::basis::{NonbasicStatus, RepairMode, Status};
use crate::engine::simplex::perturb::PerturbOverlay;
use crate::engine::simplex::pricing::{
    apply_dual_step, effective_primal_tol, pivots_agree, price_row_transpose,
};
use crate::engine::simplex::ratio::PrimalBreakpoint;
use crate::engine::simplex::weights::{EdgeWeightEngine, WeightOutcome, WeightPivot, WeightState};
use crate::engine::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::engine::types::{Col, Error, Position, RunControl, checked_u32};

const PERTURB_ESCALATE_STEP: f64 = 3.0;
const RANK1_FLIP_THRESHOLD: usize = 8;

/// Active phase of primal simplex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrimalPhase {
    /// Minimizing the piecewise-linear sum of bound infeasibilities.
    PhaseOne,
    /// Optimizing the real objective over a primal-feasible basis.
    PhaseTwo,
}

impl PrimalPhase {
    /// Returns `true` during Phase I.
    #[must_use]
    pub(crate) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne)
    }
}

/// Evaluates basic primal values and Phase-I violation signs, returning the updated phase and
/// refreshing either Phase-I or Phase-II duals and reduced costs.
pub(super) fn evaluate_phase_and_duals(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &PerturbOverlay,
    phase_costs: &mut IndexVec<Position, f64>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PrimalPhase, Error> {
    state
        .iterate
        .recompute_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    let (infeasible_count, _) = update_violation_costs(ctx, state, overlay, phase_costs, ws)?;
    if infeasible_count == 0 {
        state
            .iterate
            .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
        Ok(PrimalPhase::PhaseTwo)
    } else {
        ws.unit.clear();
        for (pos, &cost) in phase_costs.iter() {
            if cost != 0.0 {
                ws.unit.set(pos, cost)?;
            }
        }
        recompute_phase1_duals(ctx, state, ws, control)?;
        Ok(PrimalPhase::PhaseOne)
    }
}

/// Refreshes Phase-I violation signs incrementally after a pivot or bound flip.
///
/// When only a few basic rows flip sign (`<= RANK1_FLIP_THRESHOLD`), applies an incremental
/// rank-k dual update (`B^T delta_y = sum delta_c_i e_i`, `y += delta_y`, `rc -= delta_y^T [A, -I]`)
/// instead of clearing and recomputing all Phase-I duals from scratch.
pub(super) fn refresh_phase1_state(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &PerturbOverlay,
    phase_costs: &mut IndexVec<Position, f64>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PrimalPhase, Error> {
    let (infeasible_count, changed_count) =
        update_violation_costs(ctx, state, overlay, phase_costs, ws)?;
    if infeasible_count == 0 {
        state
            .iterate
            .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
        Ok(PrimalPhase::PhaseTwo)
    } else if changed_count == 0 {
        Ok(PrimalPhase::PhaseOne)
    } else if changed_count <= RANK1_FLIP_THRESHOLD {
        // Incremental update: ws.unit holds the sparse delta vector (next - prev) for flipped rows.
        state
            .basis
            .btran_with(&ws.unit, &mut ws.rho, ctx.policy, &mut ws.solve, control)?;
        price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, control)?;
        apply_dual_step(&mut state.iterate, &ws.rho, &ws.work_row, 1.0)?;
        Ok(PrimalPhase::PhaseOne)
    } else {
        ws.unit.clear();
        for (pos, &cost) in phase_costs.iter() {
            if cost != 0.0 {
                ws.unit.set(pos, cost)?;
            }
        }
        recompute_phase1_duals(ctx, state, ws, control)?;
        Ok(PrimalPhase::PhaseOne)
    }
}

fn update_violation_costs(
    ctx: SolveContext<'_>,
    state: &EngineState,
    overlay: &PerturbOverlay,
    phase_costs: &mut IndexVec<Position, f64>,
    ws: &mut SimplexWorkspace,
) -> Result<(usize, usize), Error> {
    let tol = ctx.policy.primal_tol();
    let mut infeasible_count = 0_usize;
    let mut changed_count = 0_usize;
    ws.unit.clear();
    for (pos, cost) in phase_costs.iter_mut() {
        let bcol = state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        let x = state
            .iterate
            .primal
            .get(bcol)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let next = overlay.violation_sign(ctx.lp, bcol, x, tol)?;
        let delta = next - *cost;
        if delta != 0.0 {
            *cost = next;
            changed_count = changed_count.saturating_add(1);
            ws.unit.set(pos, delta)?;
        }
        if next != 0.0 {
            infeasible_count = infeasible_count.saturating_add(1);
        }
    }
    Ok((infeasible_count, changed_count))
}

/// Solves `B^T y = phase_costs` (preloaded in `ws.unit`) and refreshes reduced costs.
pub(super) fn recompute_phase1_duals(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let row_count = ctx.lp.row_count();
    let col_count = state.basis.partition().col_count();
    state.iterate.dual.try_fill(row_count, 0.0)?;
    state.iterate.reduced_costs.try_fill(col_count, 0.0)?;
    state
        .basis
        .btran_with(&ws.unit, &mut ws.rho, ctx.policy, &mut ws.solve, control)?;
    price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, control)?;
    apply_dual_step(&mut state.iterate, &ws.rho, &ws.work_row, 1.0)
}

/// Computes `ws.edge_dots = (B^{-T} alpha)^T [A, -I]` for primal steepest-edge updates.
pub(super) fn compute_primal_edge_dots(
    ctx: SolveContext<'_>,
    state: &EngineState,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    ws.unit.clear();
    for &pos in ws.alpha.touched() {
        let v = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        if v != 0.0 {
            ws.unit.set(pos, v)?;
        }
    }
    state.basis.btran_with(
        &ws.unit,
        &mut ws.flip_rhs,
        ctx.policy,
        &mut ws.solve,
        control,
    )?;
    price_row_transpose(ctx.lp, &ws.flip_rhs, &mut ws.edge_dots, control)
}

/// Widens basic variable bounds deterministically proportional to `effective_primal_tol`.
pub(super) fn apply_bound_perturbation(
    ctx: SolveContext<'_>,
    state: &EngineState,
    overlay: &mut PerturbOverlay,
) -> Result<(), Error> {
    let base_tol = ctx.policy.primal_tol();
    let row_count = state.basis.partition().row_count();
    for pos_idx in 0..row_count {
        let pos = Position::new(checked_u32(pos_idx, TableKind::IndexTable)?);
        let bcol = state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        let range = overlay.effective_bounds(ctx.lp, bcol)?;
        let lo_tol = if range.is_lower_finite() {
            effective_primal_tol(base_tol, range.lower())
        } else {
            base_tol
        };
        let hi_tol = if range.is_upper_finite() {
            effective_primal_tol(base_tol, range.upper())
        } else {
            base_tol
        };
        let below = overlay.col_magnitude(bcol, lo_tol);
        let above = overlay.col_magnitude(bcol, hi_tol);
        overlay.widen_bound(ctx.lp, bcol, below, above)?;
    }
    overlay.escalate(PERTURB_ESCALATE_STEP);
    Ok(())
}

impl PrimalDriver<'_> {
    pub(super) fn apply_bound_perturbation(&mut self) -> Result<(), Error> {
        apply_bound_perturbation(self.ctx, self.state, &mut self.overlay)
    }

    pub(super) fn evaluate_phase_and_duals(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.phase = evaluate_phase_and_duals(
            self.ctx,
            self.state,
            &self.overlay,
            &mut self.phase_costs,
            self.ws,
            control,
        )?;
        Ok(())
    }

    pub(super) fn refresh_phase1_state(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.phase = refresh_phase1_state(
            self.ctx,
            self.state,
            &self.overlay,
            &mut self.phase_costs,
            self.ws,
            control,
        )?;
        Ok(())
    }

    /// Flips a nonbasic entering variable to its opposite bound without changing the basis.
    pub(super) fn apply_entering_flip(
        &mut self,
        entering: EnteringCol,
        travel: f64,
    ) -> Result<(), Error> {
        let side = entering.target_side();
        let primal_step = entering.sign * travel;
        for &pos in self.ws.alpha.touched() {
            let delta = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let bcol = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            *self
                .state
                .iterate
                .primal
                .get_mut(bcol)
                .ok_or(Error::DimensionMismatch)? -= primal_step * delta;
        }
        let rest = self
            .overlay
            .effective_endpoint(self.ctx.lp, entering.col, side)?;
        *self
            .state
            .iterate
            .primal
            .get_mut(entering.col)
            .ok_or(Error::DimensionMismatch)? = rest;
        let next_status = match side {
            BoundSide::Lower => NonbasicStatus::AtLower,
            BoundSide::Upper => NonbasicStatus::AtUpper,
        };
        self.state
            .basis
            .set_nonbasic_status(entering.col, next_status)
    }

    /// Restores exact nonbasic statuses (including `Status::Nonbasic(NonbasicStatus::Fixed)`)
    /// after clearing bound shifts.
    pub(super) fn restore_bounds(&mut self) -> Result<(), Error> {
        if !self.overlay.is_shifted() {
            return Ok(());
        }
        self.overlay.clear();
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let col = Col::new(checked_u32(idx, TableKind::IndexTable)?);
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let range = self
                .ctx
                .lp
                .col_bounds(col)
                .ok_or(Error::DimensionMismatch)?;
            if range.is_fixed() && status != Status::Nonbasic(NonbasicStatus::Fixed) {
                self.state
                    .basis
                    .set_nonbasic_status(col, NonbasicStatus::Fixed)?;
            }
        }
        self.state
            .iterate
            .sync_all_nonbasic(self.ctx.lp, self.state.basis.partition())
    }

    /// Refactorizes the basis, repairing singular slots and preserving untouched primal weights.
    pub(super) fn rebuild_factor(&mut self, control: &mut RunControl<'_>) -> Result<bool, Error> {
        let report = self.state.basis.refactorize_or_repair(
            self.ctx.lp,
            self.ctx.view,
            self.ctx.policy,
            RepairMode::RestingBound,
            &mut self.ws.lu,
            control,
        )?;
        let intact = report.is_intact();
        if !intact {
            self.weights
                .repair_primal(self.state.basis.partition(), &report.repaired_slots)?;
        }
        Ok(intact)
    }

    /// Solves `BTRAN` and prices the pivot row, returning `Some(PreparedPrimalPivot)`
    /// when `FTRAN`/`BTRAN` pivots agree within `1e-7`, or `None` on disagreement.
    pub(super) fn prepare_pivot(
        &mut self,
        entering: EnteringCol,
        blocking: PrimalBreakpoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PreparedPrimalPivot>, Error> {
        let pivot_alpha = self
            .ws
            .alpha
            .get(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        self.ws.unit.clear();
        self.ws.unit.set(blocking.pos, 1.0)?;
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            control,
        )?;
        price_row_transpose(self.ctx.lp, &self.ws.rho, &mut self.ws.work_row, control)?;
        let expected = self
            .ws
            .work_row
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        if !pivots_agree(pivot_alpha, expected) {
            self.ws.solve.invalidate_spike();
            return Ok(None);
        }
        let ref_norm_sq = primal_ref_norm_sq(self.ws)?;
        if matches!(self.weights.state(), WeightState::SteepestEdge { .. })
            && let Err(err) = compute_primal_edge_dots(self.ctx, self.state, self.ws, control)
        {
            self.ws.solve.invalidate_spike();
            return Err(err);
        }
        let leaving_bound =
            self.overlay
                .effective_endpoint(self.ctx.lp, blocking.col, blocking.side)?;
        let range = self.overlay.effective_bounds(self.ctx.lp, blocking.col)?;
        let leaving_status = if range.is_fixed() {
            NonbasicStatus::Fixed
        } else {
            match blocking.side {
                BoundSide::Lower => NonbasicStatus::AtLower,
                BoundSide::Upper => NonbasicStatus::AtUpper,
            }
        };
        Ok(Some(PreparedPrimalPivot {
            expected,
            ref_norm_sq,
            leaving_status,
            leaving_bound,
        }))
    }
}

/// Computes the squared column reference norm `1 + ||alpha||^2` for steepest-edge/Devex updates.
fn primal_ref_norm_sq(ws: &SimplexWorkspace) -> Result<f64, Error> {
    let mut sum = 1.0_f64;
    for &pos in ws.alpha.touched() {
        let v = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        sum += v * v;
    }
    Ok(sum)
}

/// Updates primal edge weights after an accepted pivot, resetting on overflow.
pub(crate) fn finish_primal_weights(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &mut EdgeWeightEngine<Col>,
    pivot: WeightPivot<Col>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let w_out = weights.update_primal(pivot, &ws.work_row, &ws.edge_dots)?;
    weights.note_devex_entering(pivot.entering);
    if matches!(w_out, WeightOutcome::ResetRequired) {
        if control.is_stopped() {
            weights.invalidate();
            return Ok(());
        }
        weights.reset_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    }
    Ok(())
}

/// Verified pivot data returned by [`PrimalDriver::prepare_pivot`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedPrimalPivot {
    pub(super) expected: f64,
    pub(super) ref_norm_sq: f64,
    pub(super) leaving_status: NonbasicStatus,
    pub(super) leaving_bound: f64,
}
