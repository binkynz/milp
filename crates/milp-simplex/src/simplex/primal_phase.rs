//! Primal simplex Phase-I piecewise-linear violation cost management, dual refresh, bound
//! perturbation, and steepest-edge dot-product helpers.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;

use super::overlay::PerturbOverlay;
use super::pricing::{apply_dual_step, effective_primal_tol, price_row_transpose};
use super::primal_pricing::EnteringCol;
use super::{EngineState, SimplexWorkspace, SolveContext};
use crate::basis::Status;
use crate::types::{Error, Position, RunControl};

const PERTURB_GEOM_STEP: f64 = 10.0;

/// Active phase of primal simplex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PrimalPhase {
    /// Minimizing the piecewise-linear sum of bound infeasibilities.
    PhaseOne,
    /// Optimizing the real objective over a primal-feasible basis.
    PhaseTwo,
}

impl PrimalPhase {
    /// Returns `true` during Phase I.
    #[must_use]
    pub(super) const fn is_phase_one(self) -> bool {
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
        recompute_phase1_duals(ctx, state, ws, control)?;
        Ok(PrimalPhase::PhaseOne)
    }
}

/// Refreshes Phase-I violation signs incrementally after a pivot or bound flip.
pub(super) fn refresh_phase1_state(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &PerturbOverlay,
    phase_costs: &mut IndexVec<Position, f64>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PrimalPhase, Error> {
    let (infeasible_count, changed) = update_violation_costs(ctx, state, overlay, phase_costs, ws)?;
    if infeasible_count == 0 {
        state
            .iterate
            .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
        Ok(PrimalPhase::PhaseTwo)
    } else {
        if changed {
            recompute_phase1_duals(ctx, state, ws, control)?;
        }
        Ok(PrimalPhase::PhaseOne)
    }
}

fn update_violation_costs(
    ctx: SolveContext<'_>,
    state: &EngineState,
    overlay: &PerturbOverlay,
    phase_costs: &mut IndexVec<Position, f64>,
    ws: &mut SimplexWorkspace,
) -> Result<(usize, bool), Error> {
    let tol = ctx.policy.primal_tol();
    let mut infeasible_count = 0_usize;
    let mut changed = false;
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
        if next.total_cmp(cost).is_ne() {
            *cost = next;
            changed = true;
        }
        if next != 0.0 {
            infeasible_count = infeasible_count.saturating_add(1);
            ws.unit.set(pos, next)?;
        }
    }
    Ok((infeasible_count, changed))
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
    price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, ctx.col_view, control)?;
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
    price_row_transpose(
        ctx.lp,
        &ws.flip_rhs,
        &mut ws.edge_dots,
        ctx.col_view,
        control,
    )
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
        let pos = Position::new(u32::try_from(pos_idx).map_err(|_| Error::DimensionMismatch)?);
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
        let below = overlay.next_magnitude(lo_tol);
        let above = overlay.next_magnitude(hi_tol);
        overlay.widen_bound(ctx.lp, bcol, below, above)?;
    }
    overlay.escalate(PERTURB_GEOM_STEP);
    Ok(())
}

/// Flips a nonbasic entering variable to its opposite bound without changing the basis.
pub(super) fn apply_entering_flip(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &PerturbOverlay,
    entering: EnteringCol,
    travel: f64,
    ws: &SimplexWorkspace,
) -> Result<(), Error> {
    let side = entering.target_side();
    let primal_step = entering.sign * travel;
    for &pos in ws.alpha.touched() {
        let delta = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        let bcol = state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        *state
            .iterate
            .primal
            .get_mut(bcol)
            .ok_or(Error::DimensionMismatch)? -= primal_step * delta;
    }
    let rest = overlay.effective_endpoint(ctx.lp, entering.col, side)?;
    *state
        .iterate
        .primal
        .get_mut(entering.col)
        .ok_or(Error::DimensionMismatch)? = rest;
    let next_status = match side {
        BoundSide::Lower => Status::AtLower,
        BoundSide::Upper => Status::AtUpper,
    };
    state.basis.set_nonbasic_status(entering.col, next_status)
}

/// Computes the squared column reference norm `1 + ||alpha||^2` for steepest-edge/Devex updates.
pub(super) fn primal_ref_norm_sq(ws: &SimplexWorkspace) -> Result<f64, Error> {
    let mut sum = 1.0_f64;
    for &pos in ws.alpha.touched() {
        let v = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        sum += v * v;
    }
    Ok(sum)
}

/// Restores exact nonbasic statuses (including `Status::Fixed`) after clearing bound shifts.
pub(super) fn restore_nonbasic_bounds(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &mut PerturbOverlay,
) -> Result<(), Error> {
    if !overlay.is_shifted() {
        return Ok(());
    }
    overlay.clear();
    let col_count = state.basis.partition().col_count();
    for idx in 0..col_count {
        let col = crate::types::Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            continue;
        }
        let range = ctx.lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        if range.is_fixed() && status != Status::Fixed {
            state.basis.set_nonbasic_status(col, Status::Fixed)?;
        }
    }
    state
        .iterate
        .sync_all_nonbasic(ctx.lp, state.basis.partition())
}

/// Refactorizes the basis, repairing singular slots and preserving untouched primal weights.
pub(super) fn rebuild_primal_factor(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut super::weights::EdgeWeightEngine<crate::types::Col>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let report = state.basis.refactorize_or_repair(
        ctx.lp,
        ctx.view,
        ctx.policy,
        crate::basis::RepairMode::RestingBound,
        &mut ws.lu,
        control,
    )?;
    let intact = report.is_intact();
    if !intact {
        weights.repair_primal(state.basis.partition(), &report.repaired_slots)?;
    }
    Ok(intact)
}

/// Updates primal edge weights after an accepted pivot, resetting on overflow.
pub(super) fn finish_primal_weights(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &mut super::weights::EdgeWeightEngine<crate::types::Col>,
    pivot: super::weights::WeightPivot<crate::types::Col>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let w_out = weights.update_primal(pivot, &ws.work_row, &ws.edge_dots)?;
    weights.note_devex_entering(pivot.entering);
    if matches!(w_out, super::weights::WeightOutcome::ResetRequired) {
        if control.is_stopped() {
            weights.invalidate();
            return Ok(());
        }
        weights.reset_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    }
    Ok(())
}

/// Borrowed overlay and edge-weight state passed into [`prepare_primal_pivot`].
#[derive(Clone, Copy)]
pub(super) struct PrimalPivotEnv<'a> {
    pub(super) overlay: &'a PerturbOverlay,
    pub(super) weights: &'a super::weights::EdgeWeightEngine<crate::types::Col>,
}

/// Verified pivot data returned by [`prepare_primal_pivot`].
#[derive(Clone, Copy, Debug)]
pub(super) struct PreparedPrimalPivot {
    pub(super) expected: f64,
    pub(super) ref_norm_sq: f64,
    pub(super) leaving_status: Status,
    pub(super) leaving_bound: f64,
}

/// Solves `BTRAN` and prices the pivot row, returning `Some(PreparedPrimalPivot)`
/// when `FTRAN`/`BTRAN` pivots agree within `1e-7`, or `None` on disagreement.
pub(super) fn prepare_primal_pivot(
    ctx: SolveContext<'_>,
    state: &EngineState,
    env: PrimalPivotEnv<'_>,
    pair: (EnteringCol, super::ratio::PrimalBreakpoint),
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<Option<PreparedPrimalPivot>, Error> {
    let PrimalPivotEnv { overlay, weights } = env;
    let (entering, blocking) = pair;
    let pivot_alpha = ws.alpha.get(blocking.pos).ok_or(Error::DimensionMismatch)?;
    ws.unit.clear();
    ws.unit.set(blocking.pos, 1.0)?;
    state
        .basis
        .btran_with(&ws.unit, &mut ws.rho, ctx.policy, &mut ws.solve, control)?;
    price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, ctx.col_view, control)?;
    let expected = ws
        .work_row
        .get(entering.col)
        .ok_or(Error::DimensionMismatch)?;
    if !super::pricing::pivots_agree(pivot_alpha, expected) {
        return Ok(None);
    }
    let ref_norm_sq = primal_ref_norm_sq(ws)?;
    if matches!(
        weights.state(),
        super::weights::WeightState::SteepestEdge { .. }
    ) {
        compute_primal_edge_dots(ctx, state, ws, control)?;
    }
    let leaving_bound = overlay.effective_endpoint(ctx.lp, blocking.col, blocking.side)?;
    let range = overlay.effective_bounds(ctx.lp, blocking.col)?;
    let leaving_status = if range.is_fixed() {
        Status::Fixed
    } else {
        match blocking.side {
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        }
    };
    Ok(Some(PreparedPrimalPivot {
        expected,
        ref_norm_sq,
        leaving_status,
        leaving_bound,
    }))
}
