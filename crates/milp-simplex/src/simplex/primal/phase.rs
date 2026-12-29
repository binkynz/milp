//! Primal simplex Phase-I piecewise-linear violation cost management, dual refresh, bound
//! perturbation, and steepest-edge dot-product helpers.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;

use super::pricing::EnteringCol;
use crate::basis::Status;
use crate::simplex::overlay::PerturbOverlay;
use crate::simplex::pricing::{apply_dual_step, effective_primal_tol, price_row_transpose};
use crate::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::types::{Error, Position, RunControl};

const PERTURB_ESCALATE_STEP: f64 = 3.0;
const RANK1_FLIP_THRESHOLD: usize = 8;

/// Active phase of primal simplex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::simplex) enum PrimalPhase {
    /// Minimizing the piecewise-linear sum of bound infeasibilities.
    PhaseOne,
    /// Optimizing the real objective over a primal-feasible basis.
    PhaseTwo,
}

impl PrimalPhase {
    /// Returns `true` during Phase I.
    #[must_use]
    pub(in crate::simplex) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne)
    }
}

/// Evaluates basic primal values and Phase-I violation signs, returning the updated phase and
/// refreshing either Phase-I or Phase-II duals and reduced costs.
pub(in crate::simplex) fn evaluate_phase_and_duals(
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
pub(in crate::simplex) fn refresh_phase1_state(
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
pub(in crate::simplex) fn recompute_phase1_duals(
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
pub(in crate::simplex) fn compute_primal_edge_dots(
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
pub(in crate::simplex) fn apply_bound_perturbation(
    ctx: SolveContext<'_>,
    state: &EngineState,
    overlay: &mut PerturbOverlay,
) -> Result<(), Error> {
    let base_tol = ctx.policy.primal_tol();
    let row_count = state.basis.partition().row_count();
    for pos_idx in 0..row_count {
        let pos = Position::new(crate::types::checked_u32(
            pos_idx,
            milp_core::index::TableKind::IndexTable,
        )?);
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

/// Flips a nonbasic entering variable to its opposite bound without changing the basis.
pub(in crate::simplex) fn apply_entering_flip(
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
pub(in crate::simplex) fn primal_ref_norm_sq(ws: &SimplexWorkspace) -> Result<f64, Error> {
    let mut sum = 1.0_f64;
    for &pos in ws.alpha.touched() {
        let v = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
        sum += v * v;
    }
    Ok(sum)
}

/// Restores exact nonbasic statuses (including `Status::Fixed`) after clearing bound shifts.
pub(in crate::simplex) fn restore_nonbasic_bounds(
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
        let col = crate::types::Col::new(crate::types::checked_u32(
            idx,
            milp_core::index::TableKind::IndexTable,
        )?);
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
pub(in crate::simplex) fn rebuild_primal_factor(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut crate::simplex::weights::EdgeWeightEngine<crate::types::Col>,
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
pub(in crate::simplex) fn finish_primal_weights(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &mut crate::simplex::weights::EdgeWeightEngine<crate::types::Col>,
    pivot: crate::simplex::weights::WeightPivot<crate::types::Col>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    let w_out = weights.update_primal(pivot, &ws.work_row, &ws.edge_dots)?;
    weights.note_devex_entering(pivot.entering);
    if matches!(w_out, crate::simplex::weights::WeightOutcome::ResetRequired) {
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
pub(in crate::simplex) struct PrimalPivotEnv<'a> {
    pub(in crate::simplex) overlay: &'a PerturbOverlay,
    pub(in crate::simplex) weights:
        &'a crate::simplex::weights::EdgeWeightEngine<crate::types::Col>,
}

/// Verified pivot data returned by [`prepare_primal_pivot`].
#[derive(Clone, Copy, Debug)]
pub(in crate::simplex) struct PreparedPrimalPivot {
    pub(in crate::simplex) expected: f64,
    pub(in crate::simplex) ref_norm_sq: f64,
    pub(in crate::simplex) leaving_status: Status,
    pub(in crate::simplex) leaving_bound: f64,
}

/// Solves `BTRAN` and prices the pivot row, returning `Some(PreparedPrimalPivot)`
/// when `FTRAN`/`BTRAN` pivots agree within `1e-7`, or `None` on disagreement.
pub(in crate::simplex) fn prepare_primal_pivot(
    ctx: SolveContext<'_>,
    state: &EngineState,
    env: PrimalPivotEnv<'_>,
    pair: (EnteringCol, crate::simplex::ratio::PrimalBreakpoint),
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
    price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, control)?;
    let expected = ws
        .work_row
        .get(entering.col)
        .ok_or(Error::DimensionMismatch)?;
    if !crate::simplex::pricing::pivots_agree(pivot_alpha, expected) {
        ws.solve.invalidate_spike();
        return Ok(None);
    }
    let ref_norm_sq = primal_ref_norm_sq(ws)?;
    if matches!(
        weights.state(),
        crate::simplex::weights::WeightState::SteepestEdge { .. }
    ) && let Err(err) = compute_primal_edge_dots(ctx, state, ws, control)
    {
        ws.solve.invalidate_spike();
        return Err(err);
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
