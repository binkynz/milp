//! Dual simplex recovery, perturbation, cost-shift restoration, consistency checks, and
//! factor-rebuild helpers.

use milp_core::util::f64_max;

use super::bounds::{
    BoxBounds, DualPhase, LeavingRow, inspect_leaving_row, is_real_dual_feasible, place_nonbasics,
};
use crate::basis::{Basis, RepairMode, Status};
use crate::simplex::overlay::PerturbOverlay;
use crate::simplex::pricing::{effective_dual_tol, price_row_transpose};
use crate::simplex::schedule::{LoopSchedule, ShiftState};
use crate::simplex::weights::EdgeWeightEngine;
use crate::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::types::{Col, Error, Position, RunControl};

const ACTIVITY_ROUNDOFF: f64 = 1e-11;
const PERTURB_GEOM_STEP: f64 = 10.0;

/// Checks whether scaled row activities `A x - s` remain within tolerance of zero.
pub(in crate::simplex) fn is_primal_consistent(ctx: SolveContext<'_>, state: &EngineState) -> bool {
    let largest = state.iterate.primal.norm_inf();
    let limit = f64_max(1e-7, 100.0 * ctx.policy.zero_tol()) + ACTIVITY_ROUNDOFF * largest;
    let residual = state.iterate.max_primal_residual(ctx.lp);
    residual.is_finite() && residual.total_cmp(&limit).is_le()
}

/// Checks whether `ws.rho^T B = e_{leaving.position}^T` within relative tolerance `1e-7`.
pub(in crate::simplex) fn is_pivot_row_consistent(
    ctx: SolveContext<'_>,
    state: &EngineState,
    leaving: LeavingRow,
    ws: &mut SimplexWorkspace,
) -> Result<bool, Error> {
    let basic_count = state.basis.partition().row_count();
    for pos_idx in 0..basic_count {
        let pos = Position::new(crate::types::checked_u32(
            pos_idx,
            milp_core::index::TableKind::IndexTable,
        )?);
        let col = state
            .basis
            .partition()
            .basic_col(pos)
            .ok_or(Error::DimensionMismatch)?;
        Basis::extract_col_scaled(ctx.lp, col, &mut ws.work_col)?;
        let mut error = if pos == leaving.position { -1.0 } else { 0.0 };
        let mut magnitude = 1.0;
        for &row in ws.work_col.touched() {
            let entry = ws.work_col.get(row).ok_or(Error::DimensionMismatch)?;
            let mult = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            let term = entry * mult;
            error += term;
            magnitude += term.abs();
        }
        if !error.is_finite() || error.abs().total_cmp(&(1e-7 * magnitude)).is_gt() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Rebuilds the infeasible-row queue by scanning every basis slot.
pub(in crate::simplex) fn enqueue_all_infeasible(
    ctx: SolveContext<'_>,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    ws: &mut SimplexWorkspace,
) -> Result<(), Error> {
    ws.row_queue.clear();
    for idx in 0..state.basis.partition().row_count() {
        let pos = Position::new(crate::types::checked_u32(
            idx,
            milp_core::index::TableKind::IndexTable,
        )?);
        if inspect_leaving_row(ctx.lp, state, aux_bounds, pos, ctx.policy.primal_tol())?.is_some() {
            let _ = ws.row_queue.push(pos);
        }
    }
    Ok(())
}

/// Recomputes basic primal values and refreshes the entire infeasible-row queue.
pub(in crate::simplex) fn recompute_primals(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    aux_bounds: Option<BoxBounds>,
    schedule: &mut LoopSchedule,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    schedule.reset_recompute();
    state
        .iterate
        .recompute_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    enqueue_all_infeasible(ctx, state, aux_bounds, ws)
}

/// Refactorizes the basis, repairing singular slots and preserving untouched dual weights.
pub(in crate::simplex) fn rebuild_dual_factor(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut EdgeWeightEngine<Position>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<bool, Error> {
    let report = state.basis.refactorize_or_repair(
        ctx.lp,
        ctx.view,
        ctx.policy,
        RepairMode::RestingBound,
        &mut ws.lu,
        control,
    )?;
    let intact = report.is_intact();
    if !intact {
        weights.repair_dual(ctx.lp, state.basis.partition(), &report.repaired_slots)?;
    }
    Ok(intact)
}

/// Clears cost shifts, recomputes exact duals, selects working vs box bounds, places nonbasics,
/// and recomputes basic primals.
pub(in crate::simplex) fn settle_dual(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &mut PerturbOverlay,
    schedule: &mut LoopSchedule,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<DualPhase, Error> {
    overlay.clear();
    schedule.set_shift_state(ShiftState::Unshifted);
    state
        .iterate
        .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    let phase = if is_real_dual_feasible(ctx.lp, state, ctx.policy.dual_tol())? {
        DualPhase::phase_two(ctx.lp)
    } else {
        DualPhase::PhaseOne(BoxBounds::RECESSION)
    };
    let _ = place_nonbasics(ctx.lp, state, phase.aux_bounds(), ctx.policy.dual_tol())?;
    recompute_primals(ctx, state, phase.aux_bounds(), schedule, ws, control)?;
    Ok(phase)
}

/// Applies deterministic `dual_tol`-scaled geometric cost shifts to nonbasic columns.
pub(in crate::simplex) fn apply_dual_perturbation(
    ctx: SolveContext<'_>,
    state: &EngineState,
    overlay: &mut PerturbOverlay,
    schedule: &mut LoopSchedule,
    cost_norm: f64,
) -> Result<(), Error> {
    let base_tol = ctx.policy.dual_tol();
    let cap = PerturbOverlay::max_cost_shift_cap(cost_norm);
    let col_count = state.basis.partition().col_count();
    for (col, &status) in state.basis.partition().col_status().iter() {
        if status.is_basic() {
            continue;
        }
        let cost = ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        let mag = overlay.next_magnitude(effective_dual_tol(base_tol, cost));
        let sign = match status {
            Status::AtLower => 1.0,
            Status::AtUpper => -1.0,
            Status::Fixed | Status::Free | Status::SuperBasic | Status::Basic(_) => continue,
        };
        if (overlay.cost_shift_checked(col)? + sign * mag)
            .abs()
            .total_cmp(&cap)
            .is_le()
        {
            overlay.add_cost_shift(col_count, col, sign * mag)?;
        }
    }
    overlay.escalate(PERTURB_GEOM_STEP);
    schedule.set_shift_state(overlay.shift_state());
    Ok(())
}

/// Reapplies active cost shifts onto freshly recomputed duals and reduced costs by solving
/// `B^T delta_y = shift_B`, updating `y += delta_y`, and setting
/// `rc_N += shift_N - delta_y^T [A_N, -I_N]` so `rc_B` remains exactly `0.0`.
pub(in crate::simplex) fn reapply_cost_shifts(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &PerturbOverlay,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    if !overlay.is_shifted() {
        return Ok(());
    }
    ws.unit.clear();
    for (pos, &col) in state.basis.partition().basic_cols().iter() {
        let shift = overlay.cost_shift_checked(col)?;
        if shift != 0.0 {
            ws.unit.set(pos, shift)?;
        }
    }
    if ws.unit.touched_count() > 0 {
        state
            .basis
            .btran_with(&ws.unit, &mut ws.rho, ctx.policy, &mut ws.solve, control)?;
        price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, control)?;
        for &row in ws.rho.touched() {
            let delta = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            *state
                .iterate
                .dual
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? += delta;
        }
        for &col in ws.work_row.touched() {
            let Some(status) = state.basis.partition().status(col) else {
                continue;
            };
            if status.is_basic() {
                continue;
            }
            let priced = ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
            *state
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? -= priced;
        }
    }
    for (col, shift) in overlay.iter_cost_shifts() {
        let Some(status) = state.basis.partition().status(col) else {
            continue;
        };
        if status.is_basic() {
            continue;
        }
        *state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? += shift;
    }
    Ok(())
}

/// Absorbs small residual dual violations into the lazy shift overlay when within `cap`,
/// returning `false` if any violation exceeds its cap.
pub(in crate::simplex) fn shift_dual_violations(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &mut PerturbOverlay,
    schedule: &mut LoopSchedule,
    cost_norm: f64,
) -> Result<bool, Error> {
    let base_tol = ctx.policy.dual_tol();
    let base_cap = PerturbOverlay::max_cost_shift_cap(cost_norm);
    let col_count = state.basis.partition().col_count();
    for idx in 0..col_count {
        let col = Col::new(crate::types::checked_u32(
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
        let rc = state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let cost = ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        let tol = effective_dual_tol(base_tol, cost);
        if status.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
            let cap = f64_max(base_cap, 1e3 * tol);
            if (overlay.cost_shift_checked(col)? - rc)
                .abs()
                .total_cmp(&cap)
                .is_gt()
            {
                return Ok(false);
            }
            overlay.add_cost_shift(col_count, col, -rc)?;
            *state
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = 0.0;
            schedule.set_shift_state(ShiftState::Shifted);
        }
    }
    Ok(true)
}
