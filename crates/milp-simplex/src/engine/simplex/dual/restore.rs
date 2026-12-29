//! Dual simplex recovery, perturbation, cost-shift restoration, consistency checks, and
//! factor-rebuild helpers.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::TableKind;
use milp_core::util::f64_max;

use super::bounds::{
    BoxBounds, DualPhase, LeavingRow, inspect_leaving_row, is_real_dual_feasible, place_nonbasics,
};
use crate::engine::basis::{NonbasicStatus, RepairMode, Status};
use crate::engine::simplex::perturb::PerturbOverlay;
use crate::engine::simplex::pricing::{effective_dual_tol, price_row_transpose};
use crate::engine::simplex::row_heap::{InfeasibleRowHeap, dual_row_score};
use crate::engine::simplex::schedule::{LoopSchedule, PricingRule, ShiftState};
use crate::engine::simplex::weights::EdgeWeightEngine;
use crate::engine::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::engine::types::{Col, Error, Position, RunControl, checked_u32};

const PERTURB_ESCALATE_STEP: f64 = 3.0;
const MIN_TOL_DENOM: f64 = 1e-12;

/// Immutable dual phase and pricing rule context for leaving-row selection.
#[derive(Clone, Copy)]
pub(in crate::engine::simplex) struct SelectLeavingEnv<'a> {
    pub(in crate::engine::simplex) ctx: SolveContext<'a>,
    pub(in crate::engine::simplex) state: &'a EngineState,
    pub(in crate::engine::simplex) weights: &'a EdgeWeightEngine<Position>,
    pub(in crate::engine::simplex) phase: DualPhase,
    pub(in crate::engine::simplex) rule: PricingRule,
}

/// Selects the leaving primal-infeasible row from the indexed max-heap (skipping rejected rows),
/// falling back to an unweighted max-infeasibility scan with multiplication comparisons
/// (`infeas^2 > best_score * weight`) when large weights hide a truly infeasible row.
pub(in crate::engine::simplex) fn select_leaving_row(
    env: SelectLeavingEnv<'_>,
    row_heap: &mut InfeasibleRowHeap,
    control: &mut RunControl<'_>,
) -> Result<Option<LeavingRow>, Error> {
    let SelectLeavingEnv {
        ctx,
        state,
        weights,
        phase,
        rule,
    } = env;
    let aux_bounds = phase.aux_bounds();
    let primal_tol = ctx.policy.primal_tol();
    let floor = weights.floor();
    let mut ops = 0_u64;

    if rule == PricingRule::Bland {
        let mut best: Option<LeavingRow> = None;
        for entry in row_heap.entries() {
            ops = ops.saturating_add(1);
            if row_heap.is_rejected(entry.pos) {
                continue;
            }
            let Some(row) = inspect_leaving_row(ctx.lp, state, aux_bounds, entry.pos, primal_tol)?
            else {
                continue;
            };
            if best.is_none_or(|cur| row.col < cur.col) {
                best = Some(row);
            }
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
        return Ok(best);
    }

    while let Some(top) = row_heap.pop_best() {
        ops = ops.saturating_add(1);
        if row_heap.is_rejected(top.pos) {
            continue;
        }
        let Some(row) = inspect_leaving_row(ctx.lp, state, aux_bounds, top.pos, primal_tol)? else {
            continue;
        };
        let w = f64_max(weights.weight_checked(top.pos)?, floor);
        let (_, score) = dual_row_score(row.excess, row.tol, w, floor);
        if score.total_cmp(&1.0).is_le() {
            let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
            return select_unweighted_fallback(env, row_heap, row, control);
        }
        row_heap.update(top.pos, row.col, score)?;
        let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
        return Ok(Some(row));
    }

    let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
    Ok(None)
}

/// Fallback scan using `infeas^2 > best_score * weight` multiplication to avoid divisions unless
/// a strictly better candidate is found.
fn select_unweighted_fallback(
    env: SelectLeavingEnv<'_>,
    row_heap: &mut InfeasibleRowHeap,
    seed: LeavingRow,
    control: &mut RunControl<'_>,
) -> Result<Option<LeavingRow>, Error> {
    let SelectLeavingEnv {
        ctx,
        state,
        weights,
        phase,
        ..
    } = env;
    let aux_bounds = phase.aux_bounds();
    let floor = weights.floor();
    let primal_tol = ctx.policy.primal_tol();
    let mut best = seed;
    let seed_ratio = seed.excess.abs() / f64_max(seed.tol, MIN_TOL_DENOM);
    let mut best_infeas_sq = seed_ratio * seed_ratio;
    let mut best_score = best_infeas_sq / f64_max(weights.weight_checked(seed.position)?, floor);
    let seed_score = best_score;
    let mut ops = 0_u64;
    for entry in row_heap.entries() {
        let pos = entry.pos;
        if row_heap.is_rejected(pos) || pos == seed.position {
            continue;
        }
        ops = ops.saturating_add(1);
        let Some(row) = inspect_leaving_row(ctx.lp, state, aux_bounds, pos, primal_tol)? else {
            continue;
        };
        let ratio = row.excess.abs() / f64_max(row.tol, MIN_TOL_DENOM);
        let infeas_sq = ratio * ratio;
        let w = f64_max(weights.weight_checked(pos)?, floor);
        if infeas_sq.total_cmp(&(best_score * w)).is_gt() {
            let score = infeas_sq / w;
            best = row;
            best_score = score;
            best_infeas_sq = infeas_sq;
        } else if infeas_sq.total_cmp(&best_infeas_sq).is_gt() && best_score.total_cmp(&1.0).is_le()
        {
            best = row;
            best_infeas_sq = infeas_sq;
        }
    }
    if best.position != seed.position {
        row_heap.update(seed.position, seed.col, seed_score)?;
    }
    row_heap.update(best.position, best.col, best_score)?;
    let _ = control.record(CounterFamily::Scan, Ops::new(ops.max(1)));
    Ok(Some(best))
}

/// Rebuilds the indexed infeasible-row max-heap by scanning every basis slot.
pub(in crate::engine::simplex) fn enqueue_all_infeasible(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &EdgeWeightEngine<Position>,
    aux_bounds: Option<BoxBounds>,
    row_heap: &mut InfeasibleRowHeap,
) -> Result<(), Error> {
    let row_count = state.basis.partition().row_count();
    let row_u32 = ctx.lp.row_count_u32();
    row_heap.ensure_dim(row_u32)?;
    row_heap.clear();
    let floor = weights.floor();
    for idx in 0..row_count {
        let pos = Position::new(checked_u32(idx, TableKind::IndexTable)?);
        if row_heap.is_rejected(pos) {
            continue;
        }
        if let Some(row) =
            inspect_leaving_row(ctx.lp, state, aux_bounds, pos, ctx.policy.primal_tol())?
        {
            let (_, score) =
                dual_row_score(row.excess, row.tol, weights.weight_checked(pos)?, floor);
            row_heap.update(pos, row.col, score)?;
        }
    }
    Ok(())
}

/// Mutable dual schedule, overlay, and workspace bundle (<= 3 `&mut` borrows).
pub(in crate::engine::simplex) struct DualLoopMut<'a> {
    pub(in crate::engine::simplex) overlay: &'a mut PerturbOverlay,
    pub(in crate::engine::simplex) schedule: &'a mut LoopSchedule,
    pub(in crate::engine::simplex) row_heap: &'a mut InfeasibleRowHeap,
}

/// Mutable engine, weight, and workspace bundle (<= 3 `&mut` borrows).
pub(in crate::engine::simplex) struct DualEngineMut<'a> {
    pub(in crate::engine::simplex) state: &'a mut EngineState,
    pub(in crate::engine::simplex) weights: &'a mut EdgeWeightEngine<Position>,
    pub(in crate::engine::simplex) ws: &'a mut SimplexWorkspace,
}

/// Recomputes basic primal values and refreshes the entire infeasible-row max-heap.
pub(in crate::engine::simplex) fn recompute_primals(
    ctx: SolveContext<'_>,
    aux_bounds: Option<BoxBounds>,
    eng: &mut DualEngineMut<'_>,
    schedule: &mut LoopSchedule,
    row_heap: &mut InfeasibleRowHeap,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    schedule.reset_recompute();
    eng.state
        .iterate
        .recompute_primal(ctx.lp, &eng.state.basis, eng.ws, ctx.policy, control)?;
    enqueue_all_infeasible(ctx, eng.state, eng.weights, aux_bounds, row_heap)
}

/// Refactorizes the basis, repairing singular slots and preserving untouched dual weights.
pub(in crate::engine::simplex) fn rebuild_dual_factor(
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

/// Refreshes dual factorization, duals, active shifts, nonbasic statuses, and basic primals.
pub(in crate::engine::simplex) fn refresh_dual_state(
    ctx: SolveContext<'_>,
    phase: &mut DualPhase,
    eng: &mut DualEngineMut<'_>,
    loop_mut: &mut DualLoopMut<'_>,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    loop_mut.row_heap.clear_rejected();
    eng.ws.ratio.clear_entry_penalties();
    if !rebuild_dual_factor(ctx, eng.state, eng.weights, eng.ws, control)? {
        *phase = settle_dual(ctx, eng, loop_mut, control)?;
        return Ok(());
    }
    eng.state
        .iterate
        .recompute_duals(ctx.lp, &eng.state.basis, eng.ws, ctx.policy, control)?;
    if phase.is_phase_one() && !loop_mut.schedule.is_shifted() {
        if is_real_dual_feasible(ctx.lp, eng.state, ctx.policy.dual_tol())? {
            *phase = DualPhase::phase_two(ctx.lp);
        }
        if !place_nonbasics(ctx.lp, eng.state, phase.aux_bounds(), ctx.policy.dual_tol())? {
            *phase = settle_dual(ctx, eng, loop_mut, control)?;
            return Ok(());
        }
        return recompute_primals(
            ctx,
            phase.aux_bounds(),
            eng,
            loop_mut.schedule,
            loop_mut.row_heap,
            control,
        );
    }
    reapply_cost_shifts(ctx, eng.state, loop_mut.overlay, eng.ws, control)?;
    if !place_nonbasics(ctx.lp, eng.state, phase.aux_bounds(), ctx.policy.dual_tol())?
        && !shift_dual_violations(
            ctx,
            eng.state,
            loop_mut.overlay,
            loop_mut.schedule,
            phase.cost_norm(ctx.lp),
        )?
    {
        *phase = settle_dual(ctx, eng, loop_mut, control)?;
        return Ok(());
    }
    recompute_primals(
        ctx,
        phase.aux_bounds(),
        eng,
        loop_mut.schedule,
        loop_mut.row_heap,
        control,
    )
}

/// Clears cost shifts, recomputes exact duals, selects working vs box bounds, places nonbasics,
/// and recomputes basic primals.
pub(in crate::engine::simplex) fn settle_dual(
    ctx: SolveContext<'_>,
    eng: &mut DualEngineMut<'_>,
    loop_mut: &mut DualLoopMut<'_>,
    control: &mut RunControl<'_>,
) -> Result<DualPhase, Error> {
    loop_mut.overlay.clear();
    loop_mut.row_heap.clear_rejected();
    eng.ws.ratio.clear_entry_penalties();
    loop_mut.schedule.set_shift_state(ShiftState::Unshifted);
    eng.state
        .iterate
        .recompute_duals(ctx.lp, &eng.state.basis, eng.ws, ctx.policy, control)?;
    let phase = if is_real_dual_feasible(ctx.lp, eng.state, ctx.policy.dual_tol())? {
        DualPhase::phase_two(ctx.lp)
    } else {
        DualPhase::PhaseOne(BoxBounds::RECESSION)
    };
    let _ = place_nonbasics(ctx.lp, eng.state, phase.aux_bounds(), ctx.policy.dual_tol())?;
    recompute_primals(
        ctx,
        phase.aux_bounds(),
        eng,
        loop_mut.schedule,
        loop_mut.row_heap,
        control,
    )?;
    Ok(phase)
}

/// Applies small decreasing deterministic index/hash-keyed cost shifts to nonbasic columns.
pub(in crate::engine::simplex) fn apply_dual_perturbation(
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
        let mag = overlay.col_magnitude(col, effective_dual_tol(base_tol, cost));
        let sign = match status {
            Status::Nonbasic(NonbasicStatus::AtLower) => 1.0,
            Status::Nonbasic(NonbasicStatus::AtUpper) => -1.0,
            Status::Nonbasic(
                NonbasicStatus::Fixed | NonbasicStatus::Free | NonbasicStatus::SuperBasic,
            )
            | Status::Basic(_) => continue,
        };
        if (overlay.cost_shift_checked(col)? + sign * mag)
            .abs()
            .total_cmp(&cap)
            .is_le()
        {
            overlay.add_cost_shift(col_count, col, sign * mag)?;
        }
    }
    overlay.escalate(PERTURB_ESCALATE_STEP);
    schedule.set_shift_state(overlay.shift_state());
    Ok(())
}

/// Reapplies active cost shifts onto freshly recomputed duals and reduced costs by solving
/// `B^T delta_y = shift_B`, updating `y += delta_y`, and setting
/// `rc_N += shift_N - delta_y^T [A_N, -I_N]` so `rc_B` remains exactly `0.0`.
pub(in crate::engine::simplex) fn reapply_cost_shifts(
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
pub(in crate::engine::simplex) fn shift_dual_violations(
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
        let col = Col::new(checked_u32(idx, TableKind::IndexTable)?);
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
