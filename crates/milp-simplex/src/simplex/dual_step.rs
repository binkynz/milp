//! Dual simplex leaving-row selection, ratio candidate collection, pivot preparation, and
//! post-pivot queue/weight updates.

use milp_core::domain::BoundSide;
use milp_core::util::f64_max;

use super::dual_bounds::{BoxBounds, DualPhase, LeavingRow, active_range, inspect_leaving_row};
use super::dual_restore::enqueue_all_infeasible;
use super::overlay::PerturbOverlay;
use super::pricing::{
    effective_dual_tol, is_genuine_row_entry, pivots_agree, range_width, should_full_rescan,
};
use super::ratio::DualCandidate;
use super::schedule::{LoopSchedule, PricingRule};
use super::weights::{EdgeWeightEngine, WeightOutcome, WeightPivot, WeightState};
use super::{EngineState, SimplexWorkspace, SolveContext};
use crate::basis::{Basis, Status};
use crate::types::{Error, Position, RunControl, Stage};

/// Selects the leaving primal-infeasible row using steepest-edge/Devex/Dantzig scoring (or
/// smallest basic column index under Bland's rule).
pub(super) fn select_leaving_row(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &EdgeWeightEngine<Position>,
    phase: DualPhase,
    rule: PricingRule,
    ws: &mut SimplexWorkspace,
) -> Result<Option<LeavingRow>, Error> {
    let aux_bounds = phase.aux_bounds();
    let is_bland = rule == PricingRule::Bland;
    let pending = ws.row_queue.len();
    let mut best: Option<(LeavingRow, f64)> = None;
    for _ in 0..pending {
        let Some(pos) = ws.row_queue.pop() else {
            break;
        };
        let Some(row) =
            inspect_leaving_row(ctx.lp, state, aux_bounds, pos, ctx.policy.primal_tol())?
        else {
            continue;
        };
        let _ = ws.row_queue.push(pos);
        let score = if is_bland {
            0.0
        } else {
            let ratio = row.excess.abs() / f64_max(row.tol, 1e-12);
            (ratio * ratio) / f64_max(weights.weight_checked(pos)?, weights.floor())
        };
        let better = best.is_none_or(|(cur, cur_score)| {
            if is_bland {
                row.col < cur.col
            } else {
                score.total_cmp(&cur_score).is_gt()
                    || (score.total_cmp(&cur_score).is_eq() && row.col < cur.col)
            }
        });
        if better {
            best = Some((row, score));
        }
    }
    Ok(best.map(|(row, _)| row))
}

/// Collects blocking dual ratio-test candidates from `ws.work_row`, applying the column-local
/// cancellation speck filter and absorbing genuine sub-pivot-tolerance slope.
pub(super) fn collect_dual_candidates(
    ctx: SolveContext<'_>,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    leaving: LeavingRow,
    ws: &mut SimplexWorkspace,
) -> Result<(), Error> {
    ws.ratio.clear_dual();
    let dir = leaving.direction();
    let (pivot_tol, zero_tol) = (ctx.policy.pivot_tol(), ctx.policy.zero_tol());
    let mut rho_norm = 0.0_f64;
    for &row in ws.rho.touched() {
        let mult = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
        if !mult.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        rho_norm = f64_max(rho_norm, mult.abs());
    }
    let speck_zero = zero_tol * rho_norm;
    for &col in ws.work_row.touched() {
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        let raw = ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
        if !raw.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let oriented = raw * dir;
        let blocks = match status {
            Status::AtLower => oriented.total_cmp(&0.0).is_gt(),
            Status::AtUpper => oriented.total_cmp(&0.0).is_lt(),
            Status::Free | Status::SuperBasic => oriented != 0.0,
            Status::Fixed | Status::Basic(_) => false,
        };
        if !blocks {
            continue;
        }
        let abs_oriented = oriented.abs();
        let width = range_width(active_range(ctx.lp, aux_bounds, col)?);
        if abs_oriented.total_cmp(&pivot_tol).is_le() {
            if abs_oriented.total_cmp(&speck_zero).is_gt()
                || is_genuine_row_entry(ctx.lp, &ws.rho, col, abs_oriented, zero_tol)
            {
                let slack = width.map_or(f64::INFINITY, |w| {
                    let prod = abs_oriented * w;
                    if prod.is_finite() {
                        prod
                    } else {
                        f64::INFINITY
                    }
                });
                ws.ratio.absorb_slack(slack);
            }
            continue;
        }
        if abs_oriented.total_cmp(&speck_zero).is_le()
            && !is_genuine_row_entry(ctx.lp, &ws.rho, col, abs_oriented, zero_tol)
        {
            continue;
        }
        let rc = state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let cost = ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        ws.ratio.push_dual(DualCandidate::new(
            col,
            f64_max(rc * oriented.signum(), 0.0),
            oriented,
            effective_dual_tol(ctx.policy.dual_tol(), cost),
            width,
        ));
    }
    Ok(())
}

/// Solves `FTRAN` for the entering column, aggregated BFRT bound flips, and dual steepest-edge
/// `tau`, returning `Some((primal_step, dual_step, expected_pivot))` or `None` on disagreement.
#[expect(
    clippy::too_many_arguments,
    reason = "explicit dual pivot prep state keeps driver thin without extra wrapper types"
)]
pub(super) fn prepare_dual_pivot(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &EdgeWeightEngine<Position>,
    overlay: &mut PerturbOverlay,
    schedule: &mut LoopSchedule,
    leaving: LeavingRow,
    entering: DualCandidate,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<Option<(f64, f64, f64)>, Error> {
    Basis::extract_col_scaled(ctx.lp, entering.col, &mut ws.work_col)?;
    state.basis.ftran_with(
        &ws.work_col,
        &mut ws.alpha,
        ctx.policy,
        &mut ws.solve,
        control,
    )?;
    let pivot = ws
        .alpha
        .get(leaving.position)
        .ok_or(Error::DimensionMismatch)?;
    let expected = ws
        .work_row
        .get(entering.col)
        .ok_or(Error::DimensionMismatch)?;
    if !pivots_agree(pivot, expected) || pivot.abs().total_cmp(&ctx.policy.pivot_tol()).is_le() {
        return Ok(None);
    }
    ws.flip_rhs.clear();
    ws.flip_sol.clear();
    if !ws.ratio.flips().is_empty() {
        for &(col, target, width) in ws.ratio.flips() {
            let delta = match target {
                BoundSide::Upper => width,
                BoundSide::Lower => -width,
            };
            Basis::extract_col_scaled(ctx.lp, col, &mut ws.work_col)?;
            for &row in ws.work_col.touched() {
                let val = ws.work_col.get(row).ok_or(Error::DimensionMismatch)?;
                ws.flip_rhs.accumulate(row, val * delta, |acc, d| acc + d)?;
            }
        }
        state.basis.ftran_with(
            &ws.flip_rhs,
            &mut ws.flip_sol,
            ctx.policy,
            &mut ws.solve,
            control,
        )?;
    }
    if matches!(weights.state(), WeightState::SteepestEdge { .. }) {
        state
            .basis
            .ftran_with(&ws.rho, &mut ws.tau, ctx.policy, &mut ws.solve, control)?;
    }
    let flipped = ws
        .flip_sol
        .get(leaving.position)
        .ok_or(Error::DimensionMismatch)?;
    let primal_step = (leaving.excess - flipped) / pivot;
    let rc_ent = state
        .iterate
        .reduced_costs
        .get(entering.col)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    let dual_step = if entering.rc_mag == 0.0 {
        let cost = ctx
            .lp
            .min_cost(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        let tol = effective_dual_tol(ctx.policy.dual_tol(), cost);
        if (schedule.is_shifted() && rc_ent != 0.0) || rc_ent.abs().total_cmp(&tol).is_gt() {
            overlay.add_cost_shift(state.basis.partition().col_count(), entering.col, -rc_ent)?;
            *state
                .iterate
                .reduced_costs
                .get_mut(entering.col)
                .ok_or(Error::DimensionMismatch)? = 0.0;
            schedule.set_shift_state(overlay.shift_state());
        }
        0.0
    } else {
        leaving.direction() * entering.ratio()
    };
    Ok(Some((primal_step, dual_step, expected)))
}

/// Updates the infeasible-row queue (incremental vs full rescan) and dual edge weights after an
/// accepted pivot.
pub(super) fn finish_dual_pivot(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &mut EdgeWeightEngine<crate::types::Position>,
    aux_bounds: Option<BoxBounds>,
    pivot: WeightPivot<crate::types::Position>,
    ws: &mut SimplexWorkspace,
) -> Result<(), Error> {
    let row_count = state.basis.partition().row_count();
    if should_full_rescan(ws.ratio.changed_rows().len(), row_count) {
        enqueue_all_infeasible(ctx, state, aux_bounds, ws)?;
    } else {
        for &pos in ws.ratio.changed_rows() {
            if inspect_leaving_row(ctx.lp, state, aux_bounds, pos, ctx.policy.primal_tol())?
                .is_some()
            {
                let _ = ws.row_queue.push(pos);
            }
        }
    }
    let outcome = weights.update_dual(pivot, &ws.alpha, &ws.rho, &ws.tau)?;
    weights.note_devex_entering(pivot.entering);
    if matches!(outcome, WeightOutcome::ResetRequired) {
        weights.reset_dual(ctx.lp, state.basis.partition())?;
    }
    Ok(())
}
