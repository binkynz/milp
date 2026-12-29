//! Dual simplex leaving-row selection, ratio candidate collection, pivot preparation, and
//! post-pivot queue/weight updates.

use milp_core::domain::BoundSide;
use milp_core::util::f64_max;

use super::bounds::{BoxBounds, DualPhase, LeavingRow, active_range, inspect_leaving_row};
use super::restore::enqueue_all_infeasible;
use crate::basis::{Basis, RefactorReason, Status};
use crate::simplex::overlay::PerturbOverlay;
use crate::simplex::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use crate::simplex::pricing::{
    effective_dual_tol, is_genuine_row_entry, pivots_agree, range_width, should_full_rescan,
};
use crate::simplex::ratio::DualCandidate;
use crate::simplex::schedule::{LoopSchedule, PricingRule};
use crate::simplex::weights::{EdgeWeightEngine, WeightOutcome, WeightPivot, WeightState};
use crate::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::types::{Error, Position, RunControl, Stage};

/// Multiplier on `zero_tol` defining the minimum relaxed pivot floor during dual retry.
const RELAXED_ZERO_FACTOR: f64 = 10.0;
/// Fraction of `pivot_tol` used as the candidate relaxed floor during dual retry.
const RELAXED_PIVOT_FACTOR: f64 = 1e-3;

/// Selects the leaving primal-infeasible row using steepest-edge/Devex/Dantzig scoring (or
/// smallest basic column index under Bland's rule).
pub(in crate::simplex) fn select_leaving_row(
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

/// Dual ratio-test winner paired with the pivot magnitude floor that admitted it.
#[derive(Clone, Copy, Debug)]
pub(in crate::simplex) struct DualSelection {
    /// Selected entering candidate column.
    pub(in crate::simplex) entering: DualCandidate,
    /// Pivot floor used during candidate collection (`pivot_tol`, or relaxed retry floor).
    pub(in crate::simplex) pivot_floor: f64,
}

/// Collects dual ratio-test candidates and selects the entering column, retrying once with a
/// relaxed floor if an unbounded genuine sub-`pivot_tol` entry or overflowing finite-width slack
/// caused `dual_margin` to diverge to `-inf`.
pub(in crate::simplex) fn select_dual_with_retry(
    ctx: SolveContext<'_>,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    leaving: LeavingRow,
    rule: PricingRule,
    ws: &mut SimplexWorkspace,
) -> Result<Option<DualSelection>, Error> {
    let excess = leaving.excess.abs();
    let pivot_tol = ctx.policy.pivot_tol();
    collect_dual_candidates_with_floor(ctx, state, aux_bounds, leaving, pivot_tol, ws)?;
    if let Some(entering) = ws.ratio.select_dual(rule, excess, leaving.tol)? {
        return Ok(Some(DualSelection {
            entering,
            pivot_floor: pivot_tol,
        }));
    }
    if !excess.is_finite()
        || ws
            .ratio
            .dual_margin(excess)
            .total_cmp(&f64::NEG_INFINITY)
            .is_ne()
    {
        return Ok(None);
    }
    let relaxed_floor = f64_max(
        ctx.policy.zero_tol() * RELAXED_ZERO_FACTOR,
        pivot_tol * RELAXED_PIVOT_FACTOR,
    );
    if relaxed_floor.total_cmp(&pivot_tol).is_ge() {
        return Ok(None);
    }
    collect_dual_candidates_with_floor(ctx, state, aux_bounds, leaving, relaxed_floor, ws)?;
    Ok(ws
        .ratio
        .select_dual(rule, excess, leaving.tol)?
        .map(|entering| DualSelection {
            entering,
            pivot_floor: relaxed_floor,
        }))
}

/// Collects blocking dual ratio-test candidates from `ws.work_row` admitting entries strictly above
/// `pivot_floor`, applying the column-local cancellation speck filter and absorbing genuine
/// sub-floor slope.
pub(in crate::simplex) fn collect_dual_candidates_with_floor(
    ctx: SolveContext<'_>,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    leaving: LeavingRow,
    pivot_floor: f64,
    ws: &mut SimplexWorkspace,
) -> Result<(), Error> {
    ws.ratio.clear_dual();
    let dir = leaving.direction();
    let zero_tol = ctx.policy.zero_tol();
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
        if abs_oriented.total_cmp(&pivot_floor).is_le() {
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

/// Prepared dual pivot quantities computed before basis mutation so rejected pivots leave
/// `overlay`, `schedule`, and `reduced_costs` untouched.
#[derive(Clone, Copy, Debug)]
pub(in crate::simplex) struct PreparedDualPivot {
    /// Primal step applied to the entering column.
    pub(in crate::simplex) primal_step: f64,
    /// Dual step applied along `rho` and `work_row`.
    pub(in crate::simplex) dual_step: f64,
    /// Expected pivot element from `BTRAN` (`ws.work_row[entering]`).
    pub(in crate::simplex) expected: f64,
    /// Optional entering cost shift to apply to the overlay once `apply_pivot_tx` succeeds.
    pub(in crate::simplex) entering_rc_shift: Option<f64>,
}

/// Bundled inputs for [`prepare_dual_pivot`].
#[derive(Clone, Copy, Debug)]
pub(in crate::simplex) struct DualPrepReq {
    pub(in crate::simplex) is_shifted: bool,
    pub(in crate::simplex) leaving: LeavingRow,
    pub(in crate::simplex) selection: DualSelection,
}

/// Solves `FTRAN` for the entering column, aggregated BFRT bound flips, and dual steepest-edge
/// `tau`, returning `Some(PreparedDualPivot)` or `None` on pivot disagreement or floor rejection.
pub(in crate::simplex) fn prepare_dual_pivot(
    ctx: SolveContext<'_>,
    state: &EngineState,
    weights: &EdgeWeightEngine<Position>,
    req: DualPrepReq,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<Option<PreparedDualPivot>, Error> {
    let DualPrepReq {
        is_shifted,
        leaving,
        selection,
    } = req;
    let entering = selection.entering;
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
    if !pivots_agree(pivot, expected) || pivot.abs().total_cmp(&selection.pivot_floor).is_le() {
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
    let (dual_step, entering_rc_shift) = if entering.rc_mag == 0.0 {
        let cost = ctx
            .lp
            .min_cost(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        let tol = effective_dual_tol(ctx.policy.dual_tol(), cost);
        let shift = ((is_shifted && rc_ent != 0.0) || rc_ent.abs().total_cmp(&tol).is_gt())
            .then_some(-rc_ent);
        (0.0, shift)
    } else {
        (leaving.direction() * entering.ratio(), None)
    };
    Ok(Some(PreparedDualPivot {
        primal_step,
        dual_step,
        expected,
        entering_rc_shift,
    }))
}

/// Outcome of a committed dual pivot transaction.
pub(in crate::simplex) struct CommittedDualPivot {
    pub(in crate::simplex) pivot: WeightPivot<Position>,
    pub(in crate::simplex) refactor: Option<RefactorReason>,
}

/// Bundled inputs for [`commit_dual_pivot`].
#[derive(Clone, Copy, Debug)]
pub(in crate::simplex) struct DualCommitReq {
    pub(in crate::simplex) aux_bounds: Option<BoxBounds>,
    pub(in crate::simplex) leaving: LeavingRow,
    pub(in crate::simplex) sel: DualSelection,
    pub(in crate::simplex) prep: PreparedDualPivot,
}

/// Bundled mutable dual control state passed to [`commit_dual_pivot`].
pub(in crate::simplex) struct DualCtrlState<'a> {
    pub(in crate::simplex) overlay: &'a mut PerturbOverlay,
    pub(in crate::simplex) schedule: &'a mut LoopSchedule,
}

/// Executes the prepared dual pivot via [`apply_pivot_tx`] and applies any deferred entering
/// cost shift only after the transaction succeeds. Returns `None` on `SingularSlot`.
pub(in crate::simplex) fn commit_dual_pivot(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    ctrl_state: DualCtrlState<'_>,
    req: DualCommitReq,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<Option<CommittedDualPivot>, Error> {
    let DualCtrlState { overlay, schedule } = ctrl_state;
    let DualCommitReq {
        aux_bounds,
        leaving,
        sel,
        prep,
    } = req;
    let leaving_range = active_range(ctx.lp, aux_bounds, leaving.col)?;
    let req = PivotRequest {
        leaving: leaving.position,
        entering: sel.entering.col,
        leaving_status: leaving.leaving_status(leaving_range),
        leaving_bound: leaving.bound,
        primal_step: prep.primal_step,
        dual_step: prep.dual_step,
        flip_count: ws.ratio.flips().len(),
        expected_pivot: prep.expected,
        pivot_floor: sel.pivot_floor,
    };
    match apply_pivot_tx(ctx.lp, state, ws, req, ctx.policy, control)? {
        PivotOutcome::SingularSlot(_) => Ok(None),
        PivotOutcome::Applied { delta, refactor } => {
            if let Some(shift) = prep.entering_rc_shift {
                let col_count = state.basis.partition().col_count();
                overlay.add_cost_shift(col_count, sel.entering.col, shift)?;
                schedule.set_shift_state(overlay.shift_state());
            }
            Ok(Some(CommittedDualPivot {
                pivot: WeightPivot {
                    leaving: delta.leaving_pos,
                    entering: delta.entering,
                    pivot_alpha: delta.pivot_elem,
                    ref_norm_sq: 0.0,
                },
                refactor,
            }))
        }
    }
}

/// Updates the infeasible-row queue (incremental vs full rescan) and dual edge weights after an
/// accepted pivot.
pub(in crate::simplex) fn finish_dual_pivot(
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
