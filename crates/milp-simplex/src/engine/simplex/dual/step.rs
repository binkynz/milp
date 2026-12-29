//! Dual simplex leaving-row selection, ratio candidate collection, pivot preparation, and
//! post-pivot queue/weight updates.

use milp_core::domain::BoundSide;
use milp_core::index::TableKind;
use milp_core::util::{f64_max, f64_min};

use super::bounds::{BoxBounds, LeavingRow, active_range, inspect_leaving_row};
use super::restore::enqueue_all_infeasible;
use crate::engine::basis::{Basis, NonbasicStatus, PivotFtranIo, RefactorReason, Status};
use crate::engine::simplex::perturb::PerturbOverlay;
use crate::engine::simplex::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use crate::engine::simplex::pricing::{
    effective_dual_tol, is_genuine_row_entry, pivots_agree, range_width, should_full_rescan,
};
use crate::engine::simplex::ratio::DualCandidate;
use crate::engine::simplex::row_heap::{InfeasibleRowHeap, dual_row_score};
use crate::engine::simplex::schedule::{LoopSchedule, PricingRule};
use crate::engine::simplex::weights::{EdgeWeightEngine, WeightOutcome, WeightPivot, WeightState};
use crate::engine::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::engine::types::{Error, Position, RunControl, Stage, checked_u32};

const ACTIVITY_ROUNDOFF: f64 = 1e-11;

/// Checks whether scaled row activities `A x - s` remain within tolerance of zero.
pub(in crate::engine::simplex) fn is_primal_consistent(
    ctx: SolveContext<'_>,
    state: &EngineState,
) -> bool {
    let largest = state.iterate.primal.norm_inf();
    let limit = f64_max(1e-7, 100.0 * ctx.policy.zero_tol()) + ACTIVITY_ROUNDOFF * largest;
    state
        .iterate
        .max_primal_residual(ctx.lp)
        .is_ok_and(|res| res.get().total_cmp(&limit).is_le())
}

/// Checks whether `ws.rho^T B = e_{leaving.position}^T` within relative tolerance `1e-7`.
pub(in crate::engine::simplex) fn is_pivot_row_consistent(
    ctx: SolveContext<'_>,
    state: &EngineState,
    leaving: LeavingRow,
    ws: &mut SimplexWorkspace,
) -> Result<bool, Error> {
    let basic_count = state.basis.partition().row_count();
    for pos_idx in 0..basic_count {
        let pos = Position::new(checked_u32(pos_idx, TableKind::IndexTable)?);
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

/// Multiplier on `zero_tol` defining the minimum relaxed pivot floor during dual retry.
const RELAXED_ZERO_FACTOR: f64 = 10.0;
/// Fraction of `pivot_tol` used as the candidate relaxed floor during dual retry.
const RELAXED_PIVOT_FACTOR: f64 = 1e-3;

/// Dual ratio-test winner paired with the pivot magnitude floor that admitted it.
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::simplex) struct DualSelection {
    /// Selected entering candidate column.
    pub(in crate::engine::simplex) entering: DualCandidate,
    /// Pivot floor used during candidate collection (`pivot_tol`, or relaxed retry floor).
    pub(in crate::engine::simplex) pivot_floor: f64,
}

/// Collects dual ratio-test candidates and selects the entering column, retrying once with a
/// relaxed floor if an unbounded genuine sub-`pivot_tol` entry or overflowing finite-width slack
/// caused `dual_margin` to diverge to `-inf`.
pub(in crate::engine::simplex) fn select_dual_with_retry(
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
pub(in crate::engine::simplex) fn collect_dual_candidates_with_floor(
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
    let mut t_max_unbounded = f64::INFINITY;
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
            Status::Nonbasic(NonbasicStatus::AtLower) => oriented.total_cmp(&0.0).is_gt(),
            Status::Nonbasic(NonbasicStatus::AtUpper) => oriented.total_cmp(&0.0).is_lt(),
            Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic) => oriented != 0.0,
            Status::Nonbasic(NonbasicStatus::Fixed) | Status::Basic(_) => false,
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
        let cand = DualCandidate::new(
            col,
            f64_max(rc * oriented.signum(), 0.0),
            oriented,
            effective_dual_tol(ctx.policy.dual_tol(), cost),
            width,
        );
        if width.is_none() {
            t_max_unbounded = f64_min(t_max_unbounded, cand.relaxed_floor);
        } else if cand.ratio.total_cmp(&t_max_unbounded).is_gt() {
            continue;
        }
        ws.ratio.push_dual(cand);
    }
    Ok(())
}

/// Prepared dual pivot quantities computed before basis mutation so rejected pivots leave
/// `overlay`, `schedule`, and `reduced_costs` untouched.
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::simplex) struct PreparedDualPivot {
    /// Primal step applied to the entering column.
    pub(in crate::engine::simplex) primal_step: f64,
    /// Dual step applied along `rho` and `work_row`.
    pub(in crate::engine::simplex) dual_step: f64,
    /// Expected pivot element from `BTRAN` (`ws.work_row[entering]`).
    pub(in crate::engine::simplex) expected: f64,
    /// Optional entering cost shift to apply to the overlay once `apply_pivot_tx` succeeds.
    pub(in crate::engine::simplex) entering_rc_shift: Option<f64>,
    /// `DetClock` work delta consumed by dual steepest-edge `tau` FTRAN (0 in approx mode).
    pub(in crate::engine::simplex) tau_work: u64,
}

/// Bundled inputs for [`prepare_dual_pivot`].
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::simplex) struct DualPrepReq {
    pub(in crate::engine::simplex) is_shifted: bool,
    pub(in crate::engine::simplex) leaving: LeavingRow,
    pub(in crate::engine::simplex) selection: DualSelection,
}

/// Solves `FTRAN` for the entering column, aggregated BFRT bound flips, and dual steepest-edge
/// `tau`, returning `Some(PreparedDualPivot)` or `None` on pivot disagreement or floor rejection.
pub(in crate::engine::simplex) fn prepare_dual_pivot(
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
    state.basis.ftran_for_pivot(
        ctx.lp,
        entering.col,
        ctx.policy,
        PivotFtranIo {
            out: &mut ws.alpha,
            scratch: &mut ws.solve,
        },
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
        ws.solve.invalidate_spike();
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
            if let Err(err) = Basis::extract_col_scaled(ctx.lp, col, &mut ws.work_col) {
                ws.solve.invalidate_spike();
                return Err(err);
            }
            for &row in ws.work_col.touched() {
                let val = ws.work_col.get(row).ok_or(Error::DimensionMismatch)?;
                ws.flip_rhs.accumulate(row, val * delta, |acc, d| acc + d)?;
            }
        }
        if let Err(err) = state.basis.ftran_with(
            &ws.flip_rhs,
            &mut ws.flip_sol,
            ctx.policy,
            &mut ws.solve,
            control,
        ) {
            ws.solve.invalidate_spike();
            return Err(err);
        }
    }
    let mut tau_work = 0_u64;
    if matches!(weights.state(), WeightState::SteepestEdge { .. }) && !weights.is_approx_dse() {
        let before = control.tallies().work.get();
        if let Err(err) =
            state
                .basis
                .ftran_tau(&ws.rho, &mut ws.tau, ctx.policy, &mut ws.solve, control)
        {
            ws.solve.invalidate_spike();
            return Err(err);
        }
        tau_work = control.tallies().work.get().saturating_sub(before);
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
        tau_work,
    }))
}

/// Outcome of a committed dual pivot transaction.
pub(in crate::engine::simplex) struct CommittedDualPivot {
    pub(in crate::engine::simplex) pivot: WeightPivot<Position>,
    pub(in crate::engine::simplex) refactor: Option<RefactorReason>,
}

/// Bundled inputs for [`commit_dual_pivot`].
#[derive(Clone, Copy, Debug)]
pub(in crate::engine::simplex) struct DualCommitReq {
    pub(in crate::engine::simplex) aux_bounds: Option<BoxBounds>,
    pub(in crate::engine::simplex) leaving: LeavingRow,
    pub(in crate::engine::simplex) sel: DualSelection,
    pub(in crate::engine::simplex) prep: PreparedDualPivot,
}

/// Bundled mutable dual control state passed to [`commit_dual_pivot`].
pub(in crate::engine::simplex) struct DualCtrlState<'a> {
    pub(in crate::engine::simplex) overlay: &'a mut PerturbOverlay,
    pub(in crate::engine::simplex) schedule: &'a mut LoopSchedule,
}

/// Executes the prepared dual pivot via [`apply_pivot_tx`] and applies any deferred entering
/// cost shift only after the transaction succeeds. Returns `None` on `SingularSlot`.
pub(in crate::engine::simplex) fn commit_dual_pivot(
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
        use_cached_spike: true,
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

/// Target heap/weight/workspace references passed into [`finish_dual_pivot`].
pub(in crate::engine::simplex) struct FinishPivotIo<'a> {
    pub(in crate::engine::simplex) weights: &'a mut EdgeWeightEngine<Position>,
    pub(in crate::engine::simplex) row_heap: &'a mut InfeasibleRowHeap,
    pub(in crate::engine::simplex) ws: &'a mut SimplexWorkspace,
}

/// Updates the indexed infeasible-row max-heap (incremental vs full rescan) and dual edge
/// weights after an accepted pivot.
pub(in crate::engine::simplex) fn finish_dual_pivot(
    ctx: SolveContext<'_>,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    pivot: WeightPivot<Position>,
    io: FinishPivotIo<'_>,
) -> Result<(), Error> {
    let FinishPivotIo {
        weights,
        row_heap,
        ws,
    } = io;
    let outcome = weights.update_dual(pivot, &ws.alpha, &ws.rho, &ws.tau)?;
    weights.note_devex_entering(pivot.entering);
    let weights_reset = matches!(outcome, WeightOutcome::ResetRequired);
    if weights_reset {
        weights.reset_dual(ctx.lp, state.basis.partition())?;
    }
    let row_count = state.basis.partition().row_count();
    let floor = weights.floor();
    let dirty_est = ws
        .ratio
        .changed_rows()
        .len()
        .saturating_add(ws.alpha.touched_count());
    if weights_reset || should_full_rescan(dirty_est, row_count) {
        enqueue_all_infeasible(ctx, state, weights, aux_bounds, row_heap)?;
    } else {
        let primal_tol = ctx.policy.primal_tol();
        let mut refresh = |pos: Position| -> Result<(), Error> {
            if let Some(row) = inspect_leaving_row(ctx.lp, state, aux_bounds, pos, primal_tol)? {
                let (_, score) =
                    dual_row_score(row.excess, row.tol, weights.weight_checked(pos)?, floor);
                row_heap.update(pos, row.col, score)?;
            } else {
                row_heap.remove(pos);
            }
            Ok(())
        };
        for &pos in ws.ratio.changed_rows() {
            refresh(pos)?;
        }
        for &pos in ws.alpha.touched() {
            refresh(pos)?;
        }
        refresh(pivot.leaving)?;
    }
    Ok(())
}
