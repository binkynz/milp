//! Column-generation sifting driver reusing [`super::solve_dual`] through [`ColumnView::Mask`].
//!
//! Designed for wide LPs (`n >> m`). Seeds a deterministic working column set containing all
//! currently basic columns, all row logicals, and a deterministic subset of structural columns,
//! then alternates dual simplex solves on the masked view with exact-tolerance pricing of
//! inactive columns and cooldown purging of long-idle nonbasic columns.

use std::cmp::Ordering;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::{BitSet, IndexVec};
use milp_core::util::{f64_max, usize_to_u64};

use super::dual::solve_dual;
use super::pricing::{effective_dual_tol, resting_value};
use super::weights::EdgeWeightEngine;
use super::{
    ColumnView, EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, handle_empty_rows,
};
use crate::basis::Status;
use crate::types::{
    Col, Error, LpCol, LpRow, Position, RunControl, Stage, logical_col, structural_col,
};

const MAX_SIFT_ROUNDS: usize = 64;
const MIN_SEED_STRUCTURAL: usize = 64;
const MIN_ADD_BATCH: usize = 32;
const MAX_ADD_BATCH: usize = 256;
const PURGE_COOLDOWN_ROUNDS: u8 = 3;
const PURGE_SLACK_MULT: f64 = 10.0;
const MIN_PURGE_THRESHOLD: usize = 256;

/// Solves `ctx` via iterative dual-simplex sifting over [`ColumnView::Mask`], falling back to an
/// unmasked dual simplex solve if a working-set round limit or unverified infeasibility occurs.
///
/// The internal working mask is always intersected with any caller-supplied [`ColumnView::Mask`]
/// so excluded columns are never admitted. Returning [`PhaseOutcome::DualInfeasible`] from a
/// working subproblem is dual-sound for the full LP (a subset of dual constraints is infeasible),
/// even when the full LP might also be primal-infeasible.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
/// propagates unrecoverable numerical failures.
pub fn solve_sifting(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut EdgeWeightEngine<Position>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    let var_count = ctx.lp.var_count();
    let row_count = ctx.lp.row_count();
    let col_count = ctx.lp.bounds().len();
    if row_count == 0 {
        return handle_empty_rows(ctx, state, control);
    }
    let col_u32 = u32::try_from(col_count).map_err(|_| Error::DimensionMismatch)?;
    let row_u32 = ctx.lp.row_count_u32();
    ws.ensure_dims(row_u32, col_count)?;

    let mut mask = BitSet::new(col_u32);
    let mut active_structural = seed_working_mask(ctx, state, &mut mask)?;
    let mut idle_rounds = IndexVec::try_constant(var_count, 0_u8)?;
    let add_batch = (row_count / 2).clamp(MIN_ADD_BATCH, MAX_ADD_BATCH);
    let purge_threshold = row_count.saturating_mul(4).max(MIN_PURGE_THRESHOLD);

    for _round in 0..MAX_SIFT_ROUNDS {
        if let Some(stop) = control.check_stop() {
            return Ok(PhaseOutcome::Stopped(stop));
        }
        let sub_ctx = ctx.with_col_view(ColumnView::Mask(&mask));
        let outcome = solve_dual(sub_ctx, state, weights, ws, control)?;
        match outcome {
            PhaseOutcome::Stopped(k) => return Ok(PhaseOutcome::Stopped(k)),
            PhaseOutcome::Breakdown(s) => return Ok(PhaseOutcome::Breakdown(s)),
            PhaseOutcome::DualInfeasible { ray_hint } => {
                return Ok(PhaseOutcome::DualInfeasible { ray_hint });
            }
            PhaseOutcome::PrimalInfeasible { ray_hint } => {
                let added = admit_farkas_violators(
                    ctx,
                    state,
                    &mut mask,
                    ray_hint.as_deref(),
                    add_batch,
                    control,
                )?;
                if added == 0 {
                    return solve_dual(ctx, state, weights, ws, control);
                }
                active_structural = active_structural.saturating_add(added);
            }
            PhaseOutcome::Optimal => {
                let violators = price_inactive_structural(ctx, state, &mask, control)?;
                if violators.is_empty() {
                    return Ok(PhaseOutcome::Optimal);
                }
                if active_structural > purge_threshold {
                    let purged = purge_idle_columns(
                        ctx,
                        state,
                        &mut mask,
                        &mut idle_rounds,
                        active_structural - purge_threshold,
                    )?;
                    active_structural = active_structural.saturating_sub(purged);
                } else {
                    update_idle_counts(ctx, state, &mask, &mut idle_rounds)?;
                }
                let added =
                    admit_candidates(state, &mut mask, &mut idle_rounds, &violators, add_batch)?;
                if added == 0 {
                    return solve_dual(ctx, state, weights, ws, control);
                }
                active_structural = active_structural.saturating_add(added);
            }
        }
        if let Some(stop) = control.check_stop() {
            return Ok(PhaseOutcome::Stopped(stop));
        }
    }

    solve_dual(ctx, state, weights, ws, control)
}

fn seed_working_mask(
    ctx: SolveContext<'_>,
    state: &EngineState,
    mask: &mut BitSet<Col>,
) -> Result<usize, Error> {
    let var_count = ctx.lp.var_count();
    let row_count = ctx.lp.row_count();
    let mut active_structural = 0_usize;

    // Always admit basic columns and row logicals allowed by `ctx.col_view` so the working mask
    // stays strictly inside any outer `ColumnView::Mask`.
    for (_, &col) in state.basis.partition().basic_cols().iter() {
        if ctx.col_view.admits(col) && mask.insert(col) && col.index() < var_count {
            active_structural = active_structural.saturating_add(1);
        }
    }
    for row_idx in 0..row_count {
        let lp_row = LpRow::new(u32::try_from(row_idx).map_err(|_| Error::DimensionMismatch)?);
        let col = logical_col(var_count, lp_row)?;
        if ctx.col_view.admits(col) {
            let _ = mask.insert(col);
        }
    }

    let seed_target = row_count
        .saturating_mul(2)
        .max(MIN_SEED_STRUCTURAL)
        .min(var_count);
    if active_structural >= seed_target {
        return Ok(active_structural);
    }

    let mut ranked: Vec<(f64, LpCol)> = Vec::with_capacity(var_count);
    for idx in 0..var_count {
        let lp_col = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let col = structural_col(lp_col);
        if mask.contains(col) || !ctx.col_view.admits(col) {
            continue;
        }
        let cost = *ctx
            .lp
            .min_costs()
            .get(col)
            .ok_or(Error::DimensionMismatch)?;
        ranked.push((cost, lp_col));
    }
    ranked.sort_unstable_by(|&(ca, a), &(cb, b)| ca.total_cmp(&cb).then_with(|| a.cmp(&b)));
    for (_, lp_col) in ranked.into_iter().take(seed_target - active_structural) {
        if mask.insert(structural_col(lp_col)) {
            active_structural = active_structural.saturating_add(1);
        }
    }
    Ok(active_structural)
}

pub(super) fn price_inactive_structural(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    mask: &BitSet<Col>,
    control: &mut RunControl<'_>,
) -> Result<Vec<(f64, LpCol)>, Error> {
    let var_count = ctx.lp.var_count();
    let mut visited = 0_usize;
    let mut violators = Vec::new();
    let dual = state.iterate.dual.as_slice();
    let base_tol = ctx.policy.dual_tol();

    for idx in 0..var_count {
        let lp_col = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let col = structural_col(lp_col);
        if mask.contains(col) || !ctx.col_view.admits(col) {
            continue;
        }
        let cost = *ctx
            .lp
            .min_costs()
            .get(col)
            .ok_or(Error::DimensionMismatch)?;
        let (rows, vals) = ctx.lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
        visited = visited.saturating_add(rows.len().max(1));
        let mut rc = cost;
        for (&row, &a) in rows.iter().zip(vals) {
            let y = *dual.get(row.index()).ok_or(Error::DimensionMismatch)?;
            rc -= a * y;
        }
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let range = ctx.lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        *state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = resting_value(range, status)?;
        *state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = rc;
        let tol = effective_dual_tol(base_tol, cost);
        let viol = status.dual_violation(rc, tol);
        if viol.total_cmp(&0.0).is_gt() {
            violators.push((viol, lp_col));
        }
    }
    let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
    violators.sort_unstable_by(|&(va, a), &(vb, b)| vb.total_cmp(&va).then_with(|| a.cmp(&b)));
    Ok(violators)
}

pub(super) fn admit_farkas_violators(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    mask: &mut BitSet<Col>,
    ray_hint: Option<&[(LpRow, f64)]>,
    add_batch: usize,
    control: &mut RunControl<'_>,
) -> Result<usize, Error> {
    let Some(hint) = ray_hint else {
        return Ok(0);
    };
    if hint.is_empty() {
        return Ok(0);
    }
    let row_count = ctx.lp.row_count();
    let var_count = ctx.lp.var_count();
    let mut y_dense = vec![0.0_f64; row_count];
    let mut norm = 0.0_f64;
    for &(row, val) in hint {
        let slot = y_dense
            .get_mut(row.index())
            .ok_or(Error::DimensionMismatch)?;
        if !val.is_finite() {
            return Ok(0);
        }
        *slot = val;
        norm = f64_max(norm, val.abs());
    }
    if !norm.is_finite() || norm.total_cmp(&0.0).is_le() {
        return Ok(0);
    }
    let tol = effective_dual_tol(ctx.policy.dual_tol(), norm);
    let mut candidates = Vec::new();
    let mut visited = 0_usize;
    for idx in 0..var_count {
        let lp_col = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let col = structural_col(lp_col);
        if mask.contains(col) || !ctx.col_view.admits(col) {
            continue;
        }
        let (rows, vals) = ctx.lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
        visited = visited.saturating_add(rows.len().max(1));
        let mut neg_aty = 0.0_f64;
        for (&row, &a) in rows.iter().zip(vals) {
            let y = *y_dense.get(row.index()).ok_or(Error::DimensionMismatch)?;
            neg_aty -= a * y;
        }
        if !neg_aty.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        // A column can improve feasibility iff moving away from its resting bound produces
        // a strictly negative reduced Farkas entry (matches `dual_violation` sign convention).
        let viol = status.dual_violation(neg_aty, tol);
        if viol.total_cmp(&0.0).is_gt() {
            candidates.push((viol, lp_col));
        }
    }
    let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
    candidates.sort_unstable_by(|&(va, a), &(vb, b)| vb.total_cmp(&va).then_with(|| a.cmp(&b)));
    let mut added = 0_usize;
    for (_, lp_col) in candidates.into_iter().take(add_batch) {
        if mask.insert(structural_col(lp_col)) {
            added = added.saturating_add(1);
        }
    }
    Ok(added)
}

fn admit_candidates(
    state: &EngineState,
    mask: &mut BitSet<Col>,
    idle_rounds: &mut IndexVec<LpCol, u8>,
    violators: &[(f64, LpCol)],
    add_batch: usize,
) -> Result<usize, Error> {
    let mut added = 0_usize;
    for &(_, lp_col) in violators.iter().take(add_batch) {
        let col = structural_col(lp_col);
        if !state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?
            .is_basic()
            && mask.insert(col)
        {
            *idle_rounds
                .get_mut(lp_col)
                .ok_or(Error::DimensionMismatch)? = 0;
            added = added.saturating_add(1);
        }
    }
    Ok(added)
}

pub(super) fn update_idle_counts(
    ctx: SolveContext<'_>,
    state: &EngineState,
    mask: &BitSet<Col>,
    idle_rounds: &mut IndexVec<LpCol, u8>,
) -> Result<(), Error> {
    let var_count = ctx.lp.var_count();
    let base_tol = ctx.policy.dual_tol();
    for idx in 0..var_count {
        let lp_col = LpCol::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let col = structural_col(lp_col);
        let slot = idle_rounds
            .get_mut(lp_col)
            .ok_or(Error::DimensionMismatch)?;
        if !mask.contains(col) {
            *slot = 0;
            continue;
        }
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            *slot = 0;
            continue;
        }
        let cost = *ctx
            .lp
            .min_costs()
            .get(col)
            .ok_or(Error::DimensionMismatch)?;
        let rc = *state
            .iterate
            .reduced_costs
            .get(col)
            .ok_or(Error::DimensionMismatch)?;
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let slack_tol = PURGE_SLACK_MULT * effective_dual_tol(base_tol, cost);
        let is_idle = match status {
            Status::AtLower => rc.total_cmp(&slack_tol).is_gt(),
            Status::AtUpper => (-rc).total_cmp(&slack_tol).is_gt(),
            Status::Fixed => true,
            Status::Free | Status::SuperBasic | Status::Basic(_) => false,
        };
        if is_idle {
            *slot = slot.saturating_add(1);
        } else {
            *slot = 0;
        }
    }
    Ok(())
}

fn purge_idle_columns(
    ctx: SolveContext<'_>,
    state: &EngineState,
    mask: &mut BitSet<Col>,
    idle_rounds: &mut IndexVec<LpCol, u8>,
    excess: usize,
) -> Result<usize, Error> {
    update_idle_counts(ctx, state, mask, idle_rounds)?;
    let target = (excess / 2).max(1);
    let mut eligible: Vec<(u8, LpCol)> = Vec::new();
    for (lp_col, &age) in idle_rounds.iter() {
        if age >= PURGE_COOLDOWN_ROUNDS {
            let col = structural_col(lp_col);
            let status = state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if mask.contains(col) && status.is_nonbasic() {
                eligible.push((age, lp_col));
            }
        }
    }
    eligible.sort_unstable_by(|&(aa, a), &(ab, b)| match ab.cmp(&aa) {
        Ordering::Equal => a.cmp(&b),
        other @ (Ordering::Less | Ordering::Greater) => other,
    });
    let mut purged = 0_usize;
    for (_, lp_col) in eligible.into_iter().take(target) {
        let col = structural_col(lp_col);
        mask.remove(col);
        *idle_rounds
            .get_mut(lp_col)
            .ok_or(Error::DimensionMismatch)? = 0;
        purged = purged.saturating_add(1);
    }
    Ok(purged)
}
