//! Barrier-to-simplex crossover converting a [`BarrierPoint`] into a clean vertex
//! [`EngineState`] via batched primal push and dual push, reusing live [`Basis`] and
//! `crate::simplex::pivot::apply_pivot_tx` with zero duplicate pivot or cleanup simplex logic.

mod dual;
mod push;
#[cfg(test)]
mod tests;

use milp_core::util::f64_max;

use self::dual::{dual_push, swap_fixed_logicals};
use self::push::primal_push;
use crate::barrier::BarrierPoint;
use crate::basis::{Basis, Partition, RepairMode, Status};
use crate::lp::ScaledRange;
use crate::simplex::pricing::resting_value;
use crate::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::types::{Col, Error, RunControl, Stage, StopKind};

const BOUND_PUSH_REL: f64 = 1e-5;

/// Maps recoverable crossover errors to terminal [`CrossoverOutcome`] variants.
fn classify_error_stop(err: Error) -> Result<CrossoverOutcome, Error> {
    match err {
        Error::LimitReached(kind) => Ok(CrossoverOutcome::Stopped(kind)),
        Error::SingularBasis | Error::NumericalFailure { .. } => {
            Ok(CrossoverOutcome::Breakdown(Stage::Barrier))
        }
        Error::Invariant(_)
        | Error::Sparse(_)
        | Error::Capacity(_)
        | Error::DimensionMismatch
        | Error::InvalidPolicy(_)
        | Error::InvalidModel(_)
        | Error::InvalidBound(_)
        | Error::ExactOverflow
        | Error::InvalidCertificate(_) => Err(err),
    }
}

/// Suggested cleanup simplex engine after crossover produces a clean vertex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public crossover cleanup selector"
)]
pub enum CrossoverCleanup {
    /// Vertex appears primal-feasible; run primal simplex cleanup.
    Primal,
    /// Run dual simplex cleanup (default for dual-feasible or nearly feasible vertices).
    Dual,
}

/// Outcome returned by [`crossover`] and [`crossover_from_barrier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public crossover outcome enum"
)]
pub enum CrossoverOutcome {
    /// Clean vertex partition ready for simplex cleanup to exact working tolerances.
    Ready(CrossoverCleanup),
    /// Cooperative limit or cancellation interrupted crossover.
    Stopped(StopKind),
    /// Numerical breakdown prevented finishing crossover push phases.
    Breakdown(Stage),
}

/// Builds a fresh [`EngineState`] from `point` and runs batched primal and dual crossover pushes.
///
/// # Errors
///
/// Propagates non-recoverable structural errors (`DimensionMismatch`, `Capacity`, `InvalidModel`).
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public crossover entrypoint"
)]
pub fn crossover_from_barrier(
    ctx: SolveContext<'_>,
    point: &BarrierPoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<(EngineState, CrossoverOutcome), Error> {
    let mut state = EngineState::logical(ctx.view, ctx.policy)?;
    let outcome = crossover(ctx, point, &mut state, ws, control)?;
    Ok((state, outcome))
}

/// Converts interior-point iterate `point` into a vertex basis inside `state` using batched
/// primal push (eliminating superbasic variables) and dual push (reducing nonbasic dual
/// violations), reusing [`Basis`] and transactional basis pivoting.
///
/// # Errors
///
/// Propagates non-recoverable structural errors (`DimensionMismatch`, `Capacity`, `InvalidModel`).
pub fn crossover(
    ctx: SolveContext<'_>,
    point: &BarrierPoint,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CrossoverOutcome, Error> {
    let lp = ctx.lp;
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let total = var_count
        .checked_add(row_count)
        .ok_or(Error::DimensionMismatch)?;
    if point.col_count() != total || point.row_count() != row_count {
        return Err(Error::DimensionMismatch);
    }

    init_partition_and_iterate(ctx, point, state)?;
    if row_count == 0 {
        return Ok(CrossoverOutcome::Ready(CrossoverCleanup::Primal));
    }

    ws.ensure_dims(lp.row_count_u32(), total)?;
    if let Err(err) = state.basis.refactorize_or_repair(
        lp,
        ctx.view,
        ctx.policy,
        RepairMode::EjectToSuperBasic,
        &mut ws.lu,
        control,
    ) {
        return classify_error_stop(err);
    }

    match primal_push(ctx, state, ws, control) {
        Ok(Some(stop)) => return Ok(stop),
        Ok(None) => {}
        Err(err) => return classify_error_stop(err),
    }

    match swap_fixed_logicals(ctx, state, ws, control) {
        Ok(Some(stop)) => return Ok(stop),
        Ok(None) => {}
        Err(err) => return classify_error_stop(err),
    }

    if let Err(err) = refresh_state(ctx, state, ws, RepairMode::EjectToSuperBasic, control) {
        return classify_error_stop(err);
    }

    match dual_push(ctx, state, ws, control) {
        Ok(Some(stop)) => return Ok(stop),
        Ok(None) => {}
        Err(err) => return classify_error_stop(err),
    }

    snap_remaining_superbasics(ctx, state)?;
    if let Err(err) = refresh_state(ctx, state, ws, RepairMode::RestingBound, control) {
        return classify_error_stop(err);
    }
    state.basis.partition().validate()?;
    if state
        .basis
        .partition()
        .col_status()
        .iter()
        .any(|(_, st)| matches!(st, Status::SuperBasic))
    {
        return Ok(CrossoverOutcome::Breakdown(Stage::Solve));
    }

    let cleanup = if is_primal_nearly_feasible(ctx, state) {
        CrossoverCleanup::Primal
    } else {
        CrossoverCleanup::Dual
    };
    Ok(CrossoverOutcome::Ready(cleanup))
}

fn init_partition_and_iterate(
    ctx: SolveContext<'_>,
    point: &BarrierPoint,
    state: &mut EngineState,
) -> Result<(), Error> {
    let lp = ctx.lp;
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let base_tol = f64_max(ctx.policy.primal_tol() * 10.0, BOUND_PUSH_REL);

    let mut statuses = Vec::with_capacity(var_count);
    for idx in 0..var_count {
        let col = Col::new(crate::types::checked_u32(
            idx,
            milp_core::index::TableKind::Columns,
        )?);
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let x = *point.primal().get(col).ok_or(Error::DimensionMismatch)?;
        statuses.push(classify_initial_status(range, x, base_tol));
    }
    let partition = Partition::from_nonbasic(statuses.into_iter(), var_count, row_count)?;
    state.basis = Basis::from_partition(partition, ctx.policy);

    for (col, &src_x) in point.primal().iter() {
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let val = if status.is_basic() || matches!(status, Status::SuperBasic | Status::Free) {
            src_x
        } else {
            resting_value(range, status)?
        };
        *state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = val;
    }
    for (row, &y) in point.dual().iter() {
        *state
            .iterate
            .dual
            .get_mut(row)
            .ok_or(Error::DimensionMismatch)? = y;
    }
    for (col, &rc) in point.reduced_costs().iter() {
        *state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = rc;
    }
    Ok(())
}

fn classify_initial_status(range: ScaledRange, x: f64, base_tol: f64) -> Status {
    if range.is_fixed() {
        return Status::Fixed;
    }
    if range.is_free() {
        return Status::SuperBasic;
    }
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => {
            let dl = f64_max(x - range.lower(), 0.0);
            let du = f64_max(range.upper() - x, 0.0);
            let tol = base_tol * (1.0 + f64_max(range.lower().abs(), range.upper().abs()));
            if dl.total_cmp(&du).is_le() && dl.total_cmp(&tol).is_le() {
                Status::AtLower
            } else if du.total_cmp(&dl).is_lt() && du.total_cmp(&tol).is_le() {
                Status::AtUpper
            } else {
                Status::SuperBasic
            }
        }
        (true, false) => {
            let tol = base_tol * (1.0 + range.lower().abs());
            if f64_max(x - range.lower(), 0.0).total_cmp(&tol).is_le() {
                Status::AtLower
            } else {
                Status::SuperBasic
            }
        }
        (false, true) => {
            let tol = base_tol * (1.0 + range.upper().abs());
            if f64_max(range.upper() - x, 0.0).total_cmp(&tol).is_le() {
                Status::AtUpper
            } else {
                Status::SuperBasic
            }
        }
        (false, false) => Status::SuperBasic,
    }
}

fn snap_remaining_superbasics(ctx: SolveContext<'_>, state: &mut EngineState) -> Result<(), Error> {
    let lp = ctx.lp;
    let updates: Vec<(Col, Status, f64)> = state
        .basis
        .partition()
        .col_status()
        .iter()
        .filter(|(_, st)| matches!(st, Status::SuperBasic))
        .map(|(col, _)| {
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let x = *state
                .iterate
                .primal
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            let status = if range.is_fixed() {
                Status::Fixed
            } else if range.is_free() {
                Status::Free
            } else if range.is_lower_finite() && range.is_upper_finite() {
                if (x - range.lower())
                    .abs()
                    .total_cmp(&(range.upper() - x).abs())
                    .is_le()
                {
                    Status::AtLower
                } else {
                    Status::AtUpper
                }
            } else if range.is_lower_finite() {
                Status::AtLower
            } else {
                Status::AtUpper
            };
            let val = resting_value(range, status)?;
            Ok((col, status, val))
        })
        .collect::<Result<_, Error>>()?;
    for (col, status, val) in updates {
        state.basis.set_nonbasic_status(col, status)?;
        *state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = val;
    }
    Ok(())
}

pub(super) fn refresh_state(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    repair_mode: RepairMode,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    state.basis.refactorize_or_repair(
        ctx.lp,
        ctx.view,
        ctx.policy,
        repair_mode,
        &mut ws.lu,
        control,
    )?;
    for (col, &status) in state.basis.partition().col_status().iter() {
        if status.is_nonbasic() && !matches!(status, Status::SuperBasic) {
            state
                .iterate
                .sync_nonbasic(ctx.lp, state.basis.partition(), col)?;
        }
    }
    state
        .iterate
        .recompute_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    state
        .iterate
        .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
    Ok(())
}

fn is_primal_nearly_feasible(ctx: SolveContext<'_>, state: &EngineState) -> bool {
    let tol = ctx.policy.primal_tol() * 10.0;
    for (col, &range) in ctx.lp.bounds().iter() {
        let Some(&x) = state.iterate.primal.get(col) else {
            return false;
        };
        if !x.is_finite() {
            return false;
        }
        if range.is_lower_finite() && (range.lower() - x).total_cmp(&tol).is_gt() {
            return false;
        }
        if range.is_upper_finite() && (x - range.upper()).total_cmp(&tol).is_gt() {
            return false;
        }
    }
    true
}
