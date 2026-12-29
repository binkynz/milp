//! Barrier-to-simplex crossover converting a [`BarrierPoint`] into a clean vertex
//! [`EngineState`] via batched primal push and dual push, reusing live [`Basis`] and
//! `crate::engine::simplex::pivot::apply_pivot_tx` with zero duplicate pivot or cleanup simplex logic.

mod dual;
mod push;
#[cfg(test)]
mod tests;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::TableKind;
use milp_core::util::{f64_max, usize_to_u64};

use crate::engine::barrier::BarrierPoint;
use crate::engine::basis::{Basis, NonbasicStatus, Partition, RepairMode, Status};
use crate::engine::lp::ScaledRange;
use crate::engine::simplex::pricing::resting_value;
use crate::engine::simplex::{EngineState, SimplexWorkspace, SolveContext};
use crate::engine::types::{Col, Error, RunControl, Stage, StopKind, checked_u32};

const BOUND_PUSH_REL: f64 = 1e-5;
const COMP_NEAR_CAP: f64 = 1e-2;
const COMP_RATIO_TOL: f64 = 1e-2;

/// Maps recoverable crossover errors to terminal [`CrossoverOutcome`] variants.
fn classify_error_stop(err: Error) -> Result<CrossoverOutcome, Error> {
    match err.into_breakdown_or_stop::<()>(Stage::Barrier)? {
        crate::engine::types::EngineOutcome::Stopped(kind) => Ok(CrossoverOutcome::Stopped(kind)),
        crate::engine::types::EngineOutcome::Breakdown(stage) => {
            Ok(CrossoverOutcome::Breakdown(stage))
        }
        crate::engine::types::EngineOutcome::Solved(())
        | crate::engine::types::EngineOutcome::PrimalInfeasible { .. }
        | crate::engine::types::EngineOutcome::DualInfeasible { .. } => {
            Ok(CrossoverOutcome::Breakdown(Stage::Barrier))
        }
    }
}

/// Suggested cleanup simplex engine after crossover produces a clean vertex basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CrossoverCleanup {
    /// Vertex appears primal-feasible; run primal simplex cleanup.
    Primal,
    /// Run dual simplex cleanup (default for dual-feasible or nearly feasible vertices).
    Dual,
}

/// Outcome returned by [`crossover`] and [`crossover_from_barrier`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CrossoverOutcome {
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
pub(crate) fn crossover_from_barrier(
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
struct CrossoverDriver<'a, 'b, 'c> {
    ctx: SolveContext<'a>,
    state: &'b mut EngineState,
    ws: &'b mut SimplexWorkspace,
    control: &'b mut RunControl<'c>,
}

impl CrossoverDriver<'_, '_, '_> {
    fn run(&mut self, point: &BarrierPoint) -> Result<CrossoverOutcome, Error> {
        let lp = self.ctx.lp;
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        if point.col_count() != total || point.row_count() != row_count {
            return Err(Error::DimensionMismatch);
        }

        if let Err(err) = self.init_partition_and_iterate(point) {
            return classify_error_stop(err);
        }
        if row_count == 0 {
            return Ok(CrossoverOutcome::Ready(CrossoverCleanup::Primal));
        }

        self.ws.ensure_dims(lp.row_count_u32(), total)?;
        if let Err(err) = self.state.basis.refactorize_or_repair(
            lp,
            self.ctx.view,
            self.ctx.policy,
            RepairMode::EjectToSuperBasic,
            &mut self.ws.lu,
            self.control,
        ) {
            return classify_error_stop(err);
        }

        match self.primal_push() {
            Ok(Some(stop)) => return Ok(stop),
            Ok(None) => {}
            Err(err) => return classify_error_stop(err),
        }

        match self.swap_fixed_logicals() {
            Ok(Some(stop)) => return Ok(stop),
            Ok(None) => {}
            Err(err) => return classify_error_stop(err),
        }

        if let Err(err) = self.refresh_state(RepairMode::EjectToSuperBasic) {
            return classify_error_stop(err);
        }

        match self.dual_push() {
            Ok(Some(stop)) => return Ok(stop),
            Ok(None) => {}
            Err(err) => return classify_error_stop(err),
        }

        if let Err(err) = self.snap_remaining_superbasics() {
            return classify_error_stop(err);
        }
        if let Err(err) = self.refresh_state(RepairMode::RestingBound) {
            return classify_error_stop(err);
        }
        self.state.basis.partition().validate()?;
        if self
            .state
            .basis
            .partition()
            .col_status()
            .iter()
            .any(|(_, st)| matches!(st, Status::Nonbasic(NonbasicStatus::SuperBasic)))
        {
            return Ok(CrossoverOutcome::Breakdown(Stage::Solve));
        }

        let cleanup = if self.is_primal_nearly_feasible() {
            CrossoverCleanup::Primal
        } else {
            CrossoverCleanup::Dual
        };
        Ok(CrossoverOutcome::Ready(cleanup))
    }

    fn init_partition_and_iterate(&mut self, point: &BarrierPoint) -> Result<(), Error> {
        let lp = self.ctx.lp;
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let base_tol = f64_max(self.ctx.policy.primal_tol() * 10.0, BOUND_PUSH_REL);
        let dual_tol = f64_max(self.ctx.policy.dual_tol(), 1e-9);
        let scan_ops = usize_to_u64(var_count.saturating_add(row_count)).div_ceil(16);
        self.control
            .charge_ops_or_stop(CounterFamily::Scan, Ops::new(scan_ops.max(1)))?;

        let mut statuses = Vec::with_capacity(var_count);
        for idx in 0..var_count {
            let col = Col::new(checked_u32(idx, TableKind::Columns)?);
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let x = *point.primal().get(col).ok_or(Error::DimensionMismatch)?;
            let rc = *point
                .reduced_costs()
                .get(col)
                .ok_or(Error::DimensionMismatch)?;
            let c = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            statuses.push(classify_initial_status(range, x, rc, c, base_tol, dual_tol));
        }
        let partition = Partition::from_nonbasic(statuses.into_iter(), var_count, row_count)?;
        self.state.basis = Basis::from_partition(partition, self.ctx.policy);

        for (col, &src_x) in point.primal().iter() {
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let val = if status.is_basic()
                || matches!(
                    status,
                    Status::Nonbasic(NonbasicStatus::SuperBasic | NonbasicStatus::Free)
                ) {
                src_x
            } else {
                resting_value(range, status)?
            };
            *self
                .state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = val;
        }
        for (row, &y) in point.dual().iter() {
            *self
                .state
                .iterate
                .dual
                .get_mut(row)
                .ok_or(Error::DimensionMismatch)? = y;
        }
        for (col, &rc) in point.reduced_costs().iter() {
            *self
                .state
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = rc;
        }
        Ok(())
    }

    fn snap_remaining_superbasics(&mut self) -> Result<(), Error> {
        let lp = self.ctx.lp;
        let scan_ops = usize_to_u64(self.state.basis.partition().col_status().len()).div_ceil(16);
        self.control
            .charge_ops_or_stop(CounterFamily::Scan, Ops::new(scan_ops.max(1)))?;
        let updates: Vec<(Col, NonbasicStatus, f64)> = self
            .state
            .basis
            .partition()
            .col_status()
            .iter()
            .filter(|(_, st)| matches!(st, Status::Nonbasic(NonbasicStatus::SuperBasic)))
            .map(|(col, _)| {
                let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let x = *self
                    .state
                    .iterate
                    .primal
                    .get(col)
                    .ok_or(Error::DimensionMismatch)?;
                let status = if range.is_fixed() {
                    NonbasicStatus::Fixed
                } else if range.is_free() {
                    NonbasicStatus::Free
                } else if range.is_lower_finite() && range.is_upper_finite() {
                    if (x - range.lower())
                        .abs()
                        .total_cmp(&(range.upper() - x).abs())
                        .is_le()
                    {
                        NonbasicStatus::AtLower
                    } else {
                        NonbasicStatus::AtUpper
                    }
                } else if range.is_lower_finite() {
                    NonbasicStatus::AtLower
                } else {
                    NonbasicStatus::AtUpper
                };
                let val = resting_value(range, Status::Nonbasic(status))?;
                Ok((col, status, val))
            })
            .collect::<Result<_, Error>>()?;
        for (col, status, val) in updates {
            self.state.basis.set_nonbasic_status(col, status)?;
            *self
                .state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    fn refresh_state(&mut self, repair_mode: RepairMode) -> Result<(), Error> {
        self.state.basis.refactorize_or_repair(
            self.ctx.lp,
            self.ctx.view,
            self.ctx.policy,
            repair_mode,
            &mut self.ws.lu,
            self.control,
        )?;
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            if status.is_nonbasic()
                && !matches!(status, Status::Nonbasic(NonbasicStatus::SuperBasic))
            {
                self.state
                    .iterate
                    .sync_nonbasic(self.ctx.lp, self.state.basis.partition(), col)?;
            }
        }
        self.state.iterate.recompute_primal(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            self.control,
        )?;
        self.state.iterate.recompute_duals(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            self.control,
        )?;
        Ok(())
    }

    fn is_primal_nearly_feasible(&mut self) -> bool {
        let scan_ops = usize_to_u64(self.ctx.lp.bounds().len()).div_ceil(16);
        let _ = self
            .control
            .charge_ops(CounterFamily::Scan, Ops::new(scan_ops.max(1)));
        let tol = self.ctx.policy.primal_tol() * 10.0;
        for (col, &range) in self.ctx.lp.bounds().iter() {
            let Some(&x) = self.state.iterate.primal.get(col) else {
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
}

pub(crate) fn crossover(
    ctx: SolveContext<'_>,
    point: &BarrierPoint,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CrossoverOutcome, Error> {
    CrossoverDriver {
        ctx,
        state,
        ws,
        control,
    }
    .run(point)
}

/// Dimensionless scale-invariant complementarity variable-fixing pre-pass:
/// snaps a variable to an active bound when primal distance is within `base_tol` or when
/// `d = dist / (1 + |x|)` and `r = |rc| / (1 + |c|)` satisfy `d <= COMP_NEAR_CAP` and
/// `d / (d + r) <= COMP_RATIO_TOL` with dual-consistent sign.
fn classify_initial_status(
    range: ScaledRange,
    x: f64,
    rc: f64,
    c: f64,
    base_tol: f64,
    dual_tol: f64,
) -> NonbasicStatus {
    if range.is_fixed() {
        return NonbasicStatus::Fixed;
    }
    if range.is_free() {
        return NonbasicStatus::SuperBasic;
    }
    let x_scale = 1.0 + x.abs();
    let r = rc.abs() / (1.0 + c.abs());
    let snap_lower = |lo: f64| {
        let dist = f64_max(x - lo, 0.0);
        let tol = base_tol * (1.0 + lo.abs());
        let d = dist / x_scale;
        let comp_hit = rc.total_cmp(&dual_tol).is_gt()
            && d.total_cmp(&COMP_NEAR_CAP).is_le()
            && (d / (d + r)).total_cmp(&COMP_RATIO_TOL).is_le();
        (dist.total_cmp(&tol).is_le() || comp_hit, dist)
    };
    let snap_upper = |hi: f64| {
        let dist = f64_max(hi - x, 0.0);
        let tol = base_tol * (1.0 + hi.abs());
        let d = dist / x_scale;
        let comp_hit = rc.total_cmp(&(-dual_tol)).is_lt()
            && d.total_cmp(&COMP_NEAR_CAP).is_le()
            && (d / (d + r)).total_cmp(&COMP_RATIO_TOL).is_le();
        (dist.total_cmp(&tol).is_le() || comp_hit, dist)
    };
    match (range.is_lower_finite(), range.is_upper_finite()) {
        (true, true) => {
            let (sl, dl) = snap_lower(range.lower());
            let (su, du) = snap_upper(range.upper());
            match (sl, su) {
                (true, true) if dl.total_cmp(&du).is_le() => NonbasicStatus::AtLower,
                (true | false, true) => NonbasicStatus::AtUpper,
                (true, false) => NonbasicStatus::AtLower,
                (false, false) => NonbasicStatus::SuperBasic,
            }
        }
        (true, false) if snap_lower(range.lower()).0 => NonbasicStatus::AtLower,
        (false, true) if snap_upper(range.upper()).0 => NonbasicStatus::AtUpper,
        (true | false, false) | (false, true) => NonbasicStatus::SuperBasic,
    }
}
