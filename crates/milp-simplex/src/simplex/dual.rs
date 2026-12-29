//! Thin dual simplex driver (Phase-I box bounds + Phase-II) over shared simplex primitives and
//! [`crate::basis::Basis`].
//!
//! Preserves caller-owned [`EdgeWeightEngine<Position>`] across warm-start calls, honors
//! [`super::ColumnView`], evaluates objective cutoffs when unshifted and dual-feasible, and verifies
//! unperturbed iterates on a fresh factorization before declaring `Optimal` or `PrimalInfeasible`.

use super::dual_bounds::{
    DualPhase, LeavingRow, active_range, build_farkas_hint, build_recession_ray_hint,
    is_real_dual_feasible, place_nonbasics,
};
use super::dual_restore::{
    apply_dual_perturbation, is_pivot_row_consistent, is_primal_consistent, reapply_cost_shifts,
    rebuild_dual_factor, recompute_primals, settle_dual, shift_dual_violations,
};
use super::dual_step::{
    collect_dual_candidates, finish_dual_pivot, prepare_dual_pivot, select_leaving_row,
};
use super::overlay::PerturbOverlay;
use super::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use super::pricing::{price_row_transpose, unscale_min_objective};
use super::schedule::{LoopAction, LoopSchedule, PivotObs, ShiftState};
use super::weights::{EdgeWeightEngine, WeightPivot};
use super::{
    EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, classify_error, handle_empty_rows,
};
use crate::basis::RefactorReason;
use crate::types::{Error, Position, RunControl, Stage, StopKind};

const DUAL_PERTURB_SEED: u64 = 0x6475_616C;
const STALL_GAIN: f64 = 1e-12;

/// Solves `ctx` using two-phase dual simplex (Phase-I recession boxes + Phase-II exact bounds),
/// preserving `weights` across warm calls.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
/// propagates unrecoverable numerical failures.
pub fn solve_dual(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut EdgeWeightEngine<Position>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    let row_count = ctx.lp.row_count_u32();
    let col_count = ctx.lp.bounds().len();
    if row_count == 0 {
        return handle_empty_rows(ctx, state, control);
    }
    ws.ensure_dims(row_count, col_count)?;
    ws.row_queue.clear();
    let mut loop_state = DualLoop {
        schedule: LoopSchedule::dual(),
        overlay: PerturbOverlay::new(DUAL_PERTURB_SEED),
        phase: DualPhase::phase_two(ctx.lp),
    };
    loop_state.run(ctx, state, weights, ws, control)
}

struct DualLoop {
    schedule: LoopSchedule,
    overlay: PerturbOverlay,
    phase: DualPhase,
}

impl DualLoop {
    fn run(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(ctx, state, weights, ws, control) {
            return classify_error(err, control);
        }
        loop {
            if let Some(stop) = control.check_stop() {
                self.restore_clean_on_stop();
                return Ok(PhaseOutcome::Stopped(stop));
            }
            if self
                .schedule
                .is_exhausted(state.basis.partition().col_count())
            {
                self.restore_clean_on_stop();
                return Ok(PhaseOutcome::Breakdown(Stage::Solve));
            }
            match self.step(ctx, state, weights, ws, control) {
                Ok(Some(outcome)) => return Ok(outcome),
                Ok(None) => {}
                Err(Error::LimitReached) => {
                    self.restore_clean_on_stop();
                    return Ok(PhaseOutcome::Stopped(
                        control.stop_reason().unwrap_or(StopKind::IterLimit),
                    ));
                }
                Err(err) => return classify_error(err, control),
            }
        }
    }

    fn start(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if !state.basis.has_factor() {
            let _ = rebuild_dual_factor(ctx, state, weights, ws, control)?;
        }
        let col_u32 = state.basis.partition().col_count_u32();
        if weights.needs_init(state.basis.partition().row_count(), col_u32) {
            weights.reset_dual(ctx.lp, state.basis.partition())?;
        }
        self.settle(ctx, state, ws, control)
    }

    fn step(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let aux_bounds = self.phase.aux_bounds();
        let Some(leaving) = select_leaving_row(
            ctx,
            state,
            weights,
            self.phase,
            self.schedule.pricing_rule(),
            ws,
        )?
        else {
            return self.on_primal_feasible(ctx, state, weights, ws, control);
        };
        if !self.phase.is_phase_one()
            && !self.schedule.is_shifted()
            && self.schedule.pivots_since_recompute() == 0
            && state.basis.eta_count() == 0
            && is_real_dual_feasible(ctx.lp, state, ctx.col_view, ctx.policy.dual_tol())?
        {
            let dual_obj = unscale_min_objective(
                state
                    .iterate
                    .dual_objective(ctx.lp, state.basis.partition()),
                ctx.cost_exp,
                ctx.view.min_obj_offset().get(),
            );
            if control.check_min_cutoff(dual_obj).is_err() {
                return Ok(Some(PhaseOutcome::Stopped(
                    control.stop_reason().unwrap_or(StopKind::Cutoff),
                )));
            }
        }
        control.record_iteration()?;
        ws.unit.clear();
        ws.unit.set(leaving.position, 1.0)?;
        state
            .basis
            .btran_with(&ws.unit, &mut ws.rho, ctx.policy, &mut ws.solve, control)?;
        price_row_transpose(ctx.lp, &ws.rho, &mut ws.work_row, ctx.col_view, control)?;
        collect_dual_candidates(ctx, state, aux_bounds, leaving, ws)?;
        let excess = leaving.excess.abs();
        let Some(entering) =
            ws.ratio
                .select_dual(self.schedule.pricing_rule(), excess, leaving.tol)?
        else {
            return self.on_blocked(
                ctx,
                state,
                weights,
                leaving,
                ws.ratio.dual_margin(excess),
                ws,
                control,
            );
        };
        let Some((primal_step, dual_step, expected)) = prepare_dual_pivot(
            ctx,
            state,
            weights,
            &mut self.overlay,
            &mut self.schedule,
            leaving,
            entering,
            ws,
            control,
        )?
        else {
            return self.recover(ctx, state, weights, ws, control);
        };
        let leaving_range = active_range(ctx.lp, aux_bounds, leaving.col)?;
        let req = PivotRequest {
            leaving: leaving.position,
            entering: entering.col,
            leaving_status: leaving.leaving_status(leaving_range),
            leaving_bound: leaving.bound,
            primal_step,
            dual_step,
            flip_count: ws.ratio.flips().len(),
            expected_pivot: expected,
        };
        match apply_pivot_tx(ctx.lp, state, ws, req, ctx.policy, control)? {
            PivotOutcome::SingularSlot(_pos) => self.recover(ctx, state, weights, ws, control),
            PivotOutcome::Applied { delta, refactor } => {
                let pivot = WeightPivot {
                    leaving: delta.leaving_pos,
                    entering: delta.entering,
                    pivot_alpha: delta.pivot_elem,
                    ref_norm_sq: 0.0,
                };
                self.after_pivot(ctx, state, weights, pivot, dual_step, refactor, ws, control)
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn after_pivot(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        pivot: WeightPivot<Position>,
        dual_step: f64,
        refactor_reason: Option<RefactorReason>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        finish_dual_pivot(ctx, state, weights, self.phase.aux_bounds(), pivot, ws)?;
        let action = self.schedule.on_pivot(PivotObs {
            step_abs: dual_step.abs(),
            min_gain: STALL_GAIN,
            refactor_reason,
        });
        if refactor_reason.is_some() {
            if matches!(action, LoopAction::Abort) {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            self.refresh(ctx, state, weights, ws, control)?;
            return Ok(None);
        }
        match action {
            LoopAction::Continue | LoopAction::SwitchToBland => {}
            LoopAction::Perturb => {
                apply_dual_perturbation(
                    ctx,
                    state,
                    &mut self.overlay,
                    &mut self.schedule,
                    self.phase.cost_norm(ctx.lp),
                )?;
                self.refresh(ctx, state, weights, ws, control)?;
            }
            LoopAction::Refactor(_) => self.refresh(ctx, state, weights, ws, control)?,
            LoopAction::UnperturbAndVerify => self.settle(ctx, state, ws, control)?,
            LoopAction::RepairOrReset => return self.recover(ctx, state, weights, ws, control),
            LoopAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
        }
        Ok(None)
    }

    fn on_primal_feasible(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        match self.schedule.on_optimal_candidate() {
            LoopAction::UnperturbAndVerify => {
                return self.settle(ctx, state, ws, control).map(|()| None);
            }
            LoopAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
            LoopAction::Continue
            | LoopAction::Refactor(_)
            | LoopAction::Perturb
            | LoopAction::SwitchToBland
            | LoopAction::RepairOrReset => {}
        }
        if self.schedule.pivots_since_recompute() > 0 || state.basis.eta_count() > 0 {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            return self
                .refresh(ctx, state, weights, ws, control)
                .map(|()| None);
        }
        let dual_feasible =
            is_real_dual_feasible(ctx.lp, state, ctx.col_view, ctx.policy.dual_tol())?;
        let consistent = is_primal_consistent(ctx, state);
        if self.phase.is_phase_one() {
            if !dual_feasible {
                if !consistent {
                    return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
                }
                let ray_hint = build_recession_ray_hint(ctx.lp, state, ctx.policy.primal_tol());
                return Ok(Some(PhaseOutcome::DualInfeasible { ray_hint }));
            }
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            self.phase = DualPhase::phase_two(ctx.lp);
            let placed = place_nonbasics(ctx.lp, state, None, ctx.col_view, ctx.policy.dual_tol())?;
            if !placed {
                return self.settle(ctx, state, ws, control).map(|()| None);
            }
            return recompute_primals(ctx, state, None, &mut self.schedule, ws, control)
                .map(|()| None);
        }
        if !consistent || !dual_feasible {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            let _ = rebuild_dual_factor(ctx, state, weights, ws, control)?;
            return self.settle(ctx, state, ws, control).map(|()| None);
        }
        Ok(Some(PhaseOutcome::Optimal))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn on_blocked(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        leaving: LeavingRow,
        margin: f64,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if self.schedule.is_shifted()
            || self.schedule.pivots_since_recompute() > 0
            || state.basis.eta_count() > 0
        {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            if self.schedule.is_shifted() {
                let _ = rebuild_dual_factor(ctx, state, weights, ws, control)?;
                return self.settle(ctx, state, ws, control).map(|()| None);
            }
            return self
                .refresh(ctx, state, weights, ws, control)
                .map(|()| None);
        }
        if self.phase.is_phase_one()
            || !margin.is_finite()
            || margin.total_cmp(&leaving.tol).is_le()
        {
            return if self.phase.is_phase_one() {
                Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)))
            } else {
                self.recover(ctx, state, weights, ws, control)
            };
        }
        if !is_real_dual_feasible(ctx.lp, state, ctx.col_view, ctx.policy.dual_tol())?
            || !is_primal_consistent(ctx, state)
            || !is_pivot_row_consistent(ctx, state, leaving, ws)?
        {
            return self.recover(ctx, state, weights, ws, control);
        }
        let hint = build_farkas_hint(&ws.rho, leaving.direction(), ctx.policy.zero_tol());
        Ok(Some(PhaseOutcome::PrimalInfeasible { ray_hint: hint }))
    }

    fn settle(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.phase = settle_dual(
            ctx,
            state,
            &mut self.overlay,
            &mut self.schedule,
            ws,
            control,
        )?;
        Ok(())
    }

    fn refresh(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if !rebuild_dual_factor(ctx, state, weights, ws, control)? {
            return self.settle(ctx, state, ws, control);
        }
        state
            .iterate
            .recompute_duals(ctx.lp, &state.basis, ws, ctx.policy, control)?;
        if self.phase.is_phase_one() && !self.schedule.is_shifted() {
            if is_real_dual_feasible(ctx.lp, state, ctx.col_view, ctx.policy.dual_tol())? {
                self.phase = DualPhase::phase_two(ctx.lp);
            }
            let placed = place_nonbasics(
                ctx.lp,
                state,
                self.phase.aux_bounds(),
                ctx.col_view,
                ctx.policy.dual_tol(),
            )?;
            if !placed {
                return self.settle(ctx, state, ws, control);
            }
            return recompute_primals(
                ctx,
                state,
                self.phase.aux_bounds(),
                &mut self.schedule,
                ws,
                control,
            );
        }
        reapply_cost_shifts(ctx, state, &self.overlay, ws, control)?;
        let placed = place_nonbasics(
            ctx.lp,
            state,
            self.phase.aux_bounds(),
            ctx.col_view,
            ctx.policy.dual_tol(),
        )?;
        if !placed
            && !shift_dual_violations(
                ctx,
                state,
                &mut self.overlay,
                &mut self.schedule,
                self.phase.cost_norm(ctx.lp),
            )?
        {
            return self.settle(ctx, state, ws, control);
        }
        recompute_primals(
            ctx,
            state,
            self.phase.aux_bounds(),
            &mut self.schedule,
            ws,
            control,
        )
    }

    fn recover(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Position>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if matches!(self.schedule.on_singular(), LoopAction::Abort) {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        if self.schedule.pivots_since_recompute() > 0 || state.basis.eta_count() > 0 {
            self.refresh(ctx, state, weights, ws, control)?;
        } else if self.schedule.begin_logical_reset() {
            state
                .basis
                .reset_to_logical(ctx.lp, ctx.policy, &mut ws.lu, control)?;
            weights.reset_dual(ctx.lp, state.basis.partition())?;
            self.settle(ctx, state, ws, control)?;
        } else {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        Ok(None)
    }

    fn restore_clean_on_stop(&mut self) {
        if self.overlay.is_shifted() {
            self.overlay.clear();
            self.schedule.set_shift_state(ShiftState::Unshifted);
        }
    }
}
