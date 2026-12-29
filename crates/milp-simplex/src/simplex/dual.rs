//! Thin dual simplex driver (Phase-I box bounds + Phase-II) over shared simplex primitives and
//! [`crate::basis::Basis`].
//!
//! Preserves caller-owned [`EdgeWeightEngine<Position>`] across warm-start calls, evaluates
//! objective cutoffs when unshifted and dual-feasible, and verifies unperturbed iterates on a
//! fresh factorization before declaring `Optimal` or `PrimalInfeasible`.

pub(super) mod bounds;
pub(super) mod restore;
pub(super) mod step;

use self::bounds::{
    DualPhase, LeavingRow, build_farkas_hint, build_recession_ray_hint, is_real_dual_feasible,
    normalize_nonbasic_statuses, place_nonbasics, try_dual_cutoff,
};
use self::restore::{
    apply_dual_perturbation, is_pivot_row_consistent, is_primal_consistent, reapply_cost_shifts,
    rebuild_dual_factor, recompute_primals, settle_dual, shift_dual_violations,
};
use self::step::{
    DualCommitReq, DualCtrlState, DualPrepReq, commit_dual_pivot, finish_dual_pivot,
    prepare_dual_pivot, select_dual_with_retry, select_leaving_row,
};
use super::overlay::PerturbOverlay;
use super::pricing::price_row_transpose;
use super::schedule::{LoopAction, LoopSchedule, PivotObs, ShiftState};
use super::weights::{EdgeWeightEngine, WeightPivot};
use super::{
    EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, classify_error, handle_empty_rows,
};
use crate::basis::RefactorReason;
use crate::types::{Error, Position, RunControl, Stage};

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
    let mut driver = DualDriver {
        ctx,
        state,
        weights,
        ws,
        schedule: LoopSchedule::dual(),
        overlay: PerturbOverlay::new(DUAL_PERTURB_SEED),
        phase: DualPhase::phase_two(ctx.lp),
    };
    let outcome = driver.run(control);
    if outcome.is_ok() && driver.phase.is_phase_one() {
        normalize_nonbasic_statuses(ctx.lp, driver.state)?;
    }
    outcome
}

/// Stack-local dual simplex driver holding at most 3 mutable borrows (`state`, `weights`, `ws`).
struct DualDriver<'a> {
    ctx: SolveContext<'a>,
    state: &'a mut EngineState,
    weights: &'a mut EdgeWeightEngine<Position>,
    ws: &'a mut SimplexWorkspace,
    schedule: LoopSchedule,
    overlay: PerturbOverlay,
    phase: DualPhase,
}

impl DualDriver<'_> {
    fn run(&mut self, control: &mut RunControl<'_>) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(control) {
            return classify_error(err);
        }
        loop {
            if let Some(stop) = control.check_stop() {
                self.restore_clean_on_stop();
                return Ok(PhaseOutcome::Stopped(stop));
            }
            if self
                .schedule
                .is_exhausted(self.state.basis.partition().col_count())
            {
                self.restore_clean_on_stop();
                return Ok(PhaseOutcome::Breakdown(Stage::Solve));
            }
            match self.step(control) {
                Ok(Some(outcome)) => return Ok(outcome),
                Ok(None) => {}
                Err(Error::LimitReached(kind)) => {
                    self.restore_clean_on_stop();
                    return Ok(PhaseOutcome::Stopped(kind));
                }
                Err(err) => return classify_error(err),
            }
        }
    }

    fn start(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        if !self.state.basis.has_factor() {
            let _ = rebuild_dual_factor(self.ctx, self.state, self.weights, self.ws, control)?;
        }
        let col_u32 = self.state.basis.partition().col_count_u32();
        if self
            .weights
            .needs_init(self.state.basis.partition().row_count(), col_u32)
        {
            self.weights
                .reset_dual(self.ctx.lp, self.state.basis.partition())?;
        }
        self.settle(control)
    }

    fn step(&mut self, control: &mut RunControl<'_>) -> Result<Option<PhaseOutcome>, Error> {
        let aux_bounds = self.phase.aux_bounds();
        let Some(leaving) = select_leaving_row(
            self.ctx,
            self.state,
            self.weights,
            self.phase,
            self.schedule.pricing_rule(),
            self.ws,
        )?
        else {
            return self.on_primal_feasible(control);
        };
        if !self.phase.is_phase_one()
            && !self.schedule.is_shifted()
            && self.schedule.pivots_since_recompute() == 0
            && self.state.basis.eta_count() == 0
            && let Some(stop) =
                try_dual_cutoff(self.ctx, self.state, self.ctx.policy.dual_tol(), control)?
        {
            return Ok(Some(PhaseOutcome::Stopped(stop)));
        }
        control.record_iteration()?;
        self.ws.unit.clear();
        self.ws.unit.set(leaving.position, 1.0)?;
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            control,
        )?;
        price_row_transpose(self.ctx.lp, &self.ws.rho, &mut self.ws.work_row, control)?;
        let excess = leaving.excess.abs();
        let rule = self.schedule.pricing_rule();
        let Some(sel) =
            select_dual_with_retry(self.ctx, self.state, aux_bounds, leaving, rule, self.ws)?
        else {
            let margin = self.ws.ratio.dual_margin(excess);
            return self.on_blocked(leaving, margin, control);
        };
        let prep_req = DualPrepReq {
            is_shifted: self.schedule.is_shifted(),
            leaving,
            selection: sel,
        };
        let Some(prep) = prepare_dual_pivot(
            self.ctx,
            self.state,
            self.weights,
            prep_req,
            self.ws,
            control,
        )?
        else {
            return self.recover(control);
        };
        let commit_req = DualCommitReq {
            aux_bounds,
            leaving,
            sel,
            prep,
        };
        let Some(committed) = commit_dual_pivot(
            self.ctx,
            self.state,
            DualCtrlState {
                overlay: &mut self.overlay,
                schedule: &mut self.schedule,
            },
            commit_req,
            self.ws,
            control,
        )?
        else {
            return self.recover(control);
        };
        self.after_pivot(committed.pivot, prep.dual_step, committed.refactor, control)
    }

    fn after_pivot(
        &mut self,
        pivot: WeightPivot<Position>,
        dual_step: f64,
        refactor_reason: Option<RefactorReason>,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        finish_dual_pivot(
            self.ctx,
            self.state,
            self.weights,
            self.phase.aux_bounds(),
            pivot,
            self.ws,
        )?;
        // Basis, iterate, and dual weights are now atomically committed; check cooperative limits.
        if let Some(stop) = control.check_stop() {
            self.restore_clean_on_stop();
            return Ok(Some(PhaseOutcome::Stopped(stop)));
        }
        let action = self.schedule.on_pivot(PivotObs {
            step_abs: dual_step.abs(),
            min_gain: STALL_GAIN,
            refactor_reason,
        });
        if refactor_reason.is_some() {
            if matches!(action, LoopAction::Abort) {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            self.refresh(control)?;
            return Ok(None);
        }
        match action {
            LoopAction::Continue | LoopAction::SwitchToBland => {}
            LoopAction::Perturb => {
                apply_dual_perturbation(
                    self.ctx,
                    self.state,
                    &mut self.overlay,
                    &mut self.schedule,
                    self.phase.cost_norm(self.ctx.lp),
                )?;
                self.refresh(control)?;
            }
            LoopAction::Refactor(_) => self.refresh(control)?,
            LoopAction::UnperturbAndVerify => self.settle(control)?,
            LoopAction::RepairOrReset => return self.recover(control),
            LoopAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
        }
        Ok(None)
    }

    fn on_primal_feasible(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        match self.schedule.on_optimal_candidate() {
            LoopAction::UnperturbAndVerify => {
                return self.settle(control).map(|()| None);
            }
            LoopAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
            LoopAction::Continue
            | LoopAction::Refactor(_)
            | LoopAction::Perturb
            | LoopAction::SwitchToBland
            | LoopAction::RepairOrReset => {}
        }
        if self.schedule.pivots_since_recompute() > 0 || self.state.basis.eta_count() > 0 {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            return self.refresh(control).map(|()| None);
        }
        let dual_feasible =
            is_real_dual_feasible(self.ctx.lp, self.state, self.ctx.policy.dual_tol())?;
        let consistent = is_primal_consistent(self.ctx, self.state);
        if self.phase.is_phase_one() {
            if !dual_feasible {
                if !consistent {
                    return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
                }
                let ray_hint =
                    build_recession_ray_hint(self.ctx.lp, self.state, self.ctx.policy.primal_tol())
                        .map(Into::into);
                return Ok(Some(PhaseOutcome::DualInfeasible { ray_hint }));
            }
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            self.phase = DualPhase::phase_two(self.ctx.lp);
            let placed =
                place_nonbasics(self.ctx.lp, self.state, None, self.ctx.policy.dual_tol())?;
            if !placed {
                return self.settle(control).map(|()| None);
            }
            return recompute_primals(
                self.ctx,
                self.state,
                None,
                &mut self.schedule,
                self.ws,
                control,
            )
            .map(|()| None);
        }
        if !consistent || !dual_feasible {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            let _ = rebuild_dual_factor(self.ctx, self.state, self.weights, self.ws, control)?;
            return self.settle(control).map(|()| None);
        }
        Ok(Some(PhaseOutcome::Optimal))
    }

    fn on_blocked(
        &mut self,
        leaving: LeavingRow,
        margin: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if self.schedule.is_shifted()
            || self.schedule.pivots_since_recompute() > 0
            || self.state.basis.eta_count() > 0
        {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            if self.schedule.is_shifted() {
                let _ = rebuild_dual_factor(self.ctx, self.state, self.weights, self.ws, control)?;
                return self.settle(control).map(|()| None);
            }
            return self.refresh(control).map(|()| None);
        }
        if self.phase.is_phase_one()
            || !margin.is_finite()
            || margin.total_cmp(&leaving.tol).is_le()
        {
            return if self.phase.is_phase_one() {
                Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)))
            } else {
                self.recover(control)
            };
        }
        if !is_real_dual_feasible(self.ctx.lp, self.state, self.ctx.policy.dual_tol())?
            || !is_primal_consistent(self.ctx, self.state)
            || !is_pivot_row_consistent(self.ctx, self.state, leaving, self.ws)?
        {
            return self.recover(control);
        }
        let hint = build_farkas_hint(
            &self.ws.rho,
            leaving.direction(),
            self.ctx.policy.zero_tol(),
        );
        Ok(Some(PhaseOutcome::PrimalInfeasible {
            ray_hint: hint.map(Into::into),
        }))
    }

    fn settle(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.phase = settle_dual(
            self.ctx,
            self.state,
            &mut self.overlay,
            &mut self.schedule,
            self.ws,
            control,
        )?;
        Ok(())
    }

    fn refresh(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        if !rebuild_dual_factor(self.ctx, self.state, self.weights, self.ws, control)? {
            return self.settle(control);
        }
        self.state.iterate.recompute_duals(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            control,
        )?;
        if self.phase.is_phase_one() && !self.schedule.is_shifted() {
            if is_real_dual_feasible(self.ctx.lp, self.state, self.ctx.policy.dual_tol())? {
                self.phase = DualPhase::phase_two(self.ctx.lp);
            }
            let placed = place_nonbasics(
                self.ctx.lp,
                self.state,
                self.phase.aux_bounds(),
                self.ctx.policy.dual_tol(),
            )?;
            if !placed {
                return self.settle(control);
            }
            return recompute_primals(
                self.ctx,
                self.state,
                self.phase.aux_bounds(),
                &mut self.schedule,
                self.ws,
                control,
            );
        }
        reapply_cost_shifts(self.ctx, self.state, &self.overlay, self.ws, control)?;
        let placed = place_nonbasics(
            self.ctx.lp,
            self.state,
            self.phase.aux_bounds(),
            self.ctx.policy.dual_tol(),
        )?;
        if !placed
            && !shift_dual_violations(
                self.ctx,
                self.state,
                &mut self.overlay,
                &mut self.schedule,
                self.phase.cost_norm(self.ctx.lp),
            )?
        {
            return self.settle(control);
        }
        recompute_primals(
            self.ctx,
            self.state,
            self.phase.aux_bounds(),
            &mut self.schedule,
            self.ws,
            control,
        )
    }

    fn recover(&mut self, control: &mut RunControl<'_>) -> Result<Option<PhaseOutcome>, Error> {
        if matches!(self.schedule.on_singular(), LoopAction::Abort) {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        if self.schedule.pivots_since_recompute() > 0 || self.state.basis.eta_count() > 0 {
            self.refresh(control)?;
        } else if self.schedule.begin_logical_reset() {
            self.state.basis.reset_to_logical(
                self.ctx.lp,
                self.ctx.policy,
                &mut self.ws.lu,
                control,
            )?;
            self.weights
                .reset_dual(self.ctx.lp, self.state.basis.partition())?;
            self.settle(control)?;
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
