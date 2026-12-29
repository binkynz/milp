//! Thin dual simplex driver (Phase-I box bounds + Phase-II) over [`Basis`](crate::engine::basis::Basis).
//! Preserves [`EdgeWeightEngine<Position>`] across warm starts, checks objective cutoffs when
//! unshifted and dual-feasible, and verifies iterates on a fresh factor before certifying.

mod bounds;
mod restore;
mod step;

#[cfg(test)]
pub(super) use self::bounds::{
    BoxBounds, DualPhase, LeavingRow, inspect_leaving_row, normalize_nonbasic_statuses,
};
#[cfg(not(test))]
use self::bounds::{
    DualPhase, LeavingRow, build_farkas_hint, build_recession_ray_hint, is_real_dual_feasible,
    normalize_nonbasic_statuses, place_nonbasics, try_dual_cutoff,
};
#[cfg(test)]
use self::bounds::{
    build_farkas_hint, build_recession_ray_hint, is_real_dual_feasible, place_nonbasics,
    try_dual_cutoff,
};
#[cfg(not(test))]
use self::restore::{
    DualEngineMut, DualLoopMut, SelectLeavingEnv, apply_dual_perturbation, rebuild_dual_factor,
    recompute_primals, refresh_dual_state, select_leaving_row, settle_dual,
};
#[cfg(test)]
use self::restore::{
    DualEngineMut, DualLoopMut, apply_dual_perturbation, rebuild_dual_factor, recompute_primals,
    refresh_dual_state, settle_dual,
};
#[cfg(test)]
pub(super) use self::restore::{
    SelectLeavingEnv, enqueue_all_infeasible, reapply_cost_shifts, select_leaving_row,
};
#[cfg(not(test))]
use self::step::{
    DualCommitReq, DualPrepReq, FinishPivotIo, commit_dual_pivot, finish_dual_pivot,
    is_pivot_row_consistent, is_primal_consistent, prepare_dual_pivot, select_dual_with_retry,
};
#[cfg(test)]
pub(super) use self::step::{
    DualCommitReq, DualPrepReq, collect_dual_candidates_with_floor, commit_dual_pivot,
    prepare_dual_pivot, select_dual_with_retry,
};
#[cfg(test)]
use self::step::{FinishPivotIo, finish_dual_pivot, is_pivot_row_consistent, is_primal_consistent};
use super::perturb::PerturbOverlay;
use super::pricing::{effective_dual_tol, price_row_transpose};
use super::row_heap::InfeasibleRowHeap;
use super::schedule::{DualProgress, LoopAction, LoopSchedule, PivotObs};
use super::weights::{EdgeWeightEngine, WeightPivot};
use super::{
    EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, classify_error, handle_empty_rows,
};
use crate::engine::basis::RefactorReason;
use crate::engine::types::{Error, Position, RunControl, Stage};

const DUAL_PERTURB_SEED: u64 = 0x6475_616C;
const STALL_GAIN: f64 = 1e-12;
const MAX_REJECTED_STREAK: u32 = 8;

/// Solves `ctx` using two-phase dual simplex (Phase-I recession boxes + Phase-II exact bounds),
/// preserving `weights` across warm calls.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
/// propagates unrecoverable numerical failures.
pub(crate) fn solve_dual(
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
    let mut row_heap = InfeasibleRowHeap::new();
    row_heap.ensure_dim(row_count)?;
    let mut driver = DualDriver {
        ctx,
        state,
        weights,
        ws,
        schedule: LoopSchedule::dual(),
        overlay: PerturbOverlay::new(DUAL_PERTURB_SEED),
        phase: DualPhase::phase_two(ctx.lp),
        row_heap,
        progress: DualProgress::default(),
        rejected_streak: 0,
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
    row_heap: InfeasibleRowHeap,
    progress: DualProgress,
    rejected_streak: u32,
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
        let iter_start = control.tallies().work.get();
        let aux_bounds = self.phase.aux_bounds();
        let Some(leaving) = select_leaving_row(
            SelectLeavingEnv {
                ctx: self.ctx,
                state: self.state,
                weights: self.weights,
                phase: self.phase,
                rule: self.schedule.pricing_rule(),
            },
            &mut self.row_heap,
            control,
        )?
        else {
            if self.row_heap.has_rejected() {
                self.row_heap.clear_rejected();
                self.rejected_streak = 0;
                self.refresh(control)?;
                return Ok(None);
            }
            return self.on_primal_feasible(control);
        };
        if !self.phase.is_phase_one()
            && !self.overlay.is_shifted()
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
        let btran_before = control.tallies().work.get();
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            control,
        )?;
        let btran_work = control.tallies().work.get().saturating_sub(btran_before);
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
            is_shifted: self.overlay.is_shifted(),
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
            return self.on_rejected_row(leaving.position, control);
        };
        let obj_delta = DualProgress::pivot_delta(
            self.state,
            leaving.excess,
            prep.dual_step,
            &self.ws.work_row,
            self.ws.ratio.flips(),
        );
        let ent_cost = self
            .ctx
            .lp
            .min_cost(sel.entering.col)
            .ok_or(Error::DimensionMismatch)?;
        let ent_tol = effective_dual_tol(self.ctx.policy.dual_tol(), ent_cost);
        let rc_above_tol = sel.entering.rc_mag.total_cmp(&ent_tol).is_gt();
        let commit_req = DualCommitReq {
            aux_bounds,
            leaving,
            sel,
            prep,
        };
        let Some(committed) = commit_dual_pivot(
            self.ctx,
            self.state,
            &mut self.overlay,
            commit_req,
            self.ws,
            control,
        )?
        else {
            return self.on_rejected_row(leaving.position, control);
        };
        self.rejected_streak = 0;
        let iter_work = control.tallies().work.get().saturating_sub(iter_start);
        self.weights
            .record_dse_work(prep.tau_work, btran_work, iter_work);
        let step_abs = self
            .progress
            .record_pivot(obj_delta, rc_above_tol, STALL_GAIN);
        self.after_pivot(committed.pivot, step_abs, committed.refactor, control)
    }

    fn on_rejected_row(
        &mut self,
        pos: Position,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        self.row_heap.reject(pos);
        self.rejected_streak = self.rejected_streak.saturating_add(1);
        if self.rejected_streak < MAX_REJECTED_STREAK && !self.row_heap.is_empty() {
            return Ok(None);
        }
        self.rejected_streak = 0;
        self.recover(control)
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
            self.phase.aux_bounds(),
            pivot,
            FinishPivotIo {
                weights: self.weights,
                row_heap: &mut self.row_heap,
                ws: self.ws,
            },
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
        if self.schedule.is_stalling() {
            self.ws.ratio.bump_entry_penalty(pivot.entering);
        }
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
                self.progress.reset();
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
        match self
            .schedule
            .on_optimal_candidate(self.overlay.is_shifted())
        {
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
            let mut eng = DualEngineMut {
                state: self.state,
                weights: self.weights,
                ws: self.ws,
            };
            return recompute_primals(
                self.ctx,
                None,
                &mut eng,
                &mut self.schedule,
                &mut self.row_heap,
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
        Ok(Some(PhaseOutcome::Solved(())))
    }

    fn on_blocked(
        &mut self,
        leaving: LeavingRow,
        margin: f64,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if self.overlay.is_shifted()
            || self.schedule.pivots_since_recompute() > 0
            || self.state.basis.eta_count() > 0
        {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            if self.overlay.is_shifted() {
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
        let mut eng = DualEngineMut {
            state: self.state,
            weights: self.weights,
            ws: self.ws,
        };
        let mut loop_mut = DualLoopMut {
            overlay: &mut self.overlay,
            schedule: &mut self.schedule,
            row_heap: &mut self.row_heap,
        };
        self.phase = settle_dual(self.ctx, &mut eng, &mut loop_mut, control)?;
        self.progress.reset();
        self.progress.sync_from_state(self.state);
        Ok(())
    }

    fn refresh(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.rejected_streak = 0;
        let prev_p1 = self.phase.is_phase_one();
        let mut eng = DualEngineMut {
            state: self.state,
            weights: self.weights,
            ws: self.ws,
        };
        let mut loop_mut = DualLoopMut {
            overlay: &mut self.overlay,
            schedule: &mut self.schedule,
            row_heap: &mut self.row_heap,
        };
        refresh_dual_state(self.ctx, &mut self.phase, &mut eng, &mut loop_mut, control)?;
        if self.phase.is_phase_one() != prev_p1 {
            self.progress.reset();
        }
        self.progress.sync_from_state(self.state);
        Ok(())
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
        }
    }
}
