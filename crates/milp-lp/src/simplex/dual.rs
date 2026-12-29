//! Thin dual simplex driver (Phase-I box bounds + Phase-II) over [`Basis`](crate::basis::Basis).
//! Preserves [`EdgeWeightEngine<Position, DseSwitch>`] across warm starts, checks objective
//! cutoffs when unshifted and dual-feasible, and resynchronizes nonbasic primals against real
//! bounds on Phase-I exits (including `Stopped` and `Err`).

pub(super) mod pricing;
pub(super) mod row_heap;
pub(super) mod step;

use milp_core::clock::RunControl;

use self::pricing::{DualPhase, LeavingRow};
use self::step::CommittedDualPivot;
use super::perturb::CostPerturb;
use super::pricing::Tolerances;
use super::schedule::{
    DualProgress, LoopSchedule, OptimalAction, PivotAction, PivotObs, SingularAction,
};
use super::weights::{DseSwitch, EdgeWeightEngine, WeightPivot};
use super::{EngineState, PhaseOutcome, SimplexWorkspace, SolveContext};
use crate::basis::{NonbasicStatus, RefactorReason, Status};
use crate::error::{Error, Stage};
use crate::lp::{Col, Position, RayHint};

const DUAL_PERTURB_SEED: u64 = 0x6475_616C;
const STALL_GAIN: f64 = 1e-12;
const MAX_REJECTED_STREAK: u32 = 8;
const PERTURB_ESCALATE_STEP: f64 = 3.0;

impl EngineState {
    /// Solves `ctx` using two-phase dual simplex (Phase-I recession boxes + Phase-II exact bounds),
    /// preserving `weights` across warm calls and reusing `ws` with zero per-solve allocations.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
    /// propagates unrecoverable numerical failures.
    pub(crate) fn solve_dual(
        &mut self,
        ctx: SolveContext<'_>,
        weights: &mut EdgeWeightEngine<Position, DseSwitch>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        let row_count = ctx.lp.row_count_u32();
        let col_count = ctx.lp.bounds().len();
        if row_count == 0 {
            return ctx.handle_empty_rows(self, control);
        }
        ws.ensure_dims(row_count, col_count)?;
        ws.row_heap.clear();
        ws.row_heap.clear_rejected();
        let mut driver = DualDriver {
            ctx,
            state: self,
            weights,
            ws,
            schedule: LoopSchedule::dual(),
            overlay: CostPerturb::new(DUAL_PERTURB_SEED),
            phase: DualPhase::phase_two(ctx.lp),
            progress: DualProgress::default(),
            rejected_streak: 0,
        };
        let outcome = driver.run(control);
        if driver.phase.is_phase_one() {
            let cleanup = driver.normalize_phase_one_exit();
            if outcome.is_ok() {
                cleanup?;
            }
        }
        outcome
    }
}

/// Stack-local dual simplex driver holding at most 3 mutable borrows (`state`, `weights`, `ws`).
struct DualDriver<'a> {
    ctx: SolveContext<'a>,
    state: &'a mut EngineState,
    weights: &'a mut EdgeWeightEngine<Position, DseSwitch>,
    ws: &'a mut SimplexWorkspace,
    schedule: LoopSchedule,
    overlay: CostPerturb,
    phase: DualPhase,
    progress: DualProgress,
    rejected_streak: u32,
}

impl DualDriver<'_> {
    /// Restores real-bound nonbasic statuses and primal resting values so auxiliary Phase-I box
    /// endpoints never leak into `Stopped::primal` or `TableauView`.
    fn normalize_phase_one_exit(&mut self) -> Result<(), Error> {
        DualPhase::normalize_nonbasic_statuses(self.ctx.lp, self.state)?;
        self.state
            .iterate
            .sync_all_nonbasic(self.ctx.lp, self.state.basis.partition())
    }

    fn run(&mut self, control: &mut RunControl<'_>) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(control) {
            return SolveContext::classify_error(err);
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
                Err(err) => return SolveContext::classify_error(err),
            }
        }
    }

    fn start(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        if !self.state.basis.has_factor() {
            let _ = self.rebuild_factor(control)?;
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
        let Some(leaving) = self.select_leaving(control)? else {
            if self.ws.row_heap.has_rejected() {
                self.ws.row_heap.clear_rejected();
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
            && let Some(stop) = self.try_dual_cutoff(control)?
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
        self.ctx
            .lp
            .price_row_transpose(&self.ws.rho, &mut self.ws.work_row, control)?;
        let excess = leaving.violation.get();
        let rule = self.schedule.pricing_rule();
        let Some(sel) = CommittedDualPivot::select_dual_with_retry(
            self.ctx, self.state, aux_bounds, leaving, rule, self.ws,
        )?
        else {
            let margin = self.ws.ratio.dual_margin(excess);
            return self.on_blocked(leaving, margin, control);
        };
        let Some(prep) = self.prepare_pivot(leaving, sel, control)? else {
            return self.on_rejected_row(leaving.position, control);
        };
        let obj_delta = DualProgress::pivot_delta(
            self.state,
            leaving.excess(),
            prep.dual_step,
            &self.ws.work_row,
            self.ws.ratio.flips(),
        );
        let ent_cost = self
            .ctx
            .lp
            .min_cost(sel.entering.col())
            .ok_or(Error::DimensionMismatch)?;
        let ent_tol = Tolerances::dual_at(self.ctx.policy.dual_tol(), ent_cost);
        let rc_above_tol = sel.entering.rc_mag().total_cmp(&ent_tol).is_gt();
        let Some(committed) = self.commit_pivot(aux_bounds, leaving, sel, prep, control)? else {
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
        self.ws.row_heap.reject(pos);
        self.rejected_streak = self.rejected_streak.saturating_add(1);
        if self.rejected_streak < MAX_REJECTED_STREAK && !self.ws.row_heap.is_empty() {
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
        self.finish_pivot(pivot)?;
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
            self.refresh(control)?;
            return Ok(None);
        }
        match action {
            PivotAction::Continue | PivotAction::SwitchToBland => {}
            PivotAction::Perturb => {
                self.apply_perturbation()?;
                self.progress.reset();
                self.refresh(control)?;
            }
            PivotAction::Refactor(_) => self.refresh(control)?,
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
            OptimalAction::UnperturbAndVerify => {
                return self.settle(control).map(|()| None);
            }
            OptimalAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
            OptimalAction::Continue => {}
        }
        if self.schedule.pivots_since_recompute() > 0 || self.state.basis.eta_count() > 0 {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            return self.refresh(control).map(|()| None);
        }
        let dual_feasible =
            DualPhase::is_real_dual_feasible(self.ctx.lp, self.state, self.ctx.policy.dual_tol())?;
        let consistent = CommittedDualPivot::is_primal_consistent(self.ctx, self.state);
        if self.phase.is_phase_one() {
            if !dual_feasible {
                if !consistent {
                    return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
                }
                let ray_hint = DualPhase::build_recession_ray_hint(
                    self.ctx.lp,
                    self.state,
                    self.ctx.policy.primal_tol(),
                )
                .and_then(RayHint::try_new);
                return Ok(Some(PhaseOutcome::DualInfeasible { ray_hint }));
            }
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            self.phase = DualPhase::phase_two(self.ctx.lp);
            let placed = DualPhase::place_nonbasics(
                self.ctx.lp,
                self.state,
                None,
                self.ctx.policy.dual_tol(),
            )?;
            if !placed {
                return self.settle(control).map(|()| None);
            }
            return self.recompute_primals(None, control).map(|()| None);
        }
        if !consistent || !dual_feasible {
            if !self.schedule.begin_clean_up() {
                return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
            }
            let _ = self.rebuild_factor(control)?;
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
                let _ = self.rebuild_factor(control)?;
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
        if !DualPhase::is_real_dual_feasible(self.ctx.lp, self.state, self.ctx.policy.dual_tol())?
            || !CommittedDualPivot::is_primal_consistent(self.ctx, self.state)
            || !CommittedDualPivot::is_pivot_row_consistent(self.ctx, self.state, leaving, self.ws)?
        {
            return self.recover(control);
        }
        let hint = DualPhase::build_farkas_hint(
            &self.ws.rho,
            leaving.direction(),
            self.ctx.policy.zero_tol(),
        );
        Ok(Some(PhaseOutcome::PrimalInfeasible {
            ray_hint: hint.and_then(RayHint::try_new),
        }))
    }

    fn settle(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.settle_state(control)?;
        self.progress.reset();
        self.progress.sync_from_state(self.state);
        Ok(())
    }

    fn refresh(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.rejected_streak = 0;
        let prev_p1 = self.phase.is_phase_one();
        self.refresh_state(control)?;
        if self.phase.is_phase_one() != prev_p1 {
            self.progress.reset();
        }
        self.progress.sync_from_state(self.state);
        Ok(())
    }

    fn recover(&mut self, control: &mut RunControl<'_>) -> Result<Option<PhaseOutcome>, Error> {
        if matches!(self.schedule.on_singular(), SingularAction::Abort) {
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

    fn apply_perturbation(&mut self) -> Result<(), Error> {
        let base_tol = self.ctx.policy.dual_tol();
        let cap = CostPerturb::max_cost_shift_cap(self.phase.cost_norm(self.ctx.lp));
        let col_count = self.state.basis.partition().col_count();
        for (col, &status) in self.state.basis.partition().col_status().iter() {
            let sign = match status {
                Status::Nonbasic(NonbasicStatus::AtLower) => 1.0,
                Status::Nonbasic(NonbasicStatus::AtUpper) => -1.0,
                Status::Nonbasic(
                    NonbasicStatus::Fixed | NonbasicStatus::Free | NonbasicStatus::SuperBasic,
                )
                | Status::Basic(_) => continue,
            };
            let cost = self.ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let mag = self
                .overlay
                .col_magnitude(col, Tolerances::dual_at(base_tol, cost));
            if (self.overlay.cost_shift_checked(col)? + sign * mag)
                .abs()
                .total_cmp(&cap)
                .is_le()
            {
                self.overlay.add_cost_shift(col_count, col, sign * mag)?;
            }
        }
        self.overlay.escalate(PERTURB_ESCALATE_STEP);
        Ok(())
    }

    fn shift_dual_violations(&mut self) -> Result<bool, Error> {
        let base_tol = self.ctx.policy.dual_tol();
        let base_cap = CostPerturb::max_cost_shift_cap(self.phase.cost_norm(self.ctx.lp));
        let col_count = self.state.basis.partition().col_count();
        for idx in 0..col_count {
            let col = Col::new(milp_core::index::TableKind::IndexTable.check_u32(idx)?);
            let status = self
                .state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?;
            if status.is_basic() {
                continue;
            }
            let rc = self.state.iterate.rc_val_checked(col)?;
            let cost = self.ctx.lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            let tol = Tolerances::dual_at(base_tol, cost);
            if status.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
                let cap = milp_core::util::f64_max(base_cap, 1e3 * tol);
                if (self.overlay.cost_shift_checked(col)? - rc)
                    .abs()
                    .total_cmp(&cap)
                    .is_gt()
                {
                    return Ok(false);
                }
                self.overlay.add_cost_shift(col_count, col, -rc)?;
                self.state.iterate.set_rc(col, 0.0)?;
            }
        }
        Ok(true)
    }
}

/// Reapplies active cost shifts onto freshly recomputed duals and reduced costs by solving
/// `B^T delta_y = shift_B`, updating `y += delta_y`, and setting
/// `rc_N += shift_N - delta_y^T [A_N, -I_N]` so `rc_B` remains exactly `0.0`.
pub(crate) fn reapply_cost_shifts(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    overlay: &CostPerturb,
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
        ctx.lp
            .price_row_transpose(&ws.rho, &mut ws.work_row, control)?;
        for &row in ws.rho.touched() {
            let delta = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            state.iterate.add_dual(row, delta)?;
        }
        for &col in ws.work_row.touched() {
            let Some(status) = state.basis.partition().status(col) else {
                continue;
            };
            if status.is_basic() {
                continue;
            }
            let priced = ws.work_row.get(col).ok_or(Error::DimensionMismatch)?;
            state.iterate.add_rc(col, -priced)?;
        }
    }
    for (col, shift) in overlay.iter_cost_shifts() {
        let Some(status) = state.basis.partition().status(col) else {
            continue;
        };
        if status.is_basic() {
            continue;
        }
        state.iterate.add_rc(col, shift)?;
    }
    Ok(())
}
