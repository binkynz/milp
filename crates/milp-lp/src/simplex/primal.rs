//! Primal simplex driver (Phase-I piecewise-linear violation minimization + Phase-II) over
//! shared simplex primitives and [`crate::basis::Basis`].
//!
//! Preserves caller-owned [`EdgeWeightEngine<Col>`] across warm-start calls, reuses workspace
//! `rejected` and `phase_costs` buffers with zero per-solve allocations, and unperturbs and
//! verifies iterates on a fresh factorization before declaring any terminal outcome.

pub(super) mod pricing;

use milp_core::clock::RunControl;
use milp_core::domain::BoundSide;
use milp_core::units::PositiveFiniteF64;

pub(super) use self::pricing::PrimalPhase;
use self::pricing::{EnteringCol, PrimalStepChoice};
use super::perturb::BoundPerturb;
use super::pricing::Tolerances;
use super::ratio::PrimalBreakpoint;
use super::schedule::{LoopSchedule, OptimalAction, PivotAction, PivotObs, SingularAction};
use super::weights::{EdgeWeightEngine, WeightOutcome, WeightPivot, WeightState};
use super::{
    BfrtFlips, EngineState, LeavingTarget, PhaseOutcome, PivotOutcome, PivotRequest,
    SimplexWorkspace, SolveContext, ViolationSign, apply_pivot_tx,
};
use crate::basis::{NonbasicStatus, PivotFtranIo, RefactorReason, RepairMode, SpikeSource};
use crate::error::{Error, Stage};
use crate::lp::{Col, RayHint};

const PRIMAL_PERTURB_SEED: u64 = 0x7072_696D;
const STALL_GAIN: f64 = 1e-12;
const RANK1_FLIP_THRESHOLD: usize = 8;

/// Verified pivot data returned by [`PrimalDriver::prepare_pivot`].
#[derive(Clone, Copy, Debug)]
struct PreparedPrimalPivot {
    expected: f64,
    ref_norm_sq: f64,
    leaving_target: LeavingTarget,
}

impl EngineState {
    /// Solves `ctx` using two-phase primal simplex (Phase-I piecewise-linear infeasibility
    /// minimization + Phase-II exact objective), preserving `weights` across warm calls.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
    /// propagates unrecoverable numerical failures.
    pub(crate) fn solve_primal(
        &mut self,
        ctx: SolveContext<'_>,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        let row_u32 = ctx.lp.row_count_u32();
        let row_count = ctx.lp.row_count();
        let col_count = ctx.lp.bounds().len();
        if row_u32 == 0 {
            return ctx.handle_empty_rows(self, control);
        }
        ws.ensure_dims(row_u32, col_count)?;
        ws.rejected.clear();
        if let Some(slice) = ws.phase_costs.as_mut_slice().get_mut(..row_count) {
            slice.fill(ViolationSign::Zero);
        }
        let mut driver = PrimalDriver {
            ctx,
            state: self,
            weights,
            ws,
            schedule: LoopSchedule::primal(),
            overlay: BoundPerturb::new(PRIMAL_PERTURB_SEED),
            phase: PrimalPhase::PhaseTwo,
            price_cursor: 0,
        };
        driver.run(control)
    }
}

/// Stack-local primal simplex driver holding at most 3 mutable borrows (`state`, `weights`, `ws`).
struct PrimalDriver<'a> {
    ctx: SolveContext<'a>,
    state: &'a mut EngineState,
    weights: &'a mut EdgeWeightEngine<Col>,
    ws: &'a mut SimplexWorkspace,
    schedule: LoopSchedule,
    overlay: BoundPerturb,
    phase: PrimalPhase,
    price_cursor: usize,
}

impl PrimalDriver<'_> {
    fn run(&mut self, control: &mut RunControl<'_>) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(control) {
            return SolveContext::classify_error(err);
        }
        loop {
            if let Some(stop) = control.check_stop() {
                self.restore_bounds()?;
                return Ok(PhaseOutcome::Stopped(stop));
            }
            if self
                .schedule
                .is_exhausted(self.state.basis.partition().col_count())
            {
                self.restore_bounds()?;
                return Ok(PhaseOutcome::Breakdown(Stage::Solve));
            }
            match self.step(control) {
                Ok(Some(outcome)) => return Ok(outcome),
                Ok(None) => {}
                Err(Error::LimitReached(kind)) => {
                    self.restore_bounds()?;
                    return Ok(PhaseOutcome::Stopped(kind));
                }
                Err(err) => return SolveContext::classify_error(err),
            }
        }
    }

    fn start(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.state
            .iterate
            .sync_all_nonbasic(self.ctx.lp, self.state.basis.partition())?;
        if !self.state.basis.has_factor() {
            let _ = self.rebuild_factor(control)?;
        }
        let col_count = self.state.basis.partition().col_count();
        let col_u32 = self.state.basis.partition().col_count_u32();
        if self.weights.needs_init(col_count, col_u32) {
            self.weights.reset_primal(
                self.ctx.lp,
                &self.state.basis,
                self.ws,
                self.ctx.policy,
                control,
            )?;
        }
        self.evaluate(control)
    }

    fn step(&mut self, control: &mut RunControl<'_>) -> Result<Option<PhaseOutcome>, Error> {
        let Some(cand) = self.select_entering(control)? else {
            return self.on_dual_optimal(control);
        };
        control.record_iteration()?;
        self.state.basis.ftran_for_pivot(
            self.ctx.lp,
            cand.col,
            self.ctx.policy,
            PivotFtranIo {
                out: &mut self.ws.alpha,
                scratch: &mut self.ws.solve,
            },
            control,
        )?;
        let Some(entering) = self.refine_reduced_cost(cand.col)? else {
            self.ws.solve.invalidate_spike();
            return Ok(None);
        };
        let travel = self.entering_travel(entering)?;
        match self.choose_step(entering, travel)? {
            PrimalStepChoice::Pivot(blocking) => self.execute_pivot(entering, blocking, control),
            PrimalStepChoice::Flip => {
                self.ws.solve.invalidate_spike();
                self.flip_entering(entering, travel, control)?;
                Ok(None)
            }
            PrimalStepChoice::Unbounded => {
                self.ws.solve.invalidate_spike();
                self.on_unbounded(entering, control)
            }
            PrimalStepChoice::SmallBlock if self.is_fresh() => {
                self.ws.solve.invalidate_spike();
                self.refuse_pivot(entering.col, control)
            }
            PrimalStepChoice::SmallBlock => {
                self.ws.solve.invalidate_spike();
                self.clean_refresh(control)
            }
        }
    }

    fn flip_entering(
        &mut self,
        entering: EnteringCol,
        travel: f64,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let side = entering.target_side();
        let primal_step = entering.sign.as_f64() * travel;
        for &pos in self.ws.alpha.touched() {
            let delta = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let bcol = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            self.state.iterate.add_primal(bcol, -primal_step * delta)?;
        }
        let rest = self
            .overlay
            .effective_endpoint(self.ctx.lp, entering.col, side)?;
        self.state.iterate.set_primal(entering.col, rest)?;
        let next_status = match side {
            BoundSide::Lower => NonbasicStatus::AtLower,
            BoundSide::Upper => NonbasicStatus::AtUpper,
        };
        self.state
            .basis
            .set_nonbasic_status(entering.col, next_status)?;
        self.ws.rejected.clear();
        if self.phase.is_phase_one() {
            self.refresh_phase1_state(control)?;
        }
        self.record_step(travel * entering.rc.abs(), None, control)
    }

    fn execute_pivot(
        &mut self,
        entering: EnteringCol,
        blocking: PrimalBreakpoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let Some(prep) = self.prepare_pivot(entering, blocking, control)? else {
            return self.refuse_pivot(entering.col, control);
        };
        let pivot_floor = PositiveFiniteF64::new(self.ctx.policy.pivot_tol()).map_err(|_| {
            Error::NumericalFailure {
                stage: Stage::Solve,
            }
        })?;
        let req = PivotRequest {
            leaving: blocking.pos,
            entering: entering.col,
            leaving_target: prep.leaving_target,
            primal_step: entering.sign.as_f64() * blocking.exact,
            dual_step: entering.rc / prep.expected,
            flips: BfrtFlips::NONE,
            expected_pivot: prep.expected,
            pivot_floor,
            spike: SpikeSource::CachedIfMatching,
        };
        match apply_pivot_tx(
            self.ctx.lp,
            self.state,
            self.ws,
            req,
            self.ctx.policy,
            control,
        )? {
            PivotOutcome::SingularSlot => return self.refuse_pivot(entering.col, control),
            PivotOutcome::Applied { delta, refactor } => {
                self.ws.rejected.clear();
                let pivot = WeightPivot {
                    leaving: blocking.col,
                    entering: delta.entering,
                    pivot_alpha: delta.pivot_elem,
                    ref_norm_sq: prep.ref_norm_sq,
                };
                self.finish_weights(pivot, control)?;
                if self.phase.is_phase_one() {
                    let old_cost = std::mem::replace(
                        self.ws
                            .phase_costs
                            .get_mut(blocking.pos)
                            .ok_or(Error::DimensionMismatch)?,
                        ViolationSign::Zero,
                    );
                    if old_cost != ViolationSign::Zero {
                        self.state
                            .iterate
                            .add_rc(blocking.col, -old_cost.as_f64())?;
                    }
                    self.refresh_phase1_state(control)?;
                }
                if let Some(stop) = control.check_stop() {
                    self.restore_bounds()?;
                    return Ok(Some(PhaseOutcome::Stopped(stop)));
                }
                let gain = blocking.exact * entering.rc.abs();
                self.record_step(gain, refactor, control)?;
            }
        }
        Ok(None)
    }

    fn record_step(
        &mut self,
        gain: f64,
        refactor_reason: Option<RefactorReason>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let action = self.schedule.on_pivot(PivotObs {
            step_abs: gain,
            min_gain: STALL_GAIN,
            refactor_reason,
        });
        match action {
            PivotAction::Continue | PivotAction::SwitchToBland => Ok(()),
            PivotAction::Refactor(_) => self.rebuild(control),
            PivotAction::Perturb => {
                self.apply_bound_perturbation()?;
                self.rebuild(control)
            }
        }
    }

    fn on_dual_optimal(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        match self
            .schedule
            .on_optimal_candidate(self.overlay.is_shifted())
        {
            OptimalAction::UnperturbAndVerify => {
                self.restore_bounds()?;
                return self.rebuild(control).map(|()| None);
            }
            OptimalAction::Abort => return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve))),
            OptimalAction::Continue => {}
        }
        if self.ws.rejected.iter().next().is_some() {
            self.ws.rejected.clear();
            return self.rebuild(control).map(|()| None);
        }
        if !self.is_fresh() {
            return self.clean_refresh(control);
        }
        if self.phase.is_phase_one() {
            let hint = SolveContext::build_dual_ray_hint(
                self.ctx.lp,
                self.state.iterate.dual().as_slice(),
                self.ctx.policy.zero_tol(),
            );
            return Ok(Some(PhaseOutcome::PrimalInfeasible {
                ray_hint: hint.and_then(RayHint::try_new),
            }));
        }
        Ok(Some(PhaseOutcome::Solved(())))
    }

    fn on_unbounded(
        &mut self,
        entering: EnteringCol,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if !self.is_fresh() {
            return self.clean_refresh(control);
        }
        if self.phase.is_phase_one() {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        let hint = self.build_unbounded_ray_hint(entering);
        Ok(Some(PhaseOutcome::DualInfeasible {
            ray_hint: hint.and_then(RayHint::try_new),
        }))
    }

    fn clean_refresh(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if !self.schedule.begin_clean_up() {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        self.restore_bounds()?;
        self.rebuild(control)?;
        Ok(None)
    }

    fn refuse_pivot(
        &mut self,
        entering: Col,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let _ = self.ws.rejected.insert(entering);
        if matches!(self.schedule.on_singular(), SingularAction::Abort) {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        self.rebuild(control)?;
        Ok(None)
    }

    fn rebuild(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        let _ = self.rebuild_factor(control)?;
        self.ws.rejected.clear();
        self.evaluate(control)
    }

    fn evaluate(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.schedule.reset_recompute();
        self.state.iterate.recompute_primal(
            self.ctx.lp,
            &self.state.basis,
            self.ws,
            self.ctx.policy,
            control,
        )?;
        let (infeasible_count, _) = self.update_violation_costs()?;
        self.phase = if infeasible_count == 0 {
            self.state.iterate.recompute_duals(
                self.ctx.lp,
                &self.state.basis,
                self.ws,
                self.ctx.policy,
                control,
            )?;
            PrimalPhase::PhaseTwo
        } else {
            self.load_all_phase_costs()?;
            self.recompute_phase1_duals(control)?;
            PrimalPhase::PhaseOne
        };
        Ok(())
    }

    fn refresh_phase1_state(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        let (infeasible_count, changed_count) = self.update_violation_costs()?;
        self.phase = if infeasible_count == 0 {
            self.state.iterate.recompute_duals(
                self.ctx.lp,
                &self.state.basis,
                self.ws,
                self.ctx.policy,
                control,
            )?;
            PrimalPhase::PhaseTwo
        } else if changed_count == 0 {
            PrimalPhase::PhaseOne
        } else if changed_count <= RANK1_FLIP_THRESHOLD {
            self.state.basis.btran_with(
                &self.ws.unit,
                &mut self.ws.rho,
                self.ctx.policy,
                &mut self.ws.solve,
                control,
            )?;
            self.ctx
                .lp
                .price_row_transpose(&self.ws.rho, &mut self.ws.work_row, control)?;
            self.state
                .iterate
                .apply_dual_step(&self.ws.rho, &self.ws.work_row, 1.0)?;
            PrimalPhase::PhaseOne
        } else {
            self.load_all_phase_costs()?;
            self.recompute_phase1_duals(control)?;
            PrimalPhase::PhaseOne
        };
        Ok(())
    }

    fn load_all_phase_costs(&mut self) -> Result<(), Error> {
        let row_count = self.state.basis.partition().row_count();
        self.ws.unit.clear();
        for (pos, &cost) in self.ws.phase_costs.iter().take(row_count) {
            if cost != ViolationSign::Zero {
                self.ws.unit.set(pos, cost.as_f64())?;
            }
        }
        Ok(())
    }

    fn update_violation_costs(&mut self) -> Result<(usize, usize), Error> {
        let tol = self.ctx.policy.primal_tol();
        let row_count = self.state.basis.partition().row_count();
        let mut infeasible_count = 0_usize;
        let mut changed_count = 0_usize;
        self.ws.unit.clear();
        for (pos, cost) in self.ws.phase_costs.iter_mut().take(row_count) {
            let bcol = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = self.state.iterate.primal_val_checked(bcol)?;
            let next = self.overlay.violation_sign(self.ctx.lp, bcol, x, tol)?;
            if next != *cost {
                let delta = next.delta_from(*cost);
                *cost = next;
                changed_count = changed_count.saturating_add(1);
                self.ws.unit.set(pos, delta)?;
            }
            if next != ViolationSign::Zero {
                infeasible_count = infeasible_count.saturating_add(1);
            }
        }
        Ok((infeasible_count, changed_count))
    }

    fn recompute_phase1_duals(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.state.iterate.zero_dual_and_rc();
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            control,
        )?;
        self.ctx
            .lp
            .price_row_transpose(&self.ws.rho, &mut self.ws.work_row, control)?;
        self.state
            .iterate
            .apply_dual_step(&self.ws.rho, &self.ws.work_row, 1.0)
    }

    fn rebuild_factor(&mut self, control: &mut RunControl<'_>) -> Result<bool, Error> {
        let report = self.state.basis.refactorize_or_repair(
            self.ctx.lp,
            self.ctx.view,
            self.ctx.policy,
            RepairMode::RestingBound,
            &mut self.ws.lu,
            control,
        )?;
        let intact = report.is_intact();
        if !intact {
            self.weights
                .repair_primal(self.state.basis.partition(), &report.repaired_slots)?;
        }
        Ok(intact)
    }

    fn prepare_pivot(
        &mut self,
        entering: EnteringCol,
        blocking: PrimalBreakpoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PreparedPrimalPivot>, Error> {
        let pivot_alpha = self
            .ws
            .alpha
            .get(blocking.pos)
            .ok_or(Error::DimensionMismatch)?;
        self.ws.unit.clear();
        self.ws.unit.set(blocking.pos, 1.0)?;
        self.state.basis.btran_with(
            &self.ws.unit,
            &mut self.ws.rho,
            self.ctx.policy,
            &mut self.ws.solve,
            control,
        )?;
        self.ctx
            .lp
            .price_row_transpose(&self.ws.rho, &mut self.ws.work_row, control)?;
        let expected = self
            .ws
            .work_row
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        if !Tolerances::pivots_agree(pivot_alpha, expected) {
            self.ws.solve.invalidate_spike();
            return Ok(None);
        }
        let mut ref_norm_sq = 1.0_f64;
        for &pos in self.ws.alpha.touched() {
            let v = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            ref_norm_sq += v * v;
        }
        if matches!(self.weights.state(), WeightState::SteepestEdge { .. }) {
            self.ws.unit.clear();
            for &pos in self.ws.alpha.touched() {
                let v = self.ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
                if v != 0.0 {
                    self.ws.unit.set(pos, v)?;
                }
            }
            if let Err(err) = self
                .state
                .basis
                .btran_with(
                    &self.ws.unit,
                    &mut self.ws.flip_rhs,
                    self.ctx.policy,
                    &mut self.ws.solve,
                    control,
                )
                .and_then(|()| {
                    self.ctx.lp.price_row_transpose(
                        &self.ws.flip_rhs,
                        &mut self.ws.edge_dots,
                        control,
                    )
                })
            {
                self.ws.solve.invalidate_spike();
                return Err(err);
            }
        }
        let leaving_bound =
            self.overlay
                .effective_endpoint(self.ctx.lp, blocking.col, blocking.side)?;
        let range = self.overlay.effective_bounds(self.ctx.lp, blocking.col)?;
        let leaving_target =
            LeavingTarget::from_side(range.is_fixed(), blocking.side, leaving_bound)?;
        Ok(Some(PreparedPrimalPivot {
            expected,
            ref_norm_sq,
            leaving_target,
        }))
    }

    fn finish_weights(
        &mut self,
        pivot: WeightPivot<Col>,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let w_out = self
            .weights
            .update_primal(pivot, &self.ws.work_row, &self.ws.edge_dots)?;
        self.weights.note_devex_entering(pivot.entering);
        if matches!(w_out, WeightOutcome::ResetRequired) {
            if control.is_stopped() {
                self.weights.invalidate();
                return Ok(());
            }
            self.weights.reset_primal(
                self.ctx.lp,
                &self.state.basis,
                self.ws,
                self.ctx.policy,
                control,
            )?;
        }
        Ok(())
    }

    fn is_fresh(&self) -> bool {
        self.schedule.pivots_since_recompute() == 0
            && !self.overlay.is_shifted()
            && self.state.basis.eta_count() == 0
    }
}
