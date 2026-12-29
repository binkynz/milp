//! Thin primal simplex driver (Phase-I piecewise-linear violation minimization + Phase-II) over
//! shared simplex primitives and [`crate::engine::basis::Basis`].
//!
//! Preserves caller-owned [`EdgeWeightEngine<Col>`] across warm-start calls, and unperturbs and
//! verifies iterates on a fresh factorization before declaring `Optimal`, `PrimalInfeasible`, or
//! `DualInfeasible`.

mod phase;
mod pricing;

use milp_core::index::{BitSet, IndexVec};

pub(super) use self::phase::PrimalPhase;
#[cfg(test)]
pub(super) use self::phase::finish_primal_weights;
#[cfg(not(test))]
use self::phase::{
    PrimalPivotEnv, apply_bound_perturbation, apply_entering_flip, evaluate_phase_and_duals,
    finish_primal_weights, prepare_primal_pivot, rebuild_primal_factor, refresh_phase1_state,
    restore_nonbasic_bounds,
};
#[cfg(test)]
use self::phase::{
    PrimalPivotEnv, apply_bound_perturbation, apply_entering_flip, evaluate_phase_and_duals,
    prepare_primal_pivot, rebuild_primal_factor, refresh_phase1_state, restore_nonbasic_bounds,
};
#[cfg(not(test))]
use self::pricing::{
    EnteringCol, PrimalPricingCtx, PrimalStepChoice, PrimalStepCtx, build_unbounded_ray_hint,
    choose_primal_step, entering_travel, refine_reduced_cost, select_entering,
};
#[cfg(test)]
pub(super) use self::pricing::{
    EnteringCol, PrimalStepChoice, PrimalStepCtx, choose_primal_step, collect_primal_breakpoints,
};
#[cfg(test)]
use self::pricing::{
    PrimalPricingCtx, build_unbounded_ray_hint, entering_travel, refine_reduced_cost,
    select_entering,
};
use super::perturb::PerturbOverlay;
use super::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use super::ratio::PrimalBreakpoint;
use super::schedule::{LoopAction, LoopSchedule, PivotObs};
use super::weights::{EdgeWeightEngine, WeightPivot};
use super::{
    EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, build_dual_ray_hint, classify_error,
    handle_empty_rows,
};
use crate::engine::basis::{PivotFtranIo, RefactorReason};
use crate::engine::types::{Col, Error, Position, RunControl, Stage};

const PRIMAL_PERTURB_SEED: u64 = 0x7072_696D;
const STALL_GAIN: f64 = 1e-12;

/// Solves `ctx` using two-phase primal simplex (Phase-I piecewise-linear infeasibility
/// minimization + Phase-II exact objective), preserving `weights` across warm calls.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
/// propagates unrecoverable numerical failures.
pub(crate) fn solve_primal(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    weights: &mut EdgeWeightEngine<Col>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    let row_u32 = ctx.lp.row_count_u32();
    let row_count = ctx.lp.row_count();
    let col_count = ctx.lp.bounds().len();
    if row_u32 == 0 {
        return handle_empty_rows(ctx, state, control);
    }
    ws.ensure_dims(row_u32, col_count)?;
    let rejected = BitSet::new(state.basis.partition().col_count_u32());
    let mut driver = PrimalDriver {
        ctx,
        state,
        weights,
        ws,
        schedule: LoopSchedule::primal(),
        overlay: PerturbOverlay::new(PRIMAL_PERTURB_SEED),
        phase: PrimalPhase::PhaseTwo,
        phase_costs: IndexVec::try_constant(row_count, 0.0)?,
        rejected,
        price_cursor: 0,
    };
    driver.run(control)
}

/// Stack-local primal simplex driver holding at most 3 mutable borrows (`state`, `weights`, `ws`).
struct PrimalDriver<'a> {
    ctx: SolveContext<'a>,
    state: &'a mut EngineState,
    weights: &'a mut EdgeWeightEngine<Col>,
    ws: &'a mut SimplexWorkspace,
    schedule: LoopSchedule,
    overlay: PerturbOverlay,
    phase: PrimalPhase,
    phase_costs: IndexVec<Position, f64>,
    rejected: BitSet<Col>,
    price_cursor: usize,
}

impl PrimalDriver<'_> {
    fn run(&mut self, control: &mut RunControl<'_>) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(control) {
            return classify_error(err);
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
                Err(err) => return classify_error(err),
            }
        }
    }

    fn start(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.state
            .iterate
            .sync_all_nonbasic(self.ctx.lp, self.state.basis.partition())?;
        if !self.state.basis.has_factor() {
            let _ = rebuild_primal_factor(self.ctx, self.state, self.weights, self.ws, control)?;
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
        let pricing_ctx = PrimalPricingCtx {
            lp: self.ctx.lp,
            rejected: &self.rejected,
            base_dual_tol: self.ctx.policy.dual_tol(),
            phase: self.phase,
            rule: self.schedule.pricing_rule(),
        };
        let Some(cand) = select_entering(
            pricing_ctx,
            self.state,
            self.weights,
            &mut self.price_cursor,
            control,
        )?
        else {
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
        let Some(entering) = refine_reduced_cost(
            self.ctx.lp,
            self.state,
            &self.phase_costs,
            (self.phase.is_phase_one(), self.ctx.policy.dual_tol()),
            cand.col,
            self.ws,
        )?
        else {
            self.ws.solve.invalidate_spike();
            return Ok(None);
        };
        let travel = entering_travel(self.ctx.lp, &self.overlay, self.state, entering)?;
        let step_ctx = PrimalStepCtx {
            lp: self.ctx.lp,
            overlay: &self.overlay,
            phase_costs: &self.phase_costs,
            entering,
            travel,
            rule: self.schedule.pricing_rule(),
            phase: self.phase,
            policy: self.ctx.policy,
        };
        match choose_primal_step(step_ctx, self.state, self.ws)? {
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
        apply_entering_flip(
            self.ctx,
            self.state,
            &self.overlay,
            entering,
            travel,
            self.ws,
        )?;
        self.rejected.clear();
        if self.phase.is_phase_one() {
            self.phase = refresh_phase1_state(
                self.ctx,
                self.state,
                &self.overlay,
                &mut self.phase_costs,
                self.ws,
                control,
            )?;
        }
        self.record_step(travel * entering.rc.abs(), None, control)
    }

    fn execute_pivot(
        &mut self,
        entering: EnteringCol,
        blocking: PrimalBreakpoint,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let env = PrimalPivotEnv {
            overlay: &self.overlay,
            weights: self.weights,
        };
        let Some(prep) = prepare_primal_pivot(
            self.ctx,
            self.state,
            env,
            (entering, blocking),
            self.ws,
            control,
        )?
        else {
            return self.refuse_pivot(entering.col, control);
        };
        let req = PivotRequest {
            leaving: blocking.pos,
            entering: entering.col,
            leaving_status: prep.leaving_status,
            leaving_bound: prep.leaving_bound,
            primal_step: entering.sign * blocking.exact,
            dual_step: entering.rc / prep.expected,
            flip_count: 0,
            expected_pivot: prep.expected,
            pivot_floor: self.ctx.policy.pivot_tol(),
            use_cached_spike: true,
        };
        match apply_pivot_tx(
            self.ctx.lp,
            self.state,
            self.ws,
            req,
            self.ctx.policy,
            control,
        )? {
            PivotOutcome::SingularSlot(_pos) => {
                return self.refuse_pivot(entering.col, control);
            }
            PivotOutcome::Applied { delta, refactor } => {
                self.rejected.clear();
                let pivot = WeightPivot {
                    leaving: blocking.col,
                    entering: delta.entering,
                    pivot_alpha: delta.pivot_elem,
                    ref_norm_sq: prep.ref_norm_sq,
                };
                finish_primal_weights(self.ctx, self.state, self.weights, pivot, self.ws, control)?;
                if self.phase.is_phase_one() {
                    let old_cost = std::mem::replace(
                        self.phase_costs
                            .get_mut(blocking.pos)
                            .ok_or(Error::DimensionMismatch)?,
                        0.0,
                    );
                    if old_cost != 0.0 {
                        *self
                            .state
                            .iterate
                            .reduced_costs
                            .get_mut(blocking.col)
                            .ok_or(Error::DimensionMismatch)? -= old_cost;
                    }
                    self.phase = refresh_phase1_state(
                        self.ctx,
                        self.state,
                        &self.overlay,
                        &mut self.phase_costs,
                        self.ws,
                        control,
                    )?;
                }
                // Basis, iterate, and primal weights are now atomically committed; check limits.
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
            LoopAction::Continue | LoopAction::SwitchToBland => Ok(()),
            LoopAction::Refactor(_) => self.rebuild(control),
            LoopAction::Perturb => {
                apply_bound_perturbation(self.ctx, self.state, &mut self.overlay)?;
                self.rebuild(control)
            }
            LoopAction::UnperturbAndVerify => {
                if !self.schedule.begin_clean_up() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Solve,
                    });
                }
                self.restore_bounds()?;
                self.rebuild(control)
            }
            LoopAction::RepairOrReset => self.recover(control),
            LoopAction::Abort => Err(Error::NumericalFailure {
                stage: Stage::Solve,
            }),
        }
    }

    fn on_dual_optimal(
        &mut self,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if self.rejected.iter().next().is_some() {
            self.rejected.clear();
            return self.rebuild(control).map(|()| None);
        }
        if !self.is_fresh() {
            return self.clean_refresh(control);
        }
        if self.phase.is_phase_one() {
            let hint = build_dual_ray_hint(
                self.ctx.lp,
                self.state.iterate.dual.as_slice(),
                self.ctx.policy.zero_tol(),
            );
            return Ok(Some(PhaseOutcome::PrimalInfeasible {
                ray_hint: hint.map(Into::into),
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
        let hint = build_unbounded_ray_hint(
            self.ctx.lp,
            self.state,
            entering,
            self.ws,
            self.ctx.policy.zero_tol(),
        );
        Ok(Some(PhaseOutcome::DualInfeasible {
            ray_hint: hint.map(Into::into),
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
        let _ = self.rejected.insert(entering);
        if matches!(self.schedule.on_singular(), LoopAction::Abort) {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        self.rebuild(control)?;
        Ok(None)
    }

    fn recover(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        if self.schedule.pivots_since_recompute() > 0 || self.state.basis.eta_count() > 0 {
            self.rebuild(control)
        } else if self.schedule.begin_logical_reset() {
            self.state.basis.reset_to_logical(
                self.ctx.lp,
                self.ctx.policy,
                &mut self.ws.lu,
                control,
            )?;
            self.weights.reset_primal(
                self.ctx.lp,
                &self.state.basis,
                self.ws,
                self.ctx.policy,
                control,
            )?;
            self.evaluate(control)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::Solve,
            })
        }
    }

    fn rebuild(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        let _ = rebuild_primal_factor(self.ctx, self.state, self.weights, self.ws, control)?;
        self.rejected.clear();
        self.evaluate(control)
    }

    fn evaluate(&mut self, control: &mut RunControl<'_>) -> Result<(), Error> {
        self.schedule.reset_recompute();
        self.phase = evaluate_phase_and_duals(
            self.ctx,
            self.state,
            &self.overlay,
            &mut self.phase_costs,
            self.ws,
            control,
        )?;
        Ok(())
    }

    fn restore_bounds(&mut self) -> Result<(), Error> {
        restore_nonbasic_bounds(self.ctx, self.state, &mut self.overlay)
    }

    fn is_fresh(&self) -> bool {
        self.schedule.pivots_since_recompute() == 0
            && !self.overlay.is_shifted()
            && self.state.basis.eta_count() == 0
    }
}
