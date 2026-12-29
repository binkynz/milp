//! Thin primal simplex driver (Phase-I piecewise-linear violation minimization + Phase-II) over
//! shared simplex primitives and [`crate::basis::Basis`].
//!
//! Preserves caller-owned [`EdgeWeightEngine<Col>`] across warm-start calls, honors
//! [`super::ColumnView`], and unperturbs and verifies iterates on a fresh factorization before
//! declaring `Optimal`, `PrimalInfeasible`, or `DualInfeasible`.

use milp_core::index::{BitSet, IndexVec};

use super::overlay::PerturbOverlay;
use super::pivot::{PivotOutcome, PivotRequest, apply_pivot_tx};
use super::primal_phase::{
    PrimalPhase, PrimalPivotEnv, apply_bound_perturbation, apply_entering_flip,
    evaluate_phase_and_duals, finish_primal_weights, prepare_primal_pivot, rebuild_primal_factor,
    refresh_phase1_state, restore_nonbasic_bounds,
};
use super::primal_pricing::{
    EnteringCol, PrimalStepChoice, build_unbounded_ray_hint, choose_primal_step, entering_travel,
    refine_reduced_cost, select_entering,
};
use super::ratio::PrimalBreakpoint;
use super::schedule::{LoopAction, LoopSchedule, PivotObs, ShiftState};
use super::weights::{EdgeWeightEngine, WeightPivot};
use super::{
    EngineState, PhaseOutcome, SimplexWorkspace, SolveContext, build_dual_ray_hint, classify_error,
    handle_empty_rows,
};
use crate::basis::{Basis, RefactorReason};
use crate::types::{Col, Error, Position, RunControl, Stage, StopKind};

const PRIMAL_PERTURB_SEED: u64 = 0x7072_696D;
const STALL_GAIN: f64 = 1e-12;

/// Solves `ctx` using two-phase primal simplex (Phase-I piecewise-linear infeasibility
/// minimization + Phase-II exact objective), preserving `weights` across warm calls.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::InvalidModel`], or
/// propagates unrecoverable numerical failures.
pub fn solve_primal(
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
    let mut loop_state = PrimalLoop {
        schedule: LoopSchedule::primal(),
        overlay: PerturbOverlay::new(PRIMAL_PERTURB_SEED),
        phase: PrimalPhase::PhaseTwo,
        phase_costs: IndexVec::try_constant(row_count, 0.0)?,
        rejected: BitSet::new(state.basis.partition().col_count_u32()),
    };
    loop_state.run(ctx, state, weights, ws, control)
}

struct PrimalLoop {
    schedule: LoopSchedule,
    overlay: PerturbOverlay,
    phase: PrimalPhase,
    phase_costs: IndexVec<Position, f64>,
    rejected: BitSet<Col>,
}

impl PrimalLoop {
    fn run(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        if let Err(err) = self.start(ctx, state, weights, ws, control) {
            return classify_error(err, control);
        }
        loop {
            if let Some(stop) = control.check_stop() {
                self.restore_bounds(ctx, state)?;
                return Ok(PhaseOutcome::Stopped(stop));
            }
            if self
                .schedule
                .is_exhausted(state.basis.partition().col_count())
            {
                self.restore_bounds(ctx, state)?;
                return Ok(PhaseOutcome::Breakdown(Stage::Solve));
            }
            match self.step(ctx, state, weights, ws, control) {
                Ok(Some(outcome)) => return Ok(outcome),
                Ok(None) => {}
                Err(Error::LimitReached) => {
                    self.restore_bounds(ctx, state)?;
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
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        state
            .iterate
            .sync_all_nonbasic(ctx.lp, state.basis.partition())?;
        if !state.basis.has_factor() {
            let _ = rebuild_primal_factor(ctx, state, weights, ws, control)?;
        }
        let col_count = state.basis.partition().col_count();
        let col_u32 = state.basis.partition().col_count_u32();
        if weights.needs_init(col_count, col_u32) {
            weights.reset_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
        }
        self.evaluate(ctx, state, ws, control)
    }

    fn step(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let Some(cand) = select_entering(
            ctx.lp,
            state,
            weights,
            &self.rejected,
            ctx.col_view,
            ctx.policy.dual_tol(),
            self.phase,
            self.schedule.pricing_rule(),
        )?
        else {
            return self.on_dual_optimal(ctx, state, weights, ws, control);
        };
        control.record_iteration()?;
        Basis::extract_col_scaled(ctx.lp, cand.col, &mut ws.work_col)?;
        state.basis.ftran_with(
            &ws.work_col,
            &mut ws.alpha,
            ctx.policy,
            &mut ws.solve,
            control,
        )?;
        let Some(entering) = refine_reduced_cost(
            ctx.lp,
            state,
            &self.phase_costs,
            (self.phase.is_phase_one(), ctx.policy.dual_tol()),
            cand.col,
            ws,
        )?
        else {
            return Ok(None);
        };
        let travel = entering_travel(ctx.lp, &self.overlay, state, entering)?;
        match choose_primal_step(
            ctx.lp,
            &self.overlay,
            state,
            &self.phase_costs,
            entering,
            travel,
            self.schedule.pricing_rule(),
            self.phase,
            ctx.policy,
            ws,
        )? {
            PrimalStepChoice::Pivot(blocking) => {
                self.execute_pivot(ctx, state, weights, entering, blocking, ws, control)
            }
            PrimalStepChoice::Flip => {
                self.flip_entering(ctx, state, weights, entering, travel, ws, control)?;
                Ok(None)
            }
            PrimalStepChoice::Unbounded => {
                self.on_unbounded(ctx, state, weights, entering, ws, control)
            }
            PrimalStepChoice::SmallBlock if self.is_fresh(state) => {
                self.refuse_pivot(ctx, state, weights, entering.col, ws, control)
            }
            PrimalStepChoice::SmallBlock => self.clean_refresh(ctx, state, weights, ws, control),
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn flip_entering(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        entering: EnteringCol,
        travel: f64,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        apply_entering_flip(ctx, state, &self.overlay, entering, travel, ws)?;
        self.rejected.clear();
        if self.phase.is_phase_one() {
            self.phase = refresh_phase1_state(
                ctx,
                state,
                &self.overlay,
                &mut self.phase_costs,
                ws,
                control,
            )?;
        }
        self.record_step(
            ctx,
            state,
            weights,
            travel * entering.rc.abs(),
            None,
            ws,
            control,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn execute_pivot(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        entering: EnteringCol,
        blocking: PrimalBreakpoint,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let env = PrimalPivotEnv {
            overlay: &self.overlay,
            weights,
        };
        let Some(prep) = prepare_primal_pivot(ctx, state, env, (entering, blocking), ws, control)?
        else {
            return self.refuse_pivot(ctx, state, weights, entering.col, ws, control);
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
            pivot_floor: ctx.policy.pivot_tol(),
        };
        match apply_pivot_tx(ctx.lp, state, ws, req, ctx.policy, control)? {
            PivotOutcome::SingularSlot(_pos) => {
                return self.refuse_pivot(ctx, state, weights, entering.col, ws, control);
            }
            PivotOutcome::Applied { delta, refactor } => {
                self.rejected.clear();
                let pivot = WeightPivot {
                    leaving: blocking.col,
                    entering: delta.entering,
                    pivot_alpha: delta.pivot_elem,
                    ref_norm_sq: prep.ref_norm_sq,
                };
                finish_primal_weights(ctx, state, weights, pivot, ws, control)?;
                if self.phase.is_phase_one() {
                    self.phase = refresh_phase1_state(
                        ctx,
                        state,
                        &self.overlay,
                        &mut self.phase_costs,
                        ws,
                        control,
                    )?;
                }
                let gain = blocking.exact * entering.rc.abs();
                self.record_step(ctx, state, weights, gain, refactor, ws, control)?;
            }
        }
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn record_step(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        gain: f64,
        refactor_reason: Option<RefactorReason>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let action = self.schedule.on_pivot(PivotObs {
            step_abs: gain,
            min_gain: STALL_GAIN,
            refactor_reason,
        });
        match action {
            LoopAction::Continue | LoopAction::SwitchToBland => Ok(()),
            LoopAction::Refactor(_) => self.rebuild(ctx, state, weights, ws, control),
            LoopAction::Perturb => {
                apply_bound_perturbation(ctx, state, &mut self.overlay)?;
                self.schedule.set_shift_state(self.overlay.shift_state());
                self.rebuild(ctx, state, weights, ws, control)
            }
            LoopAction::UnperturbAndVerify => {
                if !self.schedule.begin_clean_up() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::Solve,
                    });
                }
                self.restore_bounds(ctx, state)?;
                self.rebuild(ctx, state, weights, ws, control)
            }
            LoopAction::RepairOrReset => self.recover(ctx, state, weights, ws, control),
            LoopAction::Abort => Err(Error::NumericalFailure {
                stage: Stage::Solve,
            }),
        }
    }

    fn on_dual_optimal(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if self.rejected.iter().next().is_some() {
            self.rejected.clear();
            return self
                .rebuild(ctx, state, weights, ws, control)
                .map(|()| None);
        }
        if !self.is_fresh(state) {
            return self.clean_refresh(ctx, state, weights, ws, control);
        }
        if self.phase.is_phase_one() {
            let hint =
                build_dual_ray_hint(ctx.lp, state.iterate.dual.as_slice(), ctx.policy.zero_tol());
            return Ok(Some(PhaseOutcome::PrimalInfeasible { ray_hint: hint }));
        }
        Ok(Some(PhaseOutcome::Optimal))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn on_unbounded(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        entering: EnteringCol,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if !self.is_fresh(state) {
            return self.clean_refresh(ctx, state, weights, ws, control);
        }
        if self.phase.is_phase_one() {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        let hint = build_unbounded_ray_hint(ctx.lp, state, entering, ws, ctx.policy.zero_tol());
        Ok(Some(PhaseOutcome::DualInfeasible { ray_hint: hint }))
    }

    fn clean_refresh(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        if !self.schedule.begin_clean_up() {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        self.restore_bounds(ctx, state)?;
        self.rebuild(ctx, state, weights, ws, control)?;
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint state borrows avoid packing a driver borrow-bag"
    )]
    fn refuse_pivot(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        entering: Col,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<Option<PhaseOutcome>, Error> {
        let _ = self.rejected.insert(entering);
        if matches!(self.schedule.on_singular(), LoopAction::Abort) {
            return Ok(Some(PhaseOutcome::Breakdown(Stage::Solve)));
        }
        self.rebuild(ctx, state, weights, ws, control)?;
        Ok(None)
    }

    fn recover(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        if self.schedule.pivots_since_recompute() > 0 || state.basis.eta_count() > 0 {
            self.rebuild(ctx, state, weights, ws, control)
        } else if self.schedule.begin_logical_reset() {
            state
                .basis
                .reset_to_logical(ctx.lp, ctx.policy, &mut ws.lu, control)?;
            weights.reset_primal(ctx.lp, &state.basis, ws, ctx.policy, control)?;
            self.evaluate(ctx, state, ws, control)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::Solve,
            })
        }
    }

    fn rebuild(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        weights: &mut EdgeWeightEngine<Col>,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let _ = rebuild_primal_factor(ctx, state, weights, ws, control)?;
        self.rejected.clear();
        self.evaluate(ctx, state, ws, control)
    }

    fn evaluate(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
        ws: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        self.schedule.reset_recompute();
        self.phase = evaluate_phase_and_duals(
            ctx,
            state,
            &self.overlay,
            &mut self.phase_costs,
            ws,
            control,
        )?;
        Ok(())
    }

    fn restore_bounds(
        &mut self,
        ctx: SolveContext<'_>,
        state: &mut EngineState,
    ) -> Result<(), Error> {
        self.schedule.set_shift_state(ShiftState::Unshifted);
        restore_nonbasic_bounds(ctx, state, &mut self.overlay)
    }

    fn is_fresh(&self, state: &EngineState) -> bool {
        self.schedule.pivots_since_recompute() == 0
            && !self.overlay.is_shifted()
            && state.basis.eta_count() == 0
    }
}
