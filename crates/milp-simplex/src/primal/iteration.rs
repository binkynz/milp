//! primal::Primal simplex pivot loop, bound-flip/exchange step execution, and Phase I -> II handoff.
//!
//! Coordinates segmented pricing/ratio calls, basis exchange + Forrest-Tomlin LU updates, Zobrist
//! anti-cycling Bland bursts, Phase I termination / Farkas certification, and `DetClock`-metered
//! dual/violation scans across steps.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
//! - Philip E. Gill, Walter Murray, Michael A. Saunders, Margaret H. Wright (1989). A practical anti-cycling procedure for linearly constrained optimization. Mathematical Programming 45(1-3):437-474.

use milp_core::clock;

use super::{acceptance, long_step, phase, pricing, ratio};
use crate::basis::{self, inverse, recovery, verification};
use crate::dual::iteration as dual_iter;
use crate::factor::policy as factor_policy;
use crate::model;
use crate::primal;
use crate::state::{self, domain, partition};
use crate::{policy, scale, session, slot, solve};

enum OptimalAction {
    Continue,
    Return(dual_iter::Exit),
}

use crate::primal::phase_transition::Phase1Finish;

struct ExchangePost<'a> {
    entering: pricing::Entering,
    leaving: ratio::Leaving,
    touched: &'a [slot::Position],
    phase_mode: phase::PhaseMode,
    agreement: policy::Agreement,
    refactor_reason: Option<factor_policy::Reason>,
    allowance: domain::Allowance,
    scope: partition::ColumnScope<'a>,
}

impl primal::Primal {
    pub(super) fn pivots(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        scope: partition::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        let tolerances = basis.tolerances();
        let dual_tol = tolerances.numerical.feasibility.dual;
        let primal_tol = tolerances.numerical.feasibility.primal;
        let vars = state.partition().vars();

        let mut poll_count = 0_u32;
        loop {
            if (poll_count & 63) == 0 && primal::cancelled(env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            poll_count = poll_count.wrapping_add(1);

            self.flush_touched_to_clock(basis, clock);
            if self.run.budget.poll_clock(clock) {
                return Ok(dual_iter::Exit::Budget);
            }
            if !self.core.perturbation.allows_primal_shift(primal_tol)
                && self.stall.unperturbed_stall_pivots >= primal::UNPERTURBED_STALL_LIMIT
            {
                return Ok(dual_iter::Exit::Trouble(solve::Trouble::Dual));
            }

            let allowance = self.verify.strictness.allowance(primal_tol);
            let polish = self.active_polish_mode(primal_tol);
            let pick =
                self.pick_next_entering(state, (env.scaling, dual_tol, polish, scope), clock)?;
            let entering = match pick {
                pricing::PickOutcome::Budget => return Ok(dual_iter::Exit::Budget),
                pricing::PickOutcome::Found(cand) => cand,
                pricing::PickOutcome::Optimal => {
                    match self.handle_optimal_pick(basis, state, env, (allowance, scope), clock)? {
                        OptimalAction::Continue => continue,
                        OptimalAction::Return(exit) => return Ok(exit),
                    }
                }
            };

            if state.partition().status(entering.var)? != entering.side {
                state
                    .placement()
                    .set_side_preserving_value(entering.var, entering.side)?;
            }
            basis.ftran_column(env.scaling, entering.var)?;
            let (outcome, ratio_ops) =
                self.choose_step(basis, state, env, entering, (primal_tol, dual_tol, polish))?;
            clock.record(clock::CounterFamily::Engine, ratio_ops);

            match outcome {
                ratio::StepOutcome::SteeredUnbounded => {
                    if let Some(exit) = self.handle_steered_unbounded(
                        basis,
                        state,
                        env,
                        (entering.var, vars, allowance, scope),
                        clock,
                    )? {
                        return Ok(exit);
                    }
                }
                ratio::StepOutcome::TabuBlocked => {
                    self.core.pricing.mark_tabu_col(entering.var);
                    self.core.pricing.invalidate_shortlist(vars);
                }
                ratio::StepOutcome::RefactorNeeded => {
                    if let Some(exit) = self.verify_and_rebuild_primal(
                        basis,
                        state,
                        env,
                        (factor_policy::Reason::UpdateLimit, scope),
                    )? {
                        return Ok(exit);
                    }
                    self.refresh_phase_duals(basis, state, env, (allowance, scope), clock)?;
                    self.core.pricing.invalidate_shortlist(vars);
                }
                ratio::StepOutcome::FlipEntering { step, class } => {
                    self.execute_flip_step(
                        basis,
                        state,
                        env,
                        (entering, step, class, allowance, scope),
                        clock,
                    )?;
                }
                ratio::StepOutcome::Pivot(leaving) => {
                    if let Some(exit) = self.execute_exchange_step(
                        basis,
                        state,
                        env,
                        (entering, leaving, allowance, scope),
                        clock,
                    )? {
                        return Ok(exit);
                    }
                }
            }
        }
    }

    fn active_polish_mode(&self, primal_tol: f64) -> ratio::PolishMode {
        let bland_active = self.stall.bland_remaining > 0
            || (!self.core.perturbation.allows_primal_shift(primal_tol)
                && self.stall.degen_unperturbed_streak >= primal::UNPERTURBED_BLAND_STREAK);
        if bland_active {
            ratio::PolishMode::BlandStrict
        } else {
            ratio::PolishMode::Standard
        }
    }

    fn pick_next_entering(
        &mut self,
        state: &state::State,
        (scaling, dual_tol, polish, scope): (
            &scale::Scaling,
            f64,
            ratio::PolishMode,
            partition::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<pricing::PickOutcome, session::InvariantError> {
        let effective_dual_tol = if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            (dual_tol * self.stall.phase1_dual_scale).max(1e-13)
        } else {
            dual_tol
        };
        let retry_guard = (self.core.phase.mode() == phase::PhaseMode::PhaseII
            && self.verify.retry.exponent().is_some())
        .then(|| verification::RetryDualGuard::new(state, scaling));
        self.core.pricing.pick_entering(
            pricing::PickEnv {
                state,
                structurals: scaling.structurals(),
                dual_tol: effective_dual_tol,
                polish,
                retry_guard,
            },
            scope,
            clock,
            |clk| self.run.budget.poll_clock(clk),
        )
    }

    fn choose_step(
        &mut self,
        basis: &basis::Basis,
        state: &state::State,
        env: &primal::RunEnv<'_>,
        entering: pricing::Entering,
        (primal_tol, dual_tol, polish): (f64, f64, ratio::PolishMode),
    ) -> Result<(ratio::StepOutcome, u64), session::InvariantError> {
        let expand_delta = if self.core.perturbation.is_active() {
            0.0
        } else {
            self.core.expand.delta()
        };
        let ratio_params = ratio::RatioParams {
            primal_tol,
            dual_tol,
            pivot_tol: basis.inverse().pivot_tolerance(),
            pivot_rel: 1e-9,
            expand_delta,
            polish,
        };
        let entering_info = ratio::EnteringInfo {
            var: entering.var,
            side: entering.side,
            sign: entering.sign,
            reduced: entering.reduced,
        };
        match self.core.phase.mode() {
            phase::PhaseMode::PhaseI => long_step::choose_phase1(
                basis,
                env.model,
                state,
                &self.core.phase,
                entering_info,
                ratio_params,
                &mut self.run.ratio_scratch,
            ),
            phase::PhaseMode::PhaseII => {
                ratio::choose_phase2(basis, env.model, state, entering_info, ratio_params)
            }
        }
    }

    fn handle_optimal_pick(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<OptimalAction, session::InvariantError> {
        let vars = state.partition().vars();
        if self.core.pricing.has_tabu_cols() {
            if basis.inverse().updates() > 0 {
                self.core.pricing.clear_tabu_cols();
                self.run.col_tabu_retried = primal::ColTabuRetry::Idle;
                if let Some(exit) = self.verify_and_rebuild_primal(
                    basis,
                    state,
                    env,
                    (factor_policy::Reason::UpdateLimit, scope),
                )? {
                    return Ok(OptimalAction::Return(exit));
                }
                self.refresh_phase_duals(basis, state, env, (allowance, scope), clock)?;
                self.core.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            if self.run.col_tabu_retried == primal::ColTabuRetry::Idle {
                self.core.pricing.clear_tabu_cols();
                self.run.col_tabu_retried = primal::ColTabuRetry::ClearedOnce;
                self.stall.bland_remaining = primal::BLAND_BURST_LEN;
                self.core.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            self.core.pricing.clear_tabu_cols();
            self.run.col_tabu_retried = primal::ColTabuRetry::Idle;
            if basis.recovery_mut().clear_tabu_once() {
                self.stall.bland_remaining = primal::BLAND_BURST_LEN;
                self.core.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            return Ok(OptimalAction::Return(dual_iter::Exit::Trouble(
                solve::Trouble::PivotInstability,
            )));
        }

        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            return match self.finish_phase1(basis, state, env, (allowance, scope), clock)? {
                Phase1Finish::Continue => Ok(OptimalAction::Continue),
                Phase1Finish::Exit(exit) => Ok(OptimalAction::Return(exit)),
            };
        }

        let dual_scope = if self.verify.retry.exponent().is_some() {
            acceptance::DualCheckScope::RetryUnscaled
        } else {
            acceptance::DualCheckScope::Working
        };
        let ctx = acceptance::VerifyContext {
            model: env.model,
            scaling: env.scaling,
            counters: env.counters,
            budget: &mut self.run.budget,
            allowance,
            scope,
            dual_scope,
            cancel: env.cancel,
        };
        match acceptance::verify_phase2_optimum(
            basis,
            state,
            &mut self.core.phase,
            &mut self.core.pricing,
            &mut self.core.perturbation,
            (ctx, clock),
        )? {
            acceptance::PhaseTwoVerdict::Continue => {
                self.stall.bland_remaining = primal::BLAND_BURST_LEN;
                Ok(OptimalAction::Continue)
            }
            acceptance::PhaseTwoVerdict::Optimal => {
                Ok(OptimalAction::Return(dual_iter::Exit::Optimal))
            }
            acceptance::PhaseTwoVerdict::Trouble(trouble) => {
                Ok(OptimalAction::Return(dual_iter::Exit::Trouble(trouble)))
            }
            acceptance::PhaseTwoVerdict::Cancelled => {
                Ok(OptimalAction::Return(dual_iter::Exit::Cancelled))
            }
        }
    }

    fn handle_steered_unbounded(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (entering_var, vars, allowance, scope): (
            slot::Var,
            u32,
            domain::Allowance,
            partition::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        if basis.inverse().updates() > 0 || self.core.perturbation.is_active() {
            self.core
                .perturbation
                .restore_temporary(basis, env.scaling, state, clock)?;
            basis.distrust();
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::UpdateLimit, scope),
            )? {
                return Ok(Some(exit));
            }
            self.refresh_phase_duals(basis, state, env, (allowance, scope), clock)?;
            self.core.pricing.invalidate_shortlist(vars);
            return Ok(None);
        }
        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            self.core.pricing.mark_tabu_col(entering_var);
            self.core.pricing.invalidate_shortlist(vars);
            return Ok(None);
        }
        Ok(Some(dual_iter::Exit::Trouble(solve::Trouble::Residual)))
    }

    fn execute_flip_step(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (entering, step, class, allowance, scope): (
            pricing::Entering,
            f64,
            ratio::StepClass,
            domain::Allowance,
            partition::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let vars = state.partition().vars();
        let opp_side = opposite_partition_side(entering.side);
        let opp_role = phase::effective_steering(env.model, state.domain(), entering.var)
            .side(opposite_bound_side(entering.side));
        let touched: Vec<slot::Position> = basis.workspace().column().keys_slice().to_vec();
        state
            .placement()
            .flip_primal(entering.var, basis.workspace().column(), opp_side)?;
        if opp_role == model::column::SideRole::Steering && step > primal::SAFE_STEER_STEP_CAP {
            basis.recompute_primals(env.scaling, state)?;
        }
        env.counters.flipped(1);
        env.counters.pivoted();
        self.run.budget.charge(basis::Work::PIVOT);
        self.run.col_tabu_retried = primal::ColTabuRetry::Idle;
        self.core.pricing.clear_tabu_cols();
        self.core.pricing.invalidate_shortlist(vars);

        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            let done_p1 = self.core.phase.update_after_step(
                basis,
                state,
                phase::StepUpdate {
                    model: env.model,
                    scaling: env.scaling,
                    allowance,
                    touched: &touched,
                    exchanged: None,
                },
                scope,
            )?;
            if done_p1 {
                self.handoff_to_phase2(basis, state, (env, scope), clock)?;
            }
        }

        self.advance_step_bookkeeping(
            basis,
            state,
            env,
            class,
            (allowance, pricing::StepBoundary::InPlace, scope),
            clock,
        )
    }

    fn execute_exchange_step(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (entering, leaving, allowance, scope): (
            pricing::Entering,
            ratio::Leaving,
            domain::Allowance,
            partition::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let vars = state.partition().vars();
        basis.btran_unit(leaving.position)?;
        basis.price_indexed_scoped(env.scaling, state, scope)?;

        let priced =
            basis
                .workspace()
                .row()
                .value(entering.var)
                .ok_or(session::InvariantError {
                    at: "primal::pivots",
                })?;
        let agreement = basis.inverse().agreement(priced, leaving.alpha);
        if agreement == policy::Agreement::Reject {
            self.run.pivot_rejects = self.run.pivot_rejects.saturating_add(1);
            env.counters.rejected();
            basis
                .recovery_mut()
                .forbid(recovery::Change::new(leaving.position, entering.var));
            let reject_cap = u32::try_from(policy::LU_THRESHOLDS.len()).unwrap_or(u32::MAX);
            if basis.inverse().updates() == 0
                && basis.mismatched() == inverse::Escalation::Exhausted
                && self.run.pivot_rejects >= reject_cap
            {
                return Ok(Some(dual_iter::Exit::Trouble(
                    solve::Trouble::PivotInstability,
                )));
            }
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::PivotMismatch, scope),
            )? {
                return Ok(Some(exit));
            }
            self.refresh_phase_duals(basis, state, env, (allowance, scope), clock)?;
            self.core.pricing.invalidate_shortlist(vars);
            return Ok(None);
        }

        self.run.pivot_rejects = 0;
        let touched: Vec<slot::Position> = basis.workspace().column().keys_slice().to_vec();
        state.placement().pivot_primal(
            partition::PrimalExchange {
                position: leaving.position,
                entering: entering.var,
                side: leaving.side,
                movement_sign: entering.sign.factor(),
            },
            basis.workspace().column(),
        )?;
        let leave_role = phase::effective_steering(env.model, state.domain(), leaving.var);
        let leaving_steered = match leaving.side {
            partition::Status::Lower => leave_role.lower.is_steering(),
            partition::Status::Upper => leave_role.upper.is_steering(),
            partition::Status::Basic(_) => false,
        };
        if leaving_steered && leaving.step > primal::SAFE_STEER_STEP_CAP {
            basis.recompute_primals(env.scaling, state)?;
        }

        let phase_mode = self.core.phase.mode();
        let theta_d = entering.reduced / leaving.alpha;
        let ws = basis.workspace();
        match phase_mode {
            phase::PhaseMode::PhaseII => {
                state.step_duals_primal(
                    theta_d,
                    ws.rho(),
                    ws.row(),
                    (entering.var, leaving.var),
                )?;
            }
            phase::PhaseMode::PhaseI => {
                let leaving_prev_weight = self.core.phase.weight_at(leaving.position);
                state.step_phase1_duals_primal(
                    theta_d,
                    ws.rho(),
                    ws.row(),
                    (entering.var, leaving.var, leaving_prev_weight),
                )?;
            }
        }

        self.core.pricing.update_after_pivot_scoped(
            basis,
            env.scaling,
            state,
            entering.var,
            (leaving.position, leaving.var, leaving.alpha),
            scope,
        )?;

        let refactor_reason = basis.primal_exchange(leaving.position, entering.var)?;
        let visit = basis
            .recovery_mut()
            .pivoted(leaving.position, entering.var, state.partition());
        self.core.pricing.clear_tabu_cols();
        self.run.col_tabu_retried = primal::ColTabuRetry::Idle;
        env.counters.pivoted();
        self.run.budget.charge(basis::Work::PIVOT);

        let fp = state.partition().fingerprint();
        if fp == self.run.previous_basis_fingerprint || visit == recovery::Visit::Repeated {
            self.stall.bland_remaining = primal::BLAND_BURST_LEN;
        }
        self.run.previous_basis_fingerprint = fp;

        self.post_exchange_update(
            basis,
            state,
            env,
            ExchangePost {
                entering,
                leaving,
                touched: &touched,
                phase_mode,
                agreement,
                refactor_reason,
                allowance,
                scope,
            },
            clock,
        )
    }

    fn post_exchange_update(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        post: ExchangePost<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let vars = state.partition().vars();
        let boundary = if post.agreement == policy::Agreement::Drifting {
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::PivotMismatch, post.scope),
            )? {
                return Ok(Some(exit));
            }
            self.refresh_phase_duals(basis, state, env, (post.allowance, post.scope), clock)?;
            pricing::StepBoundary::Refactored
        } else if let Some(reason) = post.refactor_reason {
            let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                Some(reason),
                env.cancel,
            )?
            else {
                return Ok(Some(dual_iter::Exit::Cancelled));
            };
            self.run.budget.charge(work);
            if let Some(shift) = self.core.perturbation.row_rhs_shift() {
                basis.recompute_primals_shifted(env.scaling, state, shift)?;
            } else {
                basis.recompute_primals(env.scaling, state)?;
                basis.refine_primals(env.scaling, state)?;
            }
            self.refresh_phase_duals(basis, state, env, (post.allowance, post.scope), clock)?;
            pricing::StepBoundary::Refactored
        } else {
            if post.phase_mode == phase::PhaseMode::PhaseI {
                let done_p1 = self.core.phase.update_after_step(
                    basis,
                    state,
                    phase::StepUpdate {
                        model: env.model,
                        scaling: env.scaling,
                        allowance: post.allowance,
                        touched: post.touched,
                        exchanged: Some((
                            post.leaving.position,
                            post.entering.var,
                            post.leaving.var,
                            post.entering.reduced,
                            post.leaving.alpha,
                        )),
                    },
                    post.scope,
                )?;
                if done_p1 {
                    self.handoff_to_phase2(basis, state, (env, post.scope), clock)?;
                }
            }
            pricing::StepBoundary::InPlace
        };

        self.advance_step_bookkeeping(
            basis,
            state,
            env,
            post.leaving.class,
            (post.allowance, boundary, post.scope),
            clock,
        )?;
        Ok(None)
    }

    pub(super) fn advance_step_bookkeeping(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &primal::RunEnv<'_>,
        class: ratio::StepClass,
        (allowance, boundary, scope): (
            domain::Allowance,
            pricing::StepBoundary,
            partition::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.stall.bland_remaining > 0 {
            self.stall.bland_remaining = self.stall.bland_remaining.saturating_sub(1);
        }
        self.core.perturbation.record_step(class);
        self.core.pricing.observe_crossover_step_scoped(
            env.scaling,
            state,
            class,
            boundary,
            scope,
        )?;

        if self.core.perturbation.is_active() {
            self.stall.degen_unperturbed_streak = 0;
            self.stall.unperturbed_stall_pivots = 0;
        } else {
            match class {
                ratio::StepClass::Degenerate => {
                    self.stall.degen_unperturbed_streak =
                        self.stall.degen_unperturbed_streak.saturating_add(1);
                }
                ratio::StepClass::Positive => {
                    self.stall.degen_unperturbed_streak = 0;
                }
            }
            let primal_tol = basis.tolerances().numerical.feasibility.primal;
            if !self.core.perturbation.allows_primal_shift(primal_tol) {
                let progressed = if self.core.phase.mode() == phase::PhaseMode::PhaseII {
                    if let Ok((cur, _)) = state.working_objective() {
                        let eps = 1e-11 * (1.0 + self.stall.unperturbed_best_obj.abs());
                        if !self.stall.unperturbed_best_obj.is_finite()
                            || cur < self.stall.unperturbed_best_obj - eps
                        {
                            self.stall.unperturbed_best_obj = cur;
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    class == ratio::StepClass::Positive
                };
                if progressed {
                    self.stall.unperturbed_stall_pivots = 0;
                } else {
                    self.stall.unperturbed_stall_pivots =
                        self.stall.unperturbed_stall_pivots.saturating_add(1);
                }
            }
        }

        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        if self.core.expand.advance(primal_tol) == ratio::ExpandReset::ResetNeeded
            && !self.core.perturbation.is_active()
            && basis.inverse().status() == inverse::Status::Factored
        {
            basis.recompute_primals(env.scaling, state)?;
            if self.core.phase.mode() == phase::PhaseMode::PhaseI {
                if !self
                    .core
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.handoff_to_phase2(basis, state, (env, scope), clock)?;
                } else {
                    self.core
                        .phase
                        .price_phase1(basis, env.scaling, state, scope)?;
                }
            }
        }

        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        if self.core.phase.mode() == phase::PhaseMode::PhaseII
            && self
                .core
                .perturbation
                .should_activate(phase::PhaseMode::PhaseII, primal_tol)
        {
            self.core
                .perturbation
                .apply_phase2(env.model, env.scaling, state, basis, clock)?;
            self.core
                .pricing
                .invalidate_shortlist(state.partition().vars());
        }
        Ok(())
    }
}

#[inline]
fn opposite_partition_side(side: partition::Status) -> partition::Status {
    match side {
        partition::Status::Lower | partition::Status::Basic(_) => partition::Status::Upper,
        partition::Status::Upper => partition::Status::Lower,
    }
}

#[inline]
fn opposite_bound_side(side: partition::Status) -> crate::bound::Side {
    match side {
        partition::Status::Lower | partition::Status::Basic(_) => crate::bound::Side::Upper,
        partition::Status::Upper => crate::bound::Side::Lower,
    }
}
