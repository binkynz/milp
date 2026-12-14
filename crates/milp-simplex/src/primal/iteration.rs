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
use crate::index::Key as _;
use crate::model;
use crate::primal;
use crate::state::{self, domain, partition};
use crate::{policy, scale, session, slot, solve};

enum OptimalAction {
    Continue,
    Return(dual_iter::Exit),
}

enum Phase1Finish {
    Continue,
    Exit(dual_iter::Exit),
}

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
            if self.budget.poll_clock(clock) {
                return Ok(dual_iter::Exit::Budget);
            }
            if !self.perturbation.allows_primal_shift(primal_tol)
                && self.unperturbed_stall_pivots >= primal::UNPERTURBED_STALL_LIMIT
            {
                return Ok(dual_iter::Exit::Trouble(solve::Trouble::Dual));
            }

            let allowance = self.strictness.allowance(primal_tol);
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
                    self.pricing.mark_tabu_col(entering.var);
                    self.pricing.invalidate_shortlist(vars);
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
                    self.pricing.invalidate_shortlist(vars);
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
        let bland_active = self.bland_remaining > 0
            || (!self.perturbation.allows_primal_shift(primal_tol)
                && self.degen_unperturbed_streak >= primal::UNPERTURBED_BLAND_STREAK);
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
        let effective_dual_tol = if self.phase.mode() == phase::PhaseMode::PhaseI {
            (dual_tol * self.phase1_dual_scale).max(1e-13)
        } else {
            dual_tol
        };
        let retry_guard = (self.phase.mode() == phase::PhaseMode::PhaseII
            && self.retry.exponent().is_some())
        .then(|| verification::RetryDualGuard::new(state, scaling));
        self.pricing.pick_entering(
            pricing::PickEnv {
                state,
                structurals: scaling.structurals(),
                dual_tol: effective_dual_tol,
                polish,
                retry_guard,
            },
            scope,
            clock,
            |clk| self.budget.poll_clock(clk),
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
        let expand_delta = if self.perturbation.is_active() {
            0.0
        } else {
            self.expand.delta()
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
        match self.phase.mode() {
            phase::PhaseMode::PhaseI => long_step::choose_phase1(
                basis,
                env.model,
                state,
                &self.phase,
                entering_info,
                ratio_params,
                &mut self.ratio_scratch,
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
        if self.pricing.has_tabu_cols() {
            if basis.inverse().updates() > 0 {
                self.pricing.clear_tabu_cols();
                self.col_tabu_retried = primal::ColTabuRetry::Idle;
                if let Some(exit) = self.verify_and_rebuild_primal(
                    basis,
                    state,
                    env,
                    (factor_policy::Reason::UpdateLimit, scope),
                )? {
                    return Ok(OptimalAction::Return(exit));
                }
                self.refresh_phase_duals(basis, state, env, (allowance, scope), clock)?;
                self.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            if self.col_tabu_retried == primal::ColTabuRetry::Idle {
                self.pricing.clear_tabu_cols();
                self.col_tabu_retried = primal::ColTabuRetry::ClearedOnce;
                self.bland_remaining = primal::BLAND_BURST_LEN;
                self.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            self.pricing.clear_tabu_cols();
            self.col_tabu_retried = primal::ColTabuRetry::Idle;
            if basis.recovery_mut().clear_tabu_once() {
                self.bland_remaining = primal::BLAND_BURST_LEN;
                self.pricing.invalidate_shortlist(vars);
                return Ok(OptimalAction::Continue);
            }
            return Ok(OptimalAction::Return(dual_iter::Exit::Trouble(
                solve::Trouble::PivotInstability,
            )));
        }

        if self.phase.mode() == phase::PhaseMode::PhaseI {
            return match self.finish_phase1(basis, state, env, (allowance, scope), clock)? {
                Phase1Finish::Continue => Ok(OptimalAction::Continue),
                Phase1Finish::Exit(exit) => Ok(OptimalAction::Return(exit)),
            };
        }

        let dual_scope = if self.retry.exponent().is_some() {
            acceptance::DualCheckScope::RetryUnscaled
        } else {
            acceptance::DualCheckScope::Working
        };
        let ctx = acceptance::VerifyContext {
            model: env.model,
            scaling: env.scaling,
            counters: env.counters,
            budget: &mut self.budget,
            allowance,
            scope,
            dual_scope,
            cancel: env.cancel,
        };
        match acceptance::verify_phase2_optimum(
            basis,
            state,
            &mut self.phase,
            &mut self.pricing,
            &mut self.perturbation,
            (ctx, clock),
        )? {
            acceptance::PhaseTwoVerdict::Continue => {
                self.bland_remaining = primal::BLAND_BURST_LEN;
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
        if basis.inverse().updates() > 0 || self.perturbation.is_active() {
            self.perturbation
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
            self.pricing.invalidate_shortlist(vars);
            return Ok(None);
        }
        if self.phase.mode() == phase::PhaseMode::PhaseI {
            self.pricing.mark_tabu_col(entering_var);
            self.pricing.invalidate_shortlist(vars);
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
        self.budget.charge(basis::Work::PIVOT);
        self.col_tabu_retried = primal::ColTabuRetry::Idle;
        self.pricing.clear_tabu_cols();
        self.pricing.invalidate_shortlist(vars);

        if self.phase.mode() == phase::PhaseMode::PhaseI {
            let done_p1 = self.phase.update_after_step(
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
            self.pivot_rejects = self.pivot_rejects.saturating_add(1);
            env.counters.rejected();
            basis
                .recovery_mut()
                .forbid(recovery::Change::new(leaving.position, entering.var));
            let reject_cap = u32::try_from(policy::LU_THRESHOLDS.len()).unwrap_or(u32::MAX);
            if basis.inverse().updates() == 0
                && basis.mismatched() == inverse::Escalation::Exhausted
                && self.pivot_rejects >= reject_cap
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
            self.pricing.invalidate_shortlist(vars);
            return Ok(None);
        }

        self.pivot_rejects = 0;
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

        let phase_mode = self.phase.mode();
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
                let leaving_prev_weight = self.phase.weight_at(leaving.position);
                state.step_phase1_duals_primal(
                    theta_d,
                    ws.rho(),
                    ws.row(),
                    (entering.var, leaving.var, leaving_prev_weight),
                )?;
            }
        }

        self.pricing.update_after_pivot_scoped(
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
        self.pricing.clear_tabu_cols();
        self.col_tabu_retried = primal::ColTabuRetry::Idle;
        env.counters.pivoted();
        self.budget.charge(basis::Work::PIVOT);

        let fp = state.partition().fingerprint();
        if fp == self.previous_basis_fingerprint || visit == recovery::Visit::Repeated {
            self.bland_remaining = primal::BLAND_BURST_LEN;
        }
        self.previous_basis_fingerprint = fp;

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
            let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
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
            self.budget.charge(work);
            if let Some(shift) = self.perturbation.row_rhs_shift() {
                basis.recompute_primals_shifted(env.scaling, state, shift)?;
            } else {
                basis.recompute_primals(env.scaling, state)?;
                basis.refine_primals(env.scaling, state)?;
            }
            self.refresh_phase_duals(basis, state, env, (post.allowance, post.scope), clock)?;
            pricing::StepBoundary::Refactored
        } else {
            if post.phase_mode == phase::PhaseMode::PhaseI {
                let done_p1 = self.phase.update_after_step(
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
        if self.bland_remaining > 0 {
            self.bland_remaining = self.bland_remaining.saturating_sub(1);
        }
        self.perturbation.record_step(class);
        self.pricing
            .observe_crossover_step_scoped(env.scaling, state, class, boundary, scope)?;

        if self.perturbation.is_active() {
            self.degen_unperturbed_streak = 0;
            self.unperturbed_stall_pivots = 0;
        } else {
            match class {
                ratio::StepClass::Degenerate => {
                    self.degen_unperturbed_streak = self.degen_unperturbed_streak.saturating_add(1);
                }
                ratio::StepClass::Positive => {
                    self.degen_unperturbed_streak = 0;
                }
            }
            let primal_tol = basis.tolerances().numerical.feasibility.primal;
            if !self.perturbation.allows_primal_shift(primal_tol) {
                let progressed = if self.phase.mode() == phase::PhaseMode::PhaseII {
                    if let Ok((cur, _)) = state.working_objective() {
                        let eps = 1e-11 * (1.0 + self.unperturbed_best_obj.abs());
                        if !self.unperturbed_best_obj.is_finite()
                            || cur < self.unperturbed_best_obj - eps
                        {
                            self.unperturbed_best_obj = cur;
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
                    self.unperturbed_stall_pivots = 0;
                } else {
                    self.unperturbed_stall_pivots = self.unperturbed_stall_pivots.saturating_add(1);
                }
            }
        }

        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        if self.expand.advance(primal_tol) == ratio::ExpandReset::ResetNeeded
            && !self.perturbation.is_active()
            && basis.inverse().status() == inverse::Status::Factored
        {
            basis.recompute_primals(env.scaling, state)?;
            if self.phase.mode() == phase::PhaseMode::PhaseI {
                if !self
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.handoff_to_phase2(basis, state, (env, scope), clock)?;
                } else {
                    self.phase.price_phase1(basis, env.scaling, state, scope)?;
                }
            }
        }

        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        if self.phase.mode() == phase::PhaseMode::PhaseII
            && self
                .perturbation
                .should_activate(phase::PhaseMode::PhaseII, primal_tol)
        {
            self.perturbation
                .apply_phase2(env.model, env.scaling, state, basis, clock)?;
            self.pricing.invalidate_shortlist(state.partition().vars());
        }
        Ok(())
    }

    fn refresh_phase_duals(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.phase.mode() == phase::PhaseMode::PhaseI {
            if self
                .phase
                .rebuild_from_primal(env.model, state, allowance)?
            {
                self.phase.price_phase1(basis, env.scaling, state, scope)?;
                return Ok(());
            }
            self.handoff_to_phase2(basis, state, (env, scope), clock)?;
            return Ok(());
        }
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        let (max_viol, scan1) = max_owned_basic_violation(env.model, state)?;
        self.pricing.record_external_scans(scan1, clock);
        if max_viol > 100.0 * primal_tol {
            let _ = self
                .perturbation
                .restore_temporary(basis, env.scaling, state, clock)?;
            let (max_viol_after, scan2) = max_owned_basic_violation(env.model, state)?;
            self.pricing.record_external_scans(scan2, clock);
            if max_viol_after > 100.0 * primal_tol
                && self
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
            {
                self.phase.price_phase1(basis, env.scaling, state, scope)?;
                self.pricing.invalidate_shortlist(state.partition().vars());
                return Ok(());
            }
        }
        basis.recompute_duals_scoped(state, env.scaling, scope)?;
        Ok(())
    }

    pub(super) fn handoff_to_phase2(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        (env, scope): (&primal::RunEnv<'_>, partition::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        let allowance = self.strictness.allowance(primal_tol);
        basis.recompute_primals(env.scaling, state)?;
        if self
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.phase.price_phase1(basis, env.scaling, state, scope)?;
            self.pricing.invalidate_shortlist(state.partition().vars());
            return Ok(());
        }
        self.phase.set_phase_ii();
        self.phase1_dual_scale = 0.5;
        self.degen_unperturbed_streak = 0;
        self.unperturbed_stall_pivots = 0;
        self.unperturbed_best_obj = f64::INFINITY;
        self.expand.reset(primal_tol);
        let _ = basis.recompute_duals_scoped(state, env.scaling, scope)?;
        self.pricing.invalidate_shortlist(state.partition().vars());
        if self
            .perturbation
            .should_activate(phase::PhaseMode::PhaseII, primal_tol)
        {
            self.perturbation
                .apply_phase2(env.model, env.scaling, state, basis, clock)?;
        }
        Ok(())
    }

    fn finish_phase1(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::ColumnScope<'_>),
        clock: &mut clock::DetClock,
    ) -> Result<Phase1Finish, session::InvariantError> {
        let vars = state.partition().vars();
        // Temporarily clear Phase I shifts without permanently locking perturbation into polish-disabled
        // so entering Phase II can still activate perturbation cleanly.
        let _ = self
            .perturbation
            .restore_temporary(basis, env.scaling, state, clock)?;
        if self.rebuilds_since_polish < 8
            && (basis.inverse().updates() > 0 || self.rebuilds_since_polish == 0)
        {
            self.rebuilds_since_polish = self.rebuilds_since_polish.saturating_add(1);
            basis.distrust();
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::PossiblyInfeasible, scope),
            )? {
                return Ok(Phase1Finish::Exit(exit));
            }
        }

        if !self
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.handoff_to_phase2(basis, state, (env, scope), clock)?;
            return Ok(Phase1Finish::Continue);
        }
        self.phase.price_phase1(basis, env.scaling, state, scope)?;
        let phase1_tol = (dual_tol_base(basis) * self.phase1_dual_scale).max(1e-13);
        let (improving, scan_ops) = acceptance::has_improving_dual(
            state,
            (scope, env.scaling.structurals()),
            phase1_tol,
            None,
        )?;
        self.pricing.record_external_scans(scan_ops, clock);
        if improving {
            self.pricing.invalidate_shortlist(vars);
            self.bland_remaining = primal::BLAND_BURST_LEN;
            return Ok(Phase1Finish::Continue);
        }

        while self.phase1_dual_scale > 1e-5 {
            self.phase1_dual_scale *= 0.01;
            let next_tol = (dual_tol_base(basis) * self.phase1_dual_scale).max(1e-13);
            let (improving, scan_ops) = acceptance::has_improving_dual(
                state,
                (scope, env.scaling.structurals()),
                next_tol,
                None,
            )?;
            self.pricing.record_external_scans(scan_ops, clock);
            if improving {
                self.pricing.invalidate_shortlist(vars);
                self.bland_remaining = primal::BLAND_BURST_LEN;
                return Ok(Phase1Finish::Continue);
            }
        }

        if self.phase.prepare_farkas_ray(basis)? {
            let pos = first_infeasible_pos(&self.phase, state)?;
            return Ok(Phase1Finish::Exit(dual_iter::Exit::Ray {
                position: pos,
                direction: 1.0,
            }));
        }

        self.handoff_to_phase2(basis, state, (env, scope), clock)?;
        Ok(Phase1Finish::Continue)
    }

    pub(super) fn verify_and_rebuild_primal(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (reason, scope): (factor_policy::Reason, partition::ColumnScope<'_>),
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let vars = state.partition().vars();
        let partition = state.partition().clone();
        let mut adapter = acceptance::PricingAdapter::new(&mut self.pricing, vars);
        let verify_env = basis::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = basis.verify_primal_scoped(
            verify_env,
            &mut adapter,
            &mut self.budget,
            reason,
            scope,
        )?;
        if let Some(stop) = basis.recovery_mut().rebuilt(verified, &partition) {
            return Ok(Some(match stop {
                recovery::RebuildStop::Trouble(trouble) => dual_iter::Exit::Trouble(trouble),
                recovery::RebuildStop::Cancelled => dual_iter::Exit::Cancelled,
            }));
        }
        basis.refine_primals(env.scaling, state)?;
        self.perturbation.clear_after_unperturbed_rebuild();
        Ok(None)
    }
}

fn max_owned_basic_violation(
    model: &model::Model,
    state: &state::State,
) -> Result<(f64, u64), session::InvariantError> {
    let mut worst = 0.0_f64;
    let mut scanned = 0_u64;
    for &var in state.partition().basic_slice() {
        scanned = scanned.saturating_add(1);
        if state.rows().saved(var).is_some() {
            continue;
        }
        let x = state.primal().value(var)?;
        let (low, up) = state.domain().get(var)?;
        let steering = phase::effective_steering(model, state.domain(), var);
        if !steering.lower.is_steering() && low.is_finite() {
            worst = worst.max(low - x);
        }
        if !steering.upper.is_steering() && up.is_finite() {
            worst = worst.max(x - up);
        }
    }
    Ok((worst, scanned))
}

fn first_infeasible_pos(
    phase: &phase::PhaseState,
    state: &state::State,
) -> Result<slot::Position, session::InvariantError> {
    let rows = state.partition().rows();
    for slot in 0..rows {
        let pos = slot::Position::from_slot(slot);
        if phase.state_at(pos) != Some(phase::ViolateState::Feasible) {
            return Ok(pos);
        }
    }
    Ok(slot::Position::from_slot(0))
}

#[inline]
fn dual_tol_base(basis: &basis::Basis) -> f64 {
    basis.tolerances().numerical.feasibility.dual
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
