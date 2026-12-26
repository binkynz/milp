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

mod step;

use milp_core::clock;

use super::{acceptance, long_step, phase, pricing, ratio};
use crate::basis::{self, unscaled};
use crate::dual::iteration as dual_iter;
use crate::factor::policy as factor_policy;
use crate::primal;
use crate::state::{self, domain, partition};
use crate::{scale, session, slot, solve};

enum OptimalAction {
    Continue,
    Return(dual_iter::Exit),
}

use crate::primal::phase_transition;

impl primal::Primal {
    pub(super) fn pivots(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        scope: partition::scope::ColumnScope<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<dual_iter::Exit, session::InvariantError> {
        let tolerances = basis.tolerances();
        let dual_tol = tolerances.numerical.feasibility.dual;
        let primal_tol = tolerances.numerical.feasibility.primal;
        let vars = state.partition().vars();

        let mut poll_count = 0_u32;
        loop {
            if (poll_count & 63) == 0 && clock::CancelToken::any_cancelled(env.cancel) {
                return Ok(dual_iter::Exit::Cancelled);
            }
            poll_count = poll_count.wrapping_add(1);

            self.flush_touched_to_clock(basis, clock);
            if self.run.budget.poll_clock(clock) {
                return Ok(dual_iter::Exit::Budget);
            }
            if let Some(trouble) = self.stuck(vars, primal_tol) {
                return Ok(dual_iter::Exit::Trouble(trouble));
            }

            let allowance = self.lifecycle.strictness.allowance(primal_tol);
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

            if self.settle_rounding(state, env.scaling, entering, clock)? {
                continue;
            }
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
            || self.stall.progress.bland(self.core.phase.mode())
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
            partition::scope::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<pricing::PickOutcome, session::InvariantError> {
        let effective_dual_tol = if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            (dual_tol * self.stall.phase1_dual_scale).max(1e-13)
        } else {
            dual_tol
        };
        let retry_guard = (self.core.phase.mode() == phase::PhaseMode::PhaseII
            && self.lifecycle.retrying())
        .then(|| unscaled::RetryDualGuard::new(state, scaling));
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

    // Sets a phase-two reduced cost that is only rounding to the zero it stands for; true if so.
    fn settle_rounding(
        &self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        entering: pricing::Entering,
        clock: &mut clock::DetClock,
    ) -> Result<bool, session::InvariantError> {
        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            return Ok(false);
        }
        let (is_rounding, read) = pricing::rounding::is_rounding(state, scaling, entering.var)?;
        clock.record(clock::CounterFamily::Engine, read);
        if is_rounding {
            state.set_reduced(entering.var, 0.0)?;
        }
        Ok(is_rounding)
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
                let weak = if self.run.col_tabu_retried == primal::ColTabuRetry::PastWeak {
                    ratio::WeakEntries::Pass
                } else {
                    ratio::WeakEntries::Block
                };
                ratio::choose_phase2(basis, (env.model, weak), state, entering_info, ratio_params)
            }
        }
    }

    fn handle_optimal_pick(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (allowance, scope): (domain::Allowance, partition::scope::ColumnScope<'_>),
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
            self.core.pricing.clear_tabu_cols();
            self.run.col_tabu_retried = match self.run.col_tabu_retried {
                primal::ColTabuRetry::Idle => primal::ColTabuRetry::ClearedOnce,
                primal::ColTabuRetry::ClearedOnce if basis.recovery_mut().clear_tabu_once() => {
                    primal::ColTabuRetry::Idle
                }
                primal::ColTabuRetry::ClearedOnce => {
                    self.stall.enter_last_resort();
                    primal::ColTabuRetry::PastWeak
                }
                primal::ColTabuRetry::PastWeak => {
                    self.run.col_tabu_retried = primal::ColTabuRetry::Idle;
                    return Ok(OptimalAction::Return(dual_iter::Exit::Trouble(
                        solve::Trouble::PivotInstability,
                    )));
                }
            };
            self.stall.bland_remaining = primal::BLAND_BURST_LEN;
            self.core.pricing.invalidate_shortlist(vars);
            return Ok(OptimalAction::Continue);
        }

        if self.core.phase.mode() == phase::PhaseMode::PhaseI {
            return match self.finish_phase1(basis, state, env, (allowance, scope), clock)? {
                phase_transition::Phase1Finish::Continue => Ok(OptimalAction::Continue),
                phase_transition::Phase1Finish::Exit(exit) => Ok(OptimalAction::Return(exit)),
            };
        }

        let dual_scope = if self.lifecycle.retrying() {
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
            partition::scope::ColumnScope<'_>,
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
}
