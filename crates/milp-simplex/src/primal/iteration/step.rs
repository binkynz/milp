//! Bound-flip and basis-exchange step execution plus post-step bookkeeping.

use milp_core::clock;

use crate::basis::{self, inverse, recovery};
use crate::dual::iteration as dual_iter;
use crate::factor::policy as factor_policy;
use crate::primal::{self, acceptance, phase, pricing, ratio, weights};
use crate::state::{self, domain, partition};
use crate::{bound, model, policy, session, slot, solve};

struct ExchangePost<'a> {
    entering: pricing::Entering,
    leaving: ratio::Leaving,
    touched: &'a [slot::Position],
    phase_mode: phase::PhaseMode,
    agreement: policy::numerical::Agreement,
    refactor_reason: Option<factor_policy::Reason>,
    allowance: domain::Allowance,
    scope: partition::scope::ColumnScope<'a>,
}

impl primal::Primal {
    pub(super) fn execute_flip_step(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (entering, step, class, allowance, scope): (
            pricing::Entering,
            f64,
            ratio::StepClass,
            domain::Allowance,
            partition::scope::ColumnScope<'_>,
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
            self.recompute_after_long_step(basis, state, env)?;
        }
        env.counters.flipped(1);
        env.counters.pivoted();
        self.run.budget.charge(basis::work::Work::PIVOT);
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
            (allowance, weights::StepBoundary::InPlace, scope),
            clock,
        )
    }

    pub(super) fn execute_exchange_step(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (entering, leaving, allowance, scope): (
            pricing::Entering,
            ratio::Leaving,
            domain::Allowance,
            partition::scope::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        basis.btran_unit(leaving.position)?;
        basis.price_indexed_scoped(env.scaling, state, scope)?;

        let priced =
            basis
                .workspace()
                .row()
                .value(entering.var)
                .ok_or(session::InvariantError {
                    at: &"primal::pivots",
                })?;
        let agreement = basis.inverse().agreement(priced, leaving.alpha);
        if agreement == policy::numerical::Agreement::Reject {
            let change = recovery::Change::new(leaving.position, entering.var);
            return self.reject_exchange(basis, state, env, (change, allowance, scope), clock);
        }

        self.run.pivot_rejects = 0;
        let touched: Vec<slot::Position> = basis.workspace().column().keys_slice().to_vec();
        state.placement().pivot_primal(
            partition::placement::PrimalExchange {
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
            self.recompute_after_long_step(basis, state, env)?;
        }

        let phase_mode = self.core.phase.mode();
        self.step_duals(basis, state, entering, leaving)?;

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
        self.run.budget.charge(basis::work::Work::PIVOT);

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

    // Forbids an exchange whose row and column disagree on the pivot and starts over on a new
    // factor. An exit when even a fresh, tightest factor keeps disagreeing.
    fn reject_exchange(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut primal::RunEnv<'_>,
        (change, allowance, scope): (
            recovery::Change,
            domain::Allowance,
            partition::scope::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<Option<dual_iter::Exit>, session::InvariantError> {
        let vars = state.partition().vars();
        self.run.pivot_rejects = self.run.pivot_rejects.saturating_add(1);
        env.counters.rejected();
        basis.recovery_mut().forbid(change);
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
        Ok(None)
    }

    // Solves for x_B afresh after a step too long to have been followed.
    fn recompute_after_long_step(
        &self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &primal::RunEnv<'_>,
    ) -> Result<(), session::InvariantError> {
        match self.core.perturbation.row_rhs_shift() {
            Some(shift) => basis.recompute_primals_shifted(env.scaling, state, shift),
            None => basis.recompute_primals(env.scaling, state),
        }
    }

    fn step_duals(
        &self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        entering: pricing::Entering,
        leaving: ratio::Leaving,
    ) -> Result<(), session::InvariantError> {
        let theta_d = entering.reduced / leaving.alpha;
        let ws = basis.workspace();
        match self.core.phase.mode() {
            phase::PhaseMode::PhaseII => {
                state.step_duals_primal(theta_d, ws.rho(), ws.row(), (entering.var, leaving.var))
            }
            phase::PhaseMode::PhaseI => {
                let leaving_prev_weight = self.core.phase.weight_at(leaving.position);
                state.step_phase1_duals_primal(
                    theta_d,
                    ws.rho(),
                    ws.row(),
                    (entering.var, leaving.var, leaving_prev_weight),
                )
            }
        }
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
        let boundary = if post.agreement == policy::numerical::Agreement::Drifting {
            if let Some(exit) = self.verify_and_rebuild_primal(
                basis,
                state,
                env,
                (factor_policy::Reason::PivotMismatch, post.scope),
            )? {
                return Ok(Some(exit));
            }
            self.refresh_phase_duals(basis, state, env, (post.allowance, post.scope), clock)?;
            weights::StepBoundary::Refactored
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
            weights::StepBoundary::Refactored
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
            weights::StepBoundary::InPlace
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

    pub(in crate::primal) fn advance_step_bookkeeping(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &primal::RunEnv<'_>,
        class: ratio::StepClass,
        (allowance, boundary, scope): (
            domain::Allowance,
            weights::StepBoundary,
            partition::scope::ColumnScope<'_>,
        ),
        clock: &mut clock::DetClock,
    ) -> Result<(), session::InvariantError> {
        if self.stall.bland_remaining > 0 {
            self.stall.bland_remaining = self.stall.bland_remaining.saturating_sub(1);
        }
        self.core.perturbation.record_step(class);
        self.watch_progress(state, clock)?;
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
fn opposite_bound_side(side: partition::Status) -> bound::Side {
    match side {
        partition::Status::Lower | partition::Status::Basic(_) => bound::Side::Upper,
        partition::Status::Upper => bound::Side::Lower,
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::index::Key as _;

    use crate::model::{builder, fixture, row};
    use crate::primal::{self, acceptance, pricing, ratio};
    use crate::state::partition;
    use crate::{basis, counter, model, policy, scale, slot, state};

    #[test]
    fn large_steered_flip_and_exchange_preserve_active_rhs_shift() {
        let big = 1_i64 << 30;
        let pol = policy::SimplexPolicy::default();

        // Part 1: large steered flip step preserves shift on an unaffected near-zero basic row.
        let mut b = builder::Builder::new();
        let x0 = b
            .steered(
                fixture::bounds(0, big),
                model::column::Steering::of(
                    model::column::SideRole::Owned,
                    model::column::SideRole::Steering,
                ),
            )
            .unwrap();
        let x1 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let r1 = b
            .row(fixture::terms([(x1, 1)]), row::Range::AtLeast(0))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, 1), (x1, 1)])).unwrap();
        let mdl = b.build();
        let scaling = scale::Scaling::new(&mdl);
        let mut st = state::State::slack(&mdl, &scaling);
        let mut bs = basis::Basis::new(&scaling, pol);
        let mut counters = counter::Counters::default();
        let mut engine = primal::Primal::new(&scaling, pol);
        engine.core.phase.set_phase_ii();
        let mut adapter =
            acceptance::PricingAdapter::new(&mut engine.core.pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut counters, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

        let s1 = scaling.logical_of(r1.into()).unwrap();
        for _ in 0..16 {
            engine
                .core
                .perturbation
                .record_step(ratio::StepClass::Degenerate);
        }
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        engine
            .core
            .perturbation
            .apply_phase2(&mdl, &scaling, &mut st, &bs, &mut clk)
            .unwrap();
        let shift = engine
            .core
            .perturbation
            .row_rhs_shift()
            .expect("perturbation active")
            .to_vec();
        let shifted_s1 = st.primal().value(s1).unwrap();
        assert!(
            shifted_s1.abs() > 1e-9,
            "expected non-tiny shift on s1: {shifted_s1}"
        );

        bs.ftran_column(&scaling, x0.into()).unwrap();
        let mut env = primal::RunEnv {
            model: &mdl,
            scaling: &scaling,
            counters: &mut counters,
            cancel: None,
        };
        let entering = pricing::Entering {
            var: x0.into(),
            side: partition::Status::Lower,
            sign: ratio::MovementSign::Increase,
            reduced: -1.0,
        };
        engine
            .execute_flip_step(
                &mut bs,
                &mut st,
                &mut env,
                (
                    entering,
                    primal::SAFE_STEER_STEP_CAP * 2.0,
                    ratio::StepClass::Positive,
                    state::domain::Allowance::Strict(pol.numerical.feasibility.primal),
                    partition::scope::ColumnScope::All,
                ),
                &mut clk,
            )
            .unwrap();

        let mut shifted_ref = st.clone();
        bs.recompute_primals_shifted(&scaling, &mut shifted_ref, &shift)
            .unwrap();
        let mut unshifted_ref = st.clone();
        bs.recompute_primals(&scaling, &mut unshifted_ref).unwrap();
        let got_s1 = st.primal().value(s1).unwrap();
        let exp_s1 = shifted_ref.primal().value(s1).unwrap();
        let unshifted_s1 = unshifted_ref.primal().value(s1).unwrap();
        assert!(
            (unshifted_s1 - exp_s1).abs() > 1e-9,
            "test setup failed to distinguish shifted ({exp_s1}) from unshifted ({unshifted_s1})"
        );
        assert!(
            (got_s1 - exp_s1).abs() <= 1e-14,
            "flip dropped rhs shift: got {got_s1}, expected {exp_s1}, unshifted {unshifted_s1}"
        );

        // Part 2: large steered leaving exchange step preserves shift on an unaffected near-zero row.
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, big)).unwrap();
        let x1 = b
            .steered(
                fixture::bounds(0, big),
                model::column::Steering::of(
                    model::column::SideRole::Owned,
                    model::column::SideRole::Steering,
                ),
            )
            .unwrap();
        let x2 = b.column(fixture::bounds(0, 10)).unwrap();
        let r0 = b
            .row(fixture::terms([(x2, 1)]), row::Range::AtLeast(0))
            .unwrap();
        b.row(fixture::terms([(x0, 1), (x1, -1)]), row::Range::AtMost(0))
            .unwrap();
        let (b, _) = b
            .objective(fixture::terms([(x0, -1), (x1, 1), (x2, 1)]))
            .unwrap();
        let mdl = b.build();
        let scaling = scale::Scaling::new(&mdl);
        let mut st = state::State::slack(&mdl, &scaling);
        let mut bs = basis::Basis::new(&scaling, pol);
        let mut counters = counter::Counters::default();
        let mut engine = primal::Primal::new(&scaling, pol);
        engine.core.phase.set_phase_ii();
        let pos1 = slot::Position::from_slot(1);
        let s0 = scaling.logical_of(r0.into()).unwrap();
        let mut adapter =
            acceptance::PricingAdapter::new(&mut engine.core.pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut counters, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.ftran_column(&scaling, x1.into()).unwrap();
        st.placement()
            .pivot_primal(
                partition::placement::PrimalExchange {
                    position: pos1,
                    entering: x1.into(),
                    side: partition::Status::Lower,
                    movement_sign: 1.0,
                },
                bs.workspace().column(),
            )
            .unwrap();
        let mut adapter =
            acceptance::PricingAdapter::new(&mut engine.core.pricing, st.partition().vars());
        assert!(
            bs.refactor(&mut st, &scaling, &mut counters, &mut adapter, None, None)
                .unwrap()
                .is_some()
        );
        bs.recompute_primals(&scaling, &mut st).unwrap();
        let _ = bs.recompute_duals(&mut st, &scaling).unwrap();

        for _ in 0..16 {
            engine
                .core
                .perturbation
                .record_step(ratio::StepClass::Degenerate);
        }
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        engine
            .core
            .perturbation
            .apply_phase2(&mdl, &scaling, &mut st, &bs, &mut clk)
            .unwrap();
        let shift = engine
            .core
            .perturbation
            .row_rhs_shift()
            .expect("perturbation active")
            .to_vec();
        let shifted_s0 = st.primal().value(s0).unwrap();
        assert!(
            shifted_s0.abs() > 1e-9,
            "expected non-tiny shift on s0: {shifted_s0}"
        );

        bs.ftran_column(&scaling, x0.into()).unwrap();
        let alpha = bs.workspace().column().value(pos1).unwrap();
        let mut env = primal::RunEnv {
            model: &mdl,
            scaling: &scaling,
            counters: &mut counters,
            cancel: None,
        };
        let entering = pricing::Entering {
            var: x0.into(),
            side: partition::Status::Lower,
            sign: ratio::MovementSign::Increase,
            reduced: -1.0,
        };
        let leaving = ratio::Leaving {
            position: pos1,
            var: x1.into(),
            side: partition::Status::Upper,
            alpha,
            step: primal::SAFE_STEER_STEP_CAP * 2.0,
            class: ratio::StepClass::Positive,
        };
        let exit = engine
            .execute_exchange_step(
                &mut bs,
                &mut st,
                &mut env,
                (
                    entering,
                    leaving,
                    state::domain::Allowance::Strict(pol.numerical.feasibility.primal),
                    partition::scope::ColumnScope::All,
                ),
                &mut clk,
            )
            .unwrap();
        assert!(exit.is_none());

        let mut shifted_ref = st.clone();
        bs.recompute_primals_shifted(&scaling, &mut shifted_ref, &shift)
            .unwrap();
        let mut unshifted_ref = st.clone();
        bs.recompute_primals(&scaling, &mut unshifted_ref).unwrap();
        let got_s0 = st.primal().value(s0).unwrap();
        let exp_s0 = shifted_ref.primal().value(s0).unwrap();
        let unshifted_s0 = unshifted_ref.primal().value(s0).unwrap();
        assert!(
            (unshifted_s0 - exp_s0).abs() > 1e-9,
            "test setup failed to distinguish shifted ({exp_s0}) from unshifted ({unshifted_s0})"
        );
        assert!(
            (got_s0 - exp_s0).abs() <= 1e-14,
            "exchange dropped rhs shift: got {got_s0}, expected {exp_s0}, unshifted {unshifted_s0}"
        );
    }
}
