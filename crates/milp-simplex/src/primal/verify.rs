//! Primal simplex unscaled acceptance check, tolerance retry, and vertex recovery.

use milp_core::clock;

use super::acceptance;
use crate::basis::{self, inverse, recovery, unscaled, verification};
use crate::factor::policy as factor_policy;
use crate::state::{self, domain, partition};
use crate::{dual, model, scale, session, slot, solve};

const MAX_UNCONFIRMED_REFINES: u8 = 2;

impl super::Primal {
    pub(crate) fn check(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<unscaled::Ruling, session::InvariantError> {
        let ruling = acceptance::check_unscaled(
            basis,
            state,
            scaling,
            &self.verify.retry,
            &mut self.verify.unscaled,
        )?;
        if ruling == unscaled::Ruling::Recheck {
            basis.distrust();
        }
        Ok(ruling)
    }

    pub(crate) fn retry(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: super::RunEnv<'_>,
        exponent: i32,
        clock: &mut clock::DetClock,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let vars = state.partition().vars();
        let pass = state.rescale_costs(exponent);
        self.run
            .budget
            .charge(basis::work::Work::entries(pass.count()));
        self.verify.retry = self.verify.retry.round(exponent);
        basis.recompute_duals(state, env.scaling)?;
        self.core.pricing.invalidate_shortlist(vars);
        self.core.perturbation.disable_for_polish();
        self.flush_touched_to_clock(basis, clock);
        let _ = self.run.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(dual::StartOutcome::Budget);
        }
        let _ = env.model;
        Ok(dual::StartOutcome::Started)
    }

    /// Goes on from an accepted optimum, unperturbed, under the strict tolerances the basis now
    /// holds, back in phase one if they leave a basic infeasible.
    pub(crate) fn sharpen(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        mut env: super::RunEnv<'_>,
    ) -> Result<dual::StartOutcome, session::InvariantError> {
        let primal_tol = basis.tolerances().numerical.feasibility.primal;
        self.core.perturbation.disable_for_polish();
        self.core.expand.reset(primal_tol);
        if self
            .refactor_clean_for_vertex(basis, state, &mut env)?
            .is_some()
        {
            return Ok(dual::StartOutcome::Cancelled);
        }
        basis.refine_primals(env.scaling, state)?;
        basis.recompute_duals(state, env.scaling)?;
        self.verify.strictness = self.verify.strictness.resumed();
        self.verify.refine_attempts = 0;
        self.verify.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        let allowance = self.verify.strictness.allowance(primal_tol);
        if self
            .core
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.core.phase.price_phase1(
                basis,
                env.scaling,
                state,
                partition::scope::ColumnScope::All,
            )?;
        }
        self.stall.reset_phase_counters(self.core.phase.mode());
        self.core
            .pricing
            .invalidate_shortlist(state.partition().vars());
        Ok(dual::StartOutcome::Started)
    }

    pub(crate) fn unconfirmed(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: super::RunEnv<'_>,
    ) -> Result<verification::Settlement, session::InvariantError> {
        let tolerances = basis.tolerances();
        let vars = state.partition().vars();
        let mut env = env;
        match self.verify.strictness {
            verification::Strictness::Loose | verification::Strictness::Strict => {
                self.verify.strictness = verification::Strictness::Strict;
                if let Some(cancel_stop) = self.refactor_clean_for_vertex(basis, state, &mut env)? {
                    return Ok(cancel_stop);
                }
                let allowance = self
                    .verify
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if self
                    .core
                    .phase
                    .rebuild_from_primal(env.model, state, allowance)?
                {
                    self.core.phase.price_phase1(
                        basis,
                        env.scaling,
                        state,
                        partition::scope::ColumnScope::All,
                    )?;
                    self.core.pricing.invalidate_shortlist(vars);
                    self.stall.bland_remaining = super::BLAND_BURST_LEN;
                    return Ok(verification::Settlement::Continue);
                }
                if let Some(settled) = self.refine_for_vertex(basis, state, &mut env, allowance)? {
                    return Ok(settled);
                }
                let retreat = verification::retreat_steering(
                    env.model,
                    state,
                    tolerances.numerical.feasibility.dual,
                )?;
                if retreat.moved > 0 {
                    self.verify.strictness = verification::Strictness::Retreated;
                    basis.recompute_primals(env.scaling, state)?;
                    basis.refine_primals(env.scaling, state)?;
                    basis.recompute_duals(state, env.scaling)?;
                    self.core.pricing.invalidate_shortlist(vars);
                    return Ok(verification::Settlement::Continue);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
            verification::Strictness::Retreated => {
                let allowance = self
                    .verify
                    .strictness
                    .allowance(tolerances.numerical.feasibility.primal);
                if let Some(settled) = self.refine_for_vertex(basis, state, &mut env, allowance)? {
                    return Ok(settled);
                }
                self.settle_steered_vertex(env.model, state, tolerances.numerical.feasibility.dual)
            }
        }
    }

    fn refactor_clean_for_vertex(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut super::RunEnv<'_>,
    ) -> Result<Option<verification::Settlement>, session::InvariantError> {
        let vars = state.partition().vars();
        if basis.inverse().status() == inverse::Status::Unfactored
            || basis.inverse().updates() > 0
            || basis.inverse().stale()
        {
            let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
            let Some(work) = basis.refactor(
                state,
                env.scaling,
                env.counters,
                &mut adapter,
                Some(factor_policy::Reason::PossiblyOptimal),
                env.cancel,
            )?
            else {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Cancelled,
                )));
            };
            self.run.budget.charge(work);
            basis.recompute_primals(env.scaling, state)?;
            basis.recompute_duals(state, env.scaling)?;
            self.core.pricing.invalidate_shortlist(vars);
        }
        Ok(None)
    }

    fn refine_for_vertex(
        &mut self,
        basis: &mut basis::Basis,
        state: &mut state::State,
        env: &mut super::RunEnv<'_>,
        allowance: domain::Allowance,
    ) -> Result<Option<verification::Settlement>, session::InvariantError> {
        if self.verify.refine_attempts >= MAX_UNCONFIRMED_REFINES {
            return Ok(None);
        }
        self.verify.refine_attempts = self.verify.refine_attempts.saturating_add(1);
        let vars = state.partition().vars();
        if self.verify.refine_attempts > 1 {
            let _ = basis.inverse_mut().tighten();
        }
        let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
        let verify_env = basis::verify::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = basis.verify_primal(
            verify_env,
            &mut adapter,
            &mut self.run.budget,
            factor_policy::Reason::PossiblyOptimal,
        )?;
        match verified {
            basis::verify::Verified::Cancelled => {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Cancelled,
                )));
            }
            basis::verify::Verified::Trouble(trouble) => {
                return Ok(Some(verification::Settlement::Stop(
                    solve::Cause::Numerical(trouble),
                )));
            }
            basis::verify::Verified::Trusted(moved) => {
                if moved != basis::verify::Moved::Kept {
                    self.core.pricing.mark_weights_for_reset();
                }
            }
            basis::verify::Verified::Carried => {}
        }
        basis.refine_primals(env.scaling, state)?;
        basis.recompute_duals(state, env.scaling)?;
        if self
            .core
            .phase
            .rebuild_from_primal(env.model, state, allowance)?
        {
            self.core.phase.price_phase1(
                basis,
                env.scaling,
                state,
                partition::scope::ColumnScope::All,
            )?;
            self.stall.bland_remaining = super::BLAND_BURST_LEN;
        }
        self.core.pricing.invalidate_shortlist(vars);
        Ok(Some(verification::Settlement::Continue))
    }

    pub(crate) fn uncertified(
        &mut self,
        basis: &mut basis::Basis,
        position: slot::Position,
        model: &model::Model,
        env: basis::verify::VerifyEnv<'_>,
        clock: &mut clock::DetClock,
    ) -> Result<Option<solve::Cause>, session::InvariantError> {
        env.counters.uncertified();
        match basis.uncertified(position) {
            None => Ok(Some(solve::Cause::Numerical(basis.recovery().trouble()))),
            Some(reason) => {
                basis.distrust();
                let _ = basis.inverse_mut().tighten();
                let state = env.state;
                let scaling = env.scaling;
                let counters = env.counters;
                let cancel = env.cancel;
                let vars = state.partition().vars();
                let mut adapter = acceptance::PricingAdapter::new(&mut self.core.pricing, vars);
                let verify_env = basis::verify::VerifyEnv {
                    state,
                    scaling,
                    counters,
                    cancel,
                };
                let verified =
                    basis.verify_primal(verify_env, &mut adapter, &mut self.run.budget, reason)?;
                if let Some(stop) = basis.recovery_mut().rebuilt(verified, state.partition()) {
                    return Ok(Some(match stop {
                        recovery::RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
                        recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
                    }));
                }
                if matches!(
                    verified,
                    basis::verify::Verified::Trusted(moved) if moved != basis::verify::Moved::Kept
                ) {
                    self.core.pricing.mark_weights_for_reset();
                }
                basis.refine_primals(scaling, state)?;
                let primal_tol = basis.tolerances().numerical.feasibility.primal;
                let allowance = self.verify.strictness.allowance(primal_tol);
                if !self
                    .core
                    .phase
                    .rebuild_from_primal(model, state, allowance)?
                {
                    let run_env = super::RunEnv {
                        model,
                        scaling,
                        counters,
                        cancel,
                    };
                    self.handoff_to_phase2(
                        basis,
                        state,
                        (&run_env, partition::scope::ColumnScope::All),
                        clock,
                    )?;
                } else {
                    self.core.phase.price_phase1(
                        basis,
                        scaling,
                        state,
                        partition::scope::ColumnScope::All,
                    )?;
                }
                self.core.pricing.invalidate_shortlist(vars);
                self.stall.bland_remaining = super::BLAND_BURST_LEN;
                Ok(None)
            }
        }
    }

    fn settle_steered_vertex(
        &mut self,
        model: &model::Model,
        state: &state::State,
        dual_tol: f64,
    ) -> Result<verification::Settlement, session::InvariantError> {
        let settled = verification::settle_steered(model, state, dual_tol)?;
        if settled == verification::Settlement::Settled {
            self.verify.vertex_confirmation = solve::solution::VertexConfirmation::SteeredSurrogate;
        }
        Ok(settled)
    }
}

#[cfg(test)]
mod tests {
    use crate::basis::{self, verification};
    use crate::model::{builder, fixture, row};
    use crate::primal;
    use crate::state::{self, domain};
    use crate::{counter, dual, policy, scale, solve};

    #[test]
    fn refine_for_vertex_marks_weights_reset_when_basis_refactored() {
        let mut b = builder::Builder::new();
        let x0 = b.column(fixture::bounds(0, 10)).unwrap();
        b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
            .unwrap();
        let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
        let mdl = b.build();
        let scaling = scale::Scaling::new(&mdl);
        let mut st = state::State::slack(&mdl, &scaling);
        let pol = policy::SimplexPolicy::default();
        let mut bs = basis::Basis::new(&scaling, pol);
        let mut counters = counter::Counters::default();
        let mut engine = primal::Primal::new(&scaling, pol);
        engine.core.phase.set_phase_ii();
        assert!(!engine.core.pricing.has_pending_weight_reset());

        let mut env = primal::RunEnv {
            model: &mdl,
            scaling: &scaling,
            counters: &mut counters,
            cancel: None,
        };
        let allowance = domain::Allowance::Strict(pol.numerical.feasibility.primal);
        let settled = engine
            .refine_for_vertex(&mut bs, &mut st, &mut env, allowance)
            .unwrap();
        assert_eq!(settled, Some(basis::verification::Settlement::Continue));
        assert!(engine.core.pricing.has_pending_weight_reset());
    }

    // A retreat used up on the optimum left behind is available to the vertices past it, while the
    // escalation it came from holds.
    #[test]
    fn sharpening_gives_the_vertex_checks_their_retries_back() {
        for (before, after) in [
            (
                verification::Strictness::Loose,
                verification::Strictness::Loose,
            ),
            (
                verification::Strictness::Strict,
                verification::Strictness::Strict,
            ),
            (
                verification::Strictness::Retreated,
                verification::Strictness::Strict,
            ),
        ] {
            let mut b = builder::Builder::new();
            let x0 = b.column(fixture::bounds(0, 10)).unwrap();
            b.row(fixture::terms([(x0, 1)]), row::Range::AtMost(5))
                .unwrap();
            let (b, _) = b.objective(fixture::terms([(x0, -1)])).unwrap();
            let mdl = b.build();
            let scaling = scale::Scaling::new(&mdl);
            let mut st = state::State::slack(&mdl, &scaling);
            let pol = policy::SimplexPolicy::default();
            let mut bs = basis::Basis::new(&scaling, pol);
            let mut counters = counter::Counters::default();
            let mut engine = primal::Primal::new(&scaling, pol);
            engine.verify.strictness = before;
            engine.verify.refine_attempts = super::MAX_UNCONFIRMED_REFINES;
            engine.verify.vertex_confirmation =
                solve::solution::VertexConfirmation::SteeredSurrogate;

            let env = primal::RunEnv {
                model: &mdl,
                scaling: &scaling,
                counters: &mut counters,
                cancel: None,
            };
            let started = engine.sharpen(&mut bs, &mut st, env).unwrap();
            assert_eq!(started, dual::StartOutcome::Started);
            assert_eq!(engine.verify.strictness, after);
            assert_eq!(engine.verify.refine_attempts, 0);
            assert_eq!(
                engine.vertex_confirmation(),
                solve::solution::VertexConfirmation::Confirmed
            );
        }
    }
}
