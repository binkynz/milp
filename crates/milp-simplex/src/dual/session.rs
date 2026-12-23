//! Manage per-solve session state, strict-tolerance fallback, and objective-exponent retries
//! separately, because isolating session lifecycle keeps the core dual simplex iteration loop
//! focused.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::clock;
use milp_exact::value;

use crate::basis::{self as shared_basis, inverse, recovery, sharpness, unscaled, verification};
use crate::bound::vertex;
use crate::cert as certificate;
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, acceptance, basis as dual_basis};
use crate::{model, scale, slot, solve, state};

// Per-solve session status, acceptance state, debt, and retry state carried across resumes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Session {
    pub(super) debt: crate::basis::work::Debt,
    pub(super) acceptance: acceptance::Acceptance,
    pub(super) strictness: verification::Strictness,
    pub(super) vertex_confirmation: solve::solution::VertexConfirmation,
    pub(super) retry: verification::Retry,
    // The exact bound of the optimum the retry first rejected, while the solve that rejected it
    // stands.
    pub(super) held: Option<unscaled::Held>,
}

impl dual::Dual {
    pub(crate) fn check(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<unscaled::Ruling, crate::session::InvariantError> {
        let tolerance = basis.tolerances().numerical.feasibility.dual;
        let retry_pass = if self.session.retry.exponent().is_some() {
            unscaled::RetryPass::Retrying
        } else {
            unscaled::RetryPass::Initial
        };
        let origin = if self.session.acceptance.branch() == acceptance::Branch::Carried {
            verification::CarryOrigin::Carried
        } else {
            verification::CarryOrigin::Full
        };

        let ruling = self
            .telemetry
            .unscaled
            .check(state, scaling, tolerance, origin, retry_pass)?;
        if ruling == unscaled::Ruling::Recheck {
            self.telemetry.retried.rechecked();
            basis.distrust_from_trouble();
        }
        Ok(ruling)
    }

    pub(crate) fn scope(&self) -> vertex::Scope {
        match self.session.retry {
            verification::Retry::Idle { .. } => vertex::Scope::ByWidth,
            verification::Retry::Active { .. } => vertex::Scope::Always,
        }
    }

    pub(crate) fn retry(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        exponent: i32,
        cutoff: Option<i64>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<dual::StartOutcome, crate::session::InvariantError> {
        let factor = scale::Scaling::power(state.costs().exponent().saturating_sub(exponent));
        let round = if self.session.retry.exponent().is_none() {
            counter_diag::RetryRound::First
        } else {
            counter_diag::RetryRound::Subsequent
        };
        self.telemetry.retried.round(round);
        self.session.retry = self.session.retry.round(exponent);
        self.session.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        verification::Retry::rescale(state, counters, exponent, unscaled::Prices::Recomputed);
        self.step.progress.rescale(factor);

        basis.distrust();
        if basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .dual_basis(basis)
                .refactor(state, scaling, counters, None, cancel)?
            else {
                return Ok(dual::StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
        }
        basis.reprice(state, scaling)?;
        state.lose_moved();
        self.dual_basis(basis).primal(state, scaling)?;
        self.telemetry.trace.rebase();
        self.step
            .progress
            .retarget(verification::Retry::scaled_cutoff(state, cutoff));
        Ok(dual::StartOutcome::Started)
    }

    // Goes on from an accepted optimum, unperturbed, under the strict tolerance the basis now holds
    // on the side in doubt: by dual pivots from a basic outside its bound, or by primal ones from a
    // reduced cost of the wrong sign, whose variable's other bound may be only a stand-in.
    pub(crate) fn sharpen(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        doubt: sharpness::Doubt,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<dual::StartOutcome, crate::session::InvariantError> {
        self.step.perturbation.stop();
        self.session.acceptance.begin();
        if doubt == sharpness::Doubt::Dual {
            self.session.acceptance.clean_next();
        }
        self.pricing.recall_for_recovery();
        self.pricing.invalidate();
        basis.distrust();
        if basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .dual_basis(basis)
                .refactor(state, scaling, counters, None, cancel)?
            else {
                return Ok(dual::StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
            basis.recompute_primals(scaling, state)?;
            basis.refine_primals(scaling, state)?;
            basis.refine_duals(scaling, state)?;
        }
        self.session.strictness = self.session.strictness.resumed();
        self.session.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        self.telemetry.trace.rebase();
        Ok(dual::StartOutcome::Started)
    }

    pub(crate) fn leave(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        counters: &mut counter::Counters,
        ending: Option<counter_diag::Ending>,
        clock: &mut clock::DetClock,
    ) {
        self.flush_touched_to_clock(basis, clock);
        let _ = self.step.budget.poll_clock(clock);
        if let (Some(ending), Some(_)) = (ending, self.session.retry.exponent()) {
            let budget = if self.session.retry.capped(0) {
                counter_diag::RetryBudget::Exhausted
            } else {
                counter_diag::RetryBudget::WithinCap
            };
            let ending = ending.capped(budget);
            self.telemetry
                .retried
                .ended(ending, self.session.retry.used(0));
        }
        self.session.retry.leave(state, counters);
    }

    pub(crate) fn uncertified(
        &mut self,
        basis: &mut shared_basis::Basis,
        position: slot::Position,
        env: shared_basis::verify::VerifyEnv<'_>,
    ) -> Result<Option<solve::Cause>, crate::session::InvariantError> {
        env.counters.uncertified();
        let state = env.state;
        let Some(reason) = basis.uncertified(position) else {
            return Ok(None);
        };

        let verify_env = shared_basis::verify::VerifyEnv {
            state,
            scaling: env.scaling,
            counters: env.counters,
            cancel: env.cancel,
        };
        let verified = dual_basis::DualBasis::new(basis, &mut self.pricing).rebuild(
            verify_env,
            &mut self.step.budget,
            reason,
        )?;
        Ok(basis
            .recovery_mut()
            .rebuilt(verified, state.partition())
            .map(|stop| match stop {
                recovery::RebuildStop::Trouble(trouble) => solve::Cause::Numerical(trouble),
                recovery::RebuildStop::Cancelled => solve::Cause::Cancelled,
            }))
    }

    pub(crate) fn unconfirmed(
        &mut self,
        basis: &mut shared_basis::Basis,
        model: &model::Model,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<verification::Settlement, crate::session::InvariantError> {
        match self.session.strictness {
            verification::Strictness::Loose => {
                self.session.strictness = verification::Strictness::Strict;
                self.pricing.recall_for_recovery();
                self.pricing.invalidate();
                basis.distrust();
                if basis.inverse().status() == inverse::Status::Unfactored
                    || basis.inverse().stale()
                {
                    let Some(work) = self
                        .dual_basis(basis)
                        .refactor(state, scaling, counters, None, cancel)?
                    else {
                        return Ok(verification::Settlement::Stop(solve::Cause::Cancelled));
                    };
                    self.step.budget.charge(work);
                }
                state.lose_moved();
                self.dual_basis(basis).primal(state, scaling)?;
                Ok(verification::Settlement::Continue)
            }
            verification::Strictness::Strict => {
                let tolerance = basis.tolerances().numerical.feasibility.dual;
                let retreat = verification::retreat_steering(model, state, tolerance)?;
                if retreat.moved == 0 {
                    let settlement = verification::settle_steered(model, state, tolerance)?;
                    if settlement == verification::Settlement::Settled {
                        self.session.vertex_confirmation =
                            solve::solution::VertexConfirmation::SteeredSurrogate;
                    }
                    return Ok(settlement);
                }

                self.session.strictness = verification::Strictness::Retreated;
                if retreat.free > 0 {
                    basis.keep_free();
                }
                self.pricing.recall_for_recovery();
                self.pricing.invalidate();
                basis.distrust();
                if basis.inverse().status() == inverse::Status::Unfactored {
                    let Some(work) = self
                        .dual_basis(basis)
                        .refactor(state, scaling, counters, None, cancel)?
                    else {
                        return Ok(verification::Settlement::Stop(solve::Cause::Cancelled));
                    };
                    self.step.budget.charge(work);
                }
                state.lose_moved();
                self.dual_basis(basis).primal(state, scaling)?;
                Ok(verification::Settlement::Continue)
            }
            verification::Strictness::Retreated => {
                let tolerance = basis.tolerances().numerical.feasibility.dual;
                let settlement = verification::settle_steered(model, state, tolerance)?;
                if settlement == verification::Settlement::Settled {
                    self.session.vertex_confirmation =
                        solve::solution::VertexConfirmation::SteeredSurrogate;
                }
                Ok(settlement)
            }
        }
    }

    pub(crate) fn retrying(&self) -> bool {
        self.session.retry.exponent().is_some()
    }

    pub(crate) fn hold(&mut self, held: Option<unscaled::Held>) {
        self.session.held = held;
    }

    pub(crate) fn held(&self, binding: certificate::Binding) -> Option<value::Value> {
        self.session.held.and_then(|held| held.value(binding))
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use crate::basis::{self, sharpness, verification};
    use crate::solve::solution;
    use crate::{counter, dual, policy};

    impl dual::Dual {
        pub(crate) fn spend_retry(&mut self) {
            self.session.retry = self.session.retry.spent();
        }

        pub(crate) fn debt(&self) -> crate::basis::work::Debt {
            self.session.debt
        }
    }

    // A refactorisation cut short leaves the optimum's standing as it was; one that completes
    // gives the vertex checks their retries back.
    #[test]
    fn sharpening_moves_on_from_an_optimum_only_once_it_is_factored() {
        let (mut state, scaling) = dual::tests::covering();
        let settings = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, settings);
        let mut engine = dual::Dual::new(&scaling, settings);
        engine.session.strictness = verification::Strictness::Retreated;
        engine.confirm_vertex(solution::VertexConfirmation::SteeredSurrogate);

        let cancelled = clock::CancelToken::new();
        cancelled.cancel();
        for (cancel, outcome, strictness, confirmation) in [
            (
                Some(&cancelled),
                dual::StartOutcome::Cancelled,
                verification::Strictness::Retreated,
                solution::VertexConfirmation::SteeredSurrogate,
            ),
            (
                None,
                dual::StartOutcome::Started,
                verification::Strictness::Strict,
                solution::VertexConfirmation::Confirmed,
            ),
        ] {
            let started = engine
                .sharpen(
                    &mut basis,
                    (&mut state, &scaling, &mut counter::Counters::default()),
                    sharpness::Doubt::Dual,
                    cancel,
                )
                .unwrap();
            assert_eq!(started, outcome);
            assert_eq!(engine.session.strictness, strictness);
            assert_eq!(engine.vertex_confirmation(), confirmation);
        }
    }
}
