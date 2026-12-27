//! Escalate tolerances, retry at a lower objective exponent, and settle doubtful vertices apart
//! from the pivot loop, over the [`lifecycle`](crate::basis::lifecycle) both engines share.
//!
//! # References
//!
//! - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.

use milp_core::clock;

use crate::basis::{self as shared_basis, inverse, recovery, sharpness, unscaled, verification};
use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{self, acceptance, basis as dual_basis};
use crate::{model, scale, slot, solve, state};

// Whether a factor whose updates went stale is worth a refactorisation of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StaleFactor {
    Kept,
    Replaced,
}

// What became of the factor a verification step asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refactored {
    Kept,
    Fresh,
    Cancelled,
}

impl dual::Dual {
    // Checks an optimum's reduced costs in model units. Beside costs of 1e9 the rounding of the
    // solve for `y` alone can fail one, and a retry scales the two alike, so a rejected optimum has
    // its `y` and `d` refined and is checked again. What fails then is real but may stay under the
    // scaled tolerance at every exponent left, so once one was tried it is pivoted on as it is.
    pub(crate) fn check(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<unscaled::Ruling, crate::session::InvariantError> {
        let mut ruling = self.rule(basis, state, scaling)?;
        if dual::Dual::rejects(ruling) && basis.inverse().status() == inverse::Status::Factored {
            basis.refine_duals(scaling, state)?;
            ruling = self.rule(basis, state, scaling)?;
            let spent = ruling == unscaled::Ruling::Exhausted || self.lifecycle.retrying();
            if dual::Dual::rejects(ruling) && spent && self.acceptance.clean_model_units() {
                self.step.perturbation.stop();
                ruling = unscaled::Ruling::Recheck;
            }
        }
        if ruling == unscaled::Ruling::Recheck {
            self.telemetry.retried.rechecked();
            basis.distrust_from_trouble();
        }
        Ok(ruling)
    }

    fn rule(
        &mut self,
        basis: &shared_basis::Basis,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<unscaled::Ruling, crate::session::InvariantError> {
        let origin = if self.acceptance.branch() == acceptance::Branch::Carried {
            verification::CarryOrigin::Carried
        } else {
            verification::CarryOrigin::Full
        };
        self.lifecycle.check(
            &mut self.telemetry.unscaled,
            (state, scaling),
            basis.tolerances().numerical.feasibility.dual,
            origin,
        )
    }

    const fn rejects(ruling: unscaled::Ruling) -> bool {
        matches!(
            ruling,
            unscaled::Ruling::Retry(_) | unscaled::Ruling::Exhausted
        )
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
        let round = if self.lifecycle.retrying() {
            counter_diag::RetryRound::Subsequent
        } else {
            counter_diag::RetryRound::First
        };
        self.telemetry.retried.round(round);
        self.lifecycle.retry = self.lifecycle.retry.round(exponent);
        self.lifecycle.vertex_confirmation = solve::solution::VertexConfirmation::Confirmed;
        verification::Retry::rescale(state, counters, exponent, unscaled::Prices::Recomputed);
        self.step.progress.rescale(factor);

        let iterate = (&mut *state, scaling, counters);
        if self.refactor_lost(basis, iterate, StaleFactor::Kept, cancel)? == Refactored::Cancelled {
            return Ok(dual::StartOutcome::Cancelled);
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

    // Distrusts the basis and refactors one left without a factor, or with a stale one where
    // `stale` replaces it, charged to the budget.
    fn refactor_lost(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        stale: StaleFactor,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Refactored, crate::session::InvariantError> {
        basis.distrust();
        let replaced = stale == StaleFactor::Replaced && basis.inverse().stale();
        if basis.inverse().status() != inverse::Status::Unfactored && !replaced {
            return Ok(Refactored::Kept);
        }
        let Some(work) = self
            .dual_basis(basis)
            .refactor(state, scaling, counters, None, cancel)?
        else {
            return Ok(Refactored::Cancelled);
        };
        self.step.budget.charge(work);
        Ok(Refactored::Fresh)
    }

    // Pivots on from x_B recomputed after an escalation, its pricing recalled.
    fn recompute_escalated(
        &mut self,
        basis: &mut shared_basis::Basis,
        (state, scaling, counters): (&mut state::State, &scale::Scaling, &mut counter::Counters),
        stale: StaleFactor,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<verification::Settlement, crate::session::InvariantError> {
        self.pricing.recall_for_recovery();
        self.pricing.invalidate();
        let iterate = (&mut *state, scaling, counters);
        if self.refactor_lost(basis, iterate, stale, cancel)? == Refactored::Cancelled {
            return Ok(verification::Settlement::Stop(solve::Cause::Cancelled));
        }
        state.lose_moved();
        self.dual_basis(basis).primal(state, scaling)?;
        Ok(verification::Settlement::Continue)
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
        self.acceptance.begin();
        if doubt == sharpness::Doubt::Dual {
            self.acceptance.clean_next();
        }
        self.pricing.recall_for_recovery();
        self.pricing.invalidate();
        let iterate = (&mut *state, scaling, counters);
        match self.refactor_lost(basis, iterate, StaleFactor::Kept, cancel)? {
            Refactored::Cancelled => return Ok(dual::StartOutcome::Cancelled),
            Refactored::Fresh => {
                basis.recompute_primals(scaling, state)?;
                basis.refine_primals(scaling, state)?;
                basis.refine_duals(scaling, state)?;
            }
            Refactored::Kept => {}
        }
        self.lifecycle.sharpen();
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
        let retry = self.lifecycle.retry;
        if let (Some(ending), Some(_)) = (ending, retry.exponent()) {
            let budget = if retry.capped(0) {
                counter_diag::RetryBudget::Exhausted
            } else {
                counter_diag::RetryBudget::WithinCap
            };
            let ending = ending.capped(budget);
            self.telemetry.retried.ended(ending, retry.used(0));
        }
        retry.leave(state, counters);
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
            .map(recovery::RebuildStop::cause))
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
        let tolerance = basis.tolerances().numerical.feasibility.dual;
        match self.lifecycle.strictness {
            verification::Strictness::Loose => {
                self.lifecycle.strictness = verification::Strictness::Strict;
                let iterate = (state, scaling, counters);
                self.recompute_escalated(basis, iterate, StaleFactor::Replaced, cancel)
            }
            verification::Strictness::Strict => {
                let retreat = verification::retreat_steering(model, state, tolerance)?;
                if retreat.moved == 0 {
                    return self.lifecycle.settle_steered(model, state, tolerance);
                }

                self.lifecycle.strictness = verification::Strictness::Retreated;
                if retreat.free > 0 {
                    basis.keep_free();
                }
                let iterate = (state, scaling, counters);
                self.recompute_escalated(basis, iterate, StaleFactor::Kept, cancel)
            }
            verification::Strictness::Retreated => {
                self.lifecycle.settle_steered(model, state, tolerance)
            }
        }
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
            self.lifecycle.retry = self.lifecycle.retry.spent();
        }

        pub(crate) fn debt(&self) -> crate::basis::work::Debt {
            self.lifecycle.debt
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
        engine.lifecycle.strictness = verification::Strictness::Retreated;
        engine.lifecycle.vertex_confirmation = solution::VertexConfirmation::SteeredSurrogate;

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
            assert_eq!(engine.lifecycle.strictness, strictness);
            assert_eq!(engine.lifecycle.vertex_confirmation, confirmation);
        }
    }
}
