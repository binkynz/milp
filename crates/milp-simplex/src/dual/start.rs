//! Basis startup, refactorisation, repricing, and perturbation entry for [`super::Dual`].

use milp_core::clock;

use crate::basis::{self as shared_basis, inverse, maintenance};
use crate::{counter, scale, state};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BudgetTrust {
    /// Standard Dual behavior: distrust the basis whenever `start()` stops on frame expiry.
    DistrustOnExpiry,
    /// Resumable sifting-polish behavior: preserve `Standing::Priced` across fine chunk yields.
    PreservePricedOnExpiry,
}

impl super::Dual {
    pub(crate) fn start(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::DistrustOnExpiry,
        )
    }

    /// Starts dual simplex while preserving completed pricing standing across fine chunk yields
    /// (used by [`sifting::Sifting`](crate::sifting::Sifting) direct dual polish).
    pub(crate) fn start_resumable(
        &mut self,
        basis: &mut shared_basis::Basis,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        self.start_inner(
            (basis, state),
            (scaling, counters),
            cancel,
            clock,
            BudgetTrust::PreservePricedOnExpiry,
        )
    }

    fn start_inner(
        &mut self,
        (basis, state): (&mut shared_basis::Basis, &mut state::State),
        (scaling, counters): (&scale::Scaling, &mut counter::Counters),
        cancel: Option<&clock::CancelToken>,
        clock: &mut clock::DetClock,
        budget_trust: BudgetTrust,
    ) -> Result<super::StartOutcome, crate::session::InvariantError> {
        basis.settle_copied(clock);
        if clock::CancelToken::any_cancelled(cancel) {
            return Ok(super::StartOutcome::Cancelled);
        }
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            return Ok(super::StartOutcome::Budget);
        }
        let tolerances = basis.tolerances();
        if basis.inverse().status() == inverse::Status::Unfactored {
            let Some(work) = self
                .dual_basis(basis)
                .refactor_start(state, scaling, counters, cancel)?
            else {
                return Ok(super::StartOutcome::Cancelled);
            };
            self.step.budget.charge(work);
            self.flush_touched_to_clock(basis, clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(super::StartOutcome::Budget);
            }
        }
        if basis.recovery().blocked() || basis.recovery().forbidden() {
            self.pricing.clear_shortlist();
        }
        basis.recovery_mut().begin(state.partition());

        let check = basis.trust().check();
        let tolerance = tolerances.numerical.feasibility.dual;
        let crossed = state.crossed(tolerance)?;
        let priced = if check == maintenance::Check::Guarded && !crossed {
            if !state.costs().altered() {
                true
            } else if basis.trust().accept() == maintenance::Accept::Carry {
                basis.restore_carried(state, scaling)? == shared_basis::verify::Restored::Carried
            } else {
                false
            }
        } else {
            false
        };
        let fresh_objective = check == maintenance::Check::Every
            && basis.trust().standing() == maintenance::Standing::Priced
            && !state.costs().altered()
            && !crossed;
        if !priced && !fresh_objective {
            state.restore_costs();
            basis.reprice(state, scaling)?;
            if budget_trust == BudgetTrust::PreservePricedOnExpiry {
                basis.priced();
            }
            self.flush_touched_to_clock(basis, clock);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                if budget_trust == BudgetTrust::DistrustOnExpiry
                    || check != maintenance::Check::Every
                    || state.costs().altered()
                {
                    basis.distrust();
                }
                return Ok(super::StartOutcome::Budget);
            }
        }
        if self.warm_probe == super::WarmProbeMode::FastProbe
            || check == maintenance::Check::Guarded
        {
            self.step.perturbation.defer();
        } else {
            let pass = self
                .step
                .perturbation
                .apply(state, scaling, tolerances.perturbation)?;
            if pass.count() > 0 {
                clock.record(clock::CounterFamily::Engine, pass.count());
                state.lose_moved();
            }
            counters.passed(pass);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(super::StartOutcome::Budget);
            }
        }

        if !priced && !fresh_objective {
            let pass =
                state
                    .price()
                    .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if pass.count() > 0 {
                clock.record(clock::CounterFamily::Engine, pass.count());
            }
            counters.passed(pass);
            let _ = self.step.budget.poll_clock(clock);
            if clock.is_frame_expired() {
                basis.distrust();
                return Ok(super::StartOutcome::Budget);
            }
        }
        self.dual_basis(basis).primal(state, scaling)?;

        #[cfg(debug_assertions)]
        if priced || fresh_objective {
            let _ = state
                .price()
                .ensure_feasible(state.partition(), state.domain(), tolerance)?;
            if priced && basis.trust().accept() == maintenance::Accept::Carry {
                basis.audit(state, scaling)?;
            }
        }
        self.flush_touched_to_clock(basis, clock);
        let _ = self.step.budget.poll_clock(clock);
        if clock.is_frame_expired() {
            if budget_trust == BudgetTrust::DistrustOnExpiry
                || check != maintenance::Check::Every
                || state.costs().altered()
            {
                basis.distrust();
            }
            return Ok(super::StartOutcome::Budget);
        }
        Ok(super::StartOutcome::Started)
    }
}
