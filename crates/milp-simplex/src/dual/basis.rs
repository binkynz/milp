//! Dual-specific view and pricing synchronization over the shared [`crate::basis::Basis`].
//!
//! Coordinates dual steepest-edge and Devex weight management (`pricing::Pricing`), per-pivot
//! dual solves (`Pivoting`), initial/loaded/cut weight initialization (`load`, `cut`, `cuts`,
//! `cuts_as_rows`), and residual verification using shared factorization, workspace, fallback,
//! and maintenance buffers owned by [`crate::session::Session`].
//!
//! # References
//!
//! - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use milp_core::clock;

mod loading;

use crate::basis::{self, inverse, maintenance, recovery, workspace};
use crate::dual::{devex_weight as pricing_weight, pivot, pricing, trace};
use crate::factor::policy as factor_policy;
use crate::policy;
use crate::session;
use crate::state::domain;
use crate::{counter, scale, slot, state};

/// Borrowed coordinator pairing the shared [`basis::Basis`] with dual [`pricing::Pricing`].
pub(crate) struct DualBasis<'b> {
    pub(crate) shared: &'b mut basis::Basis,
    pub(crate) pricing: &'b mut pricing::Pricing,
}

impl<'b> DualBasis<'b> {
    pub(crate) fn new(
        shared: &'b mut basis::Basis,
        pricing: &'b mut pricing::Pricing,
    ) -> DualBasis<'b> {
        DualBasis { shared, pricing }
    }

    pub(crate) fn trust(&self) -> maintenance::Trust {
        self.shared.trust()
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.pricing.mark_unweighed();
    }

    pub(crate) fn distrust(&mut self) {
        self.shared.distrust();
    }

    pub(crate) fn distrust_from_trouble(&mut self) {
        self.shared.distrust_from_trouble();
    }

    pub(crate) fn workspace(&self) -> &workspace::Workspace {
        self.shared.workspace()
    }

    pub(crate) fn tolerances(&self) -> policy::SimplexPolicy {
        self.shared.tolerances()
    }

    pub(crate) fn feasible(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<bool, session::InvariantError> {
        Ok(self.leaving(state, allowance, |_| false)?.is_none())
    }

    pub(crate) fn mismatched(&mut self) -> inverse::Escalation {
        self.shared.mismatched()
    }

    pub(crate) fn inverse(&self) -> &inverse::Inverse {
        self.shared.inverse()
    }

    pub(crate) fn recovery(&self) -> &recovery::Recovery {
        self.shared.recovery()
    }

    pub(crate) fn recovery_mut(&mut self) -> &mut recovery::Recovery {
        self.shared.recovery_mut()
    }

    pub(crate) fn pivoting(&mut self) -> Pivoting<'_> {
        let pricing = self.shared.tolerances().pricing;
        Pivoting::new(
            &mut self.shared.inverse,
            &mut self.shared.workspace,
            self.pricing,
            &mut self.shared.maintenance.fallback,
            &mut self.shared.maintenance.trust,
            pricing,
        )
    }

    pub(crate) fn clear_shortlist(&mut self) {
        self.pricing.clear_shortlist();
    }

    pub(crate) fn leaving(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
        excluded: impl Fn(slot::Position) -> bool,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
        self.pricing.choose(state, allowance, excluded)
    }

    pub(crate) fn next_leaving(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<Next, session::InvariantError> {
        let retry_pos = self.shared.recovery.take_retry();
        if let Some(position) = retry_pos
            && let Some(leaving) = self.pricing.at(state, position, allowance)?
        {
            return Ok(Next::Leave {
                leaving,
                attempt: recovery::Attempt::Retry,
            });
        }

        let chosen = self.choose_filtered(state, allowance)?;
        if chosen.is_some()
            || !self.shared.recovery.blocked()
            || !self.shared.recovery.clear_tabu_once()
        {
            return Ok(Next::first(chosen));
        }
        self.pricing.clear_shortlist();

        Ok(Next::first(self.choose_filtered(state, allowance)?))
    }

    pub(crate) fn choose_filtered(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
        let recovery = &self.shared.recovery;
        self.pricing.choose(state, allowance, |position| {
            recovery.excludes(position) || state.rows().excludes(state.partition(), position)
        })
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<crate::basis::work::Work>, session::InvariantError> {
        self.shared
            .refactor(state, scaling, counters, self.pricing, reason, cancel)
    }

    pub(crate) fn refactor_start(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<crate::basis::work::Work>, session::InvariantError> {
        if self.pricing.weights().provenance() == pricing_weight::Provenance::Unweighed {
            self.shared.distrust();
            self.start_unweighed(state, scaling, counters, cancel)
        } else {
            self.refactor(state, scaling, counters, None, cancel)
        }
    }

    pub(crate) fn primal(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        let tracked = self.shared.primal(state, scaling, self.pricing)?;
        if !tracked || state.moved().is_empty() {
            return Ok(());
        }
        if state.moved().has_nonbasics() {
            self.pricing.touch(&[self.shared.workspace.flip()])?;
        }
        self.pricing.touch_moved(state)?;
        self.shared.maintenance.trust.updated();
        state.settle_moved();
        Ok(())
    }

    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<basis::verify::Restored, session::InvariantError> {
        self.shared.restore_carried(state, scaling)
    }

    pub(crate) fn reprice_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.shared.reprice_carried(state, scaling)
    }

    pub(crate) fn recompute_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.shared.recompute_duals(state, scaling)
    }

    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.shared.test_factor(state, scaling)
    }

    #[cfg(debug_assertions)]
    pub(crate) fn audit(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.shared.audit(state, scaling)
    }

    pub(crate) fn rebuild(
        &mut self,
        env: basis::verify::VerifyEnv<'_>,
        budget: &mut crate::basis::work::Budget,
        reason: factor_policy::Reason,
    ) -> Result<basis::verify::Verified, session::InvariantError> {
        self.shared.rebuild(env, self.pricing, budget, reason)
    }

    pub(crate) fn verify_duals(
        &mut self,
        env: basis::verify::VerifyEnv<'_>,
        budget: &mut crate::basis::work::Budget,
        reason: factor_policy::Reason,
    ) -> Result<basis::verify::Verified, session::InvariantError> {
        self.shared.verify_duals(env, self.pricing, budget, reason)
    }

    pub(crate) fn verify_duals_if_feasible(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<bool, session::InvariantError> {
        self.shared.verify_duals_if_feasible(state, scaling)
    }

    pub(crate) fn sample(
        &mut self,
        sample: &mut trace::Sample,
        pivots: u64,
    ) -> Result<(), session::InvariantError> {
        if self.shared.inverse.status() != inverse::Status::Factored {
            return Ok(());
        }
        sample.measure(
            &mut self.shared.inverse,
            self.pricing.weights().values(),
            pivots,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Next {
    Leave {
        leaving: pivot::Leaving,
        attempt: recovery::Attempt,
    },
    Stop,
}

impl Next {
    fn first(chosen: Option<pivot::Leaving>) -> Next {
        chosen.map_or(Next::Stop, |leaving| Next::Leave {
            leaving,
            attempt: recovery::Attempt::First,
        })
    }
}

/// Per-pivot solves for dual steepest-edge pricing.
pub(crate) struct Pivoting<'b> {
    inverse: &'b mut inverse::Inverse,
    workspace: &'b mut workspace::Workspace,
    pricing: &'b mut pricing::Pricing,
    fallback: &'b mut maintenance::Fallback,
    trust: &'b mut maintenance::Trust,
    tolerances: policy::PricingPolicy,
}

impl<'b> Pivoting<'b> {
    fn new(
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        fallback: &'b mut maintenance::Fallback,
        trust: &'b mut maintenance::Trust,
        tolerances: policy::PricingPolicy,
    ) -> Pivoting<'b> {
        Pivoting {
            inverse,
            workspace,
            pricing,
            fallback,
            trust,
            tolerances,
        }
    }

    pub(crate) fn btran(
        self,
        position: slot::Position,
    ) -> Result<pricing_weight::Refresh, session::InvariantError> {
        self.workspace.btran_unit(self.inverse, position)?;
        let touched = self.inverse.last_touched();
        self.pricing
            .refresh(position, self.workspace.rho(), touched, self.tolerances)
    }

    pub(crate) fn price_for_ratio(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        let before = self.workspace.priced_total();
        let reset_work = if self.pricing.mode() == pricing::Mode::Devex {
            self.workspace.price(scaling, state)?;
            self.pricing.check(
                position,
                state.partition(),
                self.workspace.row(),
                self.tolerances.devex_reset,
            )?
        } else {
            self.workspace.price_for_ratio(scaling, state)?;
            0
        };
        let price_work = self.workspace.priced_total().saturating_sub(before);
        let row_nnz = u64::try_from(self.workspace.row().count()).unwrap_or(u64::MAX);
        self.pricing.record_price(price_work, row_nnz, reset_work);
        Ok(())
    }

    pub(crate) fn renew(self) -> Result<crate::basis::work::Work, session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(crate::basis::work::Work::NONE);
        }
        self.pricing
            .renew(self.inverse, self.workspace, self.tolerances)
    }

    pub(crate) fn column(
        self,
        scaling: &scale::Scaling,
        position: slot::Position,
        entering: slot::Var,
    ) -> Result<f64, session::InvariantError> {
        self.workspace
            .ftran_entering(self.inverse, scaling, entering)?;
        self.pricing.record_entering(self.inverse.last_touched());

        self.workspace
            .column()
            .value(position)
            .ok_or(session::InvariantError {
                at: &"pivoting::column",
            })
    }

    pub(crate) fn update_columns(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), session::InvariantError> {
        let (tau_work, tau_nnz) = if self.pricing.mode() == pricing::Mode::Dse {
            self.workspace.ftran_tau(self.inverse)?;
            (
                self.inverse.last_touched(),
                u64::try_from(self.workspace.tau().count()).unwrap_or(u64::MAX),
            )
        } else {
            (0, 0)
        };
        self.workspace
            .ftran_flips(self.inverse, scaling, state, flips)?;
        let (flips_work, flips_nnz) = if flips.is_empty() {
            (0, 0)
        } else {
            (
                self.inverse.last_touched(),
                u64::try_from(self.workspace.flip().count()).unwrap_or(u64::MAX),
            )
        };
        self.pricing
            .record_update_columns(tau_work, tau_nnz, flips_work, flips_nnz);
        Ok(())
    }

    pub(crate) fn exchange(
        self,
        position: slot::Position,
        leaving: slot::Var,
        (entering, gain): (slot::Var, f64),
    ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
        self.fallback
            .changed(recovery::Change::new(position, entering));
        let alpha = self
            .workspace
            .column()
            .value(position)
            .ok_or(session::InvariantError {
                at: &"pivoting::exchange",
            })?;

        self.pricing.update(
            pricing_weight::Update::new(position, alpha),
            self.workspace.column(),
            self.workspace.tau(),
            self.tolerances,
        )?;
        self.pricing.exchanged(leaving, entering)?;
        self.pricing.pivoted(self.workspace.column().count(), gain);
        self.pricing
            .touch(&[self.workspace.column(), self.workspace.flip()])?;
        self.trust.updated();

        self.inverse.update(position)
    }

    pub(crate) fn ftran_column(
        self,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .ftran_entering(self.inverse, scaling, entering)
    }

    pub(crate) fn ftran_flip(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        var: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .ftran_flips(self.inverse, scaling, state, &[var])
    }

    pub(crate) fn pivot_row(
        self,
        scaling: &scale::Scaling,
        state: &state::State,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.workspace.btran_unit(self.inverse, position)?;
        self.workspace.price_indexed(scaling, state)
    }

    pub(crate) fn primal_exchange(
        self,
        position: slot::Position,
        entering: slot::Var,
    ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
        self.fallback
            .changed(recovery::Change::new(position, entering));
        self.pricing.mark_unweighed();
        self.trust.updated();

        self.inverse.update(position)
    }
}

#[cfg(test)]
mod tests {
    use crate::dual::basis;
    use crate::dual::pricing;
    use crate::{scale, session, slot, state};

    impl super::DualBasis<'_> {
        pub(crate) fn test_reweigh_within_budget(
            &mut self,
            rows: u32,
            work_budget: u64,
        ) -> Result<basis::pricing_weight::ReweighOutcome, session::InvariantError> {
            let floor = self.shared.tolerances().pricing.dse_weight_floor;
            self.pricing.reweigh_within_budget(
                0..rows,
                &mut self.shared.inverse,
                &mut self.shared.workspace,
                floor,
                Some(work_budget),
            )
        }

        pub(crate) fn reweigh_slot(
            &mut self,
            slot: u32,
        ) -> Result<crate::basis::work::Work, session::InvariantError> {
            let floor = self.shared.tolerances().pricing.dse_weight_floor;
            self.pricing.reweigh(
                slot..slot.saturating_add(1),
                &mut self.shared.inverse,
                &mut self.shared.workspace,
                floor,
            )
        }
    }

    impl super::Pivoting<'_> {
        pub(crate) fn price(
            self,
            scaling: &scale::Scaling,
            state: &state::State,
            position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            self.workspace.price(scaling, state)?;
            if self.pricing.mode() == pricing::Mode::Devex {
                let _ = self.pricing.check(
                    position,
                    state.partition(),
                    self.workspace.row(),
                    self.tolerances.devex_reset,
                )?;
            }
            Ok(())
        }
    }
}
