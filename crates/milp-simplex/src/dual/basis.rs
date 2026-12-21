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

use std::sync::atomic::AtomicBool;

use crate::basis::{self, inverse, maintenance, recovery, workspace};
use crate::dual::{devex_weight as pricing_weight, iteration, pivot, pricing, trace};
use crate::factor::{self, policy as factor_policy, route};
use crate::index::Key as _;
use crate::policy;
use crate::session::{self, rowset, snapshot};
use crate::state::domain;
use crate::{counter, scale, slot, state};

pub(crate) use crate::basis::{Restored, Verified};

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
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, session::InvariantError> {
        self.shared
            .refactor(state, scaling, counters, self.pricing, reason, cancel)
    }

    pub(crate) fn refactor_start(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, session::InvariantError> {
        if self.pricing.weights().provenance() == pricing_weight::Provenance::Unweighed {
            self.shared.distrust();
            self.start_unweighed(state, scaling, counters, cancel)
        } else {
            self.refactor(state, scaling, counters, None, cancel)
        }
    }

    fn reweigh_loaded_basis(
        &mut self,
        coverage: pricing::Coverage,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<iteration::Work, session::InvariantError> {
        let structurals = match state.partition().has_structurals(scaling.structurals()) {
            true => pricing::StructuralPresence::Present,
            false => pricing::StructuralPresence::Absent,
        };
        if coverage == pricing::Coverage::None && structurals == pricing::StructuralPresence::Absent
        {
            self.pricing.mark_exact();
        }
        let budget = (coverage == pricing::Coverage::None
            && structurals == pricing::StructuralPresence::Present)
            .then_some(policy::DSE_INIT_WORK_BUDGET);
        let floor = self.shared.tolerances().pricing.dse_weight_floor;
        match self.pricing.reweigh_within_budget(
            coverage.stale(scaling.rows(), structurals),
            &mut self.shared.inverse,
            &mut self.shared.workspace,
            floor,
            budget,
        )? {
            pricing_weight::ReweighOutcome::Complete(work) => Ok(work),
            pricing_weight::ReweighOutcome::BudgetExhausted(work) => {
                if coverage == pricing::Coverage::None && self.pricing.adaptive_devex_eligible() {
                    self.pricing.enter_devex_from_budget();
                }
                Ok(work)
            }
        }
    }

    fn start_unweighed(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, session::InvariantError> {
        let coverage = self.pricing.load(None);
        let Some(refactored) = self.refactor(state, scaling, counters, None, cancel)? else {
            return Ok(None);
        };
        let reweighed = self.reweigh_loaded_basis(coverage, state, scaling)?;

        Ok(Some(refactored.plus(reweighed)))
    }

    pub(crate) fn load(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&snapshot::Carried>,
    ) -> Result<iteration::Work, session::InvariantError> {
        self.shared.distrust_for_load();
        let coverage = self.pricing.load(carried);
        let Some(refactored) = self.refactor(
            state,
            scaling,
            counters,
            Some(factor_policy::Reason::Load),
            None,
        )?
        else {
            return Err(session::InvariantError {
                at: "dual_basis::load",
            });
        };
        let reweighed = self.reweigh_loaded_basis(coverage, state, scaling)?;
        let stale = carried.map_or(&[][..], snapshot::Carried::stale);
        if stale.is_empty() {
            return Ok(refactored.plus(reweighed));
        }
        let floor = self.shared.tolerances().pricing.dse_weight_floor;
        let relisted = self.pricing.reweigh_listed(
            stale,
            &mut self.shared.inverse,
            &mut self.shared.workspace,
            floor,
        )?;
        Ok(refactored.plus(reweighed).plus(relisted))
    }

    pub(crate) fn append(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
    ) -> Result<iteration::Work, session::InvariantError> {
        let factored = self.shared.inverse.status() == inverse::Status::Factored;
        self.shared.grow(scaling);
        let position = self.pricing.append(1.0);
        if !factored {
            return Ok(iteration::Work::NONE);
        }

        self.shared.distrust_for_cut();
        let Some(refactored) = self.refactor(
            state,
            scaling,
            counters,
            Some(factor_policy::Reason::Cut),
            None,
        )?
        else {
            return Err(session::InvariantError {
                at: "dual_basis::append",
            });
        };
        let slot = u32::try_from(position.slot()).map_err(|_| session::InvariantError {
            at: "dual_basis::append",
        })?;
        let floor = self.shared.tolerances().pricing.dse_weight_floor;
        let reweighed = self.pricing.reweigh(
            slot..slot.saturating_add(1),
            &mut self.shared.inverse,
            &mut self.shared.workspace,
            floor,
        )?;
        Ok(refactored.plus(reweighed))
    }

    pub(crate) fn extend(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        (count, nonzeros): (u32, u64),
        charge: rowset::Charge,
    ) -> Result<iteration::Work, session::InvariantError> {
        let passes = match charge {
            rowset::Charge::Batch => iteration::Work::entries(nonzeros),
            rowset::Charge::Rows => iteration::Work::NONE,
        };
        let factored = self.shared.inverse.status() == inverse::Status::Factored;
        self.shared.grow(scaling);
        let positions: Vec<slot::Position> = (0..count).map(|_| self.pricing.append(1.0)).collect();
        let (Some(&first), true) = (positions.first(), factored) else {
            return Ok(passes);
        };

        self.shared.distrust_for_cut();
        let owed = match charge {
            rowset::Charge::Batch => self.cuts_batch(state, scaling, counters, first, count)?,
            rowset::Charge::Rows => self.cuts_as_rows(state, scaling, counters, first, count)?,
        };
        Ok(owed.plus(passes))
    }

    fn cuts_batch(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        first: slot::Position,
        count: u32,
    ) -> Result<iteration::Work, session::InvariantError> {
        let Some(refactored) = self.refactor(
            state,
            scaling,
            counters,
            Some(factor_policy::Reason::Cut),
            None,
        )?
        else {
            return Err(session::InvariantError {
                at: "dual_basis::cuts_batch",
            });
        };
        let slot = u32::try_from(first.slot()).map_err(|_| session::InvariantError {
            at: "dual_basis::cuts_batch",
        })?;
        let floor = self.shared.tolerances().pricing.dse_weight_floor;
        let reweighed = self.pricing.reweigh(
            slot..slot.saturating_add(count),
            &mut self.shared.inverse,
            &mut self.shared.workspace,
            floor,
        )?;
        Ok(refactored.plus(reweighed))
    }

    fn cuts_as_rows(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        first: slot::Position,
        count: u32,
    ) -> Result<iteration::Work, session::InvariantError> {
        let missing = session::InvariantError {
            at: "dual_basis::cuts_as_rows",
        };
        let slot = u32::try_from(first.slot()).map_err(|_| missing)?;
        let before = scaling.rows().checked_sub(count).ok_or(missing)?;
        let last = slot.checked_add(count).and_then(|end| end.checked_sub(1));
        let (Some(last), true) = (last, before == slot) else {
            return Err(missing);
        };
        self.pricing.invalidate();
        self.shared.inverse.settle();

        let scanned = self.shared.inverse.scanned();
        let factorised = self.shared.factorise(
            state,
            scaling,
            counters,
            self.pricing,
            Some(factor_policy::Reason::Cut),
            None,
        )?;
        let (one, all) = (before as usize + 1, before as usize + count as usize + 1);
        let (scanned, later, saved) = match factorised {
            factor::Factorised::Complete => {
                state.refilled_over(one + 1..all);
                (scanned, count - 1, true)
            }
            factor::Factorised::Repaired { .. } if count > 1 => {
                state.refilled_over(one..all - 1);
                let scanned = self.shared.inverse.scanned();
                self.shared.factorise(
                    state,
                    scaling,
                    counters,
                    self.pricing,
                    Some(factor_policy::Reason::Cut),
                    None,
                )?;
                (scanned, count - 2, true)
            }
            factor::Factorised::Repaired { .. } => (scanned, 0, false),
            factor::Factorised::Cancelled => return Err(missing),
        };
        let each = self.shared.inverse.scanned().saturating_sub(scanned);
        self.shared
            .inverse
            .rescan(each.saturating_mul(u64::from(later)));
        self.shared.inverse.record_cut_refactors(later);
        for _ in 0..later {
            counters
                .rebuilds
                .refactored(Some(factor_policy::Reason::Cut));
        }

        let floor = self.shared.tolerances().pricing.dse_weight_floor;
        let mut owed = iteration::Work::NONE;
        for at in slot..=last {
            if at == last && saved {
                let (vals, tag) = basis::BasisPricing::weight_slice(self.pricing);
                self.shared
                    .maintenance
                    .fallback
                    .save(state.partition(), (vals, tag));
            }
            let rows = at.checked_add(1).ok_or(missing)?;
            self.shared.inverse.count_as(route::Extent::Leading(rows));
            let reweighed = self.pricing.reweigh(
                at..rows,
                &mut self.shared.inverse,
                &mut self.shared.workspace,
                floor,
            );
            self.shared.inverse.count_as(route::Extent::Whole);
            owed = owed.plus(iteration::Work::refactor(rows)).plus(reweighed?);
        }
        Ok(owed)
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
    ) -> Result<Restored, session::InvariantError> {
        self.shared.restore_carried(state, scaling)
    }

    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.shared.reprice(state, scaling)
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

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn audit(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.shared.audit(state, scaling)
    }

    pub(crate) fn rebuild(
        &mut self,
        env: basis::VerifyEnv<'_>,
        budget: &mut iteration::Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        self.shared.rebuild(env, self.pricing, budget, reason)
    }

    pub(crate) fn verify_duals(
        &mut self,
        env: basis::VerifyEnv<'_>,
        budget: &mut iteration::Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        self.shared.verify_duals(env, self.pricing, budget, reason)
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

    pub(crate) fn renew(self) -> Result<iteration::Work, session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(iteration::Work::NONE);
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
                at: "pivoting::column",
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
                at: "pivoting::exchange",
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
        _leaving: slot::Var,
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
    use super::{DualBasis, Pivoting};
    use crate::dual::basis::pricing_weight;
    use crate::dual::{iteration, pricing};
    use crate::{scale, session, slot, state};

    impl DualBasis<'_> {
        pub(crate) fn test_reweigh_within_budget(
            &mut self,
            rows: u32,
            work_budget: u64,
        ) -> Result<pricing_weight::ReweighOutcome, session::InvariantError> {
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
        ) -> Result<iteration::Work, session::InvariantError> {
            let floor = self.shared.tolerances().pricing.dse_weight_floor;
            self.pricing.reweigh(
                slot..slot.saturating_add(1),
                &mut self.shared.inverse,
                &mut self.shared.workspace,
                floor,
            )
        }
    }

    impl Pivoting<'_> {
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
