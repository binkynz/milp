//! Initial, loaded, and cut basis weight synchronization for [`super::DualBasis`].

use milp_core::clock;
use milp_core::index::Key as _;

use crate::basis::{self, inverse};
use crate::dual::{devex_weight as pricing_weight, pricing};
use crate::factor::{self, policy as factor_policy, route};
use crate::policy;
use crate::session::{self, rowset, snapshot};
use crate::{counter, scale, slot, state};

impl<'b> super::DualBasis<'b> {
    pub(super) fn reweigh_loaded_basis(
        &mut self,
        coverage: pricing::Coverage,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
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

    pub(super) fn start_unweighed(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&clock::CancelToken>,
    ) -> Result<Option<crate::basis::work::Work>, session::InvariantError> {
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
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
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
                at: &"dual_basis::load",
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
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
        let factored = self.shared.inverse.status() == inverse::Status::Factored;
        self.shared.grow(scaling);
        let position = self.pricing.append(1.0);
        if !factored {
            return Ok(crate::basis::work::Work::NONE);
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
                at: &"dual_basis::append",
            });
        };
        let slot = u32::try_from(position.slot()).map_err(|_| session::InvariantError {
            at: &"dual_basis::append",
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
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
        let passes = match charge {
            rowset::Charge::Batch => crate::basis::work::Work::entries(nonzeros),
            rowset::Charge::Rows => crate::basis::work::Work::NONE,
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
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
        let Some(refactored) = self.refactor(
            state,
            scaling,
            counters,
            Some(factor_policy::Reason::Cut),
            None,
        )?
        else {
            return Err(session::InvariantError {
                at: &"dual_basis::cuts_batch",
            });
        };
        let slot = u32::try_from(first.slot()).map_err(|_| session::InvariantError {
            at: &"dual_basis::cuts_batch",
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
    ) -> Result<crate::basis::work::Work, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"dual_basis::cuts_as_rows",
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
        let mut owed = crate::basis::work::Work::NONE;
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
            owed = owed
                .plus(crate::basis::work::Work::refactor(rows))
                .plus(reweighed?);
        }
        Ok(owed)
    }
}
