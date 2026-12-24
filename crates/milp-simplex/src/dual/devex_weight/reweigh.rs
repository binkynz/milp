//! Exact BTRAN norm computation, leaving-row refresh, and work-budgeted steepest-edge reweighing.

use std::ops::Range;

use milp_core::index::Key as _;

use crate::basis::{inverse, work, workspace};
use crate::dual::{pricing, tally};
use crate::policy;
use crate::session;
use crate::slot;
use crate::sparse::scattered;

impl super::Weights {
    // The leaving row's carried weight against ‖ρ_r‖², summed as `reweigh` sums it, so the two
    // give the same bits. Under steepest edge the exact weight replaces the carried one at once,
    // through the clamp, so a row that fails to pivot keeps it too and the update spreads it to
    // every other weight; severe underestimation (`carried < 0.25 * exact`) returns
    // `Refresh::Repick` so CHUZR can re-select a better leaving row. Under Devex the carried
    // weight is a reference weight and stays.
    pub(crate) fn refresh(
        &mut self,
        position: slot::Position,
        rho: &scattered::Scattered<slot::Row>,
        tolerances: policy::PricingPolicy,
    ) -> Result<(super::Refresh, super::WeightDrift), session::InvariantError> {
        let carried = self
            .values
            .get(position)
            .copied()
            .ok_or(session::InvariantError {
                at: &"weights::refresh",
            })?;
        let exact = super::Weights::norm_squared(rho);
        let estimate = tally::Estimate::of(carried, exact, tolerances);
        self.tally.refreshed(carried, exact, rho.count(), estimate);
        let drift = match estimate {
            tally::Estimate::Close => super::WeightDrift::Close,
            tally::Estimate::Low | tally::Estimate::High => super::WeightDrift::Drifted,
        };
        if self.mode() == pricing::Mode::Dse {
            let refreshed =
                tally::Clamp::new(tolerances.dse_weight_floor).weight(exact, &mut self.tally);
            *self
                .values
                .get_mut(position)
                .ok_or(session::InvariantError {
                    at: &"weights::refresh",
                })? = refreshed;
            if exact.is_finite()
                && carried < policy::WEIGHT_REPICK_RATIO * exact
                && refreshed > carried
            {
                return Ok((super::Refresh::Repick, drift));
            }
        }
        Ok((super::Refresh::Keep, drift))
    }

    // Weighs every position within `DSE_INIT_WORK_BUDGET` when steepest edge is recalled from Devex
    // weights; large bases whose full BTRAN sweep exceeds the budget keep finite carried weights
    // as `Provenance::Unweighed` and let per-pivot exact BTRAN refreshes refine them lazily.
    pub(crate) fn renew(
        &mut self,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        tolerances: policy::PricingPolicy,
    ) -> Result<work::Work, session::InvariantError> {
        if std::mem::take(&mut self.pending) == super::Pending::Reweigh {
            return match self.reweigh_within_budget(
                0..self.count(),
                inverse,
                workspace,
                tolerances.dse_weight_floor,
                Some(policy::DSE_INIT_WORK_BUDGET),
            )? {
                super::ReweighOutcome::Complete(work) => Ok(work),
                super::ReweighOutcome::BudgetExhausted(work) => {
                    if self.provenance == super::Provenance::Exact {
                        self.provenance = super::Provenance::Unweighed;
                        self.devex.adopt(super::Provenance::Unweighed, self.count());
                    }
                    Ok(work)
                }
            };
        }
        Ok(work::Work::NONE)
    }

    pub(crate) fn reweigh(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<work::Work, session::InvariantError> {
        match self.reweigh_within_budget(slots, inverse, workspace, floor, None)? {
            super::ReweighOutcome::Complete(work)
            | super::ReweighOutcome::BudgetExhausted(work) => Ok(work),
        }
    }

    // w_i = ‖e_iᵀB⁻¹‖², one BTRAN per position within an optional BTRAN work budget.
    pub(crate) fn reweigh_within_budget(
        &mut self,
        slots: Range<u32>,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
        work_budget: Option<u64>,
    ) -> Result<super::ReweighOutcome, session::InvariantError> {
        let total_rows = slots.end.saturating_sub(slots.start);
        if total_rows == 0 {
            return Ok(super::ReweighOutcome::Complete(work::Work::NONE));
        }
        if let Some(budget) = work_budget
            && policy::estimated_dse_init_work(total_rows, inverse.factor_nonzeros()) > budget
        {
            return Ok(super::ReweighOutcome::BudgetExhausted(work::Work::NONE));
        }

        let is_full = slots.start == 0 && slots.end == self.count();
        let mut spent = 0_u64;
        let mut done = 0_u32;
        for slot in slots {
            if let Some(budget) = work_budget
                && spent >= budget
            {
                self.provenance = super::Provenance::Unweighed;
                self.pending = super::Pending::Nothing;
                self.keys = super::Keys::Outdated;
                self.devex.adopt(super::Provenance::Unweighed, self.count());
                return Ok(super::ReweighOutcome::BudgetExhausted(work::Work::reweigh(
                    done,
                )));
            }
            self.weigh(slot::Position::from_slot(slot), inverse, workspace, floor)?;
            done = done.saturating_add(1);
            spent = spent.saturating_add(
                inverse
                    .last_touched()
                    .saturating_add(policy::DSE_INIT_CALL_OVERHEAD),
            );
        }

        self.keys = super::Keys::Outdated;
        if is_full {
            self.provenance = super::Provenance::Exact;
            self.devex.adopt(self.provenance, self.count());
        }
        Ok(super::ReweighOutcome::Complete(work::Work::reweigh(done)))
    }

    // The listed positions only, one BTRAN each, leaving where the weights came from as it was:
    // the positions a load's carried weights name as no longer estimating their norms.
    pub(crate) fn reweigh_listed(
        &mut self,
        positions: &[slot::Position],
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<work::Work, session::InvariantError> {
        let work = work::Work::reweigh(u32::try_from(positions.len()).unwrap_or(u32::MAX));
        self.keys = super::Keys::Outdated;

        for &position in positions {
            self.weigh(position, inverse, workspace, floor)?;
        }
        Ok(work)
    }

    fn norm_squared(rho: &scattered::Scattered<slot::Row>) -> f64 {
        rho.entries().map(|(_, value)| value * value).sum::<f64>()
    }

    fn weigh(
        &mut self,
        position: slot::Position,
        inverse: &mut inverse::Inverse,
        workspace: &mut workspace::Workspace,
        floor: f64,
    ) -> Result<(), session::InvariantError> {
        workspace.btran_unit(inverse, position)?;

        let weight = super::Weights::norm_squared(workspace.rho());
        let clamped = tally::Clamp::new(floor).weight(weight, &mut self.tally);
        *self
            .values
            .get_mut(position)
            .ok_or(session::InvariantError {
                at: &"weights::reweigh",
            })? = clamped;
        Ok(())
    }
}
