//! Keep the factored basis, solve workspace, pricing, recomputation, trust, and singular-refactorisation fallback in lockstep across every basis change and backtrack, because a deterministic engine would replay into the same singular basis without making the first change tabu.

use std::sync::atomic::AtomicBool;

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::{
    basis_fallback as fallback, basis_pivoting as pivoting, basis_verification as verification,
    inverse, iteration, pivot, pricing, pricing_weight, recompute, trace, trust, workspace,
};
use crate::engine::{self, basis, cut, settings, tolerance};
use crate::factor::policy;
use crate::state::{
    self, {domain, primal},
};
use crate::{scale, slot, solve};

// Everything keyed by basis position: the factored basis, the vectors solved against it, the
// steepest-edge weights, the from-scratch recomputation that keeps x, y and d honest, how far
// they can be trusted without it, and the last basis that factorised cleanly to go back to. They
// change together on every basis change and every refactorisation.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Basis {
    inverse: inverse::Inverse,
    workspace: workspace::Workspace,
    pricing: pricing::Pricing,
    recompute: recompute::Recompute,
    fallback: fallback::Fallback,
    trust: trust::Trust,
    tolerances: tolerance::Tolerances,
    #[cfg(any(test, debug_assertions))]
    audit: trace::Audit,
}

impl Basis {
    pub(crate) fn new(
        scaling: &scale::Scaling,
        tolerances: tolerance::Tolerances,
        factoring: (settings::Hypersparsity, settings::Trigger),
        (devex, chuzr): (settings::Devex, settings::Chuzr),
    ) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, &tolerances.pivoting, factoring),
            workspace: workspace::Workspace::with_wide_aspect_ratio(
                scaling,
                tolerances.pricing.wide_aspect_ratio,
            ),
            pricing: pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (devex, chuzr),
                tolerances.pricing.wide_aspect_ratio,
            ),
            recompute: recompute::Recompute::new(scaling.rows()),
            fallback: fallback::Fallback::Empty,
            trust: trust::Trust::new(tolerances.acceptance.drift),
            tolerances,
            #[cfg(any(test, debug_assertions))]
            audit: trace::Audit::new(scaling.rows()),
        }
    }

    // Back to a held basis, into the buffers already here; the work vectors are scratch.
    pub(crate) fn resume(&mut self, held: &Basis) {
        self.inverse.resume(&held.inverse);
        self.pricing.clone_from(&held.pricing);
        self.fallback.clone_from(&held.fallback);
        self.trust.resume(&held.trust);
        self.tolerances = held.tolerances;
    }

    // An engine rebuilt on fewer rows keeps the old one's factor schedule and pivoting ladder.
    pub(crate) fn carry(&mut self, old: &Basis) {
        self.inverse.carry(&old.inverse);
    }

    pub(crate) fn crossover_snapshot(&self) -> crate::engine::crossover::EngineSnapshot {
        crate::engine::crossover::EngineSnapshot::new(
            self.inverse.route_snapshot(),
            self.pricing.crossover_snapshot(),
        )
    }

    pub(crate) fn restore_crossover(
        &mut self,
        snapshot: &crate::engine::crossover::EngineSnapshot,
    ) {
        self.inverse.restore_route(snapshot.route());
        self.pricing.restore_crossover(snapshot.pricing());
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Basis) -> bool {
        self.inverse.resumes_as(&other.inverse)
            && (&self.pricing, &self.fallback, self.trust, self.tolerances)
                == (
                    &other.pricing,
                    &other.fallback,
                    other.trust,
                    other.tolerances,
                )
    }

    // The infeasibility list carries over from the last solve: whatever moved x_B since either
    // listed what it moved or made the list stale.
    pub(crate) fn begin(&mut self) {
        self.inverse.begin();
        self.trust.begin();
    }

    pub(crate) fn trust(&self) -> trust::Trust {
        self.trust
    }

    pub(crate) fn mark_unweighed(&mut self) {
        self.pricing.mark_unweighed();
    }

    pub(crate) fn distrust(&mut self) {
        self.trust.distrust();
    }

    pub(crate) fn priced(&mut self) {
        self.trust.priced();
    }

    pub(crate) fn workspace(&self) -> &workspace::Workspace {
        &self.workspace
    }

    pub(crate) fn workspace_mut(&mut self) -> &mut workspace::Workspace {
        &mut self.workspace
    }

    pub(crate) fn pricing(&self) -> &pricing::Pricing {
        &self.pricing
    }

    #[cfg(test)]
    pub(crate) fn pricing_mut(&mut self) -> &mut pricing::Pricing {
        &mut self.pricing
    }

    pub(crate) fn tolerances(&self) -> tolerance::Tolerances {
        self.tolerances
    }

    pub(crate) fn feasible(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<bool, engine::InvariantError> {
        Ok(self.leaving(state, allowance, |_| false)?.is_none())
    }

    // The rows CHUZR lists were found under another primal tolerance.
    pub(crate) fn relist(&mut self) {
        self.pricing.invalidate();
    }

    // Recalls exact steepest-edge weights and bars adaptive Devex switches during strict recovery.
    pub(crate) fn recall_devex(&mut self) {
        self.pricing.recall_for_recovery();
    }

    pub(crate) fn mismatched(&mut self) -> inverse::Escalation {
        self.inverse.mismatched()
    }

    pub(crate) fn inverse(&self) -> &inverse::Inverse {
        &self.inverse
    }

    pub(crate) fn inverse_mut(&mut self) -> &mut inverse::Inverse {
        &mut self.inverse
    }

    pub(crate) fn pivoting(&mut self) -> pivoting::Pivoting<'_> {
        pivoting::Pivoting::new(
            &mut self.inverse,
            &mut self.workspace,
            &mut self.pricing,
            &mut self.fallback,
            &mut self.trust,
            self.tolerances.pricing,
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
    ) -> Result<Option<pivot::Leaving>, engine::InvariantError> {
        self.pricing.choose(state, allowance, excluded)
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        reason: Option<policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, engine::InvariantError> {
        self.trust.distrust();

        self.verification()
            .refactor(state, scaling, counters, reason, cancel)
    }

    pub(crate) fn refactor_start(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, engine::InvariantError> {
        if self.pricing.weights().provenance() == pricing_weight::Provenance::Unweighed {
            self.trust.distrust();
            self.verification()
                .start_unweighed(state, scaling, counters, cancel)
        } else {
            self.refactor(state, scaling, counters, None, cancel)
        }
    }

    pub(crate) fn load(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        carried: Option<&basis::Carried>,
    ) -> Result<iteration::Work, engine::InvariantError> {
        self.trust.distrust();

        self.verification().load(state, scaling, counters, carried)
    }

    // A row appended to the model, whose logical takes a new basic position. An unfactored
    // basis is still the slack basis, whose weights are exactly 1; its first solve factorises
    // it, as it does when the refactorisation here fails.
    pub(crate) fn append(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::with_wide_aspect_ratio(
            scaling,
            self.tolerances.pricing.wide_aspect_ratio,
        );
        self.recompute.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = trace::Audit::new(scaling.rows());
        }
        let position = self.pricing.append(1.0);
        if !factored {
            return Ok(iteration::Work::NONE);
        }

        self.trust.distrust();
        self.verification().cut(state, scaling, counters, position)
    }

    // A batch of `count` rows with `nonzeros` entries appended to the model, whose logicals take
    // new basic positions after every other: one refactorisation and those positions' exact
    // weights, and the batch's passes over its entries. The weights already there stay valid,
    // since B⁻¹ keeps every old row when the new logicals are basic. Under `Charge::Rows` it owes
    // what `append` on each row in turn would: nothing on an unfactored basis, and no passes.
    pub(crate) fn extend(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        (count, nonzeros): (u32, u64),
        charge: cut::Charge,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let passes = match charge {
            cut::Charge::Batch => iteration::Work::entries(nonzeros),
            cut::Charge::Rows => iteration::Work::NONE,
        };
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::with_wide_aspect_ratio(
            scaling,
            self.tolerances.pricing.wide_aspect_ratio,
        );
        self.recompute.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = trace::Audit::new(scaling.rows());
        }
        let positions: Vec<slot::Position> = (0..count).map(|_| self.pricing.append(1.0)).collect();
        let (Some(&first), true) = (positions.first(), factored) else {
            return Ok(passes);
        };

        self.trust.distrust();
        let mut verification = self.verification();
        let owed = match charge {
            cut::Charge::Batch => verification.cuts(state, scaling, counters, first, count)?,
            cut::Charge::Rows => {
                verification.cuts_as_rows(state, scaling, counters, first, count)?
            }
        };
        Ok(owed.plus(passes))
    }

    // x_B in line with the nonbasics again. While the state has recorded every move since x_B
    // last was, one solve over the net-moved nonbasics updates it and lists the rows it changed,
    // and basics whose own boxes changed are listed without an FTRAN; otherwise x_B is recomputed
    // and every row is looked at again.
    pub(crate) fn primal(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), engine::InvariantError> {
        if state.moved().tracking() != primal::Tracking::Tracked {
            self.pricing.invalidate();
            return self.recompute.primal(&mut self.inverse, scaling, state);
        }
        if state.moved().is_empty() {
            return Ok(());
        }

        if state.moved().has_nonbasics() {
            self.workspace
                .ftran_moved(&mut self.inverse, scaling, state)?;
            state.placement().follow(self.workspace.flip())?;
            self.pricing.touch(&[self.workspace.flip()])?;
        }
        self.pricing.touch_moved(state)?;
        self.trust.updated();
        state.settle_moved();
        Ok(())
    }

    // Restores altered working costs back to true costs incrementally when no basic cost was
    // altered, leaving y bit-for-bit identical and recomputing each altered nonbasic's reduced
    // cost directly from y; falls back to full `reprice` if any altered variable is basic or any
    // value is not finite.
    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<Restored, engine::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(Restored::Fallback);
        }

        self.recompute
            .restore_carried(state, scaling, self.tolerances.feasibility.dual)
    }

    // y and d under the working costs, with every nonbasic their sign leaves dual infeasible
    // flipped to the bound it selects; x_B follows the flips at the next update.
    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), engine::InvariantError> {
        self.recompute
            .reprice(&mut self.inverse, scaling, state, &self.tolerances)
    }

    pub(crate) fn recompute_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<recompute::Residual, engine::InvariantError> {
        self.recompute.duals(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.feasibility.dual,
        )
    }

    // The sampled solve-error test, which a factor that passed one and has not changed since
    // passes without solving.
    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<recompute::Residual, engine::InvariantError> {
        self.recompute.solve_error(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.acceptance.solve_error,
        )
    }

    #[cfg(any(test, debug_assertions))]
    pub(crate) fn audit(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), engine::InvariantError> {
        self.audit.carried(
            &mut self.inverse,
            &mut self.recompute,
            scaling,
            state,
            &self.tolerances,
        )
    }

    pub(crate) fn rebuild(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, engine::InvariantError> {
        counters.rebuilds.rebuilt(reason);

        self.verify(state, scaling, counters, budget, reason, cancel)
    }

    pub(crate) fn verify(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, engine::InvariantError> {
        let verified = self
            .verification()
            .verify(state, scaling, counters, budget, reason, cancel)?;

        self.trust.verified(verified);
        Ok(verified)
    }

    // Dual-only re-verification right after a clean full check on this factor and restoring true
    // costs: skips recomputing x and its residual when no nonbasic flips.
    pub(crate) fn verify_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, engine::InvariantError> {
        let verified = self
            .verification()
            .verify_duals(state, scaling, counters, budget, reason, cancel)?;

        self.trust.verified(verified);
        Ok(verified)
    }

    // The work done since the last call: the factor's solves and factorisations, PRICE, CHUZR
    // and the recomputations.
    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        let mut touched = self.inverse.take_touched();
        touched.linear.price = self.workspace.take_priced();
        touched.linear.chuzr = self.pricing.take_examined();
        touched.passes.recomputed = self.recompute.take_passed();
        touched
    }

    // The diagnostics the factor and pricing recorded since the last call.
    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.inverse.drain_into(diagnostics);
        self.pricing.drain_into(diagnostics);
    }

    // The exact weights of the positions the sample picks after pivot number `pivots`, while the
    // factor is current.
    pub(crate) fn sample(
        &mut self,
        sample: &mut trace::Sample,
        pivots: u64,
    ) -> Result<(), engine::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(());
        }
        sample.measure(&mut self.inverse, self.pricing.weights().values(), pivots)
    }

    #[cfg(test)]
    pub(crate) fn reweigh_slot(
        &mut self,
        slot: u32,
    ) -> Result<iteration::Work, engine::InvariantError> {
        self.pricing.reweigh(
            slot..slot.saturating_add(1),
            &mut self.inverse,
            &mut self.workspace,
            self.tolerances.pricing.dse_weight_floor,
        )
    }

    fn verification(&mut self) -> verification::Verification<'_> {
        verification::Verification::new(
            &mut self.inverse,
            &mut self.workspace,
            &mut self.pricing,
            &mut self.recompute,
            &mut self.fallback,
            self.trust.check(),
            self.tolerances,
        )
    }
}

// What a rebuild found: an iterate to carry on from, recomputed on a basis that may have moved or
// carried across a fresh factor of the same basis, or the numerical trouble that ends the solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verified {
    Trusted(Moved),
    Carried,
    Trouble(solve::Trouble),
    Cancelled,
}

// How a rebuild changed the basis other than by a pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moved {
    // Checked on the factor as it stood.
    Kept,
    // Refactorised, the basis as it was.
    Refactored,
    // Refactorised singular, and repaired with logicals in place of the dependent columns.
    Repaired,
    // Back at the last clean basis, which the change it names led away from.
    Backtracked(pivot::Change),
}

impl Moved {
    pub(crate) fn then(self, later: Moved) -> Moved {
        match (self, later) {
            (Moved::Backtracked(change), _) | (_, Moved::Backtracked(change)) => {
                Moved::Backtracked(change)
            }
            (Moved::Repaired, _) | (_, Moved::Repaired) => Moved::Repaired,
            (Moved::Refactored, _) | (_, Moved::Refactored) => Moved::Refactored,
            (Moved::Kept, Moved::Kept) => Moved::Kept,
        }
    }
}

// Whether altered working costs were restored incrementally on the carried iterate, or must fall
// back to a full from-scratch reprice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Restored {
    Carried,
    Fallback,
}
