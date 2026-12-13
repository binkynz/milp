//! Keep the factored basis, solve workspace, pricing, recomputation, trust, and singular-refactorisation fallback in lockstep across every basis change and backtrack, because a deterministic engine would replay into the same singular basis without making the first change tabu.

use std::sync::atomic::AtomicBool;

use crate::counter::{self, diagnostics as counter_diag};
use crate::dual::devex::weight as pricing_weight;
use crate::dual::iteration::{self, pivot};
use crate::dual::pricing;
use crate::dual::trace;
use crate::dual::workspace;
use crate::factor::policy as factor_policy;
use crate::policy;
use crate::session::{self, basis, rowset::cut};
use crate::state::{
    self,
    {domain, partition::primal},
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
    tolerances: policy::SimplexPolicy,
    #[cfg(any(test, debug_assertions))]
    audit: trace::Audit,
}

impl Basis {
    pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, policy),
            workspace: workspace::Workspace::new(scaling),
            pricing: pricing::Pricing::new(
                (scaling.rows(), scaling.structurals()),
                (policy.pricing.devex, policy.pricing.chuzr),
            ),
            recompute: recompute::Recompute::new(scaling.rows()),
            fallback: fallback::Fallback::Empty,
            trust: trust::Trust::new(policy.acceptance.drift),
            tolerances: policy,
            #[cfg(any(test, debug_assertions))]
            audit: trace::Audit::new(scaling.rows()),
        }
    }

    // Back to a held basis, into the buffers already here; the work vectors are scratch.
    // The entries `resume` copies from a basis like this one, and a hold copies with the rest: the
    // factor and the pricing.
    pub(crate) fn footprint(&self) -> u64 {
        self.inverse
            .footprint()
            .saturating_add(self.pricing.footprint())
    }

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

    pub(crate) fn crossover_snapshot(&self) -> crate::session::basis::crossover::CrossoverSnapshot {
        crate::session::basis::crossover::CrossoverSnapshot::new(
            self.inverse.route_snapshot(),
            self.pricing.crossover_snapshot(),
        )
    }

    pub(crate) fn restore_crossover(
        &mut self,
        snapshot: &crate::session::basis::crossover::CrossoverSnapshot,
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

    pub(crate) fn tolerances(&self) -> policy::SimplexPolicy {
        self.tolerances
    }

    pub(crate) fn feasible(
        &mut self,
        state: &state::State,
        allowance: domain::Allowance,
    ) -> Result<bool, session::InvariantError> {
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
    ) -> Result<Option<pivot::Leaving>, session::InvariantError> {
        self.pricing.choose(state, allowance, excluded)
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, session::InvariantError> {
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
    ) -> Result<Option<iteration::Work>, session::InvariantError> {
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
    ) -> Result<iteration::Work, session::InvariantError> {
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
    ) -> Result<iteration::Work, session::InvariantError> {
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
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
    ) -> Result<iteration::Work, session::InvariantError> {
        let passes = match charge {
            cut::Charge::Batch => iteration::Work::entries(nonzeros),
            cut::Charge::Rows => iteration::Work::NONE,
        };
        let factored = self.inverse.status() == inverse::Status::Factored;
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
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
    ) -> Result<(), session::InvariantError> {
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
    ) -> Result<Restored, session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(Restored::Fallback);
        }

        self.recompute
            .restore_carried(state, scaling, self.tolerances.numerical.feasibility.dual)
    }

    // y and d under the working costs, with every nonbasic their sign leaves dual infeasible
    // flipped to the bound it selects; x_B follows the flips at the next update.
    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.recompute
            .reprice(&mut self.inverse, scaling, state, &self.tolerances)
    }

    pub(crate) fn recompute_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<recompute::Residual, session::InvariantError> {
        self.recompute.duals(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.numerical.feasibility.dual,
        )
    }

    // The sampled solve-error test, which a factor that passed one and has not changed since
    // passes without solving.
    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<recompute::Residual, session::InvariantError> {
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
    ) -> Result<(), session::InvariantError> {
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
        reason: factor_policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, session::InvariantError> {
        counters.rebuilds.rebuilt(reason);

        self.verify(state, scaling, counters, budget, reason, cancel)
    }

    pub(crate) fn verify(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        budget: &mut iteration::Budget,
        reason: factor_policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, session::InvariantError> {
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
        reason: factor_policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<Verified, session::InvariantError> {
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

    pub(crate) fn take_clock_work_deltas(&mut self) -> counter::ClockWorkDeltas {
        let (factor, eliminated, replaced) = self.inverse.take_clock_work_deltas();
        let (dse_update, refresh, devex) = self.pricing.take_clock_work_deltas();
        counter::ClockWorkDeltas {
            factor,
            eliminated,
            replaced,
            dse_update,
            refresh,
            devex,
            ..counter::ClockWorkDeltas::default()
        }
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
    ) -> Result<(), session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(());
        }
        sample.measure(&mut self.inverse, self.pricing.weights().values(), pivots)
    }

    #[cfg(test)]
    pub(crate) fn reweigh_slot(
        &mut self,
        slot: u32,
    ) -> Result<iteration::Work, session::InvariantError> {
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

/// Per-pivot solves for dual steepest-edge pricing.
///
/// The tau solve is skipped under Devex; the Devex framework check and leaving-row weight refresh and error estimate are wired here; work counted by purpose.
///
/// # References
///
/// - John J. Forrest, Donald Goldfarb (1992). Steepest-edge simplex algorithms for linear programming. Mathematical Programming 57(1-3):341-374.
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
pub(crate) mod pivoting {
    use crate::dual::basis::{fallback, inverse, trust};
    use crate::dual::devex::weight;
    use crate::dual::iteration::{self, pivot};
    use crate::dual::{pricing, workspace};
    use crate::factor::policy as factor_policy;
    use crate::{policy, scale, session, slot, state};

    // One pivot's work on the factored basis: the pivot row, the entering column, the columns the
    // weight update and the flips need, and the exchange that ends it.
    pub(crate) struct Pivoting<'b> {
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        fallback: &'b mut fallback::Fallback,
        trust: &'b mut trust::Trust,
        tolerances: policy::PricingPolicy,
    }

    impl<'b> Pivoting<'b> {
        pub(super) fn new(
            inverse: &'b mut inverse::Inverse,
            workspace: &'b mut workspace::Workspace,
            pricing: &'b mut pricing::Pricing,
            fallback: &'b mut fallback::Fallback,
            trust: &'b mut trust::Trust,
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

        // BTRAN for ρ_r, and the leaving row's carried weight measured against ‖ρ_r‖² and refreshed
        // under steepest edge.
        pub(crate) fn btran(
            self,
            position: slot::Position,
        ) -> Result<weight::Refresh, session::InvariantError> {
            self.workspace.btran_unit(self.inverse, position)?;
            let touched = self.inverse.last_touched();
            self.pricing
                .refresh(position, self.workspace.rho(), touched, self.tolerances)
        }

        // PRICE for the pivot row α_r from the ρ_r of the last BTRAN, against which Devex weights
        // check the leaving row's, leaving `workspace.row()` tidy.
        #[cfg(test)]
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

        // PRICE for the pivot row α_r when the caller immediately passes `workspace.row_mut()` to the
        // ratio test. Under steepest edge, leaves dense row-wise output untidy so `choose_mut` can
        // fuse tidying with breakpoint collection.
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

        // Weighs every position afresh where a recall left it due, before CHUZR reads the weights,
        // while the factor is current.
        pub(crate) fn renew(self) -> Result<iteration::Work, session::InvariantError> {
            if self.inverse.status() != inverse::Status::Factored {
                return Ok(iteration::Work::NONE);
            }
            self.pricing
                .renew(self.inverse, self.workspace, self.tolerances)
        }

        // FTRAN for α_q; returns α_q[r], the pivot as the fresh solve computes it.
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

        // τ for the weight update, which Devex weights do without, and the combined column of the
        // flips.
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

        // The weights and the factor after `entering` takes `position` from `leaving`, with the dual
        // objective gain the work account weighs.
        pub(crate) fn exchange(
            self,
            position: slot::Position,
            leaving: slot::Var,
            (entering, gain): (slot::Var, f64),
        ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
            self.fallback
                .changed(pivot::Change::new(position, entering));
            let alpha = self
                .workspace
                .column()
                .value(position)
                .ok_or(session::InvariantError {
                    at: "pivoting::exchange",
                })?;

            self.pricing.update(
                weight::Update::new(position, alpha),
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
                .changed(pivot::Change::new(position, entering));
            self.pricing.mark_unweighed();
            self.trust.updated();

            self.inverse.update(position)
        }
    }
}

/// Keep the last clean refactorisation's basis and weights in a shared snapshot that updates in place when unshared, avoiding repeated allocations across refactorisations while remaining cheap to hold.
mod fallback {
    use std::sync::Arc;

    use crate::dual::devex::weight;
    use crate::dual::iteration::pivot;
    use crate::dual::pricing;
    use crate::session;
    use crate::state::{self, partition};

    // The basis of the last refactorisation that needed no repair, and the first basis change made
    // after it. A singular refactorisation goes back to it with that change forbidden: the
    // iterations are deterministic, so without it the same pivots would replay into the same
    // singular basis. Shared, so that a hold copies it for free: only a factorisation replaces it.
    #[derive(Clone, Debug, PartialEq)]
    pub(super) enum Fallback {
        Empty,
        // Saved, and not left yet: going back would rebuild the same singular basis.
        Saved(Arc<Saved>),
        Left(Arc<Saved>, pivot::Change),
    }

    impl Fallback {
        pub(super) fn save(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
            let mut reused = match std::mem::replace(self, Fallback::Empty) {
                Fallback::Saved(arc) | Fallback::Left(arc, _) => Some(arc),
                Fallback::Empty => None,
            };
            if let Some(arc) = reused.as_mut()
                && let Some(saved) = Arc::get_mut(arc)
            {
                saved.update(partition, weights);
                if let Some(arc) = reused {
                    *self = Fallback::Saved(arc);
                }
                return;
            }
            *self = Fallback::Saved(Arc::new(Saved::new(partition, weights)));
        }

        pub(super) fn changed(&mut self, change: pivot::Change) {
            *self = match std::mem::replace(self, Fallback::Empty) {
                Fallback::Saved(saved) => Fallback::Left(saved, change),
                kept @ (Fallback::Empty | Fallback::Left(..)) => kept,
            };
        }

        pub(super) fn take(&mut self) -> Option<(Saved, pivot::Change)> {
            match std::mem::replace(self, Fallback::Empty) {
                Fallback::Left(saved, change) => Some((Arc::unwrap_or_clone(saved), change)),
                Fallback::Empty | Fallback::Saved(_) => None,
            }
        }
    }

    // A basis that factorised without repair, with its weights and where they came from.
    #[derive(Clone, Debug, PartialEq)]
    pub(super) struct Saved {
        partition: partition::Partition,
        weights: Vec<f64>,
        provenance: weight::Provenance,
    }

    impl Saved {
        fn new(partition: &partition::Partition, weights: &weight::Weights) -> Saved {
            Saved {
                partition: partition.clone(),
                weights: weights.values().to_vec(),
                provenance: weights.provenance(),
            }
        }

        fn update(&mut self, partition: &partition::Partition, weights: &weight::Weights) {
            self.partition.clone_from(partition);
            self.weights.clear();
            self.weights.extend_from_slice(weights.values());
            self.provenance = weights.provenance();
        }

        // Puts the iterate back on this basis and its weights; the factor is the caller's to rebuild.
        pub(super) fn restore(
            self,
            state: &mut state::State,
            pricing: &mut pricing::Pricing,
        ) -> Result<(), session::InvariantError> {
            state.placement().restore(self.partition)?;
            pricing.restore((&self.weights, self.provenance))
        }
    }

    #[cfg(test)]
    mod tests {
        use std::sync::Arc;

        use super as fallback;
        use crate::dual::devex::weight;
        use crate::dual::iteration::pivot;
        use crate::dual::pricing;
        use crate::index::Key as _;
        use crate::slot;
        use crate::state::partition;

        #[test]
        fn save_reuses_unique_snapshot_and_isolates_shared_hold() {
            let mut p1 = partition::Partition::slack(3, 2);
            let mut p2 = p1.clone();
            p2.exchange(
                slot::Position::from_slot(0),
                slot::Var::from_slot(0),
                partition::Status::Lower,
            )
            .unwrap();
            let w1 = weight::Weights::new((2, 3), pricing::Mode::Dse);
            let mut w2 = weight::Weights::new((2, 3), pricing::Mode::Dse);
            w2.mark_unweighed();

            let mut fb = fallback::Fallback::Empty;
            fb.save(&p1, &w1);
            let ptr_before = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            let change = pivot::Change::new(slot::Position::from_slot(0), slot::Var::from_slot(0));
            fb.changed(change);

            // Unshared: `save` reuses the same Arc allocation in place.
            fb.save(&p2, &w2);
            let ptr_reused = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            assert_eq!(ptr_before, ptr_reused);

            // Shared (held): `save` allocates a fresh snapshot and leaves the held snapshot untouched.
            let held = fb.clone();
            p1.exchange(
                slot::Position::from_slot(1),
                slot::Var::from_slot(1),
                partition::Status::Upper,
            )
            .unwrap();
            fb.save(&p1, &w1);
            let ptr_fresh = match &fb {
                fallback::Fallback::Saved(arc) => Arc::as_ptr(arc),
                _ => panic!("expected saved"),
            };
            assert_ne!(ptr_reused, ptr_fresh);
            assert_ne!(fb, held);
        }
    }
}

/// Refactorise-and-check with logical repair of a singular basis. Refactorise a batch of appended rows once while owing, counting and saving what appending them one at a time would, because a caller that prices the engine's counters keeps its path and saves only the refactorisations.
///
/// Typed rebuild reasons, verification on the current factor before refactorising (including dual-only verification after cost restoration that preserves CHUZR when no nonbasic flips), a sampled all-ones solve-error test with a cache, and batch-cut rowwise charging (`Rowwise`).
///
/// # References
///
/// - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
mod verification {
    use std::sync::atomic::AtomicBool;

    use crate::dual::basis::{self, fallback, inverse, recompute, trust};
    use crate::dual::iteration::{self, pivot};
    use crate::dual::{pricing, workspace};
    use crate::factor::{self, policy as factor_policy, route};
    use crate::index::Key as _;
    use crate::{counter, policy, scale, session, slot, solve, state};

    // Rebuilding the factored basis and deciding whether the iterate on it can be trusted: the
    // refactorisation, the checks after it, the way back from a singular basis, and the
    // refactorisations outside the iterations, for a snapshot's basis or an appended row.
    pub(crate) struct Verification<'b> {
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        recompute: &'b mut recompute::Recompute,
        fallback: &'b mut fallback::Fallback,
        check: trust::Check,
        tolerances: policy::SimplexPolicy,
    }

    impl<'b> Verification<'b> {
        pub(super) fn new(
            inverse: &'b mut inverse::Inverse,
            workspace: &'b mut workspace::Workspace,
            pricing: &'b mut pricing::Pricing,
            recompute: &'b mut recompute::Recompute,
            fallback: &'b mut fallback::Fallback,
            check: trust::Check,
            tolerances: policy::SimplexPolicy,
        ) -> Verification<'b> {
            Verification {
                inverse,
                workspace,
                pricing,
                recompute,
                fallback,
                check,
                tolerances,
            }
        }

        pub(crate) fn refactor(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            reason: Option<factor_policy::Reason>,
            cancel: Option<&AtomicBool>,
        ) -> Result<Option<iteration::Work>, session::InvariantError> {
            self.pricing.invalidate();
            self.inverse.settle();

            if self.factorise(state, scaling, counters, reason, cancel)?
                == factor::Factorised::Cancelled
            {
                return Ok(None);
            }
            Ok(Some(iteration::Work::refactor(scaling.rows())))
        }

        // Factorise an unweighed starting (e.g. crashed) basis and weigh every row when factor
        // nonzeros fit inside the work budget to match `Verification::load` without carried weights.
        pub(crate) fn start_unweighed(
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
            let structurals = match state.partition().has_structurals(scaling.structurals()) {
                true => pricing::StructuralPresence::Present,
                false => pricing::StructuralPresence::Absent,
            };
            if coverage == pricing::Coverage::None
                && structurals == pricing::StructuralPresence::Absent
            {
                self.pricing.mark_exact();
            }
            let reweighed = self.pricing.reweigh(
                coverage.stale(scaling.rows(), self.inverse.factor_nonzeros(), structurals),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;

            Ok(Some(refactored.plus(reweighed)))
        }

        // A basis loaded from a snapshot: refactored, with the snapshot's weights where it carries
        // them and exact or slack-basis ones elsewhere, and the positions it lists as stale weighed
        // afresh.
        pub(crate) fn load(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            carried: Option<&crate::session::basis::Carried>,
        ) -> Result<iteration::Work, session::InvariantError> {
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
                    at: "verification::load",
                });
            };
            let structurals = match state.partition().has_structurals(scaling.structurals()) {
                true => pricing::StructuralPresence::Present,
                false => pricing::StructuralPresence::Absent,
            };
            if coverage == pricing::Coverage::None
                && structurals == pricing::StructuralPresence::Absent
            {
                self.pricing.mark_exact();
            }

            let reweighed = self.pricing.reweigh(
                coverage.stale(scaling.rows(), self.inverse.factor_nonzeros(), structurals),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            let stale = carried.map_or(&[][..], crate::session::basis::Carried::stale);
            if stale.is_empty() {
                return Ok(refactored.plus(reweighed));
            }
            let relisted = self.pricing.reweigh_listed(
                stale,
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed).plus(relisted))
        }

        // A row appended to the model, whose logical has taken the new basic `position`: one
        // refactorisation and that position's exact weight.
        pub(crate) fn cut(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            position: slot::Position,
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
                    at: "verification::cut",
                });
            };
            let slot = u32::try_from(position.slot()).map_err(|_| session::InvariantError {
                at: "verification::cut",
            })?;

            let reweighed = self.pricing.reweigh(
                slot..slot.saturating_add(1),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed))
        }

        // A batch of rows appended to the model, whose logicals have taken the `count` new basic
        // positions from `first` on: one refactorisation and those positions' exact weights.
        pub(crate) fn cuts(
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
                    at: "verification::cuts",
                });
            };
            let slot = u32::try_from(first.slot()).map_err(|_| session::InvariantError {
                at: "verification::cuts",
            })?;

            let reweighed = self.pricing.reweigh(
                slot..slot.saturating_add(count),
                self.inverse,
                self.workspace,
                self.tolerances.pricing.dse_weight_floor,
            )?;
            Ok(refactored.plus(reweighed))
        }

        // The batch of `cuts`, counted as `cut` on each of its rows in turn would count it.
        pub(crate) fn cuts_as_rows(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            first: slot::Position,
            count: u32,
        ) -> Result<iteration::Work, session::InvariantError> {
            Rowwise::new(self).cuts(state, scaling, counters, first, count)
        }

        // Recomputes x, y and d, flipping what the fresh d left dual infeasible, and checks the
        // primal and dual residuals and the solve error. A check that fails refactorises; a fresh
        // factor that fails one raises the LU threshold, for the rest of the solve when the
        // residuals failed and for the next factorisation alone when only the test solve missed. At
        // the last threshold a solve error is conditioning no threshold cures, so the residuals alone
        // decide, and residuals that fail there are numerical trouble.
        pub(crate) fn verify(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            reason: factor_policy::Reason,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, session::InvariantError> {
            let verified = self.run(
                Attempt::first(reason, self.check),
                state,
                scaling,
                counters,
                budget,
                cancel,
            )?;
            if verified != basis::Verified::Carried {
                self.pricing.invalidate();
            }
            Ok(verified)
        }

        // Re-verifies after restoring true costs right on top of a clean full check on this factor:
        // keeps x_B and CHUZR intact when no nonbasic flips and the dual residual passes.
        pub(crate) fn verify_duals(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            reason: factor_policy::Reason,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, session::InvariantError> {
            self.run(
                Attempt::CurrentDual(reason),
                state,
                scaling,
                counters,
                budget,
                cancel,
            )
        }

        // A clean factorisation becomes the basis to fall back on. A logical that replaced a
        // structural starts from the weight of the slack basis. Pricing mode crossover is evaluated
        // here so DSE/Devex transitions only align with refactorisation boundaries.
        fn factorise(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            reason: Option<factor_policy::Reason>,
            cancel: Option<&AtomicBool>,
        ) -> Result<factor::Factorised, session::InvariantError> {
            let factorised = self.inverse.refactor(state, scaling, cancel)?;
            if factorised == factor::Factorised::Cancelled {
                return Ok(factor::Factorised::Cancelled);
            }
            let verify_cost = match self.check {
                trust::Check::Every => {
                    let vars =
                        u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
                    let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
                    vars.saturating_add(nnz).saturating_mul(2)
                }
                trust::Check::Guarded => 0,
            };
            self.inverse.set_verify_cost(verify_cost);
            counters.rebuilds.refactored(reason);
            if reason != Some(factor_policy::Reason::Cut) {
                self.pricing.refactor_boundary();
            }

            let factor::Factorised::Repaired { replacements } = &factorised else {
                self.fallback
                    .save(state.partition(), self.pricing.weights());
                return Ok(factorised);
            };
            counters.rebuilds.repaired();
            for &(position, _) in replacements {
                self.pricing.reset(position)?;
            }
            Ok(factorised)
        }

        fn run(
            &mut self,
            mut attempt: Attempt,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            cancel: Option<&AtomicBool>,
        ) -> Result<basis::Verified, session::InvariantError> {
            let mut moved = basis::Moved::Kept;
            self.inverse.settle();

            loop {
                if let Some(reason) = attempt.refactors() {
                    budget.charge(iteration::Work::refactor(scaling.rows()));
                    let factorised =
                        self.factorise(state, scaling, counters, Some(reason), cancel)?;
                    let singular = match factorised {
                        factor::Factorised::Repaired { .. } => {
                            attempt = attempt.repaired();
                            Some(self.singular(state, scaling, counters, budget, cancel)?)
                        }
                        factor::Factorised::Complete => None,
                        factor::Factorised::Cancelled => return Ok(basis::Verified::Cancelled),
                    };
                    moved = moved.then(match singular {
                        Some(Singular::Exhausted) => {
                            return Ok(basis::Verified::Trouble(solve::Trouble::Singular));
                        }
                        Some(Singular::Cancelled) => return Ok(basis::Verified::Cancelled),
                        Some(Singular::Backtracked(change)) => basis::Moved::Backtracked(change),
                        Some(Singular::Repaired) => basis::Moved::Repaired,
                        None => basis::Moved::Refactored,
                    });
                }

                let (health, flipped) = self.health(attempt, moved, state, scaling)?;
                if flipped > 0 || matches!(attempt, Attempt::Refactored(_) | Attempt::Rechecked(_))
                {
                    self.pricing.invalidate();
                }
                match (health, attempt) {
                    (recompute::Health::Clean, Attempt::Carried(_)) => {
                        return Ok(basis::Verified::Carried);
                    }
                    (recompute::Health::Clean, _) => return Ok(basis::Verified::Trusted(moved)),
                    (_, Attempt::Current(_) | Attempt::CurrentDual(_)) => {}
                    (_, Attempt::Refactored(_) | Attempt::Carried(_) | Attempt::Rechecked(_)) => {
                        let threshold = match health {
                            recompute::Health::SolveError => self.inverse.tighten_once(),
                            recompute::Health::Clean | recompute::Health::Residual => {
                                self.inverse.tighten()
                            }
                        };
                        if threshold == factor_policy::Threshold::Strictest {
                            if let Some(rechecked) = attempt.exhausted() {
                                attempt = rechecked;
                                continue;
                            }
                            return Ok(match health {
                                recompute::Health::Residual => {
                                    basis::Verified::Trouble(solve::Trouble::Residual)
                                }
                                recompute::Health::Clean | recompute::Health::SolveError => {
                                    basis::Verified::Trusted(moved)
                                }
                            });
                        }
                    }
                }
                attempt = attempt.next();
            }
        }

        // A carried attempt tests only the fresh factor and leaves the iterate as the pivots carried
        // it, under the drift guard; a dual-only attempt checks y and d without recomputing x when no
        // nonbasic flips; clean routine refactors check `B x_B - rhs` directly and fall back to the
        // full matrix residual if exceeded; every other attempt recomputes and checks x, y and d in full.
        fn health(
            &mut self,
            attempt: Attempt,
            moved: basis::Moved,
            state: &mut state::State,
            scaling: &scale::Scaling,
        ) -> Result<(recompute::Health, u32), session::InvariantError> {
            let clean_routine = moved == basis::Moved::Refactored
                && matches!(
                    attempt,
                    Attempt::Refactored(
                        factor_policy::Reason::UpdateLimit
                            | factor_policy::Reason::Amortised
                            | factor_policy::Reason::FillGrowth
                    )
                )
                && state.costs().altered_count() == 0;
            let (health, flipped) = match attempt {
                Attempt::Carried(_) => {
                    let solve = self.recompute.solve_error(
                        self.inverse,
                        scaling,
                        state,
                        self.tolerances.acceptance.solve_error,
                    )?;
                    (recompute::Health::of(recompute::Residual::Within, solve), 0)
                }
                Attempt::CurrentDual(_) => {
                    self.recompute
                        .check_duals(self.inverse, scaling, state, &self.tolerances)?
                }
                Attempt::Refactored(_) if clean_routine => (
                    self.recompute
                        .check_routine(self.inverse, scaling, state, &self.tolerances)?,
                    0,
                ),
                Attempt::Current(_) | Attempt::Refactored(_) | Attempt::Rechecked(_) => (
                    self.recompute
                        .check(self.inverse, scaling, state, &self.tolerances)?,
                    0,
                ),
            };

            #[cfg(test)]
            let health = self.inverse.health(health);
            Ok((health, flipped))
        }

        // A singular refactorisation during the iterations rebuilds the factor twice as often from
        // then on, and returns to the last basis that factorised cleanly. With nothing to return to,
        // the logical repair stands; once the update limit is at its floor, singular is where the
        // solve ends.
        fn singular(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            budget: &mut iteration::Budget,
            cancel: Option<&AtomicBool>,
        ) -> Result<Singular, session::InvariantError> {
            if self.inverse.halve_limit() == factor_policy::Limit::Minimum {
                return Ok(Singular::Exhausted);
            }
            let Some((saved, change)) = self.fallback.take() else {
                return Ok(Singular::Repaired);
            };

            saved.restore(state, self.pricing)?;
            budget.charge(iteration::Work::refactor(scaling.rows()));
            if self.factorise(
                state,
                scaling,
                counters,
                Some(factor_policy::Reason::Backtrack),
                cancel,
            )? == factor::Factorised::Cancelled
            {
                return Ok(Singular::Cancelled);
            }
            Ok(Singular::Backtracked(change))
        }
    }

    // One pass of verifying the iterate: on the factor as it stands, which a suspected optimum or
    // infeasibility tries first because a warm node that pivots a few times should not pay for a
    // fresh LU at every acceptance, or after refactorising for the reason given. A routine
    // refactorisation in a solve that carries its iterate refactorises the same basis and tests only
    // the fresh factor; when that factor fails its test solve at the strictest threshold, the same
    // factor is checked in full, so that the residuals decide.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Attempt {
        Current(factor_policy::Reason),
        // Dual-only re-check on the current factor right after `Current` verified x and working costs
        // were restored to true costs: skips recomputing x and its residual when no nonbasic flips.
        CurrentDual(factor_policy::Reason),
        Refactored(factor_policy::Reason),
        Carried(factor_policy::Reason),
        Rechecked(factor_policy::Reason),
    }

    impl Attempt {
        fn first(reason: factor_policy::Reason, check: trust::Check) -> Attempt {
            match (reason, check) {
                (
                    factor_policy::Reason::PossiblyOptimal
                    | factor_policy::Reason::PossiblyInfeasible,
                    _,
                ) => Attempt::Current(reason),
                (
                    factor_policy::Reason::UpdateLimit
                    | factor_policy::Reason::FillGrowth
                    | factor_policy::Reason::Amortised,
                    trust::Check::Guarded,
                ) => Attempt::Carried(reason),
                (
                    factor_policy::Reason::UpdateLimit
                    | factor_policy::Reason::FillGrowth
                    | factor_policy::Reason::Amortised
                    | factor_policy::Reason::PivotMismatch
                    | factor_policy::Reason::SmallDiagonal
                    | factor_policy::Reason::Load
                    | factor_policy::Reason::Cut
                    | factor_policy::Reason::Backtrack
                    | factor_policy::Reason::SolveError
                    | factor_policy::Reason::HiddenSlope,
                    _,
                ) => Attempt::Refactored(reason),
            }
        }

        fn refactors(self) -> Option<factor_policy::Reason> {
            match self {
                Attempt::Refactored(reason) | Attempt::Carried(reason) => Some(reason),
                Attempt::Current(_) | Attempt::CurrentDual(_) | Attempt::Rechecked(_) => None,
            }
        }

        // A carried refactorisation that came out singular left a basis the iterate was not carried
        // on, so its fresh factor is checked in full.
        fn repaired(self) -> Attempt {
            match self {
                Attempt::Carried(reason) => Attempt::Refactored(reason),
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Rechecked(_) => self,
            }
        }

        // After a failed check: a suspected optimum refactorises under its own reason once, and
        // every later refactorisation is counted against the solve error.
        fn next(self) -> Attempt {
            match self {
                Attempt::Current(factor_policy::Reason::PossiblyOptimal)
                | Attempt::CurrentDual(factor_policy::Reason::PossiblyOptimal) => {
                    Attempt::Refactored(factor_policy::Reason::PossiblyOptimal)
                }
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Carried(_)
                | Attempt::Rechecked(_) => Attempt::Refactored(factor_policy::Reason::SolveError),
            }
        }

        // A fresh factor at the strictest threshold that still fails: a carried one is checked again
        // in full, and any other stands or falls on what its check found.
        fn exhausted(self) -> Option<Attempt> {
            match self {
                Attempt::Carried(reason) => Some(Attempt::Rechecked(reason)),
                Attempt::Current(_)
                | Attempt::CurrentDual(_)
                | Attempt::Refactored(_)
                | Attempt::Rechecked(_) => None,
            }
        }
    }

    // What a singular refactorisation during the iterations left behind.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Singular {
        // Back at the last basis that factorised cleanly; the change away from it must not be made
        // again.
        Backtracked(pivot::Change),
        // Nothing to go back to: the logicals that replaced the dependent columns stand.
        Repaired,
        // The update limit was already at its floor: singular again and again.
        Exhausted,
        // Cooperative cancellation interrupted the backtrack factorisation.
        Cancelled,
    }

    // A batch's rows appended as `Verification::cut` on each row in turn would leave the basis.
    // Every new logical is basic on its own row, so the factorisation of B with k of the rows
    // pivots them on themselves ahead of the same kernel as with all of them: each of those
    // factorisations scans what this one does, and a solve on it gives the bits of a solve on this
    // one, counted on its rows. So the weights are those solves', and the debt, the refactorisations,
    // the kernel's scans, the solves' work, the running densities and the basis saved to fall back
    // on are the appends'. So is the nonbasic rows' upkeep: the first append's rebuild over its
    // model before its factorisation, then the rebuild over each later model after it, which a
    // repair has made from the repaired partition, its own refill over the first model included.
    // Only the entries the factorisation built are this batch's own, counted as built.
    struct Rowwise<'v, 'b> {
        verification: &'v mut Verification<'b>,
    }

    impl<'v, 'b> Rowwise<'v, 'b> {
        fn new(verification: &'v mut Verification<'b>) -> Rowwise<'v, 'b> {
            Rowwise { verification }
        }

        // The `count` rows whose logicals have taken the new positions from `first` on.
        fn cuts(
            self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            first: slot::Position,
            count: u32,
        ) -> Result<iteration::Work, session::InvariantError> {
            let missing = session::InvariantError {
                at: "rowwise::cuts",
            };
            let slot = u32::try_from(first.slot()).map_err(|_| missing)?;
            let before = scaling.rows().checked_sub(count).ok_or(missing)?;
            let last = slot.checked_add(count).and_then(|end| end.checked_sub(1));
            let (Some(last), true) = (last, before == slot) else {
                return Err(missing);
            };
            let verification = self.verification;
            verification.pricing.invalidate();
            verification.inverse.settle();

            // The first append repairs as this factorisation does, and every later one factorises
            // the repaired basis cleanly, as the second factorisation here does.
            let scanned = verification.inverse.scanned();
            let factorised = verification.factorise(
                state,
                scaling,
                counters,
                Some(factor_policy::Reason::Cut),
                None,
            )?;
            // The model of the first row, and one past the last's.
            let (one, all) = (before as usize + 1, before as usize + count as usize + 1);
            let (scanned, later, saved) = match factorised {
                factor::Factorised::Complete => {
                    state.refilled_over(one + 1..all);
                    (scanned, count - 1, true)
                }
                factor::Factorised::Repaired { .. } if count > 1 => {
                    // The repair's refill over the whole model stands for the last append's rebuild;
                    // the first append's repair and the appends in between refill over their models.
                    state.refilled_over(one..all - 1);
                    let scanned = verification.inverse.scanned();
                    verification.factorise(
                        state,
                        scaling,
                        counters,
                        Some(factor_policy::Reason::Cut),
                        None,
                    )?;
                    (scanned, count - 2, true)
                }
                factor::Factorised::Repaired { .. } => (scanned, 0, false),
                factor::Factorised::Cancelled => return Err(missing),
            };
            let each = verification.inverse.scanned().saturating_sub(scanned);
            verification
                .inverse
                .rescan(each.saturating_mul(u64::from(later)));
            verification.inverse.record_cut_refactors(later);
            for _ in 0..later {
                counters
                    .rebuilds
                    .refactored(Some(factor_policy::Reason::Cut));
            }

            let floor = verification.tolerances.pricing.dse_weight_floor;
            let mut owed = iteration::Work::NONE;
            for at in slot..=last {
                // The last append's factorisation saved the basis before its own row was weighed.
                if at == last && saved {
                    verification
                        .fallback
                        .save(state.partition(), verification.pricing.weights());
                }
                let rows = at.checked_add(1).ok_or(missing)?;
                verification.inverse.count_as(route::Extent::Leading(rows));
                let reweighed = verification.pricing.reweigh(
                    at..rows,
                    verification.inverse,
                    verification.workspace,
                    floor,
                );
                verification.inverse.count_as(route::Extent::Whole);
                owed = owed.plus(iteration::Work::refactor(rows)).plus(reweighed?);
            }
            Ok(owed)
        }
    }
}

/// Raise the LU threshold and pivot tolerance in a per-solve ladder driven by pivot mismatches, one per step, so a drifting factor is tightened without stalling the solve.
pub(crate) mod inverse {
    use std::sync::atomic::AtomicBool;

    use crate::counter::{self, diagnostics as counter_diag};
    #[cfg(test)]
    use crate::dual::basis::{fault, recompute};
    use crate::factor::{self, policy as factor_policy, route};
    use crate::sparse::scattered;
    use crate::{policy, scale, session, slot, state};

    // The factored basis and how strictly the iterations trust it: the LU threshold inside the
    // factor, and the pivot mismatches that raised it and the ratio test's pivot tolerance.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Inverse {
        factor: factor::Factor,
        status: Status,
        tested: Tested,
        schedule: policy::Schedule,
        mismatch: policy::Mismatch,
        distrust: Distrust,
        #[cfg(test)]
        fault: fault::Fault,
    }

    impl Inverse {
        pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Inverse {
            let pivoting = &policy.numerical.pivoting;
            Inverse {
                factor: factor::Factor::new(
                    scaling.rows(),
                    scaling.structurals(),
                    policy.hypersparsity,
                    policy.refactor.trigger,
                    policy.refactor.dense_bump,
                ),
                status: Status::Unfactored,
                tested: Tested::Untested,
                schedule: pivoting.schedule,
                mismatch: pivoting.mismatch,
                distrust: Distrust::new(pivoting.growth),
                #[cfg(test)]
                fault: fault::Fault::default(),
            }
        }

        // Room for the scaling's rows, unfactored until the next refactorisation.
        pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
            self.factor.grow(scaling.rows());
            self.status = Status::Unfactored;
        }

        // What an engine rebuilt on fewer rows keeps of the old one's: the factor's schedule and the
        // pivoting ladder. Its own factorisation follows.
        pub(crate) fn carry(&mut self, old: &Inverse) {
            self.factor.carry(&old.factor);
            self.schedule = old.schedule;
            self.mismatch = old.mismatch;
            self.distrust = old.distrust;
        }

        pub(crate) fn route_snapshot(&self) -> route::Snapshot {
            self.factor.route_snapshot()
        }

        pub(crate) fn restore_route(&mut self, snapshot: &route::Snapshot) {
            self.factor.restore_route(snapshot);
        }

        pub(crate) fn resume(&mut self, held: &Inverse) {
            self.factor.resume(&held.factor);
            self.status = held.status;
            self.tested = held.tested;
            self.schedule = held.schedule;
            self.mismatch = held.mismatch;
            self.distrust = held.distrust;
            #[cfg(test)]
            {
                self.fault = held.fault;
            }
        }

        #[cfg(test)]
        pub(crate) fn resumes_as(&self, other: &Inverse) -> bool {
            self.factor.resumes_as(&other.factor)
                && (self.status, self.tested, self.schedule, self.mismatch)
                    == (other.status, other.tested, other.schedule, other.mismatch)
                && (self.distrust, self.fault) == (other.distrust, other.fault)
        }

        pub(crate) fn begin(&mut self) {
            self.distrust.begin();
            self.factor.begin();
        }

        #[cfg(test)]
        pub(crate) fn force_update_limit(&mut self, limit: u32) {
            self.factor.force_update_limit(limit);
        }

        #[cfg(test)]
        pub(crate) fn force_amortised(&mut self) {
            self.factor.force_amortised();
        }

        #[cfg(test)]
        pub(crate) fn fault_mut(&mut self) -> &mut fault::Fault {
            &mut self.fault
        }

        pub(crate) fn status(&self) -> Status {
            self.status
        }

        pub(crate) fn refactor(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            cancel: Option<&AtomicBool>,
        ) -> Result<factor::Factorised, session::InvariantError> {
            #[cfg(test)]
            if let Some(matrix) = self.fault.matrix(state, scaling.by_column()) {
                let factorised = state.factorise(&mut self.factor, &matrix, cancel)?;
                self.tested = Tested::Untested;
                self.status = match factorised {
                    factor::Factorised::Complete | factor::Factorised::Repaired { .. } => {
                        Status::Factored
                    }
                    factor::Factorised::Cancelled => Status::Unfactored,
                };
                return Ok(factorised);
            }

            let factorised = state.factorise(&mut self.factor, scaling.by_column(), cancel)?;

            #[cfg(test)]
            {
                self.fault.corruption = fault::Corruption::Clean;
            }
            self.tested = Tested::Untested;
            self.status = match factorised {
                factor::Factorised::Complete | factor::Factorised::Repaired { .. } => {
                    Status::Factored
                }
                factor::Factorised::Cancelled => Status::Unfactored,
            };
            Ok(factorised)
        }

        pub(crate) fn set_verify_cost(&mut self, verify_cost: u64) {
            self.factor.set_verify_cost(verify_cost);
        }

        pub(crate) fn update(
            &mut self,
            position: slot::Position,
        ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
            self.tested = Tested::Untested;
            self.factor.update(position)
        }

        // Whether the factor passed the solve-error test and has taken no update since.
        pub(crate) fn tested(&self) -> bool {
            self.tested == Tested::Passed
        }

        pub(crate) fn pass_test(&mut self) {
            self.tested = Tested::Passed;
        }

        // The next LU threshold for the rest of the solve, for a fresh factor whose residuals
        // failed.
        pub(crate) fn tighten(&mut self) -> factor_policy::Threshold {
            self.factor.raise_threshold()
        }

        // The next LU threshold for the next factorisation alone, for a fresh factor whose test
        // solve missed.
        pub(crate) fn tighten_once(&mut self) -> factor_policy::Threshold {
            self.factor.raise_threshold_once()
        }

        // Back to the solve's base threshold before a routine refactorisation.
        pub(crate) fn settle(&mut self) {
            self.factor.settle_threshold();
        }

        // A pivot whose two computations disagree: the next LU threshold, where one is left, and a
        // larger ratio-test pivot tolerance, since small pivots are what amplify the disagreement.
        pub(crate) fn mismatched(&mut self) -> Escalation {
            let escalation = self.distrust.mismatched();

            if escalation == Escalation::Raised {
                self.factor.raise_threshold();
            }
            escalation
        }

        pub(crate) fn halve_limit(&mut self) -> factor_policy::Limit {
            self.factor.halve_limit()
        }

        // How well α_rq from the pivot row and α_q[r] from the column solve agree.
        pub(crate) fn agreement(&self, priced: f64, solved: f64) -> policy::Agreement {
            let agreement = self.mismatch.agreement(priced, solved);

            #[cfg(test)]
            let agreement = self.fault.agreement(agreement);
            agreement
        }

        #[cfg(test)]
        pub(crate) fn health(&self, honest: recompute::Health) -> recompute::Health {
            self.fault.health(honest)
        }

        // The LU threshold, the ratio test's pivot tolerance and the update limit.
        #[cfg(test)]
        pub(crate) fn ladder(&self) -> (f64, f64, u32) {
            (
                self.factor.threshold(),
                self.pivot_tolerance(),
                self.factor.update_limit(),
            )
        }

        #[cfg(test)]
        pub(crate) fn inject(&mut self, fault: fault::Fault) {
            self.fault = fault;
        }

        #[cfg(test)]
        pub(crate) fn corrupt(&mut self, times: f64) -> Result<(), session::InvariantError> {
            self.tested = Tested::Untested;
            self.fault.corruption = fault::Corruption::Injected;
            self.factor.corrupt(times)
        }

        #[cfg(test)]
        pub(crate) fn corruption(&self) -> fault::Corruption {
            self.fault.corruption
        }

        // Whether a refactorisation would lower the pivot tolerance, which is stricter the more
        // updates the factor carries.
        pub(crate) fn stale(&self) -> bool {
            self.schedule.tolerance(self.factor.updates()) > self.schedule.tolerance(0)
        }

        // Stricter the more updates the factor carries, since each one adds rounding error.
        pub(crate) fn pivot_tolerance(&self) -> f64 {
            self.schedule.tolerance(self.factor.updates()) * self.distrust.growth()
        }

        // The solves count their work on `extent`'s rows from here on.
        pub(crate) fn count_as(&mut self, extent: route::Extent) {
            self.factor.count_as(extent);
        }

        pub(crate) fn scanned(&self) -> u64 {
            self.factor.scanned()
        }

        pub(crate) fn rescan(&mut self, scanned: u64) {
            self.factor.rescan(scanned);
        }

        pub(crate) fn record_cut_refactors(&mut self, count: u32) {
            self.factor.record_cut_refactors(count);
        }

        pub(crate) fn last_touched(&self) -> u64 {
            self.factor.last_touched()
        }

        pub(crate) fn factor_nonzeros(&self) -> usize {
            self.factor.factor_nonzeros()
        }

        // The entries a copy of the factor writes.
        pub(crate) fn footprint(&self) -> u64 {
            self.factor.footprint()
        }

        pub(crate) fn take_touched(&mut self) -> counter::Touched {
            self.factor.take_touched()
        }

        pub(crate) fn take_clock_work_deltas(&mut self) -> (u64, u64, u64) {
            self.factor.take_clock_work_deltas()
        }

        pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
            self.factor.drain_into(diagnostics);
        }

        #[cfg(any(test, debug_assertions))]
        pub(crate) fn unobserved<T>(&mut self, solves: impl FnOnce(&mut Inverse) -> T) -> T {
            let observed = self.factor.observed();

            let result = solves(self);
            self.factor.restore(observed);
            result
        }

        pub(crate) fn ftran(
            &mut self,
            rhs: &scattered::Scattered<slot::Row>,
            result: &mut scattered::Scattered<slot::Position>,
            purpose: route::Purpose,
        ) -> Result<(), session::InvariantError> {
            self.factor.ftran(rhs, result, purpose)
        }

        pub(crate) fn btran(
            &mut self,
            rhs: &scattered::Scattered<slot::Position>,
            result: &mut scattered::Scattered<slot::Row>,
            purpose: route::Purpose,
        ) -> Result<(), session::InvariantError> {
            self.factor.btran(rhs, result, purpose)
        }
    }

    // Whether the basis has been factorised since the engine was built; after the first one, a
    // solve starts from whatever factor the last left.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Status {
        Unfactored,
        Factored,
    }

    // What a pivot mismatch did to the solve's trust in its factor.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Escalation {
        // The LU threshold and the pivot tolerance rose one step.
        Raised,
        // Every step was already spent on earlier mismatches: the pivots are unstable.
        Exhausted,
    }

    // Whether the current factor passed the solve-error test since it last changed: a test it
    // passed says the same until a refactorisation or an update.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Tested {
        Untested,
        Passed,
    }

    // The pivot mismatches one solve has met, and the growth they gave the ratio test's pivot
    // tolerance. They have their own budget, one per LU threshold: raises for solve errors and
    // residuals move the threshold too, but are no evidence of unstable pivots, so they never bring
    // the solve closer to stopping on one.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Distrust {
        mismatches: usize,
        growth: f64,
        step: f64,
    }

    impl Distrust {
        fn new(step: f64) -> Distrust {
            Distrust {
                mismatches: 0,
                growth: 1.0,
                step,
            }
        }

        fn begin(&mut self) {
            *self = Distrust::new(self.step);
        }

        fn growth(&self) -> f64 {
            self.growth
        }

        fn mismatched(&mut self) -> Escalation {
            self.mismatches = self.mismatches.saturating_add(1);
            if self.mismatches >= policy::LU_THRESHOLDS.len() {
                return Escalation::Exhausted;
            }

            self.growth *= self.step;
            Escalation::Raised
        }
    }
}

/// Recomputation of x, y and d with accuracy checks and incremental reduced-cost restoration.
///
/// Solve-error test on at most SOLVE_ERROR_COLUMNS basic columns with exact solution all-ones; dual-only check skips recomputing x and its residual when no nonbasic flips after cost restoration; `restore_carried` restores altered working costs back to true costs on a carried iterate without a BTRAN or full matrix pass whenever no basic variable was altered (`y` stays bit-identical, untouched nonbasics keep their reduced costs, and altered nonbasics recompute `d_j = c_j - a_j^T y` directly from `y` and flip if wrong-signed), falling back to a full reprice whenever any altered variable is basic or a value is non-finite, charging every inspected entry; NaN fails every check.
///
/// # References
///
/// - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.
/// - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.
/// - István Maros (2003). Computational Techniques of the Simplex Method. International Series in Operations Research & Management Science 61. Kluwer, Boston.
pub(crate) mod recompute {
    use crate::dual::basis::{self, inverse};
    use crate::factor::route;
    use crate::index::Key as _;
    use crate::sparse::scattered;
    use crate::{counter, policy, scale, session, slot, state};

    // Recomputes x, y and d from scratch on the factored basis and measures how far the result is
    // from solving the system it claims to. Every check folds with a comparison that a NaN fails, so
    // a non-finite value anywhere fails the check instead of slipping past it.
    #[derive(Clone, Debug, PartialEq)]
    pub(crate) struct Recompute {
        rows: scattered::Scattered<slot::Row>,
        positions: scattered::Scattered<slot::Position>,
        solved: scattered::Scattered<slot::Position>,
        duals: scattered::Scattered<slot::Row>,
        passed: counter::Pass,
    }

    impl Recompute {
        pub(crate) fn new(rows: u32) -> Recompute {
            Recompute {
                rows: scattered::Scattered::new(rows),
                positions: scattered::Scattered::new(rows),
                solved: scattered::Scattered::new(rows),
                duals: scattered::Scattered::new(rows),
                passed: counter::Pass::NONE,
            }
        }

        // Room for the scaling's rows; the passes counted so far stay.
        pub(crate) fn grow(&mut self, rows: u32) {
            *self = Recompute {
                passed: self.passed,
                ..Recompute::new(rows)
            };
        }

        pub(crate) fn take_passed(&mut self) -> u64 {
            std::mem::take(&mut self.passed).count()
        }

        // Whatever `recomputes` does is left out of the passes counted, so that a check debug builds
        // add does not change the work they count.
        #[cfg(any(test, debug_assertions))]
        pub(crate) fn unobserved<T>(&mut self, recomputes: impl FnOnce(&mut Recompute) -> T) -> T {
            let passed = self.passed;

            let result = recomputes(self);
            self.passed = passed;
            result
        }

        // Restores altered working costs back to true costs on a carried iterate without a full BTRAN
        // or matrix pass whenever no basic cost was altered: y stays bit-for-bit identical, untouched
        // nonbasics keep their reduced costs, and each altered nonbasic recomputes d_j = c_j - a_j^T y
        // directly from y and flips if wrong-signed. Falls back to a full reprice whenever any altered
        // variable is basic or any recomputed reduced cost is not finite, charging every inspected
        // entry.
        pub(crate) fn restore_carried(
            &mut self,
            state: &mut state::State,
            scaling: &scale::Scaling,
            tolerance: f64,
        ) -> Result<basis::Restored, session::InvariantError> {
            let missing = session::InvariantError {
                at: "restoration::apply",
            };
            let count = state.costs().altered_count();
            let mut touched: u64 = 0;
            for slot in 0..count {
                let var = state.costs().altered_at(slot).ok_or(missing)?;
                touched = touched.saturating_add(1);
                if state.partition().is_basic(var)? {
                    self.charge(counter::Pass::over(touched));
                    return Ok(basis::Restored::Fallback);
                }
            }

            for slot in 0..count {
                let var = state.costs().altered_at(slot).ok_or(missing)?;
                let (dot, entries) = scaling.dot_counted(var, state.price().y())?;
                touched = touched.saturating_add(entries);
                let d = state.costs().base(var)? - dot;
                if !d.is_finite() {
                    self.charge(counter::Pass::over(touched));
                    return Ok(basis::Restored::Fallback);
                }
                state.set_reduced(var, d)?;
            }

            self.charge(counter::Pass::over(touched));
            for slot in 0..count {
                let var = state.costs().altered_at(slot).ok_or(missing)?;
                let _ = state.placement().flip_if_infeasible(var, tolerance)?;
            }
            state.restore_costs();
            Ok(basis::Restored::Carried)
        }

        // x_B = B⁻¹(−N x_N), with every nonbasic first moved onto the bound its status names.
        pub(crate) fn primal(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
        ) -> Result<(), session::InvariantError> {
            let missing = session::InvariantError {
                at: "recompute::primal",
            };
            state.placement().settle_nonbasics()?;
            self.pass_over(scaling, state);

            self.rows.clear();
            self.rows.set_lost();
            let sides = state.partition().side_slice();
            let values = state.primal().values();
            let structurals = scaling.structurals() as usize;
            let rows = scaling.rows() as usize;
            let by_col = scaling.by_column();
            let row_values = self.rows.values_mut();
            if row_values.len() < rows {
                return Err(missing);
            }
            for col in 0..structurals {
                if *sides.get(col).ok_or(missing)? == 0 {
                    continue;
                }
                let value = *values.get(col).ok_or(missing)?;
                if value != 0.0 {
                    let line = u32::try_from(col).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    let times = -value;
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * times;
                    }
                }
            }
            for row in 0..rows {
                let slot = structurals.saturating_add(row);
                if *sides.get(slot).ok_or(missing)? == 0 {
                    continue;
                }
                let value = *values.get(slot).ok_or(missing)?;
                if value != 0.0 {
                    *row_values.get_mut(row).ok_or(missing)? += (-1.0) * (-value);
                }
            }
            self.rows.tidy();

            inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
            state.load_basics(&self.solved)?;
            state.settle_moved();
            Ok(())
        }

        // y = B⁻ᵀc_B under the working costs and d from it.
        pub(crate) fn duals(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
            tolerance: f64,
        ) -> Result<Residual, session::InvariantError> {
            self.pass_over(scaling, state);
            self.positions.clear();
            let mut largest: f64 = 0.0;
            for (position, var) in state.partition().positions() {
                let cost = state.costs().working(var)?;

                largest = Recompute::larger(largest, cost);
                if cost != 0.0 {
                    self.positions
                        .add(position, cost, scattered::Mode::Sparse)?;
                }
            }
            self.positions.tidy();
            inverse.btran(&self.positions, &mut self.duals, route::Purpose::Dual)?;

            let residual = state.load_duals(&self.duals, scaling)?;
            Ok(Residual::of(residual, tolerance * (1.0 + largest)))
        }

        // y and d under the working costs, then every nonbasic flipped to the bound its d_j selects.
        pub(crate) fn reprice(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<(), session::InvariantError> {
            self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
            self.flip_infeasible(state, tolerances)?;
            Ok(())
        }

        // ‖[A −I] x‖∞ against the scale of x and A.
        pub(crate) fn primal_residual(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<Residual, session::InvariantError> {
            let missing = session::InvariantError {
                at: "recompute::primal_residual",
            };
            self.pass_over(scaling, state);
            self.rows.clear();
            self.rows.set_lost();
            let values = state.primal().values();
            let structurals = scaling.structurals() as usize;
            let rows = scaling.rows() as usize;
            let by_col = scaling.by_column();
            let row_values = self.rows.values_mut();
            if row_values.len() < rows {
                return Err(missing);
            }
            let mut largest: f64 = 0.0;
            for col in 0..structurals {
                let value = *values.get(col).ok_or(missing)?;
                largest = Recompute::larger(largest, value);
                if value != 0.0 {
                    let line = u32::try_from(col).map_err(|_| missing)?;
                    let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                    for (&row, &entry) in col_rows.iter().zip(col_vals) {
                        *row_values.get_mut(row.slot()).ok_or(missing)? += entry * value;
                    }
                }
            }
            for row in 0..rows {
                let value = *values.get(structurals.saturating_add(row)).ok_or(missing)?;
                largest = Recompute::larger(largest, value);
                if value != 0.0 {
                    *row_values.get_mut(row).ok_or(missing)? += -value;
                }
            }

            let residual = row_values
                .iter()
                .fold(0.0, |residual, &value| Recompute::larger(residual, value));
            self.rows.clear();
            Ok(Residual::of(
                residual,
                tolerance * (1.0 + largest * scaling.largest()),
            ))
        }

        // Basic-column primal consistency `‖B x_B - rhs‖∞` using the `rhs = -N x_N` held in
        // `self.rows` by the immediately preceding `recompute::primal`. Falls back to full
        // `primal_residual` if exceeded.
        fn basic_residual(
            &mut self,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<Residual, session::InvariantError> {
            let missing = session::InvariantError {
                at: "recompute::basic_residual",
            };
            self.rows.set_lost();
            let values = state.primal().values();
            let structurals = scaling.structurals() as usize;
            let rows = scaling.rows() as usize;
            let by_col = scaling.by_column();
            let row_values = self.rows.values_mut();
            if row_values.len() < rows {
                return Err(missing);
            }
            let mut largest: f64 = 0.0;
            let mut touched: u64 = 0;
            for &var in state.partition().basic_slice() {
                let slot = var.slot();
                let value = *values.get(slot).ok_or(missing)?;
                largest = Recompute::larger(largest, value);
                if value != 0.0 {
                    if slot < structurals {
                        let line = u32::try_from(slot).map_err(|_| missing)?;
                        let (col_rows, col_vals) = by_col.line_slices(line).ok_or(missing)?;
                        touched = touched.saturating_add(col_rows.len() as u64);
                        for (&row, &entry) in col_rows.iter().zip(col_vals) {
                            *row_values.get_mut(row.slot()).ok_or(missing)? -= entry * value;
                        }
                    } else {
                        let row_slot = slot.saturating_sub(structurals);
                        touched = touched.saturating_add(1);
                        *row_values.get_mut(row_slot).ok_or(missing)? += value;
                    }
                }
            }

            let residual = row_values
                .iter()
                .fold(0.0, |residual, &value| Recompute::larger(residual, value));
            self.rows.clear();
            self.charge(counter::Pass::over(
                u64::from(scaling.rows()).saturating_add(touched),
            ));
            Ok(Residual::of(
                residual,
                tolerance * 0.5 * (1.0 + largest * scaling.largest()),
            ))
        }

        // x, y and d from scratch on a clean routine refactor: checks basic consistency against the
        // held `rhs = -N x_N` first and falls back to full `[A -I]x` only if needed.
        pub(crate) fn check_routine(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<Health, session::InvariantError> {
            self.primal(inverse, scaling, state)?;
            let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
            if self.flip_infeasible(state, tolerances)? > 0 {
                self.primal(inverse, scaling, state)?;
            }

            let primal =
                match self.basic_residual(scaling, state, tolerances.acceptance.residual)? {
                    Residual::Within => Residual::Within,
                    Residual::Beyond => {
                        self.primal_residual(scaling, state, tolerances.acceptance.residual)?
                    }
                };
            let solve =
                self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
            Ok(Health::of(primal.and(dual), solve))
        }

        // x, y and d from scratch, flipping what the fresh d left dual infeasible.
        pub(crate) fn check(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<Health, session::InvariantError> {
            self.primal(inverse, scaling, state)?;
            let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
            if self.flip_infeasible(state, tolerances)? > 0 {
                self.primal(inverse, scaling, state)?;
            }

            let primal = self.primal_residual(scaling, state, tolerances.acceptance.residual)?;
            let solve =
                self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
            Ok(Health::of(primal.and(dual), solve))
        }

        // y and d from scratch right after a full check verified x on this exact factor and true costs
        // were restored: skips recomputing x and its residual when no nonbasic flips, returning the
        // flip count alongside the health verdict.
        pub(crate) fn check_duals(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &mut state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<(Health, u32), session::InvariantError> {
            let dual = self.duals(inverse, scaling, state, tolerances.acceptance.residual)?;
            let flipped = self.flip_infeasible(state, tolerances)?;
            let primal = if flipped > 0 {
                self.primal(inverse, scaling, state)?;
                self.primal_residual(scaling, state, tolerances.acceptance.residual)?
            } else {
                Residual::Within
            };
            let solve =
                self.solve_error(inverse, scaling, state, tolerances.acceptance.solve_error)?;
            Ok((Health::of(primal.and(dual), solve), flipped))
        }

        // Solves for the sum of at most SOLVE_ERROR_COLUMNS basic columns spread evenly over the
        // positions, whose exact solution is one at their positions and zero elsewhere, and measures
        // how far the factor misses it. A factor that passed and has taken no update since is not
        // tested again.
        pub(crate) fn solve_error(
            &mut self,
            inverse: &mut inverse::Inverse,
            scaling: &scale::Scaling,
            state: &state::State,
            tolerance: f64,
        ) -> Result<Residual, session::InvariantError> {
            if inverse.tested() {
                return Ok(Residual::Within);
            }
            let missing = session::InvariantError {
                at: "recompute::solve_error",
            };
            let rows = state.partition().rows();
            let stride = rows.div_ceil(policy::SOLVE_ERROR_COLUMNS).max(1) as usize;

            self.rows.clear();
            for (_, var) in state.partition().positions().step_by(stride) {
                scaling.add_column(var, 1.0, &mut self.rows)?;
            }
            self.rows.tidy();
            inverse.ftran(&self.rows, &mut self.solved, route::Purpose::Primal)?;
            self.charge(counter::Pass::over(self.rows.count() as u64));
            self.rows.clear();

            let mut error: f64 = 0.0;
            for (position, value) in self.solved.entries() {
                let expected = if position.slot() % stride == 0 {
                    1.0
                } else {
                    0.0
                };
                error = Recompute::larger(error, value - expected);
            }
            for (position, _) in state.partition().positions().step_by(stride) {
                let value = self.solved.value(position).ok_or(missing)?;
                error = Recompute::larger(error, value - 1.0);
            }

            let residual = Residual::of(error, tolerance);
            if residual == Residual::Within {
                inverse.pass_test();
            }
            Ok(residual)
        }

        // max(largest, |value|), except that a NaN wins: f64::max would drop it.
        pub(crate) fn larger(largest: f64, value: f64) -> f64 {
            let magnitude = value.abs();

            if magnitude.is_nan() || magnitude > largest {
                magnitude
            } else {
                largest
            }
        }

        fn charge(&mut self, pass: counter::Pass) {
            self.passed = self.passed.plus(pass);
        }

        fn pass_over(&mut self, scaling: &scale::Scaling, state: &state::State) {
            let nonzeros = scaling.by_column().nonzeros() as u64;

            self.charge(counter::Pass::over(
                u64::from(state.partition().vars()).saturating_add(nonzeros),
            ));
        }

        // Moves every nonbasic the current d leaves dual infeasible to the bound its sign selects;
        // returns how many moved.
        fn flip_infeasible(
            &mut self,
            state: &mut state::State,
            tolerances: &policy::SimplexPolicy,
        ) -> Result<u32, session::InvariantError> {
            self.charge(counter::Pass::over(u64::from(state.partition().vars())));

            state
                .placement()
                .flip_infeasible(tolerances.numerical.feasibility.dual)
        }
    }

    // What a from-scratch recomputation found: x, y and d solve their systems and the factor solves
    // the all-ones test, or only the test fails, or the residuals themselves fail.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Health {
        Clean,
        SolveError,
        Residual,
    }

    impl Health {
        pub(crate) fn of(residuals: Residual, solve: Residual) -> Health {
            match (residuals, solve) {
                (Residual::Within, Residual::Within) => Health::Clean,
                (Residual::Within, Residual::Beyond) => Health::SolveError,
                (Residual::Beyond, _) => Health::Residual,
            }
        }
    }

    // Whether a recomputed quantity is within its tolerance of the system it claims to solve.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Residual {
        Within,
        Beyond,
    }

    impl Residual {
        // A NaN compares false, so it lands beyond.
        pub(crate) fn of(residual: f64, limit: f64) -> Residual {
            if residual <= limit {
                Residual::Within
            } else {
                Residual::Beyond
            }
        }

        pub(crate) fn and(self, other: Residual) -> Residual {
            match (self, other) {
                (Residual::Within, Residual::Within) => Residual::Within,
                _ => Residual::Beyond,
            }
        }
    }
}

/// Accept a warm child on its carried iterate for at most DRIFT_LIMIT incremental updates, because recomputing at every node costs more than the drift it catches.
pub(crate) mod trust {
    use crate::dual::basis;

    // How far the iterate can be trusted without recomputing it, and what that makes the current
    // solve check. The check is fixed when a solve begins, from the standing it begins with.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Trust {
        standing: Standing,
        check: Check,
        limit: u32,
    }

    impl Trust {
        pub(crate) fn new(limit: u32) -> Trust {
            Trust {
                standing: Standing::Unverified,
                check: Check::Every,
                limit,
            }
        }

        pub(crate) fn resume(&mut self, held: &Trust) {
            *self = *held;
        }

        pub(crate) fn begin(&mut self) {
            self.check = match self.standing {
                Standing::Verified(_) => Check::Guarded,
                Standing::Unverified | Standing::Priced => Check::Every,
            };
        }

        pub(crate) fn check(&self) -> Check {
            self.check
        }

        pub(crate) fn priced(&mut self) {
            self.standing = Standing::Priced;
        }

        pub(crate) fn standing(&self) -> Standing {
            self.standing
        }

        pub(crate) fn accept(&self) -> Accept {
            match self.check {
                Check::Guarded if !self.standing.due(self.limit) => Accept::Carry,
                Check::Guarded | Check::Every => Accept::Recheck,
            }
        }

        // An incremental update of x, y or d: a pivot, or x_B following moved bounds.
        pub(crate) fn updated(&mut self) {
            self.standing = self.standing.updated();
        }

        pub(crate) fn distrust(&mut self) {
            self.standing = Standing::Unverified;
        }

        pub(crate) fn verified(&mut self, verified: basis::Verified) {
            self.standing = match verified {
                basis::Verified::Trusted(_) => Standing::Verified(Drift::NONE),
                basis::Verified::Carried => self.standing,
                basis::Verified::Trouble(_) | basis::Verified::Cancelled => Standing::Unverified,
            };
        }
    }

    // How many incremental updates x, y and d have taken since they were last recomputed from
    // scratch and checked: each pivot, and each update of x_B for bounds moved between solves.
    // Each adds the rounding of its solves, so a verified iterate is trusted only for so many.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
    pub(crate) struct Drift(u32);

    impl Drift {
        const NONE: Drift = Drift(0);

        pub(crate) fn reaches(self, limit: u32) -> bool {
            self.0 >= limit
        }

        fn updated(self) -> Drift {
            Drift(self.0.saturating_add(1))
        }
    }

    // What an acceptance does with the iterate: carry it as the pivots left it, or recompute it from
    // scratch and check it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Accept {
        Carry,
        Recheck,
    }

    // Which acceptances and routine refactorisations of a solve recompute and check x, y and d. A
    // solve that starts from a verified iterate carries it, checking only when the drift guard is
    // due; any other solve checks at every one, as a cold solve must.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Check {
        Every,
        Guarded,
    }

    // How far the iterate can be trusted without recomputing it.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Standing {
        // Set by something the checks have not seen since: a new factor, a new basis, new costs, or
        // numerical trouble. The next acceptance recomputes x, y and d and checks them.
        Unverified,
        // y and d were freshly computed on the current factor under true costs (after an objective
        // switch), so the next solve's prologue need not reprice them again; x_B and acceptance still
        // run in full.
        Priced,
        // Recomputed from scratch and checked, then carried by incremental updates.
        Verified(Drift),
    }

    impl Standing {
        fn updated(self) -> Standing {
            match self {
                Standing::Unverified | Standing::Priced => Standing::Unverified,
                Standing::Verified(drift) => Standing::Verified(drift.updated()),
            }
        }

        // Whether an acceptance must recompute and check before it trusts the iterate.
        fn due(self, limit: u32) -> bool {
            match self {
                Standing::Unverified | Standing::Priced => true,
                Standing::Verified(drift) => drift.reaches(limit),
            }
        }
    }
}

/// Test fault-injection knobs for the factored basis and recovery ladder.
#[cfg(test)]
pub(crate) mod fault {
    use crate::dual::basis::recompute;
    use crate::index::Key as _;
    use crate::policy;
    use crate::{slot, sparse, state};

    // Faults a test injects into the factored basis to drive the recovery ladder.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Fault {
        pub(crate) singular: Singular,
        pub(crate) mismatch: Mismatch,
        pub(crate) check: Check,
        pub(crate) corruption: Corruption,
    }

    impl Fault {
        pub(crate) fn agreement(&self, agreement: policy::Agreement) -> policy::Agreement {
            match self.mismatch {
                Mismatch::Off => agreement,
                Mismatch::Always => policy::Agreement::Reject,
            }
        }

        pub(crate) fn health(&self, honest: recompute::Health) -> recompute::Health {
            self.check.health(honest)
        }

        // The matrix the next refactorisation sees: the first basic structural's column emptied,
        // which makes the basis singular, while the fault lasts.
        pub(crate) fn matrix(
            &mut self,
            state: &state::State,
            matrix: &sparse::Lines<slot::Row, f64>,
        ) -> Option<sparse::Lines<slot::Row, f64>> {
            if !self.singular.strikes() {
                return None;
            }

            let structurals = matrix.count();
            let emptied = state
                .partition()
                .positions()
                .map(|(_, var)| var.slot())
                .find(|&slot| slot < structurals as usize)?;
            Some(sparse::Lines::from_lines((0..structurals).map(|column| {
                matrix
                    .line(column)
                    .into_iter()
                    .flatten()
                    .filter(move |_| column as usize != emptied)
            })))
        }
    }

    // Which refactorisations come out singular: after `after` clean ones, the next `count`.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Singular {
        pub(crate) after: u32,
        pub(crate) count: u32,
    }

    impl Singular {
        // Whether this refactorisation is struck, counting it either way.
        pub(crate) fn strikes(&mut self) -> bool {
            if self.after > 0 {
                self.after -= 1;
                return false;
            }
            if self.count == 0 {
                return false;
            }

            self.count -= 1;
            true
        }
    }

    // What every rebuild check reports while the fault lasts.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Check {
        #[default]
        Honest,
        // The all-ones test solve misses, whatever the threshold.
        SolveError,
        // The residuals fail, whatever the threshold.
        Residual,
    }

    impl Check {
        pub(crate) fn health(self, honest: recompute::Health) -> recompute::Health {
            match (self, honest) {
                (Check::Honest, _) => honest,
                (Check::SolveError, recompute::Health::Clean) => recompute::Health::SolveError,
                (Check::SolveError, _) => honest,
                (Check::Residual, _) => recompute::Health::Residual,
            }
        }
    }

    // Whether a test corrupted the factor, which a refactorisation clears. The debug audit holds
    // incremental updates to a recomputation on the same factor, so it has nothing to say about one
    // broken on purpose; the checks a release build runs are what the corruption is meant to meet.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Corruption {
        #[default]
        Clean,
        Injected,
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) enum Mismatch {
        #[default]
        Off,
        // Every pivot's two computations disagree.
        Always,
    }
}
