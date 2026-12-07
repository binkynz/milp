//! Refactorise-and-check with logical repair of a singular basis. Refactorise a batch of appended rows once while owing, counting and saving what appending them one at a time would, because a caller that prices the engine's counters keeps its path and saves only the refactorisations.
//!
//! Typed rebuild reasons, verification on the current factor before refactorising (including dual-only verification after cost restoration that preserves CHUZR when no nonbasic flips), a sampled all-ones solve-error test with a cache, and batch-cut rowwise charging (`Rowwise`).
//!
//! # References
//!
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable implementation. Dissertation, Universität Paderborn.

use std::sync::atomic::AtomicBool;

use crate::dual::{
    basis, basis_fallback as fallback, inverse, iteration, pivot, pricing, recompute, trust,
    workspace,
};
use crate::engine::{self, tolerance};
use crate::factor::{self, policy, route};
use crate::index::Key as _;
use crate::{counter, scale, slot, solve, state};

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
    tolerances: tolerance::Tolerances,
}

impl<'b> Verification<'b> {
    pub(super) fn new(
        inverse: &'b mut inverse::Inverse,
        workspace: &'b mut workspace::Workspace,
        pricing: &'b mut pricing::Pricing,
        recompute: &'b mut recompute::Recompute,
        fallback: &'b mut fallback::Fallback,
        check: trust::Check,
        tolerances: tolerance::Tolerances,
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
        reason: Option<policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<iteration::Work>, engine::InvariantError> {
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
    ) -> Result<Option<iteration::Work>, engine::InvariantError> {
        let coverage = self.pricing.load(None);
        let Some(refactored) = self.refactor(state, scaling, counters, None, cancel)? else {
            return Ok(None);
        };
        let structurals = match state.partition().has_structurals(scaling.structurals()) {
            true => pricing::StructuralPresence::Present,
            false => pricing::StructuralPresence::Absent,
        };
        if coverage == pricing::Coverage::None && structurals == pricing::StructuralPresence::Absent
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
        carried: Option<&crate::engine::basis::Carried>,
    ) -> Result<iteration::Work, engine::InvariantError> {
        let coverage = self.pricing.load(carried);
        let Some(refactored) =
            self.refactor(state, scaling, counters, Some(policy::Reason::Load), None)?
        else {
            return Err(engine::InvariantError {
                at: "verification::load",
            });
        };
        let structurals = match state.partition().has_structurals(scaling.structurals()) {
            true => pricing::StructuralPresence::Present,
            false => pricing::StructuralPresence::Absent,
        };
        if coverage == pricing::Coverage::None && structurals == pricing::StructuralPresence::Absent
        {
            self.pricing.mark_exact();
        }

        let reweighed = self.pricing.reweigh(
            coverage.stale(scaling.rows(), self.inverse.factor_nonzeros(), structurals),
            self.inverse,
            self.workspace,
            self.tolerances.pricing.dse_weight_floor,
        )?;
        let stale = carried.map_or(&[][..], crate::engine::basis::Carried::stale);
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
    ) -> Result<iteration::Work, engine::InvariantError> {
        let Some(refactored) =
            self.refactor(state, scaling, counters, Some(policy::Reason::Cut), None)?
        else {
            return Err(engine::InvariantError {
                at: "verification::cut",
            });
        };
        let slot = u32::try_from(position.slot()).map_err(|_| engine::InvariantError {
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
    ) -> Result<iteration::Work, engine::InvariantError> {
        let Some(refactored) =
            self.refactor(state, scaling, counters, Some(policy::Reason::Cut), None)?
        else {
            return Err(engine::InvariantError {
                at: "verification::cuts",
            });
        };
        let slot = u32::try_from(first.slot()).map_err(|_| engine::InvariantError {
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
    ) -> Result<iteration::Work, engine::InvariantError> {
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
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<basis::Verified, engine::InvariantError> {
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
        reason: policy::Reason,
        cancel: Option<&AtomicBool>,
    ) -> Result<basis::Verified, engine::InvariantError> {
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
        reason: Option<policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<factor::Factorised, engine::InvariantError> {
        let factorised = self.inverse.refactor(state, scaling, cancel)?;
        if factorised == factor::Factorised::Cancelled {
            return Ok(factor::Factorised::Cancelled);
        }
        counters.rebuilds.refactored(reason);
        if reason != Some(policy::Reason::Cut) {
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
    ) -> Result<basis::Verified, engine::InvariantError> {
        let mut moved = basis::Moved::Kept;
        self.inverse.settle();

        loop {
            if let Some(reason) = attempt.refactors() {
                budget.charge(iteration::Work::refactor(scaling.rows()));
                let factorised = self.factorise(state, scaling, counters, Some(reason), cancel)?;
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

            let (health, flipped) = self.health(attempt, state, scaling)?;
            if flipped > 0 || matches!(attempt, Attempt::Refactored(_) | Attempt::Rechecked(_)) {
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
                    if threshold == policy::Threshold::Strictest {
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
    // nonbasic flips; every other attempt recomputes and checks x, y and d.
    fn health(
        &mut self,
        attempt: Attempt,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(recompute::Health, u32), engine::InvariantError> {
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
    ) -> Result<Singular, engine::InvariantError> {
        if self.inverse.halve_limit() == policy::Limit::Minimum {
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
            Some(policy::Reason::Backtrack),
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
    Current(policy::Reason),
    // Dual-only re-check on the current factor right after `Current` verified x and working costs
    // were restored to true costs: skips recomputing x and its residual when no nonbasic flips.
    CurrentDual(policy::Reason),
    Refactored(policy::Reason),
    Carried(policy::Reason),
    Rechecked(policy::Reason),
}

impl Attempt {
    fn first(reason: policy::Reason, check: trust::Check) -> Attempt {
        match (reason, check) {
            (policy::Reason::PossiblyOptimal | policy::Reason::PossiblyInfeasible, _) => {
                Attempt::Current(reason)
            }
            (
                policy::Reason::UpdateLimit
                | policy::Reason::FillGrowth
                | policy::Reason::Amortised,
                trust::Check::Guarded,
            ) => Attempt::Carried(reason),
            (
                policy::Reason::UpdateLimit
                | policy::Reason::FillGrowth
                | policy::Reason::Amortised
                | policy::Reason::PivotMismatch
                | policy::Reason::SmallDiagonal
                | policy::Reason::Load
                | policy::Reason::Cut
                | policy::Reason::Backtrack
                | policy::Reason::SolveError
                | policy::Reason::HiddenSlope,
                _,
            ) => Attempt::Refactored(reason),
        }
    }

    fn refactors(self) -> Option<policy::Reason> {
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
            Attempt::Current(policy::Reason::PossiblyOptimal)
            | Attempt::CurrentDual(policy::Reason::PossiblyOptimal) => {
                Attempt::Refactored(policy::Reason::PossiblyOptimal)
            }
            Attempt::Current(_)
            | Attempt::CurrentDual(_)
            | Attempt::Refactored(_)
            | Attempt::Carried(_)
            | Attempt::Rechecked(_) => Attempt::Refactored(policy::Reason::SolveError),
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
    ) -> Result<iteration::Work, engine::InvariantError> {
        let missing = engine::InvariantError {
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
        let factorised =
            verification.factorise(state, scaling, counters, Some(policy::Reason::Cut), None)?;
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
                    Some(policy::Reason::Cut),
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
            counters.rebuilds.refactored(Some(policy::Reason::Cut));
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
