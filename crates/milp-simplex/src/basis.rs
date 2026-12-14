//! Shared basis manager unifying LU factorization, workspace solves, maintenance, and recovery.
//!
//! Owned by [`crate::session::Session`] and borrowed mutably by both the dual and primal simplex
//! engines so basis factorisations, sparse/hypersparse FTRAN/BTRAN/PRICE operations, recomputation,
//! cycle/tabu recovery, and warm-start carry trust remain uniform without disturbing dual trajectories.
//!
//! # References
//!
//! - Uwe H. Suhl, Leena M. Suhl (1990). Computing sparse LU factorizations for large-scale linear programming bases. ORSA Journal on Computing 2(4):325-335.
//! - John J. Forrest, Jonathan A. Tomlin (1972). Updated triangular factors of the basis to maintain sparsity in the product form simplex method. Mathematical Programming 2(1):263-278.
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

use std::sync::atomic::AtomicBool;

use milp_core::clock;

use crate::counter::{self, diagnostics as counter_diag};
use crate::factor::{self, policy as factor_policy, route};
#[cfg(any(test, debug_assertions))]
use crate::index;
use crate::sparse::scattered;
use crate::state::primal;
use crate::{policy, scale, session, slot, solve, state};

pub(crate) mod inverse;
pub(crate) mod maintenance;
pub(crate) mod recovery;
pub(crate) mod verification;
pub(crate) mod workspace;

/// Callback bridge letting [`Basis`] synchronize engine-specific pricing weights on refactorisation,
/// basis repair, and fallback restore without coupling [`crate::basis`] to a specific solver.
pub(crate) trait BasisPricing {
    fn invalidate(&mut self);
    fn refactor_boundary(&mut self);
    fn weight_slice(&self) -> (&[f64], maintenance::WeightTag);
    fn restore_weights(
        &mut self,
        values: &[f64],
        tag: maintenance::WeightTag,
    ) -> Result<(), session::InvariantError>;
    fn reset_position(&mut self, position: slot::Position) -> Result<(), session::InvariantError>;
}

/// Shared basis machinery owned by [`crate::session::Session`] and loaned to active simplex
/// engines.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Basis {
    pub(crate) inverse: inverse::Inverse,
    pub(crate) workspace: workspace::Workspace,
    pub(crate) maintenance: maintenance::Maintenance,
    pub(crate) recovery: recovery::Recovery,
    tolerances: policy::SimplexPolicy,
    #[cfg(any(test, debug_assertions))]
    audit: Audit,
}

impl Basis {
    pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, policy),
            workspace: workspace::Workspace::new(scaling),
            maintenance: maintenance::Maintenance::new(scaling.rows(), policy.acceptance.drift),
            recovery: recovery::Recovery::new(policy.refactor.cycle),
            tolerances: policy,
            #[cfg(any(test, debug_assertions))]
            audit: Audit::new(scaling.rows()),
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.inverse.footprint()
    }

    pub(crate) fn resume(&mut self, held: &Basis) {
        self.inverse.resume(&held.inverse);
        self.maintenance.resume(&held.maintenance);
        self.tolerances = held.tolerances;
    }

    pub(crate) fn carry(&mut self, old: &Basis) {
        self.inverse.carry(&old.inverse);
    }

    #[cfg(test)]
    pub(crate) fn resumes_as(&self, other: &Basis) -> bool {
        self.inverse.resumes_as(&other.inverse)
            && self.maintenance.resumes_as(&other.maintenance)
            && self.tolerances == other.tolerances
    }

    pub(crate) fn begin(&mut self) {
        self.inverse.begin();
        self.maintenance.trust.begin();
    }

    pub(crate) fn trust(&self) -> maintenance::Trust {
        self.maintenance.trust
    }

    pub(crate) fn distrust(&mut self) {
        self.maintenance.trust.distrust();
    }

    pub(crate) fn priced(&mut self) {
        self.maintenance.trust.priced();
    }

    pub(crate) fn workspace(&self) -> &workspace::Workspace {
        &self.workspace
    }

    pub(crate) fn tolerances(&self) -> policy::SimplexPolicy {
        self.tolerances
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

    pub(crate) fn recovery(&self) -> &recovery::Recovery {
        &self.recovery
    }

    pub(crate) fn recovery_mut(&mut self) -> &mut recovery::Recovery {
        &mut self.recovery
    }

    /// Grows factor, scattered workspace, recomputation buffers, and audit buffers to match an
    /// extended scaling.
    pub(crate) fn grow(&mut self, scaling: &scale::Scaling) {
        self.inverse.grow(scaling);
        self.workspace = workspace::Workspace::new(scaling);
        self.maintenance.grow(scaling.rows());
        #[cfg(any(test, debug_assertions))]
        {
            self.audit = Audit::new(scaling.rows());
        }
    }

    pub(crate) fn refactor(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl BasisPricing,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Option<Work>, session::InvariantError> {
        self.maintenance.trust.distrust();
        pricing.invalidate();
        self.inverse.settle();

        if self.factorise(state, scaling, counters, pricing, reason, cancel)?
            == factor::Factorised::Cancelled
        {
            return Ok(None);
        }
        Ok(Some(Work::refactor(scaling.rows())))
    }

    /// Factorises the basis matrix and synchronizes `pricing` and the clean fallback snapshot.
    pub(crate) fn factorise(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl BasisPricing,
        reason: Option<factor_policy::Reason>,
        cancel: Option<&AtomicBool>,
    ) -> Result<factor::Factorised, session::InvariantError> {
        let factorised = self.inverse.refactor(state, scaling, cancel)?;
        if factorised == factor::Factorised::Cancelled {
            return Ok(factor::Factorised::Cancelled);
        }
        let verify_cost = match self.maintenance.trust.check() {
            maintenance::Check::Every => {
                let vars =
                    u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
                let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
                vars.saturating_add(nnz).saturating_mul(2)
            }
            maintenance::Check::Guarded => 0,
        };
        self.inverse.set_verify_cost(verify_cost);
        counters.rebuilds.refactored(reason);
        if reason != Some(factor_policy::Reason::Cut) {
            pricing.refactor_boundary();
        }

        let factor::Factorised::Repaired { replacements } = &factorised else {
            self.maintenance
                .fallback
                .save(state.partition(), pricing.weight_slice());
            return Ok(factorised);
        };
        counters.rebuilds.repaired();
        for &(position, _) in replacements {
            pricing.reset_position(position)?;
        }
        Ok(factorised)
    }

    pub(crate) fn primal(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        pricing: &mut impl BasisPricing,
    ) -> Result<bool, session::InvariantError> {
        if state.moved().tracking() != primal::Tracking::Tracked {
            pricing.invalidate();
            self.maintenance
                .recompute
                .primal(&mut self.inverse, scaling, state)?;
            return Ok(false);
        }
        if state.moved().is_empty() {
            return Ok(true);
        }

        if state.moved().has_nonbasics() {
            self.workspace
                .ftran_moved(&mut self.inverse, scaling, state)?;
            state.placement().follow(self.workspace.flip())?;
        }
        Ok(true)
    }

    pub(crate) fn recompute_primals(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        state.lose_moved();
        self.maintenance
            .recompute
            .primal_preserving_free(&mut self.inverse, scaling, state)
    }

    pub(crate) fn recompute_primals_shifted(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
        rhs_shift: &[f64],
    ) -> Result<(), session::InvariantError> {
        state.lose_moved();
        self.maintenance.recompute.primal_preserving_free_shifted(
            &mut self.inverse,
            scaling,
            state,
            rhs_shift,
        )
    }

    pub(crate) fn restore_carried(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<Restored, session::InvariantError> {
        if self.inverse.status() != inverse::Status::Factored {
            return Ok(Restored::Fallback);
        }

        self.maintenance.recompute.restore_carried(
            state,
            scaling,
            self.tolerances.numerical.feasibility.dual,
        )
    }

    pub(crate) fn reprice(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<(), session::InvariantError> {
        self.maintenance
            .recompute
            .reprice(&mut self.inverse, scaling, state, &self.tolerances)
    }

    pub(crate) fn recompute_duals(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.duals(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.numerical.feasibility.dual,
        )
    }

    /// Refines `x_B` on the factored basis using compensated full-residual FTRAN steps.
    pub(crate) fn refine_primals(
        &mut self,
        scaling: &scale::Scaling,
        state: &mut state::State,
    ) -> Result<(), session::InvariantError> {
        self.maintenance
            .recompute
            .refine_primals(&mut self.inverse, scaling, state)
    }

    pub(crate) fn test_factor(
        &mut self,
        state: &state::State,
        scaling: &scale::Scaling,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.solve_error(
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
            &mut self.maintenance.recompute,
            scaling,
            state,
            &self.tolerances,
        )
    }

    pub(crate) fn rebuild(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        env.counters.rebuilds.rebuilt(reason);

        self.verify(env, pricing, budget, reason)
    }

    pub(crate) fn verify(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        let verified = self.run_verification(
            Attempt::first(reason, self.maintenance.trust.check()),
            env,
            pricing,
            budget,
            maintenance::NonbasicAdjust::FlipDualInfeasible,
        )?;
        if verified != Verified::Carried {
            pricing.invalidate();
        }
        self.maintenance.trust.verified(verified);
        Ok(verified)
    }

    /// Re-verifies primal/dual residuals and LU solve error for primal simplex without flipping
    /// nonbasic bound assignments.
    pub(crate) fn verify_primal(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        let verified = self.run_verification(
            Attempt::first(reason, self.maintenance.trust.check()),
            env,
            pricing,
            budget,
            maintenance::NonbasicAdjust::Preserve,
        )?;
        if verified != Verified::Carried {
            pricing.invalidate();
        }
        self.maintenance.trust.verified(verified);
        Ok(verified)
    }

    pub(crate) fn verify_duals(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        let verified = self.run_verification(
            Attempt::CurrentDual(reason),
            env,
            pricing,
            budget,
            maintenance::NonbasicAdjust::FlipDualInfeasible,
        )?;
        self.maintenance.trust.verified(verified);
        Ok(verified)
    }

    fn run_verification(
        &mut self,
        mut attempt: Attempt,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        adjust: maintenance::NonbasicAdjust,
    ) -> Result<Verified, session::InvariantError> {
        let mut moved = Moved::Kept;
        self.inverse.settle();

        loop {
            if let Some(reason) = attempt.refactors() {
                budget.charge(Work::refactor(env.scaling.rows()));
                let factorised = self.factorise(
                    env.state,
                    env.scaling,
                    env.counters,
                    pricing,
                    Some(reason),
                    env.cancel,
                )?;
                let singular = match factorised {
                    factor::Factorised::Repaired { .. } => {
                        attempt = attempt.repaired();
                        Some(self.singular(
                            env.state,
                            env.scaling,
                            env.counters,
                            pricing,
                            budget,
                            env.cancel,
                        )?)
                    }
                    factor::Factorised::Complete => None,
                    factor::Factorised::Cancelled => return Ok(Verified::Cancelled),
                };
                moved = moved.then(match singular {
                    Some(Singular::Exhausted) => {
                        return Ok(Verified::Trouble(solve::Trouble::Singular));
                    }
                    Some(Singular::Cancelled) => return Ok(Verified::Cancelled),
                    Some(Singular::Backtracked(change)) => Moved::Backtracked(change),
                    Some(Singular::Repaired) => Moved::Repaired,
                    None => Moved::Refactored,
                });
            }

            let (health, flipped) = self.health(attempt, moved, env.state, env.scaling, adjust)?;
            if flipped > 0 || matches!(attempt, Attempt::Refactored(_) | Attempt::Rechecked(_)) {
                pricing.invalidate();
            }
            match (health, attempt) {
                (maintenance::Health::Clean, Attempt::Carried(_)) => {
                    return Ok(Verified::Carried);
                }
                (maintenance::Health::Clean, _) => return Ok(Verified::Trusted(moved)),
                (_, Attempt::Current(_) | Attempt::CurrentDual(_)) => {}
                (_, Attempt::Refactored(_) | Attempt::Carried(_) | Attempt::Rechecked(_)) => {
                    let threshold = match health {
                        maintenance::Health::SolveError => self.inverse.tighten_once(),
                        maintenance::Health::Clean | maintenance::Health::Residual => {
                            self.inverse.tighten()
                        }
                    };
                    if threshold == factor_policy::Threshold::Strictest {
                        if let Some(rechecked) = attempt.exhausted() {
                            attempt = rechecked;
                            continue;
                        }
                        if health == maintenance::Health::Residual
                            && adjust == maintenance::NonbasicAdjust::Preserve
                        {
                            self.maintenance.recompute.refine_primals(
                                &mut self.inverse,
                                env.scaling,
                                env.state,
                            )?;
                            let refined = self.maintenance.recompute.primal_residual(
                                env.scaling,
                                env.state,
                                self.tolerances.acceptance.residual,
                            )?;
                            let solve = self.maintenance.recompute.solve_error(
                                &mut self.inverse,
                                env.scaling,
                                env.state,
                                self.tolerances.acceptance.solve_error,
                            )?;
                            if maintenance::Health::of(refined, solve) == maintenance::Health::Clean
                                || refined == maintenance::Residual::Within
                            {
                                return Ok(Verified::Trusted(moved));
                            }
                        }
                        return Ok(match health {
                            maintenance::Health::Residual => {
                                Verified::Trouble(solve::Trouble::Residual)
                            }
                            maintenance::Health::Clean | maintenance::Health::SolveError => {
                                Verified::Trusted(moved)
                            }
                        });
                    }
                }
            }
            attempt = attempt.next();
        }
    }

    fn health(
        &mut self,
        attempt: Attempt,
        moved: Moved,
        state: &mut state::State,
        scaling: &scale::Scaling,
        adjust: maintenance::NonbasicAdjust,
    ) -> Result<(maintenance::Health, u32), session::InvariantError> {
        let clean_routine = moved == Moved::Refactored
            && matches!(
                attempt,
                Attempt::Refactored(
                    factor_policy::Reason::UpdateLimit
                        | factor_policy::Reason::Amortised
                        | factor_policy::Reason::FillGrowth
                )
            )
            && state.costs().altered_count() == 0;
        let recompute = &mut self.maintenance.recompute;
        let (health, flipped) = match attempt {
            Attempt::Carried(_) => {
                let solve = recompute.solve_error(
                    &mut self.inverse,
                    scaling,
                    state,
                    self.tolerances.acceptance.solve_error,
                )?;
                (
                    maintenance::Health::of(maintenance::Residual::Within, solve),
                    0,
                )
            }
            Attempt::CurrentDual(_) => {
                recompute.check_duals(&mut self.inverse, scaling, state, &self.tolerances)?
            }
            Attempt::Refactored(_)
                if clean_routine && adjust == maintenance::NonbasicAdjust::FlipDualInfeasible =>
            {
                (
                    recompute.check_routine(&mut self.inverse, scaling, state, &self.tolerances)?,
                    0,
                )
            }
            Attempt::Current(_) | Attempt::Refactored(_) | Attempt::Rechecked(_) => (
                match adjust {
                    maintenance::NonbasicAdjust::FlipDualInfeasible => {
                        recompute.check(&mut self.inverse, scaling, state, &self.tolerances)?
                    }
                    maintenance::NonbasicAdjust::Preserve => recompute.check_preserving_bounds(
                        &mut self.inverse,
                        scaling,
                        state,
                        &self.tolerances,
                    )?,
                },
                0,
            ),
        };

        #[cfg(test)]
        let health = self.inverse.health(health);
        Ok((health, flipped))
    }

    fn singular(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        cancel: Option<&AtomicBool>,
    ) -> Result<Singular, session::InvariantError> {
        if self.inverse.halve_limit() == factor_policy::Limit::Minimum {
            return Ok(Singular::Exhausted);
        }
        let Some((saved, change)) = self.maintenance.fallback.take() else {
            return Ok(Singular::Repaired);
        };

        let (weights, tag) = saved.restore(state)?;
        pricing.restore_weights(&weights, tag)?;
        budget.charge(Work::refactor(scaling.rows()));
        if self.factorise(
            state,
            scaling,
            counters,
            pricing,
            Some(factor_policy::Reason::Backtrack),
            cancel,
        )? == factor::Factorised::Cancelled
        {
            return Ok(Singular::Cancelled);
        }
        Ok(Singular::Backtracked(change))
    }

    pub(crate) fn btran_unit(
        &mut self,
        position: slot::Position,
    ) -> Result<(), session::InvariantError> {
        self.workspace.btran_unit(&mut self.inverse, position)
    }

    pub(crate) fn btran_rhs(
        &mut self,
        rhs: &scattered::Scattered<slot::Position>,
        purpose: route::Purpose,
    ) -> Result<(), session::InvariantError> {
        self.workspace.btran_rhs(&mut self.inverse, rhs, purpose)
    }

    pub(crate) fn price_indexed(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.workspace.price_indexed(scaling, state)
    }

    pub(crate) fn ftran_column(
        &mut self,
        scaling: &scale::Scaling,
        entering: slot::Var,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .ftran_entering(&mut self.inverse, scaling, entering)
    }

    #[cfg(test)]
    pub(crate) fn ftran_flip(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        flips: &[slot::Var],
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .ftran_flips(&mut self.inverse, scaling, state, flips)
    }

    pub(crate) fn btran_tau_for_pse(&mut self) -> Result<(), session::InvariantError> {
        self.workspace.btran_tau_for_pse(&mut self.inverse)
    }

    pub(crate) fn price_tau_for_pse(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.workspace.price_tau_for_pse(scaling, state)
    }

    pub(crate) fn primal_exchange(
        &mut self,
        position: slot::Position,
        entering: slot::Var,
    ) -> Result<Option<factor_policy::Reason>, session::InvariantError> {
        self.maintenance
            .fallback
            .changed(recovery::Change::new(position, entering));
        self.maintenance.trust.updated();

        self.inverse.update(position)
    }

    pub(crate) fn take_touched(&mut self) -> counter::Touched {
        let mut touched = self.inverse.take_touched();
        touched.linear.price = self.workspace.take_priced();
        touched.passes.recomputed = self.maintenance.recompute.take_passed();
        touched
    }

    pub(crate) fn take_clock_work_deltas(&mut self) -> counter::ClockWorkDeltas {
        let (factor, eliminated, replaced) = self.inverse.take_clock_work_deltas();
        counter::ClockWorkDeltas {
            factor,
            eliminated,
            replaced,
            ..counter::ClockWorkDeltas::default()
        }
    }

    pub(crate) fn drain_into(&mut self, diagnostics: &mut counter_diag::Diagnostics) {
        self.inverse.drain_into(diagnostics);
    }
}

/// Borrowed model/state environment passed into basis verification calls.
pub(crate) struct VerifyEnv<'e> {
    pub(crate) state: &'e mut state::State,
    pub(crate) scaling: &'e scale::Scaling,
    pub(crate) counters: &'e mut counter::Counters,
    pub(crate) cancel: Option<&'e AtomicBool>,
}

/// What a rebuild found: an iterate to carry on from, recomputed on a basis that may have moved or
/// carried across a fresh factor of the same basis, or the numerical trouble that ends the solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verified {
    Trusted(Moved),
    Carried,
    Trouble(solve::Trouble),
    Cancelled,
}

/// How a rebuild changed the basis other than by a pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Moved {
    /// Checked on the factor as it stood.
    Kept,
    /// Refactorised, the basis as it was.
    Refactored,
    /// Refactorised singular, and repaired with logicals in place of the dependent columns.
    Repaired,
    /// Back at the last clean basis, which the change it names led away from.
    Backtracked(recovery::Change),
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

/// Whether altered working costs were restored incrementally on the carried iterate, or must fall
/// back to a full from-scratch reprice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Restored {
    Carried,
    Fallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Attempt {
    Current(factor_policy::Reason),
    CurrentDual(factor_policy::Reason),
    Refactored(factor_policy::Reason),
    Carried(factor_policy::Reason),
    Rechecked(factor_policy::Reason),
}

impl Attempt {
    fn first(reason: factor_policy::Reason, check: maintenance::Check) -> Attempt {
        match (reason, check) {
            (
                factor_policy::Reason::PossiblyOptimal | factor_policy::Reason::PossiblyInfeasible,
                _,
            ) => Attempt::Current(reason),
            (
                factor_policy::Reason::UpdateLimit
                | factor_policy::Reason::FillGrowth
                | factor_policy::Reason::Amortised,
                maintenance::Check::Guarded,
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

    fn repaired(self) -> Attempt {
        match self {
            Attempt::Carried(reason) => Attempt::Refactored(reason),
            Attempt::Current(_)
            | Attempt::CurrentDual(_)
            | Attempt::Refactored(_)
            | Attempt::Rechecked(_) => self,
        }
    }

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Singular {
    Backtracked(recovery::Change),
    Repaired,
    Exhausted,
    Cancelled,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ClockOps {
    engine: u64,
    factorisation: u64,
    update: u64,
    setup: u64,
}

impl ClockOps {
    const ZERO: ClockOps = ClockOps {
        engine: 0,
        factorisation: 0,
        update: 0,
        setup: 0,
    };

    const fn plus(self, other: ClockOps) -> ClockOps {
        ClockOps {
            engine: self.engine.saturating_add(other.engine),
            factorisation: self.factorisation.saturating_add(other.factorisation),
            update: self.update.saturating_add(other.update),
            setup: self.setup.saturating_add(other.setup),
        }
    }

    fn flush(&mut self, clock: &mut clock::DetClock) {
        if self.engine > 0 {
            clock.record(
                clock::CounterFamily::Engine,
                std::mem::take(&mut self.engine),
            );
        }
        if self.factorisation > 0 {
            clock.record(
                clock::CounterFamily::Factorisation,
                std::mem::take(&mut self.factorisation),
            );
        }
        if self.update > 0 {
            clock.record(
                clock::CounterFamily::Update,
                std::mem::take(&mut self.update),
            );
        }
        if self.setup > 0 {
            clock.record(clock::CounterFamily::Setup, std::mem::take(&mut self.setup));
        }
    }
}

/// Deterministic budget tracker metering simplex pivot units and exact `DetClock` operation
/// deltas across a single solve chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Budget {
    limit: solve::Pivots,
    spent: Work,
    pending: ClockOps,
}

impl Budget {
    pub(crate) fn new(limit: solve::Pivots, owed: Work) -> Budget {
        Budget {
            limit,
            spent: owed,
            pending: owed.ops,
        }
    }

    pub(crate) fn charge(&mut self, work: Work) {
        self.spent = self.spent.plus(work);
        self.pending = self.pending.plus(work.ops);
    }

    pub(crate) fn charge_engine_ops(&mut self, ops: u64) {
        self.pending.engine = self.pending.engine.saturating_add(ops);
    }

    #[cfg(test)]
    pub(crate) fn exhausted(&self) -> bool {
        self.spent.reaches(self.limit)
    }

    pub(crate) fn poll_clock(&mut self, clock: &mut clock::DetClock) -> bool {
        self.pending.flush(clock);
        self.spent.reaches(self.limit) || clock.is_frame_expired()
    }
}

/// Work done between solves, such as loading a snapshot or appending a row, that the next solve
/// pays for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Debt(Work);

impl Debt {
    pub(crate) fn owe(&mut self, work: Work) {
        self.0 = self.0.plus(work);
    }

    pub(crate) fn settle(&mut self) -> Work {
        std::mem::take(&mut self.0)
    }
}

/// Deterministic work in pivot units plus exact `DetClock` operation counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Work {
    units: u32,
    ops: ClockOps,
}

impl Work {
    pub(crate) const NONE: Work = Work {
        units: 0,
        ops: ClockOps::ZERO,
    };
    pub(crate) const PIVOT: Work = Work {
        units: 1,
        ops: ClockOps {
            engine: clock::SIMPLEX_PIVOT_OPS,
            ..ClockOps::ZERO
        },
    };

    pub(crate) fn refactor(rows: u32) -> Work {
        Work {
            units: rows.div_ceil(policy::REFACTOR_PIVOT_CHARGE),
            ops: ClockOps {
                factorisation: u64::from(rows),
                ..ClockOps::ZERO
            },
        }
    }

    pub(crate) fn reweigh(positions: u32) -> Work {
        Work {
            units: positions.div_ceil(policy::DSE_RECOMPUTE_CHARGE),
            ops: ClockOps {
                update: u64::from(positions),
                ..ClockOps::ZERO
            },
        }
    }

    pub(crate) fn entries(nonzeros: u64) -> Work {
        let charge = u64::from(policy::APPEND_ENTRY_CHARGE);
        Work {
            units: u32::try_from(nonzeros.div_ceil(charge)).unwrap_or(u32::MAX),
            ops: if nonzeros == 0 {
                ClockOps::ZERO
            } else {
                ClockOps {
                    setup: nonzeros,
                    ..ClockOps::ZERO
                }
            },
        }
    }

    pub(crate) fn plus(self, other: Work) -> Work {
        Work {
            units: self.units.saturating_add(other.units),
            ops: self.ops.plus(other.ops),
        }
    }

    pub(crate) fn reaches(self, pivots: solve::Pivots) -> bool {
        self.units >= pivots.get()
    }
}

#[cfg(any(test, debug_assertions))]
#[derive(Clone, Debug, PartialEq)]
struct Audit {
    rows: scattered::Scattered<slot::Row>,
    solved: scattered::Scattered<slot::Position>,
    positions: scattered::Scattered<slot::Position>,
    duals: scattered::Scattered<slot::Row>,
}

#[cfg(any(test, debug_assertions))]
impl Audit {
    fn new(rows: u32) -> Audit {
        Audit {
            rows: scattered::Scattered::new(rows),
            solved: scattered::Scattered::new(rows),
            positions: scattered::Scattered::new(rows),
            duals: scattered::Scattered::new(rows),
        }
    }

    fn carried(
        &mut self,
        inverse: &mut inverse::Inverse,
        recompute: &mut maintenance::Recompute,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerances: &policy::SimplexPolicy,
    ) -> Result<(), session::InvariantError> {
        #[cfg(test)]
        if inverse.corruption() == inverse::FaultCorruption::Injected {
            return Ok(());
        }

        self.primal(
            inverse,
            scaling,
            state,
            tolerances.numerical.feasibility.primal,
        )?;

        let primal = recompute.unobserved(|recompute| {
            recompute.primal_residual(scaling, state, tolerances.acceptance.residual)
        })?;
        let dual = Audit::dual_residual(scaling, state, tolerances.acceptance.residual)?;
        if primal.and(dual) != maintenance::Residual::Within {
            return Err(session::InvariantError {
                at: "audit::carried residual",
            });
        }

        let costs = state.costs();
        let widened = scale::Scaling::power(costs.activated().saturating_sub(costs.exponent()));
        self.duals(
            inverse,
            scaling,
            state,
            tolerances.numerical.feasibility.dual * widened,
        )
    }

    fn primal(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let drifted = session::InvariantError {
            at: "audit::primal",
        };

        self.rows.clear();
        let mut largest: f64 = 0.0;
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let value = state.primal().value(var)?;
            largest = maintenance::Recompute::larger(largest, value);
            if value != 0.0 {
                scaling.add_column(var, -value, &mut self.rows)?;
            }
        }
        self.rows.tidy();
        let (rows, solved) = (&self.rows, &mut self.solved);
        inverse.unobserved(|inverse| inverse.ftran(rows, solved, route::Purpose::Primal))?;
        self.rows.clear();

        let bound = largest * scaling.largest();
        for (position, var) in state.partition().positions() {
            let fresh = self.solved.value(position).ok_or(drifted)?;
            let carried = state.primal().value(var)?;
            if maintenance::Residual::of(
                (fresh - carried).abs(),
                tolerance * (1.0 + fresh.abs() + bound),
            ) != maintenance::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    fn duals(
        &mut self,
        inverse: &mut inverse::Inverse,
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<(), session::InvariantError> {
        let drifted = session::InvariantError { at: "audit::duals" };

        self.positions.clear();
        let mut largest_cost: f64 = 0.0;
        for (position, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest_cost = maintenance::Recompute::larger(largest_cost, cost);
            if cost != 0.0 {
                self.positions
                    .add(position, cost, scattered::Mode::Sparse)?;
            }
        }
        self.positions.tidy();
        let (positions, duals) = (&self.positions, &mut self.duals);
        inverse.unobserved(|inverse| inverse.btran(positions, duals, route::Purpose::Dual))?;
        self.positions.clear();

        let mut fresh = index::Vec::new();
        fresh.fill(state.partition().rows(), 0.0);
        for (row, value) in self.duals.entries() {
            if !value.is_finite() {
                return Err(drifted);
            }
            *fresh.get_mut(row).ok_or(drifted)? = value;
        }
        for (var, status) in state.partition().statuses() {
            if matches!(status, state::partition::Status::Basic(_)) {
                continue;
            }
            let cost = state.costs().working(var)?;
            let mut dot = 0.0;
            let mut abs_dot = 0.0;
            for (row, value) in scaling.entries(var)? {
                let y = fresh.get(row).copied().ok_or(drifted)?;
                let term = value * y;
                dot += term;
                abs_dot += term.abs();
            }
            let d = cost - dot;
            let carried = state.price().reduced(var)?;
            let scale = maintenance::Recompute::larger(
                maintenance::Recompute::larger(largest_cost, cost),
                abs_dot,
            );
            if maintenance::Residual::of((d - carried).abs(), tolerance * (1.0 + d.abs() + scale))
                != maintenance::Residual::Within
            {
                return Err(drifted);
            }
        }
        Ok(())
    }

    fn dual_residual(
        scaling: &scale::Scaling,
        state: &state::State,
        tolerance: f64,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        let mut residual: f64 = 0.0;
        let mut largest: f64 = 0.0;

        for (_, var) in state.partition().positions() {
            let cost = state.costs().working(var)?;
            largest = maintenance::Recompute::larger(largest, cost);
            residual = maintenance::Recompute::larger(
                residual,
                cost - scaling.dot(var, state.price().y())?,
            );
        }
        Ok(maintenance::Residual::of(
            residual,
            tolerance * (1.0 + largest),
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::basis::{self, inverse, maintenance};
    use crate::index::Key as _;
    use crate::model::{
        row, {builder, fixture},
    };
    use crate::policy;
    use crate::sparse::scattered;
    use crate::{bound, slot, solve};

    #[test]
    fn carried_audit_allows_cancellation_from_large_coefficients_and_costs() {
        let big = 1_i64 << 40;
        let a_x = 7_i64 << 20;
        let mut build = builder::Builder::new();
        let x = build.column(fixture::bounds(0, 10)).unwrap();
        let y = build.column(fixture::bounds(0, 2)).unwrap();
        let z = build.column(fixture::bounds(0, 2)).unwrap();
        let w = build.column(fixture::bounds(0, 10)).unwrap();
        let u = build.column(fixture::bounds(0, 2)).unwrap();
        build
            .row(
                fixture::terms([(x, a_x), (y, big), (z, -big + 3)]),
                row::Range::Equal(a_x + 3),
            )
            .unwrap();
        build
            .row(fixture::terms([(w, 7), (u, 7)]), row::Range::Equal(21))
            .unwrap();
        let (build, _) = build
            .objective(fixture::terms([
                (x, 1_i64 << 20),
                (y, big),
                (z, big),
                (w, big),
                (u, big - (1_i64 << 24)),
            ]))
            .unwrap();
        let model = Arc::new(build.build());

        let mut engine =
            crate::session::Session::new(Arc::clone(&model), policy::SimplexPolicy::default());
        let request = solve::Request {
            budget: solve::Budget::new(solve::Pivots::new(1_000)),
            cutoff: None,
            bound: solve::Bound::Each,
        };
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));

        let _ = engine.tighten(y, bound::Side::Lower, 1).unwrap();
        let _ = engine.tighten(z, bound::Side::Lower, 1).unwrap();
        let before = engine.counters();
        assert!(matches!(
            engine.solve(request).unwrap(),
            solve::Outcome::Optimal(_)
        ));
        assert!(engine.counters().search.carried_acceptances > before.search.carried_acceptances);

        let scaling = engine.scaling();
        let mut state = engine.state().clone();
        let mut inv = inverse::Inverse::new(
            scaling,
            policy::SimplexPolicy {
                hypersparsity: policy::Hypersparsity::Off,
                ..policy::SimplexPolicy::default()
            },
        );
        inv.refactor(&mut state, scaling, None).unwrap();
        let mut recompute = maintenance::Recompute::new(scaling.rows());
        let tolerances = policy::SimplexPolicy::default();
        recompute
            .check(&mut inv, scaling, &mut state, &tolerances)
            .unwrap();

        let x_var = slot::Var::from_slot(0);
        let u_var = slot::Var::from_slot(4);
        let pos = match state.partition().status(x_var).unwrap() {
            crate::state::partition::Status::Basic(pos) => pos,
            other => panic!("expected x basic, got {other:?}"),
        };
        let fresh_x = state.primal().value(x_var).unwrap();
        let fresh_u_d = state.price().reduced(u_var).unwrap();
        let primal_drift = 5e-5;
        let dual_drift = 2e-5;
        let load_x = |state: &mut crate::state::State, delta: f64| {
            let mut drifted_x = scattered::Scattered::new(scaling.rows());
            for (position, var) in state.partition().positions() {
                let value = if position == pos {
                    fresh_x + delta
                } else {
                    state.primal().value(var).unwrap()
                };
                drifted_x
                    .add(position, value, scattered::Mode::Sparse)
                    .unwrap();
            }
            state.load_basics(&drifted_x).unwrap();
        };
        load_x(&mut state, primal_drift);
        state.set_reduced(u_var, fresh_u_d + dual_drift).unwrap();

        let mut audit = basis::Audit::new(scaling.rows());
        audit
            .carried(&mut inv, &mut recompute, scaling, &state, &tolerances)
            .unwrap();

        state.set_reduced(u_var, fresh_u_d + 5e-4).unwrap();
        assert_eq!(
            audit.carried(&mut inv, &mut recompute, scaling, &state, &tolerances),
            Err(crate::session::InvariantError { at: "audit::duals" })
        );

        state.set_reduced(u_var, fresh_u_d).unwrap();
        load_x(&mut state, 1e-3);
        assert_eq!(
            audit.carried(&mut inv, &mut recompute, scaling, &state, &tolerances),
            Err(crate::session::InvariantError {
                at: "audit::primal"
            })
        );
    }
}
