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
use crate::sparse::scattered;
use crate::state::{partition, primal};
use crate::{policy, scale, session, slot, solve, state};

pub(crate) mod inverse;
pub(crate) mod maintenance;
pub(crate) mod recompute;
pub(crate) mod recovery;
pub(crate) mod unscaled;
pub(crate) mod verification;
pub(crate) mod work;
pub(crate) mod workspace;

#[cfg(any(test, debug_assertions))]
pub(crate) use self::verification::Audit;
pub(crate) use self::work::{Budget, Debt, Work};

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

/// Provenance of an unfactored initial basis held by [`Basis`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum StartBasis {
    #[default]
    Slack,
    Crashed,
}

/// Whether the last solve's ending still describes the session iterate (`Factored`, `Stopped`,
/// `Troubled`, or `Lost`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Optimum {
    Factored,
    Stopped,
    Troubled,
    #[default]
    Lost,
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
    copied: u64,
    start_basis: StartBasis,
    #[cfg(any(test, debug_assertions))]
    audit: Audit,
}

/// Lean snapshot of the factored basis and maintenance state restored by a hold, omitting
/// scratch workspace, cycle recovery, recompute buffers, copy debt, and debug audits.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct HeldBasis {
    inverse: inverse::Inverse,
    fallback: maintenance::Fallback,
    trust: maintenance::Trust,
    tolerances: policy::SimplexPolicy,
}

impl HeldBasis {
    pub(crate) fn footprint(&self) -> u64 {
        self.inverse.footprint()
    }
}

impl Basis {
    pub(crate) fn new(scaling: &scale::Scaling, policy: policy::SimplexPolicy) -> Basis {
        Basis {
            inverse: inverse::Inverse::new(scaling, policy),
            workspace: workspace::Workspace::new(scaling),
            maintenance: maintenance::Maintenance::new(scaling.rows(), policy.acceptance.drift),
            recovery: recovery::Recovery::new(policy.refactor.cycle),
            tolerances: policy,
            copied: 0,
            start_basis: StartBasis::Slack,
            #[cfg(any(test, debug_assertions))]
            audit: Audit::new(scaling.rows()),
        }
    }

    pub(crate) fn footprint(&self) -> u64 {
        self.inverse.footprint()
    }

    /// Records copied-entry work from holds, resumes, loads, or renewals owed to the next solve.
    pub(crate) fn owe_copied(&mut self, entries: u64) {
        self.copied = self.copied.saturating_add(entries);
    }

    pub(crate) const fn pending_copied(&self) -> u64 {
        self.copied
    }

    #[cfg(test)]
    pub(crate) fn take_copied(&mut self) -> u64 {
        std::mem::take(&mut self.copied)
    }

    /// Flushes any pending copied-entry debt onto `clock` once as `CounterFamily::Engine`.
    pub(crate) fn settle_copied(&mut self, clock: &mut clock::DetClock) {
        let copied = std::mem::take(&mut self.copied);
        if copied > 0 {
            clock.record(clock::CounterFamily::Engine, copied);
        }
    }

    pub(crate) fn mark_crashed(&mut self) {
        self.start_basis = StartBasis::Crashed;
    }

    pub(crate) fn clear_start_basis(&mut self) {
        self.start_basis = StartBasis::Slack;
    }

    pub(crate) fn start_basis(&self) -> StartBasis {
        self.start_basis
    }

    #[cfg(test)]
    pub(crate) fn resume(&mut self, held: &Basis) {
        self.inverse.resume(&held.inverse);
        self.maintenance.resume(&held.maintenance);
        self.tolerances = held.tolerances;
        self.start_basis = StartBasis::Slack;
    }

    pub(crate) fn capture_hold(&self) -> HeldBasis {
        HeldBasis {
            inverse: self.inverse.clone(),
            fallback: self.maintenance.fallback.clone(),
            trust: self.maintenance.trust,
            tolerances: self.tolerances,
        }
    }

    pub(crate) fn overwrite_hold(&self, held: &mut HeldBasis) {
        held.inverse.resume(&self.inverse);
        held.fallback.clone_from(&self.maintenance.fallback);
        held.trust = self.maintenance.trust;
        held.tolerances = self.tolerances;
    }

    pub(crate) fn resume_hold(&mut self, held: &HeldBasis) {
        self.inverse.resume(&held.inverse);
        self.maintenance.fallback.clone_from(&held.fallback);
        self.maintenance.trust.resume(&held.trust);
        self.tolerances = held.tolerances;
        self.start_basis = StartBasis::Slack;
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

    pub(crate) fn distrust_for_load(&mut self) {
        self.maintenance.trust.distrust_for_load();
    }

    pub(crate) fn distrust_from_trouble(&mut self) {
        self.maintenance.trust.distrust_from_trouble();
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
        let prior_updates = self.inverse.updates();
        let factorised = self.inverse.refactor(state, scaling, cancel)?;
        if factorised == factor::Factorised::Cancelled {
            return Ok(factor::Factorised::Cancelled);
        }
        let _ = (prior_updates, reason);
        let escalate_verify = self.maintenance.trust.check() == maintenance::Check::Every;
        let verify_cost = if escalate_verify {
            let vars = u64::from(scaling.structurals()).saturating_add(u64::from(scaling.rows()));
            let nnz = u64::try_from(scaling.by_column().nonzeros()).unwrap_or(u64::MAX);
            vars.saturating_add(nnz).saturating_mul(2)
        } else {
            0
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
        self.recompute_duals_scoped(state, scaling, partition::ColumnScope::All)
    }

    pub(crate) fn recompute_duals_scoped(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        scope: partition::ColumnScope<'_>,
    ) -> Result<maintenance::Residual, session::InvariantError> {
        self.maintenance.recompute.duals_scoped(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.numerical.feasibility.dual,
            scope,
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
        let defer_rebuild_count = reason == factor_policy::Reason::PossiblyOptimal
            && self.inverse.updates() == 0
            && self.maintenance.trust.trigger() == maintenance::CheckTrigger::FreshOrLoad;
        if !defer_rebuild_count {
            env.counters.rebuilds.rebuilt(reason);
        }

        let verified = self.run_verification(
            Attempt::first(reason, self.maintenance.trust.check()),
            env,
            pricing,
            budget,
            VerifyOptions {
                adjust: maintenance::NonbasicAdjust::FlipDualInfeasible,
                scope: partition::ColumnScope::All,
                defer_rebuild_count,
            },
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
        self.verify_primal_scoped(env, pricing, budget, reason, partition::ColumnScope::All)
    }

    /// Restricted variant of [`Basis::verify_primal`] confining dual recomputation to `scope`.
    pub(crate) fn verify_primal_scoped(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl BasisPricing,
        budget: &mut Budget,
        reason: factor_policy::Reason,
        scope: partition::ColumnScope<'_>,
    ) -> Result<Verified, session::InvariantError> {
        let verified = self.run_verification(
            Attempt::first(reason, self.maintenance.trust.check()),
            env,
            pricing,
            budget,
            VerifyOptions {
                adjust: maintenance::NonbasicAdjust::Preserve,
                scope,
                defer_rebuild_count: false,
            },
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
            VerifyOptions {
                adjust: maintenance::NonbasicAdjust::FlipDualInfeasible,
                scope: partition::ColumnScope::All,
                defer_rebuild_count: false,
            },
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
        mut options: VerifyOptions<'_>,
    ) -> Result<Verified, session::InvariantError> {
        let mut moved = Moved::Kept;
        self.inverse.settle();

        loop {
            if let Some(reason) = attempt.refactors() {
                if options.defer_rebuild_count {
                    options.defer_rebuild_count = false;
                    env.counters.rebuilds.rebuilt(reason);
                }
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

            let (health, flipped) = self.health(
                attempt,
                moved,
                env.state,
                env.scaling,
                options.adjust,
                options.scope,
            )?;
            if flipped > 0 || matches!(attempt, Attempt::Refactored(_) | Attempt::Rechecked(_)) {
                pricing.invalidate();
            }
            match (health, attempt) {
                (maintenance::Health::Clean, Attempt::Carried(_)) => {
                    return Ok(Verified::Carried);
                }
                (maintenance::Health::Clean, _) => return Ok(Verified::Trusted(moved)),
                (
                    maintenance::Health::Residual,
                    Attempt::Current(factor_policy::Reason::PossiblyOptimal),
                ) if self.inverse.updates() > 0
                    && options.adjust == maintenance::NonbasicAdjust::FlipDualInfeasible
                    && self.recheck_marginal_degeneracy(env.state, env.scaling, pricing)? =>
                {
                    return Ok(Verified::Trusted(moved));
                }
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
                            && options.adjust == maintenance::NonbasicAdjust::Preserve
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
                            let dual = self.maintenance.recompute.refine_duals_scoped(
                                &mut self.inverse,
                                env.scaling,
                                env.state,
                                self.tolerances.acceptance.residual,
                                options.scope,
                            )?;
                            let solve = self.maintenance.recompute.solve_error(
                                &mut self.inverse,
                                env.scaling,
                                env.state,
                                self.tolerances.acceptance.solve_error,
                            )?;
                            let refined_health = maintenance::Health::of(refined.and(dual), solve);
                            #[cfg(test)]
                            let refined_health = self.inverse.health(refined_health);
                            if !matches!(refined_health, maintenance::Health::Residual) {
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
        scope: partition::ColumnScope<'_>,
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
                    maintenance::NonbasicAdjust::Preserve => recompute
                        .check_preserving_bounds_scoped(
                            &mut self.inverse,
                            scaling,
                            state,
                            &self.tolerances,
                            scope,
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

    #[cfg(test)]
    pub(crate) fn price_indexed(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        self.workspace.price_indexed(scaling, state)
    }

    pub(crate) fn price_indexed_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.workspace.price_indexed_scoped(scaling, state, scope)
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

    pub(crate) fn price_tau_for_pse_scoped(
        &mut self,
        scaling: &scale::Scaling,
        state: &state::State,
        scope: partition::ColumnScope<'_>,
    ) -> Result<(), session::InvariantError> {
        self.workspace
            .price_tau_for_pse_scoped(scaling, state, scope)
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

    fn recheck_marginal_degeneracy(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        pricing: &mut impl BasisPricing,
    ) -> Result<bool, session::InvariantError> {
        #[cfg(test)]
        if self.inverse.health(maintenance::Health::Clean) != maintenance::Health::Clean {
            return Ok(false);
        }
        let solve = self.maintenance.recompute.solve_error(
            &mut self.inverse,
            scaling,
            state,
            self.tolerances.acceptance.solve_error,
        )?;
        if solve != maintenance::Residual::Within {
            return Ok(false);
        }
        let flipped = self
            .maintenance
            .recompute
            .flip_infeasible_with_tol(state, policy::TIGHT_DUAL_TOLERANCE)?;
        if flipped > 0 {
            pricing.invalidate();
            self.maintenance
                .recompute
                .primal(&mut self.inverse, scaling, state)?;
        }
        let dual = self.maintenance.recompute.dual_residual(
            scaling,
            state,
            self.tolerances.acceptance.residual,
        )?;
        if dual != maintenance::Residual::Within {
            return Ok(false);
        }
        let (raw_p, denom_p) = self
            .maintenance
            .recompute
            .primal_residual_scaled(scaling, state)?;
        if !raw_p.is_finite() || !denom_p.is_finite() || denom_p <= 0.0 {
            return Ok(false);
        }
        let primal_inf_residual = raw_p / denom_p;
        let scaled_tol = self
            .tolerances
            .acceptance
            .residual
            .max(2.0 * primal_inf_residual)
            .min(policy::PRIMAL_RESIDUAL_SAFETY_CAP);
        Ok(primal_inf_residual <= scaled_tol)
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

#[derive(Clone, Copy)]
struct VerifyOptions<'a> {
    adjust: maintenance::NonbasicAdjust,
    scope: partition::ColumnScope<'a>,
    defer_rebuild_count: bool,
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

#[cfg(test)]
mod tests {
    use super as basis;
    use super::{inverse, maintenance};
    use crate::counter;
    use crate::factor::policy as factor_policy;
    use crate::index::Key as _;
    use crate::model::{
        row, {builder, fixture},
    };
    use crate::{policy, scale, session, slot, solve, state};

    struct DummyPricing(Vec<f64>);

    impl basis::BasisPricing for DummyPricing {
        fn invalidate(&mut self) {}
        fn refactor_boundary(&mut self) {}
        fn weight_slice(&self) -> (&[f64], maintenance::WeightTag) {
            (&self.0, maintenance::WeightTag::Exact)
        }
        fn restore_weights(
            &mut self,
            values: &[f64],
            _tag: maintenance::WeightTag,
        ) -> Result<(), session::InvariantError> {
            self.0.clear();
            self.0.extend_from_slice(values);
            Ok(())
        }
        fn reset_position(
            &mut self,
            _position: slot::Position,
        ) -> Result<(), session::InvariantError> {
            Ok(())
        }
    }

    #[test]
    fn verify_primal_rejects_trusted_when_refine_primals_sees_residual_fault() {
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let x1 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, 1), (x1, 2)])).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let policy = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, policy);
        let mut counters = counter::Counters::default();
        let mut pricing = DummyPricing(vec![1.0]);

        basis
            .factorise(
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                Some(factor_policy::Reason::Load),
                None,
            )
            .unwrap();
        basis.inverse_mut().inject(inverse::Fault {
            check: inverse::FaultCheck::Residual,
            ..inverse::Fault::default()
        });
        basis.begin();

        let mut budget = basis::Budget::new(solve::Pivots::new(64), basis::Work::NONE);
        let verified = basis
            .verify_primal(
                basis::VerifyEnv {
                    state: &mut st,
                    scaling: &scaling,
                    counters: &mut counters,
                    cancel: None,
                },
                &mut pricing,
                &mut budget,
                factor_policy::Reason::PossiblyOptimal,
            )
            .unwrap();
        assert_eq!(verified, basis::Verified::Trouble(solve::Trouble::Residual));
    }

    #[test]
    fn recheck_marginal_degeneracy_uses_tight_dual_tol_and_safety_cap() {
        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(0, 10)).unwrap();
        let x1 = build.column(fixture::bounds(0, 10)).unwrap();
        build
            .row(fixture::terms([(x0, 1), (x1, 1)]), row::Range::AtLeast(1))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, 1), (x1, 2)])).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let policy = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, policy);
        let mut counters = counter::Counters::default();
        let mut pricing = DummyPricing(vec![1.0]);

        basis
            .factorise(
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                Some(factor_policy::Reason::Load),
                None,
            )
            .unwrap();
        basis.begin();
        assert!(
            basis
                .recheck_marginal_degeneracy(&mut st, &scaling, &mut pricing)
                .unwrap()
        );

        let basic_slack = st
            .partition()
            .basic_at(slot::Position::from_slot(0))
            .unwrap();
        let small_perturbation = policy::PRIMAL_RESIDUAL_SAFETY_CAP * 0.25;
        st.primal_mut()
            .add(basic_slack, small_perturbation)
            .unwrap();
        assert!(
            basis
                .recheck_marginal_degeneracy(&mut st, &scaling, &mut pricing)
                .unwrap()
        );

        st.primal_mut().add(basic_slack, 1.0).unwrap();
        assert!(
            !basis
                .recheck_marginal_degeneracy(&mut st, &scaling, &mut pricing)
                .unwrap()
        );
    }
}
