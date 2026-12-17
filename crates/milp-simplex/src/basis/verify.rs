//! Verification loop, threshold escalation, singular fallback recovery, and unit tests for [`super::Basis`].
//!
//! Coordinates [`super::Basis::rebuild`], [`super::Basis::verify_primal`], and
//! [`super::Basis::verify_duals`] over [`super::maintenance::Trust`] and [`super::recovery::Recovery`],
//! refactoring or tightening Markowitz thresholds on residual/solve-error failures.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

use std::sync::atomic::AtomicBool;

use crate::basis::{maintenance, recovery, work};
use crate::factor::{self, policy as factor_policy};
use crate::state::partition;
use crate::{counter, scale, session, solve, state};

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

impl super::Basis {
    pub(crate) fn rebuild(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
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
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
        reason: factor_policy::Reason,
    ) -> Result<Verified, session::InvariantError> {
        self.verify_primal_scoped(env, pricing, budget, reason, partition::ColumnScope::All)
    }

    /// Restricted variant of [`super::Basis::verify_primal`] confining dual recomputation to `scope`.
    pub(crate) fn verify_primal_scoped(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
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
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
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
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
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
                budget.charge(work::Work::refactor(env.scaling.rows()));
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
            );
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
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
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
        budget.charge(work::Work::refactor(scaling.rows()));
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
}

#[cfg(test)]
mod tests {
    use crate::basis::{self, inverse, maintenance, verify};
    use crate::counter;
    use crate::factor::policy as factor_policy;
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
                verify::VerifyEnv {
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
        assert_eq!(
            verified,
            verify::Verified::Trouble(solve::Trouble::Residual)
        );
        assert_ne!(
            basis.trust().trigger(),
            maintenance::CheckTrigger::FreshOrLoad
        );
        let _ = verify::Moved::Kept;
    }

    #[test]
    fn routine_refactor_with_altered_costs_uses_check_routine_fast_path() {
        use crate::index::Key as _;

        let mut build = builder::Builder::new();
        let x0 = build.column(fixture::bounds(1, 5)).unwrap();
        let x1 = build.column(fixture::bounds(1, 5)).unwrap();
        build
            .row(fixture::terms([(x0, 2), (x1, 3)]), row::Range::AtLeast(5))
            .unwrap();
        let (build, _) = build.objective(fixture::terms([(x0, 1), (x1, 2)])).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let policy = policy::SimplexPolicy::default();

        let run = |perturb: bool, reason: factor_policy::Reason| {
            let mut st = state::State::slack(&model, &scaling);
            if perturb {
                st.perturb(slot::Var::from_slot(0), 0.25).unwrap();
                st.perturb(slot::Var::from_slot(1), 0.5).unwrap();
                assert_eq!(st.costs().altered_count(), 2);
            }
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
            let _ = basis.maintenance.recompute.take_passed();
            let mut budget = basis::Budget::new(solve::Pivots::new(64), basis::Work::NONE);
            let verified = basis
                .rebuild(
                    verify::VerifyEnv {
                        state: &mut st,
                        scaling: &scaling,
                        counters: &mut counters,
                        cancel: None,
                    },
                    &mut pricing,
                    &mut budget,
                    reason,
                )
                .unwrap();
            (verified, basis.maintenance.recompute.take_passed())
        };

        let (v_unperturbed, passes_unperturbed) = run(false, factor_policy::Reason::UpdateLimit);
        let (v_perturbed, passes_perturbed) = run(true, factor_policy::Reason::UpdateLimit);
        let (v_cut, passes_cut) = run(true, factor_policy::Reason::Cut);
        assert_eq!(
            v_unperturbed,
            verify::Verified::Trusted(verify::Moved::Refactored)
        );
        assert_eq!(
            v_perturbed,
            verify::Verified::Trusted(verify::Moved::Refactored)
        );
        assert_eq!(v_cut, verify::Verified::Trusted(verify::Moved::Refactored));
        assert_eq!(passes_perturbed, passes_unperturbed);
        assert!(passes_perturbed < passes_cut);
    }
}
