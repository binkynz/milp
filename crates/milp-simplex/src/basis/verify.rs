//! Verification loop, threshold escalation, singular fallback recovery, and unit tests for [`super::Basis`].
//!
//! Coordinates [`super::Basis::rebuild`], [`super::Basis::verify_primal`], and
//! [`super::Basis::verify_duals`] over [`super::maintenance::Trust`] and [`super::recovery::Recovery`],
//! refactoring or tightening Markowitz thresholds on residual/solve-error failures.
//!
//! # References
//!
//! - Robert E. Bixby (2002). Solving real-world linear programs: a decade and more of progress. Operations Research 50(1):3-15.

use std::ops::ControlFlow;

use milp_core::clock;

use crate::basis::{maintenance, recovery, work};
use crate::factor::{self, policy as factor_policy};
use crate::state::partition;
use crate::{counter, scale, session, solve, state};

/// Borrowed model/state environment passed into basis verification calls.
pub(crate) struct VerifyEnv<'e> {
    pub(crate) state: &'e mut state::State,
    pub(crate) scaling: &'e scale::Scaling,
    pub(crate) counters: &'e mut counter::Counters,
    pub(crate) cancel: Option<&'e clock::CancelToken>,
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
    scope: partition::scope::ColumnScope<'a>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreakOutcome {
    CleanRoutine,
    Reset,
    Preserve,
}

impl StreakOutcome {
    fn of(attempt: Attempt, moved: Moved, health: maintenance::Health) -> StreakOutcome {
        if moved == Moved::Repaired
            || matches!(
                health,
                maintenance::Health::SolveError | maintenance::Health::Residual
            )
        {
            return StreakOutcome::Reset;
        }
        match (attempt, moved, health) {
            (
                Attempt::Refactored(
                    factor_policy::Reason::UpdateLimit
                    | factor_policy::Reason::Amortised
                    | factor_policy::Reason::FillGrowth,
                ),
                Moved::Refactored,
                maintenance::Health::Clean,
            ) => StreakOutcome::CleanRoutine,
            _ => StreakOutcome::Preserve,
        }
    }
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
                scope: partition::scope::ColumnScope::All,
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
        self.verify_primal_scoped(
            env,
            pricing,
            budget,
            reason,
            partition::scope::ColumnScope::All,
        )
    }

    /// Restricted variant of [`super::Basis::verify_primal`] confining dual recomputation to `scope`.
    pub(crate) fn verify_primal_scoped(
        &mut self,
        env: VerifyEnv<'_>,
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
        reason: factor_policy::Reason,
        scope: partition::scope::ColumnScope<'_>,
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
                scope: partition::scope::ColumnScope::All,
                defer_rebuild_count: false,
            },
        )?;
        self.maintenance.trust.verified(verified);
        Ok(verified)
    }

    /// Checks dual feasibility after restoring costs without flipping any nonbasic variable.
    /// Returns `true` when the current factor is clean and dual-feasible as it stands; otherwise
    /// leaves the basis primal-feasible for cleanup.
    pub(crate) fn verify_duals_if_feasible(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
    ) -> Result<bool, session::InvariantError> {
        let (health, infeasible) = self.maintenance.recompute.check_duals_preserving(
            &mut self.inverse,
            scaling,
            state,
            &self.tolerances.policy,
        )?;
        if health == maintenance::Health::Clean && !infeasible {
            self.maintenance
                .trust
                .verified(Verified::Trusted(Moved::Kept));
            return Ok(true);
        }
        Ok(false)
    }

    fn run_verification(
        &mut self,
        mut attempt: Attempt,
        mut env: VerifyEnv<'_>,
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
                match self.refactor_for_check(&mut attempt, &mut env, pricing, budget, reason)? {
                    ControlFlow::Break(verified) => return Ok(verified),
                    ControlFlow::Continue(change) => moved = moved.then(change),
                }
            }

            let (health, flipped) = self.health(
                attempt,
                moved,
                env.state,
                env.scaling,
                options.adjust,
                options.scope,
            )?;
            match StreakOutcome::of(attempt, moved, health) {
                StreakOutcome::CleanRoutine => self.inverse.record_clean_refactor(),
                StreakOutcome::Reset => self.inverse.reset_clean_streak(),
                StreakOutcome::Preserve => {}
            }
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
                        if health == maintenance::Health::Residual {
                            let refined = self.maintenance.recompute.check_refined(
                                &mut self.inverse,
                                env.scaling,
                                env.state,
                                &self.tolerances.policy,
                                (options.adjust, options.scope),
                            )?;
                            if refined != maintenance::Health::Residual {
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

    // Refactorises for a check, repairing a singular basis: how the basis moved, or the verdict
    // when it could not be factorised.
    fn refactor_for_check(
        &mut self,
        attempt: &mut Attempt,
        env: &mut VerifyEnv<'_>,
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
        reason: factor_policy::Reason,
    ) -> Result<ControlFlow<Verified, Moved>, session::InvariantError> {
        budget.charge(work::Work::refactor(env.scaling.rows()));
        let factorised = self.factorise(
            env.state,
            env.scaling,
            env.counters,
            pricing,
            Some(reason),
            env.cancel,
        )?;
        match factorised {
            factor::Factorised::Complete => return Ok(ControlFlow::Continue(Moved::Refactored)),
            factor::Factorised::Cancelled => return Ok(ControlFlow::Break(Verified::Cancelled)),
            factor::Factorised::Repaired { .. } => {}
        }
        *attempt = attempt.repaired();
        let singular = self.singular(
            env.state,
            env.scaling,
            env.counters,
            pricing,
            budget,
            env.cancel,
        )?;
        Ok(match singular {
            Singular::Exhausted => ControlFlow::Break(Verified::Trouble(solve::Trouble::Singular)),
            Singular::Cancelled => ControlFlow::Break(Verified::Cancelled),
            Singular::Backtracked(change) => ControlFlow::Continue(Moved::Backtracked(change)),
            Singular::Repaired => ControlFlow::Continue(Moved::Repaired),
        })
    }

    fn health(
        &mut self,
        attempt: Attempt,
        moved: Moved,
        state: &mut state::State,
        scaling: &scale::Scaling,
        adjust: maintenance::NonbasicAdjust,
        scope: partition::scope::ColumnScope<'_>,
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
                    self.tolerances.policy.acceptance.solve_error,
                )?;
                (
                    maintenance::Health::of(maintenance::Residual::Within, solve),
                    0,
                )
            }
            Attempt::CurrentDual(_) => {
                recompute.check_duals(&mut self.inverse, scaling, state, &self.tolerances.policy)?
            }
            Attempt::Refactored(_)
                if clean_routine && adjust == maintenance::NonbasicAdjust::FlipDualInfeasible =>
            {
                (
                    recompute.check_routine(
                        &mut self.inverse,
                        scaling,
                        state,
                        &self.tolerances.policy,
                    )?,
                    0,
                )
            }
            Attempt::Current(factor_policy::Reason::PossiblyOptimal)
                if self.maintenance.trust.standing() == maintenance::Standing::Computed
                    && adjust == maintenance::NonbasicAdjust::FlipDualInfeasible
                    && recompute.check_held(
                        &mut self.inverse,
                        scaling,
                        state,
                        &self.tolerances.policy,
                    )? =>
            {
                (maintenance::Health::Clean, 0)
            }
            Attempt::Current(_) | Attempt::Refactored(_) | Attempt::Rechecked(_) => (
                match adjust {
                    maintenance::NonbasicAdjust::FlipDualInfeasible => recompute.check(
                        &mut self.inverse,
                        scaling,
                        state,
                        &self.tolerances.policy,
                    )?,
                    maintenance::NonbasicAdjust::Preserve => recompute
                        .check_preserving_bounds_scoped(
                            &mut self.inverse,
                            scaling,
                            state,
                            &self.tolerances.policy,
                            scope,
                        )?,
                },
                0,
            ),
        };

        Ok((health, flipped))
    }

    fn singular(
        &mut self,
        state: &mut state::State,
        scaling: &scale::Scaling,
        counters: &mut counter::Counters,
        pricing: &mut impl super::BasisPricing,
        budget: &mut work::Budget,
        cancel: Option<&clock::CancelToken>,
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
    use std::sync::Arc;

    use milp_core::{clock, index::Key as _};

    use crate::basis::{self, maintenance, verify};
    use crate::counter;
    use crate::factor::policy as factor_policy;
    use crate::model::{builder, column, fixture, row};
    use crate::state::partition;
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
    fn verify_primal_distrusts_on_residual_trouble_via_public_transition() {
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

        let mut budget = basis::work::Budget::new(solve::Pivots::new(64), basis::work::Work::NONE);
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
        assert_eq!(verified, verify::Verified::Trusted(verify::Moved::Kept));

        basis.distrust_from_trouble();
        assert_ne!(
            basis.trust().trigger(),
            maintenance::CheckTrigger::FreshOrLoad
        );
    }

    // B, the first four columns, links two [[1000, 999], [999, 998]] blocks, so |y| reaches ~1e12:
    // rounding alone leaves c_B - Bᵀy far beyond the residual limit at every LU threshold. Each
    // `twins` pair adds a nonbasic column `scale` times a basic one, whose exact d is `reduced`.
    const LINKED: [([i64; 4], i64); 4] = [
        ([1000, 999, 0, 0], 1),
        ([999, 998, 0, 0], 3),
        ([1000, 0, 1000, 999], 1),
        ([0, 0, 999, 998], 7),
    ];

    fn linked_blocks(
        scale: i64,
        twins: &[(usize, i64)],
    ) -> (scale::Scaling, state::State, Vec<column::Id>) {
        let twins = twins.iter().map(|&(of, reduced)| {
            let (column, cost) = *LINKED.get(of).unwrap();
            (column.map(|a| scale * a), scale * cost + reduced)
        });
        let columns: Vec<_> = LINKED.into_iter().chain(twins).collect();
        let mut build = builder::Builder::new();
        let ids: Vec<_> = columns
            .iter()
            .map(|_| build.column(fixture::bounds(0, 10)).unwrap())
            .collect();
        let rows: [_; 4] = std::array::from_fn(|row| {
            let terms = ids
                .iter()
                .zip(&columns)
                .map(|(&id, (a, _))| (id, *a.get(row).unwrap()));
            let terms = terms.filter(|&(_, a)| a != 0);
            build
                .row(fixture::terms(terms), row::Range::Equal(1))
                .unwrap()
        });
        let costs = ids.iter().zip(&columns).map(|(&id, &(_, cost))| (id, cost));
        let (build, _) = build.objective(fixture::terms(costs)).unwrap();
        let model = build.build();
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut partition = st.partition().clone();
        for (row, &var) in rows.into_iter().zip(&ids) {
            let row: slot::Row = row.into();
            partition
                .exchange(
                    slot::Position::from_slot(row.slot() as u32),
                    var.into(),
                    partition::Status::Lower,
                )
                .unwrap();
        }
        st.placement().restore(partition).unwrap();
        (scaling, st, ids)
    }

    // The factor is sound, and refining y must show it to the dual simplex as it does to the
    // primal simplex.
    #[test]
    fn dual_verification_refines_large_duals_before_giving_up() {
        for adjust in [
            maintenance::NonbasicAdjust::FlipDualInfeasible,
            maintenance::NonbasicAdjust::Preserve,
        ] {
            let (scaling, mut st, _) = linked_blocks(1, &[]);
            let mut basis = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
            let mut counters = counter::Counters::default();
            let mut pricing = DummyPricing(vec![1.0; 4]);
            let mut budget =
                basis::work::Budget::new(solve::Pivots::new(64), basis::work::Work::NONE);
            basis.begin();
            let env = verify::VerifyEnv {
                state: &mut st,
                scaling: &scaling,
                counters: &mut counters,
                cancel: None,
            };
            let reason = factor_policy::Reason::UpdateLimit;
            let verified = match adjust {
                maintenance::NonbasicAdjust::FlipDualInfeasible => {
                    basis.rebuild(env, &mut pricing, &mut budget, reason)
                }
                maintenance::NonbasicAdjust::Preserve => {
                    basis.verify_primal(env, &mut pricing, &mut budget, reason)
                }
            };
            assert_eq!(
                verified.unwrap(),
                verify::Verified::Trusted(verify::Moved::Refactored),
                "{adjust:?}"
            );
            assert!(
                counters.rebuilds.refactors > 1,
                "{adjust:?} met the limit unrefined"
            );
        }
    }

    // Rounding in y gives a twin a d of the wrong sign, so the full check rests it on the wrong
    // bound; the refined d must move it to the other one, and x_B must follow.
    #[test]
    fn refined_duals_flip_the_nonbasic_that_rounding_misplaced() {
        let (scaling, mut st, ids) = linked_blocks(10_000, &[(2, 3), (2, -3)]);
        let statuses = |st: &state::State| {
            let twins = ids.iter().skip(LINKED.len());
            twins
                .map(|&id| st.partition().status(id.into()).unwrap())
                .collect::<Vec<_>>()
        };

        let tolerances = policy::SimplexPolicy::default();
        let mut basis = basis::Basis::new(&scaling, tolerances);
        basis.inverse.refactor(&mut st, &scaling, None).unwrap();
        let recompute = &mut basis.maintenance.recompute;
        let checked = recompute
            .check(&mut basis.inverse, &scaling, &mut st, &tolerances)
            .unwrap();
        assert_eq!(checked, maintenance::Health::Residual);
        assert_eq!(statuses(&st), [partition::Status::Lower; 2]);

        let refined = recompute
            .check_refined(
                &mut basis.inverse,
                &scaling,
                &mut st,
                &tolerances,
                (
                    maintenance::NonbasicAdjust::FlipDualInfeasible,
                    partition::scope::ColumnScope::All,
                ),
            )
            .unwrap();
        assert_ne!(refined, maintenance::Health::Residual);
        assert_eq!(
            statuses(&st),
            [partition::Status::Lower, partition::Status::Upper]
        );
    }

    #[test]
    fn routine_refactor_with_altered_costs_uses_check_routine_fast_path() {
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
            let mut budget =
                basis::work::Budget::new(solve::Pivots::new(64), basis::work::Work::NONE);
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

    #[test]
    fn clean_routine_refactors_recover_halved_limit_without_lowering_thresholds() {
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
        let mut basis = basis::Basis::new(&scaling, policy::SimplexPolicy::default());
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
        assert_eq!(
            basis.inverse_mut().tighten(),
            factor_policy::Threshold::Raised
        );
        let raised_threshold = basis.inverse().ladder().0;
        let raised_base = basis.inverse().base_threshold();
        assert!(raised_threshold > policy::LU_THRESHOLDS[0]);
        assert_eq!(raised_base.to_bits(), raised_threshold.to_bits());

        assert_eq!(
            basis.inverse_mut().halve_limit(),
            factor_policy::Limit::Halved
        );
        let halved = basis.inverse().ladder().2;
        assert_eq!(halved, 50);

        let mut budget = basis::work::Budget::new(solve::Pivots::new(64), basis::work::Work::NONE);
        fn rebuild_with(
            basis: &mut basis::Basis,
            st: &mut state::State,
            scaling: &scale::Scaling,
            counters: &mut counter::Counters,
            pricing: &mut DummyPricing,
            budget: &mut basis::work::Budget,
            reason: factor_policy::Reason,
        ) -> verify::Verified {
            basis
                .rebuild(
                    verify::VerifyEnv {
                        state: st,
                        scaling,
                        counters,
                        cancel: None,
                    },
                    pricing,
                    budget,
                    reason,
                )
                .unwrap()
        }

        // `Attempt::Current` on clean `PossiblyOptimal` preserves streak without incrementing.
        assert_eq!(
            rebuild_with(
                &mut basis,
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                &mut budget,
                factor_policy::Reason::PossiblyOptimal,
            ),
            verify::Verified::Trusted(verify::Moved::Kept)
        );
        assert_eq!(basis.inverse().clean_streak(), 0);

        // `Attempt::Carried` (`Check::Guarded`) preserves streak without incrementing.
        basis.maintenance.trust.begin();
        assert_eq!(basis.trust().check(), maintenance::Check::Guarded);
        assert_eq!(
            rebuild_with(
                &mut basis,
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                &mut budget,
                factor_policy::Reason::UpdateLimit,
            ),
            verify::Verified::Carried
        );
        assert_eq!(basis.inverse().clean_streak(), 0);

        // Switch trust check back to `Check::Every` without resetting `inverse` policy.
        basis.distrust();
        basis.maintenance.trust.begin();
        assert_eq!(basis.trust().check(), maintenance::Check::Every);

        // `Attempt::Refactored` with `UpdateLimit`, `Amortised`, and `FillGrowth` under
        // `Check::Every` and `Moved::Refactored` advances the streak and doubles the halved limit
        // on the 8th clean routine refactor without lowering `thresholds.base` or `current`.
        let routine_reasons = [
            factor_policy::Reason::UpdateLimit,
            factor_policy::Reason::Amortised,
            factor_policy::Reason::FillGrowth,
        ];
        for step in 1..factor_policy::CLEAN_LIMIT_RECOVERY_STREAK {
            let reason = routine_reasons
                .get((step as usize) % routine_reasons.len())
                .copied()
                .unwrap();
            assert_eq!(
                rebuild_with(
                    &mut basis,
                    &mut st,
                    &scaling,
                    &mut counters,
                    &mut pricing,
                    &mut budget,
                    reason,
                ),
                verify::Verified::Trusted(verify::Moved::Refactored)
            );
            assert_eq!(basis.inverse().clean_streak(), step);
            assert_eq!(basis.inverse().ladder().2, halved);
        }

        // Guarded `Attempt::Carried` in the middle preserves the active streak (7), and
        // `Attempt::Current` (`PossiblyOptimal`) also preserves it.
        basis.maintenance.trust.begin();
        assert_eq!(basis.trust().check(), maintenance::Check::Guarded);
        assert_eq!(
            rebuild_with(
                &mut basis,
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                &mut budget,
                factor_policy::Reason::Amortised,
            ),
            verify::Verified::Carried
        );
        assert_eq!(
            basis.inverse().clean_streak(),
            factor_policy::CLEAN_LIMIT_RECOVERY_STREAK - 1
        );

        basis.distrust();
        basis.maintenance.trust.begin();
        assert_eq!(basis.trust().check(), maintenance::Check::Every);
        assert_eq!(
            rebuild_with(
                &mut basis,
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                &mut budget,
                factor_policy::Reason::PossiblyOptimal,
            ),
            verify::Verified::Trusted(verify::Moved::Kept)
        );
        assert_eq!(
            basis.inverse().clean_streak(),
            factor_policy::CLEAN_LIMIT_RECOVERY_STREAK - 1
        );

        // 8th clean routine refactor doubles `limit` back to 100, keeping `base_threshold` raised.
        assert_eq!(
            rebuild_with(
                &mut basis,
                &mut st,
                &scaling,
                &mut counters,
                &mut pricing,
                &mut budget,
                factor_policy::Reason::UpdateLimit,
            ),
            verify::Verified::Trusted(verify::Moved::Refactored)
        );
        assert_eq!(basis.inverse().clean_streak(), 0);
        assert_eq!(basis.inverse().ladder().2, 100);
        assert_eq!(
            basis.inverse().ladder().0.to_bits(),
            raised_threshold.to_bits()
        );
        assert_eq!(
            basis.inverse().base_threshold().to_bits(),
            raised_base.to_bits()
        );

        // `SolveError`, `Residual`, and `Moved::Repaired` reset any active streak to zero.
        assert_eq!(
            basis.inverse_mut().halve_limit(),
            factor_policy::Limit::Halved
        );
        for health in [
            maintenance::Health::SolveError,
            maintenance::Health::Residual,
        ] {
            assert_eq!(
                super::StreakOutcome::of(
                    super::Attempt::Refactored(factor_policy::Reason::UpdateLimit),
                    verify::Moved::Refactored,
                    health,
                ),
                super::StreakOutcome::Reset,
                "{health:?}"
            );
            assert_eq!(
                rebuild_with(
                    &mut basis,
                    &mut st,
                    &scaling,
                    &mut counters,
                    &mut pricing,
                    &mut budget,
                    factor_policy::Reason::UpdateLimit,
                ),
                verify::Verified::Trusted(verify::Moved::Refactored)
            );
            assert_eq!(basis.inverse().clean_streak(), 1);
            basis.inverse_mut().reset_clean_streak();
            assert_eq!(basis.inverse().clean_streak(), 0, "{health:?}");
        }

        assert_eq!(
            super::StreakOutcome::of(
                super::Attempt::Rechecked(factor_policy::Reason::UpdateLimit),
                verify::Moved::Refactored,
                maintenance::Health::Clean,
            ),
            super::StreakOutcome::Preserve
        );
        assert_eq!(
            super::StreakOutcome::of(
                super::Attempt::Refactored(factor_policy::Reason::UpdateLimit),
                verify::Moved::Repaired,
                maintenance::Health::Clean,
            ),
            super::StreakOutcome::Reset
        );
    }

    #[test]
    fn zero_clock_drift_when_halve_limit_never_fires() {
        // Build a small Klee-Minty-style staircase LP whose dual solve performs routine refactors
        // without singularity (`halve_limit()` never fires).
        let vars = 9_usize;
        let mut build = builder::Builder::new();
        let cols: Vec<_> = (0..vars)
            .map(|_| build.column(fixture::bounds(0, 1_000_000)).unwrap())
            .collect();
        for row_idx in 0..vars {
            let mut terms = Vec::with_capacity(row_idx + 1);
            for (col_idx, &col) in cols.iter().take(row_idx).enumerate() {
                let coeff = 2_i64.pow(u32::try_from(row_idx - col_idx + 1).unwrap());
                terms.push((col, coeff));
            }
            terms.push((*cols.get(row_idx).unwrap(), 1));
            let rhs = 5_i64.pow(u32::try_from(row_idx + 1).unwrap());
            build
                .row(fixture::terms(terms), row::Range::AtMost(rhs))
                .unwrap();
        }
        let obj_terms = cols
            .iter()
            .enumerate()
            .map(|(idx, &col)| (col, -2_i64.pow(u32::try_from(vars - 1 - idx).unwrap())));
        let (build, _) = build.objective(fixture::terms(obj_terms)).unwrap();
        let model = Arc::new(build.build());

        let mut cfg = policy::SimplexPolicy::default();
        cfg.refactor.trigger = policy::RefactorTrigger::Amortised;

        let run_full = || {
            let mut sess = session::Session::new(Arc::clone(&model), cfg);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
            let req = solve::Request {
                budget: solve::Budget::new(solve::Pivots::new(2_000)),
                cutoff: None,
                bound: solve::Bound::Each,
            };
            let outcome = sess.solve_with_clock(req, None, &mut clk).unwrap();
            assert!(matches!(outcome, solve::Outcome::Optimal(_)));
            (
                clk.spent_sub_ticks(),
                sess.counters(),
                sess.shared_basis().inverse().clean_streak(),
                sess.shared_basis().inverse().ladder().2,
            )
        };

        let (ticks_a, cnt_a, streak_a, limit_a) = run_full();
        let (ticks_b, cnt_b, streak_b, limit_b) = run_full();
        assert_eq!(ticks_a, ticks_b);
        assert_eq!(cnt_a.pivots, cnt_b.pivots);
        assert_eq!(cnt_a.rebuilds.numerical.backtrack, 0);
        assert_eq!(cnt_a.rebuilds.numerical.repaired, 0);
        assert!(cnt_a.pivots > 0);
        assert_eq!(streak_a, 0);
        assert_eq!(streak_b, 0);
        assert_eq!(
            limit_a,
            policy::RefactorTrigger::Amortised.limit(model.rows())
        );
        assert_eq!(limit_a, limit_b);

        // Also check direct routine `UpdateLimit` rebuilds when `halve_limit()` never fired:
        // `clean_streak` remains 0 and `update_limit` stays at target across >8 routine refactors.
        let scaling = scale::Scaling::new(&model);
        let mut st = state::State::slack(&model, &scaling);
        let mut basis = basis::Basis::new(&scaling, cfg);
        let mut counters = counter::Counters::default();
        let mut pricing = DummyPricing(vec![1.0; model.rows() as usize]);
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
        let target = policy::RefactorTrigger::Amortised.limit(model.rows());
        let mut budget = basis::work::Budget::new(solve::Pivots::new(64), basis::work::Work::NONE);
        for _ in 0..=factor_policy::CLEAN_LIMIT_RECOVERY_STREAK * 2 {
            basis.distrust();
            basis.begin();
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
                    factor_policy::Reason::UpdateLimit,
                )
                .unwrap();
            assert_eq!(
                verified,
                verify::Verified::Trusted(verify::Moved::Refactored)
            );
            assert_eq!(basis.inverse().clean_streak(), 0);
            assert_eq!(basis.inverse().ladder().2, target);
        }
    }
}
