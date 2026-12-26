//! Immediate exact LP dispatch for continuous or already-fixed relaxations without discrete branching.

use std::sync::Arc;

use milp_core::{clock, exec, problem, proof};
use milp_exact::number;
use milp_model::kernel::{metrics, model};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;
use milp_simplex::policy as simplex_policy;

use crate::branch::reduced_costs;
use crate::{self as search, root_cuts, warm};

/// Internal result produced when attempting immediate exact LP dispatch on a problem.
pub(crate) struct PureLpResult {
    pub(crate) outcome: search::LevelOutcome,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) ray: Option<proof::Ray>,
    pub(crate) optimality: Option<proof::Optimality>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

impl PureLpResult {
    /// A one-node level result with `status` and neither an incumbent nor a proof.
    fn without_incumbent(
        level: problem::objective::LevelId,
        status: search::SolveStatus,
        basis: Option<basis::BasisState>,
        work_spent_sub_ticks: u64,
    ) -> Self {
        Self {
            outcome: search::LevelOutcome {
                level,
                status,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: 1,
                work_spent_sub_ticks,
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: None,
            ray: None,
            optimality: None,
            basis,
            reduced_costs: None,
        }
    }

    /// Stop reason of an unproven result, `None` when the level is settled.
    fn stop_reason(&self) -> Option<clock::StopReason> {
        match self.outcome.status {
            search::SolveStatus::FeasibleStopped { reason }
            | search::SolveStatus::UnsettledStopped { reason } => Some(reason),
            search::SolveStatus::Optimal
            | search::SolveStatus::Infeasible
            | search::SolveStatus::Unbounded
            | search::SolveStatus::InfeasibleOrUnbounded => None,
        }
    }

    /// Returns `true` when this unproven result is better than `other`: it has an incumbent where
    /// `other` does not, a strictly better incumbent objective, or (with equal or absent
    /// incumbent) a strictly stronger exact dual bound.
    fn improves_on(&self, other: &Self) -> bool {
        match (&self.incumbent, &other.incumbent) {
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(a), Some(b)) => {
                a.point.objective < b.point.objective
                    || (a.point.objective == b.point.objective
                        && self.has_stronger_dual_than(other))
            }
            (None, None) => self.has_stronger_dual_than(other),
        }
    }

    fn has_stronger_dual_than(&self, other: &Self) -> bool {
        match (
            &self.outcome.best_dual_bound,
            &other.outcome.best_dual_bound,
        ) {
            (Some(a), Some(b)) => a > b,
            (Some(_), None) => true,
            (None, _) => false,
        }
    }

    /// Keeps the better of `self` and the unproven `next`, with the stronger dual bound of both.
    fn absorb_unproven(&mut self, next: Self) {
        let merged_dual = match (&self.outcome.best_dual_bound, &next.outcome.best_dual_bound) {
            (Some(a), Some(b)) => Some(if b > a { b.clone() } else { a.clone() }),
            (a, b) => a.clone().or_else(|| b.clone()),
        };
        if next.improves_on(self) {
            *self = next;
        }
        self.outcome.best_dual_bound = merged_dual;
    }

    /// Restates a stopped result with `reason` and the level work spent so far.
    fn restate_stop(&mut self, reason: clock::StopReason, work_spent_sub_ticks: u64) {
        if let search::SolveStatus::FeasibleStopped { reason: r }
        | search::SolveStatus::UnsettledStopped { reason: r } = &mut self.outcome.status
        {
            *r = reason;
        }
        self.outcome.work_spent_sub_ticks = work_spent_sub_ticks;
    }
}

pub(crate) mod eligibility;
mod feasibility;
mod helpers;
pub(crate) mod ray;
mod settle;

/// Solves a pure continuous single-level problem cleanly through simplex, restricting
/// earlier-level recession checks to `held_levels`.
pub(crate) fn solve_pure_lp_with_held_levels(
    problem: &Arc<problem::Problem>,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    config: (&policy::MipPolicy, &exec::Execution),
    warm_basis: Option<warm::WarmBasis<'_>>,
    run: (
        Option<&clock::CancelToken>,
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
    ),
) -> Result<PureLpResult, search::SearchError> {
    let (mip_policy, execution) = config;
    let (cancel, global_clock, global_metrics) = run;
    if !problem
        .objectives()
        .levels()
        .any(|(id, _)| id == active_level)
    {
        return Err(search::SearchError::Model {
            detail: format!("unknown objective level {}", active_level.slot()),
        });
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(helpers::stopped_result(
            active_level,
            reason,
            None,
            None,
            global_clock.level_sub_ticks(),
        ));
    }

    let km = model::Model::from_problem(problem)?;
    let lowered = Arc::new(direct::lower_kernel_model(&km)?);
    let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    lp.set_execution(execution.clone());
    if active_level.slot() > 0 {
        lp.activate_objective(active_level.slot())?;
    }
    if let Some(bas) = warm_basis {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let _ = bas.load(&mut lp, &km, &mut clk)?;
        global_metrics.record_phase(metrics::Phase::RestartLexHandoff, clk.spent_sub_ticks());
        global_clock.absorb(&mut clk);
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(helpers::stopped_result(
            active_level,
            reason,
            None,
            None,
            global_clock.level_sub_ticks(),
        ));
    }

    // The LP is the whole solve: keep the planning budget strictly policy-derived (root-stage cap
    // only, never global remaining work) and enforce global/level limits via stop-only frames.
    let mut req = root_cuts::purge::root_lp_request(mip_policy, problem.constraints().len(), None);
    let allowance = helpers::Allowance {
        cap: mip_policy.search.budgets.root_stage_cap.map(|_| req.work),
        start: global_clock.cumulative_sub_ticks(),
    };
    // Simplex pivots are bounded by the work allowance; the per-node pivot cap does not apply.
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    if req.bound_mode == policy::BoundEvalMode::SteeringOnly {
        req.bound_mode = policy::BoundEvalMode::Direct;
    }

    let dispatch = Dispatch {
        problem,
        active_level,
        held_levels,
        lowered: &lowered,
        mip_policy,
        execution,
        cancel,
        allowance,
    };
    let lp_outcome = run_lp(&dispatch, &mut lp, req, global_clock, global_metrics)?;
    let first = settle::settle(&dispatch, &mut lp, lp_outcome, global_clock)?;

    climb_polish_ladder(&dispatch, &mut lp, req, first, global_clock, global_metrics)
}

/// Re-solves a numerical stop, or an optimal basis that does not verify exactly, along the polish
/// ladder within the same allowance, keeping the most informative unproven result.
fn climb_polish_ladder(
    dispatch: &Dispatch<'_>,
    lp: &mut session::LpSession,
    mut req: session::LpRequest,
    mut best: PureLpResult,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<PureLpResult, search::SearchError> {
    let allowance = dispatch.allowance;
    // Capture the initial basis snapshot once before the ladder so every Warm pass starts from it.
    let mut ladder = simplex_policy::Polish::LADDER.into_iter();
    let initial_snapshot =
        (best.stop_reason() == Some(clock::StopReason::Fault)).then(|| lp.snapshot());
    while best.stop_reason() == Some(clock::StopReason::Fault) {
        let reseated = loop {
            match ladder.next() {
                Some(pass) if lp.reseat(pass, initial_snapshot.as_ref())? => {
                    break true;
                }
                Some(_) => {}
                None => break false,
            }
        };
        if !reseated
            || allowance.exhausted(global_clock)
            || dispatch.stop_reason(global_clock).is_some()
        {
            best.restate_stop(
                allowance.unverified_stop_reason(
                    dispatch.mip_policy,
                    global_clock,
                    dispatch.cancel,
                ),
                global_clock.level_sub_ticks(),
            );
            break;
        }
        req.work = allowance.left(global_clock);
        let lp_outcome = run_lp(dispatch, lp, req, global_clock, global_metrics)?;
        let next = settle::settle(dispatch, lp, lp_outcome, global_clock)?;
        let Some(reason) = next.stop_reason() else {
            return Ok(next);
        };
        best.absorb_unproven(next);
        if let Some(ref inc) = best.incumbent
            && best
                .outcome
                .best_dual_bound
                .as_ref()
                .is_some_and(|db| *db >= inc.point.objective)
        {
            best.outcome.status = search::SolveStatus::Optimal;
            best.outcome.best_dual_bound = Some(inc.point.objective.clone());
            best.outcome.work_spent_sub_ticks = global_clock.level_sub_ticks();
            best.optimality = super::commit::verify::build_opt_witness(
                dispatch.problem,
                inc,
                dispatch.active_level,
            );
            return Ok(best);
        }
        best.restate_stop(reason, global_clock.level_sub_ticks());
    }

    Ok(best)
}

/// Fixed inputs of one pure-LP dispatch.
struct Dispatch<'a> {
    problem: &'a Arc<problem::Problem>,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'a>,
    lowered: &'a direct::LoweredModel,
    mip_policy: &'a policy::MipPolicy,
    execution: &'a exec::Execution,
    cancel: Option<&'a clock::CancelToken>,
    allowance: helpers::Allowance,
}

impl Dispatch<'_> {
    /// Why the global budget or cancellation ends the solve now, if either does.
    fn stop_reason(&self, global_clock: &clock::GlobalClock) -> Option<clock::StopReason> {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(self.mip_policy, global_clock, self.cancel)
        {
            Some(reason)
        } else {
            None
        }
    }

    /// The level stopped for `reason` with `dual` proven so far.
    fn stopped(
        &self,
        reason: clock::StopReason,
        dual: Option<number::Rational>,
        basis: Option<basis::BasisState>,
        global_clock: &clock::GlobalClock,
    ) -> PureLpResult {
        helpers::stopped_result(
            self.active_level,
            reason,
            dual,
            basis,
            global_clock.level_sub_ticks(),
        )
    }

    /// The level closed with `status`, which carries no incumbent.
    fn closed(
        &self,
        status: search::SolveStatus,
        ray: Option<proof::Ray>,
        basis: Option<basis::BasisState>,
        global_clock: &clock::GlobalClock,
    ) -> PureLpResult {
        PureLpResult {
            ray,
            ..PureLpResult::without_incumbent(
                self.active_level,
                status,
                basis,
                global_clock.level_sub_ticks(),
            )
        }
    }
}

/// Solves `lp` under `req` and charges the work to `global_clock`.
fn run_lp(
    dispatch: &Dispatch<'_>,
    lp: &mut session::LpSession,
    req: session::LpRequest,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<session::LpOutcome, search::SearchError> {
    let weights = dispatch.mip_policy.execution.family_weights();
    let mut work_clock = clock::DetClock::new(clock::WorkerId::MAIN, weights);
    let cancel = dispatch.cancel;
    let before = global_clock.cumulative_sub_ticks();
    let outcome =
        helpers::run_in_stop_frame(dispatch.mip_policy, global_clock, &mut work_clock, |clk| {
            lp.solve(req, cancel, clk)
        })?;
    let spent = global_clock.cumulative_sub_ticks().saturating_sub(before);
    global_metrics.record_phase(metrics::Phase::RootLp, spent);
    global_metrics.record_node_lp(spent);

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_core::{clock, domain, exec};
    use milp_exact::number;
    use milp_model::kernel::metrics;
    use milp_model::policy;

    use crate::{self as search, warm};

    fn solve_pure_lp(
        problem: &Arc<problem::Problem>,
        active_level: problem::objective::LevelId,
        mip_policy: &policy::MipPolicy,
        warm_basis: Option<&milp_model::lp_bridge::basis::BasisState>,
        cancel: Option<&clock::CancelToken>,
        global_clock: &mut clock::GlobalClock,
        global_metrics: &mut metrics::Metrics,
    ) -> Result<super::PureLpResult, search::SearchError> {
        super::solve_pure_lp_with_held_levels(
            problem,
            active_level,
            milp_core::proof::HeldLevels::AllEarlier,
            (mip_policy, &exec::Execution::Inline),
            warm_basis.map(warm::WarmBasis::Solved),
            (cancel, global_clock, global_metrics),
        )
    }

    /// `min x + y` over free `x, y` with `3x + y >= 5` and `x + 2y >= 4`, whose optimum `13/5` at
    /// `(6/5, 7/5)` is non-dyadic, so no dyadic safe bound can reach it.
    fn free_column_lp() -> Arc<problem::Problem> {
        let mut mb = builder::Builder::new();
        let free = || {
            column::Column::sided(
                column::Side::Free,
                column::Side::Free,
                column::Integrality::Continuous,
            )
            .unwrap()
        };
        let x = mb.add_column(free()).unwrap();
        let y = mb.add_column(free()).unwrap();
        for (tag, terms, rhs) in [(0, [(x, 3), (y, 1)], 5), (1, [(x, 1), (y, 2)], 4)] {
            mb.add_linear_domain(
                terms.to_vec(),
                domain::Range::AtLeast(rhs),
                constraint::Origin::Model(constraint::Tag::new(tag)),
            )
            .unwrap();
        }
        let obj = mb.objective(vec![(x, 1), (y, 1)]).unwrap();
        mb.level(objective::Level::new(
            obj,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        Arc::new(mb.build().unwrap())
    }

    #[test]
    fn non_dyadic_optimum_over_free_columns_is_proven_by_exact_duals() {
        let prob = free_column_lp();
        let mip_policy = policy::MipPolicy::default();
        let level = prob.objectives().levels().next().unwrap().0;
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut global_metrics = metrics::Metrics::new();
        let res = solve_pure_lp(
            &prob,
            level,
            &mip_policy,
            None,
            None,
            &mut global_clock,
            &mut global_metrics,
        )
        .unwrap();
        let optimum =
            number::Rational::from_big(num_rational::BigRational::new(13.into(), 5.into()));
        assert_eq!(res.outcome.status, search::SolveStatus::Optimal);
        assert_eq!(res.outcome.best_dual_bound, Some(optimum.clone()));
        assert_eq!(res.outcome.best_incumbent, Some(optimum));
    }

    #[test]
    fn exactly_feasible_vertex_without_a_dual_proof_is_not_optimal() {
        let obj = number::Rational::from(3_i128);
        let below = number::Rational::from(2_i128);
        let closed = |safe: Option<&number::Rational>, exact: Option<&number::Rational>| {
            super::helpers::strongest_dual(safe.cloned(), Some(&obj), || exact.cloned())
                .is_some_and(|b| b >= obj)
        };
        // No safe or exact dual bound reaching `obj` proves optimality.
        assert!(!closed(None, None));
        assert!(!closed(None, Some(&below)));
        assert!(!closed(Some(&below), None));
        assert!(closed(None, Some(&obj)));
        assert!(closed(Some(&obj), None));
    }

    /// Without a vertex the stronger of the safe and exact dual bounds is kept.
    #[test]
    fn strongest_dual_keeps_the_larger_bound_without_a_vertex() {
        let low = number::Rational::from(1_i128);
        let high = number::Rational::from(2_i128);
        let best = |safe: Option<&number::Rational>, exact: Option<&number::Rational>| {
            super::helpers::strongest_dual(safe.cloned(), None, || exact.cloned())
        };
        assert_eq!(best(Some(&low), Some(&high)), Some(high.clone()));
        assert_eq!(best(Some(&high), Some(&low)), Some(high.clone()));
        assert_eq!(best(None, Some(&low)), Some(low.clone()));
        assert_eq!(best(Some(&low), None), Some(low));
        assert_eq!(best(None, None), None);
    }

    /// A capped allowance reports exhaustion only once its cap is spent, across a ladder of caps;
    /// an uncapped one never does.
    #[test]
    fn allowance_is_exhausted_only_when_its_cap_is_spent() {
        let weights = policy::MipPolicy::default().execution.family_weights();
        for cap in [1_u64, 1 << 10, 1 << 30] {
            let budget = policy::DetBudget::from_sub_ticks(cap);
            let cap = budget.sub_ticks();
            let allowance = super::helpers::Allowance {
                cap: Some(budget),
                start: 0,
            };
            let below = clock::GlobalClock::with_historical(weights, cap - 1, Default::default());
            let at = clock::GlobalClock::with_historical(weights, cap, Default::default());
            assert!(!allowance.exhausted(&below));
            assert!(allowance.exhausted(&at));
        }
        let uncapped = super::helpers::Allowance {
            cap: None,
            start: 0,
        };
        let clk = clock::GlobalClock::with_historical(weights, u64::MAX / 2, Default::default());
        assert!(!uncapped.exhausted(&clk));
    }

    #[test]
    fn pure_lp_prefix_determinism_across_stop_limits() {
        let prob = free_column_lp();
        let level = prob.objectives().levels().next().unwrap().0;

        let run_with_limit = |limit: Option<u64>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut global_metrics = metrics::Metrics::new();
            let res = solve_pure_lp(
                &prob,
                level,
                &mip_policy,
                None,
                None,
                &mut global_clock,
                &mut global_metrics,
            )
            .unwrap();
            (res, global_clock.cumulative_sub_ticks())
        };

        let (res_unlim, spent_unlim) = run_with_limit(None);
        assert_eq!(res_unlim.outcome.status, search::SolveStatus::Optimal);
        let l2 = spent_unlim.saturating_mul(2).max(1);
        let (res_l2, spent_l2) = run_with_limit(Some(l2));
        assert_eq!(res_l2.outcome.status, search::SolveStatus::Optimal);
        assert_eq!(
            res_l2.outcome.best_dual_bound,
            res_unlim.outcome.best_dual_bound
        );
        assert_eq!(
            res_l2.outcome.best_incumbent,
            res_unlim.outcome.best_incumbent
        );
        assert_eq!(spent_l2, spent_unlim);

        let (res_l1, _spent_l1) = run_with_limit(Some(1));
        assert_eq!(
            res_l1.outcome.status,
            search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        );
    }

    #[test]
    fn pure_lp_unbounded_prefix_determinism_across_stop_limits() {
        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Free,
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        mb.add_linear_domain(
            vec![(x, 1)],
            domain::Range::AtLeast(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let obj = mb.objective(vec![(x, -1)]).unwrap();
        mb.level(objective::Level::new(
            obj,
            0_i128,
            None,
            objective::HoldRule::exact(),
            None,
            objective::Position::Last,
        ))
        .unwrap();
        let prob = Arc::new(mb.build().unwrap());
        let level = prob.objectives().levels().next().unwrap().0;

        let run_with_limit = |limit: Option<u64>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.execution.work_limit = limit.map(policy::DetBudget::from_sub_ticks);
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut global_metrics = metrics::Metrics::new();
            let res = solve_pure_lp(
                &prob,
                level,
                &mip_policy,
                None,
                None,
                &mut global_clock,
                &mut global_metrics,
            )
            .unwrap();
            (res, global_clock.cumulative_sub_ticks())
        };

        let (res_unlim, spent_unlim) = run_with_limit(None);
        assert_eq!(res_unlim.outcome.status, search::SolveStatus::Unbounded);
        let l2 = spent_unlim.saturating_mul(2).max(1);
        let (res_l2, spent_l2) = run_with_limit(Some(l2));
        assert_eq!(res_l2.outcome.status, search::SolveStatus::Unbounded);
        assert_eq!(spent_l2, spent_unlim);

        let (res_l1, _spent_l1) = run_with_limit(Some(1));
        assert_eq!(
            res_l1.outcome.status,
            search::SolveStatus::UnsettledStopped {
                reason: clock::StopReason::WorkLimit
            }
        );
    }
}
