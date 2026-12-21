//! Shared budget accounting, dual-bound aggregation, primal conversion, and witness helpers for
//! the pure-LP fast path.

use milp_core::{check, clock, problem, proof};
use milp_exact::{number, rational};
use milp_model::lp_bridge::basis;
use milp_model::policy;

use super::PureLpResult;
use crate as search;
use crate::branch::state;

/// Work shared by the LP solve and its exact verification.
#[derive(Clone, Copy)]
pub(super) struct Allowance {
    /// Root-stage or global cap on the whole pure-LP solve, `None` when neither is set.
    pub(super) cap: Option<policy::DetBudget>,
    /// Cumulative global work when the solve started.
    pub(super) start: u64,
}

impl Allowance {
    /// Work left for the next verification step.
    pub(super) fn left(&self, global_clock: &clock::GlobalClock) -> policy::DetBudget {
        let spent = global_clock
            .cumulative_sub_ticks()
            .saturating_sub(self.start);
        let cap = self.cap.map_or(u64::MAX / 4, policy::DetBudget::sub_ticks);
        policy::DetBudget::from_sub_ticks(cap.saturating_sub(spent).max(1))
    }

    /// Returns `true` when a cap is set and the solve has spent all of it.
    pub(super) fn exhausted(&self, global_clock: &clock::GlobalClock) -> bool {
        let spent = global_clock
            .cumulative_sub_ticks()
            .saturating_sub(self.start);
        self.cap.is_some_and(|cap| spent >= cap.sub_ticks())
    }

    /// Stop reason for an optimal LP whose solution or bound did not verify exactly: cancellation
    /// or the cap verification used up, or a verification fault otherwise.
    pub(super) fn unverified_stop_reason(
        &self,
        mip_policy: &policy::MipPolicy,
        global_clock: &clock::GlobalClock,
        cancel: Option<&clock::CancelToken>,
    ) -> clock::StopReason {
        if clock::CancelToken::any_cancelled(cancel) {
            return clock::StopReason::Cancelled;
        }
        match search::check_budget(mip_policy, global_clock, cancel) {
            clock::CheckOutcome::Stop(r) => r,
            _ if self.exhausted(global_clock) => clock::StopReason::WorkLimit,
            _ => clock::StopReason::Fault,
        }
    }
}

/// Strongest proven dual bound of the level: the larger of the verified safe bound and the exact
/// dual bound `exact_dual` computes, which runs only when the safe bound does not already reach
/// `exact_obj`.
pub(super) fn strongest_dual(
    safe_bound: Option<number::Rational>,
    exact_obj: Option<&number::Rational>,
    exact_dual: impl FnOnce() -> Option<number::Rational>,
) -> Option<number::Rational> {
    if let (Some(safe), Some(obj)) = (&safe_bound, exact_obj)
        && safe >= obj
    {
        return safe_bound;
    }
    match (safe_bound, exact_dual()) {
        (Some(a), Some(b)) => Some(if b > a { b } else { a }),
        (a, b) => a.or(b),
    }
}

pub(super) fn stopped_result(
    active_level: problem::objective::LevelId,
    reason: clock::StopReason,
    dual: Option<number::Rational>,
    basis_state: Option<basis::BasisState>,
    work_spent_sub_ticks: u64,
) -> PureLpResult {
    PureLpResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status: search::SolveStatus::UnsettledStopped { reason },
            best_dual_bound: dual,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: None,
        optimality: None,
        basis: basis_state,
        reduced_costs: None,
    }
}

pub(super) fn exact_bound_to_rational(
    problem: &problem::Problem,
    level: problem::objective::LevelId,
    safe: milp_simplex::bound::Safe,
) -> number::Rational {
    let obj_state = state::ObjectiveState::from_problem(problem, level.slot());

    obj_state.bound_from_safe(safe.value())
}

pub(super) fn verify_or_convert_primals(
    problem: &problem::Problem,
    primals: &[f64],
) -> Result<Vec<number::Rational>, search::SearchError> {
    if primals.len() != problem.columns().len() {
        return Err(search::SearchError::Model {
            detail: "LP primal vector length mismatch".to_owned(),
        });
    }
    let mut out = Vec::with_capacity(primals.len());
    for ((_, col), &v) in problem.columns().iter().zip(primals) {
        if col.integrality() == problem::column::Integrality::Integer
            && let Some(bounds) = col.finite()
            && bounds.is_fixed()
        {
            out.push(number::Rational::from(bounds.lower()));
            continue;
        }
        let rat = f64_to_exact_rational(v).ok_or_else(|| search::SearchError::Verify {
            detail: "non-finite LP primal coordinate".to_owned(),
        })?;
        out.push(rat);
    }

    Ok(out)
}

fn f64_to_exact_rational(value: f64) -> Option<number::Rational> {
    rational::Dyadic::from_float(value).map(|d| number::Rational::from_big(d.to_rational()))
}

pub(super) fn build_optimality_witness(
    problem: &problem::Problem,
    cand: &state::IncumbentCandidate,
    active_level: problem::objective::LevelId,
    _exact_obj: &number::Rational,
) -> Option<proof::Optimality> {
    let rats: Vec<number::Rational> = cand
        .original_point
        .values()
        .iter()
        .map(|&v| number::Rational::from(v))
        .collect();
    if check::check_problem(problem, &rats, check::CheckMode::Integral).is_err() {
        return None;
    }

    Some(proof::Optimality::new(
        cand.original_point.clone(),
        cand.rank.clone(),
        active_level,
    ))
}
