//! Shared budget accounting, dual-bound aggregation, primal conversion, and witness helpers for
//! the pure-LP fast path.

use std::sync::Arc;

use milp_core::{check, clock, invariant, problem, proof, space};
use milp_exact::{number, rational};
use milp_model::lp_bridge::{basis, completion, session};
use milp_model::policy;
use milp_simplex::solve as simplex_solve;

use super::{feasibility, ray};
use crate as search;
use crate::branch::{candidate, state};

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

/// Executes `op` inside a stop-only frame bounded by the remaining global/level work limit and
/// merges any recorded deterministic delta back into `global_clock` immediately.
pub(super) fn run_in_stop_frame<T>(
    mip_policy: &policy::MipPolicy,
    global_clock: &mut clock::GlobalClock,
    work_clock: &mut clock::DetClock,
    op: impl FnOnce(&mut clock::DetClock) -> T,
) -> T {
    let stop_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let res = search::with_optional_stop_frame(work_clock, stop_rem, op);
    let delta = work_clock.take_delta();
    if delta.sub_ticks() > 0 {
        global_clock.merge_deltas([delta]);
    }
    res
}

/// Runs `op` in a stop-only frame bounded by remaining global/level work, merges the delta back
/// into `global_clock`, and returns `Err(reason)` when the limit or cancellation triggered.
pub(super) fn run_in_stop_frame_checked<T>(
    mip_policy: &policy::MipPolicy,
    global_clock: &mut clock::GlobalClock,
    work_clock: &mut clock::DetClock,
    cancel: Option<&clock::CancelToken>,
    op: impl FnOnce(&mut clock::DetClock) -> T,
) -> Result<T, clock::StopReason> {
    let res = run_in_stop_frame(mip_policy, global_clock, work_clock, op);
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        Err(reason)
    } else {
        Ok(res)
    }
}

/// Attempts to detect and certify primal unboundedness for an optimal unboxed LP with no safe
/// dual bound, keeping all stop deadlines in stop-only frames so planning stays independent of
/// outer work limits. Returns `Ok(None)` when no unbounded ray is found.
pub(super) fn try_settle_unbounded_ray(
    dispatch: &super::Dispatch<'_>,
    lp: &mut session::LpSession,
    saved_basis: &Option<basis::BasisState>,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<Option<super::PureLpResult>, search::SearchError> {
    let super::Dispatch {
        problem,
        active_level,
        held_levels,
        lowered,
        mip_policy,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let ray_hit = match run_in_stop_frame_checked(
        mip_policy,
        global_clock,
        work_clock,
        cancel,
        |active_clk| {
            ray::detect_unbounded_ray_with_confirmation(
                problem,
                active_level,
                held_levels,
                lowered,
                mip_policy,
                cancel,
                active_clk,
            )
        },
    ) {
        Ok(res) => res?,
        Err(reason) => {
            return Ok(Some(stopped_result(
                active_level,
                reason,
                None,
                saved_basis.clone(),
                global_clock.level_sub_ticks(),
            )));
        }
    };
    let Some((found_ray, ray_vc)) = ray_hit else {
        return Ok(None);
    };
    let mut current_feasible = false;
    if lp.last_vertex_confirmation() == simplex_solve::solution::VertexConfirmation::Confirmed
        && ray_vc == simplex_solve::solution::VertexConfirmation::Confirmed
    {
        let bundle = state::ProblemBundle::unreduced(Arc::clone(problem))?;
        let cert_work = allowance.left(global_clock);
        let cert_status = match run_in_stop_frame_checked(
            mip_policy,
            global_clock,
            work_clock,
            cancel,
            |active_clk| {
                milp_model::lp_bridge::completion_working::certify_lp_vertex_within(
                    lp,
                    &bundle.kernel_model,
                    cert_work,
                    cancel,
                    active_clk,
                )
            },
        ) {
            Ok(status) => status,
            Err(reason) => {
                return Ok(Some(stopped_result(
                    active_level,
                    reason,
                    None,
                    saved_basis.clone(),
                    global_clock.level_sub_ticks(),
                )));
            }
        };
        if let completion::CompletionStatus::OptimalExact { values } = cert_status {
            let ctx = state::LevelContext::new(bundle, active_level.slot(), None)?;
            let eval_req = candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &mip_policy.lp_bridge,
                incumbent_bound: None,
                incumbent_rank: None,
                incumbent_exact_rank: None,
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::AtMost,
                source: space::lazy::Source::Node,
            };
            let check_res = match run_in_stop_frame_checked(
                mip_policy,
                global_clock,
                work_clock,
                cancel,
                |active_clk| {
                    candidate::CandidateEvaluator::evaluate(
                        eval_req,
                        candidate::CandidatePoint::ReducedRational(values),
                        cancel,
                        active_clk,
                    )
                },
            ) {
                Ok(res) => res,
                Err(reason) => {
                    return Ok(Some(stopped_result(
                        active_level,
                        reason,
                        None,
                        saved_basis.clone(),
                        global_clock.level_sub_ticks(),
                    )));
                }
            };
            if let Some(ref inc) = check_res.incumbent {
                let families = problem.families().listed();
                current_feasible = found_ray
                    .check_at_rationals_with_held_levels(
                        problem,
                        &inc.candidate.rational_values,
                        proof::RayCheck {
                            level: active_level,
                            effects: &[],
                            families: &families,
                            held_levels,
                        },
                    )
                    .is_ok();
            }
        }
    }
    if current_feasible {
        return Ok(Some(feasibility::unbounded_pure_lp_result(
            active_level,
            found_ray,
            saved_basis.clone(),
            global_clock.level_sub_ticks(),
        )));
    }
    feasibility::prove_primal_feasibility(
        dispatch,
        saved_basis.clone(),
        found_ray,
        work_clock,
        global_clock,
    )
    .map(Some)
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
) -> super::PureLpResult {
    super::PureLpResult {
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
) -> Result<number::Rational, invariant::Error> {
    let obj_state = state::ObjectiveState::from_problem(problem, level.slot())?;

    Ok(obj_state.bound_from_safe(safe.value()))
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
        cand.rank.clone()?,
        active_level,
    ))
}
