//! Immediate exact LP dispatch for continuous or already-fixed relaxations without discrete branching.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_traits::One as _;

use milp_core::{check, clock, domain, problem, proof, space};
use milp_exact::number;
use milp_simplex::{session as simplex_session, solve as simplex_solve};

use crate::branch::{candidate, reduced_costs, state};
use crate::heur;
use crate::kernel::metrics;
use crate::lp_bridge::{basis, completion, direct, session};
use crate::policy;
use crate::search::{self, root_cuts};

/// Internal result produced when attempting immediate exact LP dispatch on a problem.
pub(crate) struct PureLpResult {
    pub(crate) outcome: search::LevelOutcome,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) ray: Option<proof::Ray>,
    pub(crate) optimality: Option<proof::Optimality>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) reduced_costs: Option<reduced_costs::SafeReducedCostTable>,
}

/// Returns `true` when `problem` has at least one objective level, no indicators, cardinalities,
/// or lazy callbacks, no active tie-break entries, no certification requirement, and no unfixed
/// integer columns.
pub(crate) fn is_pure_lp_eligible(
    problem: &problem::Problem,
    mip_policy: &policy::MipPolicy,
    active_holds: &[space::hold::Hold],
) -> bool {
    if mip_policy.cert.mode != policy::CertifiedMode::Off {
        return false;
    }
    if problem.objectives().levels().count() == 0 {
        return false;
    }
    if !problem.families().is_empty() || !problem.tie().entries().is_empty() {
        return false;
    }
    if !active_holds.is_empty() {
        return false;
    }
    let all_linear = problem
        .constraints()
        .iter()
        .all(|(_, item)| item.as_linear().is_some());
    if !all_linear {
        return false;
    }

    problem.columns().iter().all(|(_, col)| {
        col.integrality() != problem::column::Integrality::Integer
            || col.finite().is_some_and(domain::Bounds::is_fixed)
    })
}

/// Solves `problem` directly through the exact simplex session when pure-LP eligible, verifying any
/// optimal solution, infeasibility, or unbounded recession ray in exact arithmetic.
pub(crate) fn solve_pure_lp(
    problem: &Arc<problem::Problem>,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    warm_basis: Option<&basis::BasisState>,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<PureLpResult, search::SearchError> {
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
        return Ok(stopped_result(
            active_level,
            reason,
            None,
            None,
            global_clock.level_sub_ticks(),
        ));
    }

    let mut work_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());

    let lowered = Arc::new(direct::lower_problem(problem)?);
    let t_before = work_clock.spent_sub_ticks();
    let mut lp = session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
    if active_level.slot() > 0 {
        lp.activate_objective(active_level.slot())?;
    }
    if let Some(bas) = warm_basis {
        let _ = lp.load_basis_or_adapt(bas);
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        return Ok(stopped_result(
            active_level,
            reason,
            None,
            None,
            global_clock.level_sub_ticks(),
        ));
    }

    // The LP is the whole solve: bound it by the root-stage and global work budgets only, not by
    // the per-node work or pivot caps.
    let mut req = root_cuts::root_lp_request(
        mip_policy,
        problem.constraints().len(),
        search::remaining_work_sub_ticks(mip_policy, global_clock),
    );
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    if req.bound_mode == policy::BoundEvalMode::SteeringOnly {
        req.bound_mode = policy::BoundEvalMode::Direct;
    }

    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let lp_outcome = lp.solve(req, cancel_atomic, &mut work_clock)?;
    let delta = work_clock.take_delta();
    let lp_spent = delta.sub_ticks();
    let _ = t_before;
    global_clock.merge_deltas([delta]);
    global_metrics.record_phase(metrics::Phase::RootLp, lp_spent);
    global_metrics.record_node_lp(lp_spent);

    // Exact verification of the LP result is charged against what the solve left of the budget.
    let verify_work = root_cuts::root_lp_request(
        mip_policy,
        problem.constraints().len(),
        search::remaining_work_sub_ticks(mip_policy, global_clock),
    )
    .work;
    let saved_basis = Some(lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis));
    let raw_rc = lp.take_reduced_costs();

    match lp_outcome {
        session::LpOutcome::Optimal {
            safe_bound,
            primal,
            primal_dual_verified,
            ..
        } => {
            if clock::CancelToken::any_cancelled(cancel) {
                let dual = safe_bound.map(|b| exact_bound_to_rational(problem, active_level, b));
                return Ok(stopped_result(
                    active_level,
                    clock::StopReason::Cancelled,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }

            // Detect primal unboundedness when an unboxed LP landed against a steering side without
            // a valid finite safe dual bound.
            if safe_bound.is_none()
                && !problem.boxed()
                && let Some(ray) = detect_unbounded_ray(
                    problem,
                    active_level,
                    &lowered,
                    mip_policy,
                    cancel,
                    &mut work_clock,
                )
            {
                let rd = work_clock.take_delta();
                global_clock.merge_deltas([rd]);
                return Ok(PureLpResult {
                    outcome: search::LevelOutcome {
                        level: active_level,
                        status: search::SolveStatus::Unbounded,
                        best_dual_bound: None,
                        best_incumbent: None,
                        hold_state: search::HoldState::None,
                        nodes_explored: 1,
                        work_spent_sub_ticks: global_clock.level_sub_ticks(),
                        incumbent_trail: search::IncumbentTrail::default(),
                    },
                    incumbent: None,
                    ray: Some(ray),
                    optimality: None,
                    basis: saved_basis,
                    reduced_costs: None,
                });
            }

            // The floating-point iterate is rarely exactly feasible, so verify the exact vertex of
            // the optimal basis first and fall back to the iterate only if that fails.
            let bundle = state::ProblemBundle::unreduced(Arc::clone(problem))?;
            let point = match completion::certify_lp_vertex_within(
                &lp,
                &bundle.kernel_model,
                verify_work,
                cancel_atomic,
                &mut work_clock,
            ) {
                completion::CompletionStatus::OptimalExact { values } => {
                    candidate::CandidatePoint::ReducedRational(values)
                }
                completion::CompletionStatus::Infeasible
                | completion::CompletionStatus::Undecided => {
                    candidate::CandidatePoint::OriginalRational(verify_or_convert_primals(
                        problem, &primal,
                    )?)
                }
            };
            let ctx = state::LevelContext::new(bundle, active_level.slot(), None);
            let eval_req = candidate::EvalRequest {
                ctx: &ctx,
                lp_policy: &mip_policy.lp_bridge,
                incumbent_bound: None,
                incumbent_rank: None,
                held_limits: &[],
                cutoff_rule: candidate::CutoffRule::AtMost,
                source: space::lazy::Source::Node,
            };
            let check_res = candidate::CandidateEvaluator::evaluate(
                eval_req,
                point,
                cancel_atomic,
                &mut work_clock,
            );
            let eval_delta = work_clock.take_delta();
            global_clock.merge_deltas([eval_delta]);

            let Some(inc_state) = check_res.incumbent else {
                let dual = safe_bound.map(|b| exact_bound_to_rational(problem, active_level, b));
                let stop = unverified_stop_reason(mip_policy, global_clock, cancel);
                return Ok(stopped_result(
                    active_level,
                    stop,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            };

            let exact_obj = inc_state.candidate.active_value.clone();
            let safe_rat = safe_bound
                .map(|b| exact_bound_to_rational(problem, active_level, b))
                .unwrap_or_else(|| exact_obj.clone());
            // A dyadic safe bound cannot reach a non-dyadic optimum, so close the remaining gap
            // with the exact duals of the optimal basis.
            let verified_dual_gap = safe_rat >= exact_obj
                || primal_dual_verified
                || lp
                    .exact_dual_polish(
                        &ctx.problems.kernel_model,
                        verify_work,
                        &mut work_clock,
                        cancel_atomic,
                    )
                    .is_some_and(|raw| ctx.objective.snap_rational_to_lattice(&raw) >= exact_obj);
            let polish_delta = work_clock.take_delta();
            global_clock.merge_deltas([polish_delta]);

            let point_candidate = heur::PrimalCandidate {
                values: inc_state.candidate.original_rational_values.clone(),
                objective: exact_obj.clone(),
                source: heur::CandidateSource::Rounding,
                slot: policy::HeuristicSlot::GLOBAL,
            };
            let inc = search::IncumbentRecord::new(
                point_candidate,
                0,
                global_clock.level_sub_ticks(),
                vec![exact_obj.clone()],
                inc_state.candidate.source,
                search::Discovery::new(
                    heur::ExecutionStage::Root,
                    metrics::Phase::RootLp,
                    global_clock.cumulative_sub_ticks(),
                ),
            );

            if verified_dual_gap {
                let opt_witness = build_optimality_witness(
                    problem,
                    &inc_state.candidate,
                    active_level,
                    &exact_obj,
                );
                let rc_table = raw_rc.as_ref().and_then(|raw| {
                    reduced_costs::SafeReducedCostTable::from_root_outcome(
                        active_level,
                        ctx.objective.base_validity,
                        ctx.objective.offset,
                        problem,
                        raw,
                        &[],
                    )
                });
                return Ok(PureLpResult {
                    outcome: search::LevelOutcome {
                        level: active_level,
                        status: search::SolveStatus::Optimal,
                        best_dual_bound: Some(exact_obj.clone()),
                        best_incumbent: Some(exact_obj),
                        hold_state: search::HoldState::None,
                        nodes_explored: 1,
                        work_spent_sub_ticks: global_clock.level_sub_ticks(),
                        incumbent_trail: search::IncumbentTrail::default(),
                    },
                    incumbent: Some(inc),
                    ray: None,
                    optimality: opt_witness,
                    basis: saved_basis,
                    reduced_costs: rc_table,
                });
            }

            let reason = unverified_stop_reason(mip_policy, global_clock, cancel);
            Ok(PureLpResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::FeasibleStopped { reason },
                    best_dual_bound: Some(safe_rat),
                    best_incumbent: Some(exact_obj),
                    hold_state: search::HoldState::None,
                    nodes_explored: 1,
                    work_spent_sub_ticks: global_clock.level_sub_ticks(),
                    incumbent_trail: search::IncumbentTrail::default(),
                },
                incumbent: Some(inc),
                ray: None,
                optimality: None,
                basis: saved_basis,
                reduced_costs: None,
            })
        }
        session::LpOutcome::Infeasible { .. } => Ok(PureLpResult {
            outcome: search::LevelOutcome {
                level: active_level,
                status: search::SolveStatus::Infeasible,
                best_dual_bound: None,
                best_incumbent: None,
                hold_state: search::HoldState::None,
                nodes_explored: 1,
                work_spent_sub_ticks: global_clock.level_sub_ticks(),
                incumbent_trail: search::IncumbentTrail::default(),
            },
            incumbent: None,
            ray: None,
            optimality: None,
            basis: saved_basis,
            reduced_costs: None,
        }),
        session::LpOutcome::Cutoff { safe_bound } => {
            let dual = exact_bound_to_rational(problem, active_level, safe_bound);
            Ok(stopped_result(
                active_level,
                clock::StopReason::WorkLimit,
                Some(dual),
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            let dual = bound.map(|b| exact_bound_to_rational(problem, active_level, b));
            let reason = match cause {
                simplex_solve::Cause::Cancelled => clock::StopReason::Cancelled,
                simplex_solve::Cause::Budget => clock::StopReason::WorkLimit,
                simplex_solve::Cause::Numerical(_) | _ => clock::StopReason::Fault,
            };
            Ok(stopped_result(
                active_level,
                reason,
                dual,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
    }
}

/// Checks steered boundary candidates via simplex view to build and validate an exact recession ray.
pub(crate) fn detect_unbounded_ray(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    lowered: &direct::LoweredModel,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<proof::Ray> {
    if problem.boxed() {
        return None;
    }
    let mut sess = simplex_session::Session::new(
        Arc::clone(&lowered.simplex_model),
        mip_policy.lp_bridge.to_simplex_policy(),
    );
    if let Some(&oid) = lowered.objective_ids.get(active_level.slot()) {
        let _ = sess.activate(oid);
    }
    let req = simplex_solve::Request::new(simplex_solve::Budget::new(simplex_solve::Pivots::new(
        mip_policy.lp_bridge.max_node_pivots.get(),
    )))
    .with_bound(direct::map_bound_eval_mode(policy::BoundEvalMode::Direct));
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let out = sess.solve_with_clock(req, cancel_atom, clock).ok()?;
    let simplex_solve::Outcome::Optimal(view) = out else {
        return None;
    };

    // Invert lowered.col_map to translate simplex column IDs back to problem columns.
    let mut s_to_p: BTreeMap<milp_simplex::model::column::Id, problem::column::Id> =
        BTreeMap::new();
    for (slot, &scol) in lowered.col_map.iter().enumerate() {
        if let Ok(idx) = u32::try_from(slot) {
            s_to_p.insert(scol, problem::column::Id::new(idx));
        }
    }

    for (scol, _) in view.ray_candidates() {
        if let Some(s_ray) = view.ray(scol) {
            let mut mapped: Vec<(problem::column::Id, i128)> = Vec::new();
            for &(rc_col, step) in s_ray.entries() {
                if let Some(&pcol) = s_to_p.get(&rc_col)
                    && step != 0
                {
                    mapped.push((pcol, step));
                }
            }
            mapped.sort_by_key(|(c, _)| *c);
            let candidate_ray = proof::Ray::new(mapped);
            if candidate_ray.check(problem, active_level, &[], &[]).is_ok() {
                return Some(candidate_ray);
            }
        }
    }

    None
}

/// Stop reason for an optimal LP whose solution or bound did not verify exactly: the budget or
/// cancellation that cut verification short, otherwise a verification fault.
fn unverified_stop_reason(
    mip_policy: &policy::MipPolicy,
    global_clock: &clock::GlobalClock,
    cancel: Option<&clock::CancelToken>,
) -> clock::StopReason {
    if clock::CancelToken::any_cancelled(cancel) {
        return clock::StopReason::Cancelled;
    }
    match search::check_budget(mip_policy, global_clock, cancel) {
        clock::CheckOutcome::Stop(r) => r,
        _ => clock::StopReason::Fault,
    }
}

fn stopped_result(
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

fn exact_bound_to_rational(
    problem: &problem::Problem,
    level: problem::objective::LevelId,
    safe: milp_simplex::bound::Safe,
) -> number::Rational {
    let obj_state = state::ObjectiveState::from_problem(problem, level.slot());

    obj_state.bound_from_safe(safe.value())
}

fn verify_or_convert_primals(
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
    if !value.is_finite() {
        return None;
    }
    if value == 0.0 {
        return Some(number::Rational::zero());
    }
    let bits = value.to_bits();
    let sign = if (bits >> 63) != 0 { -1_i128 } else { 1_i128 };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    let (mant, exp) = if exp_bits == 0 {
        (frac, 1 - 1023 - 52)
    } else {
        (frac | (1_u64 << 52), exp_bits - 1023 - 52)
    };
    let numer_mag = BigInt::from(mant) * BigInt::from(sign);
    let big = if exp >= 0 {
        let shift = u32::try_from(exp).ok()?;
        num_rational::BigRational::from_integer(numer_mag << shift)
    } else {
        let shift = u32::try_from(-exp).ok()?;
        num_rational::BigRational::new(numer_mag, BigInt::one() << shift)
    };

    Some(number::Rational::from_big(big))
}

fn build_optimality_witness(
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
