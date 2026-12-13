//! Immediate exact LP dispatch for continuous or already-fixed relaxations without discrete branching.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, Zero as _};

use milp_core::{check, clock, domain, problem, proof, space};
use milp_exact::number;
use milp_simplex::{policy as simplex_policy, session as simplex_session, solve as simplex_solve};

use crate::branch::{candidate, reduced_costs, state};
use crate::heur;
use crate::kernel::metrics;
use crate::lp_bridge::{basis, completion, direct, session};
use crate::policy;
use crate::presolve::record as presolve_record;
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

impl PureLpResult {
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

/// Like [`solve_pure_lp_with_held_levels`], enforcing holds on all earlier levels (unit tests).
#[cfg(test)]
pub(crate) fn solve_pure_lp(
    problem: &Arc<problem::Problem>,
    active_level: problem::objective::LevelId,
    mip_policy: &policy::MipPolicy,
    warm_basis: Option<&basis::BasisState>,
    cancel: Option<&clock::CancelToken>,
    global_clock: &mut clock::GlobalClock,
    global_metrics: &mut metrics::Metrics,
) -> Result<PureLpResult, search::SearchError> {
    solve_pure_lp_with_held_levels(
        problem,
        active_level,
        proof::HeldLevels::AllEarlier,
        mip_policy,
        warm_basis,
        (cancel, global_clock, global_metrics),
    )
}

/// Solves a pure continuous single-level problem cleanly through simplex, restricting
/// earlier-level recession checks to `held_levels`.
pub(crate) fn solve_pure_lp_with_held_levels(
    problem: &Arc<problem::Problem>,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    mip_policy: &policy::MipPolicy,
    warm_basis: Option<&basis::BasisState>,
    run: (
        Option<&clock::CancelToken>,
        &mut clock::GlobalClock,
        &mut metrics::Metrics,
    ),
) -> Result<PureLpResult, search::SearchError> {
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
        return Ok(stopped_result(
            active_level,
            reason,
            None,
            None,
            global_clock.level_sub_ticks(),
        ));
    }

    let lowered = Arc::new(direct::lower_problem(problem)?);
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

    // The LP is the whole solve: bound it and its exact verification together by the root-stage
    // and global work budgets only, not by the per-node work cap.
    let remaining = search::remaining_work_sub_ticks(mip_policy, global_clock);
    let mut req = root_cuts::root_lp_request(mip_policy, problem.constraints().len(), remaining);
    let allowance = Allowance {
        cap: (mip_policy.search.budgets.root_stage_cap.is_some() || remaining.is_some())
            .then_some(req.work),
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
        cancel,
        allowance,
    };
    let lp_outcome = run_lp(&dispatch, &mut lp, req, global_clock, global_metrics)?;
    // A numerical stop or an optimal basis that does not verify exactly is re-solved along the
    // polish ladder within the same allowance, keeping the most informative unproven result.
    // Capture the initial basis snapshot once before the ladder so every Warm pass starts from it.
    let mut ladder = simplex_policy::Polish::LADDER.into_iter();
    let mut best = settle(&dispatch, &mut lp, lp_outcome, global_clock)?;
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
            || !matches!(
                search::check_budget(mip_policy, global_clock, cancel),
                clock::CheckOutcome::Continue
            )
        {
            best.restate_stop(
                allowance.unverified_stop_reason(mip_policy, global_clock, cancel),
                global_clock.level_sub_ticks(),
            );
            break;
        }
        req.work = allowance.left(global_clock);
        let lp_outcome = run_lp(&dispatch, &mut lp, req, global_clock, global_metrics)?;
        let next = settle(&dispatch, &mut lp, lp_outcome, global_clock)?;
        let Some(reason) = next.stop_reason() else {
            return Ok(next);
        };
        let merged_dual = match (&best.outcome.best_dual_bound, &next.outcome.best_dual_bound) {
            (Some(a), Some(b)) => Some(if b > a { b.clone() } else { a.clone() }),
            (a, b) => a.clone().or_else(|| b.clone()),
        };
        if next.improves_on(&best) {
            best = next;
        }
        best.outcome.best_dual_bound = merged_dual;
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
            best.optimality = super::commit::build_opt_witness(problem, inc, active_level);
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
    cancel: Option<&'a clock::CancelToken>,
    allowance: Allowance,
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
    let cancel = dispatch.cancel.map(clock::CancelToken::as_atomic);
    let outcome = lp.solve(req, cancel, &mut work_clock)?;
    let delta = work_clock.take_delta();
    let spent = delta.sub_ticks();
    global_clock.merge_deltas([delta]);
    global_metrics.record_phase(metrics::Phase::RootLp, spent);
    global_metrics.record_node_lp(spent);

    Ok(outcome)
}

/// Verifies `lp_outcome` exactly and maps it onto a level result; an engine or verification
/// failure is a [`clock::StopReason::Fault`] stop.
fn settle(
    dispatch: &Dispatch<'_>,
    lp: &mut session::LpSession,
    lp_outcome: session::LpOutcome,
    global_clock: &mut clock::GlobalClock,
) -> Result<PureLpResult, search::SearchError> {
    let Dispatch {
        problem,
        active_level,
        held_levels,
        lowered,
        mip_policy,
        cancel,
        allowance,
    } = *dispatch;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut work_clock =
        clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
    let saved_basis = Some(lp.capture_basis(mip_policy.search.lex_hold.carry_warm_basis));
    let raw_rc = lp.take_reduced_costs();

    match lp_outcome {
        session::LpOutcome::Optimal {
            safe_bound, primal, ..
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
            // a valid finite safe dual bound. Never declare `Unbounded` without certifying exact
            // primal feasibility (either directly at the current vertex, via zero-objective LP, or
            // via ray-shifted feasibility).
            if safe_bound.is_none()
                && !problem.boxed()
                && let Some((ray, ray_vc)) = detect_unbounded_ray_with_confirmation(
                    problem,
                    active_level,
                    held_levels,
                    lowered,
                    mip_policy,
                    cancel,
                    &mut work_clock,
                )
            {
                let mut current_feasible = false;
                if lp.last_vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
                    && ray_vc == simplex_solve::solution::VertexConfirmation::Confirmed
                {
                    let bundle = state::ProblemBundle::unreduced(Arc::clone(problem))?;
                    if let completion::CompletionStatus::OptimalExact { values } =
                        completion::certify_lp_vertex_within(
                            lp,
                            &bundle.kernel_model,
                            allowance.left(global_clock),
                            cancel_atomic,
                            &mut work_clock,
                        )
                    {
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
                            candidate::CandidatePoint::ReducedRational(values),
                            cancel_atomic,
                            &mut work_clock,
                        );
                        if let Some(ref inc) = check_res.incumbent {
                            let families = problem.families().listed();
                            current_feasible = search::recession::values_to_point(
                                problem,
                                &inc.candidate.rational_values,
                            )
                            .is_some_and(|pt| {
                                ray.check_at_with_held_levels(
                                    problem,
                                    &pt,
                                    active_level,
                                    &[],
                                    &families,
                                    held_levels,
                                )
                                .is_ok()
                            });
                        }
                    }
                }
                if current_feasible {
                    let rd = work_clock.take_delta();
                    global_clock.merge_deltas([rd]);
                    return Ok(unbounded_pure_lp_result(
                        active_level,
                        ray,
                        saved_basis,
                        global_clock.level_sub_ticks(),
                    ));
                }
                let feas = prove_primal_feasibility(
                    dispatch,
                    saved_basis,
                    ray,
                    &mut work_clock,
                    global_clock,
                )?;
                let rd = work_clock.take_delta();
                global_clock.merge_deltas([rd]);
                return Ok(feas);
            }

            if lp.last_vertex_confirmation()
                != simplex_solve::solution::VertexConfirmation::Confirmed
            {
                let dual = safe_bound.map(|b| exact_bound_to_rational(problem, active_level, b));
                let rd = work_clock.take_delta();
                global_clock.merge_deltas([rd]);
                let stop = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
                return Ok(stopped_result(
                    active_level,
                    stop,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            }

            // The floating-point iterate is rarely exactly feasible, so verify the exact vertex of
            // the optimal basis first and fall back to the iterate only if that fails.
            let bundle = state::ProblemBundle::unreduced(Arc::clone(problem))?;
            let point = match completion::certify_lp_vertex_within(
                lp,
                &bundle.kernel_model,
                allowance.left(global_clock),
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

            let safe_rat = safe_bound.map(|b| exact_bound_to_rational(problem, active_level, b));
            // A dyadic safe bound cannot reach a non-dyadic optimum and is missing when an
            // unboxed column or steered row blocks it; the exact duals of the basis then bound the
            // level, and never close optimality without a proven dual bound reaching the vertex.
            let polish_work = allowance.left(global_clock);
            let exact_dual = || {
                lp.exact_dual_polish(
                    &ctx.problems.kernel_model,
                    polish_work,
                    &mut work_clock,
                    cancel_atomic,
                )
                .map(|raw| ctx.objective.snap_rational_to_lattice(&raw))
            };
            let Some(inc_state) = check_res.incumbent else {
                let dual = strongest_dual(safe_rat, None, exact_dual);
                let polish_delta = work_clock.take_delta();
                global_clock.merge_deltas([polish_delta]);
                let stop = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
                return Ok(stopped_result(
                    active_level,
                    stop,
                    dual,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                ));
            };

            let exact_obj = inc_state.candidate.active_value.clone();
            let dual = strongest_dual(safe_rat, Some(&exact_obj), exact_dual);
            let verified_dual_gap = dual.as_ref().is_some_and(|b| b >= &exact_obj);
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

            let reason = allowance.unverified_stop_reason(mip_policy, global_clock, cancel);
            Ok(PureLpResult {
                outcome: search::LevelOutcome {
                    level: active_level,
                    status: search::SolveStatus::FeasibleStopped { reason },
                    best_dual_bound: dual,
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
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => {
            if !problem.boxed()
                && let Some(ray) = search::recession::ray_with_held_levels(
                    problem,
                    active_level,
                    held_levels,
                    mip_policy,
                    cancel,
                    &mut work_clock,
                )
            {
                let feas = prove_primal_feasibility(
                    dispatch,
                    saved_basis,
                    ray,
                    &mut work_clock,
                    global_clock,
                )?;
                let rd = work_clock.take_delta();
                global_clock.merge_deltas([rd]);
                return Ok(feas);
            }
            let rd = work_clock.take_delta();
            global_clock.merge_deltas([rd]);
            Ok(stopped_result(
                active_level,
                clock::StopReason::Fault,
                None,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(PureLpResult {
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
                _ => clock::StopReason::Fault,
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
    detect_unbounded_ray_with_confirmation(
        problem,
        active_level,
        proof::HeldLevels::AllEarlier,
        lowered,
        mip_policy,
        cancel,
        clock,
    )
    .map(|(ray, _)| ray)
}

fn detect_unbounded_ray_with_confirmation(
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    lowered: &direct::LoweredModel,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Option<(proof::Ray, simplex_solve::solution::VertexConfirmation)> {
    if problem.boxed() || search::recession::has_unfixed_indicators_or_families(problem) {
        return None;
    }
    let mut sess = simplex_session::Session::new(
        Arc::clone(&lowered.simplex_model),
        mip_policy.lp_bridge.to_simplex_policy(),
    );
    if let Some(&oid) = lowered.objective_ids.get(active_level.slot()) {
        let _ = sess.activate(oid);
    }
    let req = simplex_solve::Request::new(
        simplex_solve::Budget::new(simplex_solve::Pivots::new(
            mip_policy.lp_bridge.max_node_pivots.get(),
        ))
        .with_work(mip_policy.lp_bridge.node_work_cap.as_cap()),
    )
    .with_bound(direct::map_bound_eval_mode(policy::BoundEvalMode::Direct));
    let cancel_atom = cancel.map(clock::CancelToken::as_atomic);
    let out = sess.solve_with_clock(req, cancel_atom, clock).ok()?;
    let simplex_solve::Outcome::Optimal(view) = out else {
        return None;
    };
    let vc = view.vertex_confirmation();

    // Invert lowered.col_map to translate simplex column IDs back to problem columns.
    let mut s_to_p: BTreeMap<milp_simplex::model::column::Id, problem::column::Id> =
        BTreeMap::new();
    for (slot, &scol) in lowered.col_map.iter().enumerate() {
        if let Ok(idx) = u32::try_from(slot) {
            s_to_p.insert(scol, problem::column::Id::new(idx));
        }
    }

    let mut steered = false;
    for (scol, _) in view.ray_candidates() {
        steered = true;
        if let Some(s_ray) = view.ray(scol)
            && let Some(ray) =
                map_and_check_ray(&s_ray, &s_to_p, problem, active_level, held_levels)
        {
            return Some((ray, vc));
        }
    }
    for (srow, _) in view.row_ray_candidates() {
        steered = true;
        if let Some(s_ray) = view.row_ray(srow)
            && let Some(ray) =
                map_and_check_ray(&s_ray, &s_to_p, problem, active_level, held_levels)
        {
            return Some((ray, vc));
        }
    }
    if !steered {
        return None;
    }
    let _ = view;

    search::recession::ray_with_held_levels(
        problem,
        active_level,
        held_levels,
        mip_policy,
        cancel,
        clock,
    )
    .map(|r| (r, vc))
}

fn unbounded_pure_lp_result(
    active_level: problem::objective::LevelId,
    ray: proof::Ray,
    basis_state: Option<basis::BasisState>,
    work_spent_sub_ticks: u64,
) -> PureLpResult {
    PureLpResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status: search::SolveStatus::Unbounded,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: Some(ray),
        optimality: None,
        basis: basis_state,
        reduced_costs: None,
    }
}

fn prove_primal_feasibility(
    dispatch: &Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<PureLpResult, search::SearchError> {
    let Dispatch {
        problem,
        active_level,
        mip_policy,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let mut builder = problem::builder::Builder::new();
    let map_build_err = |err: problem::builder::Error| {
        search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
    };
    for (_, col) in problem.columns().iter() {
        builder.add_column(*col).map_err(map_build_err)?;
    }
    for (_, con) in problem.constraints().iter() {
        if let Some(lin) = con.as_linear() {
            builder
                .add_linear_domain(lin.terms().to_vec(), lin.range(), con.origin())
                .map_err(map_build_err)?;
        }
    }
    let zero_obj = builder.objective(Vec::new()).map_err(map_build_err)?;
    builder
        .level(problem::objective::Level::new(
            zero_obj,
            0_i128,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .map_err(map_build_err)?;
    let zero_prob = Arc::new(builder.build().map_err(map_build_err)?);
    let zero_level = zero_prob
        .objectives()
        .levels()
        .next()
        .map_or(active_level, |(id, _)| id);
    let zero_lowered = Arc::new(direct::lower_problem(&zero_prob)?);
    let mut zero_lp = session::LpSession::from_lowered(zero_lowered, mip_policy.lp_bridge);
    let mut req = root_cuts::root_lp_request(
        mip_policy,
        zero_prob.constraints().len(),
        Some(allowance.left(global_clock).sub_ticks()),
    );
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    req.bound_mode = policy::BoundEvalMode::Direct;

    let mut out = zero_lp.solve(req, cancel_atomic, work_clock)?;
    if matches!(out, session::LpOutcome::Optimal { .. })
        && (zero_lp.last_vertex_confirmation()
            != simplex_solve::solution::VertexConfirmation::Confirmed
            || {
                let bundle = state::ProblemBundle::unreduced(Arc::clone(&zero_prob))?;
                !matches!(
                    completion::certify_lp_vertex_within(
                        &zero_lp,
                        &bundle.kernel_model,
                        allowance.left(global_clock),
                        cancel_atomic,
                        work_clock,
                    ),
                    completion::CompletionStatus::OptimalExact { .. }
                )
            })
    {
        let zero_snap = zero_lp.snapshot();
        for pass in simplex_policy::Polish::LADDER {
            if allowance.exhausted(global_clock)
                || !matches!(
                    search::check_budget(mip_policy, global_clock, cancel),
                    clock::CheckOutcome::Continue
                )
            {
                break;
            }
            if !zero_lp.reseat(pass, Some(&zero_snap))? {
                continue;
            }
            req.work =
                policy::DetBudget::from_sub_ticks(allowance.left(global_clock).sub_ticks().max(1));
            let next_out = zero_lp.solve(req, cancel_atomic, work_clock)?;
            out = next_out;
            if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
                break;
            }
            if matches!(out, session::LpOutcome::Optimal { .. })
                && zero_lp.last_vertex_confirmation()
                    == simplex_solve::solution::VertexConfirmation::Confirmed
            {
                break;
            }
        }
    }
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(PureLpResult {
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
        session::LpOutcome::Optimal { .. }
            if zero_lp.last_vertex_confirmation()
                == simplex_solve::solution::VertexConfirmation::Confirmed =>
        {
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&zero_prob))?;
            if let completion::CompletionStatus::OptimalExact { values } =
                completion::certify_lp_vertex_within(
                    &zero_lp,
                    &bundle.kernel_model,
                    allowance.left(global_clock),
                    cancel_atomic,
                    work_clock,
                )
            {
                let ctx = state::LevelContext::new(bundle, zero_level.slot(), None);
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
                    candidate::CandidatePoint::ReducedRational(values),
                    cancel_atomic,
                    work_clock,
                );
                if let Some(ref inc) = check_res.incumbent {
                    let families = problem.families().listed();
                    if search::recession::values_to_point(problem, &inc.candidate.rational_values)
                        .is_some_and(|pt| {
                            ray.check_at_with_held_levels(
                                problem,
                                &pt,
                                active_level,
                                &[],
                                &families,
                                dispatch.held_levels,
                            )
                            .is_ok()
                        })
                    {
                        return Ok(unbounded_pure_lp_result(
                            active_level,
                            ray,
                            saved_basis,
                            global_clock.level_sub_ticks(),
                        ));
                    }
                }
            }
            if let Some(shifted_res) = prove_feasibility_along_ray(
                dispatch,
                saved_basis.clone(),
                ray.clone(),
                work_clock,
                global_clock,
            )? {
                return Ok(shifted_res);
            }
            Ok(infeasible_or_unbounded_result(
                active_level,
                ray,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Cancelled,
            ..
        } => Ok(stopped_result(
            active_level,
            clock::StopReason::Cancelled,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )),
        _ if clock::CancelToken::any_cancelled(cancel) => Ok(stopped_result(
            active_level,
            clock::StopReason::Cancelled,
            None,
            saved_basis,
            global_clock.level_sub_ticks(),
        )),
        _ => {
            if let Some(shifted_res) = prove_feasibility_along_ray(
                dispatch,
                saved_basis.clone(),
                ray.clone(),
                work_clock,
                global_clock,
            )? {
                return Ok(shifted_res);
            }
            Ok(infeasible_or_unbounded_result(
                active_level,
                ray,
                saved_basis,
                global_clock.level_sub_ticks(),
            ))
        }
    }
}

/// Proves primal feasibility when every feasible point lies beyond simplex's `±2^53` box clamp by
/// solving the zero-objective LP over sides where `ray` is stationary and lifting any exact
/// vertex `x0` along `ray` (`x0 + t * ray`, `t >= 0`) to satisfy all original bounds and rows.
fn prove_feasibility_along_ray(
    dispatch: &Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<Option<PureLpResult>, search::SearchError> {
    let Dispatch {
        problem,
        active_level,
        mip_policy,
        cancel,
        allowance,
        ..
    } = *dispatch;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let num_cols = problem.columns().len();
    let mut ray_steps = vec![0_i128; num_cols];
    for &(col, step) in ray.entries() {
        if let Some(slot) = ray_steps.get_mut(col.slot()) {
            *slot = step;
        }
    }

    let mut builder = problem::builder::Builder::new();
    let map_build_err = |err: problem::builder::Error| {
        search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
    };
    for (col_id, col) in problem.columns().iter() {
        let step = ray_steps.get(col_id.slot()).copied().unwrap_or(0);
        let relaxed_col = if step == 0 {
            *col
        } else {
            let Ok(free) = problem::column::Column::sided(
                problem::column::Side::Free,
                problem::column::Side::Free,
                col.integrality(),
            ) else {
                return Ok(None);
            };
            free
        };
        builder.add_column(relaxed_col).map_err(map_build_err)?;
    }

    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            continue;
        };
        let mut dot_r = Some(0_i128);
        for &(col, coeff) in lin.terms() {
            let step = ray_steps.get(col.slot()).copied().unwrap_or(0);
            if step == 0 || coeff == 0 {
                continue;
            }
            dot_r = dot_r.and_then(|acc| {
                i128::from(coeff)
                    .checked_mul(step)
                    .and_then(|p| acc.checked_add(p))
            });
        }
        let Some(dr) = dot_r else {
            return Ok(None);
        };
        let (lin_lo, lin_hi) = lin.range().bounds();
        let next_range = match dr.cmp(&0) {
            std::cmp::Ordering::Equal => Some(lin.range()),
            std::cmp::Ordering::Greater => lin_hi.map(domain::Range::AtMost),
            std::cmp::Ordering::Less => lin_lo.map(domain::Range::AtLeast),
        };
        if let Some(range) = next_range {
            builder
                .add_linear_domain(lin.terms().to_vec(), range, con.origin())
                .map_err(map_build_err)?;
        }
    }

    let zero_obj = builder.objective(Vec::new()).map_err(map_build_err)?;
    builder
        .level(problem::objective::Level::new(
            zero_obj,
            0_i128,
            None,
            problem::objective::HoldRule::Exact,
            None,
            problem::objective::Position::Last,
        ))
        .map_err(map_build_err)?;
    let rel_prob = Arc::new(builder.build().map_err(map_build_err)?);
    let rel_lowered = Arc::new(direct::lower_problem(&rel_prob)?);
    let mut rel_lp = session::LpSession::from_lowered(rel_lowered, mip_policy.lp_bridge);
    let mut req = root_cuts::root_lp_request(
        mip_policy,
        rel_prob.constraints().len(),
        Some(allowance.left(global_clock).sub_ticks()),
    );
    req.pivots = policy::PositiveCount::const_new(u32::MAX);
    req.bound_mode = policy::BoundEvalMode::Direct;

    let out = rel_lp.solve(req, cancel_atomic, work_clock)?;
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => Ok(Some(PureLpResult {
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
        })),
        session::LpOutcome::Optimal { .. }
            if rel_lp.last_vertex_confirmation()
                == simplex_solve::solution::VertexConfirmation::Confirmed =>
        {
            let bundle = state::ProblemBundle::unreduced(rel_prob)?;
            if let completion::CompletionStatus::OptimalExact { values } =
                completion::certify_lp_vertex_within(
                    &rel_lp,
                    &bundle.kernel_model,
                    allowance.left(global_clock),
                    cancel_atomic,
                    work_clock,
                )
                && shifted_point_feasible(problem, &values, &ray_steps)
            {
                return Ok(Some(unbounded_pure_lp_result(
                    active_level,
                    ray,
                    saved_basis,
                    global_clock.level_sub_ticks(),
                )));
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

/// Checks in exact `BigRational` arithmetic that there exists `t >= 0` (integral when any ray
/// coordinate moves an integer column) such that `base_vals + t * ray_steps` satisfies every
/// original column bound and linear constraint of `problem`.
pub(crate) fn shifted_point_feasible(
    problem: &problem::Problem,
    base_vals: &[number::Rational],
    ray_steps: &[i128],
) -> bool {
    if base_vals.len() != problem.columns().len() || ray_steps.len() != problem.columns().len() {
        return false;
    }
    let big_base: Vec<BigRational> = base_vals
        .iter()
        .map(number::Rational::to_big_rational)
        .collect();
    let mut min_t = BigRational::zero();
    let mut need_integral_t = false;

    for (cid, col) in problem.columns().iter() {
        let Some(x0) = big_base.get(cid.slot()) else {
            return false;
        };
        let dr = ray_steps.get(cid.slot()).copied().unwrap_or(0);
        if dr != 0 && col.integrality() == problem::column::Integrality::Integer {
            need_integral_t = true;
        }
        if dr == 0 && col.integrality() == problem::column::Integrality::Integer && !x0.is_integer()
        {
            return false;
        }
        if dr > 0 {
            if col.upper().finite().is_some() {
                return false;
            }
            if let Some(lo) = col.lower().finite() {
                let lo_r = BigRational::from_integer(BigInt::from(lo));
                if *x0 < lo_r {
                    let req = (&lo_r - x0) / BigRational::from_integer(BigInt::from(dr));
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else if dr < 0 {
            if col.lower().finite().is_some() {
                return false;
            }
            if let Some(hi) = col.upper().finite() {
                let hi_r = BigRational::from_integer(BigInt::from(hi));
                if *x0 > hi_r {
                    let req = (x0 - &hi_r) / BigRational::from_integer(BigInt::from(-dr));
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else {
            if let Some(lo) = col.lower().finite()
                && *x0 < BigRational::from_integer(BigInt::from(lo))
            {
                return false;
            }
            if let Some(hi) = col.upper().finite()
                && *x0 > BigRational::from_integer(BigInt::from(hi))
            {
                return false;
            }
        }
    }

    for (_, con) in problem.constraints().iter() {
        let Some(lin) = con.as_linear() else {
            return false;
        };
        let mut act0 = BigRational::zero();
        let mut act_r = BigInt::zero();
        for &(col, coeff) in lin.terms() {
            if coeff == 0 {
                continue;
            }
            let Some(x0) = big_base.get(col.slot()) else {
                return false;
            };
            let dr = ray_steps.get(col.slot()).copied().unwrap_or(0);
            act0 += x0 * BigInt::from(coeff);
            act_r += BigInt::from(coeff) * BigInt::from(dr);
        }
        let (lin_lo, lin_hi) = lin.range().bounds();
        if act_r.is_positive() {
            if lin_hi.is_some() {
                return false;
            }
            if let Some(lo) = lin_lo {
                let lo_r = BigRational::from_integer(BigInt::from(lo));
                if act0 < lo_r {
                    let req = (&lo_r - &act0) / BigRational::from_integer(act_r);
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else if act_r.is_negative() {
            if lin_lo.is_some() {
                return false;
            }
            if let Some(hi) = lin_hi {
                let hi_r = BigRational::from_integer(BigInt::from(hi));
                if act0 > hi_r {
                    let req = (&act0 - &hi_r) / BigRational::from_integer(-act_r);
                    if req > min_t {
                        min_t = req;
                    }
                }
            }
        } else {
            if let Some(lo) = lin_lo
                && act0 < BigRational::from_integer(BigInt::from(lo))
            {
                return false;
            }
            if let Some(hi) = lin_hi
                && act0 > BigRational::from_integer(BigInt::from(hi))
            {
                return false;
            }
        }
    }

    let final_t = if need_integral_t {
        BigRational::from_integer(min_t.ceil().to_integer())
    } else {
        min_t
    };
    !final_t.is_negative()
}

fn infeasible_or_unbounded_result(
    active_level: problem::objective::LevelId,
    ray: proof::Ray,
    basis_state: Option<basis::BasisState>,
    work_spent_sub_ticks: u64,
) -> PureLpResult {
    PureLpResult {
        outcome: search::LevelOutcome {
            level: active_level,
            status: search::SolveStatus::InfeasibleOrUnbounded,
            best_dual_bound: None,
            best_incumbent: None,
            hold_state: search::HoldState::None,
            nodes_explored: 1,
            work_spent_sub_ticks,
            incumbent_trail: search::IncumbentTrail::default(),
        },
        incumbent: None,
        ray: Some(ray),
        optimality: None,
        basis: basis_state,
        reduced_costs: None,
    }
}

fn map_and_check_ray(
    s_ray: &milp_simplex::cert::Ray,
    s_to_p: &BTreeMap<milp_simplex::model::column::Id, problem::column::Id>,
    problem: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
) -> Option<proof::Ray> {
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
    let families = problem.families().listed();
    candidate_ray
        .check_with_held_levels(problem, active_level, &[], &families, held_levels)
        .ok()
        .map(|()| candidate_ray)
}

/// Certifies `ray`, found on a presolved form of `original`, against `original`'s own columns;
/// one that does not verify there is derived again from `original`'s recession LP, whose stop
/// reason is returned when it proves no ray. Verifies the candidate or derived ray at `base_point`
/// via [`proof::Ray::check_at`] when `base_point` is `Some` (and refuses unfixed indicators or
/// lazy families when `base_point` is `None`).
pub(crate) fn original_ray_at(
    ray: Option<proof::Ray>,
    original: &problem::Problem,
    active_level: problem::objective::LevelId,
    base_point: Option<&space::Point>,
    mip_policy: &policy::MipPolicy,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<proof::Ray, clock::StopReason> {
    original_ray_at_with_held_levels(
        ray,
        original,
        active_level,
        proof::HeldLevels::AllEarlier,
        base_point,
        (mip_policy, cancel),
        clock,
    )
}

/// Like [`original_ray_at`], restricting earlier-level objective holds to `held_levels`.
pub(crate) fn original_ray_at_with_held_levels(
    ray: Option<proof::Ray>,
    original: &problem::Problem,
    active_level: problem::objective::LevelId,
    held_levels: proof::HeldLevels<'_>,
    base_point: Option<&space::Point>,
    opts: (&policy::MipPolicy, Option<&clock::CancelToken>),
    clock: &mut clock::DetClock,
) -> Result<proof::Ray, clock::StopReason> {
    let (mip_policy, cancel) = opts;
    let families = original.families().listed();
    if let Some(ray) = ray {
        let verified = match base_point {
            Some(pt) => ray
                .check_at_with_held_levels(original, pt, active_level, &[], &families, held_levels)
                .is_ok(),
            None => {
                !search::recession::has_unfixed_indicators_or_families(original)
                    && ray
                        .check_with_held_levels(original, active_level, &[], &families, held_levels)
                        .is_ok()
            }
        };
        if verified {
            return Ok(ray);
        }
    }
    match search::recession::settle_at_with_held_levels(
        original,
        active_level,
        base_point,
        held_levels,
        mip_policy,
        cancel,
        clock,
    ) {
        search::recession::Recession::Ray(ray) => Ok(ray),
        // The presolved relaxation recedes where the original provably does not.
        search::recession::Recession::Bounded => Err(clock::StopReason::Fault),
        search::recession::Recession::Undecided { reason } => Err(reason),
    }
}

/// Work shared by the LP solve and its exact verification.
#[derive(Clone, Copy)]
struct Allowance {
    /// Root-stage or global cap on the whole pure-LP solve, `None` when neither is set.
    cap: Option<policy::DetBudget>,
    /// Cumulative global work when the solve started.
    start: u64,
}

impl Allowance {
    /// Work left for the next verification step.
    fn left(&self, global_clock: &clock::GlobalClock) -> policy::DetBudget {
        let spent = global_clock
            .cumulative_sub_ticks()
            .saturating_sub(self.start);
        let cap = self.cap.map_or(u64::MAX / 4, policy::DetBudget::sub_ticks);
        policy::DetBudget::from_sub_ticks(cap.saturating_sub(spent).max(1))
    }

    /// Returns `true` when a cap is set and the solve has spent all of it.
    fn exhausted(&self, global_clock: &clock::GlobalClock) -> bool {
        let spent = global_clock
            .cumulative_sub_ticks()
            .saturating_sub(self.start);
        self.cap.is_some_and(|cap| spent >= cap.sub_ticks())
    }

    /// Stop reason for an optimal LP whose solution or bound did not verify exactly: cancellation
    /// or the cap verification used up, or a verification fault otherwise.
    fn unverified_stop_reason(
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
fn strongest_dual(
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

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{self, builder, column, constraint, objective};
    use milp_exact::number;

    use crate::kernel::metrics;
    use crate::policy;
    use crate::search;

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
        let res = super::solve_pure_lp(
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
            super::strongest_dual(safe.cloned(), Some(&obj), || exact.cloned())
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
            super::strongest_dual(safe.cloned(), None, || exact.cloned())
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
            let allowance = super::Allowance {
                cap: Some(budget),
                start: 0,
            };
            let below = clock::GlobalClock::with_historical(weights, cap - 1, Default::default());
            let at = clock::GlobalClock::with_historical(weights, cap, Default::default());
            assert!(!allowance.exhausted(&below));
            assert!(allowance.exhausted(&at));
        }
        let uncapped = super::Allowance {
            cap: None,
            start: 0,
        };
        let clk = clock::GlobalClock::with_historical(weights, u64::MAX / 2, Default::default());
        assert!(!uncapped.exhausted(&clk));
    }
}
