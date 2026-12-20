//! Deterministic parallel Node 0 portfolio, initial sequential LP gate, and AuxSettlement adoption.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use milp_core::{clock, exec, problem, proof, space};
use milp_cuts::cuts::pool;
use milp_exact::{number, value};
use milp_heur::heur::{self, adapter, scheduler, suite};
use milp_model::kernel::{dive::DiveArm, metrics, regime};
use milp_model::lp_bridge::{basis, completion, session, verify};
use milp_model::policy;

use crate::branch::{reduced_costs, state};
use crate::search::{self, commit, node_tasks, pure_lp, root_cuts, root_tasks};

/// Bundled inputs calling [`run_par_root_with_pre_lp_seed`].
pub(crate) struct ParRootRequest<'a> {
    pub(crate) ctx: &'a Arc<state::LevelContext>,
    pub(crate) mip_policy: &'a policy::MipPolicy,
    pub(crate) execution: &'a exec::Execution,
    pub(crate) carried_incumbent: Option<search::IncumbentRecord>,
    pub(crate) exact_held: &'a [number::Rational],
    pub(crate) held_levels: proof::HeldLevels<'a>,
    pub(crate) cancel: Option<&'a clock::CancelToken>,
}

/// Mutable targets updated during [`run_par_root_with_pre_lp_seed`].
pub(crate) struct ParRootTargets<'a> {
    pub(crate) primary_lp: &'a mut session::LpSession,
    pub(crate) cut_pool: &'a mut pool::CutPool,
    pub(crate) fixings: &'a mut reduced_costs::GlobalFixingTable,
    pub(crate) global_clock: &'a mut clock::GlobalClock,
    pub(crate) det_clock: &'a mut clock::DetClock,
    pub(crate) delta: &'a mut metrics::MetricsDelta,
    pub(crate) heur_scheduler: &'a mut scheduler::HeurScheduler,
    pub(crate) heur_delta: &'a mut scheduler::SchedulerDelta,
    pub(crate) observer: &'a mut dyn search::SearchObserver,
}

/// Cut/branch transition payload carried inside [`ParRootOutcome::ContinueToCuts`].
pub(crate) struct ParRootContinuation {
    pub(crate) primals: Option<Vec<f64>>,
    pub(crate) steering_primals: Option<Vec<f64>>,
    pub(crate) basis: Option<basis::BasisState>,
    pub(crate) safe_bound: Option<number::Rational>,
    pub(crate) reduced_costs: Option<verify::RawReducedCostBundle>,
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Outcome of the initial root LP + parallel root portfolio phase prior to root cuts.
pub(crate) enum ParRootOutcome {
    /// Root relaxation settled infeasible.
    Infeasible,
    /// Root relaxation proved unbounded with an optional verified recession ray, incumbent, and
    /// fallback continuation if original-space unbounded certification is deferred.
    Unbounded {
        ray: Option<proof::Ray>,
        incumbent: Option<search::IncumbentRecord>,
        continuation: Box<ParRootContinuation>,
    },
    /// Cut/branch transition ready with accumulated bounds, primals, warm basis, and cuts.
    ContinueToCuts(Box<ParRootContinuation>),
    /// Work limit or external cancellation stopped Node 0 early.
    Stopped {
        reason: clock::StopReason,
        best_dual_bound: Option<number::Rational>,
        incumbent: Option<search::IncumbentRecord>,
        candidate_ray: Option<proof::Ray>,
    },
}

/// Runs sequential opening root LP (when configured or single-worker) followed by deterministic
/// parallel root portfolio rounds (`CutLoop`, `AuxLp`, `DiveWorker`), adopting settled auxiliary
/// LP outcomes (`aux_settle_adopt_settled`) and merging strictly in canonical `WorkerId` order.
#[cfg(test)]
pub(crate) fn run_par_root(
    req_in: ParRootRequest<'_>,
    targets: ParRootTargets<'_>,
) -> Result<ParRootOutcome, search::SearchError> {
    run_par_root_with_pre_lp_seed(req_in, targets, None)
}

/// Runs the opening LP and parallel root portfolio carrying an optional pre-LP integer seed.
pub(crate) fn run_par_root_with_pre_lp_seed(
    req_in: ParRootRequest<'_>,
    targets: ParRootTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
) -> Result<ParRootOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let execution = req_in.execution;
    let cancel = req_in.cancel;
    let primary_lp = targets.primary_lp;
    let cut_pool = targets.cut_pool;
    let fixings = targets.fixings;
    let global_clock = targets.global_clock;
    let det_clock = targets.det_clock;
    let delta = targets.delta;
    let heur_scheduler = targets.heur_scheduler;
    let heur_delta = targets.heur_delta;
    let observer = targets.observer;

    let par_pol = &mip_policy.search.par_root;
    let mut best_incumbent = req_in.carried_incumbent;
    let mut best_safe_bound: Option<number::Rational> = None;
    let mut best_basis: Option<basis::BasisState> = None;
    let mut settled_primals: Option<Vec<f64>> = None;
    let mut steering_primals: Option<Vec<f64>> = None;
    let mut last_lp_outcome: Option<session::LpOutcome> = None;
    let mut best_reduced_costs: Option<verify::RawReducedCostBundle> = None;
    let mut cut_loop_advanced = false;
    let mut cut_loop_lp: Option<Box<session::LpSession>> = None;
    let mut candidate_ray: Option<proof::Ray> = None;

    let effective_workers = execution.workers().get() as usize;
    let cancel_atomic = cancel.map(clock::CancelToken::as_atomic);
    let prob = &ctx.problems.problem;

    // Sequential opening root LP pass before spawning helper workers when enabled or single-worker.
    if par_pol.initial_lp_before_spawn.is_on() || par_pol.enabled.is_off() || effective_workers == 1
    {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }

        let t0 = det_clock.spent_sub_ticks();
        let global_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
        let burst_cap =
            if (par_pol.enabled.is_on() && effective_workers > 1) || best_incumbent.is_none() {
                let burst_ticks = if par_pol.enabled.is_on() && effective_workers > 1 {
                    ROOT_PARALLEL_THRESHOLD_TICKS
                } else {
                    SINGLE_THREAD_LP_BURST_TICKS
                };
                Some(policy::DetBudget::from_ticks(burst_ticks).sub_ticks())
            } else {
                None
            };
        let warm_cap = Some(burst_cap.unwrap_or_else(|| {
            policy::DetBudget::from_ticks(SINGLE_THREAD_LP_BURST_TICKS).sub_ticks()
        }));
        let warm_req = root_cuts::root_lp_request(mip_policy, prob.constraints().len(), warm_cap);
        let warm_out = if let Some(rem) = global_rem {
            let mut stop_guard = det_clock.push_stop_frame_sub_ticks(rem.max(1));
            primary_lp.presolve_warm_start(
                warm_req,
                ctx.objective.active_slot,
                cancel_atomic,
                stop_guard.clock_mut(),
            )?
        } else {
            primary_lp.presolve_warm_start(
                warm_req,
                ctx.objective.active_slot,
                cancel_atomic,
                det_clock,
            )?
        };
        delta.simplex_pivots = delta.simplex_pivots.saturating_add(warm_out.red_pivots);
        let warm_spent = det_clock.spent_sub_ticks().saturating_sub(t0);
        let red_lp_spent = warm_spent.saturating_sub(warm_out.presolve_sub_ticks);
        if global_rem.is_some_and(|rem| warm_spent >= rem) {
            delta.add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, red_lp_spent);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(red_lp_spent);
            let lp_clk = det_clock.take_delta();
            global_clock.merge_deltas([lp_clk]);
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
        }
        let single_thread_steering =
            (par_pol.enabled.is_off() || effective_workers <= 1) && best_incumbent.is_none();
        if primary_lp.has_pending_presolve_warm() && single_thread_steering {
            let rem_after_warm = global_rem.map(|g| g.saturating_sub(warm_spent).max(1));
            let t_cert = det_clock.spent_sub_ticks();
            let sb = if clock::CancelToken::flag_cancelled(cancel_atomic) {
                None
            } else {
                search::with_optional_stop_frame(det_clock, rem_after_warm, |active_clk| {
                    primary_lp.certify_pending_presolve_bound(cancel_atomic, active_clk)
                })?
            };
            let cert_delta = det_clock.spent_sub_ticks().saturating_sub(t_cert);
            let root_lp_delta = red_lp_spent.saturating_add(cert_delta);
            delta.add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, root_lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(root_lp_delta);
            let lp_clk = det_clock.take_delta();
            global_clock.merge_deltas([lp_clk]);
            if let Some(sb_val) = sb {
                let lb = ctx.objective.bound_from_safe(sb_val);
                if best_safe_bound.as_ref().is_none_or(|old| lb > *old) {
                    best_safe_bound = Some(lb);
                    if matches!(
                        search::check_budget(mip_policy, global_clock, cancel),
                        clock::CheckOutcome::Continue
                    ) {
                        search::report_dual_bound(
                            observer,
                            ctx.objective.active_level,
                            best_safe_bound.as_ref(),
                            best_incumbent.as_ref().map(|i| &i.point.objective),
                            global_clock.cumulative_sub_ticks(),
                        );
                    }
                }
            }
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
            steering_primals = primary_lp.primal_iterate();
            last_lp_outcome = Some(session::LpOutcome::Unsolved {
                cause: milp_simplex::solve::Cause::Budget,
                bound: None,
            });
        } else {
            if warm_out.status == session::PresolveWarmStatus::BudgetPaused {
                let _ = primary_lp.apply_pending_presolve_warm();
            }
            let polish_cap = burst_cap.map(|cap| {
                let rem = cap.saturating_sub(warm_spent);
                let floor = if warm_out.applied_warm {
                    policy::DetBudget::from_ticks(256).sub_ticks()
                } else {
                    1
                };
                rem.max(floor)
            });
            let polish_req =
                root_cuts::root_lp_request(mip_policy, prob.constraints().len(), polish_cap);
            let t_polish = det_clock.spent_sub_ticks();
            let out = if let Some(rem) = global_rem.map(|g| g.saturating_sub(warm_spent).max(1)) {
                let mut stop_guard = det_clock.push_stop_frame_sub_ticks(rem);
                primary_lp.solve(polish_req, cancel_atomic, stop_guard.clock_mut())?
            } else {
                primary_lp.solve(polish_req, cancel_atomic, det_clock)?
            };
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta
                .simplex_pivots
                .saturating_add(primary_lp.last_solve_pivots());
            let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t_polish);
            let root_lp_delta = lp_delta.saturating_add(red_lp_spent);
            delta.add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, root_lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(root_lp_delta);
            let lp_clk = det_clock.take_delta();
            global_clock.merge_deltas([lp_clk]);
            best_basis = Some(primary_lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )));

            match out {
                session::LpOutcome::Infeasible { verified: true, .. } => {
                    return Ok(ParRootOutcome::Infeasible);
                }
                session::LpOutcome::Infeasible {
                    verified: false, ..
                } => {
                    last_lp_outcome = Some(out);
                }
                session::LpOutcome::Cutoff { safe_bound } => {
                    let lb = ctx.objective.bound_from_safe(safe_bound.value());
                    if best_safe_bound.as_ref().is_none_or(|old| lb > *old) {
                        best_safe_bound = Some(lb);
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    }
                    last_lp_outcome = Some(out);
                }
                session::LpOutcome::Optimal {
                    ref safe_bound,
                    ref primal,
                    ..
                } => {
                    if let Some(sb) = safe_bound {
                        best_safe_bound = Some(ctx.objective.bound_from_safe(sb.value()));
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    } else if !prob.boxed()
                        && let Some(ray) = {
                            let ray_rem =
                                search::remaining_work_sub_ticks(mip_policy, global_clock);
                            if ray_rem == Some(0) {
                                None
                            } else {
                                let res = search::with_optional_stop_frame(
                                    det_clock,
                                    ray_rem,
                                    |active_clk| {
                                        pure_lp::detect_unbounded_ray_with_held_levels(
                                            prob,
                                            ctx.objective.active_level,
                                            req_in.held_levels,
                                            primary_lp.lowered(),
                                            mip_policy,
                                            cancel,
                                            active_clk,
                                        )
                                    },
                                );
                                let ray_clk = det_clock.take_delta();
                                if ray_clk.sub_ticks() > 0 {
                                    global_clock.merge_deltas([ray_clk]);
                                }
                                res
                            }
                        }
                    {
                        if best_incumbent.is_some() {
                            if let Some(rc) = primary_lp.take_reduced_costs() {
                                best_reduced_costs = Some(rc);
                            }
                            return Ok(ParRootOutcome::Unbounded {
                                ray: Some(ray.clone()),
                                incumbent: best_incumbent.clone(),
                                continuation: Box::new(ParRootContinuation {
                                    primals: Some(primal.clone()),
                                    steering_primals: Some(primal.clone()),
                                    basis: best_basis,
                                    safe_bound: best_safe_bound,
                                    reduced_costs: best_reduced_costs,
                                    incumbent: best_incumbent,
                                    candidate_ray: Some(ray),
                                }),
                            });
                        }
                        candidate_ray = Some(ray);
                    }
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    settled_primals = Some(primal.clone());
                    steering_primals = Some(primal.clone());
                    if par_pol.enabled.is_off() || effective_workers == 1 {
                        return Ok(ParRootOutcome::ContinueToCuts(Box::new(
                            ParRootContinuation {
                                primals: settled_primals,
                                steering_primals,
                                basis: best_basis,
                                safe_bound: best_safe_bound,
                                reduced_costs: best_reduced_costs,
                                incumbent: best_incumbent,
                                candidate_ray,
                            },
                        )));
                    }
                    last_lp_outcome = Some(out);
                }
                session::LpOutcome::Unsolved { cause, bound } => {
                    let effective_bound = if bound.is_some() {
                        bound
                    } else if cause != milp_simplex::solve::Cause::Cancelled
                        && best_safe_bound.is_none()
                    {
                        let cert_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
                        let sb =
                            primary_lp.certify_stopped_bound(cert_rem, cancel_atomic, det_clock)?;
                        let cert_clk = det_clock.take_delta();
                        let cert_sub = cert_clk.sub_ticks();
                        if cert_sub > 0 {
                            delta.add_phase_sub_ticks(metrics::Phase::RootLp, cert_sub);
                            delta.node_lp_sub_ticks =
                                delta.node_lp_sub_ticks.saturating_add(cert_sub);
                            global_clock.merge_deltas([cert_clk]);
                        }
                        sb
                    } else {
                        None
                    };
                    if let Some(sb) = effective_bound {
                        let r = ctx.objective.bound_from_safe(sb.value());
                        if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                            best_safe_bound = Some(r);
                            if cause != milp_simplex::solve::Cause::Cancelled
                                && matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                )
                            {
                                search::report_dual_bound(
                                    observer,
                                    ctx.objective.active_level,
                                    best_safe_bound.as_ref(),
                                    best_incumbent.as_ref().map(|i| &i.point.objective),
                                    global_clock.cumulative_sub_ticks(),
                                );
                            }
                        }
                    }
                    if cause == milp_simplex::solve::Cause::Cancelled {
                        return Ok(ParRootOutcome::Stopped {
                            reason: clock::StopReason::Cancelled,
                            best_dual_bound: best_safe_bound,
                            incumbent: best_incumbent,
                            candidate_ray,
                        });
                    }
                    if steering_primals.is_none() {
                        steering_primals = primary_lp.primal_iterate();
                    }
                    last_lp_outcome = Some(session::LpOutcome::Unsolved { cause, bound });
                }
            }
        }

        if matches!(last_lp_outcome, Some(session::LpOutcome::Unsolved { .. }))
            && (par_pol.enabled.is_off() || effective_workers == 1)
            && best_incumbent.is_none()
        {
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray: candidate_ray.clone(),
                });
            }
            if can_short_circuit_to_cuts(prob, best_safe_bound.as_ref(), best_incumbent.as_ref()) {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::ContinueToCuts(Box::new(
                    ParRootContinuation {
                        primals: settled_primals,
                        steering_primals,
                        basis: best_basis,
                        safe_bound: best_safe_bound,
                        reduced_costs: best_reduced_costs,
                        incumbent: best_incumbent,
                        candidate_ray,
                    },
                )));
            }
            best_incumbent = run_single_thread_steering_heuristics(
                SteeringRequest {
                    ctx: req_in.ctx,
                    mip_policy,
                    steering_primals: steering_primals.as_deref(),
                    pre_lp_seed,
                    best_incumbent,
                    exact_held: req_in.exact_held,
                    cancel,
                },
                (
                    det_clock,
                    global_clock,
                    delta,
                    heur_scheduler,
                    heur_delta,
                    &mut *observer,
                ),
            )?;

            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray: candidate_ray.clone(),
                });
            }
            if can_short_circuit_to_cuts(prob, best_safe_bound.as_ref(), best_incumbent.as_ref()) {
                primary_lp.discard_pending_presolve_warm();
                return Ok(ParRootOutcome::ContinueToCuts(Box::new(
                    ParRootContinuation {
                        primals: settled_primals,
                        steering_primals,
                        basis: best_basis,
                        safe_bound: best_safe_bound,
                        reduced_costs: best_reduced_costs,
                        incumbent: best_incumbent,
                        candidate_ray,
                    },
                )));
            }
            let t1 = det_clock.spent_sub_ticks();
            let rem_after = search::remaining_work_sub_ticks(mip_policy, global_clock);
            let req2 = root_cuts::root_lp_request(mip_policy, prob.constraints().len(), rem_after);
            let pass2 = solve_pass2_with_optional_presolve_resume(
                primary_lp,
                req2,
                rem_after,
                cancel_atomic,
                det_clock,
                delta,
            )?;
            let out2 = pass2.outcome;
            let pass2_mode = pass2.mode;
            let pass2_primals = pass2.steering_primals;
            let lp_delta = det_clock.spent_sub_ticks().saturating_sub(t1);
            delta.add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(lp_delta);
            let lp_clk2 = det_clock.take_delta();
            global_clock.merge_deltas([lp_clk2]);
            best_basis = Some(primary_lp.capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )));
            match out2 {
                session::LpOutcome::Infeasible { verified: true, .. } => {
                    return Ok(ParRootOutcome::Infeasible);
                }
                session::LpOutcome::Infeasible {
                    verified: false, ..
                } => {
                    last_lp_outcome = Some(out2);
                }
                session::LpOutcome::Cutoff { safe_bound } => {
                    let lb = ctx.objective.bound_from_safe(safe_bound.value());
                    if best_safe_bound.as_ref().is_none_or(|old| lb > *old) {
                        best_safe_bound = Some(lb);
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    }
                    last_lp_outcome = Some(out2);
                }
                session::LpOutcome::Optimal {
                    ref safe_bound,
                    ref primal,
                    ..
                } => {
                    if let Some(sb) = safe_bound {
                        best_safe_bound = Some(ctx.objective.bound_from_safe(sb.value()));
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    } else if !prob.boxed()
                        && candidate_ray.is_none()
                        && let Some(ray) = {
                            let ray_rem =
                                search::remaining_work_sub_ticks(mip_policy, global_clock);
                            if ray_rem == Some(0) {
                                None
                            } else {
                                let res = search::with_optional_stop_frame(
                                    det_clock,
                                    ray_rem,
                                    |active_clk| {
                                        pure_lp::detect_unbounded_ray_with_held_levels(
                                            prob,
                                            ctx.objective.active_level,
                                            req_in.held_levels,
                                            primary_lp.lowered(),
                                            mip_policy,
                                            cancel,
                                            active_clk,
                                        )
                                    },
                                );
                                let ray_clk = det_clock.take_delta();
                                if ray_clk.sub_ticks() > 0 {
                                    global_clock.merge_deltas([ray_clk]);
                                }
                                res
                            }
                        }
                    {
                        if best_incumbent.is_some() {
                            if let Some(rc) = primary_lp.take_reduced_costs() {
                                best_reduced_costs = Some(rc);
                            }
                            return Ok(ParRootOutcome::Unbounded {
                                ray: Some(ray.clone()),
                                incumbent: best_incumbent.clone(),
                                continuation: Box::new(ParRootContinuation {
                                    primals: Some(primal.clone()),
                                    steering_primals: Some(primal.clone()),
                                    basis: best_basis,
                                    safe_bound: best_safe_bound,
                                    reduced_costs: best_reduced_costs,
                                    incumbent: best_incumbent,
                                    candidate_ray: Some(ray),
                                }),
                            });
                        }
                        candidate_ray = Some(ray);
                    }
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    settled_primals = Some(primal.clone());
                    steering_primals = Some(primal.clone());
                    last_lp_outcome = Some(out2);
                }
                session::LpOutcome::Unsolved { cause, bound } => {
                    let allow_post_cert = match pass2_mode {
                        Pass2ResumeOutcome::Standard => true,
                        Pass2ResumeOutcome::ResumedActive => {
                            search::remaining_work_sub_ticks(mip_policy, global_clock) != Some(0)
                        }
                        Pass2ResumeOutcome::ResumedBudget(_)
                        | Pass2ResumeOutcome::ResumedExpired => false,
                    };
                    let effective_bound = if let Some(sb) = bound {
                        Some(sb.value())
                    } else if let Pass2ResumeOutcome::ResumedBudget(lifted) = pass2_mode {
                        lifted
                    } else if allow_post_cert
                        && cause != milp_simplex::solve::Cause::Cancelled
                        && best_safe_bound.is_none()
                    {
                        let cert_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
                        let sb =
                            primary_lp.certify_stopped_bound(cert_rem, cancel_atomic, det_clock)?;
                        let cert_clk = det_clock.take_delta();
                        let cert_sub = cert_clk.sub_ticks();
                        if cert_sub > 0 {
                            delta.add_phase_sub_ticks(metrics::Phase::RootLp, cert_sub);
                            delta.node_lp_sub_ticks =
                                delta.node_lp_sub_ticks.saturating_add(cert_sub);
                            global_clock.merge_deltas([cert_clk]);
                        }
                        sb.map(|s| s.value())
                    } else {
                        None
                    };
                    if let Some(sb_val) = effective_bound {
                        let r = ctx.objective.bound_from_safe(sb_val);
                        if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                            best_safe_bound = Some(r);
                            if cause != milp_simplex::solve::Cause::Cancelled
                                && matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                )
                            {
                                search::report_dual_bound(
                                    observer,
                                    ctx.objective.active_level,
                                    best_safe_bound.as_ref(),
                                    best_incumbent.as_ref().map(|i| &i.point.objective),
                                    global_clock.cumulative_sub_ticks(),
                                );
                            }
                        }
                    }
                    if cause == milp_simplex::solve::Cause::Cancelled {
                        return Ok(ParRootOutcome::Stopped {
                            reason: clock::StopReason::Cancelled,
                            best_dual_bound: best_safe_bound,
                            incumbent: best_incumbent,
                            candidate_ray,
                        });
                    }
                    steering_primals = pass2_primals
                        .or_else(|| primary_lp.primal_iterate())
                        .or(steering_primals);
                    last_lp_outcome = Some(session::LpOutcome::Unsolved { cause, bound });
                }
            }
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray: candidate_ray.clone(),
                });
            }
        }
    }

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, global_clock, cancel)
    {
        primary_lp.discard_pending_presolve_warm();
        return Ok(ParRootOutcome::Stopped {
            reason,
            best_dual_bound: best_safe_bound,
            incumbent: best_incumbent,
            candidate_ray,
        });
    }

    primary_lp.discard_pending_presolve_warm();
    if par_pol.enabled.is_off() || effective_workers <= 1 {
        return Ok(ParRootOutcome::ContinueToCuts(Box::new(
            ParRootContinuation {
                primals: settled_primals,
                steering_primals,
                basis: best_basis,
                safe_bound: best_safe_bound,
                reduced_costs: best_reduced_costs,
                incumbent: best_incumbent,
                candidate_ray,
            },
        )));
    }

    // Parallel root rounds (CutLoop + AuxLp + DiveWorker) metered strictly via DetClock.
    let lowered_arc = Arc::clone(primary_lp.lowered());
    let num_rounds = par_pol.max_rounds.get().clamp(1, 4);

    for round_idx in 0..num_rounds {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }

        let primary_already_settled = last_lp_outcome.as_ref().is_some_and(is_outcome_settled);
        if primary_already_settled {
            break;
        }

        let global_rem_sub_ticks = search::remaining_work_sub_ticks(mip_policy, global_clock);
        let worker_stop_sub_ticks = global_rem_sub_ticks.map(|rem| {
            rem.div_ceil(u64::try_from(effective_workers.max(1)).unwrap_or(1))
                .max(1)
        });
        let root_lp_spent = delta
            .phase_sub_ticks
            .get(metrics::Phase::RootLp.index())
            .copied()
            .unwrap_or(0);
        let allow_aux = round_idx == 0
            && par_pol.aux_lp_enabled.is_on()
            && !primary_already_settled
            && (root_lp_spent >= policy::DetBudget::from_ticks(16).sub_ticks()
                || par_pol.initial_lp_before_spawn.is_off());

        let base_worker_budget =
            par_root_round_lp_cap_sub_ticks(round_idx, mip_policy.search.budgets.root_stage_cap);

        let role_plan = build_role_plan(effective_workers, par_pol, allow_aux);
        let env = Arc::new(root_tasks::ParRootEnv {
            ctx: Arc::clone(ctx),
            mip_policy: *mip_policy,
            lowered: Arc::clone(&lowered_arc),
            initial_basis: best_basis.clone(),
            root_primals: steering_primals.clone(),
            incumbent_bound: best_incumbent
                .as_ref()
                .map(|inc| inc.point.objective.clone()),
            round_index: round_idx,
            worker_stage_budget_sub_ticks: base_worker_budget,
            worker_stop_sub_ticks,
            root_lp_sub_ticks: root_lp_spent,
            heur_scheduler: Box::new(heur_scheduler.clone()),
        });

        let solve_id = exec::SolveId::new(u64::from(round_idx) + 1);
        let env_ref = Arc::clone(&env);
        let roles_ref = Arc::new(role_plan);
        let cancel_owned = cancel.cloned();
        let exec_res = execution.execute_epoch(solve_id, cancel, move |wid| {
            let role = roles_ref
                .get(wid.index())
                .copied()
                .unwrap_or(search::RootTaskRole::DiveWorker);
            root_tasks::run_root_worker_task(wid, role, &env_ref, cancel_owned.as_ref())
        });

        let mut worker_outputs: Vec<root_tasks::RootTaskOutput> = match exec_res {
            Ok(list) => list.into_iter().collect::<Result<Vec<_>, _>>()?,
            Err(exec::ExecError::Cancelled { .. }) => {
                return Ok(ParRootOutcome::Stopped {
                    reason: clock::StopReason::Cancelled,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
            Err(source) => return Err(search::SearchError::Exec { source }),
        };

        if par_pol.canonical_ordinal_merge.is_on() {
            worker_outputs.sort_by_key(|o| o.worker_id);
        }

        let any_worker_hit_stop = worker_stop_sub_ticks.is_some_and(|cap| {
            worker_outputs
                .iter()
                .any(|w| w.clock_delta.sub_ticks() >= cap)
        });
        let clock_deltas: Vec<clock::ClockDelta> =
            worker_outputs.iter().map(|w| w.clock_delta).collect();
        global_clock.merge_deltas(clock_deltas);
        let batch_within_stop = !any_worker_hit_stop;

        let mut aux_settlement: Option<(
            basis::AuxSettlement,
            Option<verify::RawReducedCostBundle>,
        )> = None;
        let mut round_cut_loop_settled = false;

        for wout in worker_outputs {
            add_metrics_delta(delta, &wout.metrics_delta);
            // Never poison tree LNS cooldowns with misses from unsettled par_root steering rounds,
            // while still preserving CutoffJump outcomes, LNS hits, and sub-MIP cost samples.
            if wout.role == search::RootTaskRole::DiveWorker {
                let filtered = wout.heur_delta.without_lns_misses();
                heur_scheduler.merge_delta(&filtered);
                heur_delta.merge(&filtered);
            } else {
                heur_scheduler.merge_delta(&wout.heur_delta);
                heur_delta.merge(&wout.heur_delta);
            }

            if batch_within_stop
                && matches!(
                    search::check_budget(mip_policy, global_clock, cancel),
                    clock::CheckOutcome::Continue
                )
            {
                for cand in wout.candidates {
                    let cand_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
                    if cand_rem == Some(0) || clock::CancelToken::any_cancelled(cancel) {
                        break;
                    }
                    let evaluated =
                        search::with_optional_stop_frame(det_clock, cand_rem, |active_clk| {
                            node_tasks::incumbent_from_heur_candidate(
                                node_tasks::HeurEvalInput {
                                    ctx,
                                    mip_policy,
                                    incumbent_bound: best_incumbent
                                        .as_ref()
                                        .map(|b| &b.point.objective),
                                    held_limits: req_in.exact_held,
                                    found_at_node: 0,
                                    found_work_sub_ticks: global_clock.level_sub_ticks(),
                                    discovery: search::Discovery::new(
                                        heur::ExecutionStage::Root,
                                        metrics::Phase::RootHeuristics,
                                        global_clock.cumulative_sub_ticks(),
                                    ),
                                    cancel,
                                },
                                cand,
                                active_clk,
                            )
                        });
                    let eval_clk = det_clock.take_delta();
                    let eval_sub = eval_clk.sub_ticks();
                    if eval_sub > 0 {
                        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, eval_sub);
                        global_clock.merge_deltas([eval_clk]);
                    }
                    let eval_budget_ok = matches!(
                        search::check_budget(mip_policy, global_clock, cancel),
                        clock::CheckOutcome::Continue
                    );
                    if !eval_budget_ok {
                        break;
                    }
                    if let Some(rec) = evaluated {
                        let replace = best_incumbent
                            .as_ref()
                            .is_none_or(|prev| rec.point.objective < prev.point.objective);
                        if replace {
                            commit::announce_incumbent(
                                observer,
                                ctx.objective.active_level,
                                &rec,
                                global_clock.cumulative_sub_ticks(),
                            );
                            search::adopt_incumbent(&mut best_incumbent, rec);
                        }
                    }
                }
            }

            if !wout.fixings.is_empty() {
                let _ = fixings.merge_fixings(&wout.fixings);
            }
            for c in wout.separated_cuts {
                let _ = cut_pool.insert(c);
            }

            match wout.role {
                search::RootTaskRole::CutLoop => {
                    if let Some(out) = wout.lp_outcome {
                        if let Some(sb) = outcome_safe_bound(&out) {
                            let r = ctx.objective.bound_from_safe(sb.value());
                            if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                best_safe_bound = Some(r);
                                if batch_within_stop
                                    && matches!(
                                        search::check_budget(mip_policy, global_clock, cancel),
                                        clock::CheckOutcome::Continue
                                    )
                                    && !matches!(
                                        out,
                                        session::LpOutcome::Unsolved {
                                            cause: milp_simplex::solve::Cause::Cancelled,
                                            ..
                                        }
                                    )
                                {
                                    search::report_dual_bound(
                                        observer,
                                        ctx.objective.active_level,
                                        best_safe_bound.as_ref(),
                                        best_incumbent.as_ref().map(|i| &i.point.objective),
                                        global_clock.cumulative_sub_ticks(),
                                    );
                                }
                            }
                        }
                        if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
                            if let clock::CheckOutcome::Stop(reason) =
                                search::check_budget(mip_policy, global_clock, cancel)
                            {
                                return Ok(ParRootOutcome::Stopped {
                                    reason,
                                    best_dual_bound: best_safe_bound,
                                    incumbent: best_incumbent,
                                    candidate_ray,
                                });
                            }
                            if !batch_within_stop {
                                return Ok(ParRootOutcome::Stopped {
                                    reason: clock::StopReason::WorkLimit,
                                    best_dual_bound: best_safe_bound,
                                    incumbent: best_incumbent,
                                    candidate_ray,
                                });
                            }
                            return Ok(ParRootOutcome::Infeasible);
                        }
                        let is_terminal = is_outcome_settled(&out);
                        if is_terminal || !round_cut_loop_settled {
                            if wout.primals.is_some() {
                                steering_primals = wout.primals.clone();
                                if matches!(out, session::LpOutcome::Optimal { .. }) {
                                    settled_primals = wout.primals;
                                }
                            }
                            if wout.basis.is_some() {
                                best_basis = wout.basis;
                                cut_loop_advanced = true;
                            }
                            if wout.lp_session.is_some() {
                                cut_loop_lp = wout.lp_session;
                                cut_loop_advanced = true;
                            }
                            if is_terminal
                                || !last_lp_outcome.as_ref().is_some_and(is_outcome_settled)
                            {
                                last_lp_outcome = Some(out);
                            }
                            if wout.reduced_costs.is_some() {
                                best_reduced_costs = wout.reduced_costs;
                            }
                            if is_terminal {
                                round_cut_loop_settled = true;
                            }
                        }
                    }
                }
                search::RootTaskRole::AuxLp => {
                    if let Some(settle) = wout.aux_settlement
                        && aux_settlement.is_none()
                    {
                        aux_settlement = Some((settle, wout.reduced_costs));
                    }
                }
                search::RootTaskRole::DiveWorker => {}
            }
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }
        if !batch_within_stop {
            return Ok(ParRootOutcome::Stopped {
                reason: clock::StopReason::WorkLimit,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            });
        }

        // Adopt settled AuxSettlement cleanly if primary was unsettled (`aux_settle_adopt_settled`).
        let primary_settled = last_lp_outcome.as_ref().is_some_and(is_outcome_settled);
        if !primary_settled
            && let Some((settlement, aux_rc)) = aux_settlement
            && mip_policy.lp_bridge.aux_settle_adopt_settled.is_on()
        {
            if let clock::CheckOutcome::Stop(reason) =
                search::check_budget(mip_policy, global_clock, cancel)
            {
                return Ok(ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                });
            }
            let global_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
            let settle_cap = mip_policy
                .search
                .budgets
                .root_stage_cap
                .map(|c| {
                    global_rem.map_or(c, |rem| {
                        policy::DetBudget::from_sub_ticks(rem.max(1).min(c.sub_ticks()))
                    })
                })
                .unwrap_or_else(|| {
                    policy::DetBudget::from_sub_ticks(global_rem.unwrap_or(u64::MAX / 4).max(1))
                });
            let decision = search::with_optional_stop_frame(det_clock, global_rem, |active_clk| {
                completion::settle_primary_or_adopt_aux(
                    primary_lp,
                    policy::PositiveCount::const_new(64),
                    settle_cap,
                    Some(settlement),
                    mip_policy.lp_bridge.aux_settle_adopt_settled,
                    cancel_atomic,
                    active_clk,
                )
            })?;
            delta.lp_solves = delta.lp_solves.saturating_add(1);
            delta.simplex_pivots = delta
                .simplex_pivots
                .saturating_add(primary_lp.last_solve_pivots());
            let extra_delta = det_clock.take_delta();
            global_clock.merge_deltas([extra_delta]);

            match decision {
                completion::SettleDecision::AdoptedAux(adopted) => {
                    if aux_rc.is_some() {
                        best_reduced_costs = aux_rc;
                    }
                    let bas = adopted.basis;
                    let _ = primary_lp.load_basis_or_adapt(&bas);
                    best_basis = Some(bas);
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                    match adopted.outcome {
                        basis::SettledOutcome::Infeasible { .. } => {
                            return Ok(ParRootOutcome::Infeasible);
                        }
                        basis::SettledOutcome::Cutoff { bound } => {
                            let r = ctx.objective.bound_from_safe(bound.value());
                            if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                best_safe_bound = Some(r);
                                if matches!(
                                    search::check_budget(mip_policy, global_clock, cancel),
                                    clock::CheckOutcome::Continue
                                ) {
                                    search::report_dual_bound(
                                        observer,
                                        ctx.objective.active_level,
                                        best_safe_bound.as_ref(),
                                        best_incumbent.as_ref().map(|i| &i.point.objective),
                                        global_clock.cumulative_sub_ticks(),
                                    );
                                }
                            }
                            last_lp_outcome =
                                Some(session::LpOutcome::Cutoff { safe_bound: bound });
                        }
                        basis::SettledOutcome::Optimal {
                            safe_bound,
                            objective_approx,
                            primal_values,
                        } => {
                            if let Some(sb) = safe_bound {
                                let r = ctx.objective.bound_from_safe(sb.value());
                                if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                                    best_safe_bound = Some(r);
                                    if matches!(
                                        search::check_budget(mip_policy, global_clock, cancel),
                                        clock::CheckOutcome::Continue
                                    ) {
                                        search::report_dual_bound(
                                            observer,
                                            ctx.objective.active_level,
                                            best_safe_bound.as_ref(),
                                            best_incumbent.as_ref().map(|i| &i.point.objective),
                                            global_clock.cumulative_sub_ticks(),
                                        );
                                    }
                                }
                            }
                            let mut dense_p = vec![0.0_f64; prob.columns().len()];
                            for (slot_u32, val) in primal_values {
                                if let Some(d) = dense_p.get_mut(slot_u32 as usize) {
                                    *d = val;
                                }
                            }
                            settled_primals = Some(dense_p.clone());
                            steering_primals = Some(dense_p.clone());
                            last_lp_outcome = Some(session::LpOutcome::Optimal {
                                objective_approx,
                                safe_bound,
                                primal_dual_verified: safe_bound.is_some(),
                                primal: dense_p,
                            });
                        }
                    }
                }
                completion::SettleDecision::PrimaryOptimal {
                    objective_approx,
                    safe_bound,
                    basis,
                } => {
                    if let Some(sb) = safe_bound {
                        let r = ctx.objective.bound_from_safe(sb.value());
                        if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                            best_safe_bound = Some(r);
                            if matches!(
                                search::check_budget(mip_policy, global_clock, cancel),
                                clock::CheckOutcome::Continue
                            ) {
                                search::report_dual_bound(
                                    observer,
                                    ctx.objective.active_level,
                                    best_safe_bound.as_ref(),
                                    best_incumbent.as_ref().map(|i| &i.point.objective),
                                    global_clock.cumulative_sub_ticks(),
                                );
                            }
                        }
                    }
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    if let Some(primal) = primary_lp.primal_iterate() {
                        settled_primals = Some(primal.clone());
                        steering_primals = Some(primal.clone());
                        last_lp_outcome = Some(session::LpOutcome::Optimal {
                            objective_approx,
                            safe_bound,
                            primal_dual_verified: safe_bound.is_some(),
                            primal,
                        });
                    }
                    best_basis = Some(basis);
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                }
                completion::SettleDecision::PrimaryInfeasible { .. } => {
                    return Ok(ParRootOutcome::Infeasible);
                }
                completion::SettleDecision::PrimaryCutoff { safe_bound } => {
                    let r = ctx.objective.bound_from_safe(safe_bound.value());
                    if best_safe_bound.as_ref().is_none_or(|old| r > *old) {
                        best_safe_bound = Some(r);
                        if matches!(
                            search::check_budget(mip_policy, global_clock, cancel),
                            clock::CheckOutcome::Continue
                        ) {
                            search::report_dual_bound(
                                observer,
                                ctx.objective.active_level,
                                best_safe_bound.as_ref(),
                                best_incumbent.as_ref().map(|i| &i.point.objective),
                                global_clock.cumulative_sub_ticks(),
                            );
                        }
                    }
                    last_lp_outcome = Some(session::LpOutcome::Cutoff { safe_bound });
                    cut_loop_lp = None;
                    cut_loop_advanced = false;
                }
                completion::SettleDecision::Unsolved(_) => {}
            }
        }

        if last_lp_outcome.as_ref().is_some_and(is_outcome_settled) {
            break;
        }
    }

    if cut_loop_advanced {
        if let Some(worker_lp) = cut_loop_lp {
            *primary_lp = *worker_lp;
        } else if let Some(ref bas) = best_basis {
            let _ = primary_lp.load_basis_or_adapt(bas);
        }
    }

    if candidate_ray.is_none()
        && !prob.boxed()
        && matches!(
            last_lp_outcome,
            Some(session::LpOutcome::Optimal {
                safe_bound: None,
                ..
            })
        )
        && let Some(ray) = pure_lp::detect_unbounded_ray_with_held_levels(
            prob,
            ctx.objective.active_level,
            req_in.held_levels,
            primary_lp.lowered(),
            mip_policy,
            cancel,
            det_clock,
        )
    {
        candidate_ray = Some(ray.clone());
        if best_incumbent.is_some() {
            return Ok(ParRootOutcome::Unbounded {
                ray: Some(ray),
                incumbent: best_incumbent.clone(),
                continuation: Box::new(ParRootContinuation {
                    primals: settled_primals,
                    steering_primals,
                    basis: best_basis,
                    safe_bound: best_safe_bound,
                    reduced_costs: best_reduced_costs,
                    incumbent: best_incumbent,
                    candidate_ray,
                }),
            });
        }
    }

    Ok(ParRootOutcome::ContinueToCuts(Box::new(
        ParRootContinuation {
            primals: settled_primals,
            steering_primals,
            basis: best_basis,
            safe_bound: best_safe_bound,
            reduced_costs: best_reduced_costs,
            incumbent: best_incumbent,
            candidate_ray,
        },
    )))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pass2ResumeOutcome {
    Standard,
    ResumedActive,
    ResumedBudget(Option<value::Value>),
    ResumedExpired,
}

struct Pass2Solve {
    outcome: session::LpOutcome,
    mode: Pass2ResumeOutcome,
    steering_primals: Option<Vec<f64>>,
}

fn solve_pass2_with_optional_presolve_resume(
    primary_lp: &mut session::LpSession,
    req2: session::LpRequest,
    rem_after: Option<u64>,
    cancel_atomic: Option<&AtomicBool>,
    det_clock: &mut clock::DetClock,
    delta: &mut metrics::MetricsDelta,
) -> Result<Pass2Solve, search::SearchError> {
    let mut mode = Pass2ResumeOutcome::Standard;
    let mut resumed_primals: Option<Vec<f64>> = None;
    let out = search::with_optional_stop_frame(
        det_clock,
        rem_after,
        |active_clk| -> Result<session::LpOutcome, session::SessionError> {
            if primary_lp.has_pending_presolve_warm() {
                let t_res = active_clk.spent_sub_ticks();
                let total_sub = req2.work.sub_ticks().max(1);
                let reserve =
                    (total_sub / 16).min(policy::DetBudget::from_ticks(2_048).sub_ticks());
                let red_budget =
                    policy::DetBudget::from_sub_ticks(total_sub.saturating_sub(reserve).max(1));
                let res_out = primary_lp.resume_presolve_warm(
                    req2.pivots,
                    red_budget,
                    cancel_atomic,
                    active_clk,
                )?;
                delta.simplex_pivots = delta.simplex_pivots.saturating_add(res_out.red_pivots);
                if clock::CancelToken::flag_cancelled(cancel_atomic) {
                    primary_lp.discard_pending_presolve_warm();
                    mode = Pass2ResumeOutcome::ResumedExpired;
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Cancelled,
                        bound: None,
                    });
                }
                if active_clk.is_frame_expired() {
                    if res_out.status == session::PresolveWarmStatus::BudgetPaused {
                        resumed_primals = primary_lp.primal_iterate();
                    }
                    primary_lp.discard_pending_presolve_warm();
                    mode = Pass2ResumeOutcome::ResumedExpired;
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    });
                }
                if res_out.status == session::PresolveWarmStatus::BudgetPaused {
                    let lifted_bound =
                        primary_lp.certify_pending_presolve_bound(cancel_atomic, active_clk)?;
                    resumed_primals = primary_lp.primal_iterate();
                    primary_lp.discard_pending_presolve_warm();
                    mode = Pass2ResumeOutcome::ResumedBudget(lifted_bound);
                    return Ok(session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    });
                }
                mode = Pass2ResumeOutcome::ResumedActive;
                let res_spent = active_clk.spent_sub_ticks().saturating_sub(t_res);
                let polish_sub = req2.work.sub_ticks().saturating_sub(res_spent).max(1);
                let polish_req2 = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(polish_sub),
                    ..req2
                };
                let out = primary_lp.solve(polish_req2, cancel_atomic, active_clk)?;
                delta.lp_solves = delta.lp_solves.saturating_add(1);
                delta.simplex_pivots = delta
                    .simplex_pivots
                    .saturating_add(primary_lp.last_solve_pivots());
                Ok(out)
            } else {
                let out = primary_lp.solve(req2, cancel_atomic, active_clk)?;
                delta.lp_solves = delta.lp_solves.saturating_add(1);
                delta.simplex_pivots = delta
                    .simplex_pivots
                    .saturating_add(primary_lp.last_solve_pivots());
                Ok(out)
            }
        },
    )?;
    Ok(Pass2Solve {
        outcome: out,
        mode,
        steering_primals: resumed_primals,
    })
}

fn outcome_safe_bound(out: &session::LpOutcome) -> Option<milp_simplex::bound::Safe> {
    match out {
        session::LpOutcome::Optimal { safe_bound, .. } => *safe_bound,
        session::LpOutcome::Cutoff { safe_bound } => Some(*safe_bound),
        session::LpOutcome::Unsolved { bound, .. } => *bound,
        session::LpOutcome::Infeasible { .. } => None,
    }
}

/// Deterministic `DetClock` LP work threshold (in ticks) gating parallel root rounds.
const ROOT_PARALLEL_THRESHOLD_TICKS: u64 = 2_048;
/// Base deterministic `DetClock` per-round LP work budget (in ticks), scaled across rounds `0..=3`.
const ROOT_ROUND_LP_BASE_TICKS: u64 = 512;
/// Deterministic `DetClock` initial single-thread LP burst (in ticks) before steering heuristics.
const SINGLE_THREAD_LP_BURST_TICKS: u64 = 4_096;
/// Reference work scale for sizing single-thread LP-pause steering passes (in ticks).
const STEERING_PHASE_REF_TICKS: u64 = 49_152;
/// Per-pass steering caps (in ticks) when single-thread initial root LP hits the burst without an
/// incumbent, allowing LP-free and LP-steered discovery to run before committing a full root LP.
const STEERING_CLIQUE_CAP_TICKS: u64 = 5_120;
const STEERING_JUMP_CAP_TICKS: u64 = 7_680;
const STEERING_BEFORE_SEED_JUMP_CAP_TICKS: u64 = 9_216;
const STEERING_CONSTRUCTIVE_CAP_TICKS: u64 = 512;
const STEERING_DIVE_CAP_TICKS: u64 = 384;
const STEERING_LOCK_SEED_CAP_TICKS: u64 = 3_072;
const STEERING_SEEDED_JUMP_CAP_TICKS: u64 = 8_192;
/// Total cumulative budget across one single-thread LP-pause steering episode (in ticks).
const STEERING_TOTAL_CAP_TICKS: u64 = 32_768;
/// Shared continuous sibling-completion headroom ceiling across one steering episode (in ticks).
const STEERING_COMP_CAP_TICKS: u64 = 4_096;

const fn par_root_round_lp_cap_sub_ticks(
    round_idx: u32,
    root_stage_cap: Option<policy::DetBudget>,
) -> u64 {
    let shift = if round_idx > 3 { 3 } else { round_idx };
    let round_lp_cap = policy::DetBudget::from_ticks(ROOT_ROUND_LP_BASE_TICKS << shift).sub_ticks();
    match root_stage_cap {
        Some(cap) if cap.sub_ticks() < round_lp_cap => {
            if cap.sub_ticks() == 0 {
                1
            } else {
                cap.sub_ticks()
            }
        }
        _ => round_lp_cap,
    }
}

fn single_thread_steering_pass_cap(
    share: policy::RootRoleShare,
    has_incumbent: bool,
    max_ticks: u64,
) -> u64 {
    let role_cap = if has_incumbent {
        share.cap_with_incumbent.sub_ticks()
    } else {
        share.cap_without_incumbent.sub_ticks()
    };
    if share.weight_per_mille.get() == 0 || role_cap == 0 {
        return 0;
    }
    let phase_ref = policy::DetBudget::from_ticks(STEERING_PHASE_REF_TICKS).sub_ticks();
    let cap = policy::DetBudget::from_ticks(max_ticks).sub_ticks();
    let scaled = phase_ref.saturating_mul(u64::from(share.weight_per_mille.get())) / 1_000;
    let shared = if has_incumbent {
        scaled.min(role_cap)
    } else {
        scaled
    };
    let bounded = if shared < cap { shared } else { cap };
    if bounded == 0 { 1 } else { bounded }
}

fn single_thread_steering_passes(
    roles: &policy::RootRolePolicy,
    has_incumbent: bool,
) -> [(u64, &'static [heur::RuleFamily]); 4] {
    [
        (
            single_thread_steering_pass_cap(
                roles.constructive,
                has_incumbent,
                STEERING_CLIQUE_CAP_TICKS,
            ),
            &[heur::RuleFamily::RapidClique],
        ),
        (
            single_thread_steering_pass_cap(roles.jump, has_incumbent, STEERING_JUMP_CAP_TICKS),
            &[heur::RuleFamily::FeasibilityJump],
        ),
        (
            single_thread_steering_pass_cap(
                roles.constructive,
                has_incumbent,
                STEERING_CONSTRUCTIVE_CAP_TICKS,
            ),
            &[
                heur::RuleFamily::Shift,
                heur::RuleFamily::SetCover,
                heur::RuleFamily::LockFixing,
            ],
        ),
        (
            single_thread_steering_pass_cap(
                roles.dive_secondary,
                has_incumbent,
                STEERING_DIVE_CAP_TICKS,
            ),
            &[heur::RuleFamily::Dive(DiveArm::Linesearch)],
        ),
    ]
}

fn can_short_circuit_to_cuts(
    prob: &problem::Problem,
    safe_bound: Option<&number::Rational>,
    incumbent: Option<&search::IncumbentRecord>,
) -> bool {
    let has_frac_lazy = prob
        .families()
        .iter()
        .any(|f| f.capabilities() == space::lazy::Capabilities::Fractional);
    !has_frac_lazy
        && matches!((safe_bound, incumbent), (Some(lb), Some(inc)) if *lb >= inc.point.objective)
}

struct SteeringRequest<'a> {
    ctx: &'a Arc<state::LevelContext>,
    mip_policy: &'a policy::MipPolicy,
    steering_primals: Option<&'a [f64]>,
    pre_lp_seed: Option<&'a [i64]>,
    best_incumbent: Option<search::IncumbentRecord>,
    exact_held: &'a [number::Rational],
    cancel: Option<&'a clock::CancelToken>,
}

fn run_single_thread_steering_heuristics(
    req: SteeringRequest<'_>,
    targets: (
        &mut clock::DetClock,
        &mut clock::GlobalClock,
        &mut metrics::MetricsDelta,
        &mut scheduler::HeurScheduler,
        &mut scheduler::SchedulerDelta,
        &mut dyn search::SearchObserver,
    ),
) -> Result<Option<search::IncumbentRecord>, search::SearchError> {
    let SteeringRequest {
        ctx,
        mip_policy,
        steering_primals,
        pre_lp_seed,
        mut best_incumbent,
        exact_held,
        cancel,
    } = req;
    let (det_clock, global_clock, delta, heur_scheduler, heur_delta, observer) = targets;
    if mip_policy.heur.enabled.is_off() || best_incumbent.is_some() {
        return Ok(best_incumbent);
    }
    let (km, st) = (&ctx.problems.kernel_model, &ctx.problems.structure);
    let relaxed = steering_primals.map(|p| space::Relaxed::new(p.to_vec()));
    let mut suite_driver = suite::HeurSuite::new_boxed(mip_policy.heur, mip_policy.lp_bridge);
    suite_driver.set_ablation_overrides(heur_scheduler.ablation_overrides().clone());
    suite_driver.set_shared_model(Some(Arc::clone(&ctx.problems.kernel_model)));
    let before_lp_seed = pre_lp_seed.map(<[i64]>::to_vec);
    let mut par_lock_seed: Option<Vec<i64>> = None;

    let roles = &mip_policy.search.root_roles;
    let has_incumbent = best_incumbent.is_some();
    let root_lp_spent = delta
        .phase_sub_ticks
        .get(metrics::Phase::RootLp.index())
        .copied()
        .unwrap_or(0);
    let passes = single_thread_steering_passes(roles, has_incumbent);

    let mut m_snap = metrics::Metrics::new();
    m_snap.record_phase(metrics::Phase::RootLp, root_lp_spent);

    let setup_sub =
        search::root::lp_role_setup_sub_ticks(&mip_policy.execution.family_weights(), km);
    #[derive(Clone, Copy)]
    enum SeedSource {
        None,
        BeforeLp,
        ParLockFixing,
    }
    let before_seed_jump_cap = if before_lp_seed.is_some() {
        single_thread_steering_pass_cap(
            roles.jump,
            has_incumbent,
            STEERING_BEFORE_SEED_JUMP_CAP_TICKS,
        )
    } else {
        0
    };
    let lock_seed_cap = single_thread_steering_pass_cap(
        roles.constructive,
        has_incumbent,
        STEERING_LOCK_SEED_CAP_TICKS,
    );
    let seeded_jump_cap =
        single_thread_steering_pass_cap(roles.jump, has_incumbent, STEERING_SEEDED_JUMP_CAP_TICKS);
    // Run RapidClique, LP-steered FeasibilityJump, any preserved pre-LP partial seed, then
    // refresh LockFixing and retry FeasibilityJump with the LP-guided lock seed.
    let [p_clique, p_jump, p_cons, p_dive] = passes;
    let lock_rules: &[heur::RuleFamily] = &[heur::RuleFamily::LockFixing];
    let jump_rules: &[heur::RuleFamily] = &[heur::RuleFamily::FeasibilityJump];
    let schedule = [
        (p_clique.0, p_clique.1, true, SeedSource::None),
        (p_jump.0, p_jump.1, true, SeedSource::None),
        (
            before_seed_jump_cap,
            jump_rules,
            false,
            SeedSource::BeforeLp,
        ),
        (lock_seed_cap, lock_rules, true, SeedSource::None),
        (
            seeded_jump_cap,
            jump_rules,
            false,
            SeedSource::ParLockFixing,
        ),
        (p_cons.0, p_cons.1, true, SeedSource::None),
        (p_dive.0, p_dive.1, true, SeedSource::None),
    ];
    let mut steering_rem = policy::DetBudget::from_ticks(STEERING_TOTAL_CAP_TICKS).sub_ticks();
    let mut comp_rem = if km.has_continuous_columns() {
        adapter::sibling_completion_cap_for_policy(km, &m_snap, &mip_policy.lp_bridge, None)
            .min(policy::DetBudget::from_ticks(STEERING_COMP_CAP_TICKS).sub_ticks())
    } else {
        0
    };
    for (search_cap, rules, use_relaxation, seed_source) in schedule {
        if search_cap == 0 || steering_rem == 0 || best_incumbent.is_some() {
            continue;
        }
        match seed_source {
            SeedSource::None => {
                let _ = suite_driver.take_pre_lp_seed();
            }
            SeedSource::BeforeLp => {
                let Some(ref seed) = before_lp_seed else {
                    continue;
                };
                suite_driver.set_pre_lp_seed(Some(seed.clone()));
            }
            SeedSource::ParLockFixing => {
                if par_lock_seed.is_none() {
                    par_lock_seed = suite_driver.take_pre_lp_seed();
                }
                let Some(ref seed) = par_lock_seed else {
                    continue;
                };
                if before_lp_seed.as_ref().is_some_and(|b| b == seed) {
                    continue;
                }
                suite_driver.set_pre_lp_seed(Some(seed.clone()));
            }
        }
        let pass_relaxation = if use_relaxation {
            relaxed.as_ref()
        } else {
            None
        };
        let setup_rules = rules
            .iter()
            .filter(|rule| **rule != heur::RuleFamily::FeasibilityJump)
            .count();
        let base_cap = search_cap
            .saturating_add(
                setup_sub.saturating_mul(u64::try_from(setup_rules).unwrap_or(u64::MAX)),
            )
            .min(steering_rem);
        let rem_opt = search::remaining_work_sub_ticks(mip_policy, global_clock);
        if rem_opt == Some(0) {
            break;
        }
        let t_h = det_clock.spent_sub_ticks();
        let comp_headroom = comp_rem.min(steering_rem.saturating_sub(base_cap));
        let mut h_frame = det_clock
            .push_bounded_frame_sub_ticks(base_cap.saturating_add(comp_headroom).max(1), rem_opt);
        let req = suite::SuiteStageRequest {
            stage: heur::ExecutionStage::Root,
            model: km,
            relaxation: pass_relaxation,
            structure: Some(st),
            regime: regime::SearchRegime::default(),
            metrics: &m_snap,
            stage_budget_sub_ticks: Some(base_cap),
            cancel,
            selected_rules: Some(rules),
            active_slot: ctx.objective.active_slot,
            sub_presolver: Some(&crate::search::sub_presolve::PresolveAdapter),
        };
        let cands = suite_driver.run_stage(req, h_frame.clock_mut())?;
        let _ = h_frame.finish();
        let stage_delta = suite_driver.take_last_delta();
        heur_scheduler.merge_delta(&stage_delta);
        heur_delta.merge(&stage_delta);
        let spent_h = det_clock.spent_sub_ticks().saturating_sub(t_h);
        if rules == lock_rules && par_lock_seed.is_none() {
            par_lock_seed = suite_driver.take_pre_lp_seed();
        }
        let sw = suite_driver.last_stage_work();
        steering_rem = steering_rem.saturating_sub(spent_h);
        let comp_used = sw.heur_lp_sub_ticks.max(spent_h.saturating_sub(base_cap));
        comp_rem = comp_rem.saturating_sub(comp_used);
        delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, spent_h);
        delta.heur_lp_sub_ticks = delta.heur_lp_sub_ticks.saturating_add(sw.heur_lp_sub_ticks);
        let h_clk = det_clock.take_delta();
        global_clock.merge_deltas([h_clk]);
        for cand in cands {
            let cand_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
            if cand_rem == Some(0) || clock::CancelToken::any_cancelled(cancel) {
                break;
            }
            let evaluated = search::with_optional_stop_frame(det_clock, cand_rem, |active_clk| {
                node_tasks::incumbent_from_heur_candidate(
                    node_tasks::HeurEvalInput {
                        ctx,
                        mip_policy,
                        incumbent_bound: best_incumbent.as_ref().map(|b| &b.point.objective),
                        held_limits: exact_held,
                        found_at_node: 0,
                        found_work_sub_ticks: global_clock.level_sub_ticks(),
                        discovery: search::Discovery::new(
                            heur::ExecutionStage::Root,
                            metrics::Phase::RootHeuristics,
                            global_clock.cumulative_sub_ticks(),
                        ),
                        cancel,
                    },
                    cand,
                    active_clk,
                )
            });
            let e_clk = det_clock.take_delta();
            let e_sub = e_clk.sub_ticks();
            if e_sub > 0 {
                delta.add_phase_sub_ticks(metrics::Phase::RootHeuristics, e_sub);
                global_clock.merge_deltas([e_clk]);
            }
            let eval_budget_ok = matches!(
                search::check_budget(mip_policy, global_clock, cancel),
                clock::CheckOutcome::Continue
            );
            if let Some(rec) = evaluated
                && eval_budget_ok
                && best_incumbent
                    .as_ref()
                    .is_none_or(|old| rec.point.objective < old.point.objective)
            {
                commit::announce_incumbent(
                    observer,
                    ctx.objective.active_level,
                    &rec,
                    global_clock.cumulative_sub_ticks(),
                );
                search::adopt_incumbent(&mut best_incumbent, rec);
            }
            if !eval_budget_ok {
                break;
            }
        }
        if matches!(
            search::check_budget(mip_policy, global_clock, cancel),
            clock::CheckOutcome::Stop(_)
        ) {
            break;
        }
    }

    Ok(best_incumbent)
}

const fn is_outcome_settled(out: &session::LpOutcome) -> bool {
    matches!(
        out,
        session::LpOutcome::Optimal { .. }
            | session::LpOutcome::Infeasible { verified: true, .. }
            | session::LpOutcome::Cutoff { .. }
    )
}

fn build_role_plan(
    workers: usize,
    par_pol: &policy::ParRootPolicy,
    allow_aux: bool,
) -> Vec<search::RootTaskRole> {
    let mut roles = Vec::with_capacity(workers);
    let mut dive_assigned = 0_u16;
    let max_dives = par_pol.dive_max_workers.get();

    for idx in 0..workers {
        if idx == 0 {
            roles.push(search::RootTaskRole::CutLoop);
        } else if idx == 1 && allow_aux {
            roles.push(search::RootTaskRole::AuxLp);
        } else if dive_assigned < max_dives {
            dive_assigned = dive_assigned.saturating_add(1);
            roles.push(search::RootTaskRole::DiveWorker);
        } else {
            roles.push(search::RootTaskRole::CutLoop);
        }
    }

    roles
}

fn add_metrics_delta(dst: &mut metrics::MetricsDelta, src: &metrics::MetricsDelta) {
    for (d, &s) in dst
        .phase_sub_ticks
        .iter_mut()
        .zip(src.phase_sub_ticks.iter())
    {
        *d = d.saturating_add(s);
    }
    dst.heur_lp_sub_ticks = dst.heur_lp_sub_ticks.saturating_add(src.heur_lp_sub_ticks);
    dst.node_lp_sub_ticks = dst.node_lp_sub_ticks.saturating_add(src.node_lp_sub_ticks);
    dst.nodes_processed = dst.nodes_processed.saturating_add(src.nodes_processed);
    dst.lp_solves = dst.lp_solves.saturating_add(src.lp_solves);
    dst.simplex_pivots = dst.simplex_pivots.saturating_add(src.simplex_pivots);
    dst.cuts_applied = dst.cuts_applied.saturating_add(src.cuts_applied);
    dst.clauses_learned = dst.clauses_learned.saturating_add(src.clauses_learned);
    dst.tightenings = dst.tightenings.saturating_add(src.tightenings);
    dst.restarts = dst.restarts.saturating_add(src.restarts);
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use milp_core::problem::{builder, constraint, objective};
    use milp_core::{clock, domain, exec};
    use milp_cuts::cuts::pool;
    use milp_heur::heur::{self, scheduler};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::{direct, session};
    use milp_model::policy;

    use crate::branch::{reduced_costs, state};
    use crate::search::{self, root_cuts};

    #[test]
    fn par_root_transfers_worker0_live_lp_when_cut_loop_settles() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
        assert!(primary_lp.tableau(&prob).is_none());

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

        let out = super::run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(
            primary_lp.tableau(&prob).is_some(),
            "primary_lp must inherit Worker 0's live factored LpSession when CutLoop settles"
        );
        let roles_r1 = super::build_role_plan(2, &mip_policy.search.par_root, false);
        assert_eq!(
            roles_r1,
            vec![
                search::RootTaskRole::CutLoop,
                search::RootTaskRole::DiveWorker
            ]
        );
    }

    #[test]
    fn par_root_skips_parallel_rounds_when_initial_lp_already_settled() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().expect("x0");
        let x1 = mb.add_binary().expect("x1");
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::On;
        mip_policy.search.budgets.root_stage_cap = Some(policy::DetBudget::from_ticks(4));
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(4).expect("4"));

        let out = super::run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert_eq!(
            delta
                .phase_sub_ticks
                .get(metrics::Phase::RootHeuristics.index())
                .copied()
                .unwrap_or(0),
            0,
            "settled initial LP must skip parallel DiveWorker heuristic rounds"
        );
        assert_eq!(
            delta
                .phase_sub_ticks
                .get(metrics::Phase::SubMip.index())
                .copied()
                .unwrap_or(0),
            0
        );
    }

    #[test]
    fn single_thread_lp_burst_decouples_from_root_parallel_threshold() {
        assert_eq!(super::ROOT_PARALLEL_THRESHOLD_TICKS, 2_048);
        assert_eq!(super::SINGLE_THREAD_LP_BURST_TICKS, 4_096);
        const { assert!(super::SINGLE_THREAD_LP_BURST_TICKS > super::ROOT_PARALLEL_THRESHOLD_TICKS) };
    }

    #[test]
    fn par_root_stamps_worker_incumbents_with_merged_worker_deltas_and_emits_dual_bound() {
        #[derive(Default)]
        struct Recorder {
            incumbents: Vec<u64>,
            bounds: Vec<u64>,
        }
        impl search::SearchObserver for Recorder {
            fn on_event(&mut self, event: &search::SearchEvent) {
                match event {
                    search::SearchEvent::IncumbentAccepted {
                        cumulative_sub_ticks,
                        ..
                    } => self.incumbents.push(*cumulative_sub_ticks),
                    search::SearchEvent::DualBoundImproved {
                        cumulative_sub_ticks,
                        ..
                    } => self.bounds.push(*cumulative_sub_ticks),
                    _ => {}
                }
            }
        }

        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..12).map(|_| mb.add_binary().expect("x")).collect();
        let lhs: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + i % 5).unwrap_or(2)))
            .collect();
        mb.add_linear_domain(
            lhs,
            domain::Range::AtLeast(15),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + i % 7).unwrap_or(3)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mut mip_policy = policy::MipPolicy::default();
        mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let mut rec = Recorder::default();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

        let out = super::run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut rec,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(
            !rec.bounds.is_empty(),
            "expected DualBoundImproved in par_root"
        );
        if let Some(&stamp) = rec.incumbents.last() {
            assert!(stamp > 0);
            assert_eq!(stamp, global_clock.cumulative_sub_ticks());
        }
    }

    #[test]
    fn single_thread_par_root_records_pivots_and_bounds_steering_heuristics() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..8).map(|_| mb.add_binary().expect("x")).collect();
        let lhs: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(2 + (i % 3)).unwrap_or(2)))
            .collect();
        mb.add_linear_domain(
            lhs,
            domain::Range::AtLeast(7),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("row");
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(3 + (i % 5)).unwrap_or(3)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let mip_policy = policy::MipPolicy::default();
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
        let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);

        let mut cut_pool = pool::CutPool::with_capacity(16);
        let mut fixings = reduced_costs::GlobalFixingTable::new();
        let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut det_clock =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut delta = metrics::MetricsDelta::new();
        let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut heur_delta = scheduler::SchedulerDelta::new();
        let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("1"));

        let out = super::run_par_root(
            super::ParRootRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                execution: &execution,
                carried_incumbent: None,
                exact_held: &[],
                held_levels: milp_core::proof::HeldLevels::AllEarlier,
                cancel: None,
            },
            super::ParRootTargets {
                primary_lp: &mut primary_lp,
                cut_pool: &mut cut_pool,
                fixings: &mut fixings,
                global_clock: &mut global_clock,
                det_clock: &mut det_clock,
                delta: &mut delta,
                heur_scheduler: &mut heur_scheduler,
                heur_delta: &mut heur_delta,
                observer: &mut search::NullObserver,
            },
        )
        .expect("par_root");

        assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
        assert!(delta.lp_solves >= 1);
        assert!(delta.simplex_pivots >= 1);

        // Verify single-thread steering heuristics run bounded passes and charge RootHeuristics.
        let mut h_delta = metrics::MetricsDelta::new();
        let mut h_global = clock::GlobalClock::new(mip_policy.execution.family_weights());
        let mut h_det =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
        let mut h_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
        let mut h_heur_delta = scheduler::SchedulerDelta::new();
        let _ = super::run_single_thread_steering_heuristics(
            super::SteeringRequest {
                ctx: &ctx,
                mip_policy: &mip_policy,
                steering_primals: None,
                pre_lp_seed: None,
                best_incumbent: None,
                exact_held: &[],
                cancel: None,
            },
            (
                &mut h_det,
                &mut h_global,
                &mut h_delta,
                &mut h_scheduler,
                &mut h_heur_delta,
                &mut search::NullObserver,
            ),
        )
        .expect("steering");
        let heur_sub = h_delta
            .phase_sub_ticks
            .get(metrics::Phase::RootHeuristics.index())
            .copied()
            .unwrap_or(0);
        assert!(heur_sub > 0);
    }

    #[test]
    fn par_root_preserves_l_vs_2l_prefix_determinism_with_presolve_warm_start_across_ladder() {
        use milp_core::problem::column;
        use milp_core::space;
        use milp_exact::number;

        #[derive(Default)]
        struct Recorder {
            bounds: Vec<u64>,
        }
        impl search::SearchObserver for Recorder {
            fn on_event(&mut self, event: &search::SearchEvent) {
                if let search::SearchEvent::DualBoundImproved {
                    cumulative_sub_ticks,
                    ..
                } = event
                {
                    self.bounds.push(*cumulative_sub_ticks);
                }
            }
        }

        for n in [8_usize, 16, 32] {
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(n);
            for i in 0..n {
                // Include a binary block and continuous singleton/parallel structure so Root-LP
                // presolve triggers (`stats().reduced()`).
                let v = if i % 4 == 0 {
                    mb.add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("c"),
                    )
                    .expect("c")
                } else {
                    mb.add_binary().expect("x")
                };
                vars.push(v);
            }
            for chunk in vars.chunks(4) {
                if let [c0, c1, c2, c3] = *chunk {
                    // Singleton + parallel pair + linking row per 4-variable block.
                    mb.add_linear_domain(
                        vec![(c0, 2)],
                        domain::Range::AtMost(14),
                        constraint::Origin::Model(constraint::Tag::new(0)),
                    )
                    .expect("s");
                    mb.add_linear_domain(
                        vec![(c0, 1), (c1, 1), (c2, 1)],
                        domain::Range::AtLeast(1),
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .expect("p1");
                    mb.add_linear_domain(
                        vec![(c1, 2), (c2, 2), (c3, 1)],
                        domain::Range::AtLeast(1),
                        constraint::Origin::Model(constraint::Tag::new(2)),
                    )
                    .expect("p2");
                }
            }
            let global_lhs: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
            mb.add_linear_domain(
                global_lhs,
                domain::Range::AtLeast(i64::try_from(n / 3).unwrap_or(2)),
                constraint::Origin::Model(constraint::Tag::new(9)),
            )
            .expect("global");
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(2 + (i % 7)).unwrap_or(2)))
                .collect();
            let obj_sum: i64 = obj.iter().map(|&(_, c)| c).sum();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let obj_val = number::Rational::from(obj_sum);
            let cand = heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64); n],
                objective: obj_val.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            };
            let carried = search::IncumbentRecord::new(
                cand,
                0,
                0,
                vec![obj_val],
                space::lazy::Source::Heuristic,
                search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
            );

            let run_with_limit = |work_limit: Option<policy::DetBudget>,
                                  with_inc: bool,
                                  workers: u16| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = work_limit;
                let lowered =
                    Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
                let mut primary_lp =
                    session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
                let mut cut_pool = pool::CutPool::with_capacity(16);
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let mut global_clock =
                    clock::GlobalClock::new(mip_policy.execution.family_weights());
                let mut det_clock = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut delta = metrics::MetricsDelta::new();
                let mut heur_scheduler =
                    scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
                let mut heur_delta = scheduler::SchedulerDelta::new();
                let mut rec = Recorder::default();
                let execution =
                    exec::Execution::Dedicated(exec::WorkerCount::new(workers).expect("w"));

                let out = super::run_par_root(
                    super::ParRootRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &execution,
                        carried_incumbent: with_inc.then(|| carried.clone()),
                        exact_held: &[],
                        held_levels: milp_core::proof::HeldLevels::AllEarlier,
                        cancel: None,
                    },
                    super::ParRootTargets {
                        primary_lp: &mut primary_lp,
                        cut_pool: &mut cut_pool,
                        fixings: &mut fixings,
                        global_clock: &mut global_clock,
                        det_clock: &mut det_clock,
                        delta: &mut delta,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        observer: &mut rec,
                    },
                )
                .expect("par_root");
                (out, global_clock.cumulative_sub_ticks(), delta, rec)
            };

            // Measure unlimited baseline and test tight L < burst with and without incumbent
            // (so both burst-capped and `burst_cap = None` single-thread paths are exercised).
            for (with_inc, workers) in [(false, 1_u16), (true, 1_u16), (false, 2_u16)] {
                let (out_inf, ticks_inf, delta_inf, rec_inf) =
                    run_with_limit(None, with_inc, workers);
                assert!(matches!(out_inf, super::ParRootOutcome::ContinueToCuts(_)));
                let burst_sub = policy::DetBudget::from_ticks(if workers > 1 {
                    super::ROOT_PARALLEL_THRESHOLD_TICKS
                } else {
                    super::SINGLE_THREAD_LP_BURST_TICKS
                })
                .sub_ticks();
                // Pick L strictly below both `burst_sub` and `ticks_inf * 2`, and verify L >= ticks_inf
                // matches 2*L and Unlimited identically while L_mid < ticks_inf preserves prefix events.
                let l_exact = policy::DetBudget::from_sub_ticks(ticks_inf.max(1));
                assert!(l_exact.sub_ticks() < burst_sub);
                let l_double =
                    policy::DetBudget::from_sub_ticks(ticks_inf.saturating_mul(2).max(2));
                let (_out_l, ticks_l, delta_l, rec_l) =
                    run_with_limit(Some(l_exact), with_inc, workers);
                let (_out_2l, ticks_2l, delta_2l, rec_2l) =
                    run_with_limit(Some(l_double), with_inc, workers);

                assert_eq!(ticks_l, ticks_inf, "n={n} inc={with_inc} w={workers}");
                assert_eq!(ticks_2l, ticks_inf, "n={n} inc={with_inc} w={workers}");
                assert_eq!(delta_l.lp_solves, delta_inf.lp_solves);
                assert_eq!(delta_2l.lp_solves, delta_inf.lp_solves);
                assert_eq!(delta_l.simplex_pivots, delta_inf.simplex_pivots);
                assert_eq!(delta_2l.simplex_pivots, delta_inf.simplex_pivots);
                assert_eq!(rec_l.bounds, rec_inf.bounds);
                assert_eq!(rec_2l.bounds, rec_inf.bounds);

                if ticks_inf > 4 {
                    let l_half = policy::DetBudget::from_sub_ticks((ticks_inf / 2).max(1));
                    let (out_h, ticks_h, delta_h, rec_h) =
                        run_with_limit(Some(l_half), with_inc, workers);
                    let (_out_2h, ticks_2h, _delta_2h, rec_2h) = run_with_limit(
                        Some(policy::DetBudget::from_sub_ticks(
                            l_half.sub_ticks().saturating_mul(2),
                        )),
                        with_inc,
                        workers,
                    );
                    assert!(matches!(out_h, super::ParRootOutcome::Stopped { .. }));
                    assert!(ticks_h <= ticks_2h);
                    assert!(delta_h.lp_solves <= delta_inf.lp_solves);
                    assert!(rec_h.bounds.len() <= rec_2h.bounds.len());
                    assert_eq!(
                        rec_2h.bounds.get(..rec_h.bounds.len()),
                        Some(rec_h.bounds.as_slice())
                    );
                }
            }
        }
    }

    #[test]
    fn par_root_with_carried_incumbent_bounds_warm_start_and_certifies_stopped_dual_bound() {
        use milp_core::problem::column;
        use milp_core::space;
        use milp_exact::number;

        for n in [20_usize, 40, 80] {
            let mut mb = builder::Builder::new();
            let mut vars = Vec::with_capacity(n + 1);
            for i in 0..=n {
                // One fixed variable out of `n + 1` (< 5% reduction, 0 activity tightenings)
                // exercises bounded `presolve_warm_start` skip + `primary_lp.solve` budget stop
                // with `carried_incumbent.is_some()`.
                let v = if i == 0 {
                    mb.add_column(
                        column::Column::bounded(1, 1, column::Integrality::Continuous).expect("c"),
                    )
                    .expect("c")
                } else {
                    mb.add_binary().expect("x")
                };
                vars.push(v);
            }
            for win in vars.get(1..).unwrap_or(&[]).windows(2) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 2), (b, 3)],
                        domain::Range::AtLeast(2),
                        constraint::Origin::Model(constraint::Tag::new(1)),
                    )
                    .expect("r");
                }
            }
            let obj: Vec<_> = vars
                .iter()
                .enumerate()
                .map(|(i, &v)| (v, i64::try_from(2 + (i % 7)).unwrap_or(2)))
                .collect();
            let obj_sum: i64 = obj.iter().map(|&(_, c)| c).sum();
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let obj_val = number::Rational::from(obj_sum);
            let cand = heur::PrimalCandidate {
                values: vec![number::Rational::from(1_i64); n + 1],
                objective: obj_val.clone(),
                source: heur::CandidateSource::Rounding,
                rule: None,
            };
            let carried = search::IncumbentRecord::new(
                cand,
                0,
                0,
                vec![obj_val],
                space::lazy::Source::Heuristic,
                search::Discovery::new(heur::ExecutionStage::PreLp, metrics::Phase::Presolve, 0),
            );

            let run_carried = |work_limit: Option<policy::DetBudget>| {
                let mut mip_policy = policy::MipPolicy::default();
                mip_policy.execution.work_limit = work_limit;
                let lowered =
                    Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
                let mut primary_lp =
                    session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
                let mut cut_pool = pool::CutPool::with_capacity(16);
                let mut fixings = reduced_costs::GlobalFixingTable::new();
                let mut global_clock =
                    clock::GlobalClock::new(mip_policy.execution.family_weights());
                let mut det_clock = clock::DetClock::new(
                    clock::WorkerId::MAIN,
                    mip_policy.execution.family_weights(),
                );
                let mut delta = metrics::MetricsDelta::new();
                let mut heur_scheduler =
                    scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
                let mut heur_delta = scheduler::SchedulerDelta::new();
                let execution = exec::Execution::Dedicated(exec::WorkerCount::new(1).expect("1"));

                let out = super::run_par_root(
                    super::ParRootRequest {
                        ctx: &ctx,
                        mip_policy: &mip_policy,
                        execution: &execution,
                        carried_incumbent: Some(carried.clone()),
                        exact_held: &[],
                        held_levels: milp_core::proof::HeldLevels::AllEarlier,
                        cancel: None,
                    },
                    super::ParRootTargets {
                        primary_lp: &mut primary_lp,
                        cut_pool: &mut cut_pool,
                        fixings: &mut fixings,
                        global_clock: &mut global_clock,
                        det_clock: &mut det_clock,
                        delta: &mut delta,
                        heur_scheduler: &mut heur_scheduler,
                        heur_delta: &mut heur_delta,
                        observer: &mut search::NullObserver,
                    },
                )
                .expect("par_root");
                let total_phase_sub: u64 = delta.phase_sub_ticks.iter().copied().sum();
                assert_eq!(
                    global_clock.cumulative_sub_ticks(),
                    total_phase_sub,
                    "n={n}: global_clock must match metrics phase_sub_ticks"
                );
                (out, global_clock.cumulative_sub_ticks())
            };

            let (full_out, full_ticks) = run_carried(None);
            assert!(matches!(full_out, super::ParRootOutcome::ContinueToCuts(_)));

            // Tight budget stopping inside single-thread carried-incumbent root LP must certify
            // a safe dual bound instead of returning `best_dual_bound: None` and keep delta balanced.
            let tight_sub = (full_ticks.saturating_mul(2) / 3).max(1);
            let (out, _) = run_carried(Some(policy::DetBudget::from_sub_ticks(tight_sub)));

            match out {
                super::ParRootOutcome::Stopped {
                    best_dual_bound, ..
                } => {
                    assert!(
                        best_dual_bound.is_some(),
                        "n={n}: Stopped with carried incumbent must preserve certified dual bound"
                    );
                }
                super::ParRootOutcome::ContinueToCuts(cont) => {
                    assert!(cont.safe_bound.is_some(), "n={n}: expected safe_bound");
                }
                _ => {}
            }
        }
    }

    #[test]
    fn par_root_round_lp_cap_remains_bounded_across_rounds_and_respects_root_stage_cap() {
        let ticks = |t: u64| policy::DetBudget::from_ticks(t).sub_ticks();
        let expected = [512_u64, 1_024, 2_048, 4_096, 4_096, 4_096];
        for (idx, &exp_ticks) in expected.iter().enumerate() {
            let round = u32::try_from(idx).unwrap_or(u32::MAX);
            assert_eq!(
                super::par_root_round_lp_cap_sub_ticks(round, None),
                ticks(exp_ticks)
            );
            assert_eq!(
                super::par_root_round_lp_cap_sub_ticks(
                    round,
                    Some(policy::DetBudget::from_ticks(768))
                ),
                ticks(exp_ticks.min(768))
            );
        }
    }

    #[test]
    fn single_thread_steering_passes_stay_lightweight_and_respect_zero_weights() {
        let ticks = |t: u64| policy::DetBudget::from_ticks(t).sub_ticks();
        let default_roles = policy::RootRolePolicy::default();
        for has_inc in [false, true] {
            let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
                super::single_thread_steering_passes(&default_roles, has_inc);
            assert!(clique_cap > 0 && clique_cap <= ticks(super::STEERING_CLIQUE_CAP_TICKS));
            assert!(jump_cap > 0 && jump_cap <= ticks(super::STEERING_JUMP_CAP_TICKS));
            assert!(cons_cap > 0 && cons_cap <= ticks(super::STEERING_CONSTRUCTIVE_CAP_TICKS));
            assert!(dive_cap > 0 && dive_cap <= ticks(super::STEERING_DIVE_CAP_TICKS));
        }

        let mut boosted = default_roles;
        boosted.jump = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        boosted.constructive = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        boosted.dive_secondary = policy::RootRoleShare::new(1_000, 100_000, 100_000);
        let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
            super::single_thread_steering_passes(&boosted, false);
        assert_eq!(clique_cap, ticks(super::STEERING_CLIQUE_CAP_TICKS));
        assert_eq!(jump_cap, ticks(super::STEERING_JUMP_CAP_TICKS));
        assert_eq!(cons_cap, ticks(super::STEERING_CONSTRUCTIVE_CAP_TICKS));
        assert_eq!(dive_cap, ticks(super::STEERING_DIVE_CAP_TICKS));

        let mut zeroed = default_roles;
        zeroed.jump = policy::RootRoleShare::new(0, 1_000, 1_000);
        zeroed.constructive = policy::RootRoleShare::new(0, 1_000, 1_000);
        zeroed.dive_secondary = policy::RootRoleShare::new(0, 1_000, 1_000);
        let [(clique_cap, _), (jump_cap, _), (cons_cap, _), (dive_cap, _)] =
            super::single_thread_steering_passes(&zeroed, false);
        assert_eq!(clique_cap, 0);
        assert_eq!(jump_cap, 0);
        assert_eq!(cons_cap, 0);
        assert_eq!(dive_cap, 0);

        let mut zero_cap = default_roles;
        zero_cap.jump = policy::RootRoleShare::new(140, 0, 1_000);
        zero_cap.constructive = policy::RootRoleShare::new(120, 0, 0);
        zero_cap.dive_secondary = policy::RootRoleShare::new(60, 1_000, 0);
        let [(z_clique, _), (z_jump, _), (z_cons, _), (z_dive, _)] =
            super::single_thread_steering_passes(&zero_cap, false);
        assert_eq!(z_clique, 0);
        assert_eq!(z_jump, 0);
        assert_eq!(z_cons, 0);
        assert!(z_dive > 0);
        let [(zi_clique, _), (zi_jump, _), (zi_cons, _), (zi_dive, _)] =
            super::single_thread_steering_passes(&zero_cap, true);
        assert_eq!(zi_clique, 0);
        assert!(zi_jump > 0);
        assert_eq!(zi_cons, 0);
        assert_eq!(zi_dive, 0);
        const { assert!(super::STEERING_TOTAL_CAP_TICKS >= super::STEERING_COMP_CAP_TICKS) };
    }

    #[test]
    fn par_root_four_workers_respect_per_worker_stop_frames_without_overrun() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..180).map(|_| mb.add_binary().expect("bin")).collect();
        for r in 0..24_usize {
            let terms: Vec<_> = vars
                .iter()
                .enumerate()
                .filter(|(i, _)| (i + r) % 6 == 0)
                .map(|(_, &v)| (v, 1_i64))
                .collect();
            mb.add_linear_domain(
                terms,
                domain::Range::Equal(8),
                constraint::Origin::Model(constraint::Tag::new(u32::try_from(r).unwrap_or(0))),
            )
            .expect("row");
        }
        let obj: Vec<_> = vars
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i64::try_from(1 + (i % 13)).unwrap_or(1)))
            .collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj,
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = Arc::new(mb.build().expect("prob"));
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
        let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));
        let lowered =
            Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));

        #[derive(Default)]
        struct StopTestObserver {
            bounds: Vec<u64>,
            incumbents: Vec<u64>,
        }
        impl search::SearchObserver for StopTestObserver {
            fn on_event(&mut self, event: &search::SearchEvent) {
                match event {
                    search::SearchEvent::DualBoundImproved {
                        cumulative_sub_ticks,
                        ..
                    } => self.bounds.push(*cumulative_sub_ticks),
                    search::SearchEvent::IncumbentAccepted {
                        cumulative_sub_ticks,
                        ..
                    } => self.incumbents.push(*cumulative_sub_ticks),
                    _ => {}
                }
            }
        }

        let limit_l = policy::DetBudget::from_ticks(12);
        let limit_2l = policy::DetBudget::from_ticks(24);
        let run_case = |work_limit: Option<policy::DetBudget>| {
            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.search.par_root.enabled = policy::Switch::On;
            mip_policy.search.par_root.initial_lp_before_spawn = policy::Switch::Off;
            mip_policy.execution.workers = policy::WorkerCount::const_clamped(4);
            mip_policy.execution.work_limit = work_limit;

            let mut primary_lp =
                session::LpSession::from_lowered(Arc::clone(&lowered), mip_policy.lp_bridge);
            let mut cut_pool = pool::CutPool::with_capacity(16);
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut det_clock =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let mut delta = metrics::MetricsDelta::new();
            let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = scheduler::SchedulerDelta::new();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(4).expect("4"));
            let mut rec = StopTestObserver::default();

            let out = super::run_par_root(
                super::ParRootRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    cancel: None,
                },
                super::ParRootTargets {
                    primary_lp: &mut primary_lp,
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    det_clock: &mut det_clock,
                    delta: &mut delta,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut rec,
                },
            )
            .expect("par_root");
            let rem = det_clock.take_delta();
            if rem.sub_ticks() > 0 {
                global_clock.merge_deltas([rem]);
            }
            (out, global_clock.cumulative_sub_ticks(), rec)
        };

        let (out_l, work_l, rec_l) = run_case(Some(limit_l));
        let (_out_2l, _work_2l, rec_2l) = run_case(Some(limit_2l));
        let (_out_u, _work_u, rec_u) = run_case(None);

        assert!(
            matches!(
                out_l,
                super::ParRootOutcome::Stopped {
                    reason: clock::StopReason::WorkLimit,
                    ..
                }
            ),
            "4-worker tight limit must stop with WorkLimit"
        );
        // Per-worker stop frame must bound total merged 4-worker spend tightly around `limit_l`
        // (allow at most 1 tick per worker for atomic op overshoot, never 4 * limit_l).
        let max_allowed = limit_l
            .sub_ticks()
            .saturating_add(clock::DetClock::work_units_to_sub_ticks(4_096));
        assert!(
            work_l <= max_allowed,
            "4-worker par_root overran budget: spent {work_l} > {max_allowed}"
        );
        assert!(
            rec_2l.bounds.starts_with(&rec_l.bounds)
                && rec_2l.incumbents.starts_with(&rec_l.incumbents),
            "L events must be an exact prefix of 2*L events"
        );
        assert!(
            rec_u.bounds.starts_with(&rec_2l.bounds)
                && rec_u.incumbents.starts_with(&rec_2l.incumbents),
            "2*L events must be an exact prefix of unlimited events"
        );
    }

    #[test]
    fn pass2_presolve_resume_reserves_tail_certifies_budget_stop_and_never_touches_expired_clock() {
        use milp_core::problem::column;

        for blocks in [6_usize, 10, 14] {
            let mut mb = builder::Builder::new();
            let mut obj = Vec::new();
            let mut coupling = Vec::new();
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"),
                    )
                    .expect("x");
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"),
                    )
                    .expect("y");
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p1"),
                    )
                    .expect("p1");
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p2"),
                    )
                    .expect("p2");
                let free_s = mb
                    .add_column(
                        column::Column::bounded(-50, 50, column::Integrality::Continuous)
                            .expect("f"),
                    )
                    .expect("f");

                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(14),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
                mb.add_linear_domain(
                    vec![(free_s, 1), (x, 1)],
                    domain::Range::Equal(8),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("r1");
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .expect("r2");
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(7),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .expect("r3");
                let w = i64::try_from(b_idx + 1).unwrap_or(1);
                obj.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
                coupling.push((x, 1));
                coupling.push((y, 1));
                xs.push(x);
                ys.push(y);
            }
            for win in xs.windows(2).chain(ys.windows(2)) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 1)],
                        domain::Range::AtLeast(5),
                        constraint::Origin::Model(constraint::Tag::new(4)),
                    )
                    .expect("w");
                }
            }
            mb.add_linear_domain(
                coupling,
                domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap_or(1)),
                constraint::Origin::Model(constraint::Tag::new(5)),
            )
            .expect("c");
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = mb.build().expect("prob");
            let mip_pol = policy::MipPolicy::default();
            let full_req = root_cuts::root_lp_request(&mip_pol, prob.constraints().len(), None);

            let mut fw_lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
            let mut fw_clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
            let fw_out = fw_lp
                .presolve_warm_start(full_req, 0, None, &mut fw_clk)
                .expect("warm");
            let red_ticks = fw_clk
                .spent_sub_ticks()
                .saturating_sub(fw_out.presolve_sub_ticks);

            let mut found_pending = false;
            for num in [1_u64, 2, 3] {
                let tight_sub = fw_out
                    .presolve_sub_ticks
                    .saturating_add((red_ticks.saturating_mul(num) / 4).max(1));
                let tight_req = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(tight_sub),
                    ..full_req
                };

                // (a) Ample remaining Pass-2 budget completes reduced LP and polishes full LP.
                let mut lp_ok =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_ok =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_ok
                    .presolve_warm_start(tight_req, 0, None, &mut clk_ok)
                    .expect("warm");
                if !lp_ok.has_pending_presolve_warm() {
                    continue;
                }
                found_pending = true;
                let t_pass2_ok = clk_ok.spent_sub_ticks();
                let mut delta_ok = metrics::MetricsDelta::new();
                let pass2_ok = super::solve_pass2_with_optional_presolve_resume(
                    &mut lp_ok,
                    full_req,
                    None,
                    None,
                    &mut clk_ok,
                    &mut delta_ok,
                )
                .expect("pass2 ok");
                assert_eq!(pass2_ok.mode, super::Pass2ResumeOutcome::ResumedActive);
                let session::LpOutcome::Optimal {
                    safe_bound: Some(opt_sb),
                    ..
                } = pass2_ok.outcome
                else {
                    panic!("expected optimal Pass-2 outcome");
                };
                assert!(!lp_ok.has_pending_presolve_warm());
                let pass2_ok_spent = clk_ok.spent_sub_ticks().saturating_sub(t_pass2_ok);

                // (b) Zero `DetClock` drift when `red_sess` already finishes within `3/4 * req2.work`.
                let mut lp_3q =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_3q =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_3q
                    .presolve_warm_start(tight_req, 0, None, &mut clk_3q)
                    .expect("warm");
                assert!(lp_3q.has_pending_presolve_warm());
                let req_3q = session::LpRequest {
                    work: policy::DetBudget::from_sub_ticks(
                        pass2_ok_spent.saturating_mul(2).max(1),
                    ),
                    ..full_req
                };
                let mut delta_3q = metrics::MetricsDelta::new();
                let pass2_3q = super::solve_pass2_with_optional_presolve_resume(
                    &mut lp_3q,
                    req_3q,
                    None,
                    None,
                    &mut clk_3q,
                    &mut delta_3q,
                )
                .expect("pass2 3q");
                assert_eq!(pass2_3q.mode, pass2_ok.mode);
                assert_eq!(pass2_3q.outcome, pass2_ok.outcome);
                assert_eq!(clk_3q.spent_sub_ticks(), clk_ok.spent_sub_ticks());
                assert_eq!(delta_3q.simplex_pivots, delta_ok.simplex_pivots);
                assert_eq!(delta_3q.lp_solves, delta_ok.lp_solves);

                // (c) Tiny `rem_after = 1` expires `active_clk` inside resume; Pass 2 must return
                // `ResumedExpired` without calling `primary_lp.solve` (`lp_solves == 0`).
                let mut lp_exp =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_exp =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_exp
                    .presolve_warm_start(tight_req, 0, None, &mut clk_exp)
                    .expect("warm");
                assert!(lp_exp.has_pending_presolve_warm());
                let req_tiny =
                    root_cuts::root_lp_request(&mip_pol, prob.constraints().len(), Some(1));
                let mut delta_exp = metrics::MetricsDelta::new();
                let pass2_exp = super::solve_pass2_with_optional_presolve_resume(
                    &mut lp_exp,
                    req_tiny,
                    Some(1),
                    None,
                    &mut clk_exp,
                    &mut delta_exp,
                )
                .expect("pass2 exp");
                assert_eq!(pass2_exp.mode, super::Pass2ResumeOutcome::ResumedExpired);
                assert_eq!(delta_exp.lp_solves, 0);
                assert!(matches!(
                    pass2_exp.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                assert!(!lp_exp.has_pending_presolve_warm());

                // (d) Pass-2 `Cause::Budget` (pivot- and work-limited) skips redundant unpresolved
                // polish (`lp_solves == 0`) while certifying the lifted exact bound before dropping
                // `Pending`.
                let mut lp_piv =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_piv =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_piv
                    .presolve_warm_start(tight_req, 0, None, &mut clk_piv)
                    .expect("warm");
                assert!(lp_piv.has_pending_presolve_warm());
                let req_piv1 = session::LpRequest {
                    pivots: policy::PositiveCount::const_new(1),
                    ..full_req
                };
                let mut delta_piv = metrics::MetricsDelta::new();
                let pass2_piv = super::solve_pass2_with_optional_presolve_resume(
                    &mut lp_piv,
                    req_piv1,
                    None,
                    None,
                    &mut clk_piv,
                    &mut delta_piv,
                )
                .expect("pass2 piv1");
                assert_eq!(delta_piv.lp_solves, 0);
                assert_eq!(delta_piv.simplex_pivots, 1);
                assert!(!lp_piv.has_pending_presolve_warm());
                assert!(pass2_piv.steering_primals.is_some());
                assert!(matches!(
                    pass2_piv.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                let super::Pass2ResumeOutcome::ResumedBudget(Some(lifted_piv)) = pass2_piv.mode
                else {
                    panic!(
                        "expected ResumedBudget(Some(..)) on pivot-limited resume, got {:?}",
                        pass2_piv.mode
                    );
                };
                assert!(matches!(
                    lifted_piv.compare(&opt_sb.value()),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ));

                // Work-budget `Cause::Budget` within a stop frame reserves tail budget for lifted
                // exact certification without triggering cold-factorized full-LP polish.
                let mut lp_work =
                    session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
                let mut clk_work =
                    clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
                let _ = lp_work
                    .presolve_warm_start(tight_req, 0, None, &mut clk_work)
                    .expect("warm");
                assert!(lp_work.has_pending_presolve_warm());
                let work_cap = (pass2_ok_spent / 2).max(16);
                let req_work =
                    root_cuts::root_lp_request(&mip_pol, prob.constraints().len(), Some(work_cap));
                let mut delta_work = metrics::MetricsDelta::new();
                let pass2_work = super::solve_pass2_with_optional_presolve_resume(
                    &mut lp_work,
                    req_work,
                    Some(work_cap),
                    None,
                    &mut clk_work,
                    &mut delta_work,
                )
                .expect("pass2 work");
                assert_eq!(delta_work.lp_solves, 0);
                assert!(!lp_work.has_pending_presolve_warm());
                assert!(matches!(
                    pass2_work.outcome,
                    session::LpOutcome::Unsolved {
                        cause: milp_simplex::solve::Cause::Budget,
                        bound: None,
                    }
                ));
                if let super::Pass2ResumeOutcome::ResumedBudget(Some(lifted_work)) = pass2_work.mode
                {
                    assert!(matches!(
                        lifted_work.compare(&opt_sb.value()),
                        Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                    ));
                } else {
                    assert!(matches!(
                        pass2_work.mode,
                        super::Pass2ResumeOutcome::ResumedBudget(None)
                            | super::Pass2ResumeOutcome::ResumedExpired
                    ));
                }
                break;
            }
            assert!(found_pending, "blocks={blocks} never hit pending warm");
        }
    }

    #[test]
    fn par_root_budget_paused_without_single_thread_steering_applies_partial_basis_before_pass1() {
        use milp_core::problem::column;

        for blocks in [6_usize, 10] {
            let mut mb = builder::Builder::new();
            let mut obj = Vec::new();
            let mut coupling = Vec::new();
            let mut xs = Vec::new();
            let mut ys = Vec::new();

            for b_idx in 0..blocks {
                let x = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"),
                    )
                    .expect("x");
                let y = mb
                    .add_column(
                        column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"),
                    )
                    .expect("y");
                let p1 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p1"),
                    )
                    .expect("p1");
                let p2 = mb
                    .add_column(
                        column::Column::bounded(0, 4, column::Integrality::Continuous).expect("p2"),
                    )
                    .expect("p2");
                let free_s = mb
                    .add_column(
                        column::Column::bounded(-50, 50, column::Integrality::Continuous)
                            .expect("free"),
                    )
                    .expect("free");

                mb.add_linear_domain(
                    vec![(x, 2)],
                    domain::Range::AtMost(14),
                    constraint::Origin::Model(constraint::Tag::new(0)),
                )
                .expect("r0");
                mb.add_linear_domain(
                    vec![(free_s, 1), (x, 1)],
                    domain::Range::Equal(8),
                    constraint::Origin::Model(constraint::Tag::new(1)),
                )
                .expect("r1");
                mb.add_linear_domain(
                    vec![(x, 1), (p1, 1), (p2, 1)],
                    domain::Range::AtLeast(5),
                    constraint::Origin::Model(constraint::Tag::new(2)),
                )
                .expect("r2");
                mb.add_linear_domain(
                    vec![(y, 1), (p1, 2), (p2, 2)],
                    domain::Range::AtLeast(7),
                    constraint::Origin::Model(constraint::Tag::new(3)),
                )
                .expect("r3");
                let w = i64::try_from(b_idx + 1).unwrap_or(1);
                obj.extend([(x, 3 + w), (y, 5), (p1, 2), (p2, 2), (free_s, 1)]);
                coupling.push((x, 1));
                coupling.push((y, 1));
                xs.push(x);
                ys.push(y);
            }
            for win in xs.windows(2).chain(ys.windows(2)) {
                if let [a, b] = *win {
                    mb.add_linear_domain(
                        vec![(a, 1), (b, 1)],
                        domain::Range::AtLeast(5),
                        constraint::Origin::Model(constraint::Tag::new(4)),
                    )
                    .expect("w");
                }
            }
            mb.add_linear_domain(
                coupling,
                domain::Range::AtLeast(i64::try_from(blocks * 4).unwrap_or(1)),
                constraint::Origin::Model(constraint::Tag::new(5)),
            )
            .expect("c");
            mb.add_level(
                objective::Sense::Minimize,
                obj,
                0_i64,
                objective::HoldRule::exact(),
            )
            .expect("obj");
            let prob = Arc::new(mb.build().expect("prob"));
            let bundle = state::ProblemBundle::unreduced(Arc::clone(&prob)).expect("bundle");
            let ctx = Arc::new(state::LevelContext::new(bundle, 0, None));

            let mut mip_policy = policy::MipPolicy::default();
            mip_policy.lp_bridge.pivot_floor = policy::PositiveCount::const_new(2);
            mip_policy.lp_bridge.max_node_pivots = policy::PositiveCount::const_new(2);
            mip_policy.search.par_root.max_rounds = policy::PositiveCount::const_new(1);

            let lowered =
                Arc::new(direct::lower_kernel_model(&ctx.problems.kernel_model).expect("low"));
            let mut primary_lp = session::LpSession::from_lowered(lowered, mip_policy.lp_bridge);
            let mut cut_pool = pool::CutPool::with_capacity(16);
            let mut fixings = reduced_costs::GlobalFixingTable::new();
            let mut global_clock = clock::GlobalClock::new(mip_policy.execution.family_weights());
            let mut det_clock =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_policy.execution.family_weights());
            let mut delta = metrics::MetricsDelta::new();
            let mut heur_scheduler = scheduler::HeurScheduler::from_heur_policy(&mip_policy.heur);
            let mut heur_delta = scheduler::SchedulerDelta::new();
            let execution = exec::Execution::Dedicated(exec::WorkerCount::new(2).expect("2"));

            let out = super::run_par_root(
                super::ParRootRequest {
                    ctx: &ctx,
                    mip_policy: &mip_policy,
                    execution: &execution,
                    carried_incumbent: None,
                    exact_held: &[],
                    held_levels: milp_core::proof::HeldLevels::AllEarlier,
                    cancel: None,
                },
                super::ParRootTargets {
                    primary_lp: &mut primary_lp,
                    cut_pool: &mut cut_pool,
                    fixings: &mut fixings,
                    global_clock: &mut global_clock,
                    det_clock: &mut det_clock,
                    delta: &mut delta,
                    heur_scheduler: &mut heur_scheduler,
                    heur_delta: &mut heur_delta,
                    observer: &mut search::NullObserver,
                },
            )
            .expect("par_root");
            assert!(matches!(out, super::ParRootOutcome::ContinueToCuts(_)));
            assert!(!primary_lp.has_pending_presolve_warm());
            assert!(
                primary_lp.snapshot().carried_weights().is_some(),
                "blocks={blocks}: Pass-1 polish after BudgetPaused must preserve DSE weights"
            );
            assert!(
                delta.lp_solves >= 1,
                "blocks={blocks}: expected Pass-1 polish LP solve"
            );
            // Total pivots (2 reduced + up to 2 polish) must match the bounded Pass-1 execution.
            assert!(
                delta.simplex_pivots >= 3,
                "blocks={blocks}: expected reduced + Pass-1 polish pivots, got {}",
                delta.simplex_pivots
            );
        }
    }
}
