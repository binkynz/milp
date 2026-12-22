//! Sequential opening root LP gate (presolve warm-start, burst pause, single-thread steering
//! heuristics, and pass-2 LP resume) executed before parallel root rounds.

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::steering;
use crate::{self as search, root_cuts};

pub(super) enum OpeningOutcome {
    Done(super::ParRootOutcome),
    Continue(Box<super::ParRootState>),
}

pub(super) fn run_opening_lp(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
    acc: super::ParRootState,
    effective_workers: usize,
) -> Result<OpeningOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let exact_held = req_in.exact_held;
    let held_levels = req_in.held_levels;
    let cancel = req_in.cancel;
    let primary_lp = &mut *targets.primary_lp;
    let global_clock = &mut *targets.global_clock;
    let det_clock = &mut *targets.det_clock;
    let delta = &mut *targets.delta;
    let heur_scheduler = &mut *targets.heur_scheduler;
    let heur_delta = &mut *targets.heur_delta;
    let observer = &mut *targets.observer;

    let par_pol = &mip_policy.search.par_root;
    let prob = &ctx.problems.problem;
    let super::ParRootState {
        mut best_incumbent,
        mut best_safe_bound,
        mut best_basis,
        mut settled_primals,
        mut steering_primals,
        mut last_lp_outcome,
        mut best_reduced_costs,
        mut candidate_ray,
    } = acc;

    // Sequential opening root LP pass before spawning helper workers when enabled or single-worker.
    if par_pol.initial_lp_before_spawn.is_on() || par_pol.enabled.is_off() || effective_workers == 1
    {
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, global_clock, cancel)
        {
            return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            }));
        }

        let t0 = det_clock.spent_sub_ticks();
        let global_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
        let burst_cap =
            if (par_pol.enabled.is_on() && effective_workers > 1) || best_incumbent.is_none() {
                let burst_ticks = if par_pol.enabled.is_on() && effective_workers > 1 {
                    steering::ROOT_PARALLEL_THRESHOLD_TICKS
                } else {
                    steering::SINGLE_THREAD_LP_BURST_TICKS
                };
                Some(policy::DetBudget::from_ticks(burst_ticks).sub_ticks())
            } else {
                None
            };
        let warm_cap = Some(burst_cap.unwrap_or_else(|| {
            policy::DetBudget::from_ticks(steering::SINGLE_THREAD_LP_BURST_TICKS).sub_ticks()
        }));
        let warm_req =
            root_cuts::purge::root_lp_request(mip_policy, prob.constraints().len(), warm_cap);
        let warm_out = if let Some(rem) = global_rem {
            let mut stop_guard = det_clock.push_stop_frame_sub_ticks(rem.max(1));
            primary_lp.presolve_warm_start(
                warm_req,
                ctx.objective.active_slot,
                cancel,
                stop_guard.clock_mut(),
            )?
        } else {
            primary_lp.presolve_warm_start(
                warm_req,
                ctx.objective.active_slot,
                cancel,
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
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                }));
            }
        }
        let single_thread_steering =
            (par_pol.enabled.is_off() || effective_workers <= 1) && best_incumbent.is_none();
        if primary_lp.has_pending_presolve_warm() && single_thread_steering {
            let rem_after_warm = global_rem.map(|g| g.saturating_sub(warm_spent).max(1));
            let t_cert = det_clock.spent_sub_ticks();
            let sb = if clock::CancelToken::any_cancelled(cancel) {
                None
            } else {
                search::with_optional_stop_frame(det_clock, rem_after_warm, |active_clk| {
                    primary_lp.certify_pending_presolve_bound(cancel, active_clk)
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
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                }));
            }
            steering_primals = primary_lp.primal_iterate();
            last_lp_outcome = Some(session::LpOutcome::Unsolved {
                cause: milp_simplex::solve::Cause::Budget,
                bound: None,
            });
        } else {
            if warm_out.status == session::PresolveWarmStatus::BudgetPaused {
                // Non-fatal warm-start hint; polish solve still proceeds if unapplied.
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
                root_cuts::purge::root_lp_request(mip_policy, prob.constraints().len(), polish_cap);
            let t_polish = det_clock.spent_sub_ticks();
            let out = if let Some(rem) = global_rem.map(|g| g.saturating_sub(warm_spent).max(1)) {
                let mut stop_guard = det_clock.push_stop_frame_sub_ticks(rem);
                primary_lp.solve(polish_req, cancel, stop_guard.clock_mut())?
            } else {
                primary_lp.solve(polish_req, cancel, det_clock)?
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
                    return Ok(OpeningOutcome::Done(super::ParRootOutcome::Infeasible));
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
                        && let Some(ray) = steering::detect_ray_budgeted(
                            ctx,
                            held_levels,
                            primary_lp.lowered(),
                            mip_policy,
                            cancel,
                            (global_clock, det_clock, delta),
                        )?
                    {
                        if best_incumbent.is_some() {
                            if let Some(rc) = primary_lp.take_reduced_costs() {
                                best_reduced_costs = Some(rc);
                            }
                            return Ok(OpeningOutcome::Done(super::ParRootOutcome::Unbounded {
                                ray: Some(ray.clone()),
                                incumbent: best_incumbent.clone(),
                                continuation: Box::new(super::ParRootContinuation {
                                    primals: Some(primal.clone()),
                                    steering_primals: Some(primal.clone()),
                                    basis: best_basis,
                                    safe_bound: best_safe_bound,
                                    reduced_costs: best_reduced_costs,
                                    incumbent: best_incumbent,
                                    candidate_ray: Some(ray),
                                }),
                            }));
                        }
                        candidate_ray = Some(ray);
                    }
                    if let Some(rc) = primary_lp.take_reduced_costs() {
                        best_reduced_costs = Some(rc);
                    }
                    settled_primals = Some(primal.clone());
                    steering_primals = Some(primal.clone());
                    if par_pol.enabled.is_off() || effective_workers == 1 {
                        return Ok(OpeningOutcome::Done(super::ParRootOutcome::ContinueToCuts(
                            Box::new(super::ParRootContinuation {
                                primals: settled_primals,
                                steering_primals,
                                basis: best_basis,
                                safe_bound: best_safe_bound,
                                reduced_costs: best_reduced_costs,
                                incumbent: best_incumbent,
                                candidate_ray,
                            }),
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
                        let sb = certify_stopped_bound_with_budget(
                            primary_lp, cert_rem, cancel, det_clock,
                        )?;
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
                        return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                            reason: clock::StopReason::Cancelled,
                            best_dual_bound: best_safe_bound,
                            incumbent: best_incumbent,
                            candidate_ray,
                        }));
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
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                }));
            }
            if steering::can_short_circuit_to_cuts(
                prob,
                best_safe_bound.as_ref(),
                best_incumbent.as_ref(),
            ) {
                primary_lp.discard_pending_presolve_warm();
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::ContinueToCuts(
                    Box::new(super::ParRootContinuation {
                        primals: settled_primals,
                        steering_primals,
                        basis: best_basis,
                        safe_bound: best_safe_bound,
                        reduced_costs: best_reduced_costs,
                        incumbent: best_incumbent,
                        candidate_ray,
                    }),
                )));
            }
            best_incumbent = steering::run_single_thread_steering_heuristics(
                steering::SteeringRequest {
                    ctx,
                    mip_policy,
                    steering_primals: steering_primals.as_deref(),
                    pre_lp_seed,
                    best_incumbent,
                    exact_held,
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
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                }));
            }
            if steering::can_short_circuit_to_cuts(
                prob,
                best_safe_bound.as_ref(),
                best_incumbent.as_ref(),
            ) {
                primary_lp.discard_pending_presolve_warm();
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::ContinueToCuts(
                    Box::new(super::ParRootContinuation {
                        primals: settled_primals,
                        steering_primals,
                        basis: best_basis,
                        safe_bound: best_safe_bound,
                        reduced_costs: best_reduced_costs,
                        incumbent: best_incumbent,
                        candidate_ray,
                    }),
                )));
            }
            let t1 = det_clock.spent_sub_ticks();
            let rem_after = search::remaining_work_sub_ticks(mip_policy, global_clock);
            let req2 =
                root_cuts::purge::root_lp_request(mip_policy, prob.constraints().len(), None);
            let pass2 = steering::solve_pass2_with_optional_presolve_resume(
                primary_lp, req2, rem_after, cancel, det_clock, delta,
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
                    return Ok(OpeningOutcome::Done(super::ParRootOutcome::Infeasible));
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
                        && let Some(ray) = steering::detect_ray_budgeted(
                            ctx,
                            held_levels,
                            primary_lp.lowered(),
                            mip_policy,
                            cancel,
                            (global_clock, det_clock, delta),
                        )?
                    {
                        if best_incumbent.is_some() {
                            if let Some(rc) = primary_lp.take_reduced_costs() {
                                best_reduced_costs = Some(rc);
                            }
                            return Ok(OpeningOutcome::Done(super::ParRootOutcome::Unbounded {
                                ray: Some(ray.clone()),
                                incumbent: best_incumbent.clone(),
                                continuation: Box::new(super::ParRootContinuation {
                                    primals: Some(primal.clone()),
                                    steering_primals: Some(primal.clone()),
                                    basis: best_basis,
                                    safe_bound: best_safe_bound,
                                    reduced_costs: best_reduced_costs,
                                    incumbent: best_incumbent,
                                    candidate_ray: Some(ray),
                                }),
                            }));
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
                        steering::Pass2ResumeOutcome::Standard => true,
                        steering::Pass2ResumeOutcome::ResumedActive => {
                            search::remaining_work_sub_ticks(mip_policy, global_clock) != Some(0)
                        }
                        steering::Pass2ResumeOutcome::ResumedBudget(_)
                        | steering::Pass2ResumeOutcome::ResumedExpired => false,
                    };
                    let effective_bound = if let Some(sb) = bound {
                        Some(sb.value())
                    } else if let steering::Pass2ResumeOutcome::ResumedBudget(lifted) = pass2_mode {
                        lifted
                    } else if allow_post_cert
                        && cause != milp_simplex::solve::Cause::Cancelled
                        && best_safe_bound.is_none()
                    {
                        let cert_rem = search::remaining_work_sub_ticks(mip_policy, global_clock);
                        let sb = certify_stopped_bound_with_budget(
                            primary_lp, cert_rem, cancel, det_clock,
                        )?;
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
                        return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                            reason: clock::StopReason::Cancelled,
                            best_dual_bound: best_safe_bound,
                            incumbent: best_incumbent,
                            candidate_ray,
                        }));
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
                return Ok(OpeningOutcome::Done(super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                }));
            }
        }
    }

    Ok(OpeningOutcome::Continue(Box::new(super::ParRootState {
        best_incumbent,
        best_safe_bound,
        best_basis,
        settled_primals,
        steering_primals,
        last_lp_outcome,
        best_reduced_costs,
        candidate_ray,
    })))
}

fn certify_stopped_bound_with_budget(
    primary_lp: &mut session::LpSession,
    cert_rem: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    det_clock: &mut clock::DetClock,
) -> Result<Option<milp_simplex::bound::Safe>, session::SessionError> {
    if cert_rem == Some(0) {
        let mut frame = det_clock.push_stop_frame_sub_ticks(0);
        let res = primary_lp.certify_stopped_bound(cancel, frame.clock_mut());
        let _ = frame.finish();
        res
    } else {
        search::with_optional_stop_frame(det_clock, cert_rem, |active_clk| {
            primary_lp.certify_stopped_bound(cancel, active_clk)
        })
    }
}

#[cfg(test)]
mod tests {
    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_model::kernel::metrics;
    use milp_model::lp_bridge::session;
    use milp_model::policy;

    use super::steering;
    use crate::root_cuts;

    #[test]
    fn opening_pass2_request_with_none_rem_is_prefix_deterministic_across_stop_limits() {
        let mut mb = builder::Builder::new();
        let mut obj = Vec::new();
        let mut coupling = Vec::new();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let blocks = 8_usize;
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
        let prob = mb.build().expect("prob");
        let mip_pol = policy::MipPolicy::default();
        assert!(mip_pol.search.budgets.root_stage_cap.is_none());
        let req2 = root_cuts::purge::root_lp_request(&mip_pol, prob.constraints().len(), None);
        assert!(req2.work.sub_ticks() >= u64::MAX / 4);

        let mut fw_lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
        let mut fw_clk =
            clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
        let fw_out = fw_lp
            .presolve_warm_start(req2, 0, None, &mut fw_clk)
            .expect("warm");
        let red_ticks = fw_clk
            .spent_sub_ticks()
            .saturating_sub(fw_out.presolve_sub_ticks);
        let tight_sub = fw_out
            .presolve_sub_ticks
            .saturating_add((red_ticks / 2).max(1));
        let tight_req = session::LpRequest {
            work: policy::DetBudget::from_sub_ticks(tight_sub),
            ..req2
        };

        let run_pass2 = |rem_after: Option<u64>| {
            let mut lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
            let _ = lp
                .presolve_warm_start(tight_req, 0, None, &mut clk)
                .expect("warm");
            let t0 = clk.spent_sub_ticks();
            let mut delta = metrics::MetricsDelta::new();
            let pass2 = steering::solve_pass2_with_optional_presolve_resume(
                &mut lp, req2, rem_after, None, &mut clk, &mut delta,
            )
            .expect("pass2");
            let spent = clk.spent_sub_ticks().saturating_sub(t0);
            (pass2, delta, spent, lp.has_pending_presolve_warm())
        };

        let (p_unlim, d_unlim, s_unlim, pend_unlim) = run_pass2(None);
        assert!(!pend_unlim);
        let l2 = s_unlim.saturating_mul(2).max(1);
        let (p_l2, d_l2, s_l2, pend_l2) = run_pass2(Some(l2));
        assert!(!pend_l2);
        assert_eq!(p_l2.mode, p_unlim.mode);
        assert_eq!(p_l2.outcome, p_unlim.outcome);
        assert_eq!(d_l2.lp_solves, d_unlim.lp_solves);
        assert_eq!(d_l2.simplex_pivots, d_unlim.simplex_pivots);
        assert_eq!(s_l2, s_unlim);

        let (p_l1, d_l1, _s_l1, pend_l1) = run_pass2(Some(1));
        assert!(!pend_l1);
        assert!(matches!(
            p_l1.outcome,
            session::LpOutcome::Unsolved {
                cause: milp_simplex::solve::Cause::Budget,
                bound: None,
            }
        ));
        assert_eq!(d_l1.lp_solves, 0);
    }

    #[test]
    fn certify_stopped_bound_with_zero_remaining_uses_expired_stop_frame() {
        let mut mb = builder::Builder::new();
        let x = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("x"))
            .expect("x");
        let y = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).expect("y"))
            .expect("y");
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(3),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .expect("r0");
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 2), (y, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .expect("obj");
        let prob = mb.build().expect("prob");
        let mip_pol = policy::MipPolicy::default();

        let make_stopped_lp = || {
            let mut lp = session::LpSession::from_problem(&prob, mip_pol.lp_bridge).expect("lp");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, mip_pol.execution.family_weights());
            let req = session::LpRequest::from_policy(&mip_pol.lp_bridge).with_budget(
                policy::PositiveCount::const_new(1),
                policy::DetBudget::from_ticks(8),
            );
            let _ = lp.solve(req, None, &mut clk).expect("solve");
            (lp, clk)
        };

        let (mut lp_helper, mut clk_helper) = make_stopped_lp();
        let (mut lp_direct, mut clk_direct) = make_stopped_lp();
        let before_helper = clk_helper.spent_sub_ticks();
        let before_direct = clk_direct.spent_sub_ticks();

        let got = super::certify_stopped_bound_with_budget(
            &mut lp_helper,
            Some(0),
            None,
            &mut clk_helper,
        )
        .expect("helper");
        let mut frame = clk_direct.push_stop_frame_sub_ticks(0);
        let want = lp_direct
            .certify_stopped_bound(None, frame.clock_mut())
            .expect("direct");
        let _ = frame.finish();

        assert_eq!(got, want);
        assert_eq!(
            clk_helper.spent_sub_ticks().saturating_sub(before_helper),
            clk_direct.spent_sub_ticks().saturating_sub(before_direct)
        );
    }
}
