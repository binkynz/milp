//! Pass-1 sequential opening LP warm-start, optional steering bound certification, and polish
//! solve before pass-2 steering heuristics or parallel root rounds.

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};
use milp_model::policy;

use super::super::steering;
use super::{lp_presolve, pauses};
use crate::{self as search, root_cuts};

pub(super) enum Pass1Outcome {
    Done(super::OpeningOutcome),
    Continue(Box<super::super::ParRootState>),
}

pub(super) fn run_opening_pass1(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    acc: super::super::ParRootState,
    effective_workers: usize,
) -> Result<Pass1Outcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let held_levels = req_in.held_levels;
    let cancel = req_in.cancel;
    let par_pol = &mip_policy.search.par_root;
    let prob = &ctx.problems.problem;
    let super::super::ParRootState {
        best_incumbent,
        mut best_safe_bound,
        mut best_basis,
        mut settled_primals,
        mut steering_primals,
        last_lp_outcome: _,
        mut best_reduced_costs,
        mut candidate_ray,
    } = acc;

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, cancel)
    {
        return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
            super::super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            },
        )));
    }

    let t0 = targets.det_clock.spent_sub_ticks();
    let burst_start = targets.global_clock.cumulative_sub_ticks();
    let global_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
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
    let warm_out = search::with_optional_stop_frame(targets.det_clock, global_rem, |active_clk| {
        if lp_presolve::is_spent(ctx, active_clk) {
            return Ok(session::PresolveWarmOutcome::default());
        }
        targets.primary_lp.presolve_warm_start(
            warm_req,
            ctx.objective.active_slot,
            cancel,
            active_clk,
        )
    })?;
    targets.delta.simplex_pivots = targets
        .delta
        .simplex_pivots
        .saturating_add(warm_out.red_pivots);
    let warm_spent = targets.det_clock.spent_sub_ticks().saturating_sub(t0);
    let red_lp_spent = warm_spent.saturating_sub(warm_out.presolve_sub_ticks);
    if global_rem.is_some_and(|rem| warm_spent >= rem) {
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::RootLp, red_lp_spent);
        targets.delta.node_lp_sub_ticks =
            targets.delta.node_lp_sub_ticks.saturating_add(red_lp_spent);
        targets.global_clock.absorb(targets.det_clock);
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            if reason != clock::StopReason::Cancelled
                && let Some(sb_val) = targets.primary_lp.held_pending_presolve_bound()
            {
                let lb = ctx.objective.bound_from_safe(sb_val);
                super::update_dual_bound_if_improved(
                    req_in,
                    targets,
                    &mut best_safe_bound,
                    best_incumbent.as_ref(),
                    lb,
                    true,
                );
            }
            targets.primary_lp.discard_pending_presolve_warm();
            return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                super::super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                },
            )));
        }
    }

    let last_lp_outcome;
    let single_thread_steering =
        (par_pol.enabled.is_off() || effective_workers <= 1) && best_incumbent.is_none();
    if targets.primary_lp.has_pending_presolve_warm() && single_thread_steering {
        let rem_after_warm = global_rem.map(|g| g.saturating_sub(warm_spent).max(1));
        let t_cert = targets.det_clock.spent_sub_ticks();
        let sb = if clock::CancelToken::any_cancelled(cancel) {
            None
        } else {
            search::with_optional_stop_frame(targets.det_clock, rem_after_warm, |active_clk| {
                targets
                    .primary_lp
                    .certify_pending_presolve_bound(cancel, active_clk)
            })?
        };
        let cert_delta = targets.det_clock.spent_sub_ticks().saturating_sub(t_cert);
        let root_lp_delta = red_lp_spent.saturating_add(cert_delta);
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::RootLp, root_lp_delta);
        targets.delta.node_lp_sub_ticks = targets
            .delta
            .node_lp_sub_ticks
            .saturating_add(root_lp_delta);
        targets.global_clock.absorb(targets.det_clock);
        if let Some(sb_val) = sb {
            let lb = ctx.objective.bound_from_safe(sb_val);
            super::update_dual_bound_if_improved(
                req_in,
                targets,
                &mut best_safe_bound,
                best_incumbent.as_ref(),
                lb,
                true,
            );
        }
        if let clock::CheckOutcome::Stop(reason) =
            search::check_budget(mip_policy, targets.global_clock, cancel)
        {
            if reason != clock::StopReason::Cancelled
                && let Some(sb_val) = targets.primary_lp.held_pending_presolve_bound()
            {
                let lb = ctx.objective.bound_from_safe(sb_val);
                super::update_dual_bound_if_improved(
                    req_in,
                    targets,
                    &mut best_safe_bound,
                    best_incumbent.as_ref(),
                    lb,
                    true,
                );
            }
            targets.primary_lp.discard_pending_presolve_warm();
            return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                super::super::ParRootOutcome::Stopped {
                    reason,
                    best_dual_bound: best_safe_bound,
                    incumbent: best_incumbent,
                    candidate_ray,
                },
            )));
        }
        steering_primals = targets.primary_lp.primal_iterate();
        last_lp_outcome = Some(session::LpOutcome::Unsolved {
            cause: milp_simplex::solve::Cause::Budget,
            bound: None,
        });
    } else {
        if warm_out.status == session::PresolveWarmStatus::BudgetPaused {
            // Non-fatal warm-start hint; polish solve still proceeds if unapplied.
            let _ = targets.primary_lp.settle_pending_presolve_warm()?;
        }
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
        targets
            .delta
            .add_phase_sub_ticks(metrics::Phase::RootLp, red_lp_spent);
        targets.delta.node_lp_sub_ticks =
            targets.delta.node_lp_sub_ticks.saturating_add(red_lp_spent);

        let mut progress_pauses =
            (par_pol.enabled.is_on() && effective_workers > 1 && best_incumbent.is_none())
                .then(pauses::ProgressPauses::default);
        let first_cap = if progress_pauses.is_some() {
            Some(pauses::ProgressPauses::first_cap_sub_ticks())
        } else {
            burst_cap
        };
        let mut polish_cap = first_cap.map(|cap| {
            let rem = cap.saturating_sub(warm_spent);
            let floor = if warm_out.applied_warm {
                policy::DetBudget::from_ticks(256).sub_ticks()
            } else {
                1
            };
            rem.max(floor)
        });
        let mut polish_rem = global_rem.map(|g| g.saturating_sub(warm_spent));
        let out = loop {
            let polish_req =
                root_cuts::purge::root_lp_request(mip_policy, prob.constraints().len(), polish_cap);
            let t_polish = targets.det_clock.spent_sub_ticks();
            let out =
                search::with_optional_stop_frame(targets.det_clock, polish_rem, |active_clk| {
                    targets.primary_lp.solve(polish_req, cancel, active_clk)
                })?;
            targets.delta.lp_solves = targets.delta.lp_solves.saturating_add(1);
            targets.delta.simplex_pivots = targets
                .delta
                .simplex_pivots
                .saturating_add(targets.primary_lp.last_solve_pivots());
            let lp_delta = targets.det_clock.spent_sub_ticks().saturating_sub(t_polish);
            targets
                .delta
                .add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
            targets.delta.node_lp_sub_ticks =
                targets.delta.node_lp_sub_ticks.saturating_add(lp_delta);
            targets.global_clock.absorb(targets.det_clock);

            let Some(pauses) = progress_pauses.as_mut() else {
                break out;
            };
            let session::LpOutcome::Unsolved {
                cause: milp_simplex::solve::Cause::Budget,
                ref bound,
            } = out
            else {
                break out;
            };
            if let Some(sb) = bound {
                let lb = ctx.objective.bound_from_safe(sb.value());
                super::update_dual_bound_if_improved(
                    req_in,
                    targets,
                    &mut best_safe_bound,
                    best_incumbent.as_ref(),
                    lb,
                    true,
                );
            }
            if let clock::CheckOutcome::Stop(_) =
                search::check_budget(mip_policy, targets.global_clock, cancel)
            {
                break out;
            }
            let burst_spent = targets
                .global_clock
                .cumulative_sub_ticks()
                .saturating_sub(burst_start);
            let Some(next_cap) = pauses.resume_sub_ticks(best_safe_bound.as_ref(), burst_spent)
            else {
                break out;
            };
            polish_cap = Some(next_cap);
            polish_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
        };
        best_basis = Some(
            targets
                .primary_lp
                .capture_basis(basis::CaptureWeights::from(
                    mip_policy.search.lex_hold.carry_warm_basis,
                )),
        );

        match out {
            session::LpOutcome::Infeasible { verified: true, .. } => {
                return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                    super::super::ParRootOutcome::Infeasible,
                )));
            }
            session::LpOutcome::Infeasible {
                verified: false, ..
            } => {
                last_lp_outcome = Some(out);
            }
            session::LpOutcome::Cutoff { safe_bound } => {
                let lb = ctx.objective.bound_from_safe(safe_bound.value());
                super::update_dual_bound_if_improved(
                    req_in,
                    targets,
                    &mut best_safe_bound,
                    best_incumbent.as_ref(),
                    lb,
                    true,
                );
                last_lp_outcome = Some(out);
            }
            session::LpOutcome::Optimal {
                ref safe_bound,
                ref primal,
                ..
            } => {
                if let Some(sb) = safe_bound {
                    best_safe_bound = Some(ctx.objective.bound_from_safe(sb.value()));
                    super::report_dual_bound_if_allowed(
                        req_in,
                        targets,
                        best_safe_bound.as_ref(),
                        best_incumbent.as_ref(),
                    );
                } else if !prob.boxed()
                    && let Some(ray) = steering::detect_ray_budgeted(
                        ctx,
                        held_levels,
                        targets.primary_lp.lowered(),
                        mip_policy,
                        cancel,
                        (targets.global_clock, targets.det_clock, targets.delta),
                    )?
                {
                    if best_incumbent.is_some() {
                        if let Some(rc) = targets.primary_lp.take_reduced_costs() {
                            best_reduced_costs = Some(rc);
                        }
                        return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                            super::super::ParRootOutcome::Unbounded {
                                ray: Some(ray.clone()),
                                incumbent: best_incumbent.clone(),
                                continuation: Box::new(super::super::ParRootContinuation {
                                    primals: Some(primal.clone()),
                                    steering_primals: Some(primal.clone()),
                                    basis: best_basis,
                                    safe_bound: best_safe_bound,
                                    reduced_costs: best_reduced_costs,
                                    incumbent: best_incumbent,
                                    candidate_ray: Some(ray),
                                }),
                            },
                        )));
                    }
                    candidate_ray = Some(ray);
                }
                if let Some(rc) = targets.primary_lp.take_reduced_costs() {
                    best_reduced_costs = Some(rc);
                }
                settled_primals = Some(primal.clone());
                steering_primals = Some(primal.clone());
                if par_pol.enabled.is_off() || effective_workers == 1 {
                    return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                        super::super::ParRootOutcome::ContinueToCuts(Box::new(
                            super::super::ParRootContinuation {
                                primals: settled_primals,
                                steering_primals,
                                basis: best_basis,
                                safe_bound: best_safe_bound,
                                reduced_costs: best_reduced_costs,
                                incumbent: best_incumbent,
                                candidate_ray,
                            },
                        )),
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
                    super::certify_and_charge_stopped_bound(req_in, targets)?
                } else {
                    None
                };
                if let Some(sb) = effective_bound {
                    let r = ctx.objective.bound_from_safe(sb.value());
                    super::update_dual_bound_if_improved(
                        req_in,
                        targets,
                        &mut best_safe_bound,
                        best_incumbent.as_ref(),
                        r,
                        cause != milp_simplex::solve::Cause::Cancelled,
                    );
                }
                if cause == milp_simplex::solve::Cause::Cancelled {
                    return Ok(Pass1Outcome::Done(super::OpeningOutcome::Done(
                        super::super::ParRootOutcome::Stopped {
                            reason: clock::StopReason::Cancelled,
                            best_dual_bound: best_safe_bound,
                            incumbent: best_incumbent,
                            candidate_ray,
                        },
                    )));
                }
                if steering_primals.is_none() {
                    steering_primals = targets.primary_lp.primal_iterate();
                }
                last_lp_outcome = Some(session::LpOutcome::Unsolved { cause, bound });
            }
        }
    }

    Ok(Pass1Outcome::Continue(Box::new(
        super::super::ParRootState {
            best_incumbent,
            best_safe_bound,
            best_basis,
            settled_primals,
            steering_primals,
            last_lp_outcome,
            best_reduced_costs,
            candidate_ray,
        },
    )))
}
