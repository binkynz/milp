//! Single-thread steering heuristics and pass-2 LP resume following an unsolved opening burst.

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};

use super::super::steering;
use crate::{self as search, root_cuts};

pub(super) fn run_opening_pass2(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
    acc: super::super::ParRootState,
) -> Result<super::OpeningOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let exact_held = req_in.exact_held;
    let held_levels = req_in.held_levels;
    let cancel = req_in.cancel;
    let prob = &ctx.problems.problem;
    let super::super::ParRootState {
        mut best_incumbent,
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
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(super::OpeningOutcome::Done(
            super::super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            },
        ));
    }
    if steering::can_short_circuit_to_cuts(prob, best_safe_bound.as_ref(), best_incumbent.as_ref())
    {
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(super::OpeningOutcome::Done(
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
        ));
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
            targets.det_clock,
            targets.global_clock,
            targets.delta,
            targets.heur_scheduler,
            targets.heur_delta,
            &mut *targets.observer,
        ),
    )?;

    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, cancel)
    {
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(super::OpeningOutcome::Done(
            super::super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            },
        ));
    }
    if steering::can_short_circuit_to_cuts(prob, best_safe_bound.as_ref(), best_incumbent.as_ref())
    {
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(super::OpeningOutcome::Done(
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
        ));
    }

    let t1 = targets.det_clock.spent_sub_ticks();
    let rem_after = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
    let req2 = root_cuts::purge::root_lp_request(mip_policy, prob.constraints().len(), None);
    let pass2 = steering::solve_pass2_with_optional_presolve_resume(
        targets.primary_lp,
        req2,
        rem_after,
        cancel,
        targets.det_clock,
        targets.delta,
    )?;
    let out2 = pass2.outcome;
    let pass2_mode = pass2.mode;
    let pass2_primals = pass2.steering_primals;
    let lp_delta = targets.det_clock.spent_sub_ticks().saturating_sub(t1);
    targets
        .delta
        .add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    targets.delta.node_lp_sub_ticks = targets.delta.node_lp_sub_ticks.saturating_add(lp_delta);
    let lp_clk2 = targets.det_clock.take_delta();
    targets.global_clock.merge_deltas([lp_clk2]);
    best_basis = Some(
        targets
            .primary_lp
            .capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )),
    );

    let last_lp_outcome;
    match out2 {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            return Ok(super::OpeningOutcome::Done(
                super::super::ParRootOutcome::Infeasible,
            ));
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => {
            last_lp_outcome = Some(out2);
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
            last_lp_outcome = Some(out2);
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
                && candidate_ray.is_none()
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
                    return Ok(super::OpeningOutcome::Done(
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
                    ));
                }
                candidate_ray = Some(ray);
            }
            if let Some(rc) = targets.primary_lp.take_reduced_costs() {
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
                    search::remaining_work_sub_ticks(mip_policy, targets.global_clock) != Some(0)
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
                let cert_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
                let sb = super::certify_stopped_bound_with_budget(
                    targets.primary_lp,
                    cert_rem,
                    cancel,
                    targets.det_clock,
                )?;
                let cert_clk = targets.det_clock.take_delta();
                let cert_sub = cert_clk.sub_ticks();
                if cert_sub > 0 {
                    targets
                        .delta
                        .add_phase_sub_ticks(metrics::Phase::RootLp, cert_sub);
                    targets.delta.node_lp_sub_ticks =
                        targets.delta.node_lp_sub_ticks.saturating_add(cert_sub);
                    targets.global_clock.merge_deltas([cert_clk]);
                }
                sb.map(|s| s.value())
            } else {
                None
            };
            if let Some(sb_val) = effective_bound {
                let r = ctx.objective.bound_from_safe(sb_val);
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
                return Ok(super::OpeningOutcome::Done(
                    super::super::ParRootOutcome::Stopped {
                        reason: clock::StopReason::Cancelled,
                        best_dual_bound: best_safe_bound,
                        incumbent: best_incumbent,
                        candidate_ray,
                    },
                ));
            }
            steering_primals = pass2_primals
                .or_else(|| targets.primary_lp.primal_iterate())
                .or(steering_primals);
            last_lp_outcome = Some(session::LpOutcome::Unsolved { cause, bound });
        }
    }
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(mip_policy, targets.global_clock, cancel)
    {
        return Ok(super::OpeningOutcome::Done(
            super::super::ParRootOutcome::Stopped {
                reason,
                best_dual_bound: best_safe_bound,
                incumbent: best_incumbent,
                candidate_ray,
            },
        ));
    }

    Ok(super::OpeningOutcome::Continue(
        Box::new(super::super::ParRootState {
            best_incumbent,
            best_safe_bound,
            best_basis,
            settled_primals,
            steering_primals,
            last_lp_outcome,
            best_reduced_costs,
            candidate_ray,
        }),
        false,
    ))
}
