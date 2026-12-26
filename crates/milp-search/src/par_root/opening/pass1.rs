//! Pass-1 sequential opening LP warm-start, optional steering bound certification, and polish
//! solve before pass-2 steering heuristics or parallel root rounds.

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};

use super::super::budgets;
use super::{lp_presolve, pauses};
use crate::{self as search, root_cuts};

/// Work (in ticks) the root LP gets after an applied warm start, even when the warm start has
/// used up the opening burst.
const WARM_POLISH_FLOOR_TICKS: u64 = 256;

pub(super) enum Pass1Outcome {
    Done(super::super::ParRootOutcome),
    Continue(Box<super::super::ParRootState>),
}

pub(super) fn run_opening_pass1(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    mut acc: super::super::ParRootState,
    effective_workers: usize,
) -> Result<Pass1Outcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let cancel = req_in.cancel;
    let rows = ctx.problems.problem.constraints().len();
    let runs_rounds = mip_policy.search.par_root.enabled.is_on() && effective_workers > 1;

    if let Some(reason) = super::stop_reason(req_in, targets) {
        return Ok(Pass1Outcome::Done(acc.stopped(reason)));
    }

    let t0 = targets.det_clock.spent_sub_ticks();
    let burst_start = targets.global_clock.cumulative_sub_ticks();
    let global_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
    let single_thread_burst = budgets::ticks(budgets::SINGLE_THREAD_BURST_TICKS);
    let burst_cap = if runs_rounds {
        Some(budgets::ticks(budgets::ROUNDS_START_TICKS))
    } else {
        acc.best_incumbent.is_none().then_some(single_thread_burst)
    };
    let warm_req = root_cuts::purge::root_lp_request(
        mip_policy,
        rows,
        Some(burst_cap.unwrap_or(single_thread_burst)),
    );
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
    targets
        .delta
        .add_phase_sub_ticks(metrics::Phase::Presolve, warm_out.presolve_sub_ticks);
    add_root_lp_work(targets.delta, red_lp_spent);
    if global_rem.is_some_and(|rem| warm_spent >= rem) {
        targets.global_clock.absorb(targets.det_clock);
        if let Some(reason) = super::stop_reason(req_in, targets) {
            return Ok(Pass1Outcome::Done(stop_with_held_bound(
                req_in, targets, acc, reason,
            )));
        }
    }

    if targets.primary_lp.has_pending_presolve_warm()
        && !runs_rounds
        && acc.best_incumbent.is_none()
    {
        // The presolved LP stays paused while the steering heuristics run.
        let t_cert = targets.det_clock.spent_sub_ticks();
        let bound = if clock::CancelToken::any_cancelled(cancel) {
            None
        } else {
            let rem = global_rem.map(|g| g.saturating_sub(warm_spent).max(1));
            search::with_optional_stop_frame(targets.det_clock, rem, |active_clk| {
                targets
                    .primary_lp
                    .certify_pending_presolve_bound(cancel, active_clk)
            })?
        };
        let cert_spent = targets.det_clock.spent_sub_ticks().saturating_sub(t_cert);
        add_root_lp_work(targets.delta, cert_spent);
        targets.global_clock.absorb(targets.det_clock);
        if let Some(bound) = bound {
            super::raise_dual_bound(req_in, targets, &mut acc, bound, true);
        }
        if let Some(reason) = super::stop_reason(req_in, targets) {
            return Ok(Pass1Outcome::Done(stop_with_held_bound(
                req_in, targets, acc, reason,
            )));
        }
        acc.steering_primals = targets.primary_lp.primal_iterate();
        acc.last_lp_outcome = Some(session::LpOutcome::Unsolved {
            cause: milp_simplex::solve::Cause::Budget,
            bound: None,
        });
        return Ok(Pass1Outcome::Continue(Box::new(acc)));
    }

    if warm_out.status == session::PresolveWarmStatus::BudgetPaused {
        // Non-fatal warm-start hint; polish solve still proceeds if unapplied.
        let _ = targets.primary_lp.settle_pending_presolve_warm()?;
    }
    let mut progress_pauses =
        (runs_rounds && acc.best_incumbent.is_none()).then(pauses::ProgressPauses::default);
    let first_cap = if progress_pauses.is_some() {
        Some(pauses::ProgressPauses::first_cap_sub_ticks())
    } else {
        burst_cap
    };
    let polish_floor = if warm_out.applied_warm {
        budgets::ticks(WARM_POLISH_FLOOR_TICKS)
    } else {
        1
    };
    let mut polish_cap = first_cap.map(|cap| cap.saturating_sub(warm_spent).max(polish_floor));
    let mut polish_rem = global_rem.map(|g| g.saturating_sub(warm_spent));
    let out = loop {
        let polish_req = root_cuts::purge::root_lp_request(mip_policy, rows, polish_cap);
        let t_polish = targets.det_clock.spent_sub_ticks();
        let out = search::with_optional_stop_frame(targets.det_clock, polish_rem, |active_clk| {
            targets.primary_lp.solve(polish_req, cancel, active_clk)
        })?;
        targets.delta.lp_solves = targets.delta.lp_solves.saturating_add(1);
        targets.delta.simplex_pivots = targets
            .delta
            .simplex_pivots
            .saturating_add(targets.primary_lp.last_solve_pivots());
        let polish_spent = targets.det_clock.spent_sub_ticks().saturating_sub(t_polish);
        add_root_lp_work(targets.delta, polish_spent);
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
            super::raise_dual_bound(req_in, targets, &mut acc, sb.value(), true);
        }
        if super::stop_reason(req_in, targets).is_some() {
            break out;
        }
        let burst_spent = targets
            .global_clock
            .cumulative_sub_ticks()
            .saturating_sub(burst_start);
        let Some(next_cap) = pauses.resume_sub_ticks(acc.best_safe_bound.as_ref(), burst_spent)
        else {
            break out;
        };
        polish_cap = Some(next_cap);
        polish_rem = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
    };
    acc.best_basis = Some(
        targets
            .primary_lp
            .capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )),
    );

    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            return Ok(Pass1Outcome::Done(super::super::ParRootOutcome::Infeasible));
        }
        session::LpOutcome::Infeasible {
            verified: false, ..
        } => {}
        session::LpOutcome::Cutoff { safe_bound } => {
            super::raise_dual_bound(req_in, targets, &mut acc, safe_bound.value(), true);
        }
        session::LpOutcome::Optimal {
            safe_bound,
            ref primal,
            ..
        } => {
            if super::adopt_optimal(req_in, targets, &mut acc, safe_bound, primal)? {
                return Ok(Pass1Outcome::Done(acc.unbounded()));
            }
            if !runs_rounds {
                return Ok(Pass1Outcome::Done(
                    super::super::ParRootOutcome::ContinueToCuts(acc.into_continuation()),
                ));
            }
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            let cancelled = cause == milp_simplex::solve::Cause::Cancelled;
            let bound = if bound.is_none() && !cancelled && acc.best_safe_bound.is_none() {
                super::certify_and_charge_stopped_bound(req_in, targets)?
            } else {
                bound
            };
            if let Some(sb) = bound {
                super::raise_dual_bound(req_in, targets, &mut acc, sb.value(), !cancelled);
            }
            if cancelled {
                return Ok(Pass1Outcome::Done(
                    acc.stopped(clock::StopReason::Cancelled),
                ));
            }
            if acc.steering_primals.is_none() {
                acc.steering_primals = targets.primary_lp.primal_iterate();
            }
        }
    }
    acc.last_lp_outcome = Some(out);

    Ok(Pass1Outcome::Continue(Box::new(acc)))
}

fn add_root_lp_work(delta: &mut metrics::MetricsDelta, sub_ticks: u64) {
    delta.add_phase_sub_ticks(metrics::Phase::RootLp, sub_ticks);
    delta.node_lp_sub_ticks = delta.node_lp_sub_ticks.saturating_add(sub_ticks);
}

/// Stops the opening with the bound the paused presolved LP already holds, if any.
fn stop_with_held_bound(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    mut acc: super::super::ParRootState,
    reason: clock::StopReason,
) -> super::super::ParRootOutcome {
    if reason != clock::StopReason::Cancelled
        && let Some(bound) = targets.primary_lp.held_pending_presolve_bound()
    {
        super::raise_dual_bound(req_in, targets, &mut acc, bound, true);
    }
    targets.primary_lp.discard_pending_presolve_warm();
    acc.stopped(reason)
}
