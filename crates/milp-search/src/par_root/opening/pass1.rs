//! Pass-1 sequential opening LP warm-start, optional steering bound certification, and polish
//! solve before pass-2 steering heuristics or parallel root rounds.

use milp_core::{clock, invariant};
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};

use super::super::{budgets, root_lp};
use super::pauses;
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
    let mip_policy = req_in.mip_policy;
    let rows = req_in.ctx.problems.problem.constraints().len();
    let runs_rounds = mip_policy.search.par_root.enabled.is_on() && effective_workers > 1;

    if let Some(reason) = super::stop_reason(req_in, targets) {
        return Ok(Pass1Outcome::Done(acc.stopped(reason)));
    }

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
    let (warm_out, warm_spent) = warm_start(req_in, targets, warm_req, global_rem)?;
    if global_rem.is_some_and(|rem| warm_spent >= rem) {
        targets.global_clock.absorb(targets.det_clock);
        if let Some(reason) = super::stop_reason(req_in, targets) {
            if reason != clock::StopReason::Cancelled
                && targets.primary_lp.has_pending_presolve_warm()
            {
                // Opens an already-spent frame, matching the direct-evaluation contract.
                certify_pending_bound(req_in, targets, &mut acc, Some(1))?;
            }
            return Ok(Pass1Outcome::Done(stop_with_held_bound(
                req_in, targets, acc, reason,
            )));
        }
    }

    if targets.primary_lp.has_pending_presolve_warm() && acc.best_incumbent.is_none() {
        let cert_rem = global_rem.map(|g| g.saturating_sub(warm_spent).max(1));
        return pause_for_steering(req_in, targets, acc, cert_rem);
    }

    if warm_out.status == session::PresolveWarmStatus::BudgetPaused {
        // Non-fatal warm-start hint; polish solve still proceeds if unapplied.
        let _ = targets.primary_lp.settle_pending_presolve_warm()?;
    }
    let progress_pauses =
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
    let burst = OpeningBurst {
        rows,
        start_sub_ticks: burst_start,
        first_cap: first_cap.map(|cap| cap.saturating_sub(warm_spent).max(polish_floor)),
        first_stop: global_rem.map(|rem| rem.saturating_sub(warm_spent)),
    };
    let out = solve_opening_lp(req_in, targets, &mut acc, &burst, progress_pauses)?;
    acc.best_basis = Some(
        targets
            .primary_lp
            .capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )),
    );

    adopt_opening_lp(req_in, targets, acc, out, runs_rounds)
}

/// Warm-starts the root LP from its presolved form unless presolve is spent, charges the work,
/// and returns what it did with the work it took.
fn warm_start(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    warm_req: session::LpRequest,
    global_rem: Option<u64>,
) -> Result<(session::PresolveWarmOutcome, u64), search::SearchError> {
    let ctx = req_in.ctx;
    let t0 = targets.det_clock.spent_sub_ticks();
    let warm_out = targets
        .det_clock
        .run_with_stop(global_rem, clock::ZeroStop::FloorToOne, |active_clk| {
            if super::lp_presolve_is_spent(ctx, active_clk) {
                return Ok(session::PresolveWarmOutcome::default());
            }
            targets.primary_lp.presolve_warm_start(
                warm_req,
                ctx.objective.active_slot,
                req_in.cancel,
                active_clk,
            )
        })
        .value?;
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

    Ok((warm_out, warm_spent))
}

/// Certifies the paused presolved LP bound unless cancelled, charges the work to root LP, and
/// raises the opening dual bound.
fn certify_pending_bound(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    acc: &mut super::super::ParRootState,
    cert_rem: Option<u64>,
) -> Result<(), search::SearchError> {
    let cancel = req_in.cancel;
    let t_cert = targets.det_clock.spent_sub_ticks();
    let bound = if clock::CancelToken::any_cancelled(cancel) {
        None
    } else {
        targets
            .det_clock
            .run_with_stop(cert_rem, clock::ZeroStop::FloorToOne, |active_clk| {
                targets
                    .primary_lp
                    .certify_pending_presolve_bound(cancel, active_clk)
            })
            .value?
    };
    let cert_spent = targets.det_clock.spent_sub_ticks().saturating_sub(t_cert);
    add_root_lp_work(targets.delta, cert_spent);
    targets.global_clock.absorb(targets.det_clock);
    if let Some(bound) = bound {
        super::raise_dual_bound(req_in, targets, acc, bound, true);
    }
    Ok(())
}

/// Certifies the bound of the presolved LP and leaves that LP paused while the steering
/// heuristics run.
fn pause_for_steering(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    mut acc: super::super::ParRootState,
    cert_rem: Option<u64>,
) -> Result<Pass1Outcome, search::SearchError> {
    certify_pending_bound(req_in, targets, &mut acc, cert_rem)?;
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

    Ok(Pass1Outcome::Continue(Box::new(acc)))
}

/// Takes over the outcome of the opening LP and decides whether the opening ends with it.
fn adopt_opening_lp(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    mut acc: super::super::ParRootState,
    out: session::LpOutcome,
    runs_rounds: bool,
) -> Result<Pass1Outcome, search::SearchError> {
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

/// Where the opening LP burst starts and how far its first solve may go.
struct OpeningBurst {
    rows: usize,
    start_sub_ticks: u64,
    first_cap: Option<u64>,
    first_stop: Option<u64>,
}

/// Solves the root LP up to its cap, going on from a pause while `pauses` finds the bound rising.
fn solve_opening_lp(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    acc: &mut super::super::ParRootState,
    burst: &OpeningBurst,
    mut pauses: Option<pauses::ProgressPauses>,
) -> Result<session::LpOutcome, search::SearchError> {
    let mut cap = burst.first_cap;
    let mut stop = burst.first_stop;
    let cutoff = root_lp::cutoff(req_in.ctx, acc.incumbent_objective());
    for _ in 0..=pauses::MAX_PAUSES {
        let lp_req = root_cuts::purge::root_lp_request(req_in.mip_policy, burst.rows, cap)
            .with_cutoff(cutoff);
        let start = targets.det_clock.spent_sub_ticks();
        let out = targets
            .det_clock
            .run_with_stop(stop, clock::ZeroStop::FloorToOne, |active_clk| {
                targets.primary_lp.solve(lp_req, req_in.cancel, active_clk)
            })
            .value?;
        targets.delta.lp_solves = targets.delta.lp_solves.saturating_add(1);
        targets.delta.simplex_pivots = targets
            .delta
            .simplex_pivots
            .saturating_add(targets.primary_lp.last_solve_pivots());
        let spent = targets.det_clock.spent_sub_ticks().saturating_sub(start);
        add_root_lp_work(targets.delta, spent);
        targets.global_clock.absorb(targets.det_clock);

        let Some(pauses) = pauses.as_mut() else {
            return Ok(out);
        };
        let session::LpOutcome::Unsolved {
            cause: milp_simplex::solve::Cause::Budget,
            ref bound,
        } = out
        else {
            return Ok(out);
        };
        if let Some(sb) = bound {
            super::raise_dual_bound(req_in, targets, acc, sb.value(), true);
        }
        if super::stop_reason(req_in, targets).is_some() {
            return Ok(out);
        }
        let burst_spent = targets
            .global_clock
            .cumulative_sub_ticks()
            .saturating_sub(burst.start_sub_ticks);
        let Some(next_cap) = pauses.resume_sub_ticks(acc.best_safe_bound.as_ref(), burst_spent)
        else {
            return Ok(out);
        };
        cap = Some(next_cap);
        stop = search::remaining_work_sub_ticks(req_in.mip_policy, targets.global_clock);
    }

    Err(invariant::Error::new(&"par_root::opening::pauses_past_the_last").into())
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
