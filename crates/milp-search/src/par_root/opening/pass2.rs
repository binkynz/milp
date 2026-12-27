//! Sequential steering heuristics and pass-2 LP resume following an unsolved opening burst.

use std::sync::Arc;

use milp_core::clock;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::{basis, session};

use super::super::{root_lp, steering};
use super::resume;
use crate::{self as search, root_cuts};

pub(super) fn run_opening_pass2(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
    mut acc: super::super::ParRootState,
) -> Result<super::OpeningOutcome, search::SearchError> {
    let ctx = req_in.ctx;
    let mip_policy = req_in.mip_policy;
    let cancel = req_in.cancel;

    acc = match finish_before_resume(req_in, targets, acc)? {
        BeforeResume::Proceed(acc) => *acc,
        BeforeResume::Done(done) => return Ok(super::OpeningOutcome::Done(*done)),
    };
    if acc.best_incumbent.is_none() {
        let found = steering::run_episode(
            steering::SteeringRequest {
                ctx,
                mip_policy,
                steering_primals: acc.steering_primals.as_deref(),
                pre_lp_seed,
                exact_held: req_in.exact_held,
                root_prop: req_in.root_prop,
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
        acc.best_incumbent = found.map(Arc::new);
        acc = match finish_before_resume(req_in, targets, acc)? {
            BeforeResume::Proceed(acc) => *acc,
            BeforeResume::Done(done) => return Ok(super::OpeningOutcome::Done(*done)),
        };
    }

    let t1 = targets.det_clock.spent_sub_ticks();
    let rem_after = search::remaining_work_sub_ticks(mip_policy, targets.global_clock);
    let rows = ctx.problems.problem.constraints().len();
    let pass2 = resume::solve_pass2(
        targets.primary_lp,
        root_cuts::purge::root_lp_request(mip_policy, rows, None)
            .with_cutoff(root_lp::cutoff(ctx, acc.incumbent_objective())),
        rem_after,
        cancel,
        targets.det_clock,
        targets.delta,
    )?;
    let lp_delta = targets.det_clock.spent_sub_ticks().saturating_sub(t1);
    targets
        .delta
        .add_phase_sub_ticks(metrics::Phase::RootLp, lp_delta);
    targets.delta.node_lp_sub_ticks = targets.delta.node_lp_sub_ticks.saturating_add(lp_delta);
    targets.global_clock.absorb(targets.det_clock);
    acc.best_basis = Some(
        targets
            .primary_lp
            .capture_basis(basis::CaptureWeights::from(
                mip_policy.search.lex_hold.carry_warm_basis,
            )),
    );

    adopt_resumed_lp(req_in, targets, acc, pass2)
}

/// Takes over the outcome of the resumed LP and decides whether the opening ends with it.
fn adopt_resumed_lp(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    mut acc: super::super::ParRootState,
    pass2: resume::Pass2Solve,
) -> Result<super::OpeningOutcome, search::SearchError> {
    let out = pass2.outcome;
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            return Ok(super::OpeningOutcome::Done(
                super::super::ParRootOutcome::Infeasible,
            ));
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
                return Ok(super::OpeningOutcome::Done(acc.unbounded()));
            }
        }
        session::LpOutcome::Unsolved { cause, bound } => {
            let cancelled = cause == milp_simplex::solve::Cause::Cancelled;
            let may_certify = match pass2.mode {
                resume::ResumeMode::Standard => true,
                resume::ResumeMode::ResumedActive => {
                    search::remaining_work_sub_ticks(req_in.mip_policy, targets.global_clock)
                        != Some(0)
                }
                resume::ResumeMode::ResumedBudget(_) | resume::ResumeMode::ResumedExpired => false,
            };
            let raw_bound = if let Some(sb) = bound {
                Some(sb.value())
            } else if let resume::ResumeMode::ResumedBudget(lifted) = pass2.mode {
                lifted
            } else if may_certify && !cancelled && acc.best_safe_bound.is_none() {
                super::certify_and_charge_stopped_bound(req_in, targets)?.map(|sb| sb.value())
            } else {
                None
            };
            if let Some(raw_bound) = raw_bound {
                super::raise_dual_bound(req_in, targets, &mut acc, raw_bound, !cancelled);
            }
            if cancelled {
                return Ok(super::OpeningOutcome::Done(
                    acc.stopped(clock::StopReason::Cancelled),
                ));
            }
            acc.steering_primals = pass2
                .steering_primals
                .or_else(|| targets.primary_lp.primal_iterate())
                .or(acc.steering_primals);
        }
    }
    acc.last_lp_outcome = Some(out);
    if let Some(reason) = super::stop_reason(req_in, targets) {
        return Ok(super::OpeningOutcome::Done(acc.stopped(reason)));
    }

    Ok(super::OpeningOutcome::Continue(Box::new(acc), false))
}

enum BeforeResume {
    Proceed(Box<super::super::ParRootState>),
    Done(Box<super::super::ParRootOutcome>),
}

/// Hands `acc` back when the paused LP should resume; settles its partial basis on a stop so a
/// checkpoint retains those pivots, and drops it once the bound already meets the incumbent.
fn finish_before_resume(
    req_in: &super::super::ParRootRequest<'_>,
    targets: &mut super::super::ParRootTargets<'_>,
    acc: super::super::ParRootState,
) -> Result<BeforeResume, search::SearchError> {
    if let Some(reason) = super::stop_reason(req_in, targets) {
        let _ = targets.primary_lp.settle_pending_presolve_warm()?;
        return Ok(BeforeResume::Done(Box::new(acc.stopped(reason))));
    }
    if root_lp::bound_meets_incumbent(
        &req_in.ctx.problems.original_problem,
        acc.best_safe_bound.as_ref(),
        acc.incumbent_objective(),
    ) {
        targets.primary_lp.discard_pending_presolve_warm();
        return Ok(BeforeResume::Done(Box::new(
            super::super::ParRootOutcome::ContinueToCuts(acc.into_continuation()),
        )));
    }

    Ok(BeforeResume::Proceed(Box::new(acc)))
}

#[cfg(test)]
mod tests;
