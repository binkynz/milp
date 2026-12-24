//! Sequential opening root LP gate (presolve warm-start, burst pause, single-thread steering
//! heuristics, and pass-2 LP resume) executed before parallel root rounds.

use milp_core::clock;
use milp_exact::number;
use milp_model::lp_bridge::session;

use crate::{self as search, clock_merge};

mod lp_presolve;
mod pass1;
mod pass2;
mod pauses;

#[cfg(test)]
mod tests;

pub(super) enum OpeningOutcome {
    Done(super::ParRootOutcome),
    Continue(Box<super::ParRootState>, bool),
}

pub(super) fn run_opening_pass1_only(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: super::ParRootState,
    effective_workers: usize,
) -> Result<OpeningOutcome, search::SearchError> {
    let par_pol = &req_in.mip_policy.search.par_root;

    // Sequential opening root LP pass before spawning helper workers when enabled or single-worker.
    if par_pol.initial_lp_before_spawn.is_on() || par_pol.enabled.is_off() || effective_workers == 1
    {
        let state = match pass1::run_opening_pass1(req_in, targets, acc, effective_workers)? {
            pass1::Pass1Outcome::Done(out) => return Ok(out),
            pass1::Pass1Outcome::Continue(state) => *state,
        };
        let needs_pass2 = matches!(
            state.last_lp_outcome,
            Some(session::LpOutcome::Unsolved { .. })
        ) && (par_pol.enabled.is_off() || effective_workers == 1)
            && state.best_incumbent.is_none();
        return Ok(OpeningOutcome::Continue(Box::new(state), needs_pass2));
    }

    Ok(OpeningOutcome::Continue(Box::new(acc), false))
}

pub(super) fn run_opening_pass2(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    pre_lp_seed: Option<&[i64]>,
    acc: super::ParRootState,
) -> Result<OpeningOutcome, search::SearchError> {
    pass2::run_opening_pass2(req_in, targets, pre_lp_seed, acc)
}

fn report_dual_bound_if_allowed(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    best_safe_bound: Option<&number::Rational>,
    best_incumbent: Option<&search::IncumbentRecord>,
) {
    if matches!(
        search::check_budget(req_in.mip_policy, targets.global_clock, req_in.cancel),
        clock::CheckOutcome::Continue
    ) {
        search::report_dual_bound(
            &mut *targets.observer,
            req_in.ctx.objective.active_level,
            best_safe_bound,
            best_incumbent.map(|i| &i.point.objective),
            targets.global_clock.cumulative_sub_ticks(),
        );
    }
}

fn update_dual_bound_if_improved(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    best_safe_bound: &mut Option<number::Rational>,
    best_incumbent: Option<&search::IncumbentRecord>,
    candidate: number::Rational,
    allow_report: bool,
) {
    if best_safe_bound.as_ref().is_none_or(|old| candidate > *old) {
        *best_safe_bound = Some(candidate);
        if allow_report {
            report_dual_bound_if_allowed(req_in, targets, best_safe_bound.as_ref(), best_incumbent);
        }
    }
}

fn certify_stopped_bound_with_budget(
    primary_lp: &mut session::LpSession,
    cert_rem: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    det_clock: &mut clock::DetClock,
) -> Result<Option<milp_simplex::bound::Safe>, session::SessionError> {
    search::with_exact_stop_frame(det_clock, cert_rem, |active_clk| {
        primary_lp.certify_stopped_bound(cancel, active_clk)
    })
    .0
}

/// Certifies the bound of the stopped root LP within the remaining work and charges that work.
fn certify_and_charge_stopped_bound(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
) -> Result<Option<milp_simplex::bound::Safe>, session::SessionError> {
    let cert_rem = search::remaining_work_sub_ticks(req_in.mip_policy, targets.global_clock);
    let bound = certify_stopped_bound_with_budget(
        targets.primary_lp,
        cert_rem,
        req_in.cancel,
        targets.det_clock,
    )?;
    clock_merge::charge_root_node_lp(targets.det_clock, targets.global_clock, targets.delta);

    Ok(bound)
}
