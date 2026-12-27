//! Sequential opening root LP gate (presolve warm-start, burst pause, sequential steering
//! heuristics, and pass-2 LP resume) executed before parallel root rounds.

use milp_core::clock;
use milp_core::problem::column;
use milp_exact::value;
use milp_model::lp_bridge::session;

use super::root_lp;
use crate::branch::state;
use crate::{self as search, clock_merge};

mod pass1;
mod pass2;
mod pauses;
mod resume;

#[cfg(test)]
mod tests;

/// Fewest singleton columns worth an LP presolve, as one in this many of the rows or columns:
/// the reduction [`session::LpSession::presolve_warm_start`] asks for before it solves the
/// reduced LP.
const SINGLETON_SHARE: usize = 20;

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
            pass1::Pass1Outcome::Done(out) => return Ok(OpeningOutcome::Done(out)),
            pass1::Pass1Outcome::Continue(state) => *state,
        };
        let needs_pass2 = matches!(
            state.last_lp_outcome,
            Some(session::LpOutcome::Unsolved { .. })
        ) && (par_pol.enabled.is_off()
            || effective_workers == 1
            || targets.primary_lp.has_pending_presolve_warm())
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

/// Returns `true` when presolve has left the LP presolve nothing worth its several passes over
/// the matrix, charging the column scan to `clock`.
///
/// Both apply the same row, bound, and parallel reductions, so a problem that completed them
/// keeps only what integrality forbade: substituting singleton columns out of the relaxation.
fn lp_presolve_is_spent(ctx: &state::LevelContext, clock: &mut clock::DetClock) -> bool {
    if ctx.linear_presolve == state::LinearPresolve::Partial {
        return false;
    }
    let model = &ctx.problems.kernel_model;
    let cols = model.num_cols();
    clock.record_scan(cols);
    let singletons = (0..cols)
        .filter_map(|slot| u32::try_from(slot).ok())
        .filter(|&slot| model.col_linear_entries(column::Id::new(slot)).len() == 1)
        .count()
        .saturating_mul(SINGLETON_SHARE);

    singletons < cols && singletons < model.num_linear()
}

/// Why the opening has to end now: the work limit or a cancellation.
fn stop_reason(
    req_in: &super::ParRootRequest<'_>,
    targets: &super::ParRootTargets<'_>,
) -> Option<clock::StopReason> {
    if let clock::CheckOutcome::Stop(reason) =
        search::check_budget(req_in.mip_policy, targets.global_clock, req_in.cancel)
    {
        Some(reason)
    } else {
        None
    }
}

fn report_dual_bound_if_allowed(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: &super::ParRootState,
) {
    if stop_reason(req_in, targets).is_none() {
        search::report_dual_bound(
            &mut *targets.observer,
            req_in.ctx.objective.active_level,
            acc.best_safe_bound.as_ref(),
            acc.incumbent_objective(),
            targets.global_clock.cumulative_sub_ticks(),
        );
    }
}

/// Keeps `raw_bound` when it beats the best bound so far, and reports it when `allow_report`.
pub(super) fn raise_dual_bound(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: &mut super::ParRootState,
    raw_bound: value::Value,
    allow_report: bool,
) {
    let bound = req_in.ctx.objective.bound_from_safe(raw_bound);
    if acc.best_safe_bound.as_ref().is_none_or(|old| bound > *old) {
        acc.best_safe_bound = Some(bound);
        if allow_report {
            report_dual_bound_if_allowed(req_in, targets, acc);
        }
    }
}

/// Takes over the bound, point, and reduced costs of an optimal root LP.
///
/// Returns `true` when a ray proves the relaxation unbounded next to a known incumbent.
fn adopt_optimal(
    req_in: &super::ParRootRequest<'_>,
    targets: &mut super::ParRootTargets<'_>,
    acc: &mut super::ParRootState,
    safe_bound: Option<milp_simplex::bound::Safe>,
    primal: &[f64],
) -> Result<bool, search::SearchError> {
    let ctx = req_in.ctx;
    let mut is_unbounded = false;
    if let Some(sb) = safe_bound {
        acc.best_safe_bound = Some(ctx.objective.bound_from_safe(sb.value()));
        report_dual_bound_if_allowed(req_in, targets, acc);
    } else if !ctx.problems.problem.boxed()
        && acc.candidate_ray.is_none()
        && let Some(ray) = root_lp::detect_ray_budgeted(
            ctx,
            req_in.held_levels,
            targets.primary_lp.lowered(),
            req_in.mip_policy,
            req_in.cancel,
            (
                &mut *targets.global_clock,
                &mut *targets.det_clock,
                &mut *targets.delta,
            ),
        )?
    {
        acc.candidate_ray = Some(ray);
        is_unbounded = acc.best_incumbent.is_some();
    }
    if let Some(rc) = targets.primary_lp.take_reduced_costs() {
        acc.best_reduced_costs = Some(rc);
    }
    acc.settled_primals = Some(primal.to_vec());
    acc.steering_primals = Some(primal.to_vec());

    Ok(is_unbounded)
}

fn certify_stopped_bound_with_budget(
    primary_lp: &mut session::LpSession,
    cert_rem: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    det_clock: &mut clock::DetClock,
) -> Result<Option<milp_simplex::bound::Safe>, session::SessionError> {
    det_clock
        .run_with_stop(cert_rem, clock::ZeroStop::AlreadyExpired, |active_clk| {
            primary_lp.certify_stopped_bound(cancel, active_clk)
        })
        .value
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
