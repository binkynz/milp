//! Pass 2 of the opening LP: resumes the paused presolved LP, or solves the root LP again.

use milp_core::clock;
use milp_exact::value;
use milp_model::kernel::metrics;
use milp_model::lp_bridge::session;
use milp_model::policy;

use crate as search;
use crate::par_root::budgets;

/// At most a sixteenth of a resume is held back to certify the bound of a stopped LP.
const CERTIFY_RESERVE: clock::ReservePolicy = clock::ReservePolicy::NEED.at_most_one_in(16);
/// Most work (in ticks) held back to certify the bound of a stopped LP.
const CERTIFY_RESERVE_TICKS: u64 = 2_048;

/// How the resumed LP ended, which decides whether a stopped bound may still be certified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ResumeMode {
    /// No presolved LP was pending; the root LP was solved directly.
    Standard,
    /// The presolved LP settled and warm-started the root LP.
    ResumedActive,
    /// The presolved LP used up its budget and left this bound.
    ResumedBudget(Option<value::Value>),
    /// The work limit or a cancellation ended the presolved LP.
    ResumedExpired,
}

pub(super) struct Pass2Solve {
    pub(super) outcome: session::LpOutcome,
    pub(super) mode: ResumeMode,
    /// Iterate of a presolved LP that stopped early.
    pub(super) steering_primals: Option<Vec<f64>>,
}

impl Pass2Solve {
    const fn stopped(
        cause: milp_simplex::solve::Cause,
        mode: ResumeMode,
        steering_primals: Option<Vec<f64>>,
    ) -> Self {
        Self {
            outcome: session::LpOutcome::Unsolved { cause, bound: None },
            mode,
            steering_primals,
        }
    }
}

pub(super) fn solve_pass2(
    primary_lp: &mut session::LpSession,
    req: session::LpRequest,
    rem_after: Option<u64>,
    cancel: Option<&clock::CancelToken>,
    det_clock: &mut clock::DetClock,
    delta: &mut metrics::MetricsDelta,
) -> Result<Pass2Solve, search::SearchError> {
    Ok(det_clock
        .run_with_stop(rem_after, clock::ZeroStop::FloorToOne, |active_clk| {
            if primary_lp.has_pending_presolve_warm() {
                resume_presolved(primary_lp, req, cancel, active_clk, delta)
            } else {
                solve_root(
                    primary_lp,
                    req,
                    ResumeMode::Standard,
                    cancel,
                    active_clk,
                    delta,
                )
            }
        })
        .value?)
}

fn resume_presolved(
    primary_lp: &mut session::LpSession,
    req: session::LpRequest,
    cancel: Option<&clock::CancelToken>,
    active_clk: &mut clock::DetClock,
    delta: &mut metrics::MetricsDelta,
) -> Result<Pass2Solve, session::SessionError> {
    let start = active_clk.spent_sub_ticks();
    let total = req.work.sub_ticks().max(1);
    let (presolved, _) = CERTIFY_RESERVE.split(total, budgets::ticks(CERTIFY_RESERVE_TICKS));
    let presolved_work = policy::DetBudget::from_sub_ticks(presolved);
    let resumed =
        primary_lp.resume_presolve_warm(req.pivots, presolved_work, cancel, active_clk)?;
    delta.simplex_pivots = delta.simplex_pivots.saturating_add(resumed.red_pivots);
    let paused = resumed.status == session::PresolveWarmStatus::BudgetPaused;

    if clock::CancelToken::any_cancelled(cancel) {
        primary_lp.discard_pending_presolve_warm();
        return Ok(Pass2Solve::stopped(
            milp_simplex::solve::Cause::Cancelled,
            ResumeMode::ResumedExpired,
            None,
        ));
    }
    if active_clk.is_frame_expired() {
        let bound = if paused {
            primary_lp.certify_pending_presolve_bound(cancel, active_clk)?
        } else {
            primary_lp.held_pending_presolve_bound()
        };
        let primals = paused.then(|| primary_lp.primal_iterate()).flatten();
        primary_lp.discard_pending_presolve_warm();
        let mode = if bound.is_some() {
            ResumeMode::ResumedBudget(bound)
        } else {
            ResumeMode::ResumedExpired
        };
        return Ok(Pass2Solve::stopped(
            milp_simplex::solve::Cause::Budget,
            mode,
            primals,
        ));
    }
    if paused {
        let bound = primary_lp.certify_pending_presolve_bound(cancel, active_clk)?;
        let primals = primary_lp.primal_iterate();
        primary_lp.discard_pending_presolve_warm();
        return Ok(Pass2Solve::stopped(
            milp_simplex::solve::Cause::Budget,
            ResumeMode::ResumedBudget(bound),
            primals,
        ));
    }

    let resume_spent = active_clk.spent_sub_ticks().saturating_sub(start);
    let polish = req.work.sub_ticks().saturating_sub(resume_spent).max(1);
    let polish_req = session::LpRequest {
        work: policy::DetBudget::from_sub_ticks(polish),
        ..req
    };
    solve_root(
        primary_lp,
        polish_req,
        ResumeMode::ResumedActive,
        cancel,
        active_clk,
        delta,
    )
}

fn solve_root(
    primary_lp: &mut session::LpSession,
    req: session::LpRequest,
    mode: ResumeMode,
    cancel: Option<&clock::CancelToken>,
    active_clk: &mut clock::DetClock,
    delta: &mut metrics::MetricsDelta,
) -> Result<Pass2Solve, session::SessionError> {
    let outcome = primary_lp.solve(req, cancel, active_clk)?;
    delta.lp_solves = delta.lp_solves.saturating_add(1);
    delta.simplex_pivots = delta
        .simplex_pivots
        .saturating_add(primary_lp.last_solve_pivots());
    Ok(Pass2Solve {
        outcome,
        mode,
        steering_primals: None,
    })
}

#[cfg(test)]
mod tests;
