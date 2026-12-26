//! Primal feasibility certification for unbounded pure-LP rays, including shifted ray lifting
//! beyond simplex's finite box clamp.

use std::sync::Arc;

use milp_core::{clock, problem, proof};
use milp_model::lp_bridge::{basis, completion, direct, session};
use milp_model::policy;
use milp_presolve::record as presolve_record;
use milp_simplex::{policy as simplex_policy, solve as simplex_solve};

use super::helpers;
use crate::branch::state;
use crate::{self as search, root_cuts};

mod shifted;

fn build_error(err: problem::builder::Error) -> search::SearchError {
    search::SearchError::from(presolve_record::PresolveError::ModelBuild(err))
}

/// A zero-objective LP over some rows of the dispatched problem, deciding whether they admit a
/// point.
struct FeasibilityLp {
    problem: Arc<problem::Problem>,
    lp: session::LpSession,
    req: session::LpRequest,
}

impl FeasibilityLp {
    /// Closes `builder` with a zero objective and plans its solve within the dispatch allowance.
    fn new(
        dispatch: &super::Dispatch<'_>,
        mut builder: problem::builder::Builder,
        global_clock: &clock::GlobalClock,
    ) -> Result<Self, search::SearchError> {
        let zero_obj = builder.objective(Vec::new()).map_err(build_error)?;
        builder
            .level(problem::objective::Level::new(
                zero_obj,
                0_i128,
                None,
                problem::objective::HoldRule::Exact,
                None,
                problem::objective::Position::Last,
            ))
            .map_err(build_error)?;
        let problem = Arc::new(builder.build().map_err(build_error)?);
        let lowered = Arc::new(direct::lower_problem(&problem)?);
        let mut lp = session::LpSession::from_lowered(lowered, dispatch.mip_policy.lp_bridge);
        lp.set_execution(dispatch.execution.clone());
        let plan_rem = dispatch
            .allowance
            .cap
            .map(|_| dispatch.allowance.left(global_clock).sub_ticks());
        let mut req = root_cuts::purge::root_lp_request(
            dispatch.mip_policy,
            problem.constraints().len(),
            plan_rem,
        );
        req.pivots = policy::PositiveCount::const_new(u32::MAX);
        req.bound_mode = policy::BoundEvalMode::Direct;

        Ok(Self { problem, lp, req })
    }

    fn solve(
        &mut self,
        dispatch: &super::Dispatch<'_>,
        work_clock: &mut clock::DetClock,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<session::LpOutcome, search::SearchError> {
        let outcome = helpers::run_in_stop_frame(
            dispatch.mip_policy,
            global_clock,
            work_clock,
            |active_clk| self.lp.solve(self.req, dispatch.cancel, active_clk),
        )?;

        Ok(outcome)
    }

    fn vertex_confirmed(&self) -> bool {
        self.lp.last_vertex_confirmation() == simplex_solve::solution::VertexConfirmation::Confirmed
    }

    /// Returns `true` when the optimal vertex is confirmed and certifies exactly.
    fn vertex_certifies(
        &self,
        dispatch: &super::Dispatch<'_>,
        work_clock: &mut clock::DetClock,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<bool, search::SearchError> {
        if !self.vertex_confirmed() {
            return Ok(false);
        }
        let bundle = state::ProblemBundle::unreduced(Arc::clone(&self.problem))?;
        let status = helpers::certify_vertex(
            dispatch,
            &self.lp,
            &bundle.kernel_model,
            work_clock,
            global_clock,
        );

        Ok(matches!(
            status,
            completion::CompletionStatus::OptimalExact { .. }
        ))
    }

    /// Re-solves along the polish ladder until the LP is infeasible or its vertex is confirmed,
    /// starting from the outcome `out`. The inner error is the stop that ended the ladder.
    fn polish(
        &mut self,
        dispatch: &super::Dispatch<'_>,
        mut out: session::LpOutcome,
        work_clock: &mut clock::DetClock,
        global_clock: &mut clock::GlobalClock,
    ) -> Result<Result<session::LpOutcome, clock::StopReason>, search::SearchError> {
        let allowance = dispatch.allowance;
        let snapshot = self.lp.snapshot();
        for pass in simplex_policy::Polish::LADDER {
            if allowance.exhausted(global_clock) || dispatch.stop_reason(global_clock).is_some() {
                break;
            }
            if !self.lp.reseat(pass, Some(&snapshot))? {
                continue;
            }
            self.req.work =
                policy::DetBudget::from_sub_ticks(allowance.left(global_clock).sub_ticks().max(1));
            out = self.solve(dispatch, work_clock, global_clock)?;
            if let Some(reason) = dispatch.stop_reason(global_clock) {
                return Ok(Err(reason));
            }
            if matches!(out, session::LpOutcome::Infeasible { verified: true, .. }) {
                break;
            }
            if matches!(out, session::LpOutcome::Optimal { .. }) && self.vertex_confirmed() {
                break;
            }
        }

        Ok(Ok(out))
    }
}

/// Settles a level whose LP has the improving `ray`: unbounded once an exact feasible point the
/// ray improves from is known, infeasible when the rows admit none, and undecided between the two
/// otherwise.
pub(super) fn prove_primal_feasibility(
    dispatch: &super::Dispatch<'_>,
    saved_basis: Option<basis::BasisState>,
    ray: proof::Ray,
    work_clock: &mut clock::DetClock,
    global_clock: &mut clock::GlobalClock,
) -> Result<super::PureLpResult, search::SearchError> {
    let rows = linear_rows(dispatch.problem)?;
    let mut zero = FeasibilityLp::new(dispatch, rows, global_clock)?;
    let zero_level = zero
        .problem
        .objectives()
        .levels()
        .next()
        .map_or(dispatch.active_level, |(id, _)| id);

    let mut out = zero.solve(dispatch, work_clock, global_clock)?;
    if let Some(reason) = dispatch.stop_reason(global_clock) {
        return Ok(dispatch.stopped(reason, None, saved_basis, global_clock));
    }
    if matches!(out, session::LpOutcome::Optimal { .. })
        && !zero.vertex_certifies(dispatch, work_clock, global_clock)?
    {
        out = match zero.polish(dispatch, out, work_clock, global_clock)? {
            Ok(polished) => polished,
            Err(reason) => return Ok(dispatch.stopped(reason, None, saved_basis, global_clock)),
        };
    }
    if let Some(reason) = dispatch.stop_reason(global_clock) {
        return Ok(dispatch.stopped(reason, None, saved_basis, global_clock));
    }
    match out {
        session::LpOutcome::Infeasible { verified: true, .. } => {
            let status = search::SolveStatus::Infeasible;
            return Ok(dispatch.closed(status, None, saved_basis, global_clock));
        }
        session::LpOutcome::Optimal { .. } if zero.vertex_confirmed() => {
            let vertex = (&zero.lp, &zero.problem, zero_level.slot());
            match helpers::vertex_supports_ray(dispatch, vertex, &ray, work_clock, global_clock)? {
                Ok(true) => {
                    let status = search::SolveStatus::Unbounded;
                    return Ok(dispatch.closed(status, Some(ray), saved_basis, global_clock));
                }
                Ok(false) => {}
                Err(reason) => {
                    return Ok(dispatch.stopped(reason, None, saved_basis, global_clock));
                }
            }
        }
        _ => {
            if let Some(reason) = interrupted(&out).or_else(|| {
                clock::CancelToken::any_cancelled(dispatch.cancel)
                    .then_some(clock::StopReason::Cancelled)
            }) {
                return Ok(dispatch.stopped(reason, None, saved_basis, global_clock));
            }
        }
    }
    if let Some(shifted_res) = shifted::prove_feasibility_along_ray(
        dispatch,
        saved_basis.clone(),
        ray.clone(),
        work_clock,
        global_clock,
    )? {
        return Ok(shifted_res);
    }

    let status = search::SolveStatus::InfeasibleOrUnbounded;
    Ok(dispatch.closed(status, Some(ray), saved_basis, global_clock))
}

/// The columns and linear rows of `problem`, without its objectives.
fn linear_rows(
    problem: &problem::Problem,
) -> Result<problem::builder::Builder, search::SearchError> {
    let mut builder = problem::builder::Builder::new();
    for (_, col) in problem.columns().iter() {
        builder.add_column(*col).map_err(build_error)?;
    }
    for (_, con) in problem.constraints().iter() {
        if let Some(lin) = con.as_linear() {
            builder
                .add_linear_domain(lin.terms().to_vec(), lin.range(), con.origin())
                .map_err(build_error)?;
        }
    }

    Ok(builder)
}

/// Stop reason of an LP that ran out of budget or was cancelled.
fn interrupted(out: &session::LpOutcome) -> Option<clock::StopReason> {
    match out {
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Cancelled,
            ..
        } => Some(clock::StopReason::Cancelled),
        session::LpOutcome::Unsolved {
            cause: simplex_solve::Cause::Budget,
            ..
        } => Some(clock::StopReason::WorkLimit),
        _ => None,
    }
}
