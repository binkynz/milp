//! Top-level exact-certified LP solve entrypoint, pre-allocation dispatch, concurrent race,
//! and warm recovery ladder.
//!
//! Every terminal optimal, infeasible, or unbounded claim is verified in exact arithmetic
//! before returning.

mod certify;
mod concurrent;
mod dispatch;
mod recovery;

use std::sync::Arc;

use milp_core::exec::Execution;

#[cfg(test)]
pub(crate) fn test_reconstruct_f64(
    value: f64,
    max_denom: i64,
    tol: f64,
) -> Option<milp_exact::value::Value> {
    self::certify::Certifier::reconstruct_f64(value, max_denom, tol)
}
use self::certify::{PhaseResolution, certify_phase_outcome};
use self::dispatch::{DispatchPlan, Dispatcher};
use self::recovery::{RecoveryStart, recover_post_presolve, recover_warm};

/// Borrowed immutable view, scaling, pre-scaled LP, and policy for a warm recovery attempt.
#[derive(Clone, Copy)]
pub(crate) struct WarmContext<'a> {
    pub(crate) view: WorkingView<'a>,
    pub(crate) scaling: &'a Scaling,
    pub(crate) lp: &'a ScaledLp,
    pub(crate) policy: &'a SimplexPolicy,
}
use crate::counter::RunControl;
use crate::engine::barrier::{self, BarrierOutcome};
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::kernel::SolveEnv;
use crate::engine::phase::PhaseOutcome;
use crate::engine::scale::Scaling;
use crate::engine::state::{Basis, EngineState, Iterate, ScaledCosts, SimplexWorkspace, crash};
use crate::engine::{crossover, dual, presolve, primal, sifting};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::{EngineKind, PresolveMode, SimplexPolicy};

/// Owned simplex working state handed between primary solve and warm recovery rungs.
pub(crate) struct EngineCheckpoint {
    pub(crate) state: EngineState,
    pub(crate) costs: ScaledCosts,
}

/// Solves `model` under `policy` and execution mode `exec`, returning an exact-certified
/// [`LpOutcome`].
///
/// # Errors
///
/// Returns [`Error`] on invalid policy construction, capacity overflow, numerical breakdown
/// after exhausting recovery, exact arithmetic overflow (when `bigint` is disabled), or
/// internal invariant violations.
pub fn solve(
    model: &Model,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(LpOutcome::Stopped(stop));
    }
    match policy.presolve() {
        PresolveMode::Off => solve_unpresolved(model, policy, exec, control),
        PresolveMode::Auto => solve_presolved(model, policy, exec, control),
    }
}

/// Solves an active [`WorkingView`] in-place using a warm [`Session`](crate::Session) checkpoint.
pub(crate) fn solve_session_view(
    ctx: WarmContext<'_>,
    exec: &Execution,
    cp: &mut EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(LpOutcome::Stopped(stop));
    }
    let warm_feasible =
        if cp.state.basis.has_factor() || !cp.state.basis.partition().is_all_logical() {
            Some(
                cp.state
                    .iterate
                    .is_primal_feasible(ctx.lp, ctx.policy.numerics())?,
            )
        } else {
            None
        };
    let plan = Dispatcher::select(ctx.view.model(), ctx.policy, exec, warm_feasible);
    let primary = match plan {
        DispatchPlan::Single(kind) => kind,
        DispatchPlan::Concurrent => {
            let overlay = ctx
                .view
                .overlay()
                .filter(|bounds| !bounds.is_empty())
                .cloned()
                .map(Arc::new);
            let model = Arc::new(ctx.view.model().clone());
            let scaling = Arc::new(ctx.scaling.clone());
            let lp = Arc::new(ctx.lp.clone());
            return concurrent::solve_concurrent(
                concurrent::RaceInput {
                    model: &model,
                    overlay: overlay.as_ref(),
                    scaling: &scaling,
                    lp: &lp,
                },
                *ctx.policy,
                exec,
                control,
            );
        }
    };
    run_engine_with_recovery(primary, ctx, cp, ws, control)
}

fn solve_presolved(
    model: &Model,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    match presolve::run(model, control)? {
        presolve::Outcome::Reduced(reduced) => {
            let (reduced_model, postsolve) = reduced.into_parts();
            let (outcome, reduced_cp) =
                solve_reduced(&reduced_model, &postsolve, model, policy, exec, control)?;
            match outcome {
                Ok(LpOutcome::DualInfeasible)
                | Err(
                    Error::NumericalFailure { .. }
                    | Error::InvalidCertificate { .. }
                    | Error::SingularBasis { .. },
                ) => {
                    if let Some(stop) = control.stop_reason() {
                        Ok(LpOutcome::Stopped(stop))
                    } else if let Some(cp) = reduced_cp {
                        recover_post_presolve(model, &postsolve, &cp, policy, control)
                    } else {
                        solve_unpresolved(model, policy, exec, control)
                    }
                }
                other => other,
            }
        }
        presolve::Outcome::Optimal(cert) => Ok(LpOutcome::Optimal(cert)),
        presolve::Outcome::Infeasible(cert) => Ok(LpOutcome::Infeasible(cert)),
        presolve::Outcome::Unbounded(cert) => Ok(LpOutcome::Unbounded(cert)),
        presolve::Outcome::Stopped(stop) => Ok(LpOutcome::Stopped(stop)),
    }
}

fn solve_reduced(
    reduced_model: &Model,
    postsolve: &presolve::Postsolve,
    original: &Model,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<(Result<LpOutcome, Error>, Option<EngineCheckpoint>), Error> {
    let view = WorkingView::from_model(reduced_model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = ScaledLp::from_view(view, &scaling, policy.numerics())?;
    let plan = Dispatcher::select(reduced_model, &policy, exec, None);
    if matches!(plan, DispatchPlan::Concurrent) {
        let model_arc = Arc::new(reduced_model.clone());
        let scaling_arc = Arc::new(scaling);
        let lp_arc = Arc::new(lp);
        let (solved, cp) = concurrent::solve_concurrent_with_checkpoint(
            concurrent::RaceInput {
                model: &model_arc,
                overlay: None,
                scaling: &scaling_arc,
                lp: &lp_arc,
            },
            policy,
            exec,
            control,
        )?;
        let lifted = match solved {
            Ok(outcome) => lift_outcome(original, postsolve, outcome),
            Err(err) => Err(err),
        };
        return Ok((lifted, cp));
    }
    let DispatchPlan::Single(engine) = plan else {
        return Ok((Ok(LpOutcome::DualInfeasible), None));
    };
    let (solved, cp) =
        run_single_cold_with_checkpoint(view, &scaling, &lp, policy, engine, control)?;
    let lifted = match solved {
        Ok(outcome) => lift_outcome(original, postsolve, outcome),
        Err(err) => Err(err),
    };
    Ok((lifted, Some(cp)))
}

fn lift_outcome(
    original: &Model,
    postsolve: &presolve::Postsolve,
    outcome: LpOutcome,
) -> Result<LpOutcome, Error> {
    match outcome {
        LpOutcome::Optimal(cert) => postsolve
            .recover_optimal(original, &cert)
            .map(LpOutcome::Optimal),
        LpOutcome::Infeasible(cert) => postsolve
            .recover_infeasible(original, &cert)
            .map(LpOutcome::Infeasible),
        LpOutcome::Unbounded(cert) => postsolve
            .recover_unbounded(original, &cert)
            .map(LpOutcome::Unbounded),
        other @ (LpOutcome::DualInfeasible | LpOutcome::Stopped(_)) => Ok(other),
    }
}

fn solve_unpresolved(
    model: &Model,
    policy: SimplexPolicy,
    exec: &Execution,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let view = WorkingView::from_model(model);
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = ScaledLp::from_view(view, &scaling, policy.numerics())?;
    let plan = Dispatcher::select(model, &policy, exec, None);
    match plan {
        DispatchPlan::Concurrent => {
            let model_arc = Arc::new(model.clone());
            let scaling_arc = Arc::new(scaling);
            let lp_arc = Arc::new(lp);
            concurrent::solve_concurrent(
                concurrent::RaceInput {
                    model: &model_arc,
                    overlay: None,
                    scaling: &scaling_arc,
                    lp: &lp_arc,
                },
                policy,
                exec,
                control,
            )
        }
        DispatchPlan::Single(engine) => {
            run_single_cold(view, &scaling, &lp, policy, engine, control)
        }
    }
}

/// Builds a cold-start basis using triangular crash for simplex engines, falling back
/// cleanly to the all-logical basis if the crash basis factorizes singular.
pub(super) fn initial_cold_basis(
    view: WorkingView<'_>,
    lp: &ScaledLp,
    policy: &SimplexPolicy,
    engine: EngineKind,
    control: &mut RunControl<'_>,
) -> Result<Basis, Error> {
    let mode = match engine {
        EngineKind::Dual | EngineKind::Sifting => crash::CrashMode::Dual,
        EngineKind::Primal => crash::CrashMode::Primal,
        EngineKind::Barrier => return Basis::new_logical(view, policy.numerics()),
    };
    let partition = crash::build_basis(lp, mode, control)?;
    if partition.is_all_logical() {
        return Ok(Basis::from_partition(partition, policy.numerics()));
    }
    let mut basis = Basis::from_partition(partition, policy.numerics());
    match basis.refactorize_scaled(lp, policy.numerics(), control) {
        Ok(()) => Ok(basis),
        Err(Error::SingularBasis { .. } | Error::NumericalFailure { .. }) => {
            Basis::new_logical(view, policy.numerics())
        }
        Err(err) => Err(err),
    }
}

pub(super) fn run_single_cold_with_checkpoint(
    view: WorkingView<'_>,
    scaling: &Scaling,
    lp: &ScaledLp,
    policy: SimplexPolicy,
    engine: EngineKind,
    control: &mut RunControl<'_>,
) -> Result<(Result<LpOutcome, Error>, EngineCheckpoint), Error> {
    let costs = ScaledCosts::from_model(view.model(), scaling)?;
    let basis = initial_cold_basis(view, lp, &policy, engine, control)?;
    let iterate = Iterate::initialize(view, scaling, basis.partition(), &costs)?;
    let mut workspace = SimplexWorkspace::for_model(view.model())?;
    let mut cp = EngineCheckpoint {
        state: EngineState { basis, iterate },
        costs,
    };
    let result = run_engine_with_recovery(
        engine,
        WarmContext {
            view,
            scaling,
            lp,
            policy: &policy,
        },
        &mut cp,
        &mut workspace,
        control,
    );
    Ok((result, cp))
}

pub(super) fn run_single_cold(
    view: WorkingView<'_>,
    scaling: &Scaling,
    lp: &ScaledLp,
    policy: SimplexPolicy,
    engine: EngineKind,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    run_single_cold_with_checkpoint(view, scaling, lp, policy, engine, control)?.0
}

fn run_engine_with_recovery(
    engine: EngineKind,
    ctx: WarmContext<'_>,
    cp: &mut EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let phase = run_engine(engine, ctx, cp, ws, control)?;
    match certify_phase_outcome(
        ctx.view,
        ctx.scaling,
        &cp.state.basis,
        &cp.state.iterate,
        phase,
        control,
    )? {
        PhaseResolution::Done(outcome) => Ok(outcome),
        PhaseResolution::ExactOverflow => Err(Error::ExactOverflow),
        PhaseResolution::DualInfeasibleUncertified => {
            recover_warm(ctx, RecoveryStart::dual_infeasible(engine), cp, ws, control)
        }
        PhaseResolution::OptimalCertFailed => recover_warm(
            ctx,
            RecoveryStart::optimal_cert_failure(engine),
            cp,
            ws,
            control,
        ),
        PhaseResolution::Retry => {
            recover_warm(ctx, RecoveryStart::breakdown(engine), cp, ws, control)
        }
    }
}

pub(super) fn run_engine(
    engine: EngineKind,
    ctx: WarmContext<'_>,
    cp: &mut EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    let env = SolveEnv::new(
        ctx.view,
        ctx.scaling,
        ctx.lp,
        ctx.policy.numerics(),
        ctx.policy.pricing(),
        &cp.costs,
    );
    match engine {
        EngineKind::Dual => dual::solve_dual(env, &mut cp.state, ws, control),
        EngineKind::Primal => primal::solve_primal(env, &mut cp.state, ws, control),
        EngineKind::Sifting => sifting::solve_sifting(env, &mut cp.state, ws, control),
        EngineKind::Barrier => {
            match barrier::solve_barrier(ctx.view, ctx.scaling, ctx.policy.numerics(), control)? {
                BarrierOutcome::Optimal(point) => {
                    crossover::crossover(env, &point, &mut cp.state, ws, control)
                }
                BarrierOutcome::Stopped(stop) => Ok(PhaseOutcome::Stopped(stop)),
                BarrierOutcome::PrimalInfeasible
                | BarrierOutcome::DualInfeasible
                | BarrierOutcome::NumericalLimit => Ok(PhaseOutcome::NumericalLimit),
            }
        }
    }
}

#[cfg(test)]
mod tests;
