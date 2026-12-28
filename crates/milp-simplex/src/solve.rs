//! Top-level exact-certified LP solve entrypoint, method dispatch, and fallbacks.
//!
//! Dispatches across optional exact presolve, dual simplex, primal simplex, sifting,
//! and barrier + crossover. Every terminal claim is verified in exact 384-bit [`Value`]
//! arithmetic before returning. If presolve reduces a model whose solve yields an
//! uncertified [`LpOutcome::DualInfeasible`], certification failure, or numerical
//! breakdown, the solver falls back to the unpresolved model.

#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod certify;
#[expect(
    clippy::redundant_pub_crate,
    reason = "non-public module cannot use pub items under unreachable_pub"
)]
mod dispatch;
mod exact_lu;

use milp_core::index::IndexVec;
use milp_exact::value::Value;

#[cfg(test)]
pub(crate) use self::certify::Certifier as TestCertifier;
use self::certify::{Certifier, CertifyResult};
use self::dispatch::Dispatcher;
pub(crate) use self::dispatch::SolveContext;
use crate::barrier::{self, BarrierOutcome};
use crate::basis::SimplexCore;
use crate::cert::{FarkasCertificate, OptimalityCertificate, UnboundedRayCertificate};
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::outcome::{LpOutcome, PhaseOutcome};
use crate::policy::{Method, PresolveMode, SimplexPolicy};
use crate::slot::Var;
use crate::{crossover, dual, presolve, primal, sifting};

/// Internal certified outcome carrying the feasible base point needed for unbounded postsolve.
enum CertifiedOutcome {
    Optimal(OptimalityCertificate),
    Infeasible(FarkasCertificate),
    Unbounded {
        cert: UnboundedRayCertificate,
        base: IndexVec<Var, Value>,
    },
    DualInfeasible,
    Stopped(StopKind),
}

impl CertifiedOutcome {
    fn into_lp_outcome(self) -> LpOutcome {
        match self {
            CertifiedOutcome::Optimal(cert) => LpOutcome::Optimal(cert),
            CertifiedOutcome::Infeasible(cert) => LpOutcome::Infeasible(cert),
            CertifiedOutcome::Unbounded { cert, .. } => LpOutcome::Unbounded(cert),
            CertifiedOutcome::DualInfeasible => LpOutcome::DualInfeasible,
            CertifiedOutcome::Stopped(stop) => LpOutcome::Stopped(stop),
        }
    }
}

/// Solves `model` under `policy` and returns an exact-certified [`LpOutcome`].
///
/// # Errors
///
/// Returns [`Error`] on invalid policy, capacity overflow, numerical breakdown, or
/// internal invariant violations.
pub fn solve(
    model: &Model,
    policy: SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    policy.validate()?;
    match policy.presolve() {
        PresolveMode::Off => solve_unpresolved(model, policy, control),
        PresolveMode::Auto => {
            let mut scoped = control.child_with_iteration_limit(policy.max_iterations());
            let result = solve_presolved(model, policy, &mut scoped);
            let tallies = scoped.finish();
            control.merge_tallies(&tallies);
            result
        }
    }
}

fn solve_presolved(
    model: &Model,
    policy: SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let presolve_outcome = presolve::run(model, control)?;
    match presolve_outcome {
        presolve::Outcome::Reduced(reduced) => {
            let (reduced_model, postsolve) = reduced.into_parts();
            let recovered =
                solve_reduced_and_recover(model, &reduced_model, &postsolve, policy, control);
            match recovered {
                Ok(LpOutcome::DualInfeasible)
                | Err(
                    Error::NumericalFailure { .. }
                    | Error::InvalidCertificate { .. }
                    | Error::SingularBasis { .. },
                ) => {
                    if let Some(stop) = control.stop_reason() {
                        Ok(LpOutcome::Stopped(stop))
                    } else {
                        solve_unpresolved(model, policy, control)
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

/// Dispatches and certifies a solve directly against the active working bounds in `core`.
pub(crate) fn solve_core(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
    context: SolveContext,
) -> Result<LpOutcome, Error> {
    solve_core_certified(model, core, control, context).map(CertifiedOutcome::into_lp_outcome)
}

fn solve_unpresolved(
    model: &Model,
    policy: SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let mut core = SimplexCore::new(model, policy)?;
    solve_core(model, &mut core, control, SolveContext::Fresh)
}

fn solve_reduced_and_recover(
    original: &Model,
    reduced_model: &Model,
    postsolve: &presolve::Postsolve,
    policy: SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let mut core = SimplexCore::new(reduced_model, policy)?;
    let outcome = solve_core_certified(reduced_model, &mut core, control, SolveContext::Fresh)?;
    match outcome {
        CertifiedOutcome::Optimal(cert) => postsolve
            .recover_optimal(original, &cert)
            .map(LpOutcome::Optimal),
        CertifiedOutcome::Infeasible(cert) => postsolve
            .recover_infeasible(original, &cert)
            .map(LpOutcome::Infeasible),
        CertifiedOutcome::Unbounded { cert, base } => postsolve
            .recover_unbounded(original, &base, &cert)
            .map(LpOutcome::Unbounded),
        CertifiedOutcome::DualInfeasible => Ok(LpOutcome::DualInfeasible),
        CertifiedOutcome::Stopped(stop) => Ok(LpOutcome::Stopped(stop)),
    }
}

/// Runs primary engine plus fallback ladder under a scoped iteration cap, merging tallies
/// on both `Ok` and `Err` paths.
fn solve_core_certified(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
    context: SolveContext,
) -> Result<CertifiedOutcome, Error> {
    let iter_limit = core.policy().max_iterations();
    let mut child = control.child_with_iteration_limit(iter_limit);
    let result = solve_with_fallbacks(model, core, &mut child, context);
    let tallies = child.finish();
    control.merge_tallies(&tallies);
    result
}

fn solve_with_fallbacks(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
    context: SolveContext,
) -> Result<CertifiedOutcome, Error> {
    let primary = Dispatcher::choose(model, core, context);
    let certifier = Certifier::new(model);
    let mut saw_dual_infeasible = false;
    let mut saw_breakdown = false;

    let phase = run_method(primary, model, core, control)?;
    match certify_phase(&certifier, core, phase, control)? {
        PhaseResolution::Done(outcome) => return Ok(outcome),
        PhaseResolution::DualInfeasibleUncertified => saw_dual_infeasible = true,
        PhaseResolution::Retry => saw_breakdown = true,
    }

    let base_policy = *core.policy();
    for &attempt in Dispatcher::fallbacks(primary) {
        if let Some(stop) = control.stop_reason() {
            return Ok(CertifiedOutcome::Stopped(stop));
        }
        let Some(policy) = Dispatcher::fallback_policy(&base_policy, attempt)? else {
            continue;
        };
        let mut fallback_core = SimplexCore::new(model, policy)?;
        let phase = run_method(attempt.method, model, &mut fallback_core, control)?;
        match certify_phase(&certifier, &fallback_core, phase, control)? {
            PhaseResolution::Done(outcome) => {
                if !matches!(outcome, CertifiedOutcome::Stopped(_)) {
                    core.install_fallback(fallback_core)?;
                }
                return Ok(outcome);
            }
            PhaseResolution::DualInfeasibleUncertified => saw_dual_infeasible = true,
            PhaseResolution::Retry => saw_breakdown = true,
        }
    }

    if let Some(stop) = control.stop_reason() {
        Ok(CertifiedOutcome::Stopped(stop))
    } else if saw_dual_infeasible && !saw_breakdown {
        Ok(CertifiedOutcome::DualInfeasible)
    } else {
        Err(Error::NumericalFailure {
            stage: "lp_certification",
        })
    }
}

enum PhaseResolution {
    Done(CertifiedOutcome),
    DualInfeasibleUncertified,
    Retry,
}

fn certify_phase(
    certifier: &Certifier<'_>,
    core: &SimplexCore,
    phase: PhaseOutcome,
    control: &mut RunControl<'_>,
) -> Result<PhaseResolution, Error> {
    match phase {
        PhaseOutcome::Stopped(stop) => Ok(PhaseResolution::Done(CertifiedOutcome::Stopped(stop))),
        PhaseOutcome::Optimal => match certifier.certify_optimal(core, control)? {
            CertifyResult::Certified(cert) => {
                Ok(PhaseResolution::Done(CertifiedOutcome::Optimal(cert)))
            }
            CertifyResult::Stopped(stop) => {
                Ok(PhaseResolution::Done(CertifiedOutcome::Stopped(stop)))
            }
            CertifyResult::Failed => Ok(PhaseResolution::Retry),
        },
        PhaseOutcome::PrimalInfeasible { farkas } => {
            match certifier.certify_infeasible(core, &farkas, control)? {
                CertifyResult::Certified(cert) => {
                    Ok(PhaseResolution::Done(CertifiedOutcome::Infeasible(cert)))
                }
                CertifyResult::Stopped(stop) => {
                    Ok(PhaseResolution::Done(CertifiedOutcome::Stopped(stop)))
                }
                CertifyResult::Failed => Ok(PhaseResolution::Retry),
            }
        }
        PhaseOutcome::DualInfeasible { ray } => {
            match certifier.certify_unbounded(core, &ray, control)? {
                CertifyResult::Certified(proof) => {
                    Ok(PhaseResolution::Done(CertifiedOutcome::Unbounded {
                        cert: proof.cert,
                        base: proof.base,
                    }))
                }
                CertifyResult::Stopped(stop) => {
                    Ok(PhaseResolution::Done(CertifiedOutcome::Stopped(stop)))
                }
                CertifyResult::Failed => Ok(PhaseResolution::DualInfeasibleUncertified),
            }
        }
        PhaseOutcome::NumericalLimit => Ok(PhaseResolution::Retry),
    }
}

fn run_method(
    method: Method,
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    match method {
        Method::Auto | Method::Dual => dual::solve_dual(model, core, control),
        Method::Primal => primal::solve_primal(model, core, control),
        Method::Sifting => sifting::solve_sifting(model, core, control),
        Method::Barrier => match barrier::solve_barrier(model, core.policy(), control)? {
            BarrierOutcome::Optimal(point) => crossover::crossover(model, &point, core, control),
            BarrierOutcome::Stopped(stop) => Ok(PhaseOutcome::Stopped(stop)),
            BarrierOutcome::PrimalInfeasible
            | BarrierOutcome::DualInfeasible
            | BarrierOutcome::NumericalLimit => Ok(PhaseOutcome::NumericalLimit),
        },
    }
}

#[cfg(test)]
mod tests;
