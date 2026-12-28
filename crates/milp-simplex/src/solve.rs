//! Top-level exact-certified LP solve entrypoint and method dispatch.
//!
//! Dispatches across optional exact presolve, dual simplex, primal simplex, sifting,
//! and barrier + crossover. If presolve reduces a model whose solve yields an
//! uncertified [`LpOutcome::DualInfeasible`], the solver falls back to the unpresolved
//! model so primal-infeasible instances are never left uncertified.

use crate::barrier::{self, BarrierOutcome, BarrierPoint};
use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::{LpOutcome, PhaseOutcome};
use crate::policy::{Method, PresolveMode, SimplexPolicy};
use crate::{crossover, dual, presolve, primal, sifting};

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
        PresolveMode::Off => {
            let mut core = SimplexCore::new(model, policy)?;
            solve_core(model, &mut core, control)
        }
        PresolveMode::Auto => match presolve::run(model, control)? {
            presolve::Outcome::Reduced(reduced) => {
                let (reduced_model, _postsolve) = reduced.into_parts();
                let mut core = SimplexCore::new(&reduced_model, policy)?;
                solve_core(&reduced_model, &mut core, control)
            }
            presolve::Outcome::Optimal(cert) => Ok(LpOutcome::Optimal(cert)),
            presolve::Outcome::Infeasible(cert) => Ok(LpOutcome::Infeasible(cert)),
            presolve::Outcome::Unbounded(cert) => Ok(LpOutcome::Unbounded(cert)),
            presolve::Outcome::Stopped(stop) => Ok(LpOutcome::Stopped(stop)),
        },
    }
}

/// Dispatches a solve directly against the active working bounds in `core.state()`.
pub(crate) fn solve_core(
    model: &Model,
    core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let phase = match core.policy().method() {
        Method::Auto | Method::Dual => dual::solve_dual(model, core, control)?,
        Method::Primal => primal::solve_primal(model, core, control)?,
        Method::Sifting => sifting::solve_sifting(model, core, control)?,
        Method::Barrier => match barrier::solve_barrier(model, core.policy(), control)? {
            BarrierOutcome::Optimal(point) => {
                let BarrierPoint {
                    primal: _,
                    dual: _,
                    reduced_costs: _,
                } = &point;
                crossover::crossover(model, &point, core, control)?
            }
            BarrierOutcome::PrimalInfeasible | BarrierOutcome::DualInfeasible => {
                dual::solve_dual(model, core, control)?
            }
            BarrierOutcome::Stopped(stop) => return Ok(LpOutcome::Stopped(stop)),
            BarrierOutcome::NumericalLimit => PhaseOutcome::NumericalLimit,
        },
    };
    match phase {
        PhaseOutcome::Stopped(stop) => Ok(LpOutcome::Stopped(stop)),
        PhaseOutcome::Optimal => Err(Error::NumericalFailure {
            stage: "certify_optimal_pending",
        }),
        PhaseOutcome::PrimalInfeasible { farkas: _ } => Err(Error::NumericalFailure {
            stage: "certify_farkas_pending",
        }),
        PhaseOutcome::DualInfeasible { ray: _ } => Ok(LpOutcome::DualInfeasible),
        PhaseOutcome::NumericalLimit => Err(Error::NumericalFailure {
            stage: "lp_solve_pending",
        }),
    }
}
