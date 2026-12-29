//! Barrier-then-crossover orchestration for [`super::Session`] with strict exact certification
//! and clean simplex fallback whenever barrier breaks down, stops uncertified, or fails proof
//! verification.

use milp_core::index::IndexVec;

use super::certify::{CertResolution, certify_phase_outcome};
use super::dispatch::SimplexEngine;
use super::{LpOutcome, Session};
use crate::barrier::solve_barrier;
use crate::lp::WorkingView;
use crate::simplex::{
    CrossoverCleanup, CrossoverOutcome, PhaseOutcome, SolveContext, crossover_from_barrier,
};
use crate::types::{BarrierOutcome, Error, RunControl};

/// Executes `solve_barrier -> crossover -> cleanup simplex -> certify_phase_outcome`,
/// falling back cleanly to dual simplex on breakdown or uncertified outcomes.
///
/// # Errors
///
/// Propagates non-recoverable structural errors or [`Error::NumericalFailure`] when recovery
/// exhausts.
pub(super) fn solve_with_barrier(
    session: &mut Session,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let barrier_outcome = solve_barrier(&session.active_lp, &session.policy, control)?;
    match barrier_outcome {
        BarrierOutcome::Converged(point) => {
            let ext_bounds = session.active_bounds_overlay()?;
            let view = WorkingView::from_parts(
                session.active_core.model(),
                ext_bounds.as_ref(),
                session.deltas.obj_override.as_ref().map(IndexVec::as_slice),
            );
            let ctx = SolveContext::new(&session.active_lp, view, &session.policy)
                .with_cost_exp(session.active_core.scaling().cost_exp());
            let (state, xover) = crossover_from_barrier(ctx, &point, &mut session.ws, control)?;
            match xover {
                CrossoverOutcome::Ready(cleanup) => {
                    session.state = state;
                    session.dual_weights.invalidate();
                    session.primal_weights.invalidate();
                    let engine = match cleanup {
                        CrossoverCleanup::Primal => SimplexEngine::Primal,
                        CrossoverCleanup::Dual => SimplexEngine::Dual,
                    };
                    session.solve_single(engine, control)
                }
                CrossoverOutcome::Stopped(kind) => Ok(LpOutcome::Stopped {
                    kind,
                    dual_bound: None,
                    primal: None,
                }),
                CrossoverOutcome::Breakdown(_) => {
                    session.solve_single(SimplexEngine::Dual, control)
                }
            }
        }
        BarrierOutcome::PrimalInfeasible { ray_hint } => certify_or_fallback(
            session,
            PhaseOutcome::PrimalInfeasible { ray_hint },
            control,
        ),
        BarrierOutcome::DualInfeasible { ray_hint } => {
            certify_or_fallback(session, PhaseOutcome::DualInfeasible { ray_hint }, control)
        }
        BarrierOutcome::Stopped(kind) => Ok(LpOutcome::Stopped {
            kind,
            dual_bound: None,
            primal: None,
        }),
        BarrierOutcome::Breakdown(_) => session.solve_single(SimplexEngine::Dual, control),
    }
}

fn certify_or_fallback(
    session: &mut Session,
    phase: PhaseOutcome,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let ext_bounds = session.active_bounds_overlay()?;
    let view = WorkingView::from_parts(
        session.active_core.model(),
        ext_bounds.as_ref(),
        session.deltas.obj_override.as_ref().map(IndexVec::as_slice),
    );
    match certify_phase_outcome(
        view,
        session.active_core.scaling(),
        &session.state,
        phase,
        control,
    )? {
        CertResolution::Done(outcome) => Ok(outcome),
        CertResolution::ExactOverflow => Err(Error::ExactOverflow),
        CertResolution::OptimalCertFailed
        | CertResolution::DualInfeasibleUncertified
        | CertResolution::Breakdown(_) => session.solve_single(SimplexEngine::Dual, control),
    }
}
