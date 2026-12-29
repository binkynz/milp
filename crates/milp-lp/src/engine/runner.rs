//! Single-engine simplex and barrier-with-crossover execution runners returning
//! [`SolveOutcome`] with accurate [`ExecutedEngine`] tags and exact certification.

use milp_core::clock::RunControl;

use super::dispatch::{ActiveRefs, EngineChoice, ExecutedEngine, SimplexEngine, SolveOutcome};
use super::recovery::{ProblemFrame, RecoveryRunner, RecoveryStart, RecoveryTrigger};
use super::warm::WarmEngine;
use crate::barrier::{BarrierOutcome, BarrierPoint};
use crate::cert::LpOutcome;
use crate::certify::{CertResolution, Certifier};
use crate::crossover::{Crossover, CrossoverCleanup};
use crate::error::Error;
use crate::lp::EngineOutcome;
use crate::policy::Policy;
use crate::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};

impl ActiveRefs<'_> {
    /// Executes a single engine choice (`Dual`, `Primal`, or `Barrier`) over `self`.
    pub(super) fn run_choice(
        self,
        choice: EngineChoice,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        match choice {
            EngineChoice::Dual => self.run_single(warm, ws, policy, SimplexEngine::Dual, control),
            EngineChoice::Primal => {
                self.run_single(warm, ws, policy, SimplexEngine::Primal, control)
            }
            EngineChoice::Barrier => self.run_barrier(warm, ws, policy, control),
        }
    }

    /// Runs one simplex engine with optional crash basis, exact certification, and warm recovery.
    pub(super) fn run_single(
        self,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        engine: SimplexEngine,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        if let Err(err) = warm.maybe_apply_crash(engine, self.lp, control) {
            if let Error::LimitReached(kind) = err {
                return Ok(SolveOutcome::new(
                    LpOutcome::stopped(kind, None, None),
                    engine.executed_tag(),
                ));
            }
            return Err(err);
        }
        let ctx = SolveContext::new(self.lp, self.view, policy)
            .with_cost_exp(self.core.scaling().signed_cost_exp());
        let phase = warm.run(engine, ctx, ws, control)?;
        let frame = ProblemFrame {
            ctx,
            scaling: self.core.scaling(),
        };
        match Certifier::new(self.view, self.core.scaling(), warm.cert_input())
            .certify(phase, control)?
        {
            CertResolution::Done(outcome) => Ok(SolveOutcome::new(outcome, engine.executed_tag())),
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed => {
                RecoveryRunner::new(frame, warm, ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::OptimalCertFailed,
                })
            }
            CertResolution::DualInfeasibleUncertified => {
                RecoveryRunner::new(frame, warm, ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::DualInfeasibleUncertified,
                })
            }
            CertResolution::Breakdown(stage) => {
                RecoveryRunner::new(frame, warm, ws, control).run(RecoveryStart {
                    engine,
                    trigger: RecoveryTrigger::Breakdown(stage),
                })
            }
        }
    }

    /// Runs `BarrierPoint::solve -> crossover -> cleanup simplex -> Certifier::certify`, using
    /// ray-only certification for barrier infeasibility/unboundedness and falling back cleanly to
    /// dual simplex on breakdown or uncertified outcomes.
    pub(crate) fn run_barrier(
        self,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        let barrier_outcome = BarrierPoint::solve(self.lp, policy, control)?;
        match barrier_outcome {
            BarrierOutcome::Solved(point) => {
                let ctx = SolveContext::new(self.lp, self.view, policy)
                    .with_cost_exp(self.core.scaling().signed_cost_exp());
                let (state, xover) = Crossover::from_barrier(ctx, &point, ws, control)?;
                match xover {
                    EngineOutcome::Solved(cleanup) => {
                        warm.install_engine(state);
                        let engine = match cleanup {
                            CrossoverCleanup::Primal => SimplexEngine::Primal,
                            CrossoverCleanup::Dual => SimplexEngine::Dual,
                        };
                        self.run_single(warm, ws, policy, engine, control)
                    }
                    EngineOutcome::Stopped(kind) => Ok(SolveOutcome::new(
                        LpOutcome::stopped(kind, None, None),
                        ExecutedEngine::Barrier,
                    )),
                    EngineOutcome::Breakdown(_)
                    | EngineOutcome::PrimalInfeasible { .. }
                    | EngineOutcome::DualInfeasible { .. } => {
                        self.run_single(warm, ws, policy, SimplexEngine::Dual, control)
                    }
                }
            }
            BarrierOutcome::PrimalInfeasible { ray_hint } => self.certify_barrier_or_fallback(
                warm,
                ws,
                policy,
                PhaseOutcome::PrimalInfeasible { ray_hint },
                control,
            ),
            BarrierOutcome::DualInfeasible { ray_hint } => self.certify_barrier_or_fallback(
                warm,
                ws,
                policy,
                PhaseOutcome::DualInfeasible { ray_hint },
                control,
            ),
            BarrierOutcome::Stopped(kind) => Ok(SolveOutcome::new(
                LpOutcome::stopped(kind, None, None),
                ExecutedEngine::Barrier,
            )),
            BarrierOutcome::Breakdown(_) => {
                self.run_single(warm, ws, policy, SimplexEngine::Dual, control)
            }
        }
    }

    fn certify_barrier_or_fallback(
        self,
        warm: &mut WarmEngine,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        phase: PhaseOutcome,
        control: &mut RunControl<'_>,
    ) -> Result<SolveOutcome, Error> {
        match Certifier::ray_only(self.view, self.core.scaling()).certify(phase, control)? {
            CertResolution::Done(outcome) => {
                Ok(SolveOutcome::new(outcome, ExecutedEngine::Barrier))
            }
            CertResolution::ExactOverflow => Err(Error::ExactOverflow),
            CertResolution::OptimalCertFailed
            | CertResolution::DualInfeasibleUncertified
            | CertResolution::Breakdown(_) => {
                self.run_single(warm, ws, policy, SimplexEngine::Dual, control)
            }
        }
    }
}
