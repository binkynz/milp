//! Declarative warm recovery ladder for certification failures, uncertified dual infeasibility,
//! and numerical breakdowns using [`ProblemFrame`] and [`RecoveryRunner`].

use milp_core::units::FiniteF64;

use super::LpOutcome;
use super::certify::{CertResolution, certify_phase_outcome};
use super::dispatch::SimplexEngine;
use super::recovery_diag::diagnose_scaling_mismatch;
use super::warm::WarmEngine;
use crate::basis::{Basis, FactorPrecision, Partition};
use crate::lp::{ScaledLp, Scaling};
use crate::simplex::{SimplexWorkspace, SolveContext};
use crate::types::{Error, Policy, RunControl, Stage};

const DUAL_TOL_TIGHT: FiniteF64 = match FiniteF64::new(1e-9) {
    Ok(v) => v,
    Err(_) => panic!("valid finite f64"),
};
const DUAL_TOL_ULTRA_TIGHT: FiniteF64 = match FiniteF64::new(1e-12) {
    Ok(v) => v,
    Err(_) => panic!("valid finite f64"),
};
const MARKOWITZ_MID: FiniteF64 = match FiniteF64::new(0.5) {
    Ok(v) => v,
    Err(_) => panic!("valid finite f64"),
};
const MARKOWITZ_HIGH: FiniteF64 = match FiniteF64::new(0.9) {
    Ok(v) => v,
    Err(_) => panic!("valid finite f64"),
};

/// Single declarative recovery action executed while preserving the active basis partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecoveryRung {
    /// Tighten `dual_tol` (keeping `primal_tol` and equilibrated scaling intact) and re-solve.
    TightenDualTol(FiniteF64),
    /// Refactorize and re-solve with a tighter Markowitz threshold factor.
    EscalateMarkowitz(FiniteF64),
    /// Enable portable double-double iterative refinement while preserving the warm partition.
    EscalatePrecisionDd,
    /// Polish the current warm partition in unscaled (`Scaling::identity`) space.
    UnscaledWarmPolish,
    /// Switch between dual and primal simplex while preserving the active partition.
    AlternateSimplex,
    /// Restart the complementary simplex engine from a fresh logical basis as a last resort.
    ColdAlternateSimplex,
}

const OPTIMAL_CERT_LADDER: &[RecoveryRung] = &[
    RecoveryRung::TightenDualTol(DUAL_TOL_TIGHT),
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_MID),
    RecoveryRung::TightenDualTol(DUAL_TOL_ULTRA_TIGHT),
    RecoveryRung::EscalatePrecisionDd,
    RecoveryRung::UnscaledWarmPolish,
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_HIGH),
    RecoveryRung::AlternateSimplex,
    RecoveryRung::ColdAlternateSimplex,
];

const DUAL_INFEAS_LADDER: &[RecoveryRung] = &[
    RecoveryRung::AlternateSimplex,
    RecoveryRung::TightenDualTol(DUAL_TOL_TIGHT),
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_MID),
    RecoveryRung::TightenDualTol(DUAL_TOL_ULTRA_TIGHT),
    RecoveryRung::UnscaledWarmPolish,
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_HIGH),
];

const BREAKDOWN_LADDER: &[RecoveryRung] = &[
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_MID),
    RecoveryRung::TightenDualTol(DUAL_TOL_TIGHT),
    RecoveryRung::EscalatePrecisionDd,
    RecoveryRung::UnscaledWarmPolish,
    RecoveryRung::AlternateSimplex,
    RecoveryRung::EscalateMarkowitz(MARKOWITZ_HIGH),
    RecoveryRung::ColdAlternateSimplex,
];

/// Reason that triggered entry into the recovery ladder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecoveryTrigger {
    OptimalCertFailed,
    DualInfeasibleUncertified,
    Breakdown(Stage),
}

impl RecoveryTrigger {
    pub(super) const fn ladder(self) -> &'static [RecoveryRung] {
        match self {
            Self::OptimalCertFailed => OPTIMAL_CERT_LADDER,
            Self::DualInfeasibleUncertified => DUAL_INFEAS_LADDER,
            Self::Breakdown(_) => BREAKDOWN_LADDER,
        }
    }
}

/// Tracks recovery attempts honestly without masking numerical breakdowns as `DualInfeasible`.
#[derive(Clone, Copy, Debug)]
pub(super) struct RecoveryTracker {
    initial_trigger: RecoveryTrigger,
    saw_breakdown: Option<Stage>,
    saw_dual_infeasible: bool,
    attempted: usize,
}

impl RecoveryTracker {
    #[must_use]
    pub(super) const fn new(trigger: RecoveryTrigger) -> Self {
        Self {
            initial_trigger: trigger,
            saw_breakdown: match trigger {
                RecoveryTrigger::Breakdown(stage) => Some(stage),
                RecoveryTrigger::OptimalCertFailed | RecoveryTrigger::DualInfeasibleUncertified => {
                    None
                }
            },
            saw_dual_infeasible: matches!(trigger, RecoveryTrigger::DualInfeasibleUncertified),
            attempted: 0,
        }
    }

    pub(super) fn note(&mut self, res: &CertResolution) {
        self.attempted = self.attempted.saturating_add(1);
        match res {
            CertResolution::DualInfeasibleUncertified => self.saw_dual_infeasible = true,
            CertResolution::Breakdown(stage) => {
                let _ = self.saw_breakdown.get_or_insert(*stage);
            }
            CertResolution::Done(_)
            | CertResolution::OptimalCertFailed
            | CertResolution::ExactOverflow => {}
        }
    }

    pub(super) fn finalize(self) -> Result<LpOutcome, Error> {
        if let Some(stage) = self.saw_breakdown {
            return Err(Error::NumericalFailure { stage });
        }
        if self.saw_dual_infeasible {
            return Ok(LpOutcome::DualInfeasible);
        }
        Err(Error::NumericalFailure {
            stage: Stage::Certification,
        })
    }
}

/// Entry configuration specifying initial engine and failure reason for recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecoveryStart {
    pub(super) engine: SimplexEngine,
    pub(super) trigger: RecoveryTrigger,
}

/// Immutable problem context and scaling exponents paired across recovery rungs.
#[derive(Clone, Copy, Debug)]
pub(super) struct ProblemFrame<'a> {
    pub(super) ctx: SolveContext<'a>,
    pub(super) scaling: &'a Scaling,
}

impl<'a> ProblemFrame<'a> {
    pub(super) const fn with_policy(&self, policy: &'a Policy) -> SolveContext<'a> {
        SolveContext::new(self.ctx.lp, self.ctx.view, policy).with_cost_exp(self.ctx.cost_exp)
    }
}

/// Stateful recovery executor holding exactly 3 mutable borrows (`warm`, `ws`, `control`).
pub(super) struct RecoveryRunner<'a, 'c> {
    frame: ProblemFrame<'a>,
    warm: &'a mut WarmEngine,
    ws: &'a mut SimplexWorkspace,
    control: &'a mut RunControl<'c>,
}

impl<'a, 'c> RecoveryRunner<'a, 'c> {
    pub(super) const fn new(
        frame: ProblemFrame<'a>,
        warm: &'a mut WarmEngine,
        ws: &'a mut SimplexWorkspace,
        control: &'a mut RunControl<'c>,
    ) -> Self {
        Self {
            frame,
            warm,
            ws,
            control,
        }
    }

    /// Executes the declarative recovery ladder for `start`, updating `self.warm` in place.
    ///
    /// For [`RecoveryTrigger::OptimalCertFailed`] under non-identity scaling, performs one
    /// `O(nnz)` scaled-vs-unscaled residual check; when the scaled iterate is tight while the
    /// unscaled residual is large, jumps straight to [`RecoveryRung::UnscaledWarmPolish`] before
    /// paying for expensive precision rungs.
    pub(super) fn run(&mut self, start: RecoveryStart) -> Result<LpOutcome, Error> {
        let mut tracker = RecoveryTracker::new(start.trigger);
        let mut active_engine = start.engine;
        let mut active_policy = *self.frame.ctx.policy;
        let mut skip_polish = false;

        if matches!(start.trigger, RecoveryTrigger::OptimalCertFailed)
            && self.frame.scaling.limit() > 0
        {
            match diagnose_scaling_mismatch(self.frame, self.warm, self.control) {
                Ok(true) => {
                    skip_polish = true;
                    match self.run_unscaled_polish(active_engine, &active_policy)? {
                        CertResolution::Done(lp_outcome) => return Ok(lp_outcome),
                        CertResolution::ExactOverflow => return Err(Error::ExactOverflow),
                        other @ (CertResolution::OptimalCertFailed
                        | CertResolution::DualInfeasibleUncertified
                        | CertResolution::Breakdown(_)) => tracker.note(&other),
                    }
                }
                Ok(false) => {}
                Err(Error::LimitReached(stop)) => {
                    return Ok(LpOutcome::stopped(
                        stop,
                        None,
                        super::certify::unscale_primal_vec(self.frame.scaling, self.warm.engine()),
                    ));
                }
                Err(err) => return Err(err),
            }
        }

        for &rung in tracker.initial_trigger.ladder() {
            if skip_polish && matches!(rung, RecoveryRung::UnscaledWarmPolish) {
                continue;
            }
            if let Some(stop) = self.control.check_stop() {
                return Ok(LpOutcome::stopped(
                    stop,
                    None,
                    super::certify::unscale_primal_vec(self.frame.scaling, self.warm.engine()),
                ));
            }
            let outcome = match rung {
                RecoveryRung::TightenDualTol(tol) => {
                    let target = milp_core::util::f64_min(active_policy.dual_tol(), tol.get());
                    active_policy = active_policy.with_dual_tol(target)?;
                    self.run_certified(active_engine, &active_policy)?
                }
                RecoveryRung::EscalateMarkowitz(tol) => {
                    let target = milp_core::util::f64_max(active_policy.markowitz_tol(), tol.get());
                    active_policy = active_policy.with_markowitz_tol(target)?;
                    self.run_escalated_markowitz(active_engine, &active_policy)?
                }
                RecoveryRung::EscalatePrecisionDd => {
                    self.warm.set_precision(FactorPrecision::Dd);
                    self.run_certified(active_engine, &active_policy)?
                }
                RecoveryRung::UnscaledWarmPolish => {
                    self.run_unscaled_polish(active_engine, &active_policy)?
                }
                RecoveryRung::AlternateSimplex => {
                    active_engine = active_engine.alternate();
                    self.run_certified(active_engine, &active_policy)?
                }
                RecoveryRung::ColdAlternateSimplex => {
                    self.run_cold_alternate(start.engine.alternate())?
                }
            };
            match outcome {
                CertResolution::Done(lp_outcome) => return Ok(lp_outcome),
                CertResolution::ExactOverflow => return Err(Error::ExactOverflow),
                other @ (CertResolution::OptimalCertFailed
                | CertResolution::DualInfeasibleUncertified
                | CertResolution::Breakdown(_)) => tracker.note(&other),
            }
        }

        tracker.finalize()
    }

    pub(super) fn run_escalated_markowitz(
        &mut self,
        engine: SimplexEngine,
        policy: &Policy,
    ) -> Result<CertResolution, Error> {
        self.warm.reset_factor_with_policy(policy)?;
        self.run_certified(engine, policy)
    }

    fn run_certified(
        &mut self,
        engine: SimplexEngine,
        policy: &Policy,
    ) -> Result<CertResolution, Error> {
        let next_ctx = self.frame.with_policy(policy);
        let phase = run_engine(engine, next_ctx, self.warm, self.ws, self.control)?;
        certify_phase_outcome(
            self.frame.ctx.view,
            self.frame.scaling,
            self.warm.engine(),
            phase,
            self.control,
        )
    }

    /// Restarts from a fresh logical basis in [`FactorPrecision::F64`] as a clean last-resort run.
    pub(super) fn run_cold_alternate(
        &mut self,
        engine: SimplexEngine,
    ) -> Result<CertResolution, Error> {
        let mut cold_warm = WarmEngine::logical(self.frame.ctx.view, self.frame.ctx.policy)?;
        let phase = run_engine(
            engine,
            self.frame.ctx,
            &mut cold_warm,
            self.ws,
            self.control,
        )?;
        let res = certify_phase_outcome(
            self.frame.ctx.view,
            self.frame.scaling,
            cold_warm.engine(),
            phase,
            self.control,
        )?;
        if matches!(&res, CertResolution::Done(_)) {
            self.warm.replace_with(cold_warm);
        }
        Ok(res)
    }

    /// Polishes the active warm partition in unscaled (`Scaling::identity`) space.
    pub(super) fn run_unscaled_polish(
        &mut self,
        engine: SimplexEngine,
        policy: &Policy,
    ) -> Result<CertResolution, Error> {
        let model = self.frame.ctx.view.model();
        let id_scaling = Scaling::identity(model.var_count(), model.row_count())?;
        let id_lp = ScaledLp::materialize(self.frame.ctx.view, &id_scaling)?;
        let snap = self.warm.basis_snapshot();
        let mut polish_basis = Basis::from_partition(Partition::from_snapshot(&snap)?, policy);
        polish_basis.set_precision(self.warm.basis().precision());
        let mut polish_warm = if self.frame.scaling.limit() == 0 {
            let mut cloned = self.warm.clone();
            cloned.reset_factor_with_policy(policy)?;
            cloned
        } else {
            WarmEngine::from_basis(polish_basis, policy)?
        };
        self.warm.iterate().rescale_into(
            self.frame.scaling,
            model.var_count(),
            model.row_count(),
            false,
            polish_warm.iterate_mut(),
        )?;
        let polish_ctx = SolveContext::new(&id_lp, self.frame.ctx.view, policy);
        let phase = run_engine(engine, polish_ctx, &mut polish_warm, self.ws, self.control)?;
        let res = certify_phase_outcome(
            self.frame.ctx.view,
            &id_scaling,
            polish_warm.engine(),
            phase,
            self.control,
        )?;
        if matches!(&res, CertResolution::Done(_)) {
            let next_ctx = self.frame.with_policy(policy);
            self.warm.install_polished(
                polish_warm,
                self.frame.scaling,
                next_ctx,
                self.ws,
                self.control,
            )?;
        }
        Ok(res)
    }
}

pub(super) fn run_engine(
    engine: SimplexEngine,
    ctx: SolveContext<'_>,
    warm: &mut WarmEngine,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<crate::simplex::PhaseOutcome, Error> {
    match engine {
        SimplexEngine::Dual => warm.run_dual(ctx, ws, control),
        SimplexEngine::Primal => warm.run_primal(ctx, ws, control),
    }
}
