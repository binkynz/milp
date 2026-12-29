//! Declarative warm recovery ladder for certification failures, uncertified dual infeasibility,
//! and numerical breakdowns using [`ProblemFrame`] and [`RecoveryRunner`].

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::units::{FiniteF64, Peak, finite_f64};
use milp_core::util::{f64_max, f64_min, i64_to_f64, usize_to_u64};

use super::LpOutcome;
use super::certify::{CertResolution, certify_phase_outcome};
use super::concurrent::SimplexEngine;
use super::warm::WarmEngine;
use crate::basis::{Basis, FactorPrecision, Partition};
use crate::error::{Error, Stage};
use crate::lp::{Col, ScaledLp, Scaling, WorkingView};
use crate::policy::Policy;
use crate::simplex::{PhaseOutcome, SimplexWorkspace, SolveContext};

const DUAL_TOL_TIGHT: FiniteF64 = finite_f64!(1e-9);
const DUAL_TOL_ULTRA_TIGHT: FiniteF64 = finite_f64!(1e-12);
const MARKOWITZ_MID: FiniteF64 = finite_f64!(0.5);
const MARKOWITZ_HIGH: FiniteF64 = finite_f64!(0.9);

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
            match self
                .frame
                .diagnose_scaling_mismatch(self.warm, self.control)
            {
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
                        self.frame
                            .scaling
                            .unscale_primal_vec(&self.warm.engine().iterate.primal),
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
                    self.frame
                        .scaling
                        .unscale_primal_vec(&self.warm.engine().iterate.primal),
                ));
            }
            let outcome = match rung {
                RecoveryRung::TightenDualTol(tol) => {
                    let target = f64_min(active_policy.dual_tol(), tol.get());
                    active_policy = active_policy.with_dual_tol(target)?;
                    self.run_certified(active_engine, &active_policy)?
                }
                RecoveryRung::EscalateMarkowitz(tol) => {
                    let target = f64_max(active_policy.markowitz_tol(), tol.get());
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
) -> Result<PhaseOutcome, Error> {
    match engine {
        SimplexEngine::Dual => warm.run_dual(ctx, ws, control),
        SimplexEngine::Primal => warm.run_primal(ctx, ws, control),
    }
}

/// Returns `true` when scaled primal/dual residuals are tight (`<= 1e-6`) while unscaled
/// residuals are large (`> 1e-4` and `> 100x` scaled), indicating scaling amplification.
impl ProblemFrame<'_> {
    fn diagnose_scaling_mismatch(
        self,
        warm: &WarmEngine,
        control: &mut RunControl<'_>,
    ) -> Result<bool, Error> {
        let frame = self;
        let scan_ops = frame
            .ctx
            .lp
            .by_col()
            .nnz()
            .saturating_add(frame.ctx.lp.row_count())
            .saturating_add(frame.ctx.lp.var_count())
            .saturating_mul(2)
            .max(1);
        control.charge_ops_or_stop(CounterFamily::Scan, Ops::new(usize_to_u64(scan_ops)))?;
        let Some(scaled_res) = scaled_max_rel_residual(frame.ctx.lp, warm)? else {
            return Ok(true);
        };
        let Some(unscaled_res) = unscaled_max_rel_residual(frame.ctx.view, frame.scaling, warm)
        else {
            return Ok(true);
        };
        Ok(scaled_res.total_cmp(&1e-6).is_le()
            && unscaled_res.total_cmp(&1e-4).is_gt()
            && unscaled_res
                .total_cmp(&(100.0 * f64_max(scaled_res, 1e-12)))
                .is_gt())
    }
}

fn scaled_max_rel_residual(lp: &ScaledLp, warm: &WarmEngine) -> Result<Option<f64>, Error> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let it = warm.iterate();
    let mut p_peak = Peak::ZERO;
    let mut d_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;
    for r in 0..row_count {
        let Ok(row_u32) = u32::try_from(r) else {
            return Ok(None);
        };
        let row = LpRow::new(row_u32);
        let log_col = Col::logical(var_count, row)?;
        let (Some(&slack), Some((cols, vals))) = (it.primal.get(log_col), lp.row(row)) else {
            return Ok(None);
        };
        let mut act = -slack;
        for (&lp_col, &a) in cols.iter().zip(vals) {
            let Some(&xv) = it.primal.get(Col::new(lp_col.get())) else {
                return Ok(None);
            };
            act += a * xv;
        }
        p_peak.raise(act.abs());
    }
    for c in 0..var_count {
        let Ok(col_u32) = u32::try_from(c) else {
            return Ok(None);
        };
        let lp_col = LpCol::new(col_u32);
        let col = Col::new(lp_col.get());
        let (Some(cost), Some((rows, vals)), Some(&rc_cur)) =
            (lp.min_cost(col), lp.col(lp_col), it.reduced_costs.get(col))
        else {
            return Ok(None);
        };
        c_peak.raise(cost.abs());
        let mut rc = cost;
        for (&row, &a) in rows.iter().zip(vals) {
            let Some(&yv) = it.dual.get(row) else {
                return Ok(None);
            };
            rc -= a * yv;
        }
        d_peak.raise((rc - rc_cur).abs());
    }
    let res = f64_max(p_peak.get(), d_peak.get() / (1.0 + c_peak.get()));
    Ok(res.is_finite().then_some(res))
}

fn unscaled_max_rel_residual(
    view: WorkingView<'_>,
    scaling: &Scaling,
    warm: &WarmEngine,
) -> Option<f64> {
    let model = view.model();
    let primal = scaling.unscale_primal_vec(&warm.engine().iterate.primal)?;
    let dual = scaling.unscale_dual_vec(&warm.engine().iterate.dual)?;
    let mut p_peak = Peak::ZERO;
    let mut b_peak = Peak::ZERO;
    let mut d_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;
    for row in model.all_row_bounds().keys() {
        let (cols, coeffs) = model.row(row)?;
        let mut act = 0.0_f64;
        for (&col, &a) in cols.iter().zip(coeffs) {
            act += i64_to_f64(a.get()) * (*primal.get(col)?);
        }
        let iv = view.row_bounds(row)?;
        if let Some(lo) = iv.lower().as_finite() {
            let lv = i64_to_f64(lo.get());
            b_peak.raise(lv.abs());
            p_peak.raise(f64_max(lv - act, 0.0));
        }
        if let Some(hi) = iv.upper().as_finite() {
            let hv = i64_to_f64(hi.get());
            b_peak.raise(hv.abs());
            p_peak.raise(f64_max(act - hv, 0.0));
        }
    }
    for col in model.all_var_bounds().keys() {
        let cost = i64_to_f64(view.min_var_obj(col)?.get());
        c_peak.raise(cost.abs());
        let mut rc = cost;
        let (rows, coeffs) = model.col(col)?;
        for (&row, &a) in rows.iter().zip(coeffs) {
            rc -= i64_to_f64(a.get()) * (*dual.get(row)?);
        }
        let iv = view.var_bounds(col)?;
        if iv.lower().as_finite().is_some() && iv.upper().as_finite().is_none() {
            d_peak.raise(f64_max(-rc, 0.0));
        } else if iv.upper().as_finite().is_some() && iv.lower().as_finite().is_none() {
            d_peak.raise(f64_max(rc, 0.0));
        } else if iv.lower().as_finite().is_none() && iv.upper().as_finite().is_none() {
            d_peak.raise(rc.abs());
        }
    }
    let res = f64_max(
        p_peak.get() / (1.0 + b_peak.get()),
        d_peak.get() / (1.0 + c_peak.get()),
    );
    res.is_finite().then_some(res)
}
