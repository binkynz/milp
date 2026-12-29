//! Declarative warm recovery ladder for certification failures, uncertified dual infeasibility,
//! and numerical breakdowns.

use milp_core::units::FiniteF64;
use milp_exact::dyadic::mul_pow2;

use super::LpOutcome;
use super::certify::{CertResolution, certify_phase_outcome};
use super::dispatch::SimplexEngine;
use crate::basis::{Basis, FactorPrecision};
use crate::lp::{ScaledLp, Scaling, WorkingView};
use crate::simplex::{
    EngineState, Iterate, PhaseOutcome, SimplexWorkspace, SolveContext, solve_dual, solve_primal,
};
use crate::types::{Col, ColumnKind, Error, Position, RunControl, Stage, classify_col};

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

/// Mutable simplex engine state and warm edge weights threaded through recovery.
pub(super) struct WarmState<'a> {
    pub(super) state: &'a mut EngineState,
    pub(super) dual_weights: &'a mut crate::simplex::EdgeWeightEngine<Position>,
    pub(super) primal_weights: &'a mut crate::simplex::EdgeWeightEngine<Col>,
}

/// Runs one simplex engine call on `(lp, scaling, view, policy)` preserving warm weights.
pub(super) fn run_engine(
    engine: SimplexEngine,
    ctx: SolveContext<'_>,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    match engine {
        SimplexEngine::Dual => solve_dual(ctx, warm.state, warm.dual_weights, ws, control),
        SimplexEngine::Primal => solve_primal(ctx, warm.state, warm.primal_weights, ws, control),
    }
}

/// Entry configuration specifying initial engine and failure reason for recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RecoveryStart {
    pub(super) engine: SimplexEngine,
    pub(super) trigger: RecoveryTrigger,
}

/// Executes the declarative recovery ladder for `start`, updating `warm` in place.
/// # Errors
/// Propagates unrecoverable errors or returns [`Error::NumericalFailure`] when all rungs fail.
pub(super) fn recover_warm(
    ctx: SolveContext<'_>,
    scaling: &Scaling,
    start: RecoveryStart,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    let mut tracker = RecoveryTracker::new(start.trigger);
    let mut active_engine = start.engine;
    let mut active_policy = *ctx.policy;

    for &rung in tracker.initial_trigger.ladder() {
        if let Some(stop) = control.check_stop() {
            return Ok(LpOutcome::Stopped {
                kind: stop,
                dual_bound: None,
                primal: super::certify::unscale_primal_vec(ctx.view, scaling, warm.state),
            });
        }
        let outcome = match rung {
            RecoveryRung::TightenDualTol(tol) => {
                let target = milp_core::util::f64_min(active_policy.dual_tol(), tol.get());
                active_policy = active_policy.with_dual_tol(target)?;
                let next_ctx =
                    SolveContext::new(ctx.lp, ctx.view, &active_policy).with_cost_exp(ctx.cost_exp);
                run_certified(active_engine, next_ctx, scaling, warm, ws, control)?
            }
            RecoveryRung::EscalateMarkowitz(tol) => {
                let target = milp_core::util::f64_max(active_policy.markowitz_tol(), tol.get());
                active_policy = active_policy.with_markowitz_tol(target)?;
                let next_ctx =
                    SolveContext::new(ctx.lp, ctx.view, &active_policy).with_cost_exp(ctx.cost_exp);
                run_escalated_markowitz(next_ctx, scaling, active_engine, warm, ws, control)?
            }
            RecoveryRung::EscalatePrecisionDd => {
                warm.state.basis.set_precision(FactorPrecision::Dd);
                let next_ctx =
                    SolveContext::new(ctx.lp, ctx.view, &active_policy).with_cost_exp(ctx.cost_exp);
                run_certified(active_engine, next_ctx, scaling, warm, ws, control)?
            }
            RecoveryRung::UnscaledWarmPolish => {
                let next_ctx =
                    SolveContext::new(ctx.lp, ctx.view, &active_policy).with_cost_exp(ctx.cost_exp);
                run_unscaled_polish(next_ctx, scaling, active_engine, warm, ws, control)?
            }
            RecoveryRung::AlternateSimplex => {
                active_engine = active_engine.alternate();
                let next_ctx =
                    SolveContext::new(ctx.lp, ctx.view, &active_policy).with_cost_exp(ctx.cost_exp);
                run_certified(active_engine, next_ctx, scaling, warm, ws, control)?
            }
            RecoveryRung::ColdAlternateSimplex => {
                let cold_ctx =
                    SolveContext::new(ctx.lp, ctx.view, ctx.policy).with_cost_exp(ctx.cost_exp);
                run_cold_alternate(
                    cold_ctx,
                    scaling,
                    start.engine.alternate(),
                    warm,
                    ws,
                    control,
                )?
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

fn fresh_edge_weights(
    ctx: SolveContext<'_>,
) -> Result<
    (
        crate::simplex::EdgeWeightEngine<Position>,
        crate::simplex::EdgeWeightEngine<Col>,
    ),
    Error,
> {
    let model = ctx.view.model();
    let col_u32 = u32::try_from(model.col_count()).map_err(|_| Error::DimensionMismatch)?;
    Ok((
        crate::simplex::EdgeWeightEngine::new(
            ctx.policy.pricing(),
            model.row_count(),
            col_u32,
            ctx.policy.min_edge_weight(),
        )?,
        crate::simplex::EdgeWeightEngine::new(
            ctx.policy.pricing(),
            model.col_count(),
            col_u32,
            ctx.policy.min_edge_weight(),
        )?,
    ))
}

pub(super) fn run_escalated_markowitz(
    ctx: SolveContext<'_>,
    scaling: &Scaling,
    engine: SimplexEngine,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    let snap = warm.state.basis.snapshot();
    let prev_precision = warm.state.basis.precision();
    let mut next_basis =
        Basis::from_partition(crate::basis::Partition::from_snapshot(&snap)?, ctx.policy);
    next_basis.set_precision(prev_precision);
    warm.state.basis = next_basis;
    run_certified(engine, ctx, scaling, warm, ws, control)
}

fn run_certified(
    engine: SimplexEngine,
    ctx: SolveContext<'_>,
    scaling: &Scaling,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    let phase = run_engine(engine, ctx, warm, ws, control)?;
    certify_phase_outcome(ctx.view, scaling, warm.state, phase, control)
}

/// Restarts from a fresh logical basis in [`FactorPrecision::F64`] as a clean last-resort run
/// (unlike [`run_escalated_markowitz`] and [`run_unscaled_polish`], which preserve `precision()`).
pub(super) fn run_cold_alternate(
    ctx: SolveContext<'_>,
    scaling: &Scaling,
    engine: SimplexEngine,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    let mut cold_state = EngineState::logical(ctx.view, ctx.policy)?;
    let (mut cold_dual_w, mut cold_primal_w) = fresh_edge_weights(ctx)?;
    let mut cold_warm = WarmState {
        state: &mut cold_state,
        dual_weights: &mut cold_dual_w,
        primal_weights: &mut cold_primal_w,
    };
    let phase = run_engine(engine, ctx, &mut cold_warm, ws, control)?;
    let res = certify_phase_outcome(ctx.view, scaling, &cold_state, phase, control)?;
    if matches!(&res, CertResolution::Done(_)) {
        *warm.state = cold_state;
        *warm.dual_weights = cold_dual_w;
        *warm.primal_weights = cold_primal_w;
    }
    Ok(res)
}

#[derive(Clone, Copy)]
enum ScaleDir {
    ToScaled,
    ToUnscaled,
}

fn transform_iterate(
    view: WorkingView<'_>,
    scaling: &Scaling,
    dir: ScaleDir,
    src: &Iterate,
    dst: &mut Iterate,
) -> Result<(), Error> {
    let model = view.model();
    let (var_count, row_count) = (model.var_count(), model.row_count());
    let total = var_count
        .checked_add(row_count)
        .ok_or(Error::DimensionMismatch)?;
    if src.primal.len() != total
        || dst.primal.len() != total
        || src.dual.len() != row_count
        || dst.dual.len() != row_count
        || src.reduced_costs.len() != total
        || dst.reduced_costs.len() != total
    {
        return Err(Error::DimensionMismatch);
    }
    let sign = match dir {
        ScaleDir::ToScaled => 1_i32,
        ScaleDir::ToUnscaled => -1_i32,
    };
    let cost_exp = i32::from(scaling.cost_exp());
    for (lp_row, (&src_y, dst_y)) in src
        .dual
        .as_slice()
        .iter()
        .zip(dst.dual.as_mut_slice())
        .enumerate()
    {
        let row =
            crate::types::LpRow::new(u32::try_from(lp_row).map_err(|_| Error::DimensionMismatch)?);
        let r_exp = i32::from(scaling.row_exp(row).ok_or(Error::DimensionMismatch)?);
        *dst_y = mul_pow2(src_y, sign * (cost_exp - r_exp));
    }
    for (idx, ((&src_x, dst_x), (&src_rc, dst_rc))) in src
        .primal
        .as_slice()
        .iter()
        .zip(dst.primal.as_mut_slice())
        .zip(
            src.reduced_costs
                .as_slice()
                .iter()
                .zip(dst.reduced_costs.as_mut_slice()),
        )
        .enumerate()
    {
        let col = Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let (x_exp, rc_exp) =
            match classify_col(var_count, row_count, col).ok_or(Error::DimensionMismatch)? {
                ColumnKind::Structural(lp_col) => {
                    let c_exp = i32::from(scaling.col_exp(lp_col).ok_or(Error::DimensionMismatch)?);
                    (-c_exp, c_exp + cost_exp)
                }
                ColumnKind::Logical(lp_row) => {
                    let r_exp = i32::from(scaling.row_exp(lp_row).ok_or(Error::DimensionMismatch)?);
                    (r_exp, cost_exp - r_exp)
                }
            };
        *dst_x = mul_pow2(src_x, sign * x_exp);
        *dst_rc = mul_pow2(src_rc, sign * rc_exp);
    }
    Ok(())
}

pub(super) fn run_unscaled_polish(
    ctx: SolveContext<'_>,
    scaling: &Scaling,
    engine: SimplexEngine,
    warm: &mut WarmState<'_>,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<CertResolution, Error> {
    let model = ctx.view.model();
    let id_scaling = Scaling::identity(model.var_count(), model.row_count())?;
    let id_lp = ScaledLp::materialize(ctx.view, &id_scaling)?;
    let snap = warm.state.basis.snapshot();
    let mut polish_basis =
        Basis::from_partition(crate::basis::Partition::from_snapshot(&snap)?, ctx.policy);
    polish_basis.set_precision(warm.state.basis.precision());
    let mut polish_state = EngineState::from_basis(polish_basis)?;
    transform_iterate(
        ctx.view,
        scaling,
        ScaleDir::ToUnscaled,
        &warm.state.iterate,
        &mut polish_state.iterate,
    )?;
    let (mut polish_dual_w, mut polish_primal_w) = if scaling.limit() == 0 {
        (warm.dual_weights.clone(), warm.primal_weights.clone())
    } else {
        fresh_edge_weights(ctx)?
    };
    let mut polish_warm = WarmState {
        state: &mut polish_state,
        dual_weights: &mut polish_dual_w,
        primal_weights: &mut polish_primal_w,
    };
    let polish_ctx = SolveContext::new(&id_lp, ctx.view, ctx.policy);
    let phase = run_engine(engine, polish_ctx, &mut polish_warm, ws, control)?;
    let res = certify_phase_outcome(ctx.view, &id_scaling, &polish_state, phase, control)?;
    // Install the polished partition and synchronized iterate only on certified/stopped
    // outcomes so a failed polish never desynchronizes the parent session state.
    if matches!(&res, CertResolution::Done(_)) {
        if scaling.limit() == 0 {
            warm.state.basis = polish_state.basis;
            warm.state.iterate = polish_state.iterate;
            *warm.dual_weights = polish_dual_w;
            *warm.primal_weights = polish_primal_w;
        } else {
            let polished_snap = polish_state.basis.snapshot();
            warm.state.basis.restore_snapshot(&polished_snap)?;
            warm.dual_weights.invalidate();
            warm.primal_weights.invalidate();
            transform_iterate(
                ctx.view,
                scaling,
                ScaleDir::ToScaled,
                &polish_state.iterate,
                &mut warm.state.iterate,
            )?;
            if !control.is_stopped()
                && let Err(err @ Error::Invariant(_)) = warm
                    .state
                    .basis
                    .refactorize_with(ctx.lp, ctx.policy, &mut ws.lu, control)
            {
                return Err(err);
            }
        }
    }
    Ok(res)
}
