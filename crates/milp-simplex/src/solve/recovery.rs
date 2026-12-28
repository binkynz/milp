//! Warm recovery ladder consuming an [`EngineCheckpoint`] without cold per-rung allocation.
//!
//! Ladder order:
//! - On scaled optimal-certificate failures, jump directly to unscaled (`ScalingMode::Off`)
//!   warm polish preserving the partition and unscaled iterate before retrying scaled LU.
//! - On general breakdowns, run `refactorize_or_repair` + escalated Markowitz threshold
//!   (`max(policy.markowitz_tol, 0.99)` — never lowering a user's `1.0`) on the active
//!   basis, then unscaled warm polish, then warm alternate simplex (`Dual <-> Primal`).
//! - Rung 4 (`recover_post_presolve`) lifts the reduced basis onto the unpresolved model
//!   and routes through [`recover_warm`] before falling back to a cold unpresolved solve.
//!
//! Honest outcomes are always preserved: breakdown is never masked behind
//! `saw_dual_infeasible`, and [`Error::ExactOverflow`] always propagates distinctly.

use milp_core::units::{FiniteF64, finite_f64};
use milp_core::util::f64_max;

use super::certify::{self, PhaseResolution};
use super::{EngineCheckpoint, WarmContext, run_engine};
use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::presolve::Postsolve;
use crate::engine::scale::Scaling;
use crate::engine::state::{
    Basis, EngineState, EvalEnv, Iterate, RepairMode, ScaledCosts, SimplexWorkspace,
};
use crate::error::{Error, Stage};
use crate::model::Model;
use crate::outcome::LpOutcome;
use crate::policy::{EngineKind, ScalingMode, SimplexPolicy};
use crate::slot::{ColumnKind, classify_col};

/// Reason a primary engine entered [`recover_warm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryReason {
    Breakdown,
    DualInfeasible,
    OptimalCertFailure,
}

/// Primary engine and recovery reason entering [`recover_warm`].
#[derive(Clone, Copy, Debug)]
pub(super) struct RecoveryStart {
    primary: EngineKind,
    reason: RecoveryReason,
}

impl RecoveryStart {
    pub(super) const fn breakdown(primary: EngineKind) -> RecoveryStart {
        RecoveryStart {
            primary,
            reason: RecoveryReason::Breakdown,
        }
    }

    pub(super) const fn dual_infeasible(primary: EngineKind) -> RecoveryStart {
        RecoveryStart {
            primary,
            reason: RecoveryReason::DualInfeasible,
        }
    }

    pub(super) const fn optimal_cert_failure(primary: EngineKind) -> RecoveryStart {
        RecoveryStart {
            primary,
            reason: RecoveryReason::OptimalCertFailure,
        }
    }

    const fn simplex_engine(self) -> EngineKind {
        match self.primary {
            EngineKind::Dual | EngineKind::Barrier | EngineKind::Sifting => EngineKind::Dual,
            EngineKind::Primal => EngineKind::Primal,
        }
    }

    const fn alternate_simplex(self) -> EngineKind {
        match self.primary {
            EngineKind::Dual | EngineKind::Barrier | EngineKind::Sifting => EngineKind::Primal,
            EngineKind::Primal => EngineKind::Dual,
        }
    }
}

/// Tracks outcomes observed across recovery rungs without multi-bool struct bloat.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoveryTracker {
    Clean,
    DualInfeasibleOnly,
    Breakdown,
}

impl RecoveryTracker {
    const fn new(reason: RecoveryReason) -> Self {
        match reason {
            RecoveryReason::DualInfeasible => Self::DualInfeasibleOnly,
            RecoveryReason::Breakdown | RecoveryReason::OptimalCertFailure => Self::Clean,
        }
    }

    const fn note_breakdown(&mut self) {
        *self = Self::Breakdown;
    }

    fn note(&mut self, result: RungResult) -> Option<LpOutcome> {
        match result {
            RungResult::Done(outcome) => Some(outcome),
            RungResult::DualInfeasibleUncertified => {
                if *self == Self::Clean {
                    *self = Self::DualInfeasibleOnly;
                }
                None
            }
            RungResult::Unresolved => {
                *self = Self::Breakdown;
                None
            }
        }
    }

    fn finalize(self, control: &RunControl<'_>) -> Result<LpOutcome, Error> {
        if let Some(stop) = control.stop_reason() {
            Ok(LpOutcome::Stopped(stop))
        } else if self == Self::DualInfeasibleOnly {
            Ok(LpOutcome::DualInfeasible)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::LpCertification,
            })
        }
    }
}

/// Runs the warm recovery ladder after `start.primary` failed to certify from `cp`.
pub(super) fn recover_warm(
    ctx: WarmContext<'_>,
    start: RecoveryStart,
    cp: &mut EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(LpOutcome::Stopped(stop));
    }
    let view = ctx.view;
    let scaling = ctx.scaling;
    let lp = ctx.lp;
    let policy = ctx.policy;
    let mut tracker = RecoveryTracker::new(start.reason);
    let primary_simplex = start.simplex_engine();
    let alt_simplex = start.alternate_simplex();
    let mut unscaled_tried = false;

    let polish = PolishContext {
        primary_simplex,
        view,
        scaling,
        policy,
    };

    // Scaled optimal-certificate failures jump straight to unscaled warm polish first.
    if start.reason == RecoveryReason::OptimalCertFailure && policy.scaling() != ScalingMode::Off {
        unscaled_tried = true;
        if let Some(outcome) = try_unscaled_polish(&polish, cp, ws, &mut tracker, control)? {
            return Ok(outcome);
        }
        if let Some(stop) = control.stop_reason() {
            return Ok(LpOutcome::Stopped(stop));
        }
    }

    // Dual-infeasible uncertified results try the alternate simplex directly first.
    if start.reason == RecoveryReason::DualInfeasible {
        if let Some(outcome) = tracker.note(try_engine(alt_simplex, &ctx, cp, ws, control)?) {
            return Ok(outcome);
        }
        if let Some(stop) = control.stop_reason() {
            return Ok(LpOutcome::Stopped(stop));
        }
    }

    // Rung 1: refactorize_or_repair + escalated Markowitz threshold (never lowering > 0.99).
    let escalated =
        FiniteF64::new(f64_max(policy.markowitz_tol().get(), 0.99)).unwrap_or(finite_f64!(0.99));
    let tight_policy = SimplexPolicy::builder()
        .primal_tol(policy.primal_tol())
        .dual_tol(policy.dual_tol())
        .zero_tol(policy.zero_tol())
        .pivot_tol(policy.pivot_tol())
        .markowitz_tol(escalated)
        .growth_limit(policy.growth_limit())
        .min_edge_weight(policy.min_edge_weight())
        .refactor(policy.refactor())
        .strategy(policy.strategy())
        .presolve(policy.presolve())
        .scaling(policy.scaling())
        .pricing(policy.pricing())
        .build()?;
    let tight_ctx = WarmContext {
        view,
        scaling,
        lp,
        policy: &tight_policy,
    };
    match cp.state.basis.refactorize_or_repair(
        EvalEnv::new(view, scaling, lp, tight_policy.numerics()),
        &mut cp.state.iterate,
        RepairMode::RestingBound,
        control,
    ) {
        Ok(_) => {}
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            tracker.note_breakdown();
        }
        Err(err) => return Err(err),
    }
    if let Some(outcome) = tracker.note(try_engine(primary_simplex, &tight_ctx, cp, ws, control)?) {
        return Ok(outcome);
    }
    if let Some(stop) = control.stop_reason() {
        return Ok(LpOutcome::Stopped(stop));
    }

    // Rung 2: unscaled warm polish if not already run for OptimalCertFailure.
    if !unscaled_tried && policy.scaling() != ScalingMode::Off {
        if let Some(outcome) = try_unscaled_polish(&polish, cp, ws, &mut tracker, control)? {
            return Ok(outcome);
        }
        if let Some(stop) = control.stop_reason() {
            return Ok(LpOutcome::Stopped(stop));
        }
    }

    // Rung 3: warm alternate simplex (Dual <-> Primal) on the original scaling.
    if start.reason != RecoveryReason::DualInfeasible
        && let Some(outcome) = tracker.note(try_engine(alt_simplex, &ctx, cp, ws, control)?)
    {
        return Ok(outcome);
    }

    tracker.finalize(control)
}

struct PolishContext<'a> {
    primary_simplex: EngineKind,
    view: WorkingView<'a>,
    scaling: &'a Scaling,
    policy: &'a SimplexPolicy,
}

fn try_unscaled_polish(
    ctx: &PolishContext<'_>,
    cp: &EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    tracker: &mut RecoveryTracker,
    control: &mut RunControl<'_>,
) -> Result<Option<LpOutcome>, Error> {
    let unscaled = Scaling::compute(&ctx.view, ScalingMode::Off);
    let unscaled_policy = ctx.policy.with_scaling(ScalingMode::Off);
    let plain_lp = ScaledLp::from_view(ctx.view, &unscaled, unscaled_policy.numerics())?;
    let mut unscaled_cp =
        rescale_checkpoint(ctx.view, ctx.scaling, &unscaled, cp, &unscaled_policy)?;
    let warm_ctx = WarmContext {
        view: ctx.view,
        scaling: &unscaled,
        lp: &plain_lp,
        policy: &unscaled_policy,
    };
    if let Some(outcome) = tracker.note(try_engine(
        ctx.primary_simplex,
        &warm_ctx,
        &mut unscaled_cp,
        ws,
        control,
    )?) {
        return Ok(Some(outcome));
    }
    if let Some(stop) = control.stop_reason() {
        return Ok(Some(LpOutcome::Stopped(stop)));
    }
    let alt = RecoveryStart::breakdown(ctx.primary_simplex).alternate_simplex();
    Ok(tracker.note(try_engine(alt, &warm_ctx, &mut unscaled_cp, ws, control)?))
}

/// Rung 4 helper: recovers a reduced basis onto the unpresolved model and routes through
/// [`recover_warm`] before falling back to a cold unpresolved solve.
pub(super) fn recover_post_presolve(
    original: &Model,
    postsolve: &Postsolve,
    reduced_cp: &EngineCheckpoint,
    policy: SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<LpOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(LpOutcome::Stopped(stop));
    }
    let view = WorkingView::from_model(original);
    let scaling = Scaling::compute(&view, policy.scaling());
    let lp = ScaledLp::from_view(view, &scaling, policy.numerics())?;
    let partition = match postsolve.recover_basis(original, reduced_cp.state.basis.partition()) {
        Ok(partition) => partition,
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            return super::run_single_cold(view, &scaling, &lp, policy, EngineKind::Dual, control);
        }
        Err(err) => return Err(err),
    };
    let costs = ScaledCosts::from_model(original, &scaling)?;
    let basis = Basis::from_partition(partition, policy.numerics());
    let iterate = Iterate::initialize(view, &scaling, basis.partition(), &costs)?;
    let mut workspace = SimplexWorkspace::for_model(original)?;
    let mut warm_cp = EngineCheckpoint {
        state: EngineState { basis, iterate },
        costs,
    };
    let warm_env = EvalEnv::new(view, &scaling, &lp, policy.numerics());
    let warm_res = warm_cp
        .state
        .basis
        .refactorize_or_repair(
            warm_env,
            &mut warm_cp.state.iterate,
            RepairMode::RestingBound,
            control,
        )
        .and_then(|_| {
            warm_cp.state.iterate.recompute_primal_basic(
                warm_env,
                &warm_cp.state.basis,
                &mut workspace,
                control,
            )
        })
        .and_then(|()| {
            warm_cp.state.iterate.recompute_duals(
                warm_env,
                &warm_cp.costs,
                &warm_cp.state.basis,
                &mut workspace,
                control,
            )
        });
    match warm_res {
        Ok(()) => {}
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            return super::run_single_cold(view, &scaling, &lp, policy, EngineKind::Dual, control);
        }
        Err(err) => return Err(err),
    }
    match recover_warm(
        WarmContext {
            view,
            scaling: &scaling,
            lp: &lp,
            policy: &policy,
        },
        RecoveryStart::breakdown(EngineKind::Dual),
        &mut warm_cp,
        &mut workspace,
        control,
    ) {
        Ok(outcome) => Ok(outcome),
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            if let Some(stop) = control.stop_reason() {
                Ok(LpOutcome::Stopped(stop))
            } else {
                super::run_single_cold(view, &scaling, &lp, policy, EngineKind::Dual, control)
            }
        }
        Err(err) => Err(err),
    }
}

enum RungResult {
    Done(LpOutcome),
    DualInfeasibleUncertified,
    Unresolved,
}

fn try_engine(
    engine: EngineKind,
    ctx: &WarmContext<'_>,
    cp: &mut EngineCheckpoint,
    ws: &mut SimplexWorkspace,
    control: &mut RunControl<'_>,
) -> Result<RungResult, Error> {
    let phase = match run_engine(engine, *ctx, cp, ws, control) {
        Ok(phase) => phase,
        Err(Error::NumericalFailure { .. } | Error::SingularBasis { .. }) => {
            return Ok(RungResult::Unresolved);
        }
        Err(err) => return Err(err),
    };
    match certify::certify_phase_outcome(
        ctx.view,
        ctx.scaling,
        &cp.state.basis,
        &cp.state.iterate,
        phase,
        control,
    )? {
        PhaseResolution::Done(outcome) => Ok(RungResult::Done(outcome)),
        PhaseResolution::ExactOverflow => Err(Error::ExactOverflow),
        PhaseResolution::DualInfeasibleUncertified => Ok(RungResult::DualInfeasibleUncertified),
        PhaseResolution::OptimalCertFailed | PhaseResolution::Retry => Ok(RungResult::Unresolved),
    }
}

fn rescale_checkpoint(
    view: WorkingView<'_>,
    from_scaling: &Scaling,
    to_scaling: &Scaling,
    cp: &EngineCheckpoint,
    to_policy: &SimplexPolicy,
) -> Result<EngineCheckpoint, Error> {
    let model = view.model();
    let var_count = model.var_count();
    let row_count = model.row_count();
    let partition = cp.state.basis.partition().clone();
    let costs = ScaledCosts::from_model(model, to_scaling)?;
    let mut iterate = Iterate::initialize(view, to_scaling, &partition, &costs)?;
    for (col, slot) in iterate.primal.iter_mut() {
        let old_val = cp
            .state
            .iterate
            .primal
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let unscaled = match classify_col(var_count, row_count, col)? {
            ColumnKind::Structural(lp_col) => from_scaling.unscale_primal(lp_col, old_val)?,
            ColumnKind::Logical(lp_row) => from_scaling.unscale_row_value(lp_row, old_val)?,
        };
        if unscaled.is_finite() {
            *slot = match classify_col(var_count, row_count, col)? {
                ColumnKind::Structural(lp_col) => to_scaling.scale_primal(lp_col, unscaled)?,
                ColumnKind::Logical(lp_row) => to_scaling.scale_row_value(lp_row, unscaled)?,
            };
        }
    }
    for (row, slot) in iterate.dual.iter_mut() {
        let old_y = cp
            .state
            .iterate
            .dual
            .get(row)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let unscaled = from_scaling.unscale_dual(row, old_y)?;
        if unscaled.is_finite() {
            *slot = to_scaling.scale_dual(row, unscaled)?;
        }
    }
    Ok(EngineCheckpoint {
        state: EngineState {
            basis: Basis::from_partition(partition, to_policy.numerics()),
            iterate,
        },
        costs,
    })
}
