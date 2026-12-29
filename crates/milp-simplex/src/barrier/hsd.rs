//! Homogeneous self-dual (HSD) Mehrotra predictor-corrector interior-point driver loop.

mod space;
mod step;
mod step_dir;
mod terminate;

use milp_core::clock::RunControl;
use milp_core::coord::LpCol;
use milp_core::index::{IndexVec, TableKind};
use milp_core::units::Peak;
use milp_core::util::f64_max;

#[cfg(not(test))]
use self::space::{HsdPoint, HsdResiduals};
#[cfg(test)]
pub(super) use self::space::{HsdPoint, HsdResiduals, apply_normal_op};
#[cfg(not(test))]
use self::step::StepState;
#[cfg(test)]
pub(super) use self::step::StepState;
#[cfg(test)]
pub(super) use self::step_dir::{StepDirection, apply_step, max_step_lengths};
use self::terminate::check_termination;
use super::cholesky::{CholeskySolver, FactorCtx};
use super::point::{BarrierOutcome, BarrierPoint};
use super::standard::{StandardForm, StandardResult};
use super::symbolic::SymbolicFactor;
use crate::error::{Error, RayHint, Stage};
use crate::lp::{Col, ScaledLp};
use crate::policy::Policy;

const MAX_IPM_ITERS: usize = 1_000;

/// Solves `lp` with the HSD Mehrotra predictor-corrector interior-point method.
///
/// # Errors
///
/// Propagates structural errors (`DimensionMismatch`, `Capacity`, `Sparse`); cooperative limits
/// and numerical breakdowns return [`BarrierOutcome::Stopped`] or [`BarrierOutcome::Breakdown`].
pub(super) fn solve_hsd(
    lp: &ScaledLp,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    if lp.row_count() == 0 {
        return solve_empty_rows(lp, policy);
    }

    let std_lp = match StandardForm::from_scaled(lp, f64_max(policy.primal_tol(), 1e-9), control) {
        Ok(StandardResult::PrimalInfeasible { ray_hint }) => {
            return Ok(BarrierOutcome::PrimalInfeasible {
                ray_hint: Some(RayHint::new(ray_hint)),
            });
        }
        Ok(StandardResult::Ready(s)) => s,
        Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
        Err(err) => return Err(err),
    };

    if std_lp.col_count() == 0 {
        let point = std_lp.to_barrier_point(lp, &[], &vec![0.0; std_lp.row_count], 1.0)?;
        return Ok(BarrierOutcome::Solved(point));
    }

    let symbolic = match SymbolicFactor::build(&std_lp, control) {
        Ok(s) => s,
        Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
        Err(err) => return Err(err),
    };

    let mut solver = CholeskySolver::new(&symbolic);
    let factor_ctx = FactorCtx {
        std_lp: &std_lp,
        symbolic: &symbolic,
    };
    let mut pt = HsdPoint::initial(&std_lp)?;
    let mut res = HsdResiduals::new(&std_lp);
    let mut step = StepState::new(&std_lp);
    let init_tau_kappa = pt.tau / f64_max(pt.kappa, 1e-300);

    for _iter in 0..MAX_IPM_ITERS {
        if let Some(stop) = control.check_stop() {
            return Ok(BarrierOutcome::Stopped(stop));
        }
        if res.evaluate(&std_lp, &pt).is_err() {
            return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
        }
        match check_termination(lp, &std_lp, &pt, &res, policy, init_tau_kappa) {
            Ok(Some(outcome)) => return Ok(outcome),
            Ok(None) => {}
            Err(Error::NumericalFailure { .. }) => {
                return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
            }
            Err(err) => return Err(err),
        }

        let step_res = step.compute_and_apply(factor_ctx, &mut solver, &mut pt, &res, control);
        match step_res {
            Ok(true) => {}
            Ok(false) | Err(Error::NumericalFailure { .. }) => {
                return Ok(BarrierOutcome::Breakdown(Stage::Barrier));
            }
            Err(Error::LimitReached(kind)) => return Ok(BarrierOutcome::Stopped(kind)),
            Err(err) => return Err(err),
        }

        if let Err(kind) = control.record_iteration() {
            // Allow converging right on the final iteration budget check.
            if res.evaluate(&std_lp, &pt).is_ok() {
                match check_termination(lp, &std_lp, &pt, &res, policy, init_tau_kappa) {
                    Ok(Some(outcome)) => return Ok(outcome),
                    Ok(None) | Err(Error::NumericalFailure { .. }) => {}
                    Err(e) => return Err(e),
                }
            }
            return Ok(BarrierOutcome::Stopped(kind));
        }
    }

    Ok(BarrierOutcome::Breakdown(Stage::Barrier))
}

fn solve_empty_rows(lp: &ScaledLp, policy: &Policy) -> Result<BarrierOutcome, Error> {
    let var_count = lp.var_count();
    let mut primal = IndexVec::with_capacity(var_count);
    let mut reduced_costs = IndexVec::with_capacity(var_count);
    let tol = policy.dual_tol();
    let mut dual_peak = Peak::ZERO;
    let mut c_peak = Peak::ZERO;

    for idx in 0..var_count {
        let lp_col = LpCol::new(TableKind::Columns.check_u32(idx)?);
        let col = Col::new(lp_col.get());
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        c_peak.raise(cost.abs());
        let x = match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) if cost.total_cmp(&0.0).is_lt() => range.upper(),
            (true, false) if cost.total_cmp(&(-tol)).is_lt() => {
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, 1.0)])),
                });
            }
            (true, false) => {
                dual_peak.raise(f64_max(-cost, 0.0));
                range.lower()
            }
            (true, true) => range.lower(),
            (false, true) if cost.total_cmp(&tol).is_gt() => {
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, -1.0)])),
                });
            }
            (false, true) => {
                dual_peak.raise(f64_max(cost, 0.0));
                range.upper()
            }
            (false, false) if cost.abs().total_cmp(&tol).is_gt() => {
                let sign = if cost.total_cmp(&0.0).is_lt() {
                    1.0
                } else {
                    -1.0
                };
                return Ok(BarrierOutcome::DualInfeasible {
                    ray_hint: Some(RayHint::new(vec![(lp_col, sign)])),
                });
            }
            (false, false) => {
                dual_peak.raise(cost.abs());
                0.0
            }
        };
        let _ = primal.push(x)?;
        let _ = reduced_costs.push(cost)?;
    }

    let dual_residual = dual_peak.get() / (1.0 + c_peak.get());
    let point = BarrierPoint::new(
        primal,
        IndexVec::new(),
        reduced_costs,
        0.0,
        dual_residual,
        0.0,
    )?;
    Ok(BarrierOutcome::Solved(point))
}
