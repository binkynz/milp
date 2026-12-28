//! Homogeneous self-dual interior-point barrier solver.
//!
//! [`BarrierPoint`] vectors are always returned in **unscaled** original model
//! coordinates. [`BarrierOutcome::PrimalInfeasible`] and [`BarrierOutcome::DualInfeasible`]
//! carry no certificates; [`crate::solve()`] must fall back to simplex to produce exact
//! certificates.
//!
//! - `standard`: scaled standard-form conversion and point recovery.
//! - `ordering`: minimum-degree elimination order.
//! - `cholesky`: sparse `L D L^T` of the normal equations with iterative refinement.
//! - `homogeneous`: predictor-corrector iterations and termination.
//! - `vector`: checked access and dense kernels.

mod cholesky;
#[cfg(test)]
pub(crate) mod fixtures;
mod homogeneous;
mod ordering;
mod standard;
pub(crate) mod vector;

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;

use self::homogeneous::Engine;
use self::standard::{Conversion, StandardForm};
use self::vector::Table;
use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::policy::SimplexPolicy;
use crate::slot::{Row, Var};

/// Unscaled primal-dual iterate produced by an interior-point barrier solve.
///
/// Duals and reduced costs are minimization oriented, matching
/// [`crate::cert::OptimalityCertificate`]: maximization costs are negated first.
///
/// Intentionally omits `PartialEq` and `PartialOrd` because it holds raw `f64` tables.
#[derive(Clone, Debug)]
pub(crate) struct BarrierPoint {
    /// Unscaled primal variable values keyed by [`Var`].
    pub(crate) primal: IndexVec<Var, f64>,
    /// Unscaled dual row multipliers keyed by [`Row`].
    pub(crate) dual: IndexVec<Row, f64>,
    /// Unscaled reduced costs keyed by [`Var`].
    pub(crate) reduced_costs: IndexVec<Var, f64>,
}

/// Largest relative infeasibilities of a [`BarrierPoint`] in original coordinates.
#[derive(Clone, Copy, Debug)]
struct Accuracy {
    /// Bound violation relative to `1 + |bound|` and the largest row term.
    primal: f64,
    /// Dual sign violation relative to `1 + |cost|` and the largest column term.
    dual: f64,
}

impl BarrierPoint {
    /// Measures bound and dual sign violations against the unscaled `model`.
    fn accuracy(&self, model: &Model) -> Result<Accuracy, Error> {
        let mut out = Accuracy {
            primal: 0.0,
            dual: 0.0,
        };
        for (var, interval) in model.bounds().iter() {
            let value = self.primal.at(var)?;
            out.primal = out.primal.max(Self::bound_violation(value, interval, 0.0));
            let cost = model.min_obj_coeff(var).ok_or(Error::InvalidCoefficient)?;
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            let mut scale = 1.0 + i64_to_f64(cost).abs();
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                scale = scale.max((i64_to_f64(coeff) * self.dual.at(row)?).abs());
            }
            let violation = Self::sign_violation(self.reduced_costs.at(var)?, interval);
            out.dual = out.dual.max(violation / scale);
        }
        for (row, interval) in model.row_bounds().iter() {
            let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let mut activity = 0.0;
            let mut magnitude = 0.0_f64;
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let term = i64_to_f64(coeff) * self.primal.at(var)?;
                activity += term;
                magnitude = magnitude.max(term.abs());
            }
            out.primal = out
                .primal
                .max(Self::bound_violation(activity, interval, magnitude));
            let multiplier = self.dual.at(row)?;
            let violation = Self::sign_violation(multiplier, interval);
            out.dual = out.dual.max(violation / (1.0 + multiplier.abs()));
        }
        Ok(out)
    }

    fn bound_violation(value: f64, interval: &Interval<i64>, magnitude: f64) -> f64 {
        let mut worst = 0.0_f64;
        if let &Endpoint::Finite(lo) = interval.lower() {
            let bound = i64_to_f64(lo);
            worst = worst.max((bound - value) / (1.0 + bound.abs()).max(magnitude));
        }
        if let &Endpoint::Finite(hi) = interval.upper() {
            let bound = i64_to_f64(hi);
            worst = worst.max((value - bound) / (1.0 + bound.abs()).max(magnitude));
        }
        worst
    }

    /// Returns the part of `cost` that no finite bound of `interval` can absorb.
    fn sign_violation(cost: f64, interval: &Interval<i64>) -> f64 {
        let mut worst = 0.0_f64;
        if interval.lower().is_unbounded() {
            worst = worst.max(cost);
        }
        if interval.upper().is_unbounded() {
            worst = worst.max(-cost);
        }
        worst
    }
}

/// Terminal outcome of an interior-point barrier solve before crossover.
#[derive(Clone, Debug)]
pub(crate) enum BarrierOutcome {
    /// Converged to an unscaled interior optimal iterate ready for crossover.
    Optimal(BarrierPoint),
    /// Detected primal infeasibility (caller must fall back to simplex for exact proof).
    PrimalInfeasible,
    /// Detected dual infeasibility (caller must fall back to simplex for exact proof).
    DualInfeasible,
    /// Halted cooperatively due to cancellation, work, budget, or iteration limit.
    Stopped(StopKind),
    /// Encountered numerical stagnation or breakdown.
    NumericalLimit,
}

/// Runs the homogeneous self-dual barrier solver on `model`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on inconsistent model tables or
/// [`Error::CapacityExceeded`] when the standard form exceeds `u32::MAX` rows or columns.
/// Numerical breakdown is reported as [`BarrierOutcome::NumericalLimit`].
pub(crate) fn solve_barrier(
    model: &Model,
    policy: &SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(BarrierOutcome::Stopped(stop));
    }
    let form = match StandardForm::convert(model, policy)? {
        Conversion::Ready(form) => form,
        Conversion::Infeasible => return Ok(BarrierOutcome::PrimalInfeasible),
    };
    let outcome = Engine::new(model, policy, &form, control).and_then(|engine| engine.run(control));
    match outcome {
        Err(Error::NumericalFailure { .. }) => Ok(BarrierOutcome::NumericalLimit),
        other => other,
    }
}

#[cfg(test)]
mod tests;
