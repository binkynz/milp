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

use std::ops::ControlFlow;

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_core::util::i64_to_f64;

use self::homogeneous::Engine;
use self::standard::{Conversion, StandardForm};
use self::vector::{Peak, Table};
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
    ///
    /// Non-finite entries yield a non-finite accuracy, which no tolerance accepts.
    fn accuracy(&self, model: &Model) -> Result<Accuracy, Error> {
        let mut primal = Peak::ZERO;
        let mut dual = Peak::ZERO;
        for (var, interval) in model.bounds().iter() {
            let value = self.primal.at(var)?;
            primal.raise(Self::bound_violation(value, interval, 0.0));
            let cost = model.min_obj_coeff(var).ok_or(Error::InvalidCoefficient)?;
            let (rows, coeffs) = model.col(var).ok_or(Error::DimensionMismatch)?;
            let mut scale = Peak::ZERO;
            scale.raise(1.0 + i64_to_f64(cost).abs());
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                scale.raise((i64_to_f64(coeff) * self.dual.at(row)?).abs());
            }
            let violation = Self::sign_violation(self.reduced_costs.at(var)?, interval);
            dual.raise(violation / scale.get());
        }
        for (row, interval) in model.row_bounds().iter() {
            let (vars, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let mut activity = 0.0;
            let mut magnitude = Peak::ZERO;
            for (&var, &coeff) in vars.iter().zip(coeffs) {
                let term = i64_to_f64(coeff) * self.primal.at(var)?;
                activity += term;
                magnitude.raise(term.abs());
            }
            primal.raise(Self::bound_violation(activity, interval, magnitude.get()));
            let multiplier = self.dual.at(row)?;
            let violation = Self::sign_violation(multiplier, interval);
            dual.raise(violation / (1.0 + multiplier.abs()));
        }
        Ok(Accuracy {
            primal: primal.get(),
            dual: dual.get(),
        })
    }

    /// Returns the relative distance of `value` outside `interval`, or infinity when
    /// `value` is not finite.
    fn bound_violation(value: f64, interval: &Interval<i64>, magnitude: f64) -> f64 {
        if !value.is_finite() {
            return f64::INFINITY;
        }
        let mut worst = Peak::ZERO;
        if let &Endpoint::Finite(lo) = interval.lower() {
            let bound = i64_to_f64(lo);
            worst.raise((bound - value) / (1.0 + bound.abs()).max(magnitude));
        }
        if let &Endpoint::Finite(hi) = interval.upper() {
            let bound = i64_to_f64(hi);
            worst.raise((value - bound) / (1.0 + bound.abs()).max(magnitude));
        }
        worst.get()
    }

    /// Returns the part of `cost` that no finite bound of `interval` can absorb, or
    /// infinity when `cost` is not finite.
    fn sign_violation(cost: f64, interval: &Interval<i64>) -> f64 {
        if !cost.is_finite() {
            return f64::INFINITY;
        }
        let mut worst = Peak::ZERO;
        if interval.lower().is_unbounded() {
            worst.raise(cost);
        }
        if interval.upper().is_unbounded() {
            worst.raise(-cost);
        }
        worst.get()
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
    let outcome = match Engine::new(model, policy, &form, control) {
        Ok(ControlFlow::Continue(engine)) => engine.run(control),
        Ok(ControlFlow::Break(stop)) => Ok(BarrierOutcome::Stopped(stop)),
        Err(error) => Err(error),
    };
    match outcome {
        Err(Error::NumericalFailure { .. }) => Ok(BarrierOutcome::NumericalLimit),
        other => other,
    }
}

#[cfg(test)]
mod tests;
