//! Homogeneous self-dual interior-point barrier solver.
//!
//! [`BarrierPoint`] vectors are always returned in **unscaled** original model
//! coordinates. [`BarrierOutcome::PrimalInfeasible`] and [`BarrierOutcome::DualInfeasible`]
//! carry no certificates; [`crate::solve()`] must fall back to simplex to produce exact
//! certificates.
//!
//! - `standard`: scaled standard-form conversion and point recovery.
//! - `ordering`: minimum-degree elimination order with clique deduplication.
//! - `symbolic`: dense-column splitting and static CSC symbolic analysis.
//! - `cholesky`: static CSC `L D L^T` with Sherman-Morrison-Woodbury dense columns.
//! - `homogeneous`: predictor-corrector iterations and termination.

mod cholesky;
#[cfg(test)]
pub(crate) mod fixtures;
mod homogeneous;
mod ordering;
mod standard;
mod symbolic;

use std::ops::ControlFlow;

use milp_core::domain::{Endpoint, Interval};
use milp_core::index::IndexVec;
use milp_core::units::Peak;
use milp_core::util::{f64_max, i64_to_f64};

pub(crate) use self::homogeneous::Engine;
use self::standard::{Conversion, StandardForm};
use crate::counter::{RunControl, StopKind};
use crate::engine::bound::WorkingView;
use crate::engine::scale::Scaling;
use crate::error::Error;
use crate::policy::Numerics;
use crate::slot::{LpCol, LpRow};

/// Unscaled primal-dual iterate produced by an interior-point barrier solve.
///
/// Duals and reduced costs are minimization oriented, matching
/// [`crate::cert::OptimalityCertificate`]: maximization costs are negated first.
///
/// Intentionally omits `PartialEq` and `PartialOrd` because it holds raw `f64` tables.
#[derive(Clone, Debug)]
pub(crate) struct BarrierPoint {
    /// Unscaled primal variable values keyed by [`LpCol`].
    pub(crate) primal: IndexVec<LpCol, f64>,
    /// Unscaled dual row multipliers keyed by [`LpRow`].
    pub(crate) dual: IndexVec<LpRow, f64>,
    /// Unscaled reduced costs keyed by [`LpCol`].
    pub(crate) reduced_costs: IndexVec<LpCol, f64>,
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
    /// Measures bound and dual sign violations against the active working `view`.
    ///
    /// Non-finite entries yield a non-finite accuracy, which no tolerance accepts.
    fn accuracy(&self, view: WorkingView<'_>) -> Result<Accuracy, Error> {
        let model = view.model();
        let mut primal = Peak::ZERO;
        let mut dual = Peak::ZERO;
        for col in model.bounds().keys() {
            let interval = view.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let value = *self.primal.get_checked(col)?;
            primal.raise(Self::bound_violation(value, &interval, 0.0));
            let cost = model.min_obj_coeff(col).ok_or(Error::InvalidCoefficient)?;
            let (rows, coeffs) = model.col(col).ok_or(Error::DimensionMismatch)?;
            let mut scale = Peak::ZERO;
            scale.raise(1.0 + i64_to_f64(cost).abs());
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                scale.raise((i64_to_f64(coeff) * *self.dual.get_checked(row)?).abs());
            }
            let violation = Self::sign_violation(*self.reduced_costs.get_checked(col)?, &interval);
            dual.raise(violation / scale.get());
        }
        for row in model.row_bounds().keys() {
            let interval = view.row_bounds(row).ok_or(Error::DimensionMismatch)?;
            let (cols, coeffs) = model.row(row).ok_or(Error::DimensionMismatch)?;
            let mut activity = 0.0;
            let mut magnitude = Peak::ZERO;
            for (&col, &coeff) in cols.iter().zip(coeffs) {
                let term = i64_to_f64(coeff) * *self.primal.get_checked(col)?;
                activity += term;
                magnitude.raise(term.abs());
            }
            primal.raise(Self::bound_violation(activity, &interval, magnitude.get()));
            let multiplier = *self.dual.get_checked(row)?;
            let violation = Self::sign_violation(multiplier, &interval);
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
            worst.raise((bound - value) / f64_max(1.0 + bound.abs(), magnitude));
        }
        if let &Endpoint::Finite(hi) = interval.upper() {
            let bound = i64_to_f64(hi);
            worst.raise((value - bound) / f64_max(1.0 + bound.abs(), magnitude));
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

/// Runs the homogeneous self-dual barrier solver on `view` using shared `scaling`.
///
/// # Errors
///
/// Returns [`Error::DimensionMismatch`] on inconsistent model tables or
/// [`Error::CapacityExceeded`] when the standard form exceeds `u32::MAX` rows or columns.
/// Numerical breakdown is reported as [`BarrierOutcome::NumericalLimit`].
pub(crate) fn solve_barrier(
    view: WorkingView<'_>,
    scaling: &Scaling,
    numerics: &Numerics,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(BarrierOutcome::Stopped(stop));
    }
    let form = match StandardForm::convert(view, scaling, numerics)? {
        Conversion::Ready(form) => form,
        Conversion::Infeasible => return Ok(BarrierOutcome::PrimalInfeasible),
    };
    let outcome = match Engine::new(view, numerics, &form, control) {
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
