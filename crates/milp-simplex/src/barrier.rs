//! Homogeneous self-dual interior-point barrier solver.
//!
//! [`BarrierPoint`] vectors are always returned in **unscaled** original model
//! coordinates. [`BarrierOutcome::PrimalInfeasible`] and [`BarrierOutcome::DualInfeasible`]
//! carry no certificates; [`crate::solve()`] must fall back to simplex to produce exact
//! certificates.

use milp_core::index::IndexVec;

use crate::counter::{RunControl, StopKind};
use crate::error::Error;
use crate::model::Model;
use crate::policy::SimplexPolicy;
use crate::slot::{Row, Var};

/// Unscaled primal-dual iterate produced by an interior-point barrier solve.
///
/// Intentionally omits `PartialEq` and `PartialOrd` because it holds raw `f64` tables.
#[expect(dead_code, reason = "contract fields read by crossover module")]
#[derive(Clone, Debug)]
pub(crate) struct BarrierPoint {
    /// Unscaled primal variable values keyed by [`Var`].
    pub(crate) primal: IndexVec<Var, f64>,
    /// Unscaled dual row multipliers keyed by [`Row`].
    pub(crate) dual: IndexVec<Row, f64>,
    /// Unscaled reduced costs keyed by [`Var`].
    pub(crate) reduced_costs: IndexVec<Var, f64>,
}

/// Terminal outcome of an interior-point barrier solve before crossover.
#[expect(dead_code, reason = "contract variants constructed by barrier module")]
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
pub(crate) fn solve_barrier(
    _model: &Model,
    _policy: &SimplexPolicy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(BarrierOutcome::Stopped(stop));
    }
    Err(Error::NumericalFailure {
        stage: "barrier_pending",
    })
}
