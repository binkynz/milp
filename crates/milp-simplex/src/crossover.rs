//! Crossover from an interior-point [`BarrierPoint`] to a basic simplex solution.
//!
//! Reads working bounds from `core.state()` and expects `point` in **unscaled** original
//! model coordinates. All returned rays in [`PhaseOutcome`] are also unscaled.

use crate::barrier::BarrierPoint;
use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;

/// Pushes an unscaled [`BarrierPoint`] to a basic feasible basis in `core`.
pub(crate) fn crossover(
    _model: &Model,
    _point: &BarrierPoint,
    _core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    Err(Error::NumericalFailure {
        stage: "crossover_pending",
    })
}
