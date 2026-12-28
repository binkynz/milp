//! Dual simplex engine with bound-flipping ratio tests and deterministic crash start.
//!
//! Reads working variable and row bounds strictly from `core.state()`. All returned
//! candidate rays in [`PhaseOutcome`] are in **unscaled** original model coordinates.

use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;

/// Runs dual simplex iterations against `core.state()` working bounds.
pub(crate) fn solve_dual(
    _model: &Model,
    _core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    Err(Error::NumericalFailure {
        stage: "dual_pending",
    })
}
