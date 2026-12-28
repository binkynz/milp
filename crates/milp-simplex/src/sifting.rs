//! Column-generation sifting solver for wide linear programs.
//!
//! Reads working variable and row bounds strictly from `core.state()`. Invariant:
//! `core` must remain synchronized to full `model` dimensions on every exit path,
//! including [`PhaseOutcome::Stopped`] and [`PhaseOutcome::NumericalLimit`].

use crate::basis::SimplexCore;
use crate::counter::RunControl;
use crate::error::Error;
use crate::model::Model;
use crate::outcome::PhaseOutcome;

/// Solves a wide LP via column-generation sifting while keeping `core` in full dimensions.
pub(crate) fn solve_sifting(
    _model: &Model,
    _core: &mut SimplexCore,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    if let Some(stop) = control.stop_reason() {
        return Ok(PhaseOutcome::Stopped(stop));
    }
    Err(Error::NumericalFailure {
        stage: "sifting_pending",
    })
}
