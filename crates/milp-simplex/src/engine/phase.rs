//! Internal phase handoff outcomes between simplex, barrier crossover, sifting, and
//! certification.
//!
//! [`PhaseOutcome`] carries unscaled floating-point candidate rays so certification can
//! run directly against the active working view. It intentionally omits `PartialEq` and
//! `PartialOrd` because it holds raw `f64` vectors.

use milp_core::index::IndexVec;

use crate::counter::StopKind;
use crate::slot::{LpCol, LpRow};

/// Internal result of a simplex, sifting, or crossover phase over unscaled original
/// model coordinates.
#[derive(Clone, Debug)]
pub(crate) enum PhaseOutcome {
    /// Candidate primal/dual basis is optimal within solver tolerances.
    Optimal,
    /// Candidate dual ray proving primal infeasibility (unscaled row coordinates).
    PrimalInfeasible {
        /// Unscaled Farkas multiplier candidate keyed by [`LpRow`].
        farkas: IndexVec<LpRow, f64>,
    },
    /// Candidate recession ray proving dual infeasibility (unscaled variable coordinates).
    DualInfeasible {
        /// Unscaled primal ray candidate keyed by [`LpCol`].
        ray: IndexVec<LpCol, f64>,
    },
    /// Phase stopped early due to a cooperative limit.
    Stopped(StopKind),
    /// Phase reached numerical breakdown and should fall back or report failure.
    NumericalLimit,
}
