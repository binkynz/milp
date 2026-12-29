//! Rank-2 interior-point barrier solver using homogeneous self-dual (HSD) Mehrotra
//! predictor-corrector iterations over sparse `LDL^T` normal equations with dense-column SMW
//! updates.
//!
//! Strictly depends only on [`crate::types`] and [`crate::lp`] — zero lateral imports from
//! `basis`, `cert`, `presolve`, `simplex`, `crossover`, or `session`.

mod cholesky;
mod cholesky_smw;
mod hsd;
mod ordering;
mod point;
mod standard;
mod supernode;
mod symbolic;
#[cfg(test)]
mod tests;

#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public barrier handoff types"
)]
pub use self::point::{BarrierOutcome, BarrierPoint};
use crate::lp::ScaledLp;
use crate::types::{Error, Policy, RunControl};

/// Solves `lp` with the homogeneous self-dual (HSD) interior-point barrier solver, returning an
/// uncertified [`BarrierOutcome`] in [`ScaledLp`] space ready for crossover and exact verification.
///
/// # Errors
///
/// Propagates non-recoverable structural errors (`DimensionMismatch`, `Capacity`, `Sparse`).
/// Cooperative stops and numerical breakdowns are returned inside [`BarrierOutcome`].
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public entrypoint matching solve_dual / solve_primal"
)]
pub fn solve_barrier(
    lp: &ScaledLp,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    hsd::solve_hsd(lp, policy, control)
}
