//! Rank-3 interior-point barrier solver using homogeneous self-dual (HSD) Mehrotra
//! predictor-corrector iterations over sparse `LDL^T` normal equations with dense-column SMW
//! updates.
//!
//! Strictly depends only on [`crate::types`], [`crate::lp`], and [`crate::basis`] — zero lateral
//! imports from `simplex`, `presolve`, `cert`, or `session`.

mod cholesky;
mod cholesky_smw;
mod hsd;
mod hsd_space;
mod hsd_step;
mod hsd_step_dir;
mod hsd_terminate;
mod ordering;
mod ordering_amf;
mod ordering_cost;
mod ordering_graph;
mod ordering_nd;
mod standard;
mod symbolic;
#[cfg(test)]
mod tests;

use crate::lp::ScaledLp;
use crate::types::{BarrierOutcome, Error, Policy, RunControl};

/// Solves `lp` with the homogeneous self-dual (HSD) interior-point barrier solver, returning an
/// uncertified [`BarrierOutcome`] in [`ScaledLp`] space ready for crossover and exact verification.
///
/// # Errors
///
/// Propagates non-recoverable structural errors (`DimensionMismatch`, `Capacity`, `Sparse`).
/// Cooperative stops and numerical breakdowns are returned inside [`BarrierOutcome`].
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public entrypoint matching solve_dual / solve_primal / solve_sifting"
)]
pub fn solve_barrier(
    lp: &ScaledLp,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<BarrierOutcome, Error> {
    hsd::solve_hsd(lp, policy, control)
}
