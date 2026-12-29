//! Foundational rank-0 vocabulary: errors, [`Coeff`], typed slots, flat [`Policy`], and [`RunControl`].

mod coeff;
mod control;
mod error;
mod policy;
mod slot;
#[cfg(test)]
mod tests;

use milp_core::clock::{CounterFamily, Ops};

pub use self::coeff::Coeff;
pub(crate) use self::coeff::{parse_coeff, parse_endpoint, parse_interval};
pub(crate) use self::control::{ChildLimits, canonical_zero};
pub use self::control::{RunControl, RunLimits, StopKind, Tallies};
pub use self::error::{BoundError, CertError, Error, ModelError, PolicyError, Stage};
pub(crate) use self::policy::MAX_SCALING_EXP;
pub use self::policy::{EngineKind, Policy, PresolveMode, PricingMode, ScalingMode, SolveStrategy};
pub use self::slot::{Col, CutId, LpCol, LpRow, Position};
pub(crate) use self::slot::{
    ColumnKind, RayHint, checked_u32, classify_col, logical_col, structural_col,
};

/// Unified result returned by rank-2/rank-3 LP engines (simplex and barrier).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum EngineOutcome<S> {
    /// Engine converged to a working-tolerance solution payload `S`.
    Solved(S),
    /// Problem appears primal-infeasible; optional sparse dual-ray hint in row space.
    PrimalInfeasible {
        /// Sparse `(row, multiplier)` hint oriented for Farkas verification, if available.
        ray_hint: Option<RayHint<LpRow>>,
    },
    /// Problem appears dual-infeasible (primal-unbounded); optional sparse primal-ray hint.
    DualInfeasible {
        /// Sparse `(col, direction)` recession-ray hint in structural space, if available.
        ray_hint: Option<RayHint<LpCol>>,
    },
    /// Execution stopped early due to a cooperative limit, cutoff, or cancellation.
    Stopped(StopKind),
    /// Numerical breakdown prevented further reliable progress in `stage`.
    Breakdown(Stage),
}

/// Amortized flops charged per [`milp_core::clock::CounterFamily::Factorisation`] op so
/// deterministic work aligns with real compute across barrier and sparse simplex.
pub(crate) const FACTOR_BLOCK_FLOPS: u64 = 256;

/// Flop accumulation threshold before flushing a cooperative factor charge and stop check.
pub(crate) const FACTOR_CHARGE_FLUSH_FLOPS: u64 = 16_384;

/// Charges `flops` to `control` under [`milp_core::clock::CounterFamily::Factorisation`] in
/// calibrated block ops, checking cooperative stop limits.
pub(crate) fn charge_factor_flops(flops: u64, control: &mut RunControl<'_>) -> Result<(), Error> {
    if flops == 0 {
        return Ok(());
    }
    control
        .charge_ops_or_stop(
            CounterFamily::Factorisation,
            Ops::new(flops.div_ceil(FACTOR_BLOCK_FLOPS).max(1)),
        )
        .map_err(Into::into)
}
