//! Re-exports of unified deterministic run control types from [`milp_core::clock`].

pub use milp_core::clock::{ChildLimits, RunControl, RunLimits, StopKind, Tallies};

/// Normalizes `-0.0` to `+0.0`, leaving all other floating-point values unchanged.
#[must_use]
#[expect(
    clippy::redundant_pub_crate,
    reason = "re-exported as pub(crate) from crate::types"
)]
pub(crate) fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}
