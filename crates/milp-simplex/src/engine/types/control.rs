//! Re-exports of unified deterministic run control types from [`milp_core::clock`].

pub(crate) use milp_core::clock::ChildLimits;
pub use milp_core::clock::{RunControl, RunLimits, StopKind, Tallies};

/// Normalizes `-0.0` to `+0.0`, leaving all other floating-point values unchanged.
#[must_use]
pub(crate) fn canonical_zero(v: f64) -> f64 {
    if v.total_cmp(&-0.0).is_eq() { 0.0 } else { v }
}
