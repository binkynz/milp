//! Read-only pseudocost view and shared integer LP-split bounds helper.
//!
//! Decouples primal heuristics from branching implementation internals while
//! preserving deterministic PPM-scaled pseudocost lookups and exact integer
//! floor/ceil clamping.

use milp_core::problem::column;

/// Read-only snapshot of a column's directional pseudocost statistics (PPM).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PseudocostSnapshot {
    /// Arithmetic mean downward unit bound gain (parts-per-million).
    pub down_ema_ppm: u64,
    /// Arithmetic mean upward unit bound gain (parts-per-million).
    pub up_ema_ppm: u64,
    /// Total observed downward branches or probes.
    pub down_obs: u32,
    /// Total observed upward branches or probes.
    pub up_obs: u32,
}

impl PseudocostSnapshot {
    /// Constructs a snapshot directly from directional means and observation counts.
    #[must_use]
    pub const fn new(down_ema_ppm: u64, up_ema_ppm: u64, down_obs: u32, up_obs: u32) -> Self {
        Self {
            down_ema_ppm,
            up_ema_ppm,
            down_obs,
            up_obs,
        }
    }
}

/// Narrow read-only interface exposing branching pseudocost estimates to heuristics.
pub trait PseudocostView {
    /// Returns the observed directional pseudocost snapshot for `col`, if any.
    fn entry_snapshot(&self, col: column::Id) -> Option<PseudocostSnapshot>;
}

/// Computes integer branching split `(floor_val, ceil_val)` satisfying `lo <= floor_val < ceil_val <= hi`.
#[must_use]
pub fn split_bounds_around_lp(lp_value: f64, lo: i64, hi: i64) -> (i64, i64) {
    if !lp_value.is_finite() {
        let mid = lo + (hi - lo) / 2;
        return (mid, mid.saturating_add(1).min(hi));
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "clamped within finite integer column interval lo..hi"
    )]
    let raw_floor = lp_value
        .floor()
        .clamp(lo as f64, (hi.saturating_sub(1)) as f64) as i64;
    let floor_val = raw_floor.clamp(lo, hi.saturating_sub(1));
    let ceil_val = floor_val.saturating_add(1).clamp(lo, hi);

    (floor_val, ceil_val)
}

#[cfg(test)]
mod tests {
    use super::split_bounds_around_lp;

    #[test]
    fn split_bounds_around_lp_clamps_interior_boundary_and_non_finite() {
        assert_eq!(split_bounds_around_lp(2.4, 0, 5), (2, 3));
        assert_eq!(split_bounds_around_lp(-10.0, 0, 5), (0, 1));
        assert_eq!(split_bounds_around_lp(99.0, 0, 5), (4, 5));
        assert_eq!(split_bounds_around_lp(f64::NAN, 0, 4), (2, 3));
        assert_eq!(split_bounds_around_lp(f64::INFINITY, 3, 3), (3, 3));
    }
}
