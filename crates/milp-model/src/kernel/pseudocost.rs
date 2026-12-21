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
    if lo >= hi {
        return (lo, hi);
    }
    let hi_minus_one = hi - 1;
    if !lp_value.is_finite() {
        let half = (hi.wrapping_sub(lo) as u64) / 2;
        let mid = lo.wrapping_add_unsigned(half);
        return (mid, mid + 1);
    }
    let floor_f = lp_value.floor();
    let two_pow_63 = 2.0 * f64::from(1_u32 << 31) * f64::from(1_u32 << 31);
    let floor_val = if floor_f <= (lo as f64) {
        lo
    } else if floor_f >= two_pow_63 {
        hi_minus_one
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "floor_f is finite and strictly inside (i64::MIN as f64, 2^63)"
        )]
        let raw = floor_f as i64;
        raw.clamp(lo, hi_minus_one)
    };
    let ceil_val = floor_val + 1;

    (floor_val, ceil_val)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;

    #[test]
    fn split_bounds_around_lp_clamps_interior_boundary_and_non_finite() {
        assert_eq!(super::split_bounds_around_lp(2.4, 0, 5), (2, 3));
        assert_eq!(super::split_bounds_around_lp(-10.0, 0, 5), (0, 1));
        assert_eq!(super::split_bounds_around_lp(99.0, 0, 5), (4, 5));
        assert_eq!(super::split_bounds_around_lp(f64::NAN, 0, 4), (2, 3));
        assert_eq!(super::split_bounds_around_lp(f64::INFINITY, 3, 3), (3, 3));
    }

    #[test]
    fn split_bounds_around_lp_handles_fixed_finite_lp_and_wide_intervals() {
        assert_eq!(super::split_bounds_around_lp(5.0, 3, 3), (3, 3));
        assert_eq!(super::split_bounds_around_lp(1.0, 3, 3), (3, 3));

        let lim = domain::BOUND_LIMIT;
        assert_eq!(super::split_bounds_around_lp(f64::NAN, -lim, lim), (0, 1));
        assert_eq!(
            super::split_bounds_around_lp(f64::INFINITY, -lim, lim),
            (0, 1)
        );
        assert_eq!(
            super::split_bounds_around_lp(f64::NAN, i64::MIN, i64::MAX),
            (-1, 0)
        );
        let large_hi = (1_i64 << 53) + 3;
        let (f, c) = super::split_bounds_around_lp(large_hi as f64, 0, large_hi);
        assert!(0 <= f && f < c && c <= large_hi);
        let two_pow_63 = 2.0_f64 * f64::from(1_u32 << 31) * f64::from(1_u32 << 31);
        let (f2, c2) = super::split_bounds_around_lp(two_pow_63, 0, i64::MAX);
        assert_eq!((f2, c2), (i64::MAX - 1, i64::MAX));
    }
}
