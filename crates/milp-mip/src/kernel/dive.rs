//! Shared diving-arm vocabulary and exact box/objective helpers.
//!
//! Provides the canonical eight-arm [`DiveArm`] catalogue and small pure helpers
//! over [`model::Model`] and [`trail::ColBox`] consumed by both `branch` and `heur`.

use milp_core::domain;

use crate::kernel::{model, trail};

/// Exact fallback finite clamp for unbounded integer seed construction (`-10^9`).
pub const FREE_SEED_LOWER: i64 = -1_000_000_000;
/// Exact fallback finite clamp for unbounded integer seed construction (`10^9`).
pub const FREE_SEED_UPPER: i64 = 1_000_000_000;

/// Canonical eight-arm LP diving rule catalogue.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiveArm {
    /// Branches closest to half-integrality toward the nearest integer.
    Fractional,
    /// Branches preferring small objective degradation weighted by lock counts.
    Coefficient,
    /// Prefers shortest column matrix support weighted by objective sensitivity.
    VectorLength,
    /// Projects along the incumbent-to-LP ray to round fractional targets.
    Linesearch,
    /// Rounds fractional columns toward the active incumbent coordinate.
    Guided,
    /// Prefers slack/nonbasic margin before diving deeper into fixed variables.
    BasisRoom,
    /// Prioritizes columns most active in recent conflict clauses.
    Conflict,
    /// Orders fractional columns by deterministic pseudocost score estimates.
    Pseudocost,
}

impl DiveArm {
    /// Canonical fixed order of all eight diving arms.
    pub const ALL: [Self; 8] = [
        Self::Fractional,
        Self::Coefficient,
        Self::VectorLength,
        Self::Linesearch,
        Self::Guided,
        Self::BasisRoom,
        Self::Conflict,
        Self::Pseudocost,
    ];

    /// Canonical `0..=7` index matching [`DiveArm::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Fractional => 0,
            Self::Coefficient => 1,
            Self::VectorLength => 2,
            Self::Linesearch => 3,
            Self::Guided => 4,
            Self::BasisRoom => 5,
            Self::Conflict => 6,
            Self::Pseudocost => 7,
        }
    }

    /// Returns the human-readable rule tag for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fractional => "dive_fractional",
            Self::Coefficient => "dive_coefficient",
            Self::VectorLength => "dive_vector_length",
            Self::Linesearch => "dive_linesearch",
            Self::Guided => "dive_guided",
            Self::BasisRoom => "dive_basis_room",
            Self::Conflict => "dive_conflict",
            Self::Pseudocost => "dive_pseudocost",
        }
    }
}

/// Extracts dense objective linear coefficients for `level_slot` as `f64`.
#[must_use]
pub fn objective_coeffs_f64_at(km: &model::Model, level_slot: usize) -> Vec<f64> {
    let mut coeffs = vec![0.0_f64; km.num_cols()];
    if level_slot >= km.levels().len() {
        return coeffs;
    }

    for term in km.level_terms(level_slot) {
        if let Some(slot) = coeffs.get_mut(term.column.slot()) {
            *slot += term.coeff as f64;
        }
    }

    coeffs
}

/// Elements touched by [`objective_coeffs_f64_at`]: the dense `ncols` fill plus one
/// scatter per objective term of `level_slot`.
#[must_use]
pub(crate) fn objective_coeffs_ops(km: &model::Model, level_slot: usize) -> u64 {
    let terms = km.level_terms(level_slot).len();
    u64::try_from(km.num_cols().saturating_add(terms)).unwrap_or(u64::MAX)
}

/// Clamps integer `val` into `[lower, upper]`.
#[must_use]
pub fn clamp_i64_to_box(lower: domain::Endpoint, upper: domain::Endpoint, val: i64) -> i64 {
    let mut out = val;
    if let Some(lo) = lower.finite() {
        out = out.max(lo);
    }
    if let Some(hi) = upper.finite() {
        out = out.min(hi);
    }

    out
}

/// Converts a [`trail::ColBox`] into conservative integer search bounds `(lo, hi)`.
#[must_use]
pub fn box_bounds_i64(cbox: &trail::ColBox) -> (i64, i64) {
    let lo = cbox.lower.finite().unwrap_or(FREE_SEED_LOWER);
    let hi = cbox.upper.finite().unwrap_or(FREE_SEED_UPPER);

    (lo, hi.max(lo))
}

/// Rounds floating-point `val` to the nearest integer inside `[lower, upper]`.
#[must_use]
pub fn round_f64_in_box(lower: domain::Endpoint, upper: domain::Endpoint, val: f64) -> i64 {
    let safe_f64 = if val.is_finite() { val } else { 0.0 };
    let rounded = safe_f64.round();
    let clamped_hi = match upper.finite() {
        Some(hi) => rounded.min(hi as f64),
        None => rounded,
    };
    let clamped = match lower.finite() {
        Some(lo) => clamped_hi.max(lo as f64),
        None => clamped_hi,
    };

    let as_i64 = if clamped >= (i64::MAX as f64) {
        i64::MAX
    } else if clamped <= (i64::MIN as f64) {
        i64::MIN
    } else {
        clamped as i64
    };

    clamp_i64_to_box(lower, upper, as_i64)
}

#[cfg(test)]
mod tests {
    use milp_core::domain;

    use super::{DiveArm, FREE_SEED_LOWER, FREE_SEED_UPPER, box_bounds_i64, round_f64_in_box};
    use crate::kernel::trail;

    #[test]
    fn dive_arm_indices_match_all_order() {
        for (idx, arm) in DiveArm::ALL.iter().enumerate() {
            assert_eq!(arm.index(), idx);
        }
    }

    #[test]
    fn box_bounds_and_rounding_clamp_safely() {
        let unbounded = trail::ColBox {
            lower: domain::Endpoint::Free,
            upper: domain::Endpoint::Free,
            integrality: milp_core::problem::column::Integrality::Integer,
        };
        assert_eq!(
            box_bounds_i64(&unbounded),
            (FREE_SEED_LOWER, FREE_SEED_UPPER)
        );
        assert_eq!(
            round_f64_in_box(
                domain::Endpoint::Finite(1),
                domain::Endpoint::Finite(4),
                9.7
            ),
            4
        );
        assert_eq!(
            round_f64_in_box(
                domain::Endpoint::Finite(1),
                domain::Endpoint::Finite(4),
                f64::NAN
            ),
            1
        );
    }
}
