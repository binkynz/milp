//! Deterministic canonical merging of per-family tree-cut feedback across workers.

use milp_model::kernel::regime;

use super::TreeFamilyTracker;

/// Continuous dual-emphasis scaling factor in `[0.35, 1.35]` derived from [`regime::SearchRegime`].
#[must_use]
pub fn regime_scale(search_regime: Option<&regime::SearchRegime>) -> f64 {
    search_regime.map_or(1.0, |r| {
        (0.35 + 1.00 * r.steering().dual_weight).clamp(0.35, 1.35)
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct FamilySlotState {
    pub(super) fail_streak: u32,
    pub(super) structural_skip_streak: u32,
    pub(super) efficacy_ema: f64,
    pub(super) samples: u32,
}

impl FamilySlotState {
    pub(super) const ZERO: Self = Self {
        fail_streak: 0,
        structural_skip_streak: 0,
        efficacy_ema: 0.0,
        samples: 0,
    };
}

impl TreeFamilyTracker {
    /// Merges per-family cooldown streaks, sample counts, and sample-weighted efficacy EMAs from
    /// `other` into `self` deterministically.
    pub fn merge_from(&mut self, other: &Self) {
        for (dst, src) in self.slots.iter_mut().zip(&other.slots) {
            merge_slot_state(dst, *src);
        }
    }
}

fn finite_non_neg(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value
    } else {
        0.0
    }
}

fn merge_slot_state(dst: &mut FamilySlotState, src: FamilySlotState) {
    dst.fail_streak = dst.fail_streak.max(src.fail_streak);
    dst.structural_skip_streak = dst.structural_skip_streak.max(src.structural_skip_streak);
    if src.samples == 0 {
        return;
    }
    let src_ema = finite_non_neg(src.efficacy_ema);
    if dst.samples == 0 {
        dst.efficacy_ema = src_ema;
        dst.samples = src.samples;
        return;
    }
    let dst_ema = finite_non_neg(dst.efficacy_ema);
    let total = dst.samples.saturating_add(src.samples);
    let denom = f64::from(total.max(1));
    dst.efficacy_ema =
        (dst_ema * f64::from(dst.samples) + src_ema * f64::from(src.samples)) / denom;
    dst.samples = total;
}
