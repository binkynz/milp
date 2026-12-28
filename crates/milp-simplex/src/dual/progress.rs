//! Loop counters guarding degeneracy, clean-up, and numerical retries.

use milp_core::rng::DeterministicRng;
use milp_core::util::usize_to_u64;

use super::ratio::RatioRule;

const PERTURB_SEED: u64 = 0x6475_616C;
/// Consecutive degenerate pivots tolerated before perturbing costs.
const STALL_PERTURB: u64 = 10;
/// Consecutive degenerate pivots tolerated before switching to Bland's rule.
const STALL_BLAND: u64 = 200;
/// Degenerate pivots, beyond a multiple of the column count, that end the solve.
const STALL_LIMIT: u64 = 5_000;
const STALL_LIMIT_PER_COL: u64 = 50;
const MAX_PERTURBATIONS: u32 = 3;
const MAX_CLEAN_UPS: u32 = 50;
const MAX_SINGULAR_RETRIES: u32 = 5;
const MAX_LOGICAL_RESETS: u32 = 2;
/// Dual objective gain at or below which a pivot counts as degenerate.
const STALL_GAIN: f64 = 1e-12;

/// Mutable loop state of one dual simplex solve.
#[derive(Debug)]
pub(super) struct LoopState {
    pub(super) rule: RatioRule,
    /// Set while any working cost differs from the original.
    pub(super) is_shifted: bool,
    pub(super) pivots_since_recompute: u64,
    pub(super) stall_count: u64,
    pub(super) perturbations: u32,
    pub(super) clean_ups: u32,
    pub(super) singular_retries: u32,
    pub(super) logical_resets: u32,
    pub(super) rng: DeterministicRng,
}

impl LoopState {
    pub(super) const fn new() -> LoopState {
        LoopState {
            rule: RatioRule::HarrisFlip,
            is_shifted: false,
            pivots_since_recompute: 0,
            stall_count: 0,
            perturbations: 0,
            clean_ups: 0,
            singular_retries: 0,
            logical_resets: 0,
            rng: DeterministicRng::new(PERTURB_SEED),
        }
    }

    /// Records an accepted pivot that raised the dual objective by `gain`.
    pub(super) fn record_pivot(&mut self, gain: f64) {
        self.pivots_since_recompute = self.pivots_since_recompute.saturating_add(1);
        self.singular_retries = 0;
        if gain > STALL_GAIN {
            self.stall_count = 0;
            self.rule = RatioRule::HarrisFlip;
            return;
        }
        self.stall_count = self.stall_count.saturating_add(1);
        if self.stall_count >= STALL_BLAND {
            self.rule = RatioRule::Bland;
        }
    }

    /// Returns `true`, spending one allowance, when a stalled solve should be perturbed.
    pub(super) const fn take_perturbation(&mut self) -> bool {
        let due = self.stall_count == STALL_PERTURB && self.perturbations < MAX_PERTURBATIONS;
        if due {
            self.perturbations += 1;
            self.stall_count = 0;
        }
        due
    }

    /// Returns `true` when degenerate pivots exceed any plausible useful count.
    pub(super) fn is_exhausted(&self, col_count: usize) -> bool {
        let per_col = usize_to_u64(col_count).saturating_mul(STALL_LIMIT_PER_COL);
        self.stall_count > STALL_LIMIT.saturating_add(per_col)
    }

    /// Counts one terminal clean-up, returning `false` once the allowance is spent.
    pub(super) const fn begin_clean_up(&mut self) -> bool {
        self.clean_ups = self.clean_ups.saturating_add(1);
        self.clean_ups <= MAX_CLEAN_UPS
    }

    /// Counts one failed pivot attempt, returning `false` once the allowance is spent.
    pub(super) const fn begin_retry(&mut self) -> bool {
        self.singular_retries = self.singular_retries.saturating_add(1);
        self.singular_retries <= MAX_SINGULAR_RETRIES
    }

    /// Counts one return to the logical basis, returning `false` once the allowance is spent.
    pub(super) const fn begin_logical_reset(&mut self) -> bool {
        self.logical_resets = self.logical_resets.saturating_add(1);
        self.logical_resets <= MAX_LOGICAL_RESETS
    }
}
