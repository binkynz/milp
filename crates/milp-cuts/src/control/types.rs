//! Public control types, budgets, stop reasons, summaries, and density thresholds.

use milp_model::policy;

const BASE_MIN_EFFICACY: f64 = 1e-4;
const MAX_DENSITY_EFFICACY: f64 = 2e-4;
const EFFICACY_KNOTS: [f64; 11] = [
    1.0e-4, 1.1e-4, 1.2e-4, 1.3e-4, 1.4e-4, 1.5e-4, 1.6e-4, 1.7e-4, 1.8e-4, 1.9e-4, 2.0e-4,
];

/// Search context governing cut-loop pass intensity and smooth tail-off limits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContextMode {
    /// Root relaxation separation loop before branching begins.
    Root,
    /// Search-tree node separation pass at tree `depth`.
    TreeNode {
        /// Zero-based search-tree depth.
        depth: u32,
    },
}

/// Shared monotonic resource budget `(cuts_remaining, nnz_remaining, work_remaining)`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundBudget {
    /// Remaining accepted cuts permitted in this round.
    pub cuts_remaining: usize,
    /// Remaining matrix non-zeros permitted across accepted cuts.
    pub nnz_remaining: usize,
    /// Remaining deterministic `DetClock` sub-ticks allotted to separation work.
    pub work_remaining: u64,
}

impl RoundBudget {
    /// Creates a new [`RoundBudget`].
    #[must_use]
    pub const fn new(cuts_remaining: usize, nnz_remaining: usize, work_remaining: u64) -> Self {
        Self {
            cuts_remaining,
            nnz_remaining,
            work_remaining,
        }
    }

    /// Deducts committed cuts, nonzeros, and work monotonically (saturating at zero).
    pub fn consume(&mut self, cuts: usize, nnz: usize, work: u64) {
        self.cuts_remaining = self.cuts_remaining.saturating_sub(cuts);
        self.nnz_remaining = self.nnz_remaining.saturating_sub(nnz);
        self.work_remaining = self.work_remaining.saturating_sub(work);
    }

    /// Returns `true` when cuts or work budget has reached zero.
    #[must_use]
    pub const fn exhausted(&self) -> bool {
        self.cuts_remaining == 0 || self.work_remaining == 0
    }
}

/// Reasons a cutting-plane loop cleanly stops and hands off control to Branch-and-Cut.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StopReason {
    /// Master cuts switch disabled or round budget disabled (e.g., zero configured rounds).
    Disabled,
    /// Maximum configured root or node rounds reached smoothly.
    MaxRounds,
    /// No active family separated any violated cut in this pass.
    NoCutsFound,
    /// Work-normalized relative dual-bound gain fell below the configured ROI threshold.
    TailOff,
    /// Shared deterministic work, cut-count, or nonzero budget exhausted.
    BudgetExhausted,
    /// Cooperative cancellation flag observed.
    Cancelled,
}

/// Clean handoff state produced when transitioning out of cutting planes into branching.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BranchTransition {
    /// Always `false` upon transition so downstream branching sees separation flags zeroed.
    pub cuts_active: bool,
    /// Why the cut loop terminated.
    pub reason: StopReason,
    /// Total rounds completed in this controller lifetime.
    pub rounds_completed: u32,
    /// Cumulative cuts applied across rounds.
    pub total_cuts_applied: usize,
    /// Final escalation strategy reached before handoff.
    pub final_strategy: policy::CutStrategy,
}

/// Decision returned by [`super::CutLoopController::record_round`] after evaluating ROI and budgets.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CutLoopDecision {
    /// Continue with another separation round under updated strategy and budget.
    Continue {
        /// Escalated or maintained separation strategy for the next pass.
        strategy: policy::CutStrategy,
        /// Per-round budget allocated for the next pass.
        next_budget: RoundBudget,
    },
    /// Conclude cutting planes and hand off cleanly to Branch-and-Cut.
    Stop(BranchTransition),
}

/// Worker-local cutting-plane round summary emitted at epoch barriers for deterministic merge.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerRoundSummary {
    /// Cuts applied by this worker during the barrier epoch.
    pub cuts_applied: usize,
    /// Matrix non-zeros added by this worker during the barrier epoch.
    pub nnz_applied: usize,
    /// Deterministic separation work ticks charged by this worker during the barrier epoch.
    pub work_spent: u64,
    /// Rounds executed in this epoch (`0` or `>= 1`).
    pub rounds_completed: u32,
}

impl WorkerRoundSummary {
    /// Creates a [`WorkerRoundSummary`] emitted at an epoch synchronization barrier.
    #[must_use]
    pub const fn new(
        cuts_applied: usize,
        nnz_applied: usize,
        work_spent: u64,
        rounds_completed: u32,
    ) -> Self {
        Self {
            cuts_applied,
            nnz_applied,
            work_spent,
            rounds_completed,
        }
    }
}

/// Dynamic pool selection thresholds derived from rolling LP resolve work growth.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityControl {
    pub(super) min_efficacy: f64,
    pub(super) max_cosine_scale: f64,
    pub(super) round_cap_scale_milli: u32,
}

impl Default for DensityControl {
    fn default() -> Self {
        Self {
            min_efficacy: BASE_MIN_EFFICACY,
            max_cosine_scale: 1.0,
            round_cap_scale_milli: 1_000,
        }
    }
}

impl DensityControl {
    /// Returns the dynamic minimum Euclidean efficacy required for candidate cuts.
    #[must_use]
    pub const fn min_efficacy(self) -> f64 {
        self.min_efficacy
    }

    /// Returns the multiplicative scale applied to maximum allowed cosine similarity in `[0.75, 1.0]`.
    #[must_use]
    pub const fn max_cosine_scale(self) -> f64 {
        self.max_cosine_scale
    }

    /// Returns the per-round cut count cap scaling factor in per-mille `[750 ..= 1_000]`.
    #[must_use]
    pub const fn round_cap_scale_milli(self) -> u32 {
        self.round_cap_scale_milli
    }

    /// Computes dynamic density thresholds from an LP pressure in `[0 ..= 1_000]` per-mille.
    #[must_use]
    pub fn from_pressure_milli(pressure_milli: u64) -> Self {
        let clamped = pressure_milli.min(1_000);
        let clamped_u32 = u32::try_from(clamped).unwrap_or(1_000);
        let segment = usize::try_from(clamped_u32 / 100).unwrap_or(10).min(10);
        let min_efficacy = if segment >= 10 {
            MAX_DENSITY_EFFICACY
        } else {
            let lo = EFFICACY_KNOTS
                .get(segment)
                .copied()
                .unwrap_or(BASE_MIN_EFFICACY);
            let hi = EFFICACY_KNOTS
                .get(segment + 1)
                .copied()
                .unwrap_or(MAX_DENSITY_EFFICACY);
            let t = f64::from(clamped_u32 % 100) / 100.0;
            lo + (hi - lo) * t
        };
        let frac = f64::from(clamped_u32) / 1_000.0;
        let max_cosine_scale = (1.0 - 0.25 * frac).clamp(0.75, 1.0);
        let round_cap_scale_milli =
            u32::try_from(1_000_u64.saturating_sub(clamped.saturating_mul(250) / 1_000))
                .unwrap_or(750)
                .clamp(750, 1_000);

        Self {
            min_efficacy,
            max_cosine_scale,
            round_cap_scale_milli,
        }
    }
}
