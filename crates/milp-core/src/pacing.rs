//! Pure deterministic, outcome-driven heuristic allowance pacing.
//!
//! Computes prefix-invariant per-rule [`Work`] allowances strictly from committed work
//! counters, processed node counts, empirical success/attempt counts, and the current
//! primal-dual relative gap. Remaining global budgets and wall-clock time are never read.

use crate::clock::Work;
use crate::units::{FiniteF64, PerMille, finite_f64};
use crate::util::{f64_to_u64_saturating, u64_to_f64};

/// Relative primal-dual gap threshold separating wide-gap exploration (`2.0`)
/// from moderate/closing refinement (`1.0`).
pub const WIDE_GAP_THRESHOLD: FiniteF64 = finite_f64!(0.20);

/// Node-count denominator scale controlling smooth decay of root credit.
pub const ROOT_CREDIT_NODE_SCALE: FiniteF64 = finite_f64!(1_000.0);

const TWO_SCALE: FiniteF64 = finite_f64!(2.0);

/// Default share of cumulative LP work credited per unit of ROI factor (`50/1000 = 5%`).
pub const DEFAULT_LP_WORK_SHARE: PerMille = PerMille::new(50);

/// Default damping share applied to cumulative LP work and remaining allowance per call (`100/1000 = 10%`).
pub const DEFAULT_CALL_SLICE_SHARE: PerMille = PerMille::new(100);

/// Outcome counts for non-zero-work rule invocations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TrialStats {
    /// Empirical improving outcomes.
    pub successes: u64,
    /// Empirical non-improving outcomes.
    pub failures: u64,
}

impl TrialStats {
    /// Total non-zero-work attempts (`successes.saturating_add(failures)`).
    #[must_use]
    pub const fn calls(self) -> u64 {
        self.successes.saturating_add(self.failures)
    }

    /// Returns the Laplace-smoothed ROI factor `1.0 + 4.0 * (s + 1) / (n + 1)` in `[1.0, 5.0]`.
    #[must_use]
    pub fn roi_factor(self) -> FiniteF64 {
        let calls = self.calls();
        let num = u64_to_f64(self.successes.saturating_add(1));
        let den = u64_to_f64(calls.saturating_add(1));
        let value = 1.0 + 4.0 * (num / den);
        FiniteF64::new(value).unwrap_or(FiniteF64::ONE)
    }
}

/// Primal-dual gap state driving the pacing regime multiplier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GapState {
    /// No finite incumbent or dual bound exists yet (`2.0`).
    Open,
    /// A finite relative gap is known (`2.0` if `> 0.20`, `1.0` if `<= 0.20`, `0.0` if `<= 0.0`).
    Finite(FiniteF64),
    /// The active primal-dual gap is closed (`0.0`).
    Closed,
}

impl GapState {
    /// Returns the gap regime multiplier: `0.0` when closed or non-positive, `2.0` when open or
    /// wide (`> 0.20`), and `1.0` for moderate/closing gaps (`<= 0.20`).
    #[must_use]
    pub fn regime_multiplier(self) -> FiniteF64 {
        match self {
            GapState::Closed => FiniteF64::ZERO,
            GapState::Open => TWO_SCALE,
            GapState::Finite(gap) if gap <= FiniteF64::ZERO => FiniteF64::ZERO,
            GapState::Finite(gap) if gap > WIDE_GAP_THRESHOLD => TWO_SCALE,
            GapState::Finite(_) => FiniteF64::ONE,
        }
    }
}

/// Search-wide deterministic context read by [`RuleAllowance::compute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SearchContext {
    /// Cumulative committed LP work.
    pub total_lp_work: Work,
    /// Committed processed search node count.
    pub nodes_processed: u64,
    /// Active primal-dual gap state.
    pub gap: GapState,
}

/// Per-rule empirical work and outcome history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RuleHistory {
    /// Empirical improving and non-improving outcomes.
    pub trials: TrialStats,
    /// Cumulative work already spent by this rule.
    pub spent: Work,
    /// Prior cost estimate used before the first non-zero-work attempt (`calls == 0`).
    pub prior_cost: Work,
}

/// Policy parameters governing a rule's deterministic work allowance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RulePacingPolicy {
    /// Initial root credit granted before cumulative LP work dominates.
    pub root_credit: Work,
    /// Lower bound on `min_useful` (still clamped by `per_call_cap` when present).
    pub min_useful_floor: Work,
    /// Optional hard cap on a single call slice.
    pub per_call_cap: Option<Work>,
    /// When `true` and funded, floors the damped call slice at `min(min_useful, remaining)`.
    pub use_min_useful_floor: bool,
    /// Share of cumulative LP work credited per unit of ROI factor.
    pub lp_work_share: PerMille,
    /// Damping share applied to cumulative LP work and remaining allowance for one slice.
    pub call_slice_share: PerMille,
}

/// Decision on whether a rule is funded to run its next call slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LaunchDecision {
    /// Funded to run with the recommended single-call slice.
    Launch(Work),
    /// Not funded to run.
    Hold,
}

impl LaunchDecision {
    /// Returns `true` when the rule is funded to launch.
    #[must_use]
    pub const fn can_launch(self) -> bool {
        matches!(self, LaunchDecision::Launch(_))
    }

    /// Returns the recommended single-call slice (`Work::ZERO` when held).
    #[must_use]
    pub const fn call_slice(self) -> Work {
        match self {
            LaunchDecision::Launch(slice) => slice,
            LaunchDecision::Hold => Work::ZERO,
        }
    }
}

/// Output of evaluating the deterministic per-rule allowance formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RuleAllowance {
    /// Laplace-smoothed outcome multiplier in `[1.0, 5.0]`.
    pub roi: FiniteF64,
    /// Gap regime multiplier in `{0.0, 1.0, 2.0}`.
    pub regime: FiniteF64,
    /// Total cumulative work allowance.
    pub allowance: Work,
    /// Remaining unspent allowance (`allowance.saturating_sub(spent)`).
    pub remaining: Work,
    /// Anti-fragmentation floor clamped by `per_call_cap` when present.
    pub min_useful: Work,
    /// Launch decision carrying the recommended call slice when funded.
    pub decision: LaunchDecision,
}

impl RuleAllowance {
    /// Evaluates the deterministic allowance, anti-fragmentation gate, and call slice.
    #[must_use]
    pub fn compute(
        search: SearchContext,
        history: RuleHistory,
        policy: RulePacingPolicy,
    ) -> RuleAllowance {
        let roi = history.trials.roi_factor();
        let regime = search.gap.regime_multiplier();

        let allowance = if regime == FiniteF64::ZERO {
            Work::ZERO
        } else {
            let decay = 1.0 + u64_to_f64(search.nodes_processed) / ROOT_CREDIT_NODE_SCALE.get();
            let root_term = u64_to_f64(policy.root_credit.get()) / decay;
            let lp_credit = search.total_lp_work.scale(policy.lp_work_share);
            let lp_term = u64_to_f64(lp_credit.get()) * roi.get();
            Work::new(f64_to_u64_saturating((root_term + lp_term) * regime.get()))
        };

        let remaining = allowance.saturating_sub(history.spent);
        let calls = history.trials.calls();
        let raw_min = if calls > 0 {
            let doubled = u128::from(history.spent.get()) * 2;
            let avg = doubled / u128::from(calls);
            Work::new(crate::util::saturating_u64(avg))
        } else {
            history.prior_cost
        };
        let mut min_useful = raw_min.max(policy.min_useful_floor);
        if let Some(cap) = policy.per_call_cap {
            min_useful = min_useful.min(cap);
        }

        let lp_damped = search.total_lp_work.scale(policy.call_slice_share);
        let rem_damped = remaining.scale(policy.call_slice_share);
        let damped = lp_damped.min(rem_damped);
        let mut slice = if policy.use_min_useful_floor {
            damped.max(min_useful.min(remaining))
        } else {
            damped
        };
        if let Some(cap) = policy.per_call_cap {
            slice = slice.min(cap);
        }

        let can_launch = regime > FiniteF64::ZERO
            && !remaining.is_zero()
            && remaining >= min_useful
            && !slice.is_zero();
        let decision = if can_launch {
            LaunchDecision::Launch(slice)
        } else {
            LaunchDecision::Hold
        };

        RuleAllowance {
            roi,
            regime,
            allowance,
            remaining,
            min_useful,
            decision,
        }
    }
}
