//! Pure deterministic, outcome-driven heuristic allowance pacing.
//!
//! Computes prefix-invariant per-rule [`Work`] allowances strictly from committed work
//! counters, processed node counts, empirical success/attempt counts, and the current
//! primal-dual relative gap. Remaining global budgets and wall-clock time are never read.

use crate::clock::Work;
use crate::units::{FiniteF64, PerMille};

/// Relative primal-dual gap threshold separating wide-gap exploration (`2.0`)
/// from moderate/closing refinement (`1.0`).
pub const WIDE_GAP_THRESHOLD: FiniteF64 = match FiniteF64::new(0.20) {
    Ok(value) => value,
    Err(_) => FiniteF64::ZERO,
};

/// Node-count denominator scale controlling smooth decay of root credit.
pub const ROOT_CREDIT_NODE_SCALE: f64 = 1_000.0;

/// Default share of cumulative LP work credited per unit of ROI factor (`50/1000 = 5%`).
pub const DEFAULT_LP_WORK_SHARE: PerMille = PerMille::new(50);

/// Default damping share applied to cumulative LP work and remaining allowance per call (`100/1000 = 10%`).
pub const DEFAULT_CALL_SLICE_SHARE: PerMille = PerMille::new(100);

/// Inputs to [`RuleAllowance::compute`], typed cleanly without raw work integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RuleAllowanceInput {
    /// Initial root credit granted before cumulative LP work dominates.
    pub root_credit: Work,
    /// Cumulative committed LP work.
    pub cum_lp_work: Work,
    /// Committed processed search node count.
    pub nodes_processed: u64,
    /// Empirical improving outcomes (`s`).
    pub successes: u64,
    /// Empirical non-zero-work attempts (`n = s + failures`).
    pub calls: u64,
    /// Cumulative work already spent by this rule.
    pub spent: Work,
    /// Prior cost estimate used before the first non-zero-work attempt (`calls == 0`).
    pub prior_cost: Work,
    /// Relative primal-dual gap (`None` when no finite incumbent or dual bound exists).
    pub relative_gap: Option<FiniteF64>,
    /// Whether the active primal-dual gap is closed (forces regime multiplier `0.0`).
    pub gap_closed: bool,
    /// Lower bound on `min_useful` (still clamped by `per_call_cap` when present).
    pub min_useful_floor: Work,
    /// Optional hard cap on a single call slice.
    pub per_call_cap: Option<Work>,
    /// When `true` and funded, floors the damped call slice at `min(min_useful, remaining)`.
    pub floor_min_useful: bool,
    /// Share of cumulative LP work credited per unit of ROI factor.
    pub lp_work_share: PerMille,
    /// Damping share applied to cumulative LP work and remaining allowance for one slice.
    pub call_slice_share: PerMille,
}

/// Output of evaluating the deterministic per-rule allowance formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
    /// Whether the rule is funded to launch.
    pub can_launch: bool,
    /// Recommended single-call slice (`Work::ZERO` when `!can_launch`).
    pub call_slice: Work,
}

/// Returns the Laplace-smoothed ROI factor `1.0 + 4.0 * (s + 1) / (n + 1)` in `[1.0, 5.0]`.
#[must_use]
pub fn roi_factor(successes: u64, calls: u64) -> FiniteF64 {
    let s = successes.min(calls);
    let num = u64_to_f64(s.saturating_add(1));
    let den = u64_to_f64(calls.saturating_add(1));
    let value = 1.0 + 4.0 * (num / den);
    FiniteF64::new(value).unwrap_or(FiniteF64::ONE)
}

/// Returns the gap regime multiplier: `0.0` when closed, `2.0` when open or wide (`> 0.20`),
/// and `1.0` for moderate/closing gaps (`<= 0.20`).
#[must_use]
pub fn regime_multiplier(relative_gap: Option<FiniteF64>, gap_closed: bool) -> FiniteF64 {
    if gap_closed || relative_gap.is_some_and(|g| g <= FiniteF64::ZERO) {
        FiniteF64::ZERO
    } else if relative_gap.is_none_or(|g| g > WIDE_GAP_THRESHOLD) {
        FiniteF64::new(2.0).unwrap_or(FiniteF64::ONE)
    } else {
        FiniteF64::ONE
    }
}

impl RuleAllowance {
    /// Evaluates the deterministic allowance, anti-fragmentation gate, and call slice.
    #[must_use]
    pub fn compute(input: RuleAllowanceInput) -> RuleAllowance {
        let roi = roi_factor(input.successes, input.calls);
        let regime = regime_multiplier(input.relative_gap, input.gap_closed);

        let allowance = if regime == FiniteF64::ZERO {
            Work::ZERO
        } else {
            let decay = 1.0 + u64_to_f64(input.nodes_processed) / ROOT_CREDIT_NODE_SCALE;
            let root_term = u64_to_f64(input.root_credit.get()) / decay;
            let lp_credit = input.cum_lp_work.scale(input.lp_work_share);
            let lp_term = u64_to_f64(lp_credit.get()) * roi.get();
            Work::new(f64_to_u64_saturating((root_term + lp_term) * regime.get()))
        };

        let remaining = allowance.saturating_sub(input.spent);
        let raw_min = if input.calls > 0 {
            let doubled = u128::from(input.spent.get()) * 2;
            let avg = doubled / u128::from(input.calls);
            Work::new(u64::try_from(avg).unwrap_or(u64::MAX))
        } else {
            input.prior_cost
        };
        let mut min_useful = raw_min.max(input.min_useful_floor);
        if let Some(cap) = input.per_call_cap {
            min_useful = min_useful.min(cap);
        }

        let lp_damped = input.cum_lp_work.scale(input.call_slice_share);
        let rem_damped = remaining.scale(input.call_slice_share);
        let damped = lp_damped.min(rem_damped);
        let mut slice = if input.floor_min_useful {
            damped.max(min_useful.min(remaining))
        } else {
            damped
        };
        if let Some(cap) = input.per_call_cap {
            slice = slice.min(cap);
        }

        let can_launch = regime > FiniteF64::ZERO
            && !remaining.is_zero()
            && remaining >= min_useful
            && !slice.is_zero();
        let call_slice = if can_launch { slice } else { Work::ZERO };

        RuleAllowance {
            roi,
            regime,
            allowance,
            remaining,
            min_useful,
            can_launch,
            call_slice,
        }
    }
}

/// Lossless-below-`2^53` `u64` to `f64` conversion without truncating/precision-loss casts.
fn u64_to_f64(value: u64) -> f64 {
    let hi = u32::try_from(value >> 32).unwrap_or(0);
    let lo = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

/// Bit-exact saturating truncation of `f64` to `u64` (`<= 0`, `-0.0`, or `NaN` -> `0`; `>= 2^64` or `+inf` -> `u64::MAX`).
fn f64_to_u64_saturating(value: f64) -> u64 {
    let bits = value.to_bits();
    let sign = bits >> 63;
    let biased_exp = (bits >> 52) & 0x7FF;
    let mantissa = bits & 0x000F_FFFF_FFFF_FFFF;

    if biased_exp == 0x7FF && mantissa != 0 {
        return 0;
    }
    if sign == 1 || biased_exp < 1_023 {
        return 0;
    }
    let exp = biased_exp - 1_023;
    if exp >= 64 {
        return u64::MAX;
    }
    let significand = (1_u64 << 52) | mantissa;
    if exp >= 52 {
        significand << (exp - 52)
    } else {
        significand >> (52 - exp)
    }
}
