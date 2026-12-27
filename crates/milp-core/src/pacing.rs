//! Pure deterministic, outcome-driven heuristic allowance pacing.
//!
//! Computes prefix-invariant per-rule work allowances strictly from committed
//! `DetClock` work counters, processed node counts, empirical success and
//! non-zero-work attempt counts, and the current primal-dual relative gap.
//! Wall-clock timers and remaining global budgets are never consulted.

/// Relative primal-dual gap threshold separating wide-gap exploration (`2.0`)
/// from moderate/closing refinement (`1.0`).
pub const WIDE_GAP_THRESHOLD: f64 = 0.20;

/// Node-count denominator scale controlling smooth decay of root credit.
pub const ROOT_CREDIT_NODE_SCALE: f64 = 1_000.0;

/// Base fraction of cumulative LP work credited per unit of ROI factor.
pub const LP_WORK_SHARE: f64 = 0.05;

/// Divisor capping one call slice at a fraction of cumulative LP work.
pub const PER_CALL_LP_DIVISOR: u64 = 10;

/// Divisor capping one call slice at a fraction of remaining unspent allowance.
pub const PER_CALL_REMAINING_DIVISOR: u64 = 10;

/// Inputs to [`RuleAllowance::compute`], all sourced from committed deterministic state.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleAllowanceInput {
    /// Initial root credit in `DetClock` sub-ticks.
    pub root_credit_sub_ticks: u64,
    /// Cumulative committed LP work in `DetClock` sub-ticks.
    pub cum_lp_work_sub_ticks: u64,
    /// Committed processed search node count.
    pub nodes_processed: u64,
    /// Empirical improving outcomes (`s`).
    pub successes: u64,
    /// Empirical non-zero-work attempts (`n = s + failures`).
    pub calls: u64,
    /// Cumulative `DetClock` sub-ticks spent by this rule (`w_spent`).
    pub spent_sub_ticks: u64,
    /// Prior cost in sub-ticks used before the first non-zero-work attempt (`n == 0`).
    pub prior_cost_sub_ticks: u64,
    /// Relative primal-dual gap (`None` when no incumbent or dual bound is finite).
    pub relative_gap: Option<f64>,
    /// Whether the active primal-dual gap is closed (forces regime multiplier `0.0`).
    pub gap_closed: bool,
    /// Optional hard lower bound on `min_useful_sub_ticks` (still clamped by
    /// `per_call_cap_sub_ticks` when present), e.g., one useful LNS call cost so cheap early
    /// rejections cannot shrink `2 * w_spent / n` below what the rule needs to finish its root LP.
    pub min_useful_floor_sub_ticks: u64,
    /// Optional per-call hard cap (for example `submip_work_cap` on LNS rules).
    pub per_call_cap_sub_ticks: Option<u64>,
    /// When `true` and `can_launch`, floors the damped call slice at
    /// `min_useful_sub_ticks.min(remaining_sub_ticks)`.
    pub floor_min_useful: bool,
}

/// Result of evaluating the unified per-rule outcome-driven allowance formula.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RuleAllowance {
    /// Laplace-smoothed outcome multiplier in `[1.0, 5.0]`.
    pub roi: f64,
    /// Gap regime multiplier in `{0.0, 1.0, 2.0}`.
    pub regime: f64,
    /// Total cumulative work allowance in `DetClock` sub-ticks.
    pub allowance_sub_ticks: u64,
    /// Remaining unspent allowance (`allowance.saturating_sub(spent)`).
    pub remaining_sub_ticks: u64,
    /// Anti-fragmentation floor: `max(2 * w_spent / n (when n > 0) else prior_cost, min_useful_floor)`,
    /// clamped by `per_call_cap_sub_ticks` when present.
    pub min_useful_sub_ticks: u64,
    /// Whether the rule is funded to launch (`regime > 0.0 && remaining > 0 && remaining >= min_useful && call_slice > 0`).
    pub can_launch: bool,
    /// Recommended per-call slice in `DetClock` sub-ticks (`0` when `!can_launch`).
    pub call_slice_sub_ticks: u64,
}

/// Returns the Laplace-smoothed ROI factor `1.0 + 4.0 * (s + 1) / (n + 1)` in `[1.0, 5.0]`.
#[must_use]
pub fn roi_factor(successes: u64, calls: u64) -> f64 {
    let s = successes.min(calls);
    1.0 + 4.0 * ((s.saturating_add(1)) as f64) / ((calls.saturating_add(1)) as f64)
}

/// Returns the gap regime multiplier: `0.0` when closed, `2.0` when open or wide (`> 0.20`),
/// and `1.0` for moderate/closing gaps (`<= 0.20`).
#[must_use]
pub fn regime_multiplier(relative_gap: Option<f64>, gap_closed: bool) -> f64 {
    if gap_closed || relative_gap.is_some_and(|g| g.is_finite() && g <= 0.0) {
        0.0
    } else if relative_gap.is_none_or(|g| !g.is_finite() || g > WIDE_GAP_THRESHOLD) {
        2.0
    } else {
        1.0
    }
}

impl RuleAllowance {
    /// Evaluates the unified deterministic allowance, anti-fragmentation gate, and call slice.
    #[must_use]
    pub fn compute(input: RuleAllowanceInput) -> Self {
        let roi = roi_factor(input.successes, input.calls);
        let regime = regime_multiplier(input.relative_gap, input.gap_closed);
        let allowance_sub_ticks = if regime == 0.0 {
            0
        } else {
            let root_term = (input.root_credit_sub_ticks as f64)
                / ((input.nodes_processed as f64) / ROOT_CREDIT_NODE_SCALE + 1.0);
            let lp_term = LP_WORK_SHARE * roi * (input.cum_lp_work_sub_ticks as f64);
            let total = regime * (root_term + lp_term);
            if !total.is_finite() || total <= 0.0 {
                0
            } else {
                total.round().clamp(0.0, u64::MAX as f64) as u64
            }
        };
        let remaining_sub_ticks = allowance_sub_ticks.saturating_sub(input.spent_sub_ticks);
        let raw_min_useful = if input.calls > 0 {
            let doubled = u128::from(input.spent_sub_ticks) * 2;
            u64::try_from(doubled / u128::from(input.calls)).unwrap_or(u64::MAX)
        } else {
            input.prior_cost_sub_ticks
        }
        .max(input.min_useful_floor_sub_ticks);
        let min_useful_sub_ticks = match input.per_call_cap_sub_ticks {
            Some(cap) => raw_min_useful.min(cap),
            None => raw_min_useful,
        };
        let damped = (remaining_sub_ticks / PER_CALL_REMAINING_DIVISOR)
            .min(input.cum_lp_work_sub_ticks / PER_CALL_LP_DIVISOR);
        let preliminary_slice = if input.floor_min_useful {
            damped.max(min_useful_sub_ticks.min(remaining_sub_ticks))
        } else {
            damped
        };
        let call_slice_raw = match input.per_call_cap_sub_ticks {
            Some(cap) => preliminary_slice.min(cap),
            None => preliminary_slice,
        };
        let can_launch = regime > 0.0
            && input.per_call_cap_sub_ticks != Some(0)
            && remaining_sub_ticks > 0
            && remaining_sub_ticks >= min_useful_sub_ticks
            && call_slice_raw > 0;
        let call_slice_sub_ticks = if can_launch { call_slice_raw } else { 0 };

        Self {
            roi,
            regime,
            allowance_sub_ticks,
            remaining_sub_ticks,
            min_useful_sub_ticks,
            can_launch,
            call_slice_sub_ticks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_factor_scales_continuously_within_unit_to_five_bounds() {
        let fresh = roi_factor(0, 0);
        assert!((fresh - 5.0).abs() < 1e-12);
        let all_hits = roi_factor(10, 10);
        assert!((all_hits - 5.0).abs() < 1e-12);
        let half = roi_factor(4, 9);
        assert!((half - 3.0).abs() < 1e-12);
        let many_fails = roi_factor(0, 3_999);
        assert!((many_fails - 1.001).abs() < 1e-12);
        assert!(many_fails > 1.0 && many_fails < 1.01);
        // Defensive clamp if caller passes successes > calls.
        assert!((roi_factor(5, 2) - 5.0).abs() < 1e-12);

        let mut prev = fresh;
        for failures in 1_u64..=50 {
            let cur = roi_factor(0, failures);
            assert!(cur < prev && cur > 1.0);
            prev = cur;
        }
    }

    #[test]
    fn regime_multiplier_matches_gap_bands() {
        assert_eq!(regime_multiplier(None, false), 2.0);
        assert_eq!(regime_multiplier(Some(f64::INFINITY), false), 2.0);
        assert_eq!(regime_multiplier(Some(0.50), false), 2.0);
        assert_eq!(regime_multiplier(Some(0.200_1), false), 2.0);
        assert_eq!(regime_multiplier(Some(0.20), false), 1.0);
        assert_eq!(regime_multiplier(Some(0.05), false), 1.0);
        assert_eq!(regime_multiplier(Some(0.0), false), 0.0);
        assert_eq!(regime_multiplier(Some(-0.1), false), 0.0);
        assert_eq!(regime_multiplier(Some(0.50), true), 0.0);
    }

    #[test]
    fn failing_expensive_rule_pauses_until_lp_work_restores_min_useful() {
        let base = RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 1_000_000,
            nodes_processed: 0,
            successes: 0,
            calls: 1,
            spent_sub_ticks: 100_000,
            prior_cost_sub_ticks: 50_000,
            relative_gap: Some(0.10),
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: false,
        };
        // roi = 1 + 4 * 1/2 = 3.0; allowance = 1.0 * 0.05 * 3.0 * 1_000_000 = 150_000.
        // remaining = 50_000 < min_useful = 200_000 -> paused.
        let paused = RuleAllowance::compute(base);
        assert!(!paused.can_launch);
        assert_eq!(paused.allowance_sub_ticks, 150_000);
        assert_eq!(paused.remaining_sub_ticks, 50_000);
        assert_eq!(paused.min_useful_sub_ticks, 200_000);
        assert_eq!(paused.call_slice_sub_ticks, 0);

        // Even with floor_min_useful = true, a paused rule returns call_slice == 0.
        let paused_floor = RuleAllowance::compute(RuleAllowanceInput {
            floor_min_useful: true,
            ..base
        });
        assert!(!paused_floor.can_launch);
        assert_eq!(paused_floor.call_slice_sub_ticks, 0);

        // At 1_999_990 LP work: allowance = 300_000 -> remaining = 200_000 >= 200_000.
        let just_below = RuleAllowance::compute(RuleAllowanceInput {
            cum_lp_work_sub_ticks: 1_999_990,
            ..base
        });
        assert!(!just_below.can_launch);

        let resumed_damped = RuleAllowance::compute(RuleAllowanceInput {
            cum_lp_work_sub_ticks: 2_000_000,
            ..base
        });
        assert!(resumed_damped.can_launch);
        assert_eq!(resumed_damped.allowance_sub_ticks, 300_000);
        assert_eq!(resumed_damped.remaining_sub_ticks, 200_000);
        assert_eq!(resumed_damped.call_slice_sub_ticks, 20_000);

        let resumed_floored = RuleAllowance::compute(RuleAllowanceInput {
            cum_lp_work_sub_ticks: 2_000_000,
            floor_min_useful: true,
            ..base
        });
        assert!(resumed_floored.can_launch);
        assert_eq!(resumed_floored.call_slice_sub_ticks, 200_000);
    }

    #[test]
    fn call_slice_clamps_by_lp_tenth_and_per_call_cap() {
        let base = RuleAllowanceInput {
            root_credit_sub_ticks: 100_000,
            cum_lp_work_sub_ticks: 10_000_000,
            nodes_processed: 1_000,
            successes: 5,
            calls: 5,
            spent_sub_ticks: 250_000,
            prior_cost_sub_ticks: 50_000,
            relative_gap: Some(0.50),
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: false,
        };
        let a = RuleAllowance::compute(base);
        assert!(a.can_launch);
        // remaining = 4_850_000 -> remaining / 10 = 485_000 < lp/10 = 1_000_000.
        assert_eq!(
            a.call_slice_sub_ticks,
            a.remaining_sub_ticks / PER_CALL_REMAINING_DIVISOR
        );

        // When damped >= min_useful, floor_min_useful still preserves the damper.
        let floored_large = RuleAllowance::compute(RuleAllowanceInput {
            floor_min_useful: true,
            ..base
        });
        assert_eq!(floored_large.call_slice_sub_ticks, a.call_slice_sub_ticks);

        // When damped < min_useful, floor_min_useful lifts to min_useful (still capped by cap).
        let low_lp = RuleAllowanceInput {
            root_credit_sub_ticks: 262_144,
            cum_lp_work_sub_ticks: 0,
            nodes_processed: 0,
            successes: 0,
            calls: 0,
            spent_sub_ticks: 0,
            prior_cost_sub_ticks: 200_000,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: true,
        };
        let lifted = RuleAllowance::compute(low_lp);
        assert!(lifted.can_launch);
        assert_eq!(lifted.call_slice_sub_ticks, 200_000);

        let lifted_capped = RuleAllowance::compute(RuleAllowanceInput {
            per_call_cap_sub_ticks: Some(150_000),
            ..low_lp
        });
        assert!(lifted_capped.can_launch);
        assert_eq!(lifted_capped.call_slice_sub_ticks, 150_000);

        let capped = RuleAllowance::compute(RuleAllowanceInput {
            per_call_cap_sub_ticks: Some(400_000),
            ..base
        });
        assert!(capped.can_launch);
        assert_eq!(capped.call_slice_sub_ticks, 400_000);

        let zero_cap = RuleAllowance::compute(RuleAllowanceInput {
            per_call_cap_sub_ticks: Some(0),
            ..base
        });
        assert!(!zero_cap.can_launch);
        assert_eq!(zero_cap.call_slice_sub_ticks, 0);
    }

    #[test]
    fn root_credit_decays_smoothly_with_nodes_and_is_prefix_invariant() {
        let at_root = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 100_000,
            cum_lp_work_sub_ticks: 0,
            nodes_processed: 0,
            successes: 0,
            calls: 0,
            spent_sub_ticks: 0,
            prior_cost_sub_ticks: 10_000,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: false,
        });
        let at_1k = RuleAllowance::compute(RuleAllowanceInput {
            nodes_processed: 1_000,
            ..RuleAllowanceInput {
                root_credit_sub_ticks: 100_000,
                cum_lp_work_sub_ticks: 0,
                nodes_processed: 0,
                successes: 0,
                calls: 0,
                spent_sub_ticks: 0,
                prior_cost_sub_ticks: 10_000,
                relative_gap: None,
                gap_closed: false,
                min_useful_floor_sub_ticks: 0,
                per_call_cap_sub_ticks: None,
                floor_min_useful: false,
            }
        });
        assert_eq!(at_root.allowance_sub_ticks, 200_000);
        assert_eq!(at_1k.allowance_sub_ticks, 100_000);
        // Identical inputs always yield bit-identical results.
        assert_eq!(
            at_1k,
            RuleAllowance::compute(RuleAllowanceInput {
                root_credit_sub_ticks: 100_000,
                cum_lp_work_sub_ticks: 0,
                nodes_processed: 1_000,
                successes: 0,
                calls: 0,
                spent_sub_ticks: 0,
                prior_cost_sub_ticks: 10_000,
                relative_gap: None,
                gap_closed: false,
                min_useful_floor_sub_ticks: 0,
                per_call_cap_sub_ticks: None,
                floor_min_useful: false,
            })
        );
    }

    #[test]
    fn min_useful_clamps_to_per_call_cap_and_requires_positive_remaining_and_slice() {
        // After a single call hits the 2_097_152 per-call cap, raw 2 * w / n = 4_194_304
        // must clamp to the cap so future calls are not permanently demand-doubled.
        let cap = 2_097_152_u64;
        let clamped = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 20_000_000,
            nodes_processed: 0,
            successes: 0,
            calls: 1,
            spent_sub_ticks: cap,
            prior_cost_sub_ticks: 100_000,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: Some(cap),
            floor_min_useful: true,
        });
        assert_eq!(clamped.min_useful_sub_ticks, cap);
        assert!(clamped.can_launch);
        assert_eq!(clamped.call_slice_sub_ticks, cap);

        // Zero remaining allowance cannot launch even when min_useful == 0.
        let zero_rem = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 0,
            nodes_processed: 0,
            successes: 0,
            calls: 0,
            spent_sub_ticks: 0,
            prior_cost_sub_ticks: 0,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: true,
        });
        assert!(!zero_rem.can_launch);
        assert_eq!(zero_rem.call_slice_sub_ticks, 0);

        // Positive remaining whose damped slice rounds down to zero cannot launch.
        let zero_slice = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 9,
            nodes_processed: 0,
            successes: 0,
            calls: 0,
            spent_sub_ticks: 0,
            prior_cost_sub_ticks: 0,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 0,
            per_call_cap_sub_ticks: None,
            floor_min_useful: false,
        });
        assert!(zero_slice.remaining_sub_ticks > 0);
        assert!(!zero_slice.can_launch);
        assert_eq!(zero_slice.call_slice_sub_ticks, 0);

        // min_useful_floor_sub_ticks keeps min_useful above 2 * w / n after cheap early rejections,
        // still clamped by per_call_cap_sub_ticks.
        let floored = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 1_000_000,
            nodes_processed: 0,
            successes: 0,
            calls: 1,
            spent_sub_ticks: 100,
            prior_cost_sub_ticks: 100,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: 400_000,
            per_call_cap_sub_ticks: Some(cap),
            floor_min_useful: true,
        });
        assert_eq!(floored.min_useful_sub_ticks, 400_000);
        // roi=3.0, regime=2.0 -> allowance=300_000, remaining=299_900 < 400_000.
        assert!(!floored.can_launch);
        assert_eq!(floored.call_slice_sub_ticks, 0);

        let floored_capped = RuleAllowance::compute(RuleAllowanceInput {
            root_credit_sub_ticks: 0,
            cum_lp_work_sub_ticks: 20_000_000,
            nodes_processed: 0,
            successes: 0,
            calls: 1,
            spent_sub_ticks: 100,
            prior_cost_sub_ticks: 100,
            relative_gap: None,
            gap_closed: false,
            min_useful_floor_sub_ticks: cap.saturating_mul(2),
            per_call_cap_sub_ticks: Some(cap),
            floor_min_useful: true,
        });
        assert_eq!(floored_capped.min_useful_sub_ticks, cap);
        assert!(floored_capped.can_launch);
        assert_eq!(floored_capped.call_slice_sub_ticks, cap);
    }
}
