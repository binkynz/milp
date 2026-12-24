//! Strong-branching work budgets, adaptive probe policies, and ordered index cursor helpers.

use milp_core::util;
use milp_model::kernel::metrics;
use milp_model::policy;

use crate::branch::{self, strong_cache};

#[derive(Clone, Copy, Debug)]
pub(super) struct SbBudget {
    pub(super) allow_sb: bool,
    pub(super) eff_lookahead: usize,
    pub(super) max_probes: usize,
    pub(super) work_cap: u64,
}

/// Merge cursor answering "first position of `key` in an insertion-ordered key list" for a
/// sequence of non-decreasing query keys, in `O(P log P)` setup plus `O(P + Q)` total queries
/// instead of `O(P)` per query from a linear `find`.
///
/// Positions are stably sorted by key, so among equal keys the earliest inserted position is
/// returned, which is exactly the element a front-to-back `find` would yield.
pub(super) struct FirstIndexCursor<'a, K> {
    order: &'a [(K, usize)],
    pos: usize,
}

impl<'a, K: Ord + Copy> FirstIndexCursor<'a, K> {
    pub(super) fn fill_order(keys: impl Iterator<Item = K>, order: &mut Vec<(K, usize)>) {
        order.clear();
        order.extend(keys.enumerate().map(|(idx, key)| (key, idx)));
        if order.len() > 1 {
            order.sort_by_key(|&(key, _)| key);
        }
    }

    pub(super) const fn from_sorted(order: &'a [(K, usize)]) -> Self {
        Self { order, pos: 0 }
    }

    /// Returns the first inserted position whose key equals `key`; successive calls must pass
    /// non-decreasing keys.
    pub(super) fn seek(&mut self, key: K) -> Option<usize> {
        while let Some(&(k, _)) = self.order.get(self.pos) {
            if k >= key {
                break;
            }
            self.pos = self.pos.saturating_add(1);
        }
        self.order
            .get(self.pos)
            .and_then(|&(k, idx)| (k == key).then_some(idx))
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SbBudgetContext {
    pub(super) resolve_pass: usize,
    pub(super) was_in_cooldown: bool,
    pub(super) total_eligible: usize,
    pub(super) unreliable_count: usize,
    pub(super) total_integer_cols: usize,
    pub(super) zero_gain_streak: u32,
    pub(super) active_workers: usize,
    pub(super) top_unreliable_frac_ppm: u64,
}

/// Strong-branching work (sub-ticks) the search aims for: a quarter of the tree's LP work, counting
/// the root LP at most once over, plus a warmup floor.
pub(crate) fn target_sb_sub_ticks(search_metrics: &metrics::Metrics) -> u64 {
    let root_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::RootLp);
    let node_lp_sub = search_metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    let effective_lp_sub = node_lp_sub
        .saturating_add(root_lp_sub.min(node_lp_sub))
        .saturating_add(super::SB_WARMUP_FLOOR_SUB_TICKS);

    (effective_lp_sub / 4).max(1)
}

pub(super) fn compute_sb_budget_with_context(
    input: &branch::BranchInput<'_>,
    ctx: SbBudgetContext,
) -> SbBudget {
    let sb_sub = input
        .metrics
        .phase_sub_ticks(metrics::Phase::StrongBranching);
    // No share cliff: an SB share above target shrinks probes and work smoothly via `share_ppm`.
    let mut allow_sb = (ctx.total_eligible > 1 || (input.depth == 0 && ctx.total_eligible == 1))
        && ctx.resolve_pass < 2
        && input.policy.probe.max_pivots.get() > 0
        && !ctx.was_in_cooldown;

    let depth_ppm = super::PPM_SCALE.saturating_mul(super::DEPTH_HALF_LIFE)
        / super::DEPTH_HALF_LIFE.saturating_add(u64::from(input.depth));
    let reliable_count = ctx.total_eligible.saturating_sub(ctx.unreliable_count);
    let rel_denom = ctx.total_integer_cols.max(ctx.total_eligible).max(1);
    let rel_scale_ppm = super::PPM_SCALE.saturating_sub(
        750_000_u64.saturating_mul(util::sat_u64(reliable_count))
            / u64::try_from(rel_denom).unwrap_or(1),
    );
    let target_sb_sub = target_sb_sub_ticks(input.metrics);
    // Below the root, the other workers' in-flight probes (each within the base cap) count
    // toward the share, so concurrent SB throttles on the same continuous scale.
    let workers = u64::try_from(ctx.active_workers.max(1)).unwrap_or(1);
    let in_flight_sub = if input.depth >= super::WORKER_HEADROOM_MIN_DEPTH {
        super::DEFAULT_SB_WORK_CAP_SUB_TICKS.saturating_mul(workers.saturating_sub(1))
    } else {
        0
    };
    let projected_sb_sub = sb_sub.saturating_add(in_flight_sub);
    let share_ppm = if projected_sb_sub <= target_sb_sub {
        super::PPM_SCALE
    } else {
        (target_sb_sub.saturating_mul(super::PPM_SCALE) / projected_sb_sub)
            .clamp(super::MIN_SHARE_PPM, super::PPM_SCALE)
    };
    let combined_scale_ppm =
        ((u128::from(depth_ppm) * u128::from(rel_scale_ppm) * u128::from(share_ppm))
            / (u128::from(super::PPM_SCALE) * u128::from(super::PPM_SCALE)))
        .clamp(
            u128::from(super::MIN_SB_SCALE_PPM),
            u128::from(super::PPM_SCALE),
        );
    let combined_u64 = u64::try_from(combined_scale_ppm).unwrap_or(super::PPM_SCALE);

    let base_work = super::DEFAULT_SB_WORK_CAP_SUB_TICKS;
    let min_work = super::MIN_SB_WORK_CAP_SUB_TICKS;
    let scaled_work = u64::try_from(
        (u128::from(base_work) * u128::from(share_ppm)) / u128::from(super::PPM_SCALE),
    )
    .unwrap_or(base_work)
    .clamp(min_work, base_work);
    let streak_shift = ctx.zero_gain_streak.min(8);
    let work_cap = if input.policy.sb_backoff.enabled.is_on() && streak_shift > 0 {
        let backoff_work = (base_work >> streak_shift).clamp(min_work, base_work);
        scaled_work.min(backoff_work)
    } else {
        scaled_work
    };

    let lookahead_cap = usize::try_from(input.policy.probe.lookahead_cap.get()).unwrap_or(8);
    // Patience scales smoothly in [0.5, 1.0] with the top-ranked unreliable/uninitialized fraction.
    let patience_ppm =
        500_000_u64.saturating_add(ctx.top_unreliable_frac_ppm.min(super::PPM_SCALE) / 2);
    let lookahead_scale_ppm = ((u128::from(combined_u64) * u128::from(patience_ppm))
        / u128::from(super::PPM_SCALE))
    .clamp(
        u128::from(super::MIN_SB_SCALE_PPM),
        u128::from(super::PPM_SCALE),
    );
    let eff_lookahead = scale_nonzero(
        lookahead_cap,
        u64::try_from(lookahead_scale_ppm).unwrap_or(super::PPM_SCALE),
    )
    .min(lookahead_cap);
    let scaled_probes = scale_nonzero(
        lookahead_cap.saturating_mul(super::SB_PROBE_LOOKAHEAD_MULT),
        combined_u64,
    );
    let max_probes = if ctx.resolve_pass >= 1 {
        (scaled_probes / 2).max(1)
    } else {
        scaled_probes
    };
    if eff_lookahead == 0 || max_probes == 0 {
        allow_sb = false;
    }

    SbBudget {
        allow_sb,
        eff_lookahead,
        max_probes,
        work_cap,
    }
}

pub(super) fn adaptive_probe_policy(
    probe_policy: policy::BranchProbePolicy,
    depth: u32,
    zero_gain_streak: u32,
) -> policy::BranchProbePolicy {
    let mut decayed = decay_probe_policy(probe_policy, zero_gain_streak);
    let base = decayed.base_pivots.get();
    let max = decayed.max_pivots.get().max(base);
    let depth_ppm = super::PPM_SCALE.saturating_mul(super::DEPTH_HALF_LIFE)
        / super::DEPTH_HALF_LIFE.saturating_add(u64::from(depth));
    let span = u64::from(max.saturating_sub(base));
    let bonus = u32::try_from(span.saturating_mul(depth_ppm) / super::PPM_SCALE).unwrap_or(0);
    let adaptive = base.saturating_add(bonus).min(max);
    decayed.base_pivots = policy::PositiveCount::const_new(adaptive.max(1));

    decayed
}

pub(super) fn decay_probe_policy(
    mut probe_policy: policy::BranchProbePolicy,
    zero_gain_streak: u32,
) -> policy::BranchProbePolicy {
    let streak_shift = zero_gain_streak.min(8);
    if streak_shift > 0 {
        let base_floor = super::DEFAULT_PROBE_MIN_PIVOTS
            .min(probe_policy.base_pivots.get())
            .min(probe_policy.max_pivots.get());
        let decayed_base = (probe_policy.base_pivots.get() >> streak_shift).max(base_floor);
        let max_floor = decayed_base
            .saturating_mul(2)
            .min(probe_policy.max_pivots.get())
            .max(decayed_base.min(probe_policy.max_pivots.get()));
        let decayed_max = (probe_policy.max_pivots.get() >> streak_shift).max(max_floor);
        probe_policy.base_pivots = policy::PositiveCount::const_new(decayed_base);
        probe_policy.max_pivots = policy::PositiveCount::const_new(decayed_max);
    }

    probe_policy
}

pub(super) fn scale_nonzero(base: usize, scale_ppm: u64) -> usize {
    if base == 0 {
        return 0;
    }
    let scaled = (u128::from(util::sat_u64(base))
        .saturating_mul(u128::from(scale_ppm))
        .saturating_add(u128::from(super::PPM_SCALE / 2)))
        / u128::from(super::PPM_SCALE);

    usize::try_from(scaled).unwrap_or(usize::MAX).max(1)
}

pub(super) fn cached_arm_is_productive(
    arm: &strong_cache::CachedArmOutcome,
    parent_obj: f64,
) -> bool {
    let gain_eps = 1.0e-9_f64.max(parent_obj.abs() * 1.0e-6);
    match arm {
        strong_cache::CachedArmOutcome::Fathomed { .. } => true,
        strong_cache::CachedArmOutcome::Optimal { gain, .. } => *gain > gain_eps,
        strong_cache::CachedArmOutcome::Unsolved { .. } => false,
    }
}
