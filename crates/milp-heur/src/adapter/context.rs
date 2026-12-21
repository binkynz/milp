//! Shared LP artifacts, clock marks, and mixed-integer completion-budget utilities for
//! [`super::RuleAdapter`].

use std::sync::Arc;

use milp_core::clock;
use milp_model::kernel::{metrics, model, pseudocost, regime, trail};
use milp_model::lp_bridge::{basis, direct, session};
use milp_model::policy;

use crate::{sub_presolve, submip};

#[derive(Clone, Copy, Default)]
pub(crate) struct RunControl<'a> {
    pub(crate) cancel: Option<&'a clock::CancelToken>,
    pub(crate) sub_presolver: Option<&'a dyn sub_presolve::SubPresolver>,
    pub(crate) sub_solver: Option<&'a dyn submip::SubSolveRunner>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct LpRelaxationRefs<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) warm_basis: Option<&'a basis::BasisState>,
    pub(crate) lowered: Option<&'a Arc<direct::LoweredModel>>,
    pub(crate) root_point: Option<&'a [f64]>,
    pub(crate) root_row_duals: Option<&'a [f64]>,
    pub(crate) pseudocosts: Option<&'a dyn pseudocost::PseudocostView>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct LpDomainHints<'a> {
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) pre_lp_seed: Option<&'a [i64]>,
    pub(crate) lp_cost_hint_sub_ticks: Option<u64>,
}

pub(crate) struct SharedLpArtifacts<'a> {
    pub(crate) lp: LpRelaxationRefs<'a>,
    pub(crate) hints: LpDomainHints<'a>,
    pub(crate) live_lp: Option<&'a mut session::LpSession>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
    pub(crate) incumbent_state: regime::IncumbentState,
}

impl<'a> SharedLpArtifacts<'a> {
    pub(crate) fn empty(incumbent_state: regime::IncumbentState) -> SharedLpArtifacts<'a> {
        SharedLpArtifacts {
            lp: LpRelaxationRefs::default(),
            hints: LpDomainHints::default(),
            live_lp: None,
            defer_completion: false,
            active_slot: 0,
            incumbent_state,
        }
    }

    pub(crate) fn reborrow(&mut self) -> SharedLpArtifacts<'_> {
        SharedLpArtifacts {
            lp: self.lp,
            hints: self.hints,
            live_lp: self.live_lp.as_deref_mut(),
            defer_completion: self.defer_completion,
            active_slot: self.active_slot,
            incumbent_state: self.incumbent_state,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct LockFixingPartialFixing {
    pub(crate) seed: Option<Vec<i64>>,
    pub(crate) fixed: Vec<(milp_core::problem::column::Id, i64)>,
    pub(crate) free_integers: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HeurClockMark {
    spent_sub_ticks: u64,
    stats: clock::UnweightedStats,
}

impl HeurClockMark {
    pub(crate) fn start(clk: &clock::DetClock) -> Self {
        Self {
            spent_sub_ticks: clk.spent_sub_ticks(),
            stats: clk.stats(),
        }
    }

    pub(crate) fn finish(self, clk: &clock::DetClock) -> (u64, u64) {
        let total = clk.spent_sub_ticks().saturating_sub(self.spent_sub_ticks);
        let diff = clk.stats().diff(&self.stats);
        let mut lp_counts = [0_u64; clock::CounterFamily::COUNT];
        for fam in [
            clock::CounterFamily::Engine,
            clock::CounterFamily::Factorisation,
            clock::CounterFamily::Update,
        ] {
            if let Some(dst) = lp_counts.get_mut(fam.index()) {
                *dst = diff.get(fam);
            }
        }
        let lp_sub_ticks = clk.weights().price(&lp_counts).min(total);

        (total, lp_sub_ticks)
    }
}

/// Minimum deterministic work-unit floor granted to sibling completion attempts.
pub const SIBLING_COMPLETION_MIN_WU: u64 = 65_536;

/// Measured cost of one warm re-solve: the mean node LP, or `None` before any node.
pub(crate) fn warm_resolve_cost_sub(metrics: &metrics::Metrics) -> Option<u64> {
    let node_lp = metrics.phase_sub_ticks(metrics::Phase::NodeLp);
    (node_lp > 0)
        .then(|| node_lp.checked_div(metrics.nodes_processed()))
        .flatten()
        .map(|mean| mean.max(1))
}

/// Unified mixed-integer inline completion cap (bounded by `policy_cap_sub`, without
/// hardcoded WU ceilings): `4 * lp_cost_hint` (floored at `min(policy_cap_sub, SIBLING_COMPLETION_MIN_WU)`)
/// when an LP cost hint is known, otherwise `32 * max(nnz, ncols, 1)` WU (floored at `min(policy_cap_sub, 8_192 WU)`).
pub(crate) fn inline_completion_cap_sub(
    nnz: usize,
    ncols: usize,
    policy_cap_sub: u64,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let policy_cap = policy_cap_sub.max(1);
    if let Some(lp_cost) = lp_cost_hint_sub_ticks.filter(|&h| h > 0) {
        let min_sub =
            clock::DetClock::work_units_to_sub_ticks(SIBLING_COMPLETION_MIN_WU).min(policy_cap);

        lp_cost.saturating_mul(4).clamp(min_sub, policy_cap).max(1)
    } else {
        let scale_wu = u64::try_from(nnz.max(ncols).max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(32);
        let min_sub = clock::DetClock::work_units_to_sub_ticks(8_192).min(policy_cap);

        clock::DetClock::work_units_to_sub_ticks(scale_wu)
            .clamp(min_sub, policy_cap)
            .max(1)
    }
}

/// Work for one completion attempt: the measured warm re-solve cost, else the measured cold
/// root LP, else the LP cost hint, else an `O(nnz)` cold estimate.
pub(crate) fn sibling_completion_cap_sub(
    km: &model::Model,
    metrics: &metrics::Metrics,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let cold_seed = clock::DetClock::work_units_to_sub_ticks(
        u64::try_from(km.total_nnz().max(1))
            .unwrap_or(u64::MAX)
            .saturating_mul(64),
    );

    warm_resolve_cost_sub(metrics)
        .or_else(|| {
            metrics
                .lp_cost()
                .effective_resolve_sub_ticks(km.total_nnz())
        })
        .or(lp_cost_hint_sub_ticks.filter(|&h| h > 0))
        .unwrap_or(cold_seed)
        .max(1)
}

/// Policy-bounded sibling completion cap honoring `SIBLING_COMPLETION_MIN_WU` (when unmeasured)
/// and `lp_policy.node_work_cap`.
pub fn sibling_completion_cap_for_policy(
    km: &model::Model,
    metrics: &metrics::Metrics,
    lp_policy: &policy::LpBridgePolicy,
    lp_cost_hint_sub_ticks: Option<u64>,
) -> u64 {
    let policy_cap = lp_policy.node_work_cap.sub_ticks().max(1);
    let measured = warm_resolve_cost_sub(metrics)
        .or_else(|| {
            metrics
                .lp_cost()
                .effective_resolve_sub_ticks(km.total_nnz())
        })
        .or(lp_cost_hint_sub_ticks.filter(|&h| h > 0));
    if let Some(m) = measured {
        m.min(policy_cap).max(1)
    } else {
        let min_sub =
            clock::DetClock::work_units_to_sub_ticks(SIBLING_COMPLETION_MIN_WU).min(policy_cap);
        sibling_completion_cap_sub(km, metrics, lp_cost_hint_sub_ticks)
            .clamp(min_sub, policy_cap)
            .max(1)
    }
}

pub(crate) fn pre_lp_fixing_submip_cap_sub(
    km: &model::Model,
    submip_policy: &policy::SubMipPolicy,
) -> u64 {
    if submip_policy.enabled.is_off() {
        return 0;
    }
    let nnz_u64 = u64::try_from(km.total_nnz().max(1)).unwrap_or(u64::MAX);
    let raw = clock::DetClock::work_units_to_sub_ticks(nnz_u64.saturating_mul(8).max(8_192));

    raw.min(submip_policy.submip_work_cap.sub_ticks().max(1))
}

pub(crate) fn cap_submip_policy(
    mut base: policy::HeurPolicy,
    cap_sub_ticks: u64,
) -> policy::HeurPolicy {
    let capped_sub = base
        .submip
        .submip_work_cap
        .sub_ticks()
        .min(cap_sub_ticks.max(1));
    base.submip.submip_work_cap = policy::DetBudget::from_sub_ticks(capped_sub);

    base
}

/// Root LNS call cap: twice the root LP, never below one useful call; none before a root LP.
pub(crate) fn root_lns_cap_sub_ticks(root_lp_sub: u64, useful_sub: u64) -> Option<u64> {
    (root_lp_sub > 0).then(|| root_lp_sub.saturating_mul(2).max(useful_sub))
}

#[cfg(test)]
mod tests {
    use milp_core::clock;

    use super::{
        HeurClockMark, SIBLING_COMPLETION_MIN_WU, inline_completion_cap_sub, root_lns_cap_sub_ticks,
    };

    #[test]
    fn completion_and_lns_caps_respect_bounds() {
        assert_eq!(root_lns_cap_sub_ticks(0, 100), None);
        assert_eq!(root_lns_cap_sub_ticks(40, 100), Some(100));
        assert_eq!(root_lns_cap_sub_ticks(80, 100), Some(160));

        let min_wu_sub = clock::DetClock::work_units_to_sub_ticks(SIBLING_COMPLETION_MIN_WU);
        let policy_cap = min_wu_sub.saturating_mul(4);
        assert_eq!(
            inline_completion_cap_sub(10, 10, policy_cap, Some(min_wu_sub / 8)),
            min_wu_sub
        );
        assert_eq!(
            inline_completion_cap_sub(10, 10, policy_cap, Some(min_wu_sub * 2)),
            policy_cap
        );
    }

    #[test]
    fn clock_mark_separates_total_and_lp_sub_ticks() {
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mark = HeurClockMark::start(&clk);
        clk.record(clock::CounterFamily::Scan, 10);
        clk.record(clock::CounterFamily::Engine, 5);
        let (total, lp) = mark.finish(&clk);
        assert!(total >= lp);
        assert!(lp > 0);
    }
}
