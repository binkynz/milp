//! Explicit synchronization phase, counters, and applied-cut ledger backing
//! [`super::ResumableRootCutLoopState`].

use std::collections::BTreeMap;

use milp_core::row_origin;
use milp_model::lp_bridge::basis;

/// Explicit state machine replacing independent synchronization booleans and deferred-purge work.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum RootCutSyncPhase {
    /// Normal separation/LP iteration with no pending reseed, purge, or compaction resync.
    #[default]
    Steady,
    /// Fresh root loop awaits its first measured LP solve to anchor controller work budgets.
    NeedsInitialReseed,
    /// Deferred purge scheduled (`lp_work == 0`) or resolved awaiting round ROI accounting (`> 0`).
    PendingPurge {
        /// Accumulated LP work spent resolving after a deferred purge in the current round.
        lp_work: u64,
    },
    /// LP compaction invalidated dynamic row order and awaits resynchronization.
    PendingResyncAfterCompaction,
}

impl RootCutSyncPhase {
    /// Returns the accumulated deferred-purge LP work awaiting ROI accounting.
    #[must_use]
    pub(crate) const fn pending_purge_lp_work(self) -> u64 {
        match self {
            Self::PendingPurge { lp_work } => lp_work,
            Self::Steady | Self::NeedsInitialReseed | Self::PendingResyncAfterCompaction => 0,
        }
    }
}

/// Round and application counters carried across root cutting-plane slices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RootCutCounters {
    pub(crate) max_rounds: u32,
    pub(crate) rounds_done: u32,
    pub(crate) applied_refs_total: usize,
    pub(crate) lazy_rounds_done: u32,
}

/// Ledger tracking dynamic LP rows, insertion order, and consecutive slack streaks.
#[derive(Clone, Debug, Default)]
pub(crate) struct AppliedCutLedger {
    pub(crate) applied_dyn_rows: BTreeMap<basis::DynamicRowId, row_origin::RowRef>,
    pub(crate) applied_order: Vec<(usize, basis::DynamicRowId, row_origin::RowRef)>,
    pub(crate) slack_streaks: BTreeMap<row_origin::RowRef, u32>,
}

/// Tightens separation efficacy and orthogonality thresholds once the cut pool grows oversized.
pub(crate) fn apply_oversize_pool_filtering(
    base_settings: milp_cuts::settings::CutSettings,
    pool_len: usize,
    cut_loop: &milp_model::policy::CutLoopPolicy,
) -> milp_cuts::settings::CutSettings {
    let mut eff_settings = base_settings;
    if pool_len >= cut_loop.oversize_pool_trigger.get() as usize {
        eff_settings.policy.min_ortho_per_mille = cut_loop.oversize_min_ortho_per_mille;
        let base_eff = eff_settings
            .structural
            .min_efficacy
            .approximate()
            .max(eff_settings.knapsack.min_efficacy.approximate());
        let mult = f64::from(cut_loop.oversize_efficacy_mult.get()).max(1.0);
        let scaled_ppm = ((base_eff * mult) * 1_000_000.0).round() as i128;
        if let Some(scaled) = milp_core::problem::value::Value::ratio(scaled_ppm.max(1), 1_000_000)
        {
            eff_settings.structural.min_efficacy = eff_settings.structural.min_efficacy.max(scaled);
            eff_settings.knapsack.min_efficacy = eff_settings.knapsack.min_efficacy.max(scaled);
            eff_settings.mir.min_efficacy = eff_settings.mir.min_efficacy.max(scaled);
            eff_settings.gomory.min_efficacy = eff_settings.gomory.min_efficacy.max(scaled);
            eff_settings.flow.min_efficacy = eff_settings.flow.min_efficacy.max(scaled);
        }
    }

    eff_settings
}
