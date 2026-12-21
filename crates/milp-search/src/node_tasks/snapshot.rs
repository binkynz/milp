//! Cohesive synchronization-cursor, table-snapshot, and epoch-context records backing
//! [`super::WorkerSlot`] and [`super::EpochSharedView`].

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{leaf as cert_leaf, stitch};
use milp_core::{clock, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{conflict, metrics, regime};

use super::FractionalNodeSnapshot;
use crate::branch::{self, reduced_costs, worker};

/// Per-worker revision cursors tracking synchronized snapshots across barrier epochs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkerSyncCursors {
    pub(crate) cuts_rev: u64,
    pub(crate) clauses_rev: u64,
    pub(crate) local_pool_rev: u64,
    pub(crate) pseudocost_rev: u64,
    pub(crate) steering_rev: u64,
    pub(crate) incumbent_rev: u64,
    pub(crate) incumbent_pool_len: usize,
}

/// Per-worker heuristic throttling and deferred-root state carried across epochs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct WorkerHeurRuntime {
    pub(crate) last_dual_bound_f64: Option<f64>,
    pub(crate) live_dive_spent_sub_ticks: u64,
    pub(crate) deferred_root_fired: bool,
}

/// Optional shared `Arc<T>` table snapshot paired with revision and last writer metadata.
#[derive(Clone, Debug)]
pub(crate) struct SharedTableSnapshot<T> {
    pub(crate) table: Option<Arc<T>>,
    pub(crate) rev: u64,
    pub(crate) last_writer: Option<(clock::WorkerId, u64)>,
}

/// Shared cut pool, learned clauses, and pseudocost snapshots distributed at epoch start.
#[derive(Clone, Debug)]
pub(crate) struct EpochSharedTables {
    pub(crate) pool: SharedTableSnapshot<pool::CutPool>,
    pub(crate) clauses: SharedTableSnapshot<conflict::ConflictStore>,
    pub(crate) pseudocosts: SharedTableSnapshot<branch::PseudocostTable>,
}

/// Global fixings, dual/incumbent bounds, held levels, and explored-node count for an epoch.
#[derive(Clone, Debug)]
pub(crate) struct EpochBoundsSnapshot {
    pub(crate) global_fixings: Arc<Vec<reduced_costs::GlobalFixing>>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) incumbent_bound: Option<number::Rational>,
    pub(crate) incumbent_rank: Option<space::Rank>,
    pub(crate) held_limits: Arc<Vec<number::Rational>>,
    pub(crate) nodes_explored: u64,
}

/// Shared incumbent kernel pool, root primals, and fractional-node snapshot for tree heuristics.
#[derive(Clone, Debug)]
pub(crate) struct EpochPrimalSnapshots {
    pub(crate) incumbent_kernel_pool: Arc<Vec<Arc<heur::PrimalCandidate>>>,
    pub(crate) incumbent_rev: u64,
    pub(crate) root_primals: Option<Arc<Vec<f64>>>,
    pub(crate) frac_snapshot: Option<Arc<FractionalNodeSnapshot>>,
}

/// Epoch-start clock marks, remaining stop cap, epoch index, and metrics snapshot.
#[derive(Clone, Debug)]
pub(crate) struct EpochClockContext {
    pub(crate) remaining_work_sub_ticks: Option<u64>,
    pub(crate) epoch_index: u64,
    pub(crate) metrics: metrics::Metrics,
    pub(crate) level_sub_ticks_at_epoch_start: u64,
    /// Cumulative solve sub-ticks at epoch start (incumbent attribution telemetry only).
    pub(crate) cumulative_sub_ticks_at_epoch_start: u64,
}

/// Shared heuristic scheduler, regime estimate, and execution topology metadata for an epoch.
#[derive(Clone, Debug)]
pub(crate) struct EpochRuntimeMeta {
    pub(crate) heur_scheduler: Arc<scheduler::HeurScheduler>,
    pub(crate) search_regime: regime::SearchRegime,
    pub(crate) topology: worker::ExecutionTopology,
    pub(crate) num_workers: usize,
}

/// Optional VIPR epoch snapshot and pre-lowered exact leaf model shared across workers.
#[cfg(feature = "vipr")]
#[derive(Clone, Debug)]
pub(crate) struct EpochViprContext {
    pub(crate) snapshot: Option<Arc<stitch::ViprEpochSnapshot>>,
    pub(crate) leaf_model: Option<Arc<cert_leaf::CachedLeafModel>>,
}
