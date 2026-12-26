//! Cohesive synchronization-cursor, table-snapshot, and epoch-context records backing
//! [`super::WorkerSlot`] and [`super::EpochSharedView`].

use std::sync::Arc;

#[cfg(feature = "vipr")]
use milp_cert::{leaf as cert_leaf, stitch};
use milp_core::problem::column;
use milp_core::{clock, domain, space};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur::{self as heur, scheduler};
use milp_model::kernel::{conflict, estimate, metrics, regime, trail};

use crate::branch::{self, reduced_costs, store, worker};
use crate::commit::clause_log;
use crate::{self as search, epoch};

/// Per-worker revision cursors tracking synchronized snapshots across barrier epochs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WorkerSyncCursors {
    pub(crate) cuts_rev: u64,
    pub(crate) clauses_rev: u64,
    /// Incarnation of the shared clause store that `clauses_rev` counts in.
    pub(crate) clauses_epoch: u64,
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
    /// Its table is present only when an assigned worker cannot catch up from `clause_log`.
    pub(crate) clauses: SharedTableSnapshot<conflict::ConflictStore>,
    pub(crate) clause_log: clause_log::ClauseLog,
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
    pub(crate) frac_snapshot: Option<Arc<super::FractionalNodeSnapshot>>,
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

/// Tree-frontier outputs emitted by one worker task execution.
pub(crate) struct WorkerTreeOutput {
    pub(crate) spawned: Vec<store::StoredNode>,
    pub(crate) paused_task: Option<epoch::PausedNodeRecord>,
    pub(crate) tree_delta: estimate::TreeDelta,
}

/// Verified incumbent and the work its worker had spent in the epoch when it was found.
#[derive(Clone, Debug)]
pub(crate) struct FoundIncumbent {
    pub(crate) record: search::IncumbentRecord,
    pub(crate) found_sub_ticks: u64,
}

/// Primal candidates, relaxation snapshots, and heuristic telemetry from one worker task.
pub(crate) struct WorkerPrimalOutput {
    pub(crate) candidates: Vec<FoundIncumbent>,
    pub(crate) heur_delta: scheduler::SchedulerDelta,
    pub(crate) last_primals: Option<Vec<f64>>,
    pub(crate) frac_snapshot: Option<super::FractionalNodeSnapshot>,
}

pub(super) fn tighten_box(
    boxes: &mut [trail::ColBox],
    col: column::Id,
    side: domain::Side,
    value: i64,
) {
    if let Some(cbox) = boxes.get_mut(col.slot())
        && let trail::TightenBoxOutcome::Tightened { next, .. } = cbox.tighten(side, value)
    {
        *cbox = next;
    }
}

/// Returns `true` when `(depth, lower_bound)` is strictly deeper (or strictly tighter at equal
/// depth) than `current`.
pub(crate) fn is_better_frac_snapshot_key(
    depth: u32,
    lower_bound: Option<&number::Rational>,
    current: Option<&super::FractionalNodeSnapshot>,
) -> bool {
    let Some(cur) = current else {
        return true;
    };
    if depth != cur.depth {
        return depth > cur.depth;
    }

    match (lower_bound, &cur.lower_bound) {
        (Some(c_lb), Some(cur_lb)) => c_lb > cur_lb,
        (Some(_), None) => true,
        _ => false,
    }
}

/// Returns `true` when `cand` is strictly deeper (or strictly tighter at equal depth) than `current`.
pub(crate) fn is_better_frac_snapshot(
    cand: &super::FractionalNodeSnapshot,
    current: Option<&super::FractionalNodeSnapshot>,
) -> bool {
    is_better_frac_snapshot_key(cand.depth, cand.lower_bound.as_ref(), current)
}
