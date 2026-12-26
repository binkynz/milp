//! Cohesive sub-state records backing [`super::CoordinatorState`].

use std::sync::{Arc, Mutex};

use milp_core::{clock, problem, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{conflict, estimate, metrics};

use super::{cache, clause_log, open_work};
use crate::branch::{self, pseudocost, reduced_costs, store};
use crate::{self as search, node_tasks};

/// Shared `Arc<T>` table paired with its monotonic revision and last writing worker sequence.
pub(crate) struct VersionedTable<T> {
    pub(crate) table: Arc<T>,
    pub(crate) rev: u64,
    pub(crate) last_writer: Option<(clock::WorkerId, u64)>,
}

impl<T> VersionedTable<T> {
    /// Creates a versioned table initialized to `rev = 1` with no last writer.
    pub(crate) fn new(table: T) -> Self {
        Self {
            table: Arc::new(table),
            rev: 1,
            last_writer: None,
        }
    }
}

/// Shared cut pool, learned-clause store and its batch log, pseudocost table, and pending
/// pseudocost updates.
pub(crate) struct SharedTables {
    pub(crate) cuts: VersionedTable<pool::CutPool>,
    pub(crate) clauses: VersionedTable<conflict::ConflictStore>,
    pub(crate) clause_log: clause_log::ClauseLog,
    pub(crate) pseudocosts: VersionedTable<branch::PseudocostTable>,
    pub(crate) pending_pseudocosts: pseudocost::PendingPseudocostUpdates,
}

/// Global reduced-cost fixing table, revision, cached active slice, and original-space fixings.
pub(crate) struct GlobalFixingsState {
    pub(crate) table: reduced_costs::GlobalFixingTable,
    pub(crate) rev: u64,
    pub(super) active_cache: Mutex<Option<cache::ActiveGlobalFixingsCache>>,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
}

/// Open work, node allocator, and size estimator of the search tree.
pub(crate) struct SearchTreeState {
    pub(crate) open: open_work::OpenWork,
    pub(crate) node_allocator: store::NodeAllocator,
    pub(crate) tree_estimate: estimate::TreeEstimator,
    /// Closures since the last level slice reported them.
    pub(crate) closes: branch::close_reason::CloseCounts,
}

/// Incumbent record/pool, global dual bound, held levels, solution counter, and candidate ray.
pub(crate) struct PrimalDualState {
    pub(crate) incumbent: Option<search::IncumbentRecord>,
    pub(crate) incumbent_rev: u64,
    pub(crate) incumbent_kernel_pool: Vec<Arc<heur::PrimalCandidate>>,
    pub(crate) best_dual_bound: Option<number::Rational>,
    pub(crate) held_limits: Vec<number::Rational>,
    pub(crate) held_level_ids: Vec<problem::objective::LevelId>,
    pub(crate) solutions_found: u32,
    pub(crate) candidate_ray: Option<proof::Ray>,
}

/// Search generation and progress baselines recorded at the most recent root restart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RestartBaseline {
    pub(crate) generation: u64,
    pub(crate) nodes_processed_at_restart: u64,
    pub(crate) node_lp_at_restart: u64,
    pub(crate) fixings_at_restart: usize,
}

/// Primal and fractional-node snapshots captured for downstream heuristic scheduling.
pub(crate) struct SnapshotLedger {
    pub(crate) last_primals: Option<Arc<Vec<f64>>>,
    pub(crate) last_frac_snapshot: Option<Arc<node_tasks::FractionalNodeSnapshot>>,
    pub(crate) last_frac_snapshot_rev: u64,
    pub(crate) last_rens_frac_snapshot_rev: u64,
}

/// Inserts a distinct entry into a canonically ordered incumbent pool without an arbitrary count cliff.
pub(crate) fn push_distinct_incumbent_entry<T>(
    pool: &mut Vec<T>,
    item: T,
    same_values: impl Fn(&T, &T) -> bool,
    cmp_items: impl Fn(&T, &T) -> std::cmp::Ordering,
) -> bool {
    if pool.iter().any(|existing| same_values(existing, &item)) {
        return false;
    }

    pool.push(item);
    pool.sort_by(cmp_items);

    true
}

/// Records the worker clock work of `res` that no phase window covered as
/// [`metrics::Phase::NodeOverhead`].
pub(super) fn record_node_overhead(
    global_metrics: &mut metrics::Metrics,
    res: &node_tasks::WorkerTaskResult,
) {
    let residual = res
        .clock_delta
        .sub_ticks()
        .saturating_sub(res.epoch_delta.metrics.total_phase_sub_ticks());
    global_metrics.record_phase(metrics::Phase::NodeOverhead, residual);
}
