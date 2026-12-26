//! Cohesive sub-state records backing [`super::CoordinatorState`].

use std::sync::{Arc, Mutex};

use milp_core::{clock, problem, proof};
use milp_cuts::pool;
use milp_exact::number;
use milp_heur as heur;
use milp_model::kernel::{conflict, estimate, metrics};

use super::{clause_log, open_work};
use crate as search;
use crate::branch::{self, pseudocost, reduced_costs, store};
use crate::node_tasks::{self, snapshot};

/// Shared `Arc<T>` table paired with its monotonic revision and last writing worker sequence.
///
/// Every write goes through a method that also moves the revision, so a reader comparing revisions
/// never misses a change.
pub(crate) struct VersionedTable<T> {
    table: Arc<T>,
    rev: u64,
    last_writer: Option<(clock::WorkerId, u64)>,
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

    /// The current table.
    pub(crate) const fn shared(&self) -> &Arc<T> {
        &self.table
    }

    /// Releases the table once its revision no longer matters.
    pub(crate) fn into_shared(self) -> Arc<T> {
        self.table
    }

    /// Revision of the current table.
    pub(crate) const fn rev(&self) -> u64 {
        self.rev
    }

    /// Worker that alone produced the current revision, with the revision it started from.
    pub(crate) const fn last_writer(&self) -> Option<(clock::WorkerId, u64)> {
        self.last_writer
    }

    /// Copies the version stamp, with the table itself only when `publish` is set.
    pub(crate) fn snapshot(&self, publish: bool) -> snapshot::SharedTableSnapshot<T> {
        snapshot::SharedTableSnapshot {
            table: publish.then(|| Arc::clone(&self.table)),
            rev: self.rev,
            last_writer: self.last_writer,
        }
    }

    /// Installs a new table that no worker holds yet.
    pub(crate) fn replace(&mut self, table: Arc<T>) {
        self.table = table;
        self.advance(None);
    }

    fn advance(&mut self, writer: Option<(clock::WorkerId, u64)>) {
        self.rev = self.rev.saturating_add(1);
        self.last_writer = writer;
    }
}

impl<T: Clone> VersionedTable<T> {
    /// Applies `f` to the table and moves to the next revision, attributed to `writer`.
    pub(crate) fn mutate<R>(
        &mut self,
        writer: Option<(clock::WorkerId, u64)>,
        f: impl FnOnce(&mut T) -> R,
    ) -> R {
        let out = f(Arc::make_mut(&mut self.table));
        self.advance(writer);

        out
    }

    /// Like [`Self::mutate`], but keeps the revision when `f` reports `false`.
    ///
    /// Stall detection reads a moved revision as progress, so a pass that found nothing new must
    /// not move it.
    pub(crate) fn mutate_if(
        &mut self,
        writer: Option<(clock::WorkerId, u64)>,
        f: impl FnOnce(&mut T) -> bool,
    ) -> bool {
        let changed = f(Arc::make_mut(&mut self.table));
        if changed {
            self.advance(writer);
        }

        changed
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

/// Global reduced-cost fixing table, cached active slice, and original-space fixings.
pub(crate) struct GlobalFixingsState {
    pub(crate) table: VersionedTable<reduced_costs::GlobalFixingTable>,
    pub(super) active_cache: Mutex<Option<ActiveGlobalFixingsCache>>,
    pub(crate) orig_fixings: Vec<reduced_costs::GlobalFixing>,
}

/// Cached active global-fixings slice shared across barrier epochs.
pub(super) struct ActiveGlobalFixingsCache {
    pub(super) level: problem::objective::LevelId,
    pub(super) rev: u64,
    pub(super) generation: u64,
    pub(super) slice: Arc<Vec<reduced_costs::GlobalFixing>>,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_write_moves_the_revision_and_restamps_the_writer() {
        let sole = Some((clock::WorkerId::MAIN, 1));
        let mut table = VersionedTable::new(vec![1]);
        assert_eq!((table.rev(), table.last_writer()), (1, None));

        assert_eq!(table.mutate(sole, |t| t.pop()), Some(1));
        assert_eq!((table.rev(), table.last_writer()), (2, sole));

        let held = Arc::clone(table.shared());
        assert!(table.mutate_if(None, |t| {
            t.push(7);
            true
        }));
        assert!(held.is_empty(), "a published table never changes");
        assert_eq!((table.rev(), table.last_writer()), (3, None));

        table.mutate(sole, |_| ());
        assert!(!table.mutate_if(None, |_| false));
        assert_eq!((table.rev(), table.last_writer()), (4, sole));

        table.replace(Arc::new(vec![9]));
        assert_eq!((table.rev(), table.last_writer()), (5, None));
        assert_eq!(*table.into_shared(), [9]);
    }
}
