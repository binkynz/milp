//! Bounded log of committed clause batches that lets worker stores catch up without a table copy.

use std::sync::Arc;

use milp_core::clock;
use milp_core::problem::objective;
use milp_model::kernel::conflict;

use super::records;
use crate::branch::learn;
use crate::node_tasks::snapshot;

/// Clause batches retained for replay. A worker idle for more takes a full snapshot.
pub(crate) const MAX_RETAINED_BATCHES: usize = 32;

/// Clause batch whose commit moved the shared store to `rev`.
#[derive(Clone, Debug)]
pub(crate) struct ClauseDelta {
    pub(crate) rev: u64,
    pub(crate) clauses: Arc<[learn::LearnedClauseRecord]>,
}

/// How a worker store reaches the shared revision.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CatchUp<'a> {
    /// The store already holds every shared clause.
    Current,
    /// The store lacks exactly these batches, in revision order.
    Replay(&'a [ClauseDelta]),
    /// Only a copy of the shared table brings the store up to date.
    Snapshot,
}

/// Gap-free run of the latest clause batches applied to one incarnation of the shared store.
#[derive(Clone, Debug, Default)]
pub(crate) struct ClauseLog {
    store_epoch: u64,
    deltas: Vec<ClauseDelta>,
}

impl ClauseLog {
    /// Incarnation of the shared store, advanced whenever it loses or replaces clauses.
    pub(crate) const fn store_epoch(&self) -> u64 {
        self.store_epoch
    }

    /// Starts a new store incarnation that no retained batch leads to.
    pub(crate) fn reset(&mut self) {
        self.store_epoch = self.store_epoch.saturating_add(1);
        self.deltas.clear();
    }

    /// Appends the batch that moved the store to `rev`, dropping batches a revision gap cut off.
    fn record(&mut self, rev: u64, clauses: Vec<learn::LearnedClauseRecord>) {
        if self
            .deltas
            .last()
            .is_some_and(|last| last.rev.checked_add(1) != Some(rev))
        {
            self.deltas.clear();
        }
        if self.deltas.len() >= MAX_RETAINED_BATCHES {
            self.deltas.remove(0);
        }
        self.deltas.push(ClauseDelta {
            rev,
            clauses: clauses.into(),
        });
    }

    /// Batches leading from `from` exactly to `to`, or `None` when any of them is missing.
    fn between(&self, from: u64, to: u64) -> Option<&[ClauseDelta]> {
        let first = from.checked_add(1)?;
        let start = self.deltas.iter().position(|delta| delta.rev == first)?;
        let tail = self.deltas.get(start..)?;

        (tail.last()?.rev == to).then_some(tail)
    }

    /// Decides how `worker`, synchronized up to `cursors`, reaches revision `rev`.
    pub(crate) fn catch_up(
        &self,
        worker: clock::WorkerId,
        cursors: &snapshot::WorkerSyncCursors,
        rev: u64,
        last_writer: Option<(clock::WorkerId, u64)>,
    ) -> CatchUp<'_> {
        if cursors.clauses_epoch != self.store_epoch {
            return CatchUp::Snapshot;
        }
        if cursors.clauses_rev == rev || last_writer == Some((worker, cursors.clauses_rev)) {
            return CatchUp::Current;
        }

        self.between(cursors.clauses_rev, rev)
            .map_or(CatchUp::Snapshot, CatchUp::Replay)
    }
}

impl records::SharedTables {
    /// Applies one barrier's clause batch to the shared store and logs it for worker replay.
    ///
    /// A batch that could fill the store up to its capacity may evict clauses, which a replay
    /// would not reproduce, so it starts a new store incarnation instead.
    pub(crate) fn commit_clauses(
        &mut self,
        batch: Vec<learn::LearnedClauseRecord>,
        active_level: objective::LevelId,
        sole_author: Option<clock::WorkerId>,
        clk: &mut clock::DetClock,
    ) {
        let store = Arc::make_mut(&mut self.clauses.table);
        let may_evict = store
            .unit_count()
            .max(store.live_multi_count())
            .saturating_add(batch.len())
            > store.max_clauses();
        learn::ConflictAnalyzer::apply_epoch_clauses(store, &batch, active_level, None, clk);

        let prev_rev = self.clauses.rev;
        self.clauses.rev = prev_rev.saturating_add(1);
        self.clauses.last_writer = sole_author.map(|worker| (worker, prev_rev));
        if may_evict {
            self.clause_log.reset();
        } else {
            self.clause_log.record(self.clauses.rev, batch);
        }
    }

    /// Replaces the shared clause store, forcing every worker to take a full snapshot.
    pub(crate) fn replace_clauses(&mut self, store: conflict::ConflictStore) {
        self.clauses.table = Arc::new(store);
        self.clauses.rev = self.clauses.rev.saturating_add(1);
        self.clauses.last_writer = None;
        self.clause_log.reset();
    }
}
