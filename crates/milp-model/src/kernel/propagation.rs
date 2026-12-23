//! Sparse `i128` row min/max activity maintenance and deterministic domain
//! propagation over linear rows, native indicators, cardinalities, cliques,
//! and binary implications.

use std::sync::Arc;

use milp_core::clock;
use milp_core::domain;
use milp_core::invariant;
use milp_core::problem::constraint;

use crate::kernel::{model, trail};

mod activity;
mod bounds;
mod engine;
mod rules;
mod state;
pub use self::activity::{CardActivity, RowActivity};

/// Specific constraint or structural witness that detected a propagation conflict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConflictWitness {
    /// Model constraint (`Linear`, `Indicator`, or `Cardinality`) identified by `id`.
    Constraint {
        /// Conflicting constraint identifier.
        id: constraint::Id,
    },
    /// Structural binary implication edge in [`super::structure::ImplicationTable`].
    Implication {
        /// Edge index in [`super::structure::ImplicationTable::edges`].
        edge_index: usize,
    },
    /// Structural binary clique in [`super::structure::CliqueTable`].
    Clique {
        /// Clique index in [`super::structure::CliqueTable::records`].
        clique_index: usize,
    },
}

/// Outcome of running deterministic constraint propagation on [`trail::Trail`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PropagateOutcome {
    /// All active linear, indicator, cardinality, clique, and implication
    /// constraints reached a consistent fixpoint.
    Consistent {
        /// Number of bound tightenings added to the trail.
        applied: usize,
    },
    /// Domain contradiction detected by `constraint` or a structural `witness`.
    Conflict {
        /// Constraint identifier witnessing emptiness, if directly attributable.
        constraint: Option<constraint::Id>,
        /// Direct constraint or structural witness for conflict explanation.
        witness: Option<ConflictWitness>,
    },
    /// Propagation stopped cleanly upon reaching the active [`clock::DetClock`] frame limit.
    BudgetExpired {
        /// Number of bound tightenings applied before yielding.
        applied: usize,
    },
    /// Internal trail or propagation invariant failure.
    Invariant(invariant::Error),
}

/// Rollback point of a [`Propagation`] cache: its undo-log length and the trail history it
/// had synchronized, which may lag the paired trail mark.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checkpoint {
    undo_len: usize,
    synced_len: usize,
    serial: Option<trail::Serial>,
}

impl Checkpoint {
    /// The state of a freshly built propagator: no undo entries and no trail entries synced.
    pub const ORIGIN: Self = Self {
        undo_len: 0,
        synced_len: 0,
        serial: None,
    };
}

/// Incremental sparse `i128` activity and residual propagator.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Propagation {
    model: Arc<model::Model>,
    sync: state::TrailSyncCache,
    activities: state::ActivityStore,
    queues: state::DirtyQueues,
    work: state::PendingWorkOps,
}

impl Propagation {
    /// Builds a propagator over `model`, precomputing initial CSR row activities
    /// and queueing all rows for an initial root sweep.
    #[must_use]
    pub fn new(model: Arc<model::Model>) -> Self {
        let mut prop = Self::new_idle(model);
        prop.queues
            .linear_queue
            .fill_prefix(prop.model.num_linear());
        prop.queues
            .ind_queue
            .fill_prefix(prop.model.num_indicators());
        prop.queues
            .card_queue
            .fill_prefix(prop.model.num_cardinalities());
        debug_assert!(
            prop.model
                .columns()
                .iter()
                .enumerate()
                .all(|(i, c)| c.id.slot() == i)
        );
        prop.queues
            .col_struct_queue
            .fill_prefix(prop.model.num_cols());
        prop.work.setup_ops = prop
            .work
            .setup_ops
            .saturating_add(bounds::usize_ops(prop.queued_len()));
        prop
    }

    /// Builds an incremental propagator over `model` with precomputed CSR row activities
    /// and empty dirty queues for worker-local incremental node propagation below root.
    #[must_use]
    pub fn new_idle(model: Arc<model::Model>) -> Self {
        let boxes_cache = model
            .columns()
            .iter()
            .copied()
            .map(trail::ColBox::from_spec)
            .collect::<Vec<_>>();
        // Every column box, row slot, and CSR entry read below is one setup element; linear
        // rows are counted twice (activity and maximum spread) while computed in a fused pass.
        let mut touched = boxes_cache.len();
        let num_linear = model.num_linear();
        let mut linear_act = Vec::with_capacity(num_linear);
        let mut linear_max_spreads = Vec::with_capacity(num_linear);
        for slot in 0..num_linear {
            let terms = model.linear_terms(slot);
            touched = touched.saturating_add(terms.len().saturating_add(1).saturating_mul(2));
            let (act, max_sp) = RowActivity::compute_with_max_spread(terms, &boxes_cache);
            linear_act.push(act);
            linear_max_spreads.push(max_sp);
        }
        let ind_act = (0..model.num_indicators())
            .map(|slot| {
                let terms = model.indicator_terms(slot);
                touched = touched.saturating_add(terms.len()).saturating_add(1);
                RowActivity::compute(terms, &boxes_cache)
            })
            .collect::<Vec<_>>();
        let card_act = (0..model.num_cardinalities())
            .map(|slot| {
                let cols = model.cardinality_columns(slot);
                touched = touched.saturating_add(cols.len()).saturating_add(1);
                CardActivity::compute(cols, &boxes_cache)
            })
            .collect::<Vec<_>>();

        let linear_queue = state::BitQueue::new_empty(model.num_linear());
        let ind_queue = state::BitQueue::new_empty(model.num_indicators());
        let card_queue = state::BitQueue::new_empty(model.num_cardinalities());
        let col_struct_queue = state::BitQueue::new_empty(model.num_cols());

        Self {
            model,
            sync: state::TrailSyncCache {
                boxes_cache,
                synced_trail_len: 0,
                synced_serial: None,
                undo_log: Vec::new(),
                log_base_len: 0,
            },
            activities: state::ActivityStore {
                linear_act,
                linear_max_spreads,
                ind_act,
                card_act,
                objective_cache: None,
                clique_watches: Vec::new(),
            },
            queues: state::DirtyQueues {
                linear_queue,
                ind_queue,
                card_queue,
                col_struct_queue,
            },
            work: state::PendingWorkOps {
                setup_ops: bounds::usize_ops(touched),
                pending_propagation_ops: 0,
                pending_scan_ops: 0,
            },
        }
    }

    /// Returns, from model sizes alone, exactly the [`Self::setup_ops`] count that
    /// [`Self::new`] would report for `model`, so callers can price the construction (and
    /// decline it when it cannot fit their frame) before paying for it.
    ///
    /// The idle build sweeps every column box once, every linear row twice (activity, then
    /// maximum spread), and every indicator and cardinality row once, each row costing its
    /// entries plus one slot; the root sweep then queues every row and column once more.
    #[must_use]
    pub fn setup_ops_for(model: &model::Model) -> u64 {
        let rows = model
            .num_linear()
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());
        let queued = rows.saturating_add(model.num_cols());

        Self::idle_setup_ops_for(model).saturating_add(bounds::usize_ops(queued))
    }

    /// Propagation operations of one fixpoint sweep from the full root queue on `model`
    /// (`rows + cols + 2 * nnz`), from model sizes alone.
    #[must_use]
    pub fn sweep_ops_for(model: &model::Model) -> u64 {
        Self::row_and_column_count(model)
            .saturating_add(bounds::usize_ops(model.total_nnz()).saturating_mul(2))
    }

    /// Returns, from model sizes alone, an upper estimate of the Propagation operations of one
    /// fixing pass on `model`: every column's box changes once (a fixing decision or a replayed
    /// local bound) and the consequences are propagated to fixpoint.
    ///
    /// Per nonzero the pass charges one activity update when its column moves, one requeue and
    /// one dequeue of its row, and one rescan of that row term; a refuted first value repeats
    /// those four and adds one rollback restore, and the replay of the change through
    /// [`Self::sync_from_trail`] adds one more update and one more rescan. That is
    /// [`Self::FIXING_PASS_OPS_PER_NNZ`] operations per nonzero, plus one dequeue per row and
    /// column from the initial queue.
    #[must_use]
    pub fn fixing_pass_ops_for(model: &model::Model) -> u64 {
        Self::row_and_column_count(model).saturating_add(
            bounds::usize_ops(model.total_nnz()).saturating_mul(Self::FIXING_PASS_OPS_PER_NNZ),
        )
    }

    /// Propagation operations charged per nonzero by one fixing pass (see
    /// [`Self::fixing_pass_ops_for`]): `2 * 4` for a refuted first value and its retry, `1`
    /// rollback restore, and `2` for the trail replay, rounded up to `14` to cover rows that
    /// requeue more than once.
    pub const FIXING_PASS_OPS_PER_NNZ: u64 = 14;

    fn row_and_column_count(model: &model::Model) -> u64 {
        let rows = model
            .num_linear()
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());

        bounds::usize_ops(rows.saturating_add(model.num_cols()))
    }

    /// Returns, from model sizes alone, exactly the [`Self::setup_ops`] count that
    /// [`Self::new_idle`] would report for `model`.
    #[must_use]
    pub fn idle_setup_ops_for(model: &model::Model) -> u64 {
        let touched = model
            .num_cols()
            .saturating_add(model.total_nnz())
            .saturating_add(model.linear_nnz())
            .saturating_add(model.num_linear().saturating_mul(2))
            .saturating_add(model.num_indicators())
            .saturating_add(model.num_cardinalities());

        bounds::usize_ops(touched)
    }

    /// Returns the number of elements (column boxes, row slots, CSR entries, and initially
    /// queued rows and columns) touched while constructing this propagator.
    ///
    /// Construction takes no clock, so callers record this linear-sweep cost on their own clock
    /// right after building the propagator.
    #[must_use]
    pub const fn setup_ops(&self) -> u64 {
        self.work.setup_ops
    }

    /// Borrows the underlying shared model this propagator tracks.
    #[must_use]
    pub const fn model(&self) -> &Arc<model::Model> {
        &self.model
    }

    /// Returns the number of elements touched when cloning this propagator snapshot.
    #[must_use]
    pub fn clone_ops(&self) -> u64 {
        let mut touched = self
            .sync
            .boxes_cache
            .len()
            .saturating_add(self.sync.undo_log.len())
            .saturating_add(self.activities.linear_act.len())
            .saturating_add(self.activities.linear_max_spreads.len())
            .saturating_add(self.activities.ind_act.len())
            .saturating_add(self.activities.card_act.len())
            .saturating_add(self.activities.clique_watches.len())
            .saturating_add(self.queues.linear_queue.clone_ops())
            .saturating_add(self.queues.ind_queue.clone_ops())
            .saturating_add(self.queues.card_queue.clone_ops())
            .saturating_add(self.queues.col_struct_queue.clone_ops());
        if let Some(ref obj) = self.activities.objective_cache {
            touched = touched
                .saturating_add(obj.terms.len())
                .saturating_add(obj.col_to_term.len())
                .saturating_add(obj.active_spreads.len());
        }

        bounds::usize_ops(touched).max(1)
    }

    /// Records work done by clock-free maintenance calls ([`Self::sync_from_trail`],
    /// [`Self::rollback_to`], and [`Self::sync_root_boxes_idle`]) on `clock` and resets the pending counters.
    ///
    /// Activity entries adjusted and queue entries cleared or dequeued are charged as
    /// [`clock::CounterFamily::Propagation`]; plain column-box comparison sweeps are charged
    /// as [`clock::CounterFamily::Scan`]. [`Self::propagate`] and
    /// [`Self::propagate_objective_cutoff`] call this themselves, so the counters only need an
    /// explicit flush where a caller holding a clock rolls back without propagating next.
    pub fn record_pending_work(&mut self, clock: &mut clock::DetClock) {
        if self.work.pending_propagation_ops > 0 {
            clock.record(
                clock::CounterFamily::Propagation,
                self.work.pending_propagation_ops,
            );
            self.work.pending_propagation_ops = 0;
        }
        if self.work.pending_scan_ops > 0 {
            clock.record(clock::CounterFamily::Scan, self.work.pending_scan_ops);
            self.work.pending_scan_ops = 0;
        }
    }

    pub(super) fn add_pending_propagation(&mut self, ops: u64) {
        self.work.pending_propagation_ops = self.work.pending_propagation_ops.saturating_add(ops);
    }

    pub(super) fn add_pending_scan(&mut self, ops: u64) {
        self.work.pending_scan_ops = self.work.pending_scan_ops.saturating_add(ops);
    }

    pub(super) fn queued_len(&self) -> usize {
        self.queues
            .linear_queue
            .len()
            .saturating_add(self.queues.ind_queue.len())
            .saturating_add(self.queues.card_queue.len())
            .saturating_add(self.queues.col_struct_queue.len())
    }

    /// Captures a rollback checkpoint for the cached boxes, row activities, and synced history.
    #[must_use]
    pub fn mark(&self) -> Checkpoint {
        Checkpoint {
            undo_len: self.sync.undo_log.len(),
            synced_len: self.sync.synced_trail_len,
            serial: self.sync.synced_serial,
        }
    }

    /// Returns `true` when any row, indicator, cardinality, or structure queue retains work.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        !self.queues.linear_queue.is_empty()
            || !self.queues.ind_queue.is_empty()
            || !self.queues.card_queue.is_empty()
            || !self.queues.col_struct_queue.is_empty()
    }

    /// Synchronizes cached boxes and activities from fixed `trail` bounds without queueing rows
    /// or retaining undo entries.
    ///
    /// The column sweep and the activity entries it restores accrue to the pending work
    /// counters drained by [`Self::record_pending_work`].
    pub fn sync_root_boxes_idle(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        let ncols = self.model.columns().len();
        let mut restore_ops = 0_u64;
        let Self {
            model,
            sync,
            activities,
            queues,
            ..
        } = self;
        for (spec, &new_box) in model.columns().iter().zip(target.iter()) {
            let slot = spec.id.slot();
            if let Some(&old_box) = sync.boxes_cache.get(slot)
                && old_box != new_box
            {
                let ops = engine::adjust_col_activities_parts(
                    model,
                    sync,
                    activities,
                    queues,
                    spec.id,
                    engine::BoxMove {
                        old_box,
                        new_box,
                        enqueue: false,
                    },
                );
                restore_ops = restore_ops.saturating_add(ops);
            }
        }
        self.add_pending_scan(bounds::usize_ops(ncols.saturating_add(self.queued_len())));
        self.add_pending_propagation(restore_ops);
        self.sync.undo_log.clear();
        self.sync.log_base_len = trail.len();
        self.queues.linear_queue.clear();
        self.queues.ind_queue.clear();
        self.queues.card_queue.clear();
        self.queues.col_struct_queue.clear();
        if let Some(cache) = self.activities.objective_cache.as_mut() {
            cache.last_checked = None;
            cache.obj_dirty = true;
        }
        self.mark_synced(trail);
    }

    fn mark_synced(&mut self, trail: &trail::Trail) {
        self.sync.synced_trail_len = trail.len();
        self.sync.synced_serial = trail.len().checked_sub(1).and_then(|i| trail.serial_at(i));
    }

    /// Rolls cached column boxes and incremental row activities back to `cp` without queueing
    /// loosened rows, restoring the synced history `cp` recorded; the next sync replays any
    /// trail entries past it and undoes any it no longer shares with the trail.
    ///
    /// Every undo entry restored and every dirty queue entry dropped accrues to the pending
    /// work counters drained by [`Self::record_pending_work`].
    pub fn rollback_to(&mut self, cp: Checkpoint) {
        let mut restore_ops = 0_u64;
        while self.sync.undo_log.len() > cp.undo_len {
            let Some(state::UndoEntry { col, old_box, .. }) = self.sync.undo_log.pop() else {
                break;
            };
            restore_ops =
                restore_ops.saturating_add(self.restore_col_box_without_enqueue(col, old_box));
        }
        self.add_pending_propagation(restore_ops);
        self.add_pending_scan(bounds::usize_ops(self.queued_len()));
        self.queues.linear_queue.clear();
        self.queues.ind_queue.clear();
        self.queues.card_queue.clear();
        self.queues.col_struct_queue.clear();
        if (restore_ops > 0
            || self.sync.synced_trail_len != cp.synced_len
            || self.sync.synced_serial != cp.serial)
            && let Some(cache) = self.activities.objective_cache.as_mut()
        {
            cache.last_checked = None;
            cache.obj_dirty = true;
        }
        self.sync.synced_trail_len = cp.synced_len;
        self.sync.synced_serial = cp.serial;
    }

    /// Length of the trail prefix the cache still shares with its synced history: all of it
    /// when the last synced entry is still in place, else a binary search on entry serials, or
    /// the empty prefix when that entry came from another trail instance.
    fn shared_prefix_len(&mut self, trail: &trail::Trail) -> usize {
        let Some(last) = self.sync.synced_serial else {
            return 0;
        };
        let at = self.sync.synced_trail_len.saturating_sub(1);
        if trail.serial_at(at) == Some(last) {
            return self.sync.synced_trail_len;
        }
        self.add_pending_scan(u64::from(
            usize::BITS.saturating_sub(trail.len().leading_zeros()),
        ));
        trail.shared_prefix_len(last).unwrap_or(0)
    }

    /// Re-synchronizes cached row activities and dirty queues after trail
    /// forward steps or rollbacks without stale residuals.
    ///
    /// The cache first shrinks to the prefix it still shares with `trail` (detected by entry
    /// serials, so a trail that shrank and regrew is caught), then replays the trail's entries
    /// past that prefix. A shrink pops the undo entries tagged at or past the shared prefix
    /// (every cached change the dropped entries caused) and re-applies the trail's box on those
    /// columns only, so a backtrack costs its changes, not a column sweep; only a shrink below
    /// the log's base compares every column. Callers pair trail and checkpoint rollbacks, so the
    /// shrink is a defensive path for unpaired trail backtracks and diverged clones.
    /// Replayed entries, popped entries and their activity updates accrue to the pending work
    /// counters drained by [`Self::record_pending_work`].
    pub fn sync_from_trail(&mut self, trail: &trail::Trail) {
        let target = trail.boxes();
        let new_len = trail.len();
        // A cached change takes the trail's final box, so it is tagged with the batch end.
        let tag = new_len.saturating_sub(1);
        let shared = self.shared_prefix_len(trail);
        let mut adjust_ops = 0_u64;
        if shared < self.sync.synced_trail_len {
            let mut popped = Vec::new();
            while let Some(&state::UndoEntry { col, old_box, tag }) = self.sync.undo_log.last()
                && tag >= shared
            {
                self.sync.undo_log.pop();
                adjust_ops =
                    adjust_ops.saturating_add(self.restore_col_box_without_enqueue(col, old_box));
                popped.push(col);
            }
            if shared < self.sync.log_base_len {
                // The log does not reach below its base: compare every column instead.
                popped = self.model.columns().iter().map(|spec| spec.id).collect();
                self.sync.log_base_len = shared;
            } else {
                popped.sort_unstable();
                popped.dedup();
            }
            self.add_pending_scan(bounds::usize_ops(popped.len()));
            for &col in &popped {
                let (Some(&old_box), Some(&new_box)) = (
                    self.sync.boxes_cache.get(col.slot()),
                    target.get(col.slot()),
                ) else {
                    continue;
                };
                let lower_widened = match (new_box.lower, old_box.lower) {
                    (domain::Endpoint::Free, domain::Endpoint::Finite(_)) => true,
                    (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n < o,
                    _ => false,
                };
                let upper_widened = match (new_box.upper, old_box.upper) {
                    (domain::Endpoint::Free, domain::Endpoint::Finite(_)) => true,
                    (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n > o,
                    _ => false,
                };
                let lower_tightened = match (new_box.lower, old_box.lower) {
                    (domain::Endpoint::Finite(_), domain::Endpoint::Free) => true,
                    (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n > o,
                    _ => false,
                };
                let upper_tightened = match (new_box.upper, old_box.upper) {
                    (domain::Endpoint::Finite(_), domain::Endpoint::Free) => true,
                    (domain::Endpoint::Finite(n), domain::Endpoint::Finite(o)) => n < o,
                    _ => false,
                };
                let widened = lower_widened || upper_widened;
                let tightened = lower_tightened || upper_tightened;
                let ops = if widened {
                    // An unlogged widening: later shrinks below here compare every column.
                    self.sync.log_base_len = self.sync.log_base_len.max(new_len);
                    if tightened {
                        self.adjust_col_activities(col, old_box, new_box, true)
                    } else {
                        self.restore_col_box_without_enqueue(col, new_box)
                    }
                } else {
                    self.apply_col_change(col, new_box, tag)
                };
                adjust_ops = adjust_ops.saturating_add(ops);
            }
            if !popped.is_empty()
                && let Some(cache) = self.activities.objective_cache.as_mut()
            {
                cache.last_checked = None;
                cache.obj_dirty = true;
            }
        }
        for entry in trail.entries().get(shared..).unwrap_or_default() {
            adjust_ops = adjust_ops.saturating_add(1);
            if let Some(&new_box) = target.get(entry.column.slot()) {
                adjust_ops =
                    adjust_ops.saturating_add(self.apply_col_change(entry.column, new_box, tag));
            }
        }
        self.add_pending_propagation(adjust_ops);
        self.mark_synced(trail);
    }
}

#[cfg(test)]
mod tests;
