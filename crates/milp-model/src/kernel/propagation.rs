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
mod tests {
    use std::sync::Arc;

    use milp_core::clock;
    use milp_core::domain;
    use milp_core::problem::{builder, column, constraint, objective};
    use milp_exact::number;

    use super::bounds;
    use crate::kernel::{model, propagation, structure, trail};

    #[test]
    fn rounding_direction_and_indicator_cardinality_propagation_work_uniformly() {
        let mut mb = builder::Builder::new();
        let ci = mb.add_integer(-10, 10).unwrap();
        let cc = mb
            .add_column(column::Column::bounded(-10, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let sw = mb.add_binary().unwrap();
        let b0 = mb.add_binary().unwrap();
        let b1 = mb.add_binary().unwrap();
        let payload = mb.add_integer(0, 10).unwrap();

        mb.add_linear_domain(
            vec![(ci, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(cc, 2)],
            domain::Range::AtMost(5),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // When payload == 0 (invalid if >= 3), ActiveOn::One indicator must force sw == 0.
        mb.add_indicator_domain(
            sw,
            constraint::ActiveOn::One,
            constraint::IndicatorMode::If,
            vec![(payload, 1)],
            domain::Range::AtLeast(6),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb.add_cardinality(
            vec![b0, b1],
            constraint::CardinalitySense::AtMost,
            1,
            constraint::Origin::Model(constraint::Tag::new(3)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(ci, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        // The size-only estimates match the counted construction sweeps exactly for linear,
        // indicator, and cardinality rows alike.
        assert_eq!(
            propagation::Propagation::setup_ops_for(&km),
            prop.setup_ops()
        );
        assert_eq!(
            propagation::Propagation::idle_setup_ops_for(&km),
            propagation::Propagation::new_idle(Arc::clone(&km)).setup_ops()
        );

        let level0 = objective::LevelId::new(0);
        let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // Integer rounds inward (`ci <= 2`), continuous rounds outward (`cc <= 3`).
        assert_eq!(tr.box_of(ci).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(tr.box_of(cc).unwrap().upper, domain::Endpoint::Finite(3));

        // Fix payload <= 5 -> falsifies payload >= 6 -> forces sw == 0 via contrapositive indicator.
        let _ = tr.push_decision(trail::Literal::upper(payload, 5)).unwrap();
        let _ = tr
            .propagate(trail::Literal::lower(b0, 1), trail::TrailReason::Decision)
            .unwrap();
        let out2 = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), Some(0));
        // Cardinality b0 + b1 <= 1 with b0 == 1 fixes b1 == 0!
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), Some(0));

        // Rollback clears propagated indicator/cardinality deductions cleanly.
        tr.undo_decision().unwrap();
        assert_eq!(tr.box_of(sw).unwrap().fixed_value(), None);
        assert_eq!(tr.box_of(b1).unwrap().fixed_value(), None);
    }

    /// Falsifies the members of an exactly-one clique of `n` binaries in `order`; returns the
    /// work of all but the last, the last member's box, and the outcome of falsifying all.
    fn falsify_exactly_one_members(
        n: usize,
        order: &[usize],
    ) -> (u64, trail::ColBox, propagation::PropagateOutcome) {
        let mut mb = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 1_i64)).collect(),
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        assert!(
            st.cliques
                .records()
                .iter()
                .any(|r| r.sense == structure::CliqueSense::ExactlyOne && r.members.len() == n)
        );
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let level0 = objective::LevelId::new(0);
        assert!(matches!(
            prop.propagate(&mut tr, &st, level0, None, &mut clk),
            propagation::PropagateOutcome::Consistent { .. }
        ));
        let (last, prefix) = order.split_last().unwrap();
        let t0 = clk.spent_sub_ticks();
        for &pos in prefix {
            let col = *cols.get(pos).unwrap();
            if tr.box_of(col).unwrap().fixed_value().is_some() {
                continue;
            }
            let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
            assert!(matches!(
                prop.propagate(&mut tr, &st, level0, None, &mut clk),
                propagation::PropagateOutcome::Consistent { .. }
            ));
        }
        let spent = clk.spent_sub_ticks().saturating_sub(t0);
        let last_col = *cols.get(*last).unwrap();
        let last_box = tr.box_of(last_col).unwrap();
        // Falsifying every member must conflict.
        let mut tr2 = trail::Trail::from_model(&km);
        let mut prop2 = propagation::Propagation::new(Arc::clone(&km));
        let _ = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
        for &pos in order {
            let _ = tr2
                .push_decision(trail::Literal::upper(*cols.get(pos).unwrap(), 0))
                .unwrap();
        }
        let out = prop2.propagate(&mut tr2, &st, level0, None, &mut clk);
        (spent, last_box, out)
    }

    #[test]
    fn exactly_one_clique_falsifications_cost_constant_work_per_member() {
        // Per-member falsification work must not grow with the clique size, in any order.
        let mut per_member_costs = Vec::new();
        for n in [8_usize, 32, 128, 512, 2_048] {
            let ascending: Vec<usize> = (0..n).collect();
            let descending: Vec<usize> = (0..n).rev().collect();
            let strided: Vec<usize> = (0..n).map(|i| i.saturating_mul(7) % n).collect();
            for order in [ascending, descending, strided] {
                let (spent, last_box, out) = falsify_exactly_one_members(n, &order);
                assert_eq!(last_box.fixed_value(), Some(1), "n = {n}");
                assert!(
                    matches!(out, propagation::PropagateOutcome::Conflict { .. }),
                    "n = {n}"
                );
                per_member_costs.push((n, spent / u64::try_from(n).unwrap()));
            }
        }
        let smallest = per_member_costs.iter().map(|&(_, c)| c).min().unwrap();
        for &(n, cost) in &per_member_costs {
            assert!(
                cost <= smallest.saturating_mul(4),
                "per-member work must not grow with the clique size: n = {n}, {cost} vs {smallest}"
            );
        }
    }

    #[test]
    fn exactly_one_clique_watches_stay_sound_across_rollbacks() {
        // After rollbacks move the watches, the last open member must still be forced.
        let n = 64_usize;
        let mut mb = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| mb.add_binary().unwrap()).collect();
        mb.add_linear_domain(
            cols.iter().map(|&c| (c, 1_i64)).collect(),
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let level0 = objective::LevelId::new(0);
        let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
        for keep in [n - 1, 0, n / 2, 1] {
            let mark = tr.mark();
            let prop_mark = prop.mark();
            for (pos, &col) in cols.iter().enumerate() {
                if pos == keep || tr.box_of(col).unwrap().fixed_value().is_some() {
                    continue;
                }
                let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
                assert!(matches!(
                    prop.propagate(&mut tr, &st, level0, None, &mut clk),
                    propagation::PropagateOutcome::Consistent { .. }
                ));
            }
            let kept = *cols.get(keep).unwrap();
            assert_eq!(
                tr.box_of(kept).unwrap().fixed_value(),
                Some(1),
                "keep {keep}"
            );
            tr.rollback_to(mark);
            prop.rollback_to(prop_mark);
            assert_eq!(tr.box_of(kept).unwrap().fixed_value(), None);
        }
    }

    /// Full-scan clique and implication fixpoint on `tr`; `false` on a conflict.
    fn reference_structure_fixpoint(st: &structure::Structure, tr: &mut trail::Trail) -> bool {
        let level0 = objective::LevelId::new(0);
        loop {
            let before = tr.len();
            for rec in st.cliques.records() {
                if !structure::is_valid_at(rec.validity, level0, None) {
                    continue;
                }
                let boxes = tr.boxes();
                let state = |m: &structure::BinaryLiteral| {
                    let l = m.to_trail_literal();
                    let b = boxes.get(l.column.slot()).copied();
                    (
                        b.is_some_and(|b| l.holds_in(b)),
                        b.is_some_and(|b| l.falsified_by(b)),
                    )
                };
                let trues = rec.members.iter().filter(|m| state(m).0).count();
                let open: Vec<_> = rec
                    .members
                    .iter()
                    .filter(|m| state(m) == (false, false))
                    .copied()
                    .collect();
                let exactly_one = rec.sense == structure::CliqueSense::ExactlyOne;
                if trues > 1 || (exactly_one && trues == 0 && open.is_empty()) {
                    return false;
                }
                let forced: Vec<_> = if trues == 1 {
                    open.iter()
                        .map(|m| m.negated().to_trail_literal())
                        .collect()
                } else if exactly_one && open.len() == 1 {
                    open.iter().map(|m| m.to_trail_literal()).collect()
                } else {
                    Vec::new()
                };
                for lit in forced {
                    if tr.propagate(lit, trail::TrailReason::Decision)
                        == Ok(trail::TightenOutcome::Conflict)
                    {
                        return false;
                    }
                }
            }
            for edge in st.implications.edges() {
                let trig = tr
                    .box_of(edge.trigger.column)
                    .is_some_and(|b| edge.trigger.holds_in(b));
                if trig
                    && structure::is_valid_at(edge.validity, level0, None)
                    && tr.propagate(edge.implied, trail::TrailReason::Decision)
                        == Ok(trail::TightenOutcome::Conflict)
                {
                    return false;
                }
            }
            if tr.len() == before {
                return true;
            }
        }
    }

    #[test]
    fn clique_propagation_matches_a_reference_fixpoint_on_random_walks() {
        // Structure comes from the clique rows, propagation runs on a row-free copy, so only
        // clique and implication propagation act; random walks with rollbacks must match.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let mut exactly_one_seen = 0_usize;
        for (n, cliques, max_len) in [(6_usize, 3_usize, 4_usize), (24, 8, 10), (96, 24, 40)] {
            for _ in 0..12 {
                let mut with_rows = builder::Builder::new();
                let mut bare = builder::Builder::new();
                let cols: Vec<_> = (0..n).map(|_| with_rows.add_binary().unwrap()).collect();
                for _ in 0..n {
                    let _ = bare.add_binary().unwrap();
                }
                for k in 0..u32::try_from(cliques).unwrap() {
                    let len = 2 + next(max_len - 1);
                    let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                    members.sort_unstable();
                    members.dedup();
                    if members.len() < 2 {
                        continue;
                    }
                    let negated = usize::from(next(4) == 0);
                    let terms = members
                        .iter()
                        .enumerate()
                        .map(|(i, &c)| {
                            (*cols.get(c).unwrap(), if i < negated { -1_i64 } else { 1 })
                        })
                        .collect();
                    let rhs = 1 - i64::try_from(negated).unwrap();
                    let range = if next(3) == 0 {
                        domain::Range::AtMost(rhs)
                    } else {
                        domain::Range::Equal(rhs)
                    };
                    with_rows
                        .add_linear_domain(
                            terms,
                            range,
                            constraint::Origin::Model(constraint::Tag::new(k)),
                        )
                        .unwrap();
                }
                let km_rows = model::Model::from_problem(&with_rows.build().unwrap()).unwrap();
                let km = Arc::new(model::Model::from_problem(&bare.build().unwrap()).unwrap());
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let st = structure::Structure::extract_from_model(&km_rows, &mut clk);
                exactly_one_seen = exactly_one_seen.saturating_add(
                    st.cliques
                        .records()
                        .iter()
                        .filter(|r| r.sense == structure::CliqueSense::ExactlyOne)
                        .count(),
                );
                let mut tr = trail::Trail::from_model(&km);
                let mut prop = propagation::Propagation::new(Arc::clone(&km));
                let mut reference = trail::Trail::from_model(&km);
                let root_ok = reference_structure_fixpoint(&st, &mut reference);
                let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                assert_eq!(
                    root_ok,
                    matches!(root, propagation::PropagateOutcome::Consistent { .. })
                );
                if !root_ok {
                    continue;
                }
                assert_eq!(tr.boxes(), reference.boxes());
                let mut decisions: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    trail::Literal,
                )> = Vec::new();
                for _ in 0..4 * n {
                    let free: Vec<_> = cols
                        .iter()
                        .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                        .copied()
                        .collect();
                    if free.is_empty() || next(5) == 0 {
                        let keep = next(decisions.len().saturating_add(1));
                        if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                            tr.rollback_to(mark);
                            prop.rollback_to(prop_mark);
                            decisions.truncate(keep);
                        }
                        continue;
                    }
                    let col = *free.get(next(free.len())).unwrap();
                    let lit = if next(2) == 0 {
                        trail::Literal::upper(col, 0)
                    } else {
                        trail::Literal::lower(col, 1)
                    };
                    let (mark, prop_mark) = (tr.mark(), prop.mark());
                    let _ = tr.push_decision(lit).unwrap();
                    let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                    let mut reference = trail::Trail::from_model(&km);
                    let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                        reference.propagate(d, trail::TrailReason::Decision)
                            != Ok(trail::TightenOutcome::Conflict)
                    }) && reference_structure_fixpoint(&st, &mut reference);
                    assert_eq!(
                        ok,
                        matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                        "n = {n}"
                    );
                    if ok {
                        assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                        decisions.push((mark, prop_mark, lit));
                    } else {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                    }
                }
            }
        }
        assert!(exactly_one_seen > 0);
    }

    #[test]
    fn implied_bounds_past_the_bound_limit_leave_a_free_side_open() {
        // `x >= 2^46 * y` implies `x >= 2^46 * lo(y)`, which leaves the representable range once
        // `lo(y) > 2^7`.
        for (y_lower, implied) in [(1, Some(1_i64 << 46)), (1 << 7, Some(1 << 53))]
            .into_iter()
            .chain([(1 << 8, None), (1 << 10, None)])
        {
            let mut mb = builder::Builder::new();
            let x = mb
                .add_column(
                    column::Column::sided(
                        column::Side::Finite(0),
                        column::Side::Free,
                        column::Integrality::Integer,
                    )
                    .unwrap(),
                )
                .unwrap();
            let y = mb.add_integer(y_lower, 1 << 20).unwrap();
            mb.add_linear_domain(
                vec![(x, 1), (y, -domain::COEFFICIENT_LIMIT)],
                domain::Range::AtLeast(0),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            mb.add_level(
                objective::Sense::Minimize,
                vec![(x, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
            let prob = mb.build().unwrap();
            let km = Arc::new(model::Model::from_problem(&prob).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::extract_from_model(&km, &mut clk);
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));

            let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
            assert!(matches!(
                out,
                propagation::PropagateOutcome::Consistent { .. }
            ));
            let lower = tr.box_of(x).unwrap().lower;
            assert_eq!(
                lower,
                domain::Endpoint::Finite(implied.unwrap_or(0)),
                "lo(y) = {y_lower}"
            );
        }
    }

    #[test]
    fn continuous_fbbt_cycle_converges_without_trail_explosion() {
        let mut mb = builder::Builder::new();
        let hi_bound = 1_000_000_000_i64;
        let c0 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let c1 = mb
            .add_column(
                column::Column::bounded(0, hi_bound, column::Integrality::Continuous).unwrap(),
            )
            .unwrap();
        let tag = constraint::Tag::new(0);
        // Slow contraction cycle: c0 <= c1 - 1 and c1 <= c0 (takes 10^9 unit decrements without
        // relative progress hysteresis).
        mb.add_linear_domain(
            vec![(c0, 1), (c1, -1)],
            domain::Range::AtMost(-1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(c1, 1), (c0, -1)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(c0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(Arc::clone(&km));

        let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert!(tr.len() < 16, "unexpected trail growth: {}", tr.len());
    }

    #[test]
    fn idle_worker_mark_and_rollback_restores_boxes_and_clears_queues() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x1, 1), (x2, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 2), (x2, 3)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);
        let tr_root = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr_root);
        let baseline_act = prop.activities.linear_act.clone();
        let baseline_boxes = prop.sync.boxes_cache.clone();

        let mut tr = trail::Trail::from_model(&km);
        let tr_mark = tr.mark();
        let prop_mark = prop.mark();

        // Node 1: fixes x0 = 1 -> propagates x1 = 0 -> propagates x2 = 1.
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(x2).unwrap().fixed_value(), Some(1));

        tr.rollback_to(tr_mark);
        prop.rollback_to(prop_mark);
        assert_eq!(prop.activities.linear_act, baseline_act);
        assert_eq!(prop.sync.boxes_cache, baseline_boxes);
        assert!(prop.queues.linear_queue.is_empty());

        // Node 2: longer trail of decisions + rollback.
        let tr_mark2 = tr.mark();
        let prop_mark2 = prop.mark();
        let _ = tr.push_decision(trail::Literal::upper(x1, 0)).unwrap();
        let _ = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        let out2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        tr.rollback_to(tr_mark2);
        prop.rollback_to(prop_mark2);
        assert_eq!(prop.activities.linear_act, baseline_act);
        assert_eq!(prop.sync.boxes_cache, baseline_boxes);
        assert!(prop.queues.linear_queue.is_empty());
    }

    #[test]
    fn rollback_to_preserves_mid_trail_synced_len_for_sibling_branches() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        let tag = constraint::Tag::new(0);
        // x0 + x1 <= 1 and x2 + x3 == 1: parent x0 = 1 leaves x2 and x3 open for child branches.
        mb.add_linear_domain(
            vec![(x0, 1), (x1, 1)],
            domain::Range::AtMost(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(x2, 1), (x3, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(tag),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1), (x3, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        let parent_dec = tr.push_decision(trail::Literal::lower(x0, 1)).unwrap();
        assert_eq!(parent_dec, trail::TightenOutcome::Tightened);
        let _ = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(!prop.has_pending_work());

        let parent_tr_mark = tr.mark();
        let parent_prop_mark = prop.mark();
        let parent_synced_len = prop.sync.synced_trail_len;
        let parent_boxes = tr.boxes().to_vec();

        // Branch child 1 on x2 = 1 -> x3 = 0, then roll back to parent checkpoint.
        let c1_dec = tr.push_decision(trail::Literal::lower(x2, 1)).unwrap();
        assert_eq!(c1_dec, trail::TightenOutcome::Tightened);
        let out_c1 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            out_c1,
            propagation::PropagateOutcome::Consistent { .. }
        ));

        tr.rollback_to(parent_tr_mark);
        prop.rollback_to(parent_prop_mark);
        assert_eq!(prop.sync.synced_trail_len, parent_synced_len);
        assert_eq!(prop.sync.boxes_cache, parent_boxes);
        assert!(!prop.has_pending_work());

        // Sibling branch x3 = 1 -> x2 = 0 from parent checkpoint matches fresh propagation exactly.
        let c2_dec = tr.push_decision(trail::Literal::lower(x3, 1)).unwrap();
        assert_eq!(c2_dec, trail::TightenOutcome::Tightened);
        let out_c2 = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);

        let mut fresh_tr = trail::Trail::from_model(&km);
        let mut fresh_prop = propagation::Propagation::new_idle(Arc::clone(&km));
        fresh_prop.sync_root_boxes_idle(&fresh_tr);
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x0, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let _ = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(
            fresh_tr
                .push_decision(trail::Literal::lower(x3, 1))
                .unwrap(),
            trail::TightenOutcome::Tightened
        );
        let out_fresh = fresh_prop.propagate(
            &mut fresh_tr,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert_eq!(out_c2, out_fresh);
        assert_eq!(tr.boxes(), fresh_tr.boxes());
    }

    #[test]
    fn objective_cutoff_propagates_integer_continuous_ties_and_vub_conflicts() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 10, column::Integrality::Continuous).unwrap())
            .unwrap();
        let b_vub = mb.add_binary().unwrap();
        let flow = mb.add_integer(0, 10).unwrap();
        // VUB: flow <= 5 * b_vub and demand flow >= 2 (active when b_vub == 1, impossible when b_vub == 0).
        mb.add_linear_domain(
            vec![(flow, 1), (b_vub, -5)],
            domain::Range::AtMost(0),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_linear_domain(
            vec![(flow, 1)],
            domain::Range::AtLeast(2),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        // Minimize 2*x0 + y_cont + 10*b_vub + 1 (offset 1).
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 2), (y_cont, 1), (b_vub, 10)],
            1_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::extract_from_model(&km, &mut clk);

        // Cutoff = 11/2 (5.5), prune_ties = true:
        // int_rhs = ceil(5.5) - 1 - offset(1) = 6 - 1 - 1 = 4; cont_rhs = 6 - 1 = 5.
        // b_vub >= 1 would cost 10 > 4 -> b_vub <= 0!
        // x0: 2*x0 <= 4 -> x0 <= 2!
        // y_cont: y_cont <= 5 (outer continuous bound for < 4.5)!
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);
        let mark = tr.mark();
        let prop_mark = prop.mark();

        let inc = number::Rational::new(11, 2).unwrap();
        let out = prop.propagate_objective_cutoff(0, &inc, true, &mut tr, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { applied } if applied >= 3
        ));
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
        assert_eq!(tr.box_of(x0).unwrap().upper, domain::Endpoint::Finite(2));
        assert_eq!(
            tr.box_of(y_cont).unwrap().upper,
            domain::Endpoint::Finite(5)
        );
        // Follow-up FBBT sees b_vub == 0 -> flow <= 0 vs flow >= 2 -> conflict!
        let follow = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            follow,
            propagation::PropagateOutcome::Conflict { .. }
        ));

        // Rollback and test strict vs non-strict tie handling on exact integer boundary:
        // Cutoff = 11 (offset 1 -> linear cutoff 10 with ties allowed vs 9 with strict prune_ties).
        tr.rollback_to(mark);
        prop.rollback_to(prop_mark);
        let inc11 = number::Rational::from(11_i128);
        let out_tie = prop.propagate_objective_cutoff(0, &inc11, false, &mut tr, &mut clk);
        assert!(matches!(
            out_tie,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        // With ties allowed: 10*b_vub <= 10 -> b_vub <= 1 remains open!
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(1));

        // With strict prune_ties = true at inc = 11: 10*b_vub <= 9 -> b_vub <= 0!
        let out_strict = prop.propagate_objective_cutoff(0, &inc11, true, &mut tr, &mut clk);
        assert!(matches!(
            out_strict,
            propagation::PropagateOutcome::Consistent { applied } if applied >= 1
        ));
        assert_eq!(tr.box_of(b_vub).unwrap().upper, domain::Endpoint::Finite(0));
    }

    #[test]
    fn objective_cutoff_respects_continuous_strict_outward_bound_and_detects_direct_conflict() {
        let mut mb = builder::Builder::new();
        let x_int = mb.add_integer(1, 5).unwrap();
        let y_cont = mb
            .add_column(column::Column::bounded(0, 5, column::Integrality::Continuous).unwrap())
            .unwrap();
        // Minimize 2*x_int + y_cont (min_act = 2).
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x_int, 2), (y_cont, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Incumbent = 3, prune_ties = true: 2*x_int + y_cont < 3 with x_int >= 1 -> y_cont < 1.
        // Continuous integer outer bound for y_cont < 1 MUST remain >= 1 (y_cont <= 1, NOT 0)!
        let inc3 = number::Rational::from(3_i128);
        let out = prop.propagate_objective_cutoff(0, &inc3, true, &mut tr, &mut clk);
        assert!(matches!(
            out,
            propagation::PropagateOutcome::Consistent { .. }
        ));
        assert_eq!(tr.box_of(x_int).unwrap().upper, domain::Endpoint::Finite(1));
        assert_eq!(
            tr.box_of(y_cont).unwrap().upper,
            domain::Endpoint::Finite(1)
        );

        // Incumbent = 2, prune_ties = true: min_act = 2 >= 2 -> immediate conflict!
        let inc2 = number::Rational::from(2_i128);
        let conf = prop.propagate_objective_cutoff(0, &inc2, true, &mut tr, &mut clk);
        assert!(matches!(
            conf,
            propagation::PropagateOutcome::Conflict {
                constraint: None,
                ..
            }
        ));
    }

    #[test]
    fn objective_cutoff_incremental_cache_skips_wide_cutoffs_and_clean_rounds_in_constant_work() {
        let mut mb = builder::Builder::new();
        let vars: Vec<_> = (0..16).map(|_| mb.add_binary().unwrap()).collect();
        let obj_terms: Vec<_> = vars.iter().map(|&v| (v, 1_i64)).collect();
        mb.add_level(
            objective::Sense::Minimize,
            obj_terms,
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Wide cutoff (100 >> max_spread = 1) builds cache once, then exits O(1) without scanning terms.
        let wide_inc = number::Rational::from(100_i128);
        let t0 = clk.spent_sub_ticks();
        let out1 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
        let first_cost = clk.spent_sub_ticks() - t0;
        assert!(matches!(
            out1,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(prop.is_objective_cutoff_clean(0, &wide_inc, false));

        // Repeated call at the same clean cutoff consumes zero additional work.
        let t1 = clk.spent_sub_ticks();
        let out2 = prop.propagate_objective_cutoff(0, &wide_inc, false, &mut tr, &mut clk);
        assert!(matches!(
            out2,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert_eq!(clk.spent_sub_ticks() - t1, 0);

        // Tighter wide cutoff (50) with cached table only pays O(1) (1 op), far less than initial build.
        let wide_inc2 = number::Rational::from(50_i128);
        let t2 = clk.spent_sub_ticks();
        let out3 = prop.propagate_objective_cutoff(0, &wide_inc2, false, &mut tr, &mut clk);
        let third_cost = clk.spent_sub_ticks() - t2;
        assert!(matches!(
            out3,
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(third_cost < first_cost);
    }

    /// Greatest bound-propagation fixpoint of `rows` from `tr`, recomputing every activity
    /// from scratch on each sweep; `false` on an empty box or an infeasible row.
    fn reference_linear_fixpoint(
        rows: &[(Vec<(column::Id, i64)>, domain::Range)],
        tr: &mut trail::Trail,
    ) -> bool {
        let ends = |tr: &trail::Trail, c: column::Id, k: i64| {
            let b = tr.box_of(c).unwrap();
            let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
            let (x, y) = (i128::from(k) * i128::from(l), i128::from(k) * i128::from(u));
            (x.min(y), x.max(y))
        };
        loop {
            let before = tr.len();
            for (terms, range) in rows {
                let (row_lo, row_hi) = range.bounds();
                // Activities are recomputed from scratch after every tightening.
                'row: loop {
                    let (total_min, total_max) = terms
                        .iter()
                        .map(|&(c, k)| ends(tr, c, k))
                        .fold((0_i128, 0_i128), |acc, e| (acc.0 + e.0, acc.1 + e.1));
                    for &(col, a) in terms {
                        let (own_min, own_max) = ends(tr, col, a);
                        let a128 = i128::from(a);
                        // a * x lies in [row_lo - rest_max, row_hi - rest_min].
                        let lo_ax = row_lo.map(|l| i128::from(l) - (total_max - own_max));
                        let hi_ax = row_hi.map(|u| i128::from(u) - (total_min - own_min));
                        let ceil =
                            |v: i128, d: i128| v.div_euclid(d) + i128::from(v.rem_euclid(d) != 0);
                        let (lo_x, hi_x) = if a > 0 {
                            (
                                lo_ax.map(|v| ceil(v, a128)),
                                hi_ax.map(|v| v.div_euclid(a128)),
                            )
                        } else {
                            (
                                hi_ax.map(|v| ceil(-v, -a128)),
                                lo_ax.map(|v| (-v).div_euclid(-a128)),
                            )
                        };
                        let b = tr.box_of(col).unwrap();
                        let (l, u) = (b.lower.finite().unwrap(), b.upper.finite().unwrap());
                        let lit = match (lo_x, hi_x) {
                            (Some(v), _) if v > i128::from(l) => {
                                trail::Literal::lower(col, i64::try_from(v).unwrap())
                            }
                            (_, Some(v)) if v < i128::from(u) => {
                                trail::Literal::upper(col, i64::try_from(v).unwrap())
                            }
                            _ => continue,
                        };
                        if tr.propagate(lit, trail::TrailReason::Decision)
                            == Ok(trail::TightenOutcome::Conflict)
                        {
                            return false;
                        }
                        continue 'row;
                    }
                    break;
                }
            }
            if tr.len() == before {
                return true;
            }
        }
    }

    #[test]
    fn linear_propagation_matches_a_full_scan_fixpoint_on_random_walks() {
        // Mixed-coefficient integer rows; random bound decisions with rollbacks must reach the
        // same boxes (and the same conflicts) as a from-scratch full-scan fixpoint.
        let mut rng = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        let mut tightened_by_rows = 0_usize;
        for (n, nrows, max_len) in [(8_usize, 4_usize, 6_usize), (32, 12, 24), (128, 24, 128)] {
            for _ in 0..10 {
                let mut b = builder::Builder::new();
                let cols: Vec<_> = (0..n)
                    .map(|_| {
                        let ub = [1_i64, 3, 7].get(next(3)).copied().unwrap();
                        b.add_integer(0, ub).unwrap()
                    })
                    .collect();
                let mut rows = Vec::new();
                for k in 0..u32::try_from(nrows).unwrap() {
                    let len = 2 + next(max_len - 1);
                    let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
                    members.sort_unstable();
                    members.dedup();
                    let terms: Vec<(column::Id, i64)> = members
                        .iter()
                        .map(|&c| {
                            let mag = 1 + i64::try_from(next(9)).unwrap();
                            let sign = if next(4) == 0 { -1 } else { 1 };
                            (*cols.get(c).unwrap(), sign * mag)
                        })
                        .collect();
                    let span: i64 = terms.iter().map(|t| t.1.abs()).sum();
                    let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap();
                    let range = match next(4) {
                        0 => domain::Range::AtLeast(rhs / 2),
                        1 => domain::Range::Equal(rhs / 3),
                        2 => domain::Range::between(-rhs / 4, rhs).unwrap(),
                        _ => domain::Range::AtMost(rhs),
                    };
                    // The builder rejects rows no point in the bounds can satisfy.
                    if b.add_linear_domain(
                        terms.clone(),
                        range,
                        constraint::Origin::Model(constraint::Tag::new(k)),
                    )
                    .is_ok()
                    {
                        rows.push((terms, range));
                    }
                }
                let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let mut tr = trail::Trail::from_model(&km);
                let mut prop = propagation::Propagation::new(Arc::clone(&km));
                let mut reference = trail::Trail::from_model(&km);
                let root_ok = reference_linear_fixpoint(&rows, &mut reference);
                let root = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                assert_eq!(
                    root_ok,
                    matches!(root, propagation::PropagateOutcome::Consistent { .. })
                );
                if !root_ok {
                    continue;
                }
                assert_eq!(tr.boxes(), reference.boxes(), "n = {n} root");
                let mut decisions: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    trail::Literal,
                )> = Vec::new();
                for _ in 0..3 * n {
                    let free: Vec<_> = cols
                        .iter()
                        .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                        .copied()
                        .collect();
                    if free.is_empty() || next(5) == 0 {
                        let keep = next(decisions.len().saturating_add(1));
                        if let Some(&(mark, prop_mark, _)) = decisions.get(keep) {
                            tr.rollback_to(mark);
                            prop.rollback_to(prop_mark);
                            decisions.truncate(keep);
                        }
                        continue;
                    }
                    let col = *free.get(next(free.len())).unwrap();
                    let cbox = tr.box_of(col).unwrap();
                    let (lo, hi) = (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                    let cut = lo + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                    let lit = if next(2) == 0 {
                        trail::Literal::upper(col, cut)
                    } else {
                        trail::Literal::lower(col, cut + 1)
                    };
                    let (mark, prop_mark) = (tr.mark(), prop.mark());
                    let _ = tr.push_decision(lit).unwrap();
                    let len_before = tr.len();
                    let out = prop.propagate(&mut tr, &st, level0, None, &mut clk);
                    let mut reference = trail::Trail::from_model(&km);
                    let ok = decisions.iter().map(|d| d.2).chain([lit]).all(|d| {
                        reference.propagate(d, trail::TrailReason::Decision)
                            != Ok(trail::TightenOutcome::Conflict)
                    }) && reference_linear_fixpoint(&rows, &mut reference);
                    assert_eq!(
                        ok,
                        matches!(out, propagation::PropagateOutcome::Consistent { .. }),
                        "n = {n}"
                    );
                    if ok {
                        assert_eq!(tr.boxes(), reference.boxes(), "n = {n}");
                        tightened_by_rows =
                            tightened_by_rows.saturating_add(tr.len().saturating_sub(len_before));
                        decisions.push((mark, prop_mark, lit));
                    } else {
                        tr.rollback_to(mark);
                        prop.rollback_to(prop_mark);
                    }
                }
            }
        }
        assert!(
            tightened_by_rows > 0,
            "the walks must exercise row propagation"
        );
    }

    /// Random mixed-sign integer rows over `n` columns with bounds `0..=7`.
    fn random_rows_model(
        n: usize,
        nrows: usize,
        next: &mut impl FnMut(usize) -> usize,
    ) -> model::Model {
        let mut b = builder::Builder::new();
        let cols: Vec<_> = (0..n).map(|_| b.add_integer(0, 7).unwrap()).collect();
        for k in 0..u32::try_from(nrows).unwrap() {
            let len = 2 + next(12);
            let mut members: Vec<usize> = (0..len).map(|_| next(n)).collect();
            members.sort_unstable();
            members.dedup();
            let terms: Vec<(column::Id, i64)> = members
                .iter()
                .map(|&c| {
                    let sign = if next(4) == 0 { -1 } else { 1 };
                    (
                        *cols.get(c).unwrap(),
                        sign * (1 + i64::try_from(next(5)).unwrap()),
                    )
                })
                .collect();
            let span: i64 = terms.iter().map(|t| 7 * t.1.abs()).sum();
            let rhs = i64::try_from(next(usize::try_from(span).unwrap())).unwrap() / 2;
            let _ = b.add_linear_domain(
                terms,
                domain::Range::AtMost(rhs),
                constraint::Origin::Model(constraint::Tag::new(k)),
            );
        }
        model::Model::from_problem(&b.build().unwrap()).unwrap()
    }

    #[test]
    fn incremental_backtrack_sync_matches_the_dense_sweep_on_random_walks() {
        // Two propagators follow the same random walk of decisions, propagations, trail-only
        // backtracks (synced through the shrink path) and checkpoint rollbacks; one is forced
        // onto the full column sweep. Boxes, activities and queues must agree after every step,
        // and the cache must equal the trail's boxes.
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            usize::try_from(rng % u64::try_from(bound.max(1)).unwrap()).unwrap()
        };
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        let mut shrinks = 0_usize;
        for n in [8_usize, 128, 2048] {
            for _ in 0..4 {
                let km = Arc::new(random_rows_model(n, n / 2 + 2, &mut next));
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
                let (mut tr_inc, mut tr_dense) =
                    (trail::Trail::from_model(&km), trail::Trail::from_model(&km));
                let mut inc = propagation::Propagation::new(Arc::clone(&km));
                let mut dense = propagation::Propagation::new(Arc::clone(&km));
                let _ = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
                let _ = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
                let mut marks: Vec<(
                    trail::TrailMark,
                    propagation::Checkpoint,
                    propagation::Checkpoint,
                )> = Vec::new();
                for step in 0..200 {
                    match next(6) {
                        0 | 1 if !marks.is_empty() => {
                            // Trail-only backtrack, then a sync through the shrink path.
                            let keep = next(marks.len());
                            let (mark, _, _) = *marks.get(keep).unwrap();
                            tr_inc.rollback_to(mark);
                            tr_dense.rollback_to(mark);
                            marks.truncate(keep);
                            dense.sync.log_base_len = usize::MAX;
                            shrinks += usize::from(tr_inc.len() < inc.sync.synced_trail_len);
                            inc.sync_from_trail(&tr_inc);
                            dense.sync_from_trail(&tr_dense);
                        }
                        2 if !marks.is_empty() => {
                            let keep = next(marks.len());
                            let (mark, inc_mark, dense_mark) = *marks.get(keep).unwrap();
                            tr_inc.rollback_to(mark);
                            tr_dense.rollback_to(mark);
                            inc.rollback_to(inc_mark);
                            dense.rollback_to(dense_mark);
                            marks.truncate(keep);
                        }
                        _ => {
                            let col = column::Id::new(u32::try_from(next(n)).unwrap());
                            let Some(cbox) = tr_inc.box_of(col) else {
                                continue;
                            };
                            let (lo, hi) =
                                (cbox.lower.finite().unwrap(), cbox.upper.finite().unwrap());
                            if lo == hi {
                                continue;
                            }
                            let cut = lo
                                + i64::try_from(next(usize::try_from(hi - lo).unwrap())).unwrap();
                            let lit = if next(2) == 0 {
                                trail::Literal::upper(col, cut)
                            } else {
                                trail::Literal::lower(col, cut + 1)
                            };
                            marks.push((tr_inc.mark(), inc.mark(), dense.mark()));
                            let _ = tr_inc.push_decision(lit);
                            let _ = tr_dense.push_decision(lit);
                            let a = inc.propagate(&mut tr_inc, &st, level0, None, &mut clk);
                            let b = dense.propagate(&mut tr_dense, &st, level0, None, &mut clk);
                            assert_eq!(
                                matches!(a, propagation::PropagateOutcome::Consistent { .. }),
                                matches!(b, propagation::PropagateOutcome::Consistent { .. }),
                                "n={n} step={step}"
                            );
                        }
                    }
                    assert_eq!(tr_inc.boxes(), tr_dense.boxes(), "n={n} step={step}");
                    assert_eq!(
                        inc.sync.boxes_cache, dense.sync.boxes_cache,
                        "n={n} step={step}"
                    );
                    assert_eq!(
                        inc.activities.linear_act, dense.activities.linear_act,
                        "n={n} step={step}"
                    );
                    assert_eq!(
                        inc.queues.linear_queue, dense.queues.linear_queue,
                        "n={n} step={step}"
                    );
                    if tr_inc.len() == inc.sync.synced_trail_len {
                        assert_eq!(
                            inc.sync.boxes_cache.as_slice(),
                            tr_inc.boxes(),
                            "n={n} step={step}"
                        );
                    }
                }
            }
        }
        assert!(shrinks > 0, "the walks must exercise the shrink path");
    }

    /// `chains` implication chains `x_0 <= x_1 <= .. <= x_{len-1}` over binaries.
    fn chain_model(chains: usize, len: usize) -> (Arc<model::Model>, Vec<Vec<column::Id>>) {
        let mut b = builder::Builder::new();
        let cols: Vec<Vec<column::Id>> = (0..chains)
            .map(|_| (0..len).map(|_| b.add_binary().unwrap()).collect())
            .collect();
        let mut tag = 0_u32;
        for chain in &cols {
            for pair in chain.windows(2) {
                let (&lo, &hi) = (pair.first().unwrap(), pair.last().unwrap());
                b.add_linear_domain(
                    vec![(lo, 1), (hi, -1)],
                    domain::Range::AtMost(0),
                    constraint::Origin::Model(constraint::Tag::new(tag)),
                )
                .unwrap();
                tag += 1;
            }
        }
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        (km, cols)
    }

    /// Asserts `prop` is synced to `tr` with the trail's boxes and a fresh replay's activities.
    fn assert_matches_fresh(prop: &propagation::Propagation, tr: &trail::Trail, what: &str) {
        let mut fresh = propagation::Propagation::new_idle(Arc::clone(&prop.model));
        fresh.sync_from_trail(tr);
        assert_eq!(prop.sync.synced_trail_len, tr.len(), "{what}");
        assert_eq!(prop.sync.boxes_cache.as_slice(), tr.boxes(), "{what}");
        assert_eq!(prop.sync.boxes_cache, fresh.sync.boxes_cache, "{what}");
        assert_eq!(
            prop.activities.linear_act, fresh.activities.linear_act,
            "{what}"
        );
    }

    /// Pushes `lits` as decisions on `tr`, each propagated by a throwaway propagator.
    fn grow_elsewhere(km: &Arc<model::Model>, tr: &mut trail::Trail, lits: &[trail::Literal]) {
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let mut helper = propagation::Propagation::new_idle(Arc::clone(km));
        for &lit in lits {
            let _ = tr.push_decision(lit).unwrap();
            let out = helper.propagate(tr, &st, objective::LevelId::new(0), None, &mut clk);
            assert!(matches!(
                out,
                propagation::PropagateOutcome::Consistent { .. }
            ));
        }
    }

    #[test]
    fn diverged_history_resyncs_on_a_depth_ladder() {
        // Chain heads at one, then chain tails at zero, at depths K = 1, 2, 3: every history
        // change the cache did not see (a trail that shrank and regrew, a lagging checkpoint,
        // a fresh propagator over local boxes, a diverged clone) must resync to the trail.
        let len = 4;
        let level0 = objective::LevelId::new(0);
        let st = structure::Structure::default();
        for k in 1..=3_usize {
            let (km, cols) = chain_model(k, len);
            let heads: Vec<_> = cols
                .iter()
                .map(|c| trail::Literal::lower(*c.first().unwrap(), 1))
                .collect();
            let tails: Vec<_> = cols
                .iter()
                .map(|c| trail::Literal::upper(*c.last().unwrap(), 0))
                .collect();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut propagate_all = |prop: &mut propagation::Propagation,
                                     tr: &mut trail::Trail,
                                     lits: &[trail::Literal]| {
                for &lit in lits {
                    let _ = tr.push_decision(lit).unwrap();
                    let out = prop.propagate(tr, &st, level0, None, &mut clk);
                    assert!(matches!(
                        out,
                        propagation::PropagateOutcome::Consistent { .. }
                    ));
                }
            };

            // Shrink then regrow past the synced length before any sync.
            let mut tr = trail::Trail::from_model(&km);
            let root = tr.mark();
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            propagate_all(&mut prop, &mut tr, &heads);
            assert_eq!(prop.sync.synced_trail_len, k * len);
            tr.rollback_to(root);
            grow_elsewhere(&km, &mut tr, &tails);
            assert!(tr.len() >= prop.sync.synced_trail_len);
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("regrown k={k}"));

            // A checkpoint taken while the cache lags the trail, then rolled back to.
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            prop.sync_from_trail(&tr);
            for &lit in &heads {
                let _ = tr.push_decision(lit).unwrap();
            }
            let (tr_mark, cp) = (tr.mark(), prop.mark());
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(tr.len(), k * len);
            tr.rollback_to(tr_mark);
            prop.rollback_to(cp);
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("lagging k={k}"));

            // A fresh propagator rolled back to its origin over a trail with local boxes.
            let mut tr = trail::Trail::from_model(&km);
            grow_elsewhere(&km, &mut tr, &heads);
            let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
            prop.rollback_to(prop.mark());
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("fresh k={k}"));

            // A clone that diverged below the synced length, then back to the source.
            let mut clone = tr.clone();
            clone.rollback_to(root);
            grow_elsewhere(&km, &mut clone, &tails);
            assert!(clone.len() >= prop.sync.synced_trail_len);
            prop.sync_from_trail(&clone);
            assert_matches_fresh(&prop, &clone, &format!("clone k={k}"));
            prop.sync_from_trail(&tr);
            assert_matches_fresh(&prop, &tr, &format!("source k={k}"));
        }
    }

    #[test]
    fn backtrack_sync_costs_its_changes_not_the_column_count() {
        // One decision on a short chain, undone by a trail-only backtrack: the shrink sync's
        // scan work is the same whatever the number of unrelated columns.
        let mut scans = Vec::new();
        for n in [1_000_usize, 8_000, 64_000] {
            let mut b = builder::Builder::new();
            let cols: Vec<_> = (0..n).map(|_| b.add_binary().unwrap()).collect();
            let (x, y) = (*cols.first().unwrap(), *cols.get(1).unwrap());
            b.add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtMost(1),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let st = structure::Structure::default();
            let level0 = objective::LevelId::new(0);
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            let mark = tr.mark();
            let _ = tr.push_decision(trail::Literal::lower(x, 1));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            assert_eq!(tr.box_of(y).and_then(|b| b.fixed_value()), Some(0));
            tr.rollback_to(mark);
            prop.work.pending_scan_ops = 0;
            prop.sync_from_trail(&tr);
            assert_eq!(prop.sync.boxes_cache.as_slice(), tr.boxes());
            scans.push(prop.work.pending_scan_ops);
        }
        assert!(scans.windows(2).all(|w| w.first() == w.last()), "{scans:?}");
    }

    #[test]
    fn slack_rows_cost_constant_work_per_decision_across_row_lengths() {
        // `sum_i i * x_i <= len / 2` over binaries: the root fixes every `x_i` with `i > len / 2`,
        // after which fixing an open column to zero leaves the slack at least every remaining
        // spread, so the row must not be rescanned whatever its length.
        let mut per_decision = Vec::new();
        for len in [16_usize, 64, 256, 1_024, 4_096] {
            let mut b = builder::Builder::new();
            let cols: Vec<_> = (0..len).map(|_| b.add_binary().unwrap()).collect();
            let cap = i64::try_from(len / 2).unwrap();
            b.add_linear_domain(
                cols.iter()
                    .enumerate()
                    .map(|(i, &c)| (c, i64::try_from(i).unwrap() + 1))
                    .collect(),
                domain::Range::AtMost(cap),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
            let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
            let st = structure::Structure::default();
            let level0 = objective::LevelId::new(0);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
            let mut tr = trail::Trail::from_model(&km);
            let mut prop = propagation::Propagation::new(Arc::clone(&km));
            let _ = prop.propagate(&mut tr, &st, level0, None, &mut clk);
            let open: Vec<_> = cols
                .iter()
                .filter(|&&c| tr.box_of(c).unwrap().fixed_value().is_none())
                .copied()
                .collect();
            assert_eq!(open.len(), len / 2);
            let t0 = clk.spent_sub_ticks();
            for &col in open.iter().rev() {
                let _ = tr.push_decision(trail::Literal::upper(col, 0)).unwrap();
                assert!(matches!(
                    prop.propagate(&mut tr, &st, level0, None, &mut clk),
                    propagation::PropagateOutcome::Consistent { applied: 0 }
                ));
            }
            let spent = clk.spent_sub_ticks().saturating_sub(t0);
            per_decision.push(spent / u64::try_from(open.len()).unwrap());
        }
        let (first, rest) = per_decision.split_first().unwrap();
        assert!(rest.iter().all(|c| c <= first), "{per_decision:?}");
    }

    #[test]
    fn rollback_to_preserves_clean_objective_cache_when_no_box_state_changed() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 2).unwrap();
        let x1 = mb.add_integer(0, 2).unwrap();
        let x2 = mb.add_integer(0, 2).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 2)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1), (x1, 1), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Push a trail tightening and run `propagate_objective_cutoff` so `linear_queue` holds
        // pending work while `objective_cache` becomes clean.
        assert_eq!(
            tr.push_decision(trail::Literal::upper(x0, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        let inc = number::Rational::from(100_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &inc, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        assert!(prop.has_pending_work());
        assert!(prop.is_objective_cutoff_clean(0, &inc, false));

        // No-op `rollback_to(mark)` clears dirty queues without invalidating `objective_cache`.
        let mark_after = prop.mark();
        let tr_mark = tr.mark();
        prop.rollback_to(mark_after);
        assert!(!prop.has_pending_work());
        assert!(prop.is_objective_cutoff_clean(0, &inc, false));

        // Real state rollback (undoing a later tightening) invalidates `objective_cache`.
        assert_eq!(
            tr.push_decision(trail::Literal::upper(x1, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
        tr.rollback_to(tr_mark);
        prop.rollback_to(mark_after);
        assert!(!prop.has_pending_work());
        assert!(!prop.is_objective_cutoff_clean(0, &inc, false));
    }

    #[test]
    fn div_floor_and_ceil_i128_match_euclid_reference() {
        let nums = [
            0_i128,
            1,
            -1,
            6,
            -6,
            7,
            -7,
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            i128::from(i64::MAX),
            i128::from(i64::MIN) - 11,
            i128::from(i64::MAX) + 11,
        ];
        for &n in &nums {
            assert_eq!(bounds::div_floor_i128(n, 0), None);
            assert_eq!(bounds::div_ceil_i128(n, -2), None);
            for d in [
                1_i128,
                2,
                3,
                9,
                i128::from(i64::MAX),
                i128::from(i64::MAX) + 5,
            ] {
                let q = n.div_euclid(d);
                let c = if n.rem_euclid(d) == 0 {
                    Some(q)
                } else {
                    q.checked_add(1)
                };
                assert_eq!(bounds::div_floor_i128(n, d), Some(q), "floor {n}/{d}");
                assert_eq!(bounds::div_ceil_i128(n, d), c, "ceil {n}/{d}");
            }
        }
    }

    #[test]
    fn bit_queue_matches_btreeset_across_word_and_summary_boundaries() {
        use std::collections::BTreeSet;

        for &cap in &[0_usize, 1, 64, 65, 4096, 4097, 8192] {
            let mut q = super::state::BitQueue::new_empty(cap);
            let mut ref_set = BTreeSet::new();
            assert!(q.is_empty());
            assert_eq!(q.len(), 0);
            assert_eq!(q.pop_first(), None);

            if cap > 0 {
                q.fill_prefix(cap);
                ref_set.extend(0..cap);
                assert_eq!(q.len(), ref_set.len());
                // Pop a prefix, then clear and verify empty.
                for _ in 0..cap.min(70) {
                    assert_eq!(q.pop_first(), ref_set.pop_first());
                    assert_eq!(q.len(), ref_set.len());
                }
                q.clear();
                ref_set.clear();
                assert!(q.is_empty());
                assert_eq!(q.pop_first(), None);
            }

            // Deterministic pseudo-random insert/pop/clear across boundary indices and growth.
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ u64::try_from(cap).unwrap_or(0);
            let mut next_u64 = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                state
            };
            let probes = [
                0_usize,
                1,
                63,
                64,
                65,
                4095,
                4096,
                4097,
                8192,
                cap.saturating_add(129),
            ];
            for step in 0..400_usize {
                let r = next_u64();
                if r % 19 == 0 {
                    q.clear();
                    ref_set.clear();
                } else if r % 3 == 0 {
                    assert_eq!(q.pop_first(), ref_set.pop_first(), "cap={cap} step={step}");
                } else {
                    let r_usize = usize::try_from(r).unwrap_or(usize::MAX);
                    let slot = if r % 5 == 0 {
                        probes.get(r_usize % probes.len()).copied().unwrap_or(0)
                    } else {
                        r_usize % (cap.max(64).saturating_add(200))
                    };
                    q.insert(slot);
                    ref_set.insert(slot);
                }
                assert_eq!(q.len(), ref_set.len(), "cap={cap} step={step}");
                assert_eq!(q.is_empty(), ref_set.is_empty(), "cap={cap} step={step}");
            }
            while !ref_set.is_empty() {
                assert_eq!(q.pop_first(), ref_set.pop_first());
            }
            assert_eq!(q.pop_first(), None);
            assert!(q.is_empty());
        }
    }

    #[test]
    fn objective_cutoff_cache_col_to_term_lut_tracks_coalesced_and_absent_columns() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        let x3 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x2, 5), (x0, 2), (x0, 1), (x3, 4), (x3, -4)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        let cutoff = number::Rational::from(10_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 0 }
        ));
        let cache = prop
            .activities
            .objective_cache
            .as_ref()
            .expect("cache built");
        assert_eq!(cache.terms.len(), 2);
        assert_eq!(cache.col_to_term.len(), km.num_cols());
        assert_eq!(cache.col_to_term.get(x0.slot()).copied(), Some(0));
        assert_eq!(cache.col_to_term.get(x1.slot()).copied(), Some(u32::MAX));
        assert_eq!(cache.col_to_term.get(x2.slot()).copied(), Some(1));
        assert_eq!(cache.col_to_term.get(x3.slot()).copied(), Some(u32::MAX));
        assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

        // Tightening absent column x1 keeps cache clean; tightening x0 marks dirty and updates min.
        assert_eq!(
            tr.push_decision(trail::Literal::lower(x1, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(prop.is_objective_cutoff_clean(0, &cutoff, false));

        assert_eq!(
            tr.push_decision(trail::Literal::lower(x0, 1)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr);
        assert!(!prop.is_objective_cutoff_clean(0, &cutoff, false));
        let updated = prop
            .activities
            .objective_cache
            .as_ref()
            .expect("cache present");
        assert_eq!(updated.act.min_finite, 3);
    }

    #[test]
    fn objective_cutoff_active_spreads_skips_narrow_terms_and_updates_on_rollback() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_binary().unwrap();
        let x1 = mb.add_binary().unwrap();
        let x2 = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 100), (x1, 10), (x2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let prob = mb.build().unwrap();
        let km = Arc::new(model::Model::from_problem(&prob).unwrap());
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new_idle(Arc::clone(&km));
        prop.sync_root_boxes_idle(&tr);

        // Cutoff 50 fixes x0=0 (spread 100 > 50) while x1 (10) and x2 (1) stay untouched.
        let cutoff50 = number::Rational::from(50_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff50, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x0).unwrap().upper.finite(), Some(0));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
        assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));
        let prop_after_x0 = prop.mark();
        let tr_after_x0 = tr.mark();

        // Tightening cutoff to 5 leaves spread-0 fixed x0 omitted and propagates x1=0 (10 > 5).
        let cutoff5 = number::Rational::from(5_i128);
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
        assert_eq!(tr.box_of(x2).unwrap().upper.finite(), Some(1));

        // Rollback restores x1's active spread without leaving stale entries in active_spreads.
        tr.rollback_to(tr_after_x0);
        prop.rollback_to(prop_after_x0);
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(1));
        assert!(matches!(
            prop.propagate_objective_cutoff(0, &cutoff5, false, &mut tr, &mut clk),
            propagation::PropagateOutcome::Consistent { applied: 1 }
        ));
        assert_eq!(tr.box_of(x1).unwrap().upper.finite(), Some(0));
    }

    #[test]
    fn sync_from_trail_detects_free_to_finite_lower_tightening_conflict() {
        let mut b = builder::Builder::new();
        let x = b
            .sided(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(10),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let y = b.add_integer(6, 6).unwrap();
        let r0 = b
            .add_linear_domain(
                vec![(x, 1), (y, 1)],
                domain::Range::AtMost(10),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        let st = structure::Structure::new();
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut tr1 = trail::Trail::from_model(&km);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // Sync `prop` against a trail that tightens `x >= 2`, then diverge a fresh trail to `x >= 5`.
        let mut tr2 = tr1.clone();
        assert_eq!(
            tr1.push_decision(trail::Literal::lower(x, 2)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        prop.sync_from_trail(&tr1);
        assert_eq!(
            tr2.push_decision(trail::Literal::lower(x, 5)).unwrap(),
            trail::TightenOutcome::Tightened
        );
        // `5 + 6 = 11 > 10` must enqueue `r0` and report conflict even though `old.lower == Free`.
        let outcome = prop.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            outcome,
            propagation::PropagateOutcome::Conflict {
                constraint: Some(id),
                ..
            } if id == r0
        ));
    }

    #[test]
    fn sync_from_trail_mixed_widen_and_tighten_still_enqueues_tightened_side() {
        let mut b = builder::Builder::new();
        let x = b.add_integer(0, 30).unwrap();
        let r0 = b
            .add_linear_domain(
                vec![(x, 1)],
                domain::Range::AtLeast(25),
                constraint::Origin::Model(constraint::Tag::new(0)),
            )
            .unwrap();
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        let st = structure::Structure::new();
        let mut prop = propagation::Propagation::new(Arc::clone(&km));
        let mut tr1 = trail::Trail::from_model(&km);
        let mut tr2 = tr1.clone();
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        // tr1 tightens x in [10, 30]; tr2 diverges to [5, 20] (widens lower, tightens upper).
        tr1.push_decision(trail::Literal::lower(x, 10)).unwrap();
        prop.sync_from_trail(&tr1);
        // Clear queues from initial sync.
        let _ = prop.propagate(&mut tr1, &st, objective::LevelId::new(0), None, &mut clk);

        tr2.push_decision(trail::Literal::lower(x, 5)).unwrap();
        tr2.push_decision(trail::Literal::upper(x, 20)).unwrap();
        let outcome = prop.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk);
        assert!(matches!(
            outcome,
            propagation::PropagateOutcome::Conflict {
                constraint: Some(id),
                ..
            } if id == r0
        ));
    }

    #[test]
    fn cloned_settled_propagation_and_trail_are_send_sync_and_match_fresh_decisions() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<propagation::Propagation>();
        assert_send_sync::<trail::Trail>();

        let mut b = builder::Builder::new();
        let x = b.add_binary().unwrap();
        let y = b.add_binary().unwrap();
        let z = b.add_integer(0, 5).unwrap();
        let origin = constraint::Origin::Model(constraint::Tag::new(0));
        b.add_linear_domain(vec![(x, 1), (y, 1)], domain::Range::AtLeast(1), origin)
            .unwrap();
        b.add_linear_domain(
            vec![(x, 2), (y, 2), (z, 1)],
            domain::Range::AtMost(5),
            origin,
        )
        .unwrap();
        b.add_linear_domain(vec![(z, 1)], domain::Range::AtLeast(2), origin)
            .unwrap();
        let km = Arc::new(model::Model::from_problem(&b.build().unwrap()).unwrap());
        let st = structure::Structure::new();
        let lvl = objective::LevelId::new(0);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());

        let mut fresh_prop = propagation::Propagation::new(Arc::clone(&km));
        let mut fresh_trail = trail::Trail::from_model(&km);
        let root_out = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
        assert!(matches!(
            root_out,
            propagation::PropagateOutcome::Consistent { .. }
        ));

        let mut cloned_prop = fresh_prop.clone();
        let mut cloned_trail = fresh_trail.clone();
        assert!(fresh_prop.clone_ops() >= 1);
        assert!(fresh_trail.clone_ops() >= 1);
        assert_eq!(cloned_trail, fresh_trail);

        // Apply matching decisions, check identical outcomes, then roll back identically.
        let fm = fresh_trail.mark();
        let fp = fresh_prop.mark();
        let cm = cloned_trail.mark();
        let cp = cloned_prop.mark();

        let _ = fresh_trail.push_decision(trail::Literal::upper(x, 0));
        let _ = cloned_trail.push_decision(trail::Literal::upper(x, 0));
        let fo = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
        let co = cloned_prop.propagate(&mut cloned_trail, &st, lvl, None, &mut clk);
        assert_eq!(fo, co);
        assert_eq!(fresh_trail, cloned_trail);

        fresh_trail.rollback_to(fm);
        fresh_prop.rollback_to(fp);
        cloned_trail.rollback_to(cm);
        cloned_prop.rollback_to(cp);
        assert_eq!(fresh_trail, cloned_trail);

        // Diverging conflict decision produces identical Conflict witness on both.
        let _ = fresh_trail.push_decision(trail::Literal::lower(x, 1));
        let _ = fresh_trail.push_decision(trail::Literal::lower(y, 1));
        let _ = cloned_trail.push_decision(trail::Literal::lower(x, 1));
        let _ = cloned_trail.push_decision(trail::Literal::lower(y, 1));
        let fc = fresh_prop.propagate(&mut fresh_trail, &st, lvl, None, &mut clk);
        let cc = cloned_prop.propagate(&mut cloned_trail, &st, lvl, None, &mut clk);
        assert!(matches!(fc, propagation::PropagateOutcome::Conflict { .. }));
        assert_eq!(fc, cc);
    }

    #[test]
    fn propagate_returns_invariant_instead_of_conflict_on_trail_column_error() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        let y = mb.add_binary().unwrap();
        mb.add_linear_domain(
            vec![(x, 1), (y, 1)],
            domain::Range::AtLeast(1),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1), (y, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());

        let mut short_mb = builder::Builder::new();
        let sx = short_mb.add_binary().unwrap();
        short_mb
            .add_level(
                objective::Sense::Minimize,
                vec![(sx, 1)],
                0_i64,
                objective::HoldRule::exact(),
            )
            .unwrap();
        let short_km = model::Model::from_problem(&short_mb.build().unwrap()).unwrap();
        let mut short_trail = trail::Trail::from_model(&short_km);
        let _ = short_trail
            .push_decision(trail::Literal::upper(sx, 0))
            .unwrap();

        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let mut prop = propagation::Propagation::new(km);
        let out = prop.propagate(
            &mut short_trail,
            &st,
            objective::LevelId::new(0),
            None,
            &mut clk,
        );
        assert!(
            matches!(out, propagation::PropagateOutcome::Invariant(_)),
            "expected Invariant on out-of-range trail column, got {out:?}"
        );
    }

    #[test]
    fn apply_literal_returns_invariant_on_out_of_range_column() {
        let mut mb = builder::Builder::new();
        let x = mb.add_binary().unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(km);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let invalid = trail::Literal::lower(column::Id::new(99), 1);
        let res = prop.apply_literal(&mut tr, invalid, trail::TrailReason::Decision, &mut clk);
        assert!(res.is_err(), "expected Err(invariant::Error), got {res:?}");
    }

    #[test]
    fn linear_row_mid_scan_enables_opposite_bound_unbounded_and_finite() {
        // Case 1: unbounded lower bounds drop free_min from 2 -> 0 mid-scan, enabling hi=29.
        let mut mb1 = builder::Builder::new();
        let u0 = mb1
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(5),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let u1 = mb1
            .add_column(
                column::Column::sided(
                    column::Side::Free,
                    column::Side::Finite(5),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let u2 = mb1.add_integer(9, 10).unwrap();
        mb1.add_linear_domain(
            vec![(u0, 2), (u1, 2), (u2, 1)],
            domain::Range::Equal(29),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb1.add_level(
            objective::Sense::Minimize,
            vec![(u2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km1 = Arc::new(model::Model::from_problem(&mb1.build().unwrap()).unwrap());
        let mut tr1 = trail::Trail::from_model(&km1);
        let mut prop1 = propagation::Propagation::new(km1);
        let mut clk1 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let out1 = prop1.propagate(&mut tr1, &st, objective::LevelId::new(0), None, &mut clk1);
        assert_eq!(
            out1,
            propagation::PropagateOutcome::Consistent { applied: 3 }
        );
        assert_eq!(tr1.box_of(u0).unwrap().lower, domain::Endpoint::Finite(5));
        assert_eq!(tr1.box_of(u1).unwrap().lower, domain::Endpoint::Finite(5));
        assert_eq!(tr1.box_of(u2).unwrap().upper, domain::Endpoint::Finite(9));
        assert_eq!(
            prop1
                .activities
                .linear_max_spreads
                .first()
                .copied()
                .flatten(),
            Some(0)
        );

        // Case 2: all-finite bounds shrink slack below max_sp mid-scan, enabling hi=29.
        let mut mb2 = builder::Builder::new();
        let f0 = mb2.add_integer(0, 5).unwrap();
        let f1 = mb2.add_integer(0, 5).unwrap();
        let f2 = mb2.add_integer(9, 10).unwrap();
        mb2.add_linear_domain(
            vec![(f0, 2), (f1, 2), (f2, 1)],
            domain::Range::Equal(29),
            constraint::Origin::Model(constraint::Tag::new(1)),
        )
        .unwrap();
        mb2.add_level(
            objective::Sense::Minimize,
            vec![(f2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km2 = Arc::new(model::Model::from_problem(&mb2.build().unwrap()).unwrap());
        let mut tr2 = trail::Trail::from_model(&km2);
        let mut prop2 = propagation::Propagation::new(km2);
        let mut clk2 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out2 = prop2.propagate(&mut tr2, &st, objective::LevelId::new(0), None, &mut clk2);
        assert_eq!(
            out2,
            propagation::PropagateOutcome::Consistent { applied: 3 }
        );
        assert_eq!(tr2.box_of(f2).unwrap().upper, domain::Endpoint::Finite(9));
        assert_eq!(
            prop2
                .activities
                .linear_max_spreads
                .first()
                .copied()
                .flatten(),
            Some(0)
        );

        // Case 3: symmetric hi -> lo direction on an all-finite equality row.
        let mut mb3 = builder::Builder::new();
        let s0 = mb3.add_integer(0, 5).unwrap();
        let s1 = mb3.add_integer(0, 5).unwrap();
        let s2 = mb3.add_integer(0, 1).unwrap();
        mb3.add_linear_domain(
            vec![(s0, 2), (s1, 2), (s2, 1)],
            domain::Range::Equal(1),
            constraint::Origin::Model(constraint::Tag::new(2)),
        )
        .unwrap();
        mb3.add_level(
            objective::Sense::Minimize,
            vec![(s2, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km3 = Arc::new(model::Model::from_problem(&mb3.build().unwrap()).unwrap());
        let mut tr3 = trail::Trail::from_model(&km3);
        let mut prop3 = propagation::Propagation::new(km3);
        let mut clk3 = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let out3 = prop3.propagate(&mut tr3, &st, objective::LevelId::new(0), None, &mut clk3);
        assert_eq!(
            out3,
            propagation::PropagateOutcome::Consistent { applied: 3 }
        );
        assert_eq!(tr3.box_of(s0).unwrap().upper, domain::Endpoint::Finite(0));
        assert_eq!(tr3.box_of(s1).unwrap().upper, domain::Endpoint::Finite(0));
        assert_eq!(tr3.box_of(s2).unwrap().lower, domain::Endpoint::Finite(1));
        assert_eq!(
            prop3
                .activities
                .linear_max_spreads
                .first()
                .copied()
                .flatten(),
            Some(0)
        );
    }

    #[test]
    fn linear_row_mid_scan_conflict_on_fixed_column() {
        let mut mb = builder::Builder::new();
        let x0 = mb.add_integer(0, 5).unwrap();
        let x1 = mb.add_integer(0, 5).unwrap();
        let x2 = mb.add_integer(9, 9).unwrap();
        mb.add_linear_domain(
            vec![(x0, 2), (x1, 2), (x2, 1)],
            domain::Range::Equal(28),
            constraint::Origin::Model(constraint::Tag::new(0)),
        )
        .unwrap();
        mb.add_level(
            objective::Sense::Minimize,
            vec![(x0, 1)],
            0_i64,
            objective::HoldRule::exact(),
        )
        .unwrap();
        let km = Arc::new(model::Model::from_problem(&mb.build().unwrap()).unwrap());
        let row_id = km.linear_rows().first().unwrap().id;
        let mut tr = trail::Trail::from_model(&km);
        let mut prop = propagation::Propagation::new(km);
        let mut clk = clock::DetClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::uniform());
        let st = structure::Structure::default();
        let out = prop.propagate(&mut tr, &st, objective::LevelId::new(0), None, &mut clk);
        assert_eq!(
            out,
            propagation::PropagateOutcome::Conflict {
                constraint: Some(row_id),
                witness: Some(propagation::ConflictWitness::Constraint { id: row_id }),
            }
        );
    }

    #[test]
    fn adjust_term_delta_matches_overflow_recompute_at_i128_max() {
        let mut act = super::activity::RowActivity::default();
        let terms: [(i64, domain::Endpoint, domain::Endpoint); 5] = [
            (
                i64::MIN,
                domain::Endpoint::Finite(i64::MIN),
                domain::Endpoint::Finite(i64::MIN),
            ),
            (1, domain::Endpoint::Finite(-2), domain::Endpoint::Free),
            (
                i64::MAX,
                domain::Endpoint::Finite(i64::MAX),
                domain::Endpoint::Finite(i64::MAX),
            ),
            (
                i64::MAX,
                domain::Endpoint::Finite(2),
                domain::Endpoint::Finite(2),
            ),
            (1, domain::Endpoint::Finite(2), domain::Endpoint::Free),
        ];
        for (coeff, lo, hi) in terms {
            let cbox = trail::ColBox {
                lower: lo,
                upper: hi,
                integrality: column::Integrality::Integer,
            };
            act.add_term(coeff, cbox);
        }
        assert_eq!(act.overflow_terms, 0);
        assert_eq!(act.min_finite, i128::MAX);

        let old_box = trail::ColBox {
            lower: domain::Endpoint::Finite(-2),
            upper: domain::Endpoint::Free,
            integrality: column::Integrality::Integer,
        };
        let new_box = trail::ColBox {
            lower: domain::Endpoint::Finite(-2),
            upper: domain::Endpoint::Finite(9),
            integrality: column::Integrality::Integer,
        };
        let delta = super::activity::ColumnDelta::new(old_box, new_box);
        assert!(
            !act.try_adjust_term_delta(1, &delta),
            "unchanged lower endpoint -2 at min_finite == i128::MAX must trigger overflow fallback"
        );
    }
}
