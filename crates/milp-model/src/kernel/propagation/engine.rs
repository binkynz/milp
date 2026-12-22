//! Fixpoint queue draining, objective-cutoff propagation, and incremental box/activity updates.

use std::cmp::Reverse;

use milp_core::clock;
use milp_core::invariant;
use milp_core::problem::{column, objective};
use milp_core::space::node as space_node;
use milp_exact::number;

use super::activity;
use super::bounds;
use super::state;
use crate::kernel::{model, structure, trail};

impl super::Propagation {
    /// Runs sparse fixpoint propagation over linear rows, native indicators,
    /// native cardinalities, cliques, and binary implications metered on `clock`.
    pub fn propagate(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> super::PropagateOutcome {
        self.sync_from_trail(trail);
        debug_assert_eq!(self.sync.synced_trail_len, trail.len());
        let outcome = self.drain_queues(trail, st, level, lineage, clock);
        self.record_pending_work(clock);

        outcome
    }

    /// Dequeues dirty rows, indicators, cardinalities, and structure columns until fixpoint,
    /// conflict, or frame expiry. Each dequeue is one Propagation op (the queue pop plus the
    /// residual test that decides whether the entry needs a term scan), recorded at the top of
    /// the next iteration so frame expiry sees it.
    pub(super) fn drain_queues(
        &mut self,
        trail: &mut trail::Trail,
        st: &structure::Structure,
        level: objective::LevelId,
        lineage: Option<&space_node::Lineage>,
        clock: &mut clock::DetClock,
    ) -> super::PropagateOutcome {
        let mut applied = 0_usize;

        while !self.queues.linear_queue.is_empty()
            || !self.queues.ind_queue.is_empty()
            || !self.queues.card_queue.is_empty()
            || !self.queues.col_struct_queue.is_empty()
        {
            self.record_pending_work(clock);
            if clock.is_frame_expired() {
                return super::PropagateOutcome::BudgetExpired { applied };
            }
            self.add_pending_propagation(1);

            if let Some(row_slot) = self.queues.linear_queue.pop_first() {
                match self.propagate_linear_row(row_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.linear_queue.insert(row_slot);
                        return super::PropagateOutcome::BudgetExpired {
                            applied: applied.saturating_add(added),
                        };
                    }
                    bounds::StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return super::PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                    bounds::StepOutcome::Invariant(err) => {
                        return super::PropagateOutcome::Invariant(err);
                    }
                }
                continue;
            }

            if let Some(ind_slot) = self.queues.ind_queue.pop_first() {
                match self.propagate_indicator(ind_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.ind_queue.insert(ind_slot);
                        return super::PropagateOutcome::BudgetExpired {
                            applied: applied.saturating_add(added),
                        };
                    }
                    bounds::StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return super::PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                    bounds::StepOutcome::Invariant(err) => {
                        return super::PropagateOutcome::Invariant(err);
                    }
                }
                continue;
            }

            if let Some(card_slot) = self.queues.card_queue.pop_first() {
                match self.propagate_cardinality(card_slot, trail, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.card_queue.insert(card_slot);
                        return super::PropagateOutcome::BudgetExpired {
                            applied: applied.saturating_add(added),
                        };
                    }
                    bounds::StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return super::PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                    bounds::StepOutcome::Invariant(err) => {
                        return super::PropagateOutcome::Invariant(err);
                    }
                }
                continue;
            }

            if let Some(col_slot) = self.queues.col_struct_queue.pop_first()
                && let Ok(slot_u32) = u32::try_from(col_slot)
            {
                let col = column::Id::new(slot_u32);
                match self.propagate_structure_col(col, trail, st, level, lineage, clock) {
                    bounds::StepOutcome::Ok(added) => applied = applied.saturating_add(added),
                    bounds::StepOutcome::BudgetExpired(added) => {
                        self.queues.col_struct_queue.insert(col_slot);
                        return super::PropagateOutcome::BudgetExpired {
                            applied: applied.saturating_add(added),
                        };
                    }
                    bounds::StepOutcome::Conflict {
                        constraint,
                        witness,
                    } => {
                        return super::PropagateOutcome::Conflict {
                            constraint,
                            witness,
                        };
                    }
                    bounds::StepOutcome::Invariant(err) => {
                        return super::PropagateOutcome::Invariant(err);
                    }
                }
            }
        }

        super::PropagateOutcome::Consistent { applied }
    }

    /// Returns `true` when the cached objective cutoff state for `level_slot` is already at a
    /// clean fixpoint for `(cutoff, prune_ties)` with no objective column tightenings pending.
    #[must_use]
    pub fn is_objective_cutoff_clean(
        &self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
    ) -> bool {
        self.activities
            .objective_cache
            .as_ref()
            .is_some_and(|cache| {
                cache.level_slot == level_slot
                    && !cache.obj_dirty
                    && cache
                        .last_checked
                        .as_ref()
                        .is_some_and(|(prev_cut, prev_ties)| {
                            prev_cut == cutoff && *prev_ties == prune_ties
                        })
            })
    }

    /// Propagates an active-level objective cutoff bound (`c^T x + offset <= cutoff`, or
    /// `< cutoff` when `prune_ties` is true) over `trail`, using an incrementally maintained
    /// objective [`activity::RowActivity`] cache so no-op checks complete in `O(1)`.
    pub fn propagate_objective_cutoff(
        &mut self,
        level_slot: usize,
        cutoff: &number::Rational,
        prune_ties: bool,
        trail: &mut trail::Trail,
        clock: &mut clock::DetClock,
    ) -> super::PropagateOutcome {
        self.sync_from_trail(trail);
        self.record_pending_work(clock);
        if clock.is_frame_expired() {
            return super::PropagateOutcome::BudgetExpired { applied: 0 };
        }
        let Some(level_spec) = self.model.levels().get(level_slot).copied() else {
            return super::PropagateOutcome::Consistent { applied: 0 };
        };
        let Some((int_rhs, cont_rhs)) =
            bounds::cutoff_activity_limits(cutoff, level_spec.offset, prune_ties)
        else {
            return super::PropagateOutcome::Consistent { applied: 0 };
        };

        let needs_rebuild = self
            .activities
            .objective_cache
            .as_ref()
            .is_none_or(|c| c.level_slot != level_slot);
        if needs_rebuild {
            let cache =
                state::ObjectiveCutoffCache::build(&self.model, level_slot, &self.sync.boxes_cache);
            clock.record(
                clock::CounterFamily::Propagation,
                u64::try_from(cache.terms.len().max(1)).unwrap_or(u64::MAX),
            );
            self.activities.objective_cache = Some(cache);
        }

        let Some(cache_ref) = self.activities.objective_cache.as_ref() else {
            return super::PropagateOutcome::Consistent { applied: 0 };
        };
        if cache_ref.coalesce_overflow || cache_ref.terms.is_empty() {
            return super::PropagateOutcome::Consistent { applied: 0 };
        }
        if !cache_ref.obj_dirty
            && cache_ref
                .last_checked
                .as_ref()
                .is_some_and(|(prev_cut, prev_ties)| prev_cut == cutoff && *prev_ties == prune_ties)
        {
            return super::PropagateOutcome::Consistent { applied: 0 };
        }

        let act = cache_ref.act;
        if act.overflow_terms > 0 {
            return super::PropagateOutcome::Consistent { applied: 0 };
        }
        if act.free_min == 0 && act.min_finite > int_rhs {
            clock.record(clock::CounterFamily::Propagation, 1);
            return super::PropagateOutcome::Conflict {
                constraint: None,
                witness: None,
            };
        }
        let gap_opt = int_rhs.checked_sub(act.min_finite);
        let top_entry = cache_ref.active_spreads.first().copied();
        let no_tightenable = act.free_min > 1
            || (act.free_max == 0 && act.max_finite <= int_rhs)
            || (act.free_min == 0
                && match top_entry {
                    None => true,
                    Some((Some(Reverse(top_sp)), _)) => gap_opt.is_none_or(|gap| gap >= top_sp),
                    Some((None, _)) => false,
                });
        if no_tightenable {
            clock.record(clock::CounterFamily::Propagation, 1);
            if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
                cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
                cache_mut.obj_dirty = false;
            }
            return super::PropagateOutcome::Consistent { applied: 0 };
        }

        let mut candidates = Vec::new();
        for &(sp_opt, term_idx) in &cache_ref.active_spreads {
            let matches = if act.free_min == 1 {
                sp_opt.is_none()
            } else {
                match sp_opt {
                    None => true,
                    Some(Reverse(sp)) => gap_opt.is_some_and(|gap| sp > gap),
                }
            };
            if !matches {
                break;
            }
            candidates.push(usize::try_from(term_idx).unwrap_or(usize::MAX));
        }
        clock.record(
            clock::CounterFamily::Propagation,
            u64::try_from(candidates.len().max(1)).unwrap_or(u64::MAX),
        );

        let mut applied = 0_usize;
        for idx in candidates {
            if clock.is_frame_expired() {
                if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
                    cache_mut.last_checked = None;
                    cache_mut.obj_dirty = true;
                }
                return super::PropagateOutcome::BudgetExpired { applied };
            }
            let Some(&term) = self
                .activities
                .objective_cache
                .as_ref()
                .and_then(|c| c.terms.get(idx))
            else {
                continue;
            };
            let Some(&cbox) = self.sync.boxes_cache.get(term.column.slot()) else {
                continue;
            };
            let Some(cur_act) = self.activities.objective_cache.as_ref().map(|c| c.act) else {
                continue;
            };
            let rhs = if cbox.integrality == column::Integrality::Integer {
                int_rhs
            } else {
                cont_rhs
            };
            let Some(lit) = bounds::derive_upper_cutoff_literal(term, cbox, cur_act, rhs) else {
                continue;
            };

            match self.apply_literal(
                trail,
                lit,
                trail::TrailReason::ObjectiveCutoff {
                    level: level_spec.id,
                },
                clock,
            ) {
                Ok(bounds::ApplyOutcome::Applied(n)) => {
                    if n > 0 {
                        applied = applied.saturating_add(n);
                        if let Some(next_act) =
                            self.activities.objective_cache.as_ref().map(|c| c.act)
                            && next_act.overflow_terms == 0
                            && next_act.free_min == 0
                            && next_act.min_finite > int_rhs
                        {
                            return super::PropagateOutcome::Conflict {
                                constraint: None,
                                witness: None,
                            };
                        }
                    }
                }
                Ok(bounds::ApplyOutcome::Conflict) => {
                    return super::PropagateOutcome::Conflict {
                        constraint: None,
                        witness: None,
                    };
                }
                Err(err) => {
                    return super::PropagateOutcome::Invariant(err);
                }
            }
        }

        if let Some(cache_mut) = self.activities.objective_cache.as_mut() {
            cache_mut.last_checked = Some((cutoff.clone(), prune_ties));
            cache_mut.obj_dirty = false;
        }

        super::PropagateOutcome::Consistent { applied }
    }

    /// Applies a tightened `new_box` for `col`, logging the old box for rollback under trail
    /// position `tag` (raised to keep tags monotone), and returns the number of activity entries
    /// touched (see [`Self::adjust_col_activities`]).
    pub(super) fn apply_col_change(
        &mut self,
        col: column::Id,
        new_box: trail::ColBox,
        tag: usize,
    ) -> u64 {
        apply_col_change_parts(
            &self.model,
            &mut self.sync,
            &mut self.activities,
            &mut self.queues,
            col,
            new_box,
            tag,
        )
    }

    /// Restores `target_box` for `col` without queueing rows, returning the number of activity
    /// entries touched (see [`Self::adjust_col_activities`]).
    pub(super) fn restore_col_box_without_enqueue(
        &mut self,
        col: column::Id,
        target_box: trail::ColBox,
    ) -> u64 {
        let slot = col.slot();
        let Some(&old_box) = self.sync.boxes_cache.get(slot) else {
            return 0;
        };
        if old_box == target_box {
            return 0;
        }
        adjust_col_activities_parts(
            &self.model,
            &mut self.sync,
            &mut self.activities,
            &mut self.queues,
            col,
            BoxMove {
                old_box,
                new_box: target_box,
                enqueue: false,
            },
        )
    }

    /// Moves `col` from `old_box` to `new_box` in every incident activity and returns the
    /// elements touched: one for the box itself, one per incident linear, indicator-literal,
    /// indicator-payload, and cardinality entry, one for the objective cache lookup, and the
    /// full row length for any activity recomputed after an `i128` overflow.
    pub(super) fn adjust_col_activities(
        &mut self,
        col: column::Id,
        old_box: trail::ColBox,
        new_box: trail::ColBox,
        enqueue: bool,
    ) -> u64 {
        adjust_col_activities_parts(
            &self.model,
            &mut self.sync,
            &mut self.activities,
            &mut self.queues,
            col,
            BoxMove {
                old_box,
                new_box,
                enqueue,
            },
        )
    }

    pub(super) fn apply_literal(
        &mut self,
        trail: &mut trail::Trail,
        lit: trail::Literal,
        reason: trail::TrailReason,
        clock: &mut clock::DetClock,
    ) -> Result<bounds::ApplyOutcome, invariant::Error> {
        apply_literal_parts(
            &self.model,
            &mut self.sync,
            &mut self.activities,
            &mut self.queues,
            trail,
            LiteralStep { lit, reason },
            clock,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) struct BoxMove {
    pub(super) old_box: trail::ColBox,
    pub(super) new_box: trail::ColBox,
    pub(super) enqueue: bool,
}

#[derive(Clone, Copy)]
pub(super) struct LiteralStep {
    pub(super) lit: trail::Literal,
    pub(super) reason: trail::TrailReason,
}

pub(super) fn mark_synced_parts(sync: &mut state::TrailSyncCache, trail: &trail::Trail) {
    let len = trail.len();
    sync.synced_trail_len = len;
    sync.synced_serial = len.checked_sub(1).and_then(|i| trail.serial_at(i));
}

fn apply_col_change_parts(
    model: &model::Model,
    sync: &mut state::TrailSyncCache,
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    col: column::Id,
    new_box: trail::ColBox,
    tag: usize,
) -> u64 {
    let slot = col.slot();
    let Some(&old_box) = sync.boxes_cache.get(slot) else {
        return 0;
    };
    if old_box == new_box {
        return 0;
    }
    let tag = sync.undo_log.last().map_or(tag, |last| tag.max(last.tag));
    sync.undo_log.push(state::UndoEntry { col, old_box, tag });
    adjust_col_activities_parts(
        model,
        sync,
        activities,
        queues,
        col,
        BoxMove {
            old_box,
            new_box,
            enqueue: true,
        },
    )
}

pub(super) fn adjust_col_activities_parts(
    model: &model::Model,
    sync: &mut state::TrailSyncCache,
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    col: column::Id,
    mv: BoxMove,
) -> u64 {
    let BoxMove {
        old_box,
        new_box,
        enqueue,
    } = mv;
    let slot = col.slot();
    if let Some(cell) = sync.boxes_cache.get_mut(slot) {
        *cell = new_box;
    }
    let delta = activity::ColumnDelta::new(old_box, new_box);
    let mut touched = 1_usize;

    let linear_entries = model.col_linear_entries(col);
    touched = touched.saturating_add(linear_entries.len());
    if delta.widened {
        let new_width = delta.new_width();
        for entry in linear_entries {
            if let Some(act) = activities.linear_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term_delta(entry.coeff, &delta) {
                    let terms = model.linear_terms(entry.row_slot);
                    touched = touched.saturating_add(terms.len());
                    *act = activity::RowActivity::compute(terms, &sync.boxes_cache);
                }
                if enqueue {
                    queues.linear_queue.insert(entry.row_slot);
                }
            }
            if let Some(ub) = activities.linear_max_spreads.get_mut(entry.row_slot)
                && let Some(cur_ub) = *ub
            {
                *ub = activity::term_spread_with_width(entry.coeff, new_width)
                    .map(|sp| cur_ub.max(sp));
            }
        }
    } else if enqueue {
        for entry in linear_entries {
            if let Some(act) = activities.linear_act.get_mut(entry.row_slot) {
                if !act.try_adjust_term_delta(entry.coeff, &delta) {
                    let terms = model.linear_terms(entry.row_slot);
                    touched = touched.saturating_add(terms.len());
                    *act = activity::RowActivity::compute(terms, &sync.boxes_cache);
                }
                queues.linear_queue.insert(entry.row_slot);
            }
        }
    } else {
        for entry in linear_entries {
            if let Some(act) = activities.linear_act.get_mut(entry.row_slot)
                && !act.try_adjust_term_delta(entry.coeff, &delta)
            {
                let terms = model.linear_terms(entry.row_slot);
                touched = touched.saturating_add(terms.len());
                *act = activity::RowActivity::compute(terms, &sync.boxes_cache);
            }
        }
    }

    if enqueue {
        let ind_slots = model.literal_indicator_slots(col);
        touched = touched.saturating_add(ind_slots.len());
        for &ind_slot in ind_slots {
            queues.ind_queue.insert(ind_slot);
        }
    }

    let ind_payload_entries = model.col_indicator_payload_entries(col);
    touched = touched.saturating_add(ind_payload_entries.len());
    for entry in ind_payload_entries {
        if let Some(act) = activities.ind_act.get_mut(entry.row_slot) {
            if !act.try_adjust_term_delta(entry.coeff, &delta) {
                let terms = model.indicator_terms(entry.row_slot);
                touched = touched.saturating_add(terms.len());
                *act = activity::RowActivity::compute(terms, &sync.boxes_cache);
            }
            if enqueue {
                queues.ind_queue.insert(entry.row_slot);
            }
        }
    }

    let card_slots = model.col_cardinality_slots(col);
    touched = touched.saturating_add(card_slots.len());
    let is_one_changed = delta.old_is_one != delta.new_is_one;
    let can_be_one_changed = delta.old_can_be_one != delta.new_can_be_one;
    if is_one_changed || can_be_one_changed || enqueue {
        for &card_slot in card_slots {
            if let Some(ca) = activities.card_act.get_mut(card_slot) {
                if is_one_changed {
                    if delta.new_is_one {
                        ca.fixed_ones = ca.fixed_ones.saturating_add(1);
                    } else {
                        ca.fixed_ones = ca.fixed_ones.saturating_sub(1);
                    }
                }
                if can_be_one_changed {
                    if delta.new_can_be_one {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_add(1);
                    } else {
                        ca.max_possible_ones = ca.max_possible_ones.saturating_sub(1);
                    }
                }
                if enqueue {
                    queues.card_queue.insert(card_slot);
                }
            }
        }
    }

    if enqueue {
        touched = touched.saturating_add(1);
        queues.col_struct_queue.insert(slot);
    }

    if let Some(cache) = activities.objective_cache.as_mut()
        && !cache.coalesce_overflow
    {
        touched = touched.saturating_add(1);
        if let Some(&term_idx) = cache.col_to_term.get(slot)
            && term_idx != u32::MAX
            && let Some(&term) = cache
                .terms
                .get(usize::try_from(term_idx).unwrap_or(usize::MAX))
        {
            if !cache.act.try_adjust_term_delta(term.coeff, &delta) {
                touched = touched.saturating_add(cache.terms.len());
                cache.act = activity::RowActivity::compute(&cache.terms, &sync.boxes_cache);
            }
            cache.update_term_spread(term_idx, term.coeff, old_box, new_box);
            if enqueue {
                cache.obj_dirty = true;
            }
        }
    }

    bounds::usize_ops(touched)
}

pub(super) fn apply_literal_parts(
    model: &model::Model,
    sync: &mut state::TrailSyncCache,
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    trail: &mut trail::Trail,
    step: LiteralStep,
    clock: &mut clock::DetClock,
) -> Result<bounds::ApplyOutcome, invariant::Error> {
    let LiteralStep { lit, reason } = step;
    match trail.propagate(lit, reason) {
        Ok(trail::TightenOutcome::Tightened) => {
            if let Some(new_box) = trail.box_of(lit.column) {
                let tag = trail.len().saturating_sub(1);
                let ops = apply_col_change_parts(
                    model, sync, activities, queues, lit.column, new_box, tag,
                );
                if ops > 0 {
                    clock.record(clock::CounterFamily::Propagation, ops);
                }
            }
            mark_synced_parts(sync, trail);
            Ok(bounds::ApplyOutcome::Applied(1))
        }
        Ok(trail::TightenOutcome::Unchanged) => Ok(bounds::ApplyOutcome::Applied(0)),
        Ok(trail::TightenOutcome::Conflict) => Ok(bounds::ApplyOutcome::Conflict),
        Err(_err) => Err(invariant::Error::new(&"propagation::apply_literal::trail")),
    }
}
