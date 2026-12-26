//! Incremental box-change application and incident activity maintenance for propagation.

use milp_core::clock;
use milp_core::invariant;
use milp_core::problem::column;

use super::activity;
use super::bounds;
use super::state;
use crate::kernel::{model, trail};

mod objective;
mod queue;

impl super::Propagation {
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

    let boxes = &sync.boxes_cache;
    touched = touched.saturating_add(adjust_linear(
        model, boxes, activities, queues, col, &delta, enqueue,
    ));
    if enqueue {
        let ind_slots = model.literal_indicator_slots(col);
        touched = touched.saturating_add(ind_slots.len());
        for &ind_slot in ind_slots {
            queues.ind_queue.insert(ind_slot);
        }
    }
    touched = touched.saturating_add(adjust_indicators(
        model, boxes, activities, queues, col, &delta, enqueue,
    ));
    touched = touched.saturating_add(adjust_cardinalities(
        model, activities, queues, col, &delta, enqueue,
    ));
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

/// Moves one term of `act` by `delta`, recomputing the row on `i128` overflow; returns the terms
/// a recompute scanned.
#[inline]
fn adjust_activity<'m>(
    act: &mut activity::RowActivity,
    coeff: i64,
    delta: &activity::ColumnDelta,
    boxes: &[trail::ColBox],
    row_terms: impl FnOnce() -> &'m [model::CsrTerm],
) -> usize {
    if act.try_adjust_term_delta(coeff, delta) {
        return 0;
    }
    let terms = row_terms();
    *act = activity::RowActivity::compute(terms, boxes);
    terms.len()
}

#[inline]
fn adjust_linear(
    model: &model::Model,
    boxes: &[trail::ColBox],
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    col: column::Id,
    delta: &activity::ColumnDelta,
    enqueue: bool,
) -> usize {
    let entries = model.col_linear_entries(col);
    let mut touched = entries.len();
    // A widened column can only raise the stored spread bound of its rows.
    let widened_width = delta.widened.then(|| delta.new_width());
    for entry in entries {
        if let Some(act) = activities.linear_act.get_mut(entry.row_slot) {
            touched =
                touched.saturating_add(adjust_activity(act, entry.coeff, delta, boxes, || {
                    model.linear_terms(entry.row_slot)
                }));
            if enqueue {
                queues.linear_queue.insert(entry.row_slot);
            }
        }
        if let Some(new_width) = widened_width
            && let Some(ub) = activities.linear_max_spreads.get_mut(entry.row_slot)
            && let Some(cur_ub) = *ub
        {
            *ub = activity::term_spread_with_width(entry.coeff, new_width).map(|sp| cur_ub.max(sp));
        }
    }
    touched
}

#[inline]
fn adjust_indicators(
    model: &model::Model,
    boxes: &[trail::ColBox],
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    col: column::Id,
    delta: &activity::ColumnDelta,
    enqueue: bool,
) -> usize {
    let entries = model.col_indicator_payload_entries(col);
    let mut touched = entries.len();
    for entry in entries {
        if let Some(act) = activities.ind_act.get_mut(entry.row_slot) {
            touched =
                touched.saturating_add(adjust_activity(act, entry.coeff, delta, boxes, || {
                    model.indicator_terms(entry.row_slot)
                }));
            if enqueue {
                queues.ind_queue.insert(entry.row_slot);
            }
        }
    }
    touched
}

#[inline]
fn adjust_cardinalities(
    model: &model::Model,
    activities: &mut state::ActivityStore,
    queues: &mut state::DirtyQueues,
    col: column::Id,
    delta: &activity::ColumnDelta,
    enqueue: bool,
) -> usize {
    let card_slots = model.col_cardinality_slots(col);
    let is_one_changed = delta.old_is_one != delta.new_is_one;
    let can_be_one_changed = delta.old_can_be_one != delta.new_can_be_one;
    if !(is_one_changed || can_be_one_changed || enqueue) {
        return card_slots.len();
    }
    for &card_slot in card_slots {
        let Some(ca) = activities.card_act.get_mut(card_slot) else {
            continue;
        };
        if is_one_changed {
            ca.fixed_ones = if delta.new_is_one {
                ca.fixed_ones.saturating_add(1)
            } else {
                ca.fixed_ones.saturating_sub(1)
            };
        }
        if can_be_one_changed {
            ca.max_possible_ones = if delta.new_can_be_one {
                ca.max_possible_ones.saturating_add(1)
            } else {
                ca.max_possible_ones.saturating_sub(1)
            };
        }
        if enqueue {
            queues.card_queue.insert(card_slot);
        }
    }
    card_slots.len()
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
