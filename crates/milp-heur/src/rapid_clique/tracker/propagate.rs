//! Assignment propagation and trail synchronization helpers for [`super::ClauseTracker`].

use std::cmp::Reverse;

use milp_core::{clock, domain, invariant};
use milp_model::kernel::{model, trail};

use crate::verify;

pub(super) fn assign_and_propagate(
    tracker: &mut super::ClauseTracker,
    km: &model::Model,
    col: usize,
    val: i64,
    cur_trail: &mut trail::Trail,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<bool, invariant::Error> {
    let mut queue = std::mem::take(&mut tracker.trail.prop_queue);
    let mut touched_cids = std::mem::take(&mut tracker.trail.touched_cids);
    queue.clear();
    queue.push((col, val));
    touched_cids.clear();

    let res: Result<bool, invariant::Error> = 'prop: {
        let mut ops = 0_usize;

        while let Some((c, v)) = queue.pop() {
            // Charge the cascade as it grows so a long chain of forced literals observes
            // the frame deadline instead of paying for the whole chain after the fact.
            if ops >= super::CASCADE_CHARGE_CHUNK {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8)).unwrap_or(u64::MAX),
                );
                ops = 0;
            }
            if frame.is_expired() {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                break 'prop Ok(false);
            }
            if let Some(prev) = tracker.trail.lit_state.get(c).copied().flatten() {
                if prev == v {
                    continue;
                }
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                break 'prop Ok(false);
            }
            let Some(col_spec) = km.columns().get(c) else {
                continue;
            };
            let side = if v == 1 {
                domain::Side::Lower
            } else {
                domain::Side::Upper
            };
            let lit = trail::Literal {
                column: col_spec.id,
                side,
                value: v,
            };
            let pushed =
                verify::push_decision_checked(cur_trail, lit, &"rapid_clique::push_decision");
            if !matches!(pushed, Ok(true)) {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                break 'prop pushed;
            }
            if let Some(slot) = tracker.trail.lit_state.get_mut(c) {
                *slot = Some(v);
                tracker.trail.lit_undo.push(c);
            }
            if tracker.hubs.hub_enable_val.get(c).copied().flatten() == Some(v)
                && let Some(cover_cids) = tracker.hubs.hub_cover_clauses.get(c)
            {
                ops = ops.saturating_add(cover_cids.len());
                for &cid2 in cover_cids {
                    if let Some(cnt) = tracker.hubs.hub_cover_count.get_mut(cid2) {
                        *cnt = cnt.saturating_add(1);
                        tracker.hubs.hub_undo_log.push(cid2);
                    }
                }
            }

            let incidents = tracker
                .graph
                .col_to_clauses
                .get(c)
                .map_or(&[][..], Vec::as_slice);
            ops = ops.saturating_add(incidents.len().max(1));
            for &(cid, true_val) in incidents {
                let Some(cl) = tracker.graph.clauses.get_mut(cid) else {
                    continue;
                };
                tracker.trail.undo_log.push(super::UndoEntry {
                    clause_idx: cid,
                    prev_true: cl.true_count,
                    prev_false: cl.false_count,
                    prev_open: cl.open_count,
                });
                cl.open_count = cl.open_count.saturating_sub(1);
                if v == true_val {
                    cl.true_count = cl.true_count.saturating_add(1);
                } else {
                    cl.false_count = cl.false_count.saturating_add(1);
                }
                if cl.is_conflict() {
                    frame.record(
                        clock::CounterFamily::Polish,
                        u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                    );
                    break 'prop Ok(false);
                }
                if cl.open_count > 0 && cl.true_count == cl.max_true {
                    ops = ops.saturating_add(cl.lits.len());
                    for &other_lit in &cl.lits {
                        if tracker
                            .trail
                            .lit_state
                            .get(other_lit.col)
                            .copied()
                            .flatten()
                            .is_none()
                        {
                            queue
                                .push((other_lit.col, if other_lit.true_val == 1 { 0 } else { 1 }));
                        }
                    }
                } else if cl.open_count > 0
                    && cl.true_count.saturating_add(cl.open_count) == cl.min_true
                {
                    ops = ops.saturating_add(cl.lits.len());
                    for &other_lit in &cl.lits {
                        if tracker
                            .trail
                            .lit_state
                            .get(other_lit.col)
                            .copied()
                            .flatten()
                            .is_none()
                        {
                            queue.push((other_lit.col, other_lit.true_val));
                        }
                    }
                } else if cl.needs_branch() {
                    touched_cids.push(cid);
                }
            }

            if let Some(ng_list) = tracker.nogoods.col_to_nogoods.get(c) {
                ops = ops.saturating_add(ng_list.len());
                for &(nid, true_val) in ng_list {
                    if let Some(ng) = tracker.nogoods.nogoods.get_mut(nid) {
                        ng.open_count = ng.open_count.saturating_sub(1);
                        if v == true_val {
                            ng.true_count = ng.true_count.saturating_add(1);
                        } else {
                            ng.false_count = ng.false_count.saturating_add(1);
                        }
                        if ng.is_conflict() {
                            frame.record(
                                clock::CounterFamily::Polish,
                                u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                            );
                            break 'prop Ok(false);
                        }
                        if ng.true_count == 0 && ng.open_count == 1 {
                            for &other_lit in &ng.lits {
                                if tracker
                                    .trail
                                    .lit_state
                                    .get(other_lit.col)
                                    .copied()
                                    .flatten()
                                    .is_none()
                                {
                                    queue.push((other_lit.col, other_lit.true_val));
                                }
                            }
                        }
                    }
                }
            }
        }

        touched_cids.sort_unstable();
        touched_cids.dedup();
        for &cid in &touched_cids {
            if let Some(cl) = tracker.graph.clauses.get(cid)
                && cl.needs_branch()
            {
                let tie = tracker
                    .graph
                    .clause_tie_inv
                    .get(cid)
                    .copied()
                    .unwrap_or(usize::MAX);
                let item = Reverse((cl.heap_priority(), tie, cid));
                if cl.min_true > 0
                    && tracker.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) > 0
                {
                    tracker.graph.covered_heap.push(item);
                } else {
                    tracker.graph.open_heap.push(item);
                }
            }
        }

        tracker.trail.synced_entries = cur_trail.entries().len();
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        Ok(true)
    };

    tracker.trail.prop_queue = queue;
    tracker.trail.touched_cids = touched_cids;

    res
}

pub(super) fn assign_col(tracker: &mut super::ClauseTracker, col: usize, val: i64) -> bool {
    if let Some(prev) = tracker.trail.lit_state.get(col).copied().flatten() {
        return prev == val;
    }
    if let Some(slot) = tracker.trail.lit_state.get_mut(col) {
        *slot = Some(val);
        tracker.trail.lit_undo.push(col);
    }
    if tracker.hubs.hub_enable_val.get(col).copied().flatten() == Some(val)
        && let Some(cover_cids) = tracker.hubs.hub_cover_clauses.get(col)
    {
        for &cid2 in cover_cids {
            if let Some(cnt) = tracker.hubs.hub_cover_count.get_mut(cid2) {
                *cnt = cnt.saturating_add(1);
                tracker.hubs.hub_undo_log.push(cid2);
            }
        }
    }

    let incidents = tracker
        .graph
        .col_to_clauses
        .get(col)
        .map_or(&[][..], Vec::as_slice);
    for &(cid, true_val) in incidents {
        let Some(cl) = tracker.graph.clauses.get_mut(cid) else {
            continue;
        };
        tracker.trail.undo_log.push(super::UndoEntry {
            clause_idx: cid,
            prev_true: cl.true_count,
            prev_false: cl.false_count,
            prev_open: cl.open_count,
        });
        cl.open_count = cl.open_count.saturating_sub(1);
        if val == true_val {
            cl.true_count = cl.true_count.saturating_add(1);
        } else {
            cl.false_count = cl.false_count.saturating_add(1);
        }
        if cl.is_conflict() {
            return false;
        }
        if cl.needs_branch() {
            let tie = tracker
                .graph
                .clause_tie_inv
                .get(cid)
                .copied()
                .unwrap_or(usize::MAX);
            tracker
                .graph
                .open_heap
                .push(Reverse((cl.heap_priority(), tie, cid)));
        }
    }

    if let Some(ng_list) = tracker.nogoods.col_to_nogoods.get(col) {
        let nogoods = &mut tracker.nogoods.nogoods;
        let in_queue = &mut tracker.nogoods.in_unit_nogood_queue;
        let unit_queue = &mut tracker.nogoods.unit_nogood_queue;
        for &(nid, true_val) in ng_list {
            if let Some(ng) = nogoods.get_mut(nid) {
                ng.open_count = ng.open_count.saturating_sub(1);
                if val == true_val {
                    ng.true_count = ng.true_count.saturating_add(1);
                } else {
                    ng.false_count = ng.false_count.saturating_add(1);
                }
                if ng.is_conflict() {
                    return false;
                }
                if ng.true_count == 0
                    && ng.open_count == 1
                    && let Some(flag) = in_queue.get_mut(nid)
                    && !*flag
                {
                    *flag = true;
                    unit_queue.push(nid);
                }
            }
        }
    }

    true
}

pub(super) fn sync_from_trail(
    tracker: &mut super::ClauseTracker,
    trail_state: &trail::Trail,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    let entries = trail_state.entries();
    if tracker.trail.synced_entries > entries.len() {
        tracker.reset_states_from_trail(trail_state, frame.clock_mut());
        return true;
    }

    for entry in entries.get(tracker.trail.synced_entries..).unwrap_or(&[]) {
        if frame.is_expired() {
            break;
        }
        let Some(cbox) = trail_state.box_of(entry.column) else {
            continue;
        };
        let (Some(lo), Some(hi)) = (cbox.lower.finite(), cbox.upper.finite()) else {
            continue;
        };
        if lo != hi {
            continue;
        }
        let deg = tracker
            .graph
            .col_to_clauses
            .get(entry.column.slot())
            .map_or(1, Vec::len)
            .max(1);
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(deg).unwrap_or(1),
        );
        if !assign_col(tracker, entry.column.slot(), lo) {
            tracker.trail.synced_entries = entries.len();
            return false;
        }
    }
    tracker.trail.synced_entries = entries.len();

    true
}
