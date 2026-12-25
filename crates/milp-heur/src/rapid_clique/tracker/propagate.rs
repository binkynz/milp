//! Assignment propagation and trail synchronization helpers for [`super::ClauseTracker`].

use std::cmp::Reverse;

use milp_core::{clock, domain, invariant, util};
use milp_model::kernel::{model, trail};

use crate::rapid_clique::clauses;
use crate::verify;

pub(super) fn assign_and_propagate(
    tracker: &mut super::ClauseTracker,
    km: &model::Model,
    col: usize,
    val: i64,
    cur_trail: &mut trail::Trail,
    frame: &mut clock::ClockFrame<'_>,
) -> Result<clock::Budgeted<bool>, invariant::Error> {
    let mut queue = std::mem::take(&mut tracker.trail.prop_queue);
    let mut touched_cids = std::mem::take(&mut tracker.trail.touched_cids);
    queue.clear();
    queue.push((col, val));
    touched_cids.clear();

    let res: Result<clock::Budgeted<bool>, invariant::Error> = 'prop: {
        let mut ops = 0_usize;

        while let Some((c, v)) = queue.pop() {
            // Charge the cascade as it grows so a long chain of forced literals observes
            // the frame deadline instead of paying for the whole chain after the fact.
            if ops >= super::CASCADE_CHARGE_CHUNK {
                frame.record(clock::CounterFamily::Polish, util::sat_u64(ops.div_ceil(8)));
                ops = 0;
            }
            if frame.is_expired() {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                break 'prop Ok(clock::Budgeted::Incomplete { partial: None });
            }
            if let Some(prev) = tracker.trail.lit_state.get(c).copied().flatten() {
                if prev == v {
                    continue;
                }
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                break 'prop Ok(clock::Budgeted::Complete(false));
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
                break 'prop pushed.map(clock::Budgeted::Complete);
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

            let incidents = tracker.graph.incidence.of(c);
            ops = ops.saturating_add(incidents.len().max(1));
            for &(cid, true_val) in incidents {
                let Some(cl) = tracker.graph.clauses.clauses.get_mut(cid) else {
                    continue;
                };
                tracker.trail.undo_log.push(super::UndoEntry {
                    clause_idx: cid,
                    prev_true: cl.true_count,
                    prev_open: cl.open_count,
                });
                cl.open_count = cl.open_count.saturating_sub(1);
                if v == true_val {
                    cl.true_count = cl.true_count.saturating_add(1);
                }
                if cl.is_conflict() {
                    frame.record(
                        clock::CounterFamily::Polish,
                        u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                    );
                    break 'prop Ok(clock::Budgeted::Complete(false));
                }
                if cl.open_count > 0 && cl.true_count == cl.max_true {
                    ops = ops.saturating_add(cl.len());
                    for &other_lit in clauses::lits_in(&tracker.graph.clauses.lits, cl) {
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
                    ops = ops.saturating_add(cl.len());
                    for &other_lit in clauses::lits_in(&tracker.graph.clauses.lits, cl) {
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
                    if let Some(ng) = tracker.nogoods.nogoods.clauses.get_mut(nid) {
                        ng.open_count = ng.open_count.saturating_sub(1);
                        if v == true_val {
                            ng.true_count = ng.true_count.saturating_add(1);
                        }
                        if ng.is_conflict() {
                            frame.record(
                                clock::CounterFamily::Polish,
                                u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                            );
                            break 'prop Ok(clock::Budgeted::Complete(false));
                        }
                        if ng.true_count == 0 && ng.open_count == 1 {
                            for &other_lit in clauses::lits_in(&tracker.nogoods.nogoods.lits, ng) {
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
                && let Some(key) = tracker.graph.order.key(cid, cl)
            {
                if cl.min_true > 0
                    && tracker.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) > 0
                {
                    tracker.graph.covered_heap.push(Reverse(key));
                } else {
                    tracker.graph.open_queue.push(key);
                }
            }
        }

        tracker.trail.synced_entries = cur_trail.entries().len();
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        Ok(clock::Budgeted::Complete(true))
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

    let incidents = tracker.graph.incidence.of(col);
    for &(cid, true_val) in incidents {
        let Some(cl) = tracker.graph.clauses.clauses.get_mut(cid) else {
            continue;
        };
        tracker.trail.undo_log.push(super::UndoEntry {
            clause_idx: cid,
            prev_true: cl.true_count,
            prev_open: cl.open_count,
        });
        cl.open_count = cl.open_count.saturating_sub(1);
        if val == true_val {
            cl.true_count = cl.true_count.saturating_add(1);
        }
        if cl.is_conflict() {
            return false;
        }
        if cl.needs_branch()
            && let Some(key) = tracker.graph.order.key(cid, cl)
        {
            tracker.graph.open_queue.push(key);
        }
    }

    if let Some(ng_list) = tracker.nogoods.col_to_nogoods.get(col) {
        let nogoods = &mut tracker.nogoods.nogoods.clauses;
        let in_queue = &mut tracker.nogoods.in_unit_nogood_queue;
        let unit_queue = &mut tracker.nogoods.unit_nogood_queue;
        for &(nid, true_val) in ng_list {
            if let Some(ng) = nogoods.get_mut(nid) {
                ng.open_count = ng.open_count.saturating_sub(1);
                if val == true_val {
                    ng.true_count = ng.true_count.saturating_add(1);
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
) -> clock::Budgeted<bool> {
    let entries = trail_state.entries();
    if tracker.trail.synced_entries > entries.len() {
        tracker.reset_states_from_trail(trail_state, frame.clock_mut());
        return clock::Budgeted::Complete(true);
    }

    let start = tracker.trail.synced_entries;
    for (pos, entry) in entries.iter().enumerate().skip(start) {
        if frame.is_expired() {
            tracker.trail.synced_entries = pos;
            return clock::Budgeted::Incomplete { partial: None };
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
        let deg = tracker.graph.incidence.degree(entry.column.slot()).max(1);
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(deg).unwrap_or(1),
        );
        if !assign_col(tracker, entry.column.slot(), lo) {
            tracker.trail.synced_entries = entries.len();
            return clock::Budgeted::Complete(false);
        }
    }
    tracker.trail.synced_entries = entries.len();

    clock::Budgeted::Complete(true)
}
