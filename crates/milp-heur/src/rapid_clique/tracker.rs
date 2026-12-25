//! Incremental clause, hub-cover, nogood, and assignment-trail state backing
//! [`super::run_rapid_clique_in_suite`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::{clock, invariant};
use milp_model::kernel::{model, trail};

use super::clauses;

mod propagate;

/// Heap pops charged at once by [`ClauseTracker::next_open_clause`] between frame expiry checks.
pub(super) const POP_CHARGE_CHUNK: u64 = 256;

/// Clause-literal operations charged at once by [`ClauseTracker::assign_and_propagate`]
/// between frame expiry checks.
pub(super) const CASCADE_CHARGE_CHUNK: usize = 2_048;

#[derive(Clone, Copy, Debug)]
pub(super) struct UndoEntry {
    pub(super) clause_idx: usize,
    pub(super) prev_true: usize,
    pub(super) prev_open: usize,
}

pub(super) struct ClauseGraph {
    pub(super) clauses: clauses::ClauseSet,
    pub(super) order: clauses::ClauseOrder,
    pub(super) incidence: clauses::Incidence,
    pub(super) col_total_deg: Vec<usize>,
    pub(super) col_couple_deg: Vec<usize>,
    pub(super) col_span_score: Vec<usize>,
    pub(super) open_queue: clauses::OpenQueue,
    pub(super) covered_heap: BinaryHeap<Reverse<clauses::QueueKey>>,
}

pub(super) struct HubCoverState {
    pub(super) col_guard_hub: Vec<Option<(i64, usize, i64)>>,
    pub(super) hub_enable_val: Vec<Option<i64>>,
    pub(super) hub_cover_clauses: Vec<Vec<usize>>,
    pub(super) hub_cover_count: Vec<usize>,
    pub(super) hub_undo_log: Vec<usize>,
}

pub(super) struct NogoodStore {
    pub(super) nogoods: clauses::ClauseSet,
    pub(super) col_to_nogoods: Vec<Vec<(usize, i64)>>,
    pub(super) unit_nogood_queue: Vec<usize>,
    pub(super) in_unit_nogood_queue: Vec<bool>,
    pub(super) nogood_seen: Vec<u64>,
    pub(super) nogood_stamp: u64,
}

pub(super) struct AssignmentTrail {
    pub(super) lit_state: Vec<Option<i64>>,
    pub(super) lit_undo: Vec<usize>,
    pub(super) undo_log: Vec<UndoEntry>,
    pub(super) synced_entries: usize,
    pub(super) prop_queue: Vec<(usize, i64)>,
    pub(super) touched_cids: Vec<usize>,
}

pub(super) struct ClauseTracker {
    pub(super) graph: ClauseGraph,
    pub(super) hubs: HubCoverState,
    pub(super) nogoods: NogoodStore,
    pub(super) trail: AssignmentTrail,
}

impl ClauseTracker {
    pub(super) fn undo_mark(&self) -> (usize, usize, usize) {
        (
            self.trail.undo_log.len(),
            self.trail.lit_undo.len(),
            self.hubs.hub_undo_log.len(),
        )
    }

    pub(super) fn rollback_to_undo(&mut self, mark: (usize, usize, usize), trail_len: usize) {
        let (clause_mark, lit_mark, hub_mark) = mark;
        let had_hub_rollback = self.hubs.hub_undo_log.len() > hub_mark;
        while self.hubs.hub_undo_log.len() > hub_mark {
            if let Some(cid) = self.hubs.hub_undo_log.pop()
                && let Some(cnt) = self.hubs.hub_cover_count.get_mut(cid)
            {
                *cnt = cnt.saturating_sub(1);
            }
        }
        if had_hub_rollback {
            for Reverse(key) in self.graph.covered_heap.drain() {
                self.graph.open_queue.push(key);
            }
        }
        while self.trail.undo_log.len() > clause_mark {
            if let Some(entry) = self.trail.undo_log.pop()
                && let Some(cl) = self.graph.clauses.clauses.get_mut(entry.clause_idx)
            {
                cl.true_count = entry.prev_true;
                cl.open_count = entry.prev_open;
                if cl.needs_branch()
                    && let Some(key) = self.graph.order.key(entry.clause_idx, cl)
                {
                    self.graph.open_queue.push(key);
                }
            }
        }
        while self.trail.lit_undo.len() > lit_mark {
            if let Some(col) = self.trail.lit_undo.pop()
                && let Some(slot) = self.trail.lit_state.get_mut(col)
            {
                let prev = slot.take();
                if let Some(prev_val) = prev
                    && let Some(ng_list) = self.nogoods.col_to_nogoods.get(col)
                {
                    let nogoods = &mut self.nogoods.nogoods.clauses;
                    let in_queue = &mut self.nogoods.in_unit_nogood_queue;
                    let unit_queue = &mut self.nogoods.unit_nogood_queue;
                    for &(nid, true_val) in ng_list {
                        if let Some(ng) = nogoods.get_mut(nid) {
                            ng.open_count = ng.open_count.saturating_add(1);
                            if prev_val == true_val {
                                ng.true_count = ng.true_count.saturating_sub(1);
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
            }
        }
        self.trail.synced_entries = trail_len;
    }

    pub(super) fn reset_states_from_trail(
        &mut self,
        trail_state: &trail::Trail,
        clock: &mut clock::DetClock,
    ) {
        let work_ops = self
            .graph
            .clauses
            .len()
            .saturating_mul(2)
            .saturating_add(self.nogoods.nogoods.len())
            .saturating_add(trail_state.boxes().len());
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(work_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
        self.trail.lit_state.fill(None);
        self.trail.lit_undo.clear();
        self.graph.clauses.reopen_all();
        self.nogoods.unit_nogood_queue.clear();
        self.nogoods.in_unit_nogood_queue.fill(false);
        self.nogoods.nogoods.reopen_all();
        for (nid, ng) in self.nogoods.nogoods.clauses.iter().enumerate() {
            if ng.open_count == 1
                && let Some(flag) = self.nogoods.in_unit_nogood_queue.get_mut(nid)
                && !*flag
            {
                *flag = true;
                self.nogoods.unit_nogood_queue.push(nid);
            }
        }
        self.graph.open_queue.rewind();
        self.graph.covered_heap.clear();
        self.trail.undo_log.clear();
        self.hubs.hub_cover_count.fill(0);
        self.hubs.hub_undo_log.clear();
        self.trail.synced_entries = 0;

        for (col, spec) in trail_state.boxes().iter().enumerate() {
            if let (Some(lo), Some(hi)) = (spec.lower.finite(), spec.upper.finite())
                && lo == hi
            {
                self.assign_col(col, lo);
            }
        }
        self.trail.synced_entries = trail_state.entries().len();
    }

    /// Assigns `col = val` and every literal it forces; `Complete(false)` is a conflict.
    ///
    /// An expired frame leaves the cascade half done and says nothing about the assignment: the
    /// caller must roll back without counting or learning a conflict.
    pub(super) fn assign_and_propagate(
        &mut self,
        km: &model::Model,
        col: usize,
        val: i64,
        cur_trail: &mut trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<clock::Budgeted<bool>, invariant::Error> {
        propagate::assign_and_propagate(self, km, col, val, cur_trail, frame)
    }

    pub(super) fn assign_col(&mut self, col: usize, val: i64) -> bool {
        propagate::assign_col(self, col, val)
    }

    /// Applies the trail entries past the last synced one; `Complete(false)` is a conflict.
    ///
    /// An expired frame stops before the next entry, where a later call resumes.
    pub(super) fn sync_from_trail(
        &mut self,
        trail_state: &trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> clock::Budgeted<bool> {
        propagate::sync_from_trail(self, trail_state, frame)
    }

    /// Pops stale heap entries until an open clause that needs a branch surfaces;
    /// `Complete(None)` means that no clause needs one.
    ///
    /// Every pop is one Polish operation. Pops are recorded in chunks of
    /// [`POP_CHARGE_CHUNK`] before each expiry check, so a drain through a long
    /// run of stale entries stops at the frame deadline instead of charging the
    /// whole drain after the fact.
    pub(super) fn next_open_clause(
        &mut self,
        frame: &mut clock::ClockFrame<'_>,
    ) -> clock::Budgeted<Option<usize>> {
        let mut chosen = None;
        let mut expired = false;
        let mut pops = 0_u64;
        loop {
            if pops >= POP_CHARGE_CHUNK {
                frame.record(clock::CounterFamily::Polish, pops);
                pops = 0;
            }
            if frame.is_expired() {
                expired = true;
                break;
            }
            let Some(key) = self.graph.open_queue.pop() else {
                break;
            };
            pops = pops.saturating_add(1);
            let Some((expected_prio, cid)) = key.parts() else {
                continue;
            };
            let Some(cl) = self.graph.clauses.get(cid) else {
                continue;
            };
            if cl.open_count == 0 || cl.priority() != expected_prio {
                continue;
            }
            if !cl.needs_branch() {
                continue;
            }
            if !expected_prio.is_forced()
                && cl.min_true > 0
                && self.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) > 0
            {
                self.graph.covered_heap.push(Reverse(key));
                continue;
            }
            chosen = Some(cid);
            break;
        }
        if chosen.is_none() && !expired {
            loop {
                if pops >= POP_CHARGE_CHUNK {
                    frame.record(clock::CounterFamily::Polish, pops);
                    pops = 0;
                }
                if frame.is_expired() {
                    expired = true;
                    break;
                }
                let Some(Reverse(key)) = self.graph.covered_heap.pop() else {
                    break;
                };
                pops = pops.saturating_add(1);
                let Some((expected_prio, cid)) = key.parts() else {
                    continue;
                };
                let Some(cl) = self.graph.clauses.get(cid) else {
                    continue;
                };
                if cl.open_count == 0 || cl.priority() != expected_prio || !cl.needs_branch() {
                    continue;
                }
                chosen = Some(cid);
                break;
            }
        }
        if pops > 0 {
            frame.record(clock::CounterFamily::Polish, pops);
        }

        if expired {
            clock::Budgeted::Incomplete { partial: None }
        } else {
            clock::Budgeted::Complete(chosen)
        }
    }
}
