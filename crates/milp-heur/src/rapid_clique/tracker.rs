//! Incremental clause, hub-cover, nogood, and assignment-trail state backing
//! [`super::run_rapid_clique_in_suite`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::{clock, invariant};
use milp_model::kernel::{model, trail};

mod propagate;

/// Heap pops charged at once by [`ClauseTracker::next_open_clause`] between frame expiry checks.
pub(super) const POP_CHARGE_CHUNK: u64 = 256;

/// Clause-literal operations charged at once by [`ClauseTracker::assign_and_propagate`]
/// between frame expiry checks.
pub(super) const CASCADE_CHARGE_CHUNK: usize = 2_048;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClauseLit {
    pub(super) col: usize,
    pub(super) true_val: i64,
}

#[derive(Clone, Debug)]
pub(super) struct Clause {
    pub(super) min_true: usize,
    pub(super) max_true: usize,
    pub(super) lits: Vec<ClauseLit>,
    pub(super) true_count: usize,
    pub(super) false_count: usize,
    pub(super) open_count: usize,
}

impl Clause {
    pub(super) const fn is_conflict(&self) -> bool {
        self.true_count > self.max_true
            || self.true_count.saturating_add(self.open_count) < self.min_true
    }

    pub(super) const fn needs_branch(&self) -> bool {
        self.open_count > 0
            && (self.true_count < self.min_true
                || self.true_count.saturating_add(self.open_count) > self.max_true)
    }

    pub(super) const fn heap_priority(&self) -> (u8, usize, usize, usize) {
        if self.true_count >= self.max_true
            || self.true_count.saturating_add(self.open_count) <= self.min_true
        {
            (0, 0, 0, self.open_count)
        } else if self.true_count < self.min_true {
            let need = self.min_true.saturating_sub(self.true_count);
            let is_loose = if self.max_true > self.min_true { 1 } else { 0 };
            (
                1,
                self.open_count.saturating_sub(need),
                is_loose,
                self.open_count,
            )
        } else {
            let headroom = self.max_true.saturating_sub(self.true_count);
            (
                2,
                self.open_count.saturating_sub(headroom),
                0,
                self.open_count,
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct UndoEntry {
    pub(super) clause_idx: usize,
    pub(super) prev_true: usize,
    pub(super) prev_false: usize,
    pub(super) prev_open: usize,
}

pub(super) type HeapKey = ((u8, usize, usize, usize), usize, usize);

pub(super) struct ClauseGraph {
    pub(super) clauses: Vec<Clause>,
    pub(super) clause_tie_inv: Vec<usize>,
    pub(super) col_to_clauses: Vec<Vec<(usize, i64)>>,
    pub(super) col_total_deg: Vec<usize>,
    pub(super) col_couple_deg: Vec<usize>,
    pub(super) col_span_score: Vec<usize>,
    pub(super) open_heap: BinaryHeap<Reverse<HeapKey>>,
    pub(super) covered_heap: BinaryHeap<Reverse<HeapKey>>,
}

pub(super) struct HubCoverState {
    pub(super) col_guard_hub: Vec<Option<(i64, usize, i64)>>,
    pub(super) hub_enable_val: Vec<Option<i64>>,
    pub(super) hub_cover_clauses: Vec<Vec<usize>>,
    pub(super) hub_cover_count: Vec<usize>,
    pub(super) hub_undo_log: Vec<usize>,
}

pub(super) struct NogoodStore {
    pub(super) nogoods: Vec<Clause>,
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
            for item in self.graph.covered_heap.drain() {
                self.graph.open_heap.push(item);
            }
        }
        while self.trail.undo_log.len() > clause_mark {
            if let Some(entry) = self.trail.undo_log.pop()
                && let Some(cl) = self.graph.clauses.get_mut(entry.clause_idx)
            {
                cl.true_count = entry.prev_true;
                cl.false_count = entry.prev_false;
                cl.open_count = entry.prev_open;
                if cl.needs_branch() {
                    let tie = self
                        .graph
                        .clause_tie_inv
                        .get(entry.clause_idx)
                        .copied()
                        .unwrap_or(usize::MAX);
                    self.graph
                        .open_heap
                        .push(Reverse((cl.heap_priority(), tie, entry.clause_idx)));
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
                    let nogoods = &mut self.nogoods.nogoods;
                    let in_queue = &mut self.nogoods.in_unit_nogood_queue;
                    let unit_queue = &mut self.nogoods.unit_nogood_queue;
                    for &(nid, true_val) in ng_list {
                        if let Some(ng) = nogoods.get_mut(nid) {
                            ng.open_count = ng.open_count.saturating_add(1);
                            if prev_val == true_val {
                                ng.true_count = ng.true_count.saturating_sub(1);
                            } else {
                                ng.false_count = ng.false_count.saturating_sub(1);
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
        for cl in &mut self.graph.clauses {
            cl.true_count = 0;
            cl.false_count = 0;
            cl.open_count = cl.lits.len();
        }
        self.nogoods.unit_nogood_queue.clear();
        self.nogoods.in_unit_nogood_queue.fill(false);
        for (nid, ng) in self.nogoods.nogoods.iter_mut().enumerate() {
            ng.true_count = 0;
            ng.false_count = 0;
            ng.open_count = ng.lits.len();
            if ng.open_count == 1
                && let Some(flag) = self.nogoods.in_unit_nogood_queue.get_mut(nid)
                && !*flag
            {
                *flag = true;
                self.nogoods.unit_nogood_queue.push(nid);
            }
        }
        self.graph.open_heap.clear();
        self.graph.covered_heap.clear();
        for (cid, cl) in self.graph.clauses.iter().enumerate() {
            if cl.needs_branch() {
                let tie = self
                    .graph
                    .clause_tie_inv
                    .get(cid)
                    .copied()
                    .unwrap_or(usize::MAX);
                self.graph
                    .open_heap
                    .push(Reverse((cl.heap_priority(), tie, cid)));
            }
        }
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

    pub(super) fn assign_and_propagate(
        &mut self,
        km: &model::Model,
        col: usize,
        val: i64,
        cur_trail: &mut trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Result<bool, invariant::Error> {
        propagate::assign_and_propagate(self, km, col, val, cur_trail, frame)
    }

    pub(super) fn assign_col(&mut self, col: usize, val: i64) -> bool {
        propagate::assign_col(self, col, val)
    }

    pub(super) fn sync_from_trail(
        &mut self,
        trail_state: &trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        propagate::sync_from_trail(self, trail_state, frame)
    }

    /// Pops stale heap entries until an open clause that needs a branch surfaces.
    ///
    /// Every pop is one Polish operation. Pops are recorded in chunks of
    /// [`POP_CHARGE_CHUNK`] before each expiry check, so a drain through a long
    /// run of stale entries stops at the frame deadline instead of charging the
    /// whole drain after the fact.
    pub(super) fn next_open_clause(&mut self, frame: &mut clock::ClockFrame<'_>) -> Option<usize> {
        let mut chosen = None;
        let mut pops = 0_u64;
        loop {
            if pops >= POP_CHARGE_CHUNK {
                frame.record(clock::CounterFamily::Polish, pops);
                pops = 0;
            }
            if frame.is_expired() {
                break;
            }
            let Some(Reverse((expected_prio, tie, cid))) = self.graph.open_heap.pop() else {
                break;
            };
            pops = pops.saturating_add(1);
            let Some(cl) = self.graph.clauses.get(cid) else {
                continue;
            };
            if cl.open_count == 0 || cl.heap_priority() != expected_prio {
                continue;
            }
            if !cl.needs_branch() {
                continue;
            }
            if expected_prio.0 > 0
                && cl.min_true > 0
                && self.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) > 0
            {
                self.graph
                    .covered_heap
                    .push(Reverse((expected_prio, tie, cid)));
                continue;
            }
            chosen = Some(cid);
            break;
        }
        if chosen.is_none() {
            loop {
                if pops >= POP_CHARGE_CHUNK {
                    frame.record(clock::CounterFamily::Polish, pops);
                    pops = 0;
                }
                if frame.is_expired() {
                    break;
                }
                let Some(Reverse((expected_prio, _, cid))) = self.graph.covered_heap.pop() else {
                    break;
                };
                pops = pops.saturating_add(1);
                let Some(cl) = self.graph.clauses.get(cid) else {
                    continue;
                };
                if cl.open_count == 0 || cl.heap_priority() != expected_prio || !cl.needs_branch() {
                    continue;
                }
                chosen = Some(cid);
                break;
            }
        }
        if pops > 0 {
            frame.record(clock::CounterFamily::Polish, pops);
        }

        chosen
    }
}
