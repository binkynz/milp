//! Incremental clause, hub-cover, nogood, and assignment-trail state backing
//! [`super::run_rapid_clique_in_suite`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::{clock, domain, invariant};
use milp_model::kernel::{model, trail};

use crate::verify;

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
                    let len = ng_list.len();
                    for idx in 0..len {
                        let Some(&(nid, true_val)) = self
                            .nogoods
                            .col_to_nogoods
                            .get(col)
                            .and_then(|l| l.get(idx))
                        else {
                            continue;
                        };
                        let become_unit = if let Some(ng) = self.nogoods.nogoods.get_mut(nid) {
                            ng.open_count = ng.open_count.saturating_add(1);
                            if prev_val == true_val {
                                ng.true_count = ng.true_count.saturating_sub(1);
                            } else {
                                ng.false_count = ng.false_count.saturating_sub(1);
                            }
                            ng.true_count == 0 && ng.open_count == 1
                        } else {
                            false
                        };
                        if become_unit {
                            self.push_unit_nogood_if_due(nid);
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
        let mut queue: Vec<(usize, i64)> = vec![(col, val)];
        let mut touched_cids: Vec<usize> = Vec::new();
        let mut ops = 0_usize;

        while let Some((c, v)) = queue.pop() {
            // Charge the cascade as it grows so a long chain of forced literals observes
            // the frame deadline instead of paying for the whole chain after the fact.
            if ops >= CASCADE_CHARGE_CHUNK {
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
                return Ok(false);
            }
            if let Some(prev) = self.trail.lit_state.get(c).copied().flatten() {
                if prev == v {
                    continue;
                }
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                return Ok(false);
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
                return pushed;
            }
            if let Some(slot) = self.trail.lit_state.get_mut(c) {
                *slot = Some(v);
                self.trail.lit_undo.push(c);
            }
            if self.hubs.hub_enable_val.get(c).copied().flatten() == Some(v)
                && let Some(cover_cids) = self.hubs.hub_cover_clauses.get(c)
            {
                ops = ops.saturating_add(cover_cids.len());
                for &cid2 in cover_cids {
                    if let Some(cnt) = self.hubs.hub_cover_count.get_mut(cid2) {
                        *cnt = cnt.saturating_add(1);
                        self.hubs.hub_undo_log.push(cid2);
                    }
                }
            }

            let incidents = self
                .graph
                .col_to_clauses
                .get(c)
                .map_or(&[][..], Vec::as_slice);
            ops = ops.saturating_add(incidents.len().max(1));
            for &(cid, true_val) in incidents {
                let Some(cl) = self.graph.clauses.get_mut(cid) else {
                    continue;
                };
                self.trail.undo_log.push(UndoEntry {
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
                    return Ok(false);
                }
                if cl.open_count > 0 && cl.true_count == cl.max_true {
                    ops = ops.saturating_add(cl.lits.len());
                    for &other_lit in &cl.lits {
                        if self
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
                        if self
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

            if let Some(ng_list) = self.nogoods.col_to_nogoods.get(c) {
                ops = ops.saturating_add(ng_list.len());
                for &(nid, true_val) in ng_list {
                    if let Some(ng) = self.nogoods.nogoods.get_mut(nid) {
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
                            return Ok(false);
                        }
                        if ng.true_count == 0 && ng.open_count == 1 {
                            for &other_lit in &ng.lits {
                                if self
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
        for cid in touched_cids {
            if let Some(cl) = self.graph.clauses.get(cid)
                && cl.needs_branch()
            {
                let tie = self
                    .graph
                    .clause_tie_inv
                    .get(cid)
                    .copied()
                    .unwrap_or(usize::MAX);
                let item = Reverse((cl.heap_priority(), tie, cid));
                if cl.min_true > 0 && self.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) > 0 {
                    self.graph.covered_heap.push(item);
                } else {
                    self.graph.open_heap.push(item);
                }
            }
        }

        self.trail.synced_entries = cur_trail.entries().len();
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        Ok(true)
    }

    pub(super) fn assign_col(&mut self, col: usize, val: i64) -> bool {
        if let Some(prev) = self.trail.lit_state.get(col).copied().flatten() {
            return prev == val;
        }
        if let Some(slot) = self.trail.lit_state.get_mut(col) {
            *slot = Some(val);
            self.trail.lit_undo.push(col);
        }
        if self.hubs.hub_enable_val.get(col).copied().flatten() == Some(val)
            && let Some(cover_cids) = self.hubs.hub_cover_clauses.get(col)
        {
            for &cid2 in cover_cids {
                if let Some(cnt) = self.hubs.hub_cover_count.get_mut(cid2) {
                    *cnt = cnt.saturating_add(1);
                    self.hubs.hub_undo_log.push(cid2);
                }
            }
        }

        let incidents = self
            .graph
            .col_to_clauses
            .get(col)
            .map_or(&[][..], Vec::as_slice);
        for &(cid, true_val) in incidents {
            let Some(cl) = self.graph.clauses.get_mut(cid) else {
                continue;
            };
            self.trail.undo_log.push(UndoEntry {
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

        if let Some(ng_len) = self.nogoods.col_to_nogoods.get(col).map(Vec::len) {
            for idx in 0..ng_len {
                let Some(&(nid, true_val)) = self
                    .nogoods
                    .col_to_nogoods
                    .get(col)
                    .and_then(|l| l.get(idx))
                else {
                    continue;
                };
                let (conflict, become_unit) = if let Some(ng) = self.nogoods.nogoods.get_mut(nid) {
                    ng.open_count = ng.open_count.saturating_sub(1);
                    if val == true_val {
                        ng.true_count = ng.true_count.saturating_add(1);
                    } else {
                        ng.false_count = ng.false_count.saturating_add(1);
                    }
                    (ng.is_conflict(), ng.true_count == 0 && ng.open_count == 1)
                } else {
                    (false, false)
                };
                if conflict {
                    return false;
                }
                if become_unit {
                    self.push_unit_nogood_if_due(nid);
                }
            }
        }

        true
    }

    pub(super) fn sync_from_trail(
        &mut self,
        trail_state: &trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let entries = trail_state.entries();
        if self.trail.synced_entries > entries.len() {
            self.reset_states_from_trail(trail_state, frame.clock_mut());
            return true;
        }

        for entry in entries.get(self.trail.synced_entries..).unwrap_or(&[]) {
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
            let deg = self
                .graph
                .col_to_clauses
                .get(entry.column.slot())
                .map_or(1, Vec::len)
                .max(1);
            frame.record(
                clock::CounterFamily::Polish,
                u64::try_from(deg).unwrap_or(1),
            );
            if !self.assign_col(entry.column.slot(), lo) {
                self.trail.synced_entries = entries.len();
                return false;
            }
        }
        self.trail.synced_entries = entries.len();

        true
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
