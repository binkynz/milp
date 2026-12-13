//! Sparse `O(deg)` rapid clique, partitioning, and covering DFS heuristic.
//!
//! Operates directly over binary covering/packing/partitioning rows, structural
//! cliques, and cardinalities of any length without dimension or row-count
//! cutoffs, using an incremental `ClauseTracker` with `BinaryHeap` minimum-open
//! selection, undo trails, and a `TrailSyncCursor` strictly metered by
//! [`clock::DetClock`]. Follow Marchand, Martin, Weismantel, and Wolsey (2002),
//! *Cutting Planes in Integer and Mixed Integer Programming*, Discrete Applied
//! Mathematics 123:397-446, for clique/cover structure reduction.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::Arc;

use milp_core::{clock, domain, problem};

use crate::heur::{interval_sweep, row_eval, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

pub(crate) struct RapidCliqueSuiteOpts<'a> {
    pub(crate) cfg: RapidCliqueConfig,
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Tuning parameters controlling [`run_rapid_clique`] DFS depth and restart count.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RapidCliqueConfig {
    /// Maximum DFS branch backtracks before returning best effort.
    #[deprecated(note = "governed by DetClock budget in run_rapid_clique")]
    pub max_backtracks: usize,
    /// Maximum objective-polarity restart passes attempted within budget.
    #[deprecated(note = "governed by DetClock budget in run_rapid_clique")]
    pub max_restarts: usize,
}

impl Default for RapidCliqueConfig {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            max_backtracks: usize::MAX,
            max_restarts: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClauseLit {
    col: usize,
    true_val: i64,
}

#[derive(Clone, Debug)]
struct Clause {
    min_true: usize,
    max_true: usize,
    lits: Vec<ClauseLit>,
    true_count: usize,
    false_count: usize,
    open_count: usize,
}

impl Clause {
    const fn is_conflict(&self) -> bool {
        self.true_count > self.max_true
            || self.true_count.saturating_add(self.open_count) < self.min_true
    }

    const fn needs_branch(&self) -> bool {
        self.open_count > 0
            && (self.true_count < self.min_true
                || self.true_count.saturating_add(self.open_count) > self.max_true)
    }

    const fn heap_priority(&self) -> (u8, usize, usize, usize) {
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
struct UndoEntry {
    clause_idx: usize,
    prev_true: usize,
    prev_false: usize,
    prev_open: usize,
}

type HeapKey = ((u8, usize, usize, usize), usize, usize);

struct ClauseTracker {
    clauses: Vec<Clause>,
    clause_tie_inv: Vec<usize>,
    col_to_clauses: Vec<Vec<(usize, i64)>>,
    col_total_deg: Vec<usize>,
    col_couple_deg: Vec<usize>,
    col_span_score: Vec<usize>,
    col_guard_hub: Vec<Option<(i64, usize, i64)>>,
    hub_enable_val: Vec<Option<i64>>,
    hub_cover_clauses: Vec<Vec<usize>>,
    hub_cover_count: Vec<usize>,
    hub_undo_log: Vec<usize>,
    nogoods: Vec<Clause>,
    col_to_nogoods: Vec<Vec<(usize, i64)>>,
    unit_nogood_queue: Vec<usize>,
    in_unit_nogood_queue: Vec<bool>,
    nogood_seen: Vec<u64>,
    nogood_stamp: u64,
    open_heap: BinaryHeap<Reverse<HeapKey>>,
    covered_heap: BinaryHeap<Reverse<HeapKey>>,
    lit_state: Vec<Option<i64>>,
    lit_undo: Vec<usize>,
    undo_log: Vec<UndoEntry>,
    synced_entries: usize,
}

impl ClauseTracker {
    fn build(
        km: &model::Model,
        st: &structure::Structure,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let cols = km.columns();
        let mut clauses = Vec::new();
        let mut col_to_clauses = vec![Vec::new(); ncols];

        for (r, row) in km.linear_rows().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let terms = km.linear_terms(r);
            if terms.len() < 2 {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(terms.len().div_ceil(8)).unwrap_or(1),
            );
            if let Some(cl) = extract_unit_binary_clause(cols, terms, row.range)
                && cl.max_true > 1
            {
                let cid = clauses.len();
                for &lit in &cl.lits {
                    if let Some(list) = col_to_clauses.get_mut(lit.col) {
                        list.push((cid, lit.true_val));
                    }
                }
                clauses.push(cl);
            }
        }

        for clq in st.cliques.records() {
            if frame.is_expired() {
                return None;
            }
            if clq.members.len() < 2 {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(clq.members.len().div_ceil(8)).unwrap_or(1),
            );
            let lits: Vec<ClauseLit> = clq
                .members
                .iter()
                .filter_map(|m| {
                    let col = m.column.slot();
                    if col < ncols {
                        Some(ClauseLit {
                            col,
                            true_val: match m.polarity {
                                structure::BinaryPolarity::One => 1,
                                structure::BinaryPolarity::Zero => 0,
                            },
                        })
                    } else {
                        None
                    }
                })
                .collect();
            let open_count = lits.len();
            if open_count < 2 {
                continue;
            }
            let (min_true, max_true) = match clq.sense {
                structure::CliqueSense::AtMostOne => (0, 1),
                structure::CliqueSense::ExactlyOne => (1, 1),
            };
            let cid = clauses.len();
            for &lit in &lits {
                if let Some(list) = col_to_clauses.get_mut(lit.col) {
                    list.push((cid, lit.true_val));
                }
            }
            clauses.push(Clause {
                min_true,
                max_true,
                lits,
                true_count: 0,
                false_count: 0,
                open_count,
            });
        }

        for (slot_idx, card) in km.cardinalities().iter().enumerate() {
            if frame.is_expired() {
                return None;
            }
            let members = km.cardinality_columns(slot_idx);
            if members.len() < 2 || card.rhs < 1 {
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(members.len().div_ceil(8)).unwrap_or(1),
            );
            let lits: Vec<ClauseLit> = members
                .iter()
                .filter(|c| c.slot() < ncols)
                .map(|c| ClauseLit {
                    col: c.slot(),
                    true_val: 1,
                })
                .collect();
            let open_count = lits.len();
            if open_count < 2 {
                continue;
            }
            let rhs = usize::try_from(card.rhs).unwrap_or(usize::MAX);
            let (min_true, max_true) = match card.sense {
                problem::constraint::CardinalitySense::AtMost => (0, rhs.min(open_count)),
                problem::constraint::CardinalitySense::AtLeast => (rhs, open_count),
                problem::constraint::CardinalitySense::Equal => (rhs, rhs),
            };
            if min_true == 0 && max_true >= open_count {
                continue;
            }
            let cid = clauses.len();
            for &lit in &lits {
                if let Some(list) = col_to_clauses.get_mut(lit.col) {
                    list.push((cid, lit.true_val));
                }
            }
            clauses.push(Clause {
                min_true,
                max_true,
                lits,
                true_count: 0,
                false_count: 0,
                open_count,
            });
        }

        frame.record(
            clock::CounterFamily::Detection,
            u64::try_from(
                clauses
                    .len()
                    .saturating_mul(2)
                    .saturating_add(ncols)
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        let col_total_deg: Vec<usize> = col_to_clauses.iter().map(Vec::len).collect();
        let mut col_couple_deg = col_total_deg.clone();
        let mut direct_span = vec![0_usize; ncols];
        for cl in &clauses {
            if cl.min_true > 0 {
                let row_wt = 1_000_usize.checked_div(cl.lits.len().max(1)).unwrap_or(1);
                for &lit in &cl.lits {
                    if let Some(slot) = direct_span.get_mut(lit.col) {
                        *slot = slot.saturating_add(row_wt);
                    }
                }
            }
        }
        let mut col_span_score = direct_span.clone();
        for cl in &clauses {
            if cl.lits.len() == 2
                && let (Some(a), Some(b)) = (cl.lits.first(), cl.lits.get(1))
            {
                let da = col_total_deg.get(a.col).copied().unwrap_or(0);
                let db = col_total_deg.get(b.col).copied().unwrap_or(0);
                if let Some(slot) = col_couple_deg.get_mut(a.col) {
                    *slot = slot.saturating_add(db);
                }
                if let Some(slot) = col_couple_deg.get_mut(b.col) {
                    *slot = slot.saturating_add(da);
                }
                let sa = direct_span.get(a.col).copied().unwrap_or(0);
                let sb = direct_span.get(b.col).copied().unwrap_or(0);
                if let Some(slot) = col_span_score.get_mut(a.col) {
                    *slot = slot.saturating_add(sb);
                }
                if let Some(slot) = col_span_score.get_mut(b.col) {
                    *slot = slot.saturating_add(sa);
                }
            }
        }

        let mut col_guard_hub: Vec<Option<(i64, usize, i64)>> = vec![None; ncols];
        let mut col_guard_best_deg = vec![0_usize; ncols];
        let mut register_guard = |a_col: usize, a_trig: i64, b_col: usize, b_req: i64| {
            let deg_a = col_total_deg.get(a_col).copied().unwrap_or(0);
            let deg_b = col_total_deg.get(b_col).copied().unwrap_or(0);
            let cdeg_b = col_couple_deg.get(b_col).copied().unwrap_or(0);
            if deg_b > deg_a
                && cdeg_b > col_guard_best_deg.get(a_col).copied().unwrap_or(0)
                && let Some(best_deg) = col_guard_best_deg.get_mut(a_col)
                && let Some(slot) = col_guard_hub.get_mut(a_col)
            {
                *best_deg = cdeg_b;
                *slot = Some((a_trig, b_col, b_req));
            }
        };
        let mut clq_ops = 0_u64;
        for clq in st.cliques.records() {
            clq_ops += 1;
            if clq_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Detection, 64);
                clq_ops = 0;
                if frame.is_expired() {
                    return None;
                }
            }
            if clq.members.len() != 2 {
                continue;
            }
            let (Some(m0), Some(m1)) = (clq.members.first(), clq.members.get(1)) else {
                continue;
            };
            let (c0, c1) = (m0.column.slot(), m1.column.slot());
            if c0 >= ncols || c1 >= ncols || c0 == c1 {
                continue;
            }
            let pol_val = |pol: structure::BinaryPolarity| match pol {
                structure::BinaryPolarity::One => 1_i64,
                structure::BinaryPolarity::Zero => 0_i64,
            };
            let t0 = pol_val(m0.polarity);
            let t1 = pol_val(m1.polarity);
            register_guard(c0, t0, c1, 1 - t1);
            register_guard(c1, t1, c0, 1 - t0);
        }
        if clq_ops > 0 {
            frame.record(clock::CounterFamily::Detection, clq_ops);
        }
        let mut edge_ops = 0_u64;
        for edge in st.implications.edges() {
            edge_ops += 1;
            if edge_ops.is_multiple_of(64) {
                frame.record(clock::CounterFamily::Detection, 64);
                edge_ops = 0;
                if frame.is_expired() {
                    return None;
                }
            }
            let (c_a, c_b) = (edge.trigger.column.slot(), edge.implied.column.slot());
            if c_a >= ncols || c_b >= ncols || c_a == c_b {
                continue;
            }
            if !cols.get(c_a).is_some_and(|s| s.binary) || !cols.get(c_b).is_some_and(|s| s.binary)
            {
                continue;
            }
            let a_trig = match (edge.trigger.side, edge.trigger.value) {
                (domain::Side::Lower, 1) => 1_i64,
                (domain::Side::Upper, 0) => 0_i64,
                _ => continue,
            };
            let b_req = match (edge.implied.side, edge.implied.value) {
                (domain::Side::Lower, 1) => 1_i64,
                (domain::Side::Upper, 0) => 0_i64,
                _ => continue,
            };
            register_guard(c_a, a_trig, c_b, b_req);
        }
        if edge_ops > 0 {
            frame.record(clock::CounterFamily::Detection, edge_ops);
        }

        let mut hub_enable_val: Vec<Option<i64>> = vec![None; ncols];
        let mut hub_cover_clauses: Vec<Vec<usize>> = vec![Vec::new(); ncols];
        for (col, guard_opt) in col_guard_hub.iter().enumerate() {
            let Some((trig_val, hub_col, hub_req_val)) = *guard_opt else {
                continue;
            };
            let existing = hub_enable_val.get(hub_col).copied().flatten();
            if existing.is_some_and(|v| v != hub_req_val) {
                continue;
            }
            if existing.is_none()
                && let Some(slot) = hub_enable_val.get_mut(hub_col)
            {
                *slot = Some(hub_req_val);
            }
            if let Some(incidents) = col_to_clauses.get(col)
                && let Some(target_list) = hub_cover_clauses.get_mut(hub_col)
            {
                for &(cid, lit_tv) in incidents {
                    if lit_tv == trig_val && clauses.get(cid).is_some_and(|c| c.min_true > 0) {
                        target_list.push(cid);
                    }
                }
            }
        }
        for (u, list) in hub_cover_clauses.iter_mut().enumerate() {
            if list.is_empty() {
                if let Some(ev) = hub_enable_val.get_mut(u) {
                    *ev = None;
                }
                continue;
            }
            frame.record(
                clock::CounterFamily::Detection,
                u64::try_from(list.len().div_ceil(8).max(1)).unwrap_or(1),
            );
            list.sort_unstable();
            list.dedup();
        }

        let clause_tie_inv: Vec<usize> = clauses
            .iter()
            .map(|cl| {
                let sum_deg: usize = cl
                    .lits
                    .iter()
                    .map(|l| {
                        col_span_score
                            .get(l.col)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(col_couple_deg.get(l.col).copied().unwrap_or(0))
                    })
                    .fold(0_usize, usize::saturating_add);
                usize::MAX.saturating_sub(sum_deg)
            })
            .collect();

        let mut open_heap = BinaryHeap::with_capacity(clauses.len());
        for (cid, cl) in clauses.iter().enumerate() {
            if cl.needs_branch() {
                let tie = clause_tie_inv.get(cid).copied().unwrap_or(usize::MAX);
                open_heap.push(Reverse((cl.heap_priority(), tie, cid)));
            }
        }

        let num_clauses = clauses.len();
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_clauses.div_ceil(8).max(1)).unwrap_or(1),
        );
        Some(Self {
            clauses,
            clause_tie_inv,
            col_to_clauses,
            col_total_deg,
            col_couple_deg,
            col_span_score,
            col_guard_hub,
            hub_enable_val,
            hub_cover_clauses,
            hub_cover_count: vec![0; num_clauses],
            hub_undo_log: Vec::new(),
            nogoods: Vec::new(),
            col_to_nogoods: vec![Vec::new(); ncols],
            unit_nogood_queue: Vec::new(),
            in_unit_nogood_queue: Vec::new(),
            nogood_seen: vec![0; ncols],
            nogood_stamp: 0,
            open_heap,
            covered_heap: BinaryHeap::new(),
            lit_state: vec![None; ncols],
            lit_undo: Vec::new(),
            undo_log: Vec::new(),
            synced_entries: 0,
        })
    }

    fn push_unit_nogood_if_due(&mut self, nid: usize) {
        if self
            .nogoods
            .get(nid)
            .is_some_and(|ng| ng.true_count == 0 && ng.open_count == 1)
            && let Some(flag) = self.in_unit_nogood_queue.get_mut(nid)
            && !*flag
        {
            *flag = true;
            self.unit_nogood_queue.push(nid);
        }
    }

    fn undo_mark(&self) -> (usize, usize, usize) {
        (
            self.undo_log.len(),
            self.lit_undo.len(),
            self.hub_undo_log.len(),
        )
    }

    fn rollback_to_undo(&mut self, mark: (usize, usize, usize), trail_len: usize) {
        let (clause_mark, lit_mark, hub_mark) = mark;
        let had_hub_rollback = self.hub_undo_log.len() > hub_mark;
        while self.hub_undo_log.len() > hub_mark {
            if let Some(cid) = self.hub_undo_log.pop()
                && let Some(cnt) = self.hub_cover_count.get_mut(cid)
            {
                *cnt = cnt.saturating_sub(1);
            }
        }
        if had_hub_rollback {
            for item in self.covered_heap.drain() {
                self.open_heap.push(item);
            }
        }
        while self.undo_log.len() > clause_mark {
            if let Some(entry) = self.undo_log.pop()
                && let Some(cl) = self.clauses.get_mut(entry.clause_idx)
            {
                cl.true_count = entry.prev_true;
                cl.false_count = entry.prev_false;
                cl.open_count = entry.prev_open;
                if cl.needs_branch() {
                    let tie = self
                        .clause_tie_inv
                        .get(entry.clause_idx)
                        .copied()
                        .unwrap_or(usize::MAX);
                    self.open_heap
                        .push(Reverse((cl.heap_priority(), tie, entry.clause_idx)));
                }
            }
        }
        while self.lit_undo.len() > lit_mark {
            if let Some(col) = self.lit_undo.pop()
                && let Some(slot) = self.lit_state.get_mut(col)
            {
                let prev = slot.take();
                if let Some(prev_val) = prev
                    && let Some(ng_list) = self.col_to_nogoods.get(col)
                {
                    let len = ng_list.len();
                    for idx in 0..len {
                        let Some(&(nid, true_val)) =
                            self.col_to_nogoods.get(col).and_then(|l| l.get(idx))
                        else {
                            continue;
                        };
                        let become_unit = if let Some(ng) = self.nogoods.get_mut(nid) {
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
        self.synced_entries = trail_len;
    }

    fn reset_states_from_trail(&mut self, trail_state: &trail::Trail, clock: &mut clock::DetClock) {
        let work_ops = self
            .clauses
            .len()
            .saturating_mul(2)
            .saturating_add(self.nogoods.len())
            .saturating_add(trail_state.boxes().len());
        clock.record(
            clock::CounterFamily::Scan,
            u64::try_from(work_ops.div_ceil(8).max(1)).unwrap_or(1),
        );
        self.lit_state.fill(None);
        self.lit_undo.clear();
        for cl in &mut self.clauses {
            cl.true_count = 0;
            cl.false_count = 0;
            cl.open_count = cl.lits.len();
        }
        self.unit_nogood_queue.clear();
        self.in_unit_nogood_queue.fill(false);
        for (nid, ng) in self.nogoods.iter_mut().enumerate() {
            ng.true_count = 0;
            ng.false_count = 0;
            ng.open_count = ng.lits.len();
            if ng.open_count == 1
                && let Some(flag) = self.in_unit_nogood_queue.get_mut(nid)
                && !*flag
            {
                *flag = true;
                self.unit_nogood_queue.push(nid);
            }
        }
        self.open_heap.clear();
        self.covered_heap.clear();
        for (cid, cl) in self.clauses.iter().enumerate() {
            if cl.needs_branch() {
                let tie = self.clause_tie_inv.get(cid).copied().unwrap_or(usize::MAX);
                self.open_heap.push(Reverse((cl.heap_priority(), tie, cid)));
            }
        }
        self.undo_log.clear();
        self.hub_cover_count.fill(0);
        self.hub_undo_log.clear();
        self.synced_entries = 0;

        for (col, spec) in trail_state.boxes().iter().enumerate() {
            if let (Some(lo), Some(hi)) = (spec.lower.finite(), spec.upper.finite())
                && lo == hi
            {
                self.assign_col(col, lo);
            }
        }
        self.synced_entries = trail_state.entries().len();
    }

    fn assign_and_propagate(
        &mut self,
        km: &model::Model,
        col: usize,
        val: i64,
        cur_trail: &mut trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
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
                return false;
            }
            if let Some(prev) = self.lit_state.get(c).copied().flatten() {
                if prev == v {
                    continue;
                }
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                return false;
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
            if cur_trail.push_decision(lit) == Ok(trail::TightenOutcome::Conflict) {
                frame.record(
                    clock::CounterFamily::Polish,
                    u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
                );
                return false;
            }
            if let Some(slot) = self.lit_state.get_mut(c) {
                *slot = Some(v);
                self.lit_undo.push(c);
            }
            if self.hub_enable_val.get(c).copied().flatten() == Some(v)
                && let Some(cover_cids) = self.hub_cover_clauses.get(c)
            {
                ops = ops.saturating_add(cover_cids.len());
                for &cid2 in cover_cids {
                    if let Some(cnt) = self.hub_cover_count.get_mut(cid2) {
                        *cnt = cnt.saturating_add(1);
                        self.hub_undo_log.push(cid2);
                    }
                }
            }

            let incidents = self.col_to_clauses.get(c).map_or(&[][..], Vec::as_slice);
            ops = ops.saturating_add(incidents.len().max(1));
            for &(cid, true_val) in incidents {
                let Some(cl) = self.clauses.get_mut(cid) else {
                    continue;
                };
                self.undo_log.push(UndoEntry {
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
                    return false;
                }
                if cl.open_count > 0 && cl.true_count == cl.max_true {
                    ops = ops.saturating_add(cl.lits.len());
                    for &other_lit in &cl.lits {
                        if self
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

            if let Some(ng_list) = self.col_to_nogoods.get(c) {
                ops = ops.saturating_add(ng_list.len());
                for &(nid, true_val) in ng_list {
                    if let Some(ng) = self.nogoods.get_mut(nid) {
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
                            return false;
                        }
                        if ng.true_count == 0 && ng.open_count == 1 {
                            for &other_lit in &ng.lits {
                                if self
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
            if let Some(cl) = self.clauses.get(cid)
                && cl.needs_branch()
            {
                let tie = self.clause_tie_inv.get(cid).copied().unwrap_or(usize::MAX);
                let item = Reverse((cl.heap_priority(), tie, cid));
                if cl.min_true > 0 && self.hub_cover_count.get(cid).copied().unwrap_or(0) > 0 {
                    self.covered_heap.push(item);
                } else {
                    self.open_heap.push(item);
                }
            }
        }

        self.synced_entries = cur_trail.entries().len();
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        true
    }

    fn assign_col(&mut self, col: usize, val: i64) -> bool {
        if let Some(prev) = self.lit_state.get(col).copied().flatten() {
            return prev == val;
        }
        if let Some(slot) = self.lit_state.get_mut(col) {
            *slot = Some(val);
            self.lit_undo.push(col);
        }
        if self.hub_enable_val.get(col).copied().flatten() == Some(val)
            && let Some(cover_cids) = self.hub_cover_clauses.get(col)
        {
            for &cid2 in cover_cids {
                if let Some(cnt) = self.hub_cover_count.get_mut(cid2) {
                    *cnt = cnt.saturating_add(1);
                    self.hub_undo_log.push(cid2);
                }
            }
        }

        let incidents = self.col_to_clauses.get(col).map_or(&[][..], Vec::as_slice);
        for &(cid, true_val) in incidents {
            let Some(cl) = self.clauses.get_mut(cid) else {
                continue;
            };
            self.undo_log.push(UndoEntry {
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
                let tie = self.clause_tie_inv.get(cid).copied().unwrap_or(usize::MAX);
                self.open_heap.push(Reverse((cl.heap_priority(), tie, cid)));
            }
        }

        if let Some(ng_len) = self.col_to_nogoods.get(col).map(Vec::len) {
            for idx in 0..ng_len {
                let Some(&(nid, true_val)) = self.col_to_nogoods.get(col).and_then(|l| l.get(idx))
                else {
                    continue;
                };
                let (conflict, become_unit) = if let Some(ng) = self.nogoods.get_mut(nid) {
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

    fn add_nogood(&mut self, forbidden: &[(usize, i64)], frame: &mut clock::ClockFrame<'_>) {
        if forbidden.is_empty() {
            return;
        }
        let mut lits = Vec::with_capacity(forbidden.len());
        let mut true_count = 0_usize;
        let mut false_count = 0_usize;
        let mut open_count = 0_usize;
        self.nogood_stamp = self.nogood_stamp.wrapping_add(1);
        if self.nogood_stamp == 0 {
            self.nogood_seen.fill(0);
            self.nogood_stamp = 1;
        }
        let stamp = self.nogood_stamp;

        for &(col, bad_val) in forbidden {
            if col >= self.lit_state.len() || (bad_val != 0 && bad_val != 1) {
                return;
            }
            match self.nogood_seen.get_mut(col) {
                Some(seen) if *seen == stamp => continue,
                Some(seen) => *seen = stamp,
                None => {
                    if lits.iter().any(|l: &ClauseLit| l.col == col) {
                        continue;
                    }
                }
            }
            let true_val = 1 - bad_val;
            lits.push(ClauseLit { col, true_val });
            match self.lit_state.get(col).copied().flatten() {
                Some(v) if v == true_val => true_count = true_count.saturating_add(1),
                Some(_) => false_count = false_count.saturating_add(1),
                None => open_count = open_count.saturating_add(1),
            }
        }
        if lits.is_empty() {
            return;
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(lits.len().div_ceil(8).max(1)).unwrap_or(1),
        );
        let nid = self.nogoods.len();
        for &lit in &lits {
            if let Some(list) = self.col_to_nogoods.get_mut(lit.col) {
                list.push((nid, lit.true_val));
            }
        }
        self.nogoods.push(Clause {
            min_true: 1,
            max_true: lits.len(),
            lits,
            true_count,
            false_count,
            open_count,
        });
        self.in_unit_nogood_queue.push(false);
        self.push_unit_nogood_if_due(nid);
    }

    fn uncovered_hub_span(&self, hub_col: usize) -> usize {
        let Some(cover_cids) = self.hub_cover_clauses.get(hub_col) else {
            return 0;
        };
        cover_cids
            .iter()
            .filter(|&&cid| {
                self.clauses
                    .get(cid)
                    .is_some_and(|cl| cl.true_count < cl.min_true)
                    && self.hub_cover_count.get(cid).copied().unwrap_or(0) == 0
            })
            .count()
    }

    fn find_unit_nogood(&mut self) -> Option<(usize, i64)> {
        while let Some(&nid) = self.unit_nogood_queue.last() {
            if let Some(ng) = self.nogoods.get(nid)
                && ng.true_count == 0
                && ng.open_count == 1
                && let Some(unit) = ng
                    .lits
                    .iter()
                    .find(|lit| self.lit_state.get(lit.col).copied().flatten().is_none())
            {
                return Some((unit.col, unit.true_val));
            }
            let _ = self.unit_nogood_queue.pop();
            if let Some(flag) = self.in_unit_nogood_queue.get_mut(nid) {
                *flag = false;
            }
        }
        None
    }

    fn open_packing_pressure(&self, skip_cid: usize, col: usize, val: i64) -> usize {
        let mut pressure = 0_usize;
        if let Some(incidents) = self.col_to_clauses.get(col) {
            for &(other_cid, true_val) in incidents {
                if other_cid == skip_cid {
                    continue;
                }
                let Some(cl) = self.clauses.get(other_cid) else {
                    continue;
                };
                if cl.needs_branch() && cl.min_true == 0 && val == true_val {
                    pressure = pressure.saturating_add(1);
                }
            }
        }
        pressure
    }

    fn sync_from_trail(
        &mut self,
        trail_state: &trail::Trail,
        frame: &mut clock::ClockFrame<'_>,
    ) -> bool {
        let entries = trail_state.entries();
        if self.synced_entries > entries.len() {
            self.reset_states_from_trail(trail_state, frame.clock_mut());
            return true;
        }

        for entry in entries.get(self.synced_entries..).unwrap_or(&[]) {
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
                .col_to_clauses
                .get(entry.column.slot())
                .map_or(1, Vec::len)
                .max(1);
            frame.record(
                clock::CounterFamily::Polish,
                u64::try_from(deg).unwrap_or(1),
            );
            if !self.assign_col(entry.column.slot(), lo) {
                self.synced_entries = entries.len();
                return false;
            }
        }
        self.synced_entries = entries.len();

        true
    }

    /// Pops stale heap entries until an open clause that needs a branch surfaces.
    ///
    /// Every pop is one Polish operation. Pops are recorded in chunks of
    /// [`POP_CHARGE_CHUNK`] before each expiry check, so a drain through a long
    /// run of stale entries stops at the frame deadline instead of charging the
    /// whole drain after the fact.
    fn next_open_clause(&mut self, frame: &mut clock::ClockFrame<'_>) -> Option<usize> {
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
            let Some(Reverse((expected_prio, tie, cid))) = self.open_heap.pop() else {
                break;
            };
            pops = pops.saturating_add(1);
            let Some(cl) = self.clauses.get(cid) else {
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
                && self.hub_cover_count.get(cid).copied().unwrap_or(0) > 0
            {
                self.covered_heap.push(Reverse((expected_prio, tie, cid)));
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
                let Some(Reverse((expected_prio, _, cid))) = self.covered_heap.pop() else {
                    break;
                };
                pops = pops.saturating_add(1);
                let Some(cl) = self.clauses.get(cid) else {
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

/// Heap pops charged at once by [`ClauseTracker::next_open_clause`] between frame expiry checks.
const POP_CHARGE_CHUNK: u64 = 256;

/// Clause-literal operations charged at once by [`ClauseTracker::assign_and_propagate`]
/// between frame expiry checks.
const CASCADE_CHARGE_CHUNK: usize = 2_048;

fn extract_unit_binary_clause(
    cols: &[model::ColumnSpec],
    terms: &[model::CsrTerm],
    range: domain::Range,
) -> Option<Clause> {
    let mut lits = Vec::with_capacity(terms.len());
    let mut neg_count: i128 = 0;

    for term in terms {
        let spec = cols.get(term.column.slot())?;
        if !spec.binary {
            return None;
        }
        if term.coeff == 1 {
            lits.push(ClauseLit {
                col: term.column.slot(),
                true_val: 1,
            });
        } else if term.coeff == -1 {
            lits.push(ClauseLit {
                col: term.column.slot(),
                true_val: 0,
            });
            neg_count = neg_count.saturating_add(1);
        } else {
            return None;
        }
    }

    let (lo, hi) = range.bounds();
    let shifted_lo = lo.map(|v| i128::from(v) + neg_count);
    let shifted_hi = hi.map(|v| i128::from(v) + neg_count);
    let open_count = lits.len();

    let min_true = match shifted_lo {
        Some(l) if l > 0 => usize::try_from(l).ok()?,
        _ => 0,
    };
    let max_true = match shifted_hi {
        Some(h) if h < 0 => return None,
        Some(h) => usize::try_from(h).unwrap_or(open_count).min(open_count),
        None => open_count,
    };

    if min_true > max_true || (min_true == 0 && max_true >= open_count) {
        return None;
    }

    Some(Clause {
        min_true,
        max_true,
        lits,
        true_count: 0,
        false_count: 0,
        open_count,
    })
}

/// Runs sparse `O(deg)` rapid clique, partitioning, and covering DFS search
/// strictly inside `clock`'s active frame budget.
pub fn run_rapid_clique(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: RapidCliqueConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = RapidCliqueSuiteOpts {
        cfg,
        shared_model: None,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_rapid_clique_in_suite(km, st_opt, lp_policy, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(cand) => Ok(Some(cand)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_rapid_clique_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    lp_policy: &policy::LpBridgePolicy,
    opts: RapidCliqueSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let cfg = opts.cfg;
    let slot = heur::ledger::RuleFamily::RapidClique.slot();
    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        slot,
        opts.defer_completion,
        opts.active_slot,
    );
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(verify::RuleOutcome::None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(verify::RuleOutcome::None);
    }

    let mut tracker = {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let Some(t) = ClauseTracker::build(km, st, &mut frame) else {
            let _ = frame.finish();
            return Ok(verify::RuleOutcome::None);
        };
        let _ = frame.finish();
        t
    };

    if tracker.clauses.is_empty() {
        return Ok(verify::RuleOutcome::None);
    }

    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, opts.shared_model, opts.local_boxes),
    ) {
        return Ok(verify::RuleOutcome::None);
    }
    let Some(mut base_trail) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
        return Ok(verify::RuleOutcome::None);
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, opts.local_boxes),
    );
    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let km_arc = verify::shared_or_cloned_model(km, opts.shared_model, clock);
    let mut base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, base_prop.setup_ops());
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    match base_prop.propagate(&mut base_trail, st, level_id, None, clock) {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::Conflict { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {
            return Ok(verify::RuleOutcome::None);
        }
    }

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    #[allow(deprecated)]
    let passes = cfg.max_restarts.max(1);

    for restart in 0..passes {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut cur_trail = base_trail.clone();
        prop.rollback_to(base_prop_mark);
        tracker.reset_states_from_trail(&cur_trail, clock);

        let mut best_partial: Option<PartialSnapshot> = None;
        let mut leaf_cand: Option<heur::PrimalCandidate> = None;
        let dfs_cap_sub = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(1)
            .saturating_mul(4_096)
            .max(4_194_304);
        let per_pass_cap_sub = if passes > 1 {
            (dfs_cap_sub / u64::try_from(passes).unwrap_or(1)).max(2_097_152)
        } else {
            dfs_cap_sub
        };
        #[allow(deprecated)]
        let backtracks_left = cfg.max_backtracks.max(1);
        let mut state = DfsState {
            tracker: &mut tracker,
            cur_trail: &mut cur_trail,
            prop: &mut prop,
            backtracks_left,
            best_partial: &mut best_partial,
            leaf_cand: &mut leaf_cand,
        };
        let dfs_ctx = DfsContext {
            km,
            st,
            level_id,
            active_slot: opts.active_slot,
            obj_coeffs: &obj_coeffs,
            slot,
            restart,
            cancel,
        };
        let solved = {
            let mut dfs_frame = clock.push_frame_sub_ticks(per_pass_cap_sub);
            let ok = dfs_clauses(&dfs_ctx, &mut state, dfs_frame.clock_mut());
            let _ = dfs_frame.finish();
            ok
        };

        let cand_outcome = if let Some(cand) = leaf_cand {
            verify::RuleOutcome::Candidate(cand)
        } else {
            let eval_boxes = if solved {
                let boxes = cur_trail.boxes().to_vec();
                clock.record(
                    clock::CounterFamily::Scan,
                    u64::try_from(boxes.len()).unwrap_or(u64::MAX),
                );
                boxes
            } else if let Some(snap) = best_partial {
                snap.boxes
            } else {
                continue;
            };

            let (vals, _) = seed_and_sweep_boxes(km, st, &eval_boxes, &obj_coeffs, cancel, clock);
            verify::complete_or_defer_i64(km, &vals, lp_policy, target, cancel, clock)?
        };

        match cand_outcome {
            verify::RuleOutcome::Candidate(cand) => {
                let better = best
                    .as_ref()
                    .is_none_or(|prev| cand.objective < prev.objective);
                if better {
                    best = Some(cand);
                }
            }
            verify::RuleOutcome::PendingSkeletons(list) => {
                for skel in list {
                    verify::push_unique_skeleton(&mut skeletons, skel, clock);
                }
            }
            verify::RuleOutcome::None => {}
        }
        if solved && obj_coeffs.iter().all(|&c| c == 0) && (best.is_some() || !skeletons.is_empty())
        {
            break;
        }
    }

    if let Some(cand) = best {
        Ok(verify::RuleOutcome::Candidate(cand))
    } else if !skeletons.is_empty() {
        Ok(verify::RuleOutcome::PendingSkeletons(skeletons))
    } else {
        Ok(verify::RuleOutcome::None)
    }
}

fn seed_and_sweep_boxes(
    km: &model::Model,
    st: &structure::Structure,
    boxes: &[trail::ColBox],
    obj_coeffs: &[i64],
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> (Vec<i64>, bool) {
    let ncols = km.num_cols();
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut vals = vec![0_i64; ncols];
    for (idx, spec) in km.columns().iter().enumerate() {
        let Some(cbox) = boxes.get(idx) else {
            continue;
        };
        let obj_c = obj_coeffs.get(idx).copied().unwrap_or(0);
        if let Some(target) = vals.get_mut(idx) {
            *target = verify::initial_integer_seed_in_box(cbox, obj_c, st.locks.get(spec.id));
        }
    }

    let mut all_linear_sat = false;
    if !clock.is_frame_expired() && !clock::CancelToken::any_cancelled(cancel) {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        if let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        {
            if !inc.is_all_satisfied() {
                let _ = interval_sweep::sweep_in_place(
                    km, boxes, &mut vals, &mut inc, obj_coeffs, 2, &mut frame,
                );
            }
            all_linear_sat = inc.is_all_satisfied();
        }
        let _ = frame.finish();
    }

    (vals, all_linear_sat)
}

struct DfsContext<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    active_slot: usize,
    obj_coeffs: &'a [i64],
    slot: policy::HeuristicSlot,
    restart: usize,
    cancel: Option<&'a clock::CancelToken>,
}

struct DfsState<'a> {
    tracker: &'a mut ClauseTracker,
    cur_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    backtracks_left: usize,
    best_partial: &'a mut Option<PartialSnapshot>,
    leaf_cand: &'a mut Option<heur::PrimalCandidate>,
}

impl DfsState<'_> {
    /// Rolls the DFS trail back to `mark` and tells the partial snapshot how much of the
    /// trail prefix it shares with the trail survived, so its next refresh stays incremental.
    fn rollback_trail(&mut self, mark: trail::TrailMark) {
        self.cur_trail.rollback_to(mark);
        if let Some(snap) = self.best_partial.as_mut() {
            snap.note_rollback(self.cur_trail.entries().len());
        }
    }
}

/// Deepest partial assignment seen by the DFS, kept in sync with the trail by
/// rewriting only the columns that some trail entry has touched.
///
/// A trail column without any entry on the stack always carries its initial
/// box, because every box change pushes an entry and rollback restores the
/// recorded endpoints exactly. Two states of the same trail that share their
/// first `k` entries can therefore differ only on columns named by an entry
/// past `k` in either state. The snapshot tracks `shared_prefix`, the shortest
/// trail length seen since it was last synced (every DFS rollback lowers it),
/// so a refresh rewrites only the snapshot's own entries past that prefix and
/// the trail's new ones: `O(entries changed)` rather than `O(entries)` per
/// refresh, which keeps a monotone descent linear in its depth instead of
/// quadratic.
struct PartialSnapshot {
    fixed: usize,
    boxes: Vec<trail::ColBox>,
    touched: Vec<usize>,
    shared_prefix: usize,
}

impl PartialSnapshot {
    fn capture(cur: &trail::Trail) -> Self {
        Self {
            fixed: cur.entries().len(),
            boxes: cur.boxes().to_vec(),
            touched: cur.entries().iter().map(|e| e.column.slot()).collect(),
            shared_prefix: cur.entries().len(),
        }
    }

    /// Number of box slots written by [`Self::capture`]: every column box plus
    /// one touched-slot record per trail entry.
    fn capture_ops(&self) -> u64 {
        u64::try_from(self.boxes.len().saturating_add(self.touched.len())).unwrap_or(u64::MAX)
    }

    /// Records that the trail was rolled back to `len` entries since the last sync.
    fn note_rollback(&mut self, len: usize) {
        self.shared_prefix = self.shared_prefix.min(len);
    }

    /// Re-syncs the snapshot with `cur` and returns the number of box slots it
    /// rewrote: the snapshot's entries past the shared prefix plus the trail's.
    fn refresh(&mut self, cur: &trail::Trail) -> u64 {
        let shared = self
            .shared_prefix
            .min(self.touched.len())
            .min(cur.entries().len());
        let cur_boxes = cur.boxes();
        let stale = self.touched.get(shared..).unwrap_or(&[]);
        let fresh = cur.entries().get(shared..).unwrap_or(&[]);
        let rewritten = stale.len().saturating_add(fresh.len());
        for &slot in stale {
            if let (Some(dst), Some(src)) = (self.boxes.get_mut(slot), cur_boxes.get(slot)) {
                *dst = *src;
            }
        }
        self.touched.truncate(shared);
        for entry in fresh {
            let slot = entry.column.slot();
            if let (Some(dst), Some(src)) = (self.boxes.get_mut(slot), cur_boxes.get(slot)) {
                *dst = *src;
            }
            self.touched.push(slot);
        }
        self.fixed = cur.entries().len();
        self.shared_prefix = self.fixed;
        u64::try_from(rewritten).unwrap_or(u64::MAX)
    }
}

struct DfsFrame {
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize, usize),
    prop_mark: propagation::Checkpoint,
    decision: (usize, i64),
    alt: Option<(usize, i64)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BranchLitKey {
    cost_score: i64,
    needs_new_hub: u8,
    uncovered_span_inv: usize,
    packing_pressure: usize,
    span_score_inv: usize,
    couple_deg_inv: usize,
    total_deg_inv: usize,
    tie_col: usize,
    col: usize,
    true_val: i64,
    redirect_hub: Option<(usize, i64)>,
}

fn try_push_branch(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    col_idx: usize,
    val: i64,
    clock: &mut clock::DetClock,
) -> Option<(
    trail::TrailMark,
    (usize, usize, usize),
    propagation::Checkpoint,
)> {
    let _ = ctx.km.columns().get(col_idx)?;
    let trail_mark = state.cur_trail.mark();
    let undo_mark = state.tracker.undo_mark();
    let prop_mark = state.prop.mark();
    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    let ok = state
        .tracker
        .assign_and_propagate(ctx.km, col_idx, val, state.cur_trail, &mut frame);
    let _ = frame.finish();
    if ok {
        return Some((trail_mark, undo_mark, prop_mark));
    }

    state.rollback_trail(trail_mark);
    state.prop.rollback_to(prop_mark);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
    state.backtracks_left = state.backtracks_left.saturating_sub(1);

    None
}

fn rollback_frame(
    state: &mut DfsState<'_>,
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize, usize),
    prop_mark: propagation::Checkpoint,
) {
    state.rollback_trail(trail_mark);
    state.prop.rollback_to(prop_mark);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
    state.backtracks_left = state.backtracks_left.saturating_sub(1);
}

fn dfs_clauses(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    clock: &mut clock::DetClock,
) -> bool {
    let mut stack: Vec<DfsFrame> = Vec::new();

    'dfs: loop {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(ctx.cancel) {
            return false;
        }

        let fixed_here = state.cur_trail.entries().len();
        if state
            .best_partial
            .as_ref()
            .is_none_or(|snap| fixed_here > snap.fixed)
        {
            let copied = if let Some(snap) = state.best_partial.as_mut() {
                snap.refresh(state.cur_trail)
            } else {
                let snap = PartialSnapshot::capture(state.cur_trail);
                let ops = snap.capture_ops();
                *state.best_partial = Some(snap);
                ops
            };
            clock.record(clock::CounterFamily::Scan, copied);
        }

        let mut descend_pushed = false;
        let (mut synced, unit_nogood, next_cid) = {
            let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            let synced = state.tracker.sync_from_trail(state.cur_trail, &mut frame);
            let unit_ng = if synced {
                state.tracker.find_unit_nogood()
            } else {
                None
            };
            let cid = if synced && unit_ng.is_none() {
                state.tracker.next_open_clause(&mut frame)
            } else {
                None
            };
            let _ = frame.finish();
            (synced, unit_ng, cid)
        };
        if synced && unit_nogood.is_none() && next_cid.is_none() {
            if !verify::has_continuous_columns(ctx.km) {
                let (vals, all_linear_sat) = seed_and_sweep_boxes(
                    ctx.km,
                    ctx.st,
                    state.cur_trail.boxes(),
                    ctx.obj_coeffs,
                    ctx.cancel,
                    clock,
                );
                if all_linear_sat
                    && let Ok(Some(cand)) = verify::verify_integer_values_at(
                        ctx.km,
                        &vals,
                        ctx.active_slot,
                        heur::CandidateSource::Rounding,
                        ctx.slot,
                        clock,
                    )
                {
                    *state.leaf_cand = Some(cand);
                    return true;
                }
            }
            let leaf_tmark = state.cur_trail.mark();
            let leaf_pmark = state.prop.mark();
            let leaf_umark = state.tracker.undo_mark();
            if matches!(
                state
                    .prop
                    .propagate(state.cur_trail, ctx.st, ctx.level_id, None, clock),
                propagation::PropagateOutcome::Consistent { .. }
            ) {
                return true;
            }
            state.rollback_trail(leaf_tmark);
            state.prop.rollback_to(leaf_pmark);
            state
                .tracker
                .rollback_to_undo(leaf_umark, state.cur_trail.entries().len());
            synced = false;
        }

        if let Some((u_col, u_val)) = unit_nogood {
            if state.backtracks_left == 0 || clock.is_frame_expired() {
                return false;
            }
            if let Some((trail_mark, undo_mark, prop_mark)) =
                try_push_branch(ctx, state, u_col, u_val, clock)
            {
                stack.push(DfsFrame {
                    trail_mark,
                    undo_mark,
                    prop_mark,
                    decision: (u_col, u_val),
                    alt: None,
                });
                continue 'dfs;
            }
        } else if synced && let Some(cid) = next_cid {
            let Some(cl) = state.tracker.clauses.get(cid) else {
                return true;
            };
            let at_max = cl.true_count >= cl.max_true;
            let below_min = cl.true_count < cl.min_true;
            let clause_valid_now = !cl.is_conflict();

            let mut branch_ops = cl.lits.len();
            let mut branch_lits: Vec<BranchLitKey> = cl
                .lits
                .iter()
                .filter_map(|lit| {
                    let spec = ctx.km.columns().get(lit.col)?;
                    let cbox = state.cur_trail.box_of(spec.id)?;
                    let (lo, hi) = (cbox.lower.finite()?, cbox.upper.finite()?);
                    if lo >= hi
                        || !verify::in_endpoint_box_i64(cbox.lower, cbox.upper, lit.true_val)
                    {
                        return None;
                    }
                    let obj_c = ctx.obj_coeffs.get(lit.col).copied().unwrap_or(0);
                    let cost_score = if ctx.restart.is_multiple_of(2) {
                        obj_c.saturating_mul(lit.true_val)
                    } else {
                        -obj_c.saturating_mul(lit.true_val)
                    };
                    let packing_pressure = if at_max {
                        0
                    } else {
                        branch_ops = branch_ops.saturating_add(
                            state
                                .tracker
                                .col_to_clauses
                                .get(lit.col)
                                .map_or(0, Vec::len),
                        );
                        state
                            .tracker
                            .open_packing_pressure(cid, lit.col, lit.true_val)
                    };
                    let couple_deg = state
                        .tracker
                        .col_couple_deg
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);
                    let total_deg = state
                        .tracker
                        .col_total_deg
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);
                    let mut span_score = state
                        .tracker
                        .col_span_score
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);

                    let mut needs_new_hub = 0_u8;
                    let mut redirect_hub = None;
                    if !at_max
                        && let Some(&(trig_val, hub_col, hub_req_val)) = state
                            .tracker
                            .col_guard_hub
                            .get(lit.col)
                            .and_then(Option::as_ref)
                        && trig_val == lit.true_val
                        && let Some(hub_spec) = ctx.km.columns().get(hub_col)
                        && let Some(hub_box) = state.cur_trail.box_of(hub_spec.id)
                        && let (Some(h_lo), Some(h_hi)) =
                            (hub_box.lower.finite(), hub_box.upper.finite())
                    {
                        span_score = span_score.max(
                            state
                                .tracker
                                .col_span_score
                                .get(hub_col)
                                .copied()
                                .unwrap_or(0),
                        );
                        if h_lo < h_hi
                            && verify::in_endpoint_box_i64(
                                hub_box.lower,
                                hub_box.upper,
                                hub_req_val,
                            )
                        {
                            needs_new_hub = 1;
                            redirect_hub = Some((hub_col, hub_req_val));
                        }
                    }

                    let tie_col = if ctx.restart.is_multiple_of(2) {
                        lit.col
                    } else {
                        usize::MAX.saturating_sub(lit.col)
                    };

                    Some(BranchLitKey {
                        cost_score,
                        needs_new_hub,
                        uncovered_span_inv: usize::MAX,
                        packing_pressure,
                        span_score_inv: usize::MAX.saturating_sub(span_score),
                        couple_deg_inv: usize::MAX.saturating_sub(couple_deg),
                        total_deg_inv: usize::MAX.saturating_sub(total_deg),
                        tie_col,
                        col: lit.col,
                        true_val: lit.true_val,
                        redirect_hub,
                    })
                })
                .collect();
            if below_min && !branch_lits.is_empty() {
                let min_new_hub_cost = branch_lits
                    .iter()
                    .filter(|k| k.needs_new_hub == 1)
                    .map(|k| k.cost_score)
                    .min();
                let active_beats_new_hub = min_new_hub_cost.is_some_and(|min_c| {
                    branch_lits
                        .iter()
                        .any(|k| k.needs_new_hub == 0 && k.cost_score <= min_c)
                });
                if !active_beats_new_hub {
                    let mut hub_cache: Vec<(usize, usize)> = Vec::new();
                    for k in &mut branch_lits {
                        if k.needs_new_hub == 1
                            && let Some((hub_col, _)) = k.redirect_hub
                        {
                            let span = match hub_cache.iter().find(|&&(h, _)| h == hub_col) {
                                Some(&(_, cached)) => cached,
                                None => {
                                    let cov_len = state
                                        .tracker
                                        .hub_cover_clauses
                                        .get(hub_col)
                                        .map_or(0, Vec::len);
                                    branch_ops = branch_ops.saturating_add(cov_len);
                                    let s = state.tracker.uncovered_hub_span(hub_col);
                                    hub_cache.push((hub_col, s));
                                    s
                                }
                            };
                            k.uncovered_span_inv = usize::MAX.saturating_sub(span);
                        }
                    }
                }
            }
            clock.record(
                clock::CounterFamily::Polish,
                u64::try_from(branch_ops.div_ceil(8).max(1)).unwrap_or(1),
            );

            if branch_lits.is_empty() {
                if clause_valid_now {
                    return true;
                }
            } else {
                branch_lits.sort_unstable();

                let (first, second) = if at_max {
                    let only_false = branch_lits
                        .first()
                        .copied()
                        .map(|k| (k.col, if k.true_val == 1 { 0 } else { 1 }));
                    (only_false, None)
                } else if below_min {
                    let best_lit = branch_lits.first().copied();
                    match best_lit.and_then(|k| k.redirect_hub) {
                        Some((hub_col, hub_req_val)) => (
                            Some((hub_col, hub_req_val)),
                            Some((hub_col, if hub_req_val == 1 { 0 } else { 1 })),
                        ),
                        None => {
                            let f = best_lit.map(|k| (k.col, k.true_val));
                            let s =
                                f.map(|(col, true_val)| (col, if true_val == 1 { 0 } else { 1 }));
                            (f, s)
                        }
                    }
                } else {
                    let best_lit = branch_lits.first().copied();
                    let prefer_true = best_lit.is_some_and(|k| k.cost_score < 0);
                    if prefer_true
                        && let Some(Some((hub_col, hub_req_val))) = best_lit.map(|k| k.redirect_hub)
                    {
                        (
                            Some((hub_col, hub_req_val)),
                            Some((hub_col, if hub_req_val == 1 { 0 } else { 1 })),
                        )
                    } else {
                        let f = best_lit.map(|k| {
                            let fv = if k.true_val == 1 { 0 } else { 1 };
                            (k.col, if prefer_true { k.true_val } else { fv })
                        });
                        let s = best_lit.map(|k| {
                            let fv = if k.true_val == 1 { 0 } else { 1 };
                            (k.col, if prefer_true { fv } else { k.true_val })
                        });
                        (f, s)
                    }
                };

                let candidates = [first, second];
                for (pos, cand) in candidates.into_iter().enumerate() {
                    let Some((col_idx, val)) = cand else {
                        continue;
                    };
                    if state.backtracks_left == 0 || clock.is_frame_expired() {
                        return false;
                    }
                    if let Some((trail_mark, undo_mark, prop_mark)) =
                        try_push_branch(ctx, state, col_idx, val, clock)
                    {
                        let alt = if pos == 0 { second } else { None };
                        stack.push(DfsFrame {
                            trail_mark,
                            undo_mark,
                            prop_mark,
                            decision: (col_idx, val),
                            alt,
                        });
                        descend_pushed = true;
                        break;
                    }
                }
            }
        }

        if descend_pushed {
            continue 'dfs;
        }

        let mut conflict_path: Vec<(usize, i64)> = stack.iter().map(|f| f.decision).collect();
        while let Some(frame) = stack.pop() {
            rollback_frame(state, frame.trail_mark, frame.undo_mark, frame.prop_mark);
            if !conflict_path.is_empty() {
                let mut ng_frame =
                    clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
                state.tracker.add_nogood(&conflict_path, &mut ng_frame);
                let _ = ng_frame.finish();
                conflict_path.clear();
            }
            if let Some((alt_col, alt_val)) = frame.alt {
                if state.backtracks_left == 0 || clock.is_frame_expired() {
                    return false;
                }
                if let Some((trail_mark, undo_mark, prop_mark)) =
                    try_push_branch(ctx, state, alt_col, alt_val, clock)
                {
                    stack.push(DfsFrame {
                        trail_mark,
                        undo_mark,
                        prop_mark,
                        decision: (alt_col, alt_val),
                        alt: None,
                    });
                    continue 'dfs;
                }
                conflict_path = stack.iter().map(|f| f.decision).collect();
                conflict_path.push((alt_col, alt_val));
            }
        }

        return false;
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, domain, problem};

    use crate::kernel::{model, trail};
    use crate::policy;

    fn build_sparse_partition_model(triples: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let ncols = triples * 3;
        let mut cols = Vec::with_capacity(ncols);
        for _ in 0..ncols {
            cols.push(b.add_binary().expect("bin"));
        }
        let mut obj_terms = Vec::with_capacity(ncols);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, i64::try_from((i % 3) + 1).unwrap_or(1)));
        }
        for t in 0..triples {
            let base = t * 3;
            let (Some(&a), Some(&c1), Some(&c2)) =
                (cols.get(base), cols.get(base + 1), cols.get(base + 2))
            else {
                continue;
            };
            b.add_linear(
                [(a, 1_i64), (c1, 1_i64), (c2, 1_i64)],
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(
                    u32::try_from(t).unwrap_or(0),
                )),
            )
            .expect("eq");
        }
        b.add_level(
            problem::objective::Sense::Minimize,
            obj_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    /// A monotone descent must refresh only the new entries, so the total refresh work of a
    /// depth-`n` descent stays linear in `n` across a size ladder (not quadratic).
    #[test]
    fn partial_snapshot_refresh_is_exact_and_linear_in_descent_depth() {
        for triples in [4_usize, 32, 256] {
            let km = build_sparse_partition_model(triples);
            let cols: Vec<_> = km.columns().iter().map(|c| c.id).collect();
            let mut cur = trail::Trail::from_model(&km);
            let mut snap = super::PartialSnapshot::capture(&cur);
            let mut descent_ops = 0_u64;
            for &col in &cols {
                let lit = trail::Literal::upper(col, 0);
                assert!(cur.push_decision(lit).is_ok());
                descent_ops += snap.refresh(&cur);
                assert_eq!(snap.boxes.as_slice(), cur.boxes());
            }
            // One fresh entry per decision: refresh work equals the descent depth.
            assert_eq!(descent_ops, u64::try_from(cols.len()).unwrap_or(u64::MAX));
        }
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        *state >> 33
    }

    fn naive_nogood_lits(forbidden: &[(usize, i64)]) -> Vec<(usize, i64)> {
        let mut out: Vec<(usize, i64)> = Vec::new();
        for &(col, bad_val) in forbidden {
            if out.iter().any(|&(c, _)| c == col) {
                continue;
            }
            out.push((col, 1 - bad_val));
        }
        out
    }

    #[test]
    fn add_nogood_stamped_dedup_matches_first_occurrence_scan() {
        for k in [1_usize, 2, 3] {
            let km = build_sparse_partition_model(4 * k);
            let ncols = km.num_cols();
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            let mut tracker = super::ClauseTracker::build(&km, &st, &mut frame).expect("tracker");
            let mut rng = 0x5eed_u64.wrapping_add(u64::try_from(k).unwrap_or(0));
            for round in 0..(20 * k) {
                let len = 1 + usize::try_from(lcg_next(&mut rng) % 12).unwrap_or(0);
                let span = u64::try_from(ncols.min(2 + round % 5)).unwrap_or(1).max(1);
                let forbidden: Vec<(usize, i64)> = (0..len)
                    .map(|_| {
                        let col = usize::try_from(lcg_next(&mut rng) % span).unwrap_or(0);
                        let val = i64::try_from(lcg_next(&mut rng) % 2).unwrap_or(0);
                        (col, val)
                    })
                    .collect();
                let before = tracker.nogoods.len();
                tracker.add_nogood(&forbidden, &mut frame);
                assert_eq!(tracker.nogoods.len(), before + 1);
                let got: Vec<(usize, i64)> = tracker
                    .nogoods
                    .last()
                    .expect("nogood")
                    .lits
                    .iter()
                    .map(|l| (l.col, l.true_val))
                    .collect();
                assert_eq!(got, naive_nogood_lits(&forbidden), "k={k} round={round}");
            }
            let before = tracker.nogoods.len();
            tracker.add_nogood(&[(0, 1), (ncols, 0)], &mut frame);
            assert_eq!(tracker.nogoods.len(), before);
            tracker.add_nogood(&[(0, 0), (1, 1)], &mut frame);
            let got: Vec<(usize, i64)> = tracker
                .nogoods
                .last()
                .expect("nogood")
                .lits
                .iter()
                .map(|l| (l.col, l.true_val))
                .collect();
            assert_eq!(got, vec![(0, 1), (1, 0)]);
            let _ = frame.finish();
        }
    }

    #[test]
    fn partial_snapshot_refresh_matches_full_copy_across_dive_ladder() {
        for k in [1_usize, 2, 3] {
            let km = build_sparse_partition_model(8 * k);
            let ids: Vec<_> = km.columns().iter().map(|c| c.id).collect();
            let mut cur = trail::Trail::from_model(&km);
            let mut snap = super::PartialSnapshot::capture(&cur);
            assert_eq!(snap.boxes.as_slice(), cur.boxes());
            let mut marks: Vec<trail::TrailMark> = Vec::new();
            let mut rng = 0x00c0_ffee_u64.wrapping_add(u64::try_from(k).unwrap_or(0));
            for step in 0..(60 * k) {
                let roll = lcg_next(&mut rng) % 4;
                if roll == 0 && !marks.is_empty() {
                    let depth = usize::try_from(lcg_next(&mut rng)).unwrap_or(0) % marks.len();
                    marks.truncate(depth + 1);
                    if let Some(mark) = marks.pop() {
                        cur.rollback_to(mark);
                        snap.note_rollback(cur.entries().len());
                    }
                } else {
                    let pick = usize::try_from(lcg_next(&mut rng)).unwrap_or(0) % ids.len();
                    let Some(&column) = ids.get(pick) else {
                        continue;
                    };
                    let mark = cur.mark();
                    let lit = if lcg_next(&mut rng).is_multiple_of(2) {
                        trail::Literal::new(column, domain::Side::Lower, 1)
                    } else {
                        trail::Literal::new(column, domain::Side::Upper, 0)
                    };
                    if cur.push_decision(lit) == Ok(trail::TightenOutcome::Tightened) {
                        marks.push(mark);
                    } else {
                        cur.rollback_to(mark);
                        snap.note_rollback(cur.entries().len());
                    }
                }
                let fixed_here = cur.entries().len();
                if fixed_here > snap.fixed || step % 7 == 0 {
                    snap.refresh(&cur);
                    assert_eq!(snap.fixed, fixed_here);
                    assert_eq!(snap.boxes.as_slice(), cur.boxes(), "k={k} step={step}");
                }
            }
        }
    }

    #[test]
    fn rapid_clique_solves_large_partitions_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::RapidCliqueConfig::default();

        let mut work = Vec::new();
        for &n_vars in &[99_usize, 999_usize, 9_999_usize] {
            let km = build_sparse_partition_model(n_vars / 3);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand = super::run_rapid_clique(&km, None, &lp_pol, cfg, None, frame.clock_mut())
                .expect("ok");
            let spent = frame.finish();
            assert!(
                cand.is_some(),
                "expected feasible partition solution for {n_vars}"
            );
            work.push(spent.max(1));
        }

        let w100 = work.first().copied().unwrap_or(1);
        let w10k = work.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "rapid_clique work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn rapid_clique_aborts_promptly_on_tight_budget() {
        let km = build_sparse_partition_model(1_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::RapidCliqueConfig::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res = super::run_rapid_clique(&km, Some(&st), &lp_pol, cfg, None, frame.clock_mut())
            .expect("ok");
        let spent = frame.finish();
        assert!(res.is_none());
        assert!(spent <= 5_000, "tight budget overspent: {spent}");
    }

    #[test]
    fn rapid_clique_tracks_general_at_most_and_equal_k_cardinalities() {
        for k in [1_u32, 2_u32, 3_u32] {
            let mut b = problem::builder::Builder::new();
            let vars: Vec<_> = (0..6).map(|_| b.add_binary().expect("bin")).collect();
            let (Some(&x0), Some(&x1), Some(&x2), Some(&x3), Some(&x4), Some(&x5)) = (
                vars.first(),
                vars.get(1),
                vars.get(2),
                vars.get(3),
                vars.get(4),
                vars.get(5),
            ) else {
                continue;
            };
            b.add_cardinality(
                [x0, x1, x2, x3],
                problem::constraint::CardinalitySense::Equal,
                k,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("eq_k");
            b.add_cardinality(
                [x2, x3, x4, x5],
                problem::constraint::CardinalitySense::AtMost,
                k,
                problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
            )
            .expect("atmost_k");
            b.add_level(
                problem::objective::Sense::Minimize,
                vec![(x0, 5), (x1, 4), (x2, -3), (x3, -2), (x4, -6), (x5, -5)],
                0_i64,
                problem::objective::HoldRule::Exact,
            )
            .expect("obj");

            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
            let cand = super::run_rapid_clique(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
                super::RapidCliqueConfig::default(),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(cand.is_some(), "expected feasible candidate for K={k}");
        }
    }

    fn build_zero_obj_coupled_cover_model(
        items: usize,
        groups: usize,
        k_cap: usize,
        perm_mode: usize,
    ) -> model::Model {
        let mut group_covers: Vec<Vec<usize>> = Vec::with_capacity(groups);
        for g in 0..groups {
            let mut covered = Vec::new();
            for p in 0..items {
                let miss_a = (g.saturating_mul(3).saturating_add(1)) % items;
                let miss_b = (g.saturating_mul(5).saturating_add(7)) % items;
                let skip = if g < k_cap {
                    p % k_cap != g && (p == miss_a || p == miss_b)
                } else {
                    p == miss_a || p == miss_b
                };
                if !skip {
                    covered.push(p);
                }
            }
            group_covers.push(covered);
        }

        let mut x_specs = Vec::new();
        for (g, cov) in group_covers.iter().enumerate() {
            for &p in cov {
                x_specs.push((g, p));
            }
        }
        let n_base = groups + 1;
        let total = n_base + x_specs.len();
        let mut order: Vec<usize> = (0..total).collect();
        match perm_mode {
            1 => order.reverse(),
            2 => order.sort_by_key(|&i| (i.wrapping_mul(2_654_435_761)) % 1_000_003),
            _ => {}
        }

        let mut b = problem::builder::Builder::new();
        let mut logical_to_col = vec![problem::column::Id::new(0); total];
        for &log_idx in &order {
            let cid = if log_idx == groups {
                b.add_integer(0, i64::try_from(items.saturating_mul(24)).unwrap_or(100))
                    .expect("tmax")
            } else {
                b.add_binary().expect("bin")
            };
            if let Some(slot) = logical_to_col.get_mut(log_idx) {
                *slot = cid;
            }
        }

        let u_cols: Vec<_> = (0..groups)
            .filter_map(|g| logical_to_col.get(g).copied())
            .collect();
        let t_max = logical_to_col.get(groups).copied().expect("tmax");
        let tag = problem::constraint::Tag::new(0);

        b.add_linear(
            u_cols.iter().map(|&u| (u, 1_i64)),
            problem::scalar::LinearRange::le(i64::try_from(k_cap).unwrap_or(2)),
            problem::constraint::Origin::Model(tag),
        )
        .expect("u_cap");

        let mut item_rows: Vec<Vec<(problem::column::Id, i64)>> = vec![Vec::new(); items];
        let mut epi_rows: Vec<Vec<(problem::column::Id, i64)>> =
            vec![vec![(t_max, -1_i64)]; groups];
        let mut cost_terms = Vec::new();

        for (x_idx, &(g, p)) in x_specs.iter().enumerate() {
            let x_col = logical_to_col.get(n_base + x_idx).copied().expect("x");
            let u_g = u_cols.get(g).copied().expect("u_g");
            b.add_linear(
                [(x_col, 1_i64), (u_g, -1_i64)],
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("vub");
            if let Some(ir) = item_rows.get_mut(p) {
                ir.push((x_col, 1_i64));
            }
            if let Some(er) = epi_rows.get_mut(g) {
                let dur = i64::try_from(((g + p) % 17) + 4).unwrap_or(5);
                er.push((x_col, dur));
            }
            cost_terms.push((x_col, i64::try_from(((g * 3 + p) % 6) + 1).unwrap_or(1)));
        }

        if perm_mode == 1 {
            item_rows.reverse();
            epi_rows.reverse();
        }
        for er in epi_rows {
            b.add_linear(
                er,
                problem::scalar::LinearRange::le(0_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("epi");
        }
        for ir in item_rows {
            b.add_linear(
                ir,
                problem::scalar::LinearRange::eq(1_i64),
                problem::constraint::Origin::Model(tag),
            )
            .expect("item");
        }

        // Level 0 objective is zero across all unfixed columns (post-presolve regime).
        b.add_level(
            problem::objective::Sense::Minimize,
            Vec::<(problem::column::Id, i64)>::new(),
            1_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l0");
        b.add_level(
            problem::objective::Sense::Minimize,
            cost_terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("l1");

        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn rapid_clique_solves_zero_obj_coupled_vub_card_across_permutations_and_k() {
        for &(items, groups, k_cap) in &[(30_usize, 15_usize, 2_usize), (60, 25, 2), (100, 30, 3)] {
            for perm_mode in [0_usize, 1, 2] {
                let km = build_zero_obj_coupled_cover_model(items, groups, k_cap, perm_mode);
                let mut clk =
                    clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
                let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(100_000));
                let cand = super::run_rapid_clique(
                    &km,
                    None,
                    &policy::LpBridgePolicy::default(),
                    super::RapidCliqueConfig::default(),
                    None,
                    frame.clock_mut(),
                )
                .expect("ok");
                let _ = frame.finish();
                assert!(
                    cand.is_some(),
                    "rapid_clique failed for ({items}x{groups}, K={k_cap}, perm={perm_mode})"
                );
            }
        }
    }

    #[test]
    fn incremental_unit_nogood_queue_finds_unit_and_clears_across_rollback() {
        for &count in &[4_usize, 32, 256] {
            let mut b = problem::builder::Builder::new();
            let x = b.add_binary().expect("x");
            let y = b.add_binary().expect("y");
            b.add_linear(
                [(x, 1_i64), (y, 1_i64)],
                problem::scalar::LinearRange::ge(1_i64),
                problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
            )
            .expect("lin");
            let prob = b.build().expect("prob");
            let km = model::Model::from_problem(&prob).expect("km");
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut clk);
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000));
            let mut tracker =
                super::ClauseTracker::build(&km, &st, &mut frame).expect("tracker built");

            for _ in 0..count {
                tracker.add_nogood(&[(0, 1), (1, 1)], &mut frame);
            }
            assert_eq!(tracker.find_unit_nogood(), None);

            let mark = tracker.undo_mark();
            assert!(tracker.assign_col(0, 1));
            assert_eq!(tracker.find_unit_nogood(), Some((1, 0)));

            tracker.rollback_to_undo(mark, 0);
            assert_eq!(tracker.find_unit_nogood(), None);

            let fresh_trail = trail::Trail::from_model(&km);
            tracker.reset_states_from_trail(&fresh_trail, frame.clock_mut());
            assert_eq!(tracker.find_unit_nogood(), None);
            let _ = frame.finish();
        }
    }
}
