//! Construction and nogood/hub query helpers for [`super::tracker::ClauseTracker`].

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure};

use super::tracker;

impl tracker::ClauseTracker {
    pub(super) fn build(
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
            let lits: Vec<tracker::ClauseLit> = clq
                .members
                .iter()
                .filter_map(|m| {
                    let col = m.column.slot();
                    if col < ncols {
                        Some(tracker::ClauseLit {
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
            clauses.push(tracker::Clause {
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
            let lits: Vec<tracker::ClauseLit> = members
                .iter()
                .filter(|c| c.slot() < ncols)
                .map(|c| tracker::ClauseLit {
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
            clauses.push(tracker::Clause {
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
            graph: tracker::ClauseGraph {
                clauses,
                clause_tie_inv,
                col_to_clauses,
                col_total_deg,
                col_couple_deg,
                col_span_score,
                open_heap,
                covered_heap: BinaryHeap::new(),
            },
            hubs: tracker::HubCoverState {
                col_guard_hub,
                hub_enable_val,
                hub_cover_clauses,
                hub_cover_count: vec![0; num_clauses],
                hub_undo_log: Vec::new(),
            },
            nogoods: tracker::NogoodStore {
                nogoods: Vec::new(),
                col_to_nogoods: vec![Vec::new(); ncols],
                unit_nogood_queue: Vec::new(),
                in_unit_nogood_queue: Vec::new(),
                nogood_seen: vec![0; ncols],
                nogood_stamp: 0,
            },
            trail: tracker::AssignmentTrail {
                lit_state: vec![None; ncols],
                lit_undo: Vec::new(),
                undo_log: Vec::new(),
                synced_entries: 0,
                prop_queue: Vec::new(),
                touched_cids: Vec::new(),
            },
        })
    }

    pub(super) fn push_unit_nogood_if_due(&mut self, nid: usize) {
        if self
            .nogoods
            .nogoods
            .get(nid)
            .is_some_and(|ng| ng.true_count == 0 && ng.open_count == 1)
            && let Some(flag) = self.nogoods.in_unit_nogood_queue.get_mut(nid)
            && !*flag
        {
            *flag = true;
            self.nogoods.unit_nogood_queue.push(nid);
        }
    }

    pub(super) fn add_nogood(
        &mut self,
        forbidden: &[(usize, i64)],
        frame: &mut clock::ClockFrame<'_>,
    ) {
        if forbidden.is_empty() {
            return;
        }
        let mut lits = Vec::with_capacity(forbidden.len());
        let mut true_count = 0_usize;
        let mut false_count = 0_usize;
        let mut open_count = 0_usize;
        self.nogoods.nogood_stamp = self.nogoods.nogood_stamp.wrapping_add(1);
        if self.nogoods.nogood_stamp == 0 {
            self.nogoods.nogood_seen.fill(0);
            self.nogoods.nogood_stamp = 1;
        }
        let stamp = self.nogoods.nogood_stamp;

        for &(col, bad_val) in forbidden {
            if col >= self.trail.lit_state.len() || (bad_val != 0 && bad_val != 1) {
                return;
            }
            match self.nogoods.nogood_seen.get_mut(col) {
                Some(seen) if *seen == stamp => continue,
                Some(seen) => *seen = stamp,
                None => {
                    if lits.iter().any(|l: &tracker::ClauseLit| l.col == col) {
                        continue;
                    }
                }
            }
            let true_val = 1 - bad_val;
            lits.push(tracker::ClauseLit { col, true_val });
            match self.trail.lit_state.get(col).copied().flatten() {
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
        let nid = self.nogoods.nogoods.len();
        for &lit in &lits {
            if let Some(list) = self.nogoods.col_to_nogoods.get_mut(lit.col) {
                list.push((nid, lit.true_val));
            }
        }
        self.nogoods.nogoods.push(tracker::Clause {
            min_true: 1,
            max_true: lits.len(),
            lits,
            true_count,
            false_count,
            open_count,
        });
        self.nogoods.in_unit_nogood_queue.push(false);
        self.push_unit_nogood_if_due(nid);
    }

    pub(super) fn uncovered_hub_span(&self, hub_col: usize) -> usize {
        let Some(cover_cids) = self.hubs.hub_cover_clauses.get(hub_col) else {
            return 0;
        };
        cover_cids
            .iter()
            .filter(|&&cid| {
                self.graph
                    .clauses
                    .get(cid)
                    .is_some_and(|cl| cl.true_count < cl.min_true)
                    && self.hubs.hub_cover_count.get(cid).copied().unwrap_or(0) == 0
            })
            .count()
    }

    pub(super) fn find_unit_nogood(&mut self) -> Option<(usize, i64)> {
        while let Some(&nid) = self.nogoods.unit_nogood_queue.last() {
            if let Some(ng) = self.nogoods.nogoods.get(nid)
                && ng.true_count == 0
                && ng.open_count == 1
                && let Some(unit) = ng.lits.iter().find(|lit| {
                    self.trail
                        .lit_state
                        .get(lit.col)
                        .copied()
                        .flatten()
                        .is_none()
                })
            {
                return Some((unit.col, unit.true_val));
            }
            let _ = self.nogoods.unit_nogood_queue.pop();
            if let Some(flag) = self.nogoods.in_unit_nogood_queue.get_mut(nid) {
                *flag = false;
            }
        }
        None
    }

    pub(super) fn open_packing_pressure(&self, skip_cid: usize, col: usize, val: i64) -> usize {
        let mut pressure = 0_usize;
        if let Some(incidents) = self.graph.col_to_clauses.get(col) {
            for &(other_cid, true_val) in incidents {
                if other_cid == skip_cid {
                    continue;
                }
                let Some(cl) = self.graph.clauses.get(other_cid) else {
                    continue;
                };
                if cl.needs_branch() && cl.min_true == 0 && val == true_val {
                    pressure = pressure.saturating_add(1);
                }
            }
        }
        pressure
    }
}

fn extract_unit_binary_clause(
    cols: &[model::ColumnSpec],
    terms: &[model::CsrTerm],
    range: domain::Range,
) -> Option<tracker::Clause> {
    let mut lits = Vec::with_capacity(terms.len());
    let mut neg_count: i128 = 0;

    for term in terms {
        let spec = cols.get(term.column.slot())?;
        if !spec.binary {
            return None;
        }
        if term.coeff == 1 {
            lits.push(tracker::ClauseLit {
                col: term.column.slot(),
                true_val: 1,
            });
        } else if term.coeff == -1 {
            lits.push(tracker::ClauseLit {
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

    Some(tracker::Clause {
        min_true,
        max_true,
        lits,
        true_count: 0,
        false_count: 0,
        open_count,
    })
}
