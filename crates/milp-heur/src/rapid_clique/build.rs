//! Construction and nogood/hub query helpers for [`super::tracker::ClauseTracker`].

use std::collections::BinaryHeap;

use milp_core::{clock, domain, problem};
use milp_model::kernel::{model, structure};

use super::{clauses, tracker};
use crate::verify;

/// Preferred hub of a guard column: the guard value that needs it, the hub, and its enabling value.
type GuardHub = Option<(i64, usize, i64)>;

/// Collects every binary row, clique and cardinality as clauses; `None` on an expired frame.
fn collect_clauses(
    km: &model::Model,
    st: &structure::Structure,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<clauses::ClauseSet> {
    let cols = km.columns();
    let mut set = clauses::ClauseSet::default();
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
        push_unit_binary_clause(cols, terms, row.range, &mut set);
    }
    push_clique_clauses(km.num_cols(), st, &mut set, frame)?;
    push_cardinality_clauses(km, &mut set, frame)?;

    Some(set)
}

fn push_clique_clauses(
    ncols: usize,
    st: &structure::Structure,
    set: &mut clauses::ClauseSet,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<()> {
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
        let start = set.lits.len();
        for m in &clq.members {
            let col = m.column.slot();
            if col < ncols {
                set.lits.push(clauses::ClauseLit {
                    col,
                    true_val: match m.polarity {
                        structure::BinaryPolarity::One => 1,
                        structure::BinaryPolarity::Zero => 0,
                    },
                });
            }
        }
        if set.lits.len().saturating_sub(start) < 2 {
            set.lits.truncate(start);
            continue;
        }
        let min_true = match clq.sense {
            structure::CliqueSense::AtMostOne => 0,
            structure::CliqueSense::ExactlyOne => 1,
        };
        set.seal(start, min_true, 1);
    }

    Some(())
}

fn push_cardinality_clauses(
    km: &model::Model,
    set: &mut clauses::ClauseSet,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<()> {
    let ncols = km.num_cols();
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
        let start = set.lits.len();
        set.lits.extend(
            members
                .iter()
                .filter(|c| c.slot() < ncols)
                .map(|c| clauses::ClauseLit {
                    col: c.slot(),
                    true_val: 1,
                }),
        );
        let open_count = set.lits.len().saturating_sub(start);
        if open_count < 2 {
            set.lits.truncate(start);
            continue;
        }
        let rhs = usize::try_from(card.rhs).unwrap_or(usize::MAX);
        let (min_true, max_true) = match card.sense {
            problem::constraint::CardinalitySense::AtMost => (0, rhs.min(open_count)),
            problem::constraint::CardinalitySense::AtLeast => (rhs, open_count),
            problem::constraint::CardinalitySense::Equal => (rhs, rhs),
        };
        if min_true == 0 && max_true >= open_count {
            set.lits.truncate(start);
            continue;
        }
        set.seal(start, min_true, max_true);
    }

    Some(())
}

/// Static column scores that order branching literals.
struct ColumnScores {
    /// Clauses the column appears in.
    total_deg: Vec<usize>,
    /// [`Self::total_deg`] plus that of every partner in a two-literal clause.
    couple_deg: Vec<usize>,
    /// Weight of the covering clauses the column or such a partner appears in.
    span: Vec<usize>,
}

impl ColumnScores {
    fn build(set: &clauses::ClauseSet, incidence: &clauses::Incidence, ncols: usize) -> Self {
        let total_deg: Vec<usize> = (0..ncols).map(|col| incidence.degree(col)).collect();
        let mut couple_deg = total_deg.clone();
        let mut direct_span = vec![0_usize; ncols];
        for cl in &set.clauses {
            if cl.min_true > 0 {
                let row_wt = 1_000_usize.checked_div(cl.len().max(1)).unwrap_or(1);
                for &lit in set.lits_of(cl) {
                    if let Some(slot) = direct_span.get_mut(lit.col) {
                        *slot = slot.saturating_add(row_wt);
                    }
                }
            }
        }
        let mut span = direct_span.clone();
        for cl in &set.clauses {
            if let &[a, b] = set.lits_of(cl) {
                add_partner_score(&mut couple_deg, &total_deg, a.col, b.col);
                add_partner_score(&mut span, &direct_span, a.col, b.col);
            }
        }

        Self {
            total_deg,
            couple_deg,
            span,
        }
    }

    /// Static tie-break score of each clause: the scores of its columns, summed.
    fn clause_ties(&self, set: &clauses::ClauseSet) -> Vec<usize> {
        let column_score = |col: usize| {
            self.span
                .get(col)
                .copied()
                .unwrap_or(0)
                .saturating_add(self.couple_deg.get(col).copied().unwrap_or(0))
        };
        set.clauses
            .iter()
            .map(|cl| {
                set.lits_of(cl)
                    .iter()
                    .map(|l| column_score(l.col))
                    .fold(0_usize, usize::saturating_add)
            })
            .collect()
    }
}

/// Adds the `base` score of each column of a pair to the `total` of the other.
fn add_partner_score(total: &mut [usize], base: &[usize], a: usize, b: usize) {
    for (col, partner) in [(a, b), (b, a)] {
        if let Some(slot) = total.get_mut(col) {
            *slot = slot.saturating_add(base.get(partner).copied().unwrap_or(0));
        }
    }
}

/// Picks for each guard column the best-connected hub that one of its values requires.
struct GuardHubs<'a> {
    scores: &'a ColumnScores,
    hub_of: Vec<GuardHub>,
    best_deg: Vec<usize>,
}

impl<'a> GuardHubs<'a> {
    fn new(scores: &'a ColumnScores, ncols: usize) -> Self {
        Self {
            scores,
            hub_of: vec![None; ncols],
            best_deg: vec![0; ncols],
        }
    }

    /// Offers `b_col = b_req` as the hub that `a_col = a_trig` requires.
    fn register(&mut self, a_col: usize, a_trig: i64, b_col: usize, b_req: i64) {
        let total_deg = &self.scores.total_deg;
        let deg_a = total_deg.get(a_col).copied().unwrap_or(0);
        let deg_b = total_deg.get(b_col).copied().unwrap_or(0);
        let cdeg_b = self.scores.couple_deg.get(b_col).copied().unwrap_or(0);
        if deg_b > deg_a
            && cdeg_b > self.best_deg.get(a_col).copied().unwrap_or(0)
            && let Some(best_deg) = self.best_deg.get_mut(a_col)
            && let Some(slot) = self.hub_of.get_mut(a_col)
        {
            *best_deg = cdeg_b;
            *slot = Some((a_trig, b_col, b_req));
        }
    }

    /// Registers both directions of every two-member clique; `None` on an expired frame.
    fn register_cliques(
        &mut self,
        st: &structure::Structure,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        let ncols = self.hub_of.len();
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
            self.register(c0, t0, c1, 1 - t1);
            self.register(c1, t1, c0, 1 - t0);
        }
        if clq_ops > 0 {
            frame.record(clock::CounterFamily::Detection, clq_ops);
        }

        Some(())
    }

    /// Registers every implication between binaries; `None` on an expired frame.
    fn register_implications(
        &mut self,
        km: &model::Model,
        st: &structure::Structure,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<()> {
        let (ncols, cols) = (self.hub_of.len(), km.columns());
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
            if let (Some(a_trig), Some(b_req)) = (
                verify::binary_literal_value(edge.trigger),
                verify::binary_literal_value(edge.implied),
            ) {
                self.register(c_a, a_trig, c_b, b_req);
            }
        }
        if edge_ops > 0 {
            frame.record(clock::CounterFamily::Detection, edge_ops);
        }

        Some(())
    }
}

/// Lists for each hub the covering clauses its guards could satisfy, with the hub value that
/// enables them. A hub without such clauses has no enabling value.
fn hub_covers(
    col_guard_hub: &[GuardHub],
    set: &clauses::ClauseSet,
    incidence: &clauses::Incidence,
    frame: &mut clock::ClockFrame<'_>,
) -> (Vec<Option<i64>>, Vec<Vec<usize>>) {
    let ncols = col_guard_hub.len();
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
        if let Some(target_list) = hub_cover_clauses.get_mut(hub_col) {
            for &(cid, lit_tv) in incidence.of(col) {
                if lit_tv == trig_val && set.get(cid).is_some_and(|c| c.min_true > 0) {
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

    (hub_enable_val, hub_cover_clauses)
}

impl tracker::ClauseTracker {
    pub(super) fn build(
        km: &model::Model,
        st: &structure::Structure,
        frame: &mut clock::ClockFrame<'_>,
    ) -> Option<Self> {
        let ncols = km.num_cols();
        let set = collect_clauses(km, st, frame)?;
        frame.record(
            clock::CounterFamily::Detection,
            u64::try_from(
                set.len()
                    .saturating_mul(2)
                    .saturating_add(ncols)
                    .div_ceil(8)
                    .max(1),
            )
            .unwrap_or(1),
        );
        let incidence = clauses::Incidence::build(&set, ncols);
        let scores = ColumnScores::build(&set, &incidence, ncols);
        let mut guards = GuardHubs::new(&scores, ncols);
        guards.register_cliques(st, frame)?;
        guards.register_implications(km, st, frame)?;
        let col_guard_hub = guards.hub_of;
        let (hub_enable_val, hub_cover_clauses) =
            hub_covers(&col_guard_hub, &set, &incidence, frame);

        let order = clauses::ClauseOrder::build(&scores.clause_ties(&set))?;
        let open_queue = clauses::OpenQueue::build(&set, &order);
        let num_clauses = set.len();
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(num_clauses.div_ceil(8).max(1)).unwrap_or(1),
        );
        Some(Self {
            graph: tracker::ClauseGraph {
                clauses: set,
                order,
                incidence,
                col_total_deg: scores.total_deg,
                col_couple_deg: scores.couple_deg,
                col_span_score: scores.span,
                open_queue,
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
                nogoods: clauses::ClauseSet::default(),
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
        let start = self.nogoods.nogoods.lits.len();
        let mut true_count = 0_usize;
        let mut open_count = 0_usize;
        self.nogoods.nogood_stamp = self.nogoods.nogood_stamp.wrapping_add(1);
        if self.nogoods.nogood_stamp == 0 {
            self.nogoods.nogood_seen.fill(0);
            self.nogoods.nogood_stamp = 1;
        }
        let stamp = self.nogoods.nogood_stamp;

        for &(col, bad_val) in forbidden {
            if col >= self.trail.lit_state.len() || (bad_val != 0 && bad_val != 1) {
                self.nogoods.nogoods.lits.truncate(start);
                return;
            }
            match self.nogoods.nogood_seen.get_mut(col) {
                Some(seen) if *seen == stamp => continue,
                Some(seen) => *seen = stamp,
                None => {
                    if added(&self.nogoods.nogoods, start)
                        .iter()
                        .any(|l| l.col == col)
                    {
                        continue;
                    }
                }
            }
            let true_val = 1 - bad_val;
            self.nogoods
                .nogoods
                .lits
                .push(clauses::ClauseLit { col, true_val });
            match self.trail.lit_state.get(col).copied().flatten() {
                Some(v) if v == true_val => true_count = true_count.saturating_add(1),
                Some(_) => {}
                None => open_count = open_count.saturating_add(1),
            }
        }
        let len = self.nogoods.nogoods.lits.len().saturating_sub(start);
        if len == 0 {
            return;
        }
        frame.record(
            clock::CounterFamily::Polish,
            u64::try_from(len.div_ceil(8).max(1)).unwrap_or(1),
        );
        let nid = self.nogoods.nogoods.len();
        for lit in added(&self.nogoods.nogoods, start) {
            if let Some(list) = self.nogoods.col_to_nogoods.get_mut(lit.col) {
                list.push((nid, lit.true_val));
            }
        }
        self.nogoods.nogoods.seal(start, 1, len);
        if let Some(ng) = self.nogoods.nogoods.clauses.last_mut() {
            ng.true_count = true_count;
            ng.open_count = open_count;
        }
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
                && let Some(unit) = self.nogoods.nogoods.lits_of(ng).iter().find(|lit| {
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
        for &(other_cid, true_val) in self.graph.incidence.of(col) {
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
        pressure
    }
}

/// Literals pushed to `set`'s pool since `start`.
fn added(set: &clauses::ClauseSet, start: usize) -> &[clauses::ClauseLit] {
    set.lits.get(start..).unwrap_or(&[])
}

/// Appends a unit-coefficient binary row as a clause unless it is a clique (those
/// come from the clique table), redundant, or not expressible as a true-literal count.
fn push_unit_binary_clause(
    cols: &[model::ColumnSpec],
    terms: &[model::CsrTerm],
    range: domain::Range,
    set: &mut clauses::ClauseSet,
) {
    let start = set.lits.len();
    match push_unit_literals(cols, terms, range, &mut set.lits) {
        Some((min_true, max_true)) if max_true > 1 => set.seal(start, min_true, max_true),
        _ => set.lits.truncate(start),
    }
}

/// Pushes the row's literals and returns its `(min_true, max_true)` range. A `None`
/// leaves a partial row in `lits` for the caller to drop.
fn push_unit_literals(
    cols: &[model::ColumnSpec],
    terms: &[model::CsrTerm],
    range: domain::Range,
    lits: &mut Vec<clauses::ClauseLit>,
) -> Option<(usize, usize)> {
    let mut neg_count: i128 = 0;

    for term in terms {
        let col = term.column.slot();
        if !cols.get(col)?.binary {
            return None;
        }
        let true_val = match term.coeff {
            1 => 1,
            -1 => {
                neg_count = neg_count.saturating_add(1);
                0
            }
            _ => return None,
        };
        lits.push(clauses::ClauseLit { col, true_val });
    }

    let (lo, hi) = range.bounds();
    let shifted_lo = lo.map(|v| i128::from(v) + neg_count);
    let shifted_hi = hi.map(|v| i128::from(v) + neg_count);
    let open_count = terms.len();

    let min_true = match shifted_lo {
        Some(l) if l > 0 => usize::try_from(l).ok()?,
        _ => 0,
    };
    let max_true = match shifted_hi {
        Some(h) if h < 0 => return None,
        Some(h) => usize::try_from(h).unwrap_or(open_count).min(open_count),
        None => open_count,
    };

    (min_true <= max_true && (min_true > 0 || max_true < open_count))
        .then_some((min_true, max_true))
}
