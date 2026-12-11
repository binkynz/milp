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

/// Tuning parameters controlling [`run_rapid_clique`] DFS depth and restart count.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RapidCliqueConfig {
    /// Maximum DFS branch backtracks before returning best effort.
    pub max_backtracks: usize,
    /// Maximum objective-polarity restart passes attempted within budget.
    pub max_restarts: usize,
}

impl Default for RapidCliqueConfig {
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
    nogoods: Vec<Clause>,
    col_to_nogoods: Vec<Vec<(usize, i64)>>,
    open_heap: BinaryHeap<Reverse<HeapKey>>,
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
            if let Some(cl) = extract_unit_binary_clause(cols, terms, row.range) {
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

        let col_total_deg: Vec<usize> = col_to_clauses.iter().map(Vec::len).collect();
        let mut col_couple_deg = col_total_deg.clone();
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
            }
        }
        let clause_tie_inv: Vec<usize> = clauses
            .iter()
            .map(|cl| {
                let sum_deg: usize = cl
                    .lits
                    .iter()
                    .map(|l| col_couple_deg.get(l.col).copied().unwrap_or(0))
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

        Some(Self {
            clauses,
            clause_tie_inv,
            col_to_clauses,
            col_total_deg,
            col_couple_deg,
            nogoods: Vec::new(),
            col_to_nogoods: vec![Vec::new(); ncols],
            open_heap,
            lit_state: vec![None; ncols],
            lit_undo: Vec::new(),
            undo_log: Vec::new(),
            synced_entries: 0,
        })
    }

    fn undo_mark(&self) -> (usize, usize) {
        (self.undo_log.len(), self.lit_undo.len())
    }

    fn rollback_to_undo(&mut self, mark: (usize, usize), trail_len: usize) {
        let (clause_mark, lit_mark) = mark;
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
                    for &(nid, true_val) in ng_list {
                        if let Some(ng) = self.nogoods.get_mut(nid) {
                            ng.open_count = ng.open_count.saturating_add(1);
                            if prev_val == true_val {
                                ng.true_count = ng.true_count.saturating_sub(1);
                            } else {
                                ng.false_count = ng.false_count.saturating_sub(1);
                            }
                        }
                    }
                }
            }
        }
        self.synced_entries = trail_len;
    }

    fn reset_states_from_trail(&mut self, trail_state: &trail::Trail) {
        self.lit_state.fill(None);
        self.lit_undo.clear();
        for cl in &mut self.clauses {
            cl.true_count = 0;
            cl.false_count = 0;
            cl.open_count = cl.lits.len();
        }
        for ng in &mut self.nogoods {
            ng.true_count = 0;
            ng.false_count = 0;
            ng.open_count = ng.lits.len();
        }
        self.open_heap.clear();
        for (cid, cl) in self.clauses.iter().enumerate() {
            if cl.needs_branch() {
                let tie = self.clause_tie_inv.get(cid).copied().unwrap_or(usize::MAX);
                self.open_heap.push(Reverse((cl.heap_priority(), tie, cid)));
            }
        }
        self.undo_log.clear();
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

    fn assign_col(&mut self, col: usize, val: i64) -> bool {
        if let Some(prev) = self.lit_state.get(col).copied().flatten() {
            return prev == val;
        }
        if let Some(slot) = self.lit_state.get_mut(col) {
            *slot = Some(val);
            self.lit_undo.push(col);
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

        if let Some(ng_list) = self.col_to_nogoods.get(col) {
            for &(nid, true_val) in ng_list {
                if let Some(ng) = self.nogoods.get_mut(nid) {
                    ng.open_count = ng.open_count.saturating_sub(1);
                    if val == true_val {
                        ng.true_count = ng.true_count.saturating_add(1);
                    } else {
                        ng.false_count = ng.false_count.saturating_add(1);
                    }
                    if ng.is_conflict() {
                        return false;
                    }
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

        for &(col, bad_val) in forbidden {
            if col >= self.lit_state.len() || (bad_val != 0 && bad_val != 1) {
                return;
            }
            if lits.iter().any(|l: &ClauseLit| l.col == col) {
                continue;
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
    }

    fn find_unit_nogood(&self) -> Option<(usize, i64)> {
        for ng in &self.nogoods {
            if ng.true_count == 0 && ng.open_count == 1 {
                for lit in &ng.lits {
                    if self.lit_state.get(lit.col).copied().flatten().is_none() {
                        return Some((lit.col, lit.true_val));
                    }
                }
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
            self.reset_states_from_trail(trail_state);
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

    fn next_open_clause(&mut self, frame: &mut clock::ClockFrame<'_>) -> Option<usize> {
        while let Some(Reverse((expected_prio, _, cid))) = self.open_heap.pop() {
            if frame.is_expired() {
                return None;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let Some(cl) = self.clauses.get(cid) else {
                continue;
            };
            if cl.open_count == 0 || cl.heap_priority() != expected_prio {
                continue;
            }
            if cl.needs_branch() {
                return Some(cid);
            }
        }

        None
    }
}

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
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(None);
    }

    let slot = heur::ledger::RuleFamily::RapidClique.slot();
    let owned_st;
    let st = match st_opt {
        Some(existing) => existing,
        None => {
            owned_st = structure::Structure::extract_from_model(km, clock);
            if clock.is_frame_expired() {
                return Ok(None);
            }
            &owned_st
        }
    };

    let ncols = km.num_cols();
    if ncols == 0 {
        return Ok(None);
    }

    let mut tracker = {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let Some(t) = ClauseTracker::build(km, st, &mut frame) else {
            let _ = frame.finish();
            return Ok(None);
        };
        let _ = frame.finish();
        t
    };

    if tracker.clauses.is_empty() {
        return Ok(None);
    }

    let obj_coeffs = verify::objective_coeffs_i64(km);
    let km_arc = Arc::new(km.clone());
    let mut base_prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let mut base_trail = trail::Trail::from_model(km);
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    match base_prop.propagate(&mut base_trail, st, level_id, None, clock) {
        propagation::PropagateOutcome::Consistent { .. } => {}
        propagation::PropagateOutcome::Conflict { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => return Ok(None),
    }

    let mut prop = base_prop;
    let base_prop_mark = prop.mark();
    let mut best: Option<heur::PrimalCandidate> = None;
    let passes = cfg.max_restarts.max(1);

    for restart in 0..passes {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut cur_trail = base_trail.clone();
        prop.rollback_to(base_prop_mark, &cur_trail);
        tracker.reset_states_from_trail(&cur_trail);

        let mut best_partial: Option<(usize, Vec<trail::ColBox>)> = None;
        let dfs_cap_sub = u64::try_from(km.total_nnz().max(1))
            .unwrap_or(1)
            .saturating_mul(4_096)
            .max(4_194_304);
        let mut state = DfsState {
            tracker: &mut tracker,
            cur_trail: &mut cur_trail,
            prop: &mut prop,
            backtracks_left: cfg.max_backtracks.max(1),
            best_partial: &mut best_partial,
        };
        let dfs_ctx = DfsContext {
            km,
            st,
            level_id,
            obj_coeffs: &obj_coeffs,
            restart,
            cancel,
        };
        let solved = {
            let mut dfs_frame = clock.push_frame_sub_ticks(dfs_cap_sub);
            let ok = dfs_clauses(&dfs_ctx, &mut state, dfs_frame.clock_mut());
            let _ = dfs_frame.finish();
            ok
        };

        let eval_boxes = if solved {
            cur_trail.boxes().to_vec()
        } else if let Some((_, partial_boxes)) = best_partial {
            partial_boxes
        } else {
            continue;
        };

        let mut vals = vec![0_i64; ncols];
        for (idx, spec) in km.columns().iter().enumerate() {
            let Some(cbox) = eval_boxes.get(idx) else {
                continue;
            };
            let obj_c = obj_coeffs.get(idx).copied().unwrap_or(0);
            if let Some(target) = vals.get_mut(idx) {
                *target = verify::initial_integer_seed_in_box(cbox, obj_c, st.locks.get(spec.id));
            }
        }

        if !solved && !clock.is_frame_expired() && !clock::CancelToken::any_cancelled(cancel) {
            let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            if let Some(mut inc) =
                row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
                && !inc.is_all_satisfied()
            {
                let _ = interval_sweep::sweep_in_place(
                    km,
                    &eval_boxes,
                    &mut vals,
                    &mut inc,
                    &obj_coeffs,
                    2,
                    &mut frame,
                );
            }
            let _ = frame.finish();
        }

        if let Some(cand) = verify::complete_and_verify_i64(
            km,
            &vals,
            lp_policy,
            heur::CandidateSource::Rounding,
            slot,
            cancel,
            clock,
        )? {
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                best = Some(cand);
            }
            if solved && obj_coeffs.iter().all(|&c| c == 0) && best.is_some() {
                break;
            }
        }
    }

    Ok(best)
}

struct DfsContext<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    obj_coeffs: &'a [i64],
    restart: usize,
    cancel: Option<&'a clock::CancelToken>,
}

struct DfsState<'a> {
    tracker: &'a mut ClauseTracker,
    cur_trail: &'a mut trail::Trail,
    prop: &'a mut propagation::Propagation,
    backtracks_left: usize,
    best_partial: &'a mut Option<(usize, Vec<trail::ColBox>)>,
}

struct DfsFrame {
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize),
    prop_mark: usize,
    decision: (usize, i64),
    alt: Option<(usize, i64)>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BranchLitKey {
    cost_score: i64,
    packing_pressure: usize,
    couple_deg_inv: usize,
    total_deg_inv: usize,
    col: usize,
    true_val: i64,
}

fn try_push_branch(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    col_idx: usize,
    val: i64,
    clock: &mut clock::DetClock,
) -> Option<(trail::TrailMark, (usize, usize), usize)> {
    let col_spec = ctx.km.columns().get(col_idx)?;
    let trail_mark = state.cur_trail.mark();
    let undo_mark = state.tracker.undo_mark();
    let prop_mark = state.prop.mark();
    let side = if val == 1 {
        domain::Side::Lower
    } else {
        domain::Side::Upper
    };
    let lit = trail::Literal {
        column: col_spec.id,
        side,
        value: val,
    };
    if state.cur_trail.push_decision(lit) != Ok(trail::TightenOutcome::Conflict)
        && matches!(
            state
                .prop
                .propagate(state.cur_trail, ctx.st, ctx.level_id, None, clock),
            propagation::PropagateOutcome::Consistent { .. }
        )
    {
        return Some((trail_mark, undo_mark, prop_mark));
    }

    state.cur_trail.rollback_to(trail_mark);
    state.prop.rollback_to(prop_mark, state.cur_trail);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
    state.backtracks_left = state.backtracks_left.saturating_sub(1);

    None
}

fn rollback_frame(
    state: &mut DfsState<'_>,
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize),
    prop_mark: usize,
) {
    state.cur_trail.rollback_to(trail_mark);
    state.prop.rollback_to(prop_mark, state.cur_trail);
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
            .is_none_or(|(prev_cnt, _)| fixed_here > *prev_cnt)
        {
            *state.best_partial = Some((fixed_here, state.cur_trail.boxes().to_vec()));
        }

        let mut descend_pushed = false;
        let (synced, unit_nogood, next_cid) = {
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
            return true;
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

                    Some(BranchLitKey {
                        cost_score,
                        packing_pressure,
                        couple_deg_inv: usize::MAX.saturating_sub(couple_deg),
                        total_deg_inv: usize::MAX.saturating_sub(total_deg),
                        col: lit.col,
                        true_val: lit.true_val,
                    })
                })
                .collect();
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
                    let f = branch_lits.first().copied().map(|k| (k.col, k.true_val));
                    let s = f.map(|(col, true_val)| (col, if true_val == 1 { 0 } else { 1 }));
                    (f, s)
                } else {
                    let best_lit = branch_lits.first().copied();
                    let prefer_true = best_lit.is_some_and(|k| k.cost_score < 0);
                    let f = best_lit.map(|k| {
                        let fv = if k.true_val == 1 { 0 } else { 1 };
                        (k.col, if prefer_true { k.true_val } else { fv })
                    });
                    let s = best_lit.map(|k| {
                        let fv = if k.true_val == 1 { 0 } else { 1 };
                        (k.col, if prefer_true { fv } else { k.true_val })
                    });
                    (f, s)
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
    use milp_core::{clock, problem};

    use crate::kernel::model;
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
}
