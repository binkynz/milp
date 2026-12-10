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

use crate::heur::verify;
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
            max_backtracks: 64,
            max_restarts: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClauseKind {
    Cover,
    Packing,
    Partition,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ClauseLit {
    col: usize,
    true_val: i64,
}

#[derive(Clone, Debug)]
struct Clause {
    kind: ClauseKind,
    lits: Vec<ClauseLit>,
    true_count: usize,
    false_count: usize,
    open_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct UndoEntry {
    clause_idx: usize,
    prev_true: usize,
    prev_false: usize,
    prev_open: usize,
}

struct ClauseTracker {
    clauses: Vec<Clause>,
    col_to_clauses: Vec<Vec<(usize, i64)>>,
    open_heap: BinaryHeap<Reverse<(usize, usize)>>,
    lit_state: Vec<Option<i64>>,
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
            let kind = match clq.sense {
                structure::CliqueSense::AtMostOne => ClauseKind::Packing,
                structure::CliqueSense::ExactlyOne => ClauseKind::Partition,
            };
            let cid = clauses.len();
            for &lit in &lits {
                if let Some(list) = col_to_clauses.get_mut(lit.col) {
                    list.push((cid, lit.true_val));
                }
            }
            clauses.push(Clause {
                kind,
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
            if members.len() < 2 || card.rhs != 1 {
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
            let kind = match card.sense {
                problem::constraint::CardinalitySense::AtMost => ClauseKind::Packing,
                problem::constraint::CardinalitySense::AtLeast => ClauseKind::Cover,
                problem::constraint::CardinalitySense::Equal => ClauseKind::Partition,
            };
            let cid = clauses.len();
            for &lit in &lits {
                if let Some(list) = col_to_clauses.get_mut(lit.col) {
                    list.push((cid, lit.true_val));
                }
            }
            clauses.push(Clause {
                kind,
                lits,
                true_count: 0,
                false_count: 0,
                open_count,
            });
        }

        let mut open_heap = BinaryHeap::with_capacity(clauses.len());
        for (cid, cl) in clauses.iter().enumerate() {
            open_heap.push(Reverse((cl.open_count, cid)));
        }

        Some(Self {
            clauses,
            col_to_clauses,
            open_heap,
            lit_state: vec![None; ncols],
            undo_log: Vec::new(),
            synced_entries: 0,
        })
    }

    fn undo_mark(&self) -> usize {
        self.undo_log.len()
    }

    fn rollback_to_undo(&mut self, mark: usize, trail_len: usize) {
        while self.undo_log.len() > mark {
            if let Some(entry) = self.undo_log.pop()
                && let Some(cl) = self.clauses.get_mut(entry.clause_idx)
            {
                cl.true_count = entry.prev_true;
                cl.false_count = entry.prev_false;
                cl.open_count = entry.prev_open;
                if cl.open_count > 0 {
                    self.open_heap
                        .push(Reverse((cl.open_count, entry.clause_idx)));
                }
            }
        }
        for state in &mut self.lit_state {
            // Re-synced lazily on next sync_from_trail after trail rollback.
            let _ = state;
        }
        self.synced_entries = trail_len;
    }

    fn reset_states_from_trail(&mut self, trail_state: &trail::Trail) {
        self.lit_state.fill(None);
        for cl in &mut self.clauses {
            cl.true_count = 0;
            cl.false_count = 0;
            cl.open_count = cl.lits.len();
        }
        self.open_heap.clear();
        for (cid, cl) in self.clauses.iter().enumerate() {
            self.open_heap.push(Reverse((cl.open_count, cid)));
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
            let conflict = match cl.kind {
                ClauseKind::Cover => cl.true_count == 0 && cl.open_count == 0,
                ClauseKind::Packing => cl.true_count > 1,
                ClauseKind::Partition => {
                    cl.true_count > 1 || (cl.true_count == 0 && cl.open_count == 0)
                }
            };
            if conflict {
                return false;
            }
            if cl.open_count > 0 {
                self.open_heap.push(Reverse((cl.open_count, cid)));
            }
        }

        true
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
        while let Some(Reverse((expected_open, cid))) = self.open_heap.pop() {
            if frame.is_expired() {
                return None;
            }
            frame.record(clock::CounterFamily::Polish, 1);
            let Some(cl) = self.clauses.get(cid) else {
                continue;
            };
            if cl.open_count == 0 || cl.open_count != expected_open {
                continue;
            }
            let needs_branch = match cl.kind {
                ClauseKind::Cover | ClauseKind::Partition => cl.true_count == 0,
                ClauseKind::Packing => cl.true_count == 0 && cl.open_count >= 1,
            };
            if needs_branch {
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

    let kind = match (shifted_lo, shifted_hi) {
        (Some(1), Some(1)) => ClauseKind::Partition,
        (Some(1), _) if shifted_hi.is_none_or(|h| h >= i128::try_from(lits.len()).unwrap_or(1)) => {
            ClauseKind::Cover
        }
        (_, Some(1)) if shifted_lo.is_none_or(|l| l <= 0) => ClauseKind::Packing,
        _ => return None,
    };

    let open_count = lits.len();

    Some(Clause {
        kind,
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
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    let level_id = km
        .levels()
        .first()
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let mut best: Option<heur::PrimalCandidate> = None;
    let passes = cfg.max_restarts.max(1);

    for restart in 0..passes {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        let mut cur_trail = trail::Trail::from_model(km);
        match prop.propagate(&mut cur_trail, st, level_id, None, clock) {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::Conflict { .. }
            | propagation::PropagateOutcome::BudgetExpired { .. } => break,
        }
        tracker.reset_states_from_trail(&cur_trail);

        let mut state = DfsState {
            tracker: &mut tracker,
            cur_trail: &mut cur_trail,
            prop: &mut prop,
            backtracks_left: cfg.max_backtracks.max(1),
        };
        let dfs_ctx = DfsContext {
            km,
            st,
            level_id,
            obj_coeffs: &obj_coeffs,
            restart,
            cancel,
        };
        let solved = dfs_clauses(&dfs_ctx, &mut state, clock);

        if !solved {
            continue;
        }

        let mut vals = vec![0_i64; ncols];
        for (idx, spec) in km.columns().iter().enumerate() {
            let Some(cbox) = cur_trail.box_of(spec.id) else {
                continue;
            };
            let obj_c = obj_coeffs.get(idx).copied().unwrap_or(0);
            if let Some(target) = vals.get_mut(idx) {
                *target = verify::initial_integer_seed_in_box(&cbox, obj_c, st.locks.get(spec.id));
            }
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
}

struct DfsFrame {
    trail_mark: trail::TrailMark,
    undo_mark: usize,
    alt: Option<(usize, i64)>,
}

fn try_push_branch(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    col_idx: usize,
    val: i64,
    clock: &mut clock::DetClock,
) -> Option<(trail::TrailMark, usize)> {
    let col_spec = ctx.km.columns().get(col_idx)?;
    let trail_mark = state.cur_trail.mark();
    let undo_mark = state.tracker.undo_mark();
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
        return Some((trail_mark, undo_mark));
    }

    state.cur_trail.rollback_to(trail_mark);
    state.prop.sync_from_trail(state.cur_trail);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
    state.tracker.reset_states_from_trail(state.cur_trail);
    state.backtracks_left = state.backtracks_left.saturating_sub(1);

    None
}

fn rollback_frame(state: &mut DfsState<'_>, trail_mark: trail::TrailMark, undo_mark: usize) {
    state.cur_trail.rollback_to(trail_mark);
    state.prop.sync_from_trail(state.cur_trail);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
    state.tracker.reset_states_from_trail(state.cur_trail);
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

        let mut descend_pushed = false;
        let next_cid = {
            let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
            let synced = state.tracker.sync_from_trail(state.cur_trail, &mut frame);
            let cid = if synced {
                state.tracker.next_open_clause(&mut frame)
            } else {
                None
            };
            let _ = frame.finish();
            if !synced {
                None
            } else if cid.is_none() {
                return true;
            } else {
                cid
            }
        };

        if let Some(cid) = next_cid {
            let Some(cl) = state.tracker.clauses.get(cid) else {
                return true;
            };

            let mut branch_lits: Vec<(i64, usize, i64)> = cl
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

                    Some((cost_score, lit.col, lit.true_val))
                })
                .collect();

            if branch_lits.is_empty() {
                if cl.kind == ClauseKind::Packing {
                    return true;
                }
            } else {
                branch_lits.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                let first = branch_lits.first().copied().map(|(_, c, v)| (c, v));
                let second = first.map(|(col, true_val)| (col, if true_val == 1 { 0 } else { 1 }));

                let candidates = [first, second];
                for (pos, cand) in candidates.into_iter().enumerate() {
                    let Some((col_idx, val)) = cand else {
                        continue;
                    };
                    if state.backtracks_left == 0 || clock.is_frame_expired() {
                        return false;
                    }
                    if let Some((trail_mark, undo_mark)) =
                        try_push_branch(ctx, state, col_idx, val, clock)
                    {
                        let alt = if pos == 0 { second } else { None };
                        stack.push(DfsFrame {
                            trail_mark,
                            undo_mark,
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

        while let Some(frame) = stack.pop() {
            rollback_frame(state, frame.trail_mark, frame.undo_mark);
            if let Some((alt_col, alt_val)) = frame.alt {
                if state.backtracks_left == 0 || clock.is_frame_expired() {
                    return false;
                }
                if let Some((trail_mark, undo_mark)) =
                    try_push_branch(ctx, state, alt_col, alt_val, clock)
                {
                    stack.push(DfsFrame {
                        trail_mark,
                        undo_mark,
                        alt: None,
                    });
                    continue 'dfs;
                }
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
}
