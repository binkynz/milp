//! Iterative clause DFS search and incremental partial-assignment snapshot for
//! [`super::run_rapid_clique_in_suite`].

use milp_core::{clock, invariant, problem, util};
use milp_model::kernel::{model, propagation, structure, trail};

use super::tracker;
use crate::{self as heur, adapter_budget, verify};

pub(super) struct DfsContext<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) level_id: problem::objective::LevelId,
    pub(super) active_slot: usize,
    pub(super) obj_coeffs: &'a [i64],
    pub(super) rule: Option<heur::RuleFamily>,
    pub(super) restart: usize,
    pub(super) cancel: Option<&'a clock::CancelToken>,
}

pub(super) struct DfsState<'a> {
    pub(super) tracker: &'a mut tracker::ClauseTracker,
    pub(super) cur_trail: &'a mut trail::Trail,
    pub(super) prop: &'a mut propagation::Propagation,
    pub(super) backtracks_left: usize,
    pub(super) best_partial: &'a mut Option<PartialSnapshot>,
    pub(super) leaf_cand: &'a mut Option<heur::PrimalCandidate>,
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
pub(super) struct PartialSnapshot {
    pub(super) fixed: usize,
    pub(super) boxes: Vec<trail::ColBox>,
    touched: Vec<usize>,
    shared_prefix: usize,
}

impl PartialSnapshot {
    pub(super) fn capture(cur: &trail::Trail) -> Self {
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
        util::sat_u64(self.boxes.len().saturating_add(self.touched.len()))
    }

    /// Records that the trail was rolled back to `len` entries since the last sync.
    pub(super) fn note_rollback(&mut self, len: usize) {
        self.shared_prefix = self.shared_prefix.min(len);
    }

    /// Re-syncs the snapshot with `cur` and returns the number of box slots it
    /// rewrote: the snapshot's entries past the shared prefix plus the trail's.
    pub(super) fn refresh(&mut self, cur: &trail::Trail) -> u64 {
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
        util::sat_u64(rewritten)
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

type BranchMarks = (
    trail::TrailMark,
    (usize, usize, usize),
    propagation::Checkpoint,
);

/// Assigns `col_idx = val` on top of the current state. `Complete(None)` is a refuted branch; a
/// branch the frame cut short is undone too, but costs no backtrack.
fn try_push_branch(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    col_idx: usize,
    val: i64,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<Option<BranchMarks>>, invariant::Error> {
    if ctx.km.columns().get(col_idx).is_none() {
        return Ok(clock::Budgeted::Complete(None));
    }
    let trail_mark = state.cur_trail.mark();
    let undo_mark = state.tracker.undo_mark();
    let prop_mark = state.prop.mark();
    let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
    let res = state
        .tracker
        .assign_and_propagate(ctx.km, col_idx, val, state.cur_trail, &mut frame);
    let _ = frame.finish();
    if matches!(res, Ok(clock::Budgeted::Complete(true))) {
        return Ok(clock::Budgeted::Complete(Some((
            trail_mark, undo_mark, prop_mark,
        ))));
    }
    undo_branch(state, trail_mark, undo_mark, prop_mark, clock);
    let assigned = res?;
    if assigned.is_complete() {
        state.backtracks_left = state.backtracks_left.saturating_sub(1);
    }

    Ok(assigned.map(|_| None))
}

fn undo_branch(
    state: &mut DfsState<'_>,
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize, usize),
    prop_mark: propagation::Checkpoint,
    clock: &mut clock::DetClock,
) {
    state.rollback_trail(trail_mark);
    state.prop.rollback_to(prop_mark);
    state.prop.record_pending_work(clock);
    state
        .tracker
        .rollback_to_undo(undo_mark, state.cur_trail.entries().len());
}

fn rollback_frame(
    state: &mut DfsState<'_>,
    trail_mark: trail::TrailMark,
    undo_mark: (usize, usize, usize),
    prop_mark: propagation::Checkpoint,
    clock: &mut clock::DetClock,
) {
    undo_branch(state, trail_mark, undo_mark, prop_mark, clock);
    state.backtracks_left = state.backtracks_left.saturating_sub(1);
}

/// Searches for an assignment that satisfies every clause, left on the trail when
/// `Complete(true)`; `Complete(false)` means that the search refuted every branch it opened.
///
/// A search cut short learns no nogood from the interrupted branch: nogoods outlive the search and
/// would cut the next restart off from it.
pub(super) fn dfs_clauses(
    ctx: &DfsContext<'_>,
    state: &mut DfsState<'_>,
    clock: &mut clock::DetClock,
) -> Result<clock::Budgeted<bool>, invariant::Error> {
    let mut stack: Vec<DfsFrame> = Vec::new();
    let mut branch_lits: Vec<BranchLitKey> = Vec::new();
    let mut hub_cache: Vec<(usize, usize)> = Vec::new();
    let mut conflict_path: Vec<(usize, i64)> = Vec::new();
    let even_restart = ctx.restart.is_multiple_of(2);
    let cols = ctx.km.columns();

    'dfs: loop {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(ctx.cancel) {
            return Ok(adapter_budget::cut_short(ctx.cancel, None));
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
            let clock::Budgeted::Complete(synced) =
                state.tracker.sync_from_trail(state.cur_trail, &mut frame)
            else {
                return Ok(adapter_budget::cut_short(ctx.cancel, None));
            };
            let unit_ng = if synced {
                state.tracker.find_unit_nogood()
            } else {
                None
            };
            let cid = if synced && unit_ng.is_none() {
                let clock::Budgeted::Complete(cid) = state.tracker.next_open_clause(&mut frame)
                else {
                    return Ok(adapter_budget::cut_short(ctx.cancel, None));
                };
                cid
            } else {
                None
            };
            let _ = frame.finish();
            (synced, unit_ng, cid)
        };
        if synced && unit_nogood.is_none() && next_cid.is_none() {
            if !verify::has_continuous_columns(ctx.km) {
                let (vals, all_linear_sat) = super::seed_and_sweep_boxes(
                    ctx.km,
                    ctx.st,
                    state.cur_trail.boxes(),
                    ctx.obj_coeffs,
                    ctx.cancel,
                    clock,
                );
                if all_linear_sat
                    && let Ok(Some(cand)) = verify::check::verify_integer_values_at(
                        ctx.km,
                        &vals,
                        ctx.active_slot,
                        heur::CandidateSource::Rounding,
                        ctx.rule,
                        clock,
                    )
                {
                    *state.leaf_cand = Some(cand);
                    return Ok(clock::Budgeted::Complete(true));
                }
            }
            let leaf_tmark = state.cur_trail.mark();
            let leaf_pmark = state.prop.mark();
            let leaf_umark = state.tracker.undo_mark();
            match state
                .prop
                .propagate(state.cur_trail, ctx.st, ctx.level_id, None, clock)
            {
                propagation::PropagateOutcome::Consistent { .. } => {
                    return Ok(clock::Budgeted::Complete(true));
                }
                propagation::PropagateOutcome::Conflict { .. } => {}
                propagation::PropagateOutcome::BudgetExpired { .. } => {
                    return Ok(adapter_budget::cut_short(ctx.cancel, None));
                }
                propagation::PropagateOutcome::Invariant(err) => return Err(err),
            }
            state.rollback_trail(leaf_tmark);
            state.prop.rollback_to(leaf_pmark);
            state.prop.record_pending_work(clock);
            state
                .tracker
                .rollback_to_undo(leaf_umark, state.cur_trail.entries().len());
            synced = false;
        }

        if let Some((u_col, u_val)) = unit_nogood {
            if state.backtracks_left == 0 || clock.is_frame_expired() {
                return Ok(adapter_budget::cut_short(ctx.cancel, None));
            }
            let clock::Budgeted::Complete(pushed) =
                try_push_branch(ctx, state, u_col, u_val, clock)?
            else {
                return Ok(adapter_budget::cut_short(ctx.cancel, None));
            };
            if let Some((trail_mark, undo_mark, prop_mark)) = pushed {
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
            let Some(cl) = state.tracker.graph.clauses.get(cid) else {
                return Ok(clock::Budgeted::Complete(true));
            };
            let at_max = cl.true_count >= cl.max_true;
            let below_min = cl.true_count < cl.min_true;
            let clause_valid_now = !cl.is_conflict();

            let lits = state.tracker.graph.clauses.lits_of(cl);
            let mut branch_ops = lits.len();
            let incidence = &state.tracker.graph.incidence;
            let col_couple_deg = &state.tracker.graph.col_couple_deg;
            let col_total_deg = &state.tracker.graph.col_total_deg;
            let col_span_score = &state.tracker.graph.col_span_score;
            let col_guard_hub = &state.tracker.hubs.col_guard_hub;
            branch_lits.clear();
            branch_lits.extend(lits.iter().filter_map(|lit| {
                let spec = cols.get(lit.col)?;
                let cbox = state.cur_trail.box_of(spec.id)?;
                let (lo, hi) = (cbox.lower.finite()?, cbox.upper.finite()?);
                if lo >= hi || lit.true_val < lo || lit.true_val > hi {
                    return None;
                }
                let obj_c = ctx.obj_coeffs.get(lit.col).copied().unwrap_or(0);
                let prod = obj_c.saturating_mul(lit.true_val);
                let cost_score = if even_restart { prod } else { -prod };
                let packing_pressure = if at_max {
                    0
                } else {
                    branch_ops = branch_ops.saturating_add(incidence.degree(lit.col));
                    state
                        .tracker
                        .open_packing_pressure(cid, lit.col, lit.true_val)
                };
                let couple_deg = col_couple_deg.get(lit.col).copied().unwrap_or(0);
                let total_deg = col_total_deg.get(lit.col).copied().unwrap_or(0);
                let mut span_score = col_span_score.get(lit.col).copied().unwrap_or(0);

                let mut needs_new_hub = 0_u8;
                let mut redirect_hub = None;
                if !at_max
                    && let Some(&(trig_val, hub_col, hub_req_val)) =
                        col_guard_hub.get(lit.col).and_then(Option::as_ref)
                    && trig_val == lit.true_val
                    && let Some(hub_spec) = cols.get(hub_col)
                    && let Some(hub_box) = state.cur_trail.box_of(hub_spec.id)
                    && let (Some(h_lo), Some(h_hi)) =
                        (hub_box.lower.finite(), hub_box.upper.finite())
                {
                    span_score = span_score.max(col_span_score.get(hub_col).copied().unwrap_or(0));
                    if h_lo < h_hi && hub_req_val >= h_lo && hub_req_val <= h_hi {
                        needs_new_hub = 1;
                        redirect_hub = Some((hub_col, hub_req_val));
                    }
                }

                let tie_col = if even_restart {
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
            }));
            if below_min && !branch_lits.is_empty() {
                let mut min_new_hub_cost: Option<i64> = None;
                let mut min_active_cost: Option<i64> = None;
                for k in &branch_lits {
                    if k.needs_new_hub == 1 {
                        min_new_hub_cost =
                            Some(min_new_hub_cost.map_or(k.cost_score, |m| m.min(k.cost_score)));
                    } else {
                        min_active_cost =
                            Some(min_active_cost.map_or(k.cost_score, |m| m.min(k.cost_score)));
                    }
                }
                let active_beats_new_hub = matches!(
                    (min_active_cost, min_new_hub_cost),
                    (Some(active_c), Some(new_c)) if active_c <= new_c
                );
                if !active_beats_new_hub {
                    hub_cache.clear();
                    for k in &mut branch_lits {
                        if k.needs_new_hub == 1
                            && let Some((hub_col, _)) = k.redirect_hub
                        {
                            let span = match hub_cache.iter().find(|&&(h, _)| h == hub_col) {
                                Some(&(_, cached)) => cached,
                                None => {
                                    let cov_len = state
                                        .tracker
                                        .hubs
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
                    return Ok(clock::Budgeted::Complete(true));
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
                        return Ok(adapter_budget::cut_short(ctx.cancel, None));
                    }
                    let clock::Budgeted::Complete(pushed) =
                        try_push_branch(ctx, state, col_idx, val, clock)?
                    else {
                        return Ok(adapter_budget::cut_short(ctx.cancel, None));
                    };
                    if let Some((trail_mark, undo_mark, prop_mark)) = pushed {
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

        conflict_path.clear();
        conflict_path.extend(stack.iter().map(|f| f.decision));
        while let Some(frame) = stack.pop() {
            rollback_frame(
                state,
                frame.trail_mark,
                frame.undo_mark,
                frame.prop_mark,
                clock,
            );
            if !conflict_path.is_empty() {
                let mut ng_frame =
                    clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
                state.tracker.add_nogood(&conflict_path, &mut ng_frame);
                let _ = ng_frame.finish();
                conflict_path.clear();
            }
            if let Some((alt_col, alt_val)) = frame.alt {
                if state.backtracks_left == 0 || clock.is_frame_expired() {
                    return Ok(adapter_budget::cut_short(ctx.cancel, None));
                }
                let clock::Budgeted::Complete(pushed) =
                    try_push_branch(ctx, state, alt_col, alt_val, clock)?
                else {
                    return Ok(adapter_budget::cut_short(ctx.cancel, None));
                };
                if let Some((trail_mark, undo_mark, prop_mark)) = pushed {
                    stack.push(DfsFrame {
                        trail_mark,
                        undo_mark,
                        prop_mark,
                        decision: (alt_col, alt_val),
                        alt: None,
                    });
                    continue 'dfs;
                }
                conflict_path.clear();
                conflict_path.extend(stack.iter().map(|f| f.decision));
                conflict_path.push((alt_col, alt_val));
            }
        }

        return Ok(clock::Budgeted::Complete(false));
    }
}
