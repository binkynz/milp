//! Iterative clause DFS search and incremental partial-assignment snapshot for
//! [`super::run_rapid_clique_in_suite`].

use milp_core::{clock, invariant, problem, util};
use milp_model::kernel::{model, propagation, structure, trail};

use super::{clauses, tracker};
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

    /// Copies the trail boxes into the partial snapshot when this is the deepest assignment yet.
    fn track_deepest(&mut self, clock: &mut clock::DetClock) {
        let fixed_here = self.cur_trail.entries().len();
        if self
            .best_partial
            .as_ref()
            .is_some_and(|snap| fixed_here <= snap.fixed)
        {
            return;
        }
        let copied = if let Some(snap) = self.best_partial.as_mut() {
            snap.refresh(self.cur_trail)
        } else {
            let snap = PartialSnapshot::capture(self.cur_trail);
            let ops = snap.capture_ops();
            *self.best_partial = Some(snap);
            ops
        };
        clock.record(clock::CounterFamily::Scan, copied);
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

impl BranchLitKey {
    /// Decision to try first and the one to fall back to. A clause at its maximum forces its open
    /// literals false, one below its minimum prefers a true literal, any other the cheaper value.
    fn branch_values(self, at_max: bool, below_min: bool) -> ((usize, i64), Option<(usize, i64)>) {
        if at_max {
            return ((self.col, flip(self.true_val)), None);
        }
        let first = if !below_min && self.cost_score >= 0 {
            (self.col, flip(self.true_val))
        } else {
            self.redirect_hub.unwrap_or((self.col, self.true_val))
        };

        (first, Some((first.0, flip(first.1))))
    }
}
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

/// What the search works on next.
enum Target {
    /// The trail violates a clause.
    Conflict,
    /// A learned nogood forces this literal.
    UnitNogood((usize, i64)),
    /// The most urgent open clause.
    Clause(usize),
    /// Every clause is satisfied.
    Leaf,
}

/// Where one step left the search.
enum Step {
    /// A decision was added to the stack.
    Descended,
    /// The current state, or the whole stack, admits no solution.
    Refuted,
    Solved,
    CutShort,
}

/// The other value of a binary.
const fn flip(val: i64) -> i64 {
    if val == 1 { 0 } else { 1 }
}

/// Decision stack and reusable buffers of one search.
struct Search<'r, 'c, 's> {
    ctx: &'r DfsContext<'c>,
    state: &'r mut DfsState<'s>,
    stack: Vec<DfsFrame>,
    branch_lits: Vec<BranchLitKey>,
    hub_cache: Vec<(usize, usize)>,
    conflict_path: Vec<(usize, i64)>,
}

impl Search<'_, '_, '_> {
    /// Syncs the clauses with the trail and picks what to work on; incomplete on an expired frame.
    fn next_target(&mut self, clock: &mut clock::DetClock) -> clock::Budgeted<Target> {
        let mut frame = clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
        let tracker = &mut *self.state.tracker;
        let clock::Budgeted::Complete(synced) =
            tracker.sync_from_trail(self.state.cur_trail, &mut frame)
        else {
            return clock::Budgeted::Incomplete { partial: None };
        };
        if !synced {
            return clock::Budgeted::Complete(Target::Conflict);
        }
        if let Some(forced) = tracker.find_unit_nogood() {
            return clock::Budgeted::Complete(Target::UnitNogood(forced));
        }
        let next = tracker.next_open_clause(&mut frame);
        let _ = frame.finish();

        next.map(|cid| cid.map_or(Target::Leaf, Target::Clause))
    }

    /// Certifies the leaf on pure-integer models, else asks the propagator whether it is
    /// consistent. A conflict leaves the state as it was.
    fn check_leaf(&mut self, clock: &mut clock::DetClock) -> Result<Step, invariant::Error> {
        let (ctx, state) = (self.ctx, &mut *self.state);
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
                return Ok(Step::Solved);
            }
        }
        let leaf_tmark = state.cur_trail.mark();
        let leaf_pmark = state.prop.mark();
        let leaf_umark = state.tracker.undo_mark();
        match state
            .prop
            .propagate(state.cur_trail, ctx.st, ctx.level_id, None, clock)
        {
            propagation::PropagateOutcome::Consistent { .. } => return Ok(Step::Solved),
            propagation::PropagateOutcome::Conflict { .. } => {}
            propagation::PropagateOutcome::BudgetExpired { .. } => return Ok(Step::CutShort),
            propagation::PropagateOutcome::Invariant(err) => return Err(err),
        }
        state.rollback_trail(leaf_tmark);
        state.prop.rollback_to(leaf_pmark);
        state.prop.record_pending_work(clock);
        state
            .tracker
            .rollback_to_undo(leaf_umark, state.cur_trail.entries().len());

        Ok(Step::Refuted)
    }

    /// Tries `decision`, keeping `alt` for the way back up.
    fn descend(
        &mut self,
        decision: (usize, i64),
        alt: Option<(usize, i64)>,
        clock: &mut clock::DetClock,
    ) -> Result<Step, invariant::Error> {
        if self.state.backtracks_left == 0 || clock.is_frame_expired() {
            return Ok(Step::CutShort);
        }
        let (col, val) = decision;
        let clock::Budgeted::Complete(pushed) =
            try_push_branch(self.ctx, self.state, col, val, clock)?
        else {
            return Ok(Step::CutShort);
        };
        let Some((trail_mark, undo_mark, prop_mark)) = pushed else {
            return Ok(Step::Refuted);
        };
        self.stack.push(DfsFrame {
            trail_mark,
            undo_mark,
            prop_mark,
            decision,
            alt,
        });

        Ok(Step::Descended)
    }

    /// Branches on the best literal of clause `cid`, then on its complement.
    fn branch_on_clause(
        &mut self,
        cid: usize,
        clock: &mut clock::DetClock,
    ) -> Result<Step, invariant::Error> {
        let Some(&cl) = self.state.tracker.graph.clauses.get(cid) else {
            return Ok(Step::Solved);
        };
        let at_max = cl.true_count >= cl.max_true;
        let below_min = cl.true_count < cl.min_true;
        let ops = self
            .collect_branch_lits(cid, &cl, at_max)
            .saturating_add(if below_min { self.price_new_hubs() } else { 0 });
        clock.record(
            clock::CounterFamily::Polish,
            u64::try_from(ops.div_ceil(8).max(1)).unwrap_or(1),
        );

        self.branch_lits.sort_unstable();
        let Some(&best) = self.branch_lits.first() else {
            return Ok(if cl.is_conflict() {
                Step::Refuted
            } else {
                Step::Solved
            });
        };
        let (first, second) = best.branch_values(at_max, below_min);
        let step = self.descend(first, second, clock)?;
        match (step, second) {
            (Step::Refuted, Some(other)) => self.descend(other, None, clock),
            (step, _) => Ok(step),
        }
    }

    /// Lists the free literals of a clause as branching keys and returns the entries read.
    fn collect_branch_lits(&mut self, cid: usize, cl: &clauses::Clause, at_max: bool) -> usize {
        let (ctx, state) = (self.ctx, &*self.state);
        let lits = state.tracker.graph.clauses.lits_of(cl);
        let mut ops = lits.len();
        self.branch_lits.clear();
        self.branch_lits.extend(
            lits.iter()
                .filter_map(|&lit| branch_lit_key(ctx, state, cid, lit, at_max, &mut ops)),
        );

        ops
    }

    /// Prefers, among literals that need a closed hub, the hub covering most of what is still
    /// uncovered. Skipped when a literal without one is as cheap. Returns the entries read.
    fn price_new_hubs(&mut self) -> usize {
        let min_cost = |needs_new_hub: u8| {
            self.branch_lits
                .iter()
                .filter(|k| k.needs_new_hub == needs_new_hub)
                .map(|k| k.cost_score)
                .min()
        };
        let active_beats_new_hub = matches!(
            (min_cost(0), min_cost(1)),
            (Some(active_c), Some(new_c)) if active_c <= new_c
        );
        if active_beats_new_hub {
            return 0;
        }

        let mut ops = 0_usize;
        let tracker = &*self.state.tracker;
        self.hub_cache.clear();
        for k in &mut self.branch_lits {
            let Some((hub_col, _)) = k.redirect_hub.filter(|_| k.needs_new_hub == 1) else {
                continue;
            };
            let span = match self.hub_cache.iter().find(|&&(h, _)| h == hub_col) {
                Some(&(_, cached)) => cached,
                None => {
                    let covers = tracker.hubs.hub_cover_clauses.get(hub_col);
                    ops = ops.saturating_add(covers.map_or(0, Vec::len));
                    let s = tracker.uncovered_hub_span(hub_col);
                    self.hub_cache.push((hub_col, s));
                    s
                }
            };
            k.uncovered_span_inv = usize::MAX.saturating_sub(span);
        }

        ops
    }

    /// Unwinds to the deepest decision whose alternative still holds, learning the refuted path.
    fn backtrack(&mut self, clock: &mut clock::DetClock) -> Result<Step, invariant::Error> {
        self.conflict_path.clear();
        self.conflict_path
            .extend(self.stack.iter().map(|f| f.decision));
        while let Some(frame) = self.stack.pop() {
            rollback_frame(
                self.state,
                frame.trail_mark,
                frame.undo_mark,
                frame.prop_mark,
                clock,
            );
            if !self.conflict_path.is_empty() {
                let mut ng_frame =
                    clock.push_frame(clock::QuantizedCap::from_sub_ticks(u64::MAX / 4));
                self.state
                    .tracker
                    .add_nogood(&self.conflict_path, &mut ng_frame);
                let _ = ng_frame.finish();
                self.conflict_path.clear();
            }
            if let Some(alt) = frame.alt {
                match self.descend(alt, None, clock)? {
                    Step::Refuted => {}
                    step => return Ok(step),
                }
                self.conflict_path
                    .extend(self.stack.iter().map(|f| f.decision));
                self.conflict_path.push(alt);
            }
        }

        Ok(Step::Refuted)
    }
}

/// Branching key of `lit` in clause `cid`, or `None` when its column cannot take the literal.
fn branch_lit_key(
    ctx: &DfsContext<'_>,
    state: &DfsState<'_>,
    cid: usize,
    lit: clauses::ClauseLit,
    at_max: bool,
    ops: &mut usize,
) -> Option<BranchLitKey> {
    let cols = ctx.km.columns();
    let graph = &state.tracker.graph;
    let even_restart = ctx.restart.is_multiple_of(2);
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
        *ops = ops.saturating_add(graph.incidence.degree(lit.col));
        state
            .tracker
            .open_packing_pressure(cid, lit.col, lit.true_val)
    };
    let couple_deg = graph.col_couple_deg.get(lit.col).copied().unwrap_or(0);
    let total_deg = graph.col_total_deg.get(lit.col).copied().unwrap_or(0);
    let mut span_score = graph.col_span_score.get(lit.col).copied().unwrap_or(0);

    let mut needs_new_hub = 0_u8;
    let mut redirect_hub = None;
    if !at_max
        && let Some(&(trig_val, hub_col, hub_req_val)) = state
            .tracker
            .hubs
            .col_guard_hub
            .get(lit.col)
            .and_then(Option::as_ref)
        && trig_val == lit.true_val
        && let Some(hub_spec) = cols.get(hub_col)
        && let Some(hub_box) = state.cur_trail.box_of(hub_spec.id)
        && let (Some(h_lo), Some(h_hi)) = (hub_box.lower.finite(), hub_box.upper.finite())
    {
        span_score = span_score.max(graph.col_span_score.get(hub_col).copied().unwrap_or(0));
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
    let mut search = Search {
        ctx,
        state,
        stack: Vec::new(),
        branch_lits: Vec::new(),
        hub_cache: Vec::new(),
        conflict_path: Vec::new(),
    };
    loop {
        if clock.is_frame_expired() || clock::CancelToken::any_cancelled(ctx.cancel) {
            return Ok(adapter_budget::cut_short(ctx.cancel, None));
        }
        search.state.track_deepest(clock);

        let clock::Budgeted::Complete(target) = search.next_target(clock) else {
            return Ok(adapter_budget::cut_short(ctx.cancel, None));
        };
        let mut step = match target {
            Target::Conflict => Step::Refuted,
            Target::UnitNogood(forced) => search.descend(forced, None, clock)?,
            Target::Clause(cid) => search.branch_on_clause(cid, clock)?,
            Target::Leaf => search.check_leaf(clock)?,
        };
        if matches!(step, Step::Refuted) {
            step = search.backtrack(clock)?;
        }
        match step {
            Step::Descended => {}
            Step::Refuted => return Ok(clock::Budgeted::Complete(false)),
            Step::Solved => return Ok(clock::Budgeted::Complete(true)),
            Step::CutShort => return Ok(adapter_budget::cut_short(ctx.cancel, None)),
        }
    }
}
