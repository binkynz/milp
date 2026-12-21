//! Sparse `O(deg)` rapid clique, partitioning, and covering DFS heuristic.
//!
//! Operates directly over binary covering/packing/partitioning rows, structural
//! cliques, and cardinalities of any length without dimension or row-count
//! cutoffs, using an incremental `ClauseTracker` with `BinaryHeap` minimum-open
//! selection, undo trails, and a `TrailSyncCursor` strictly metered by
//! [`clock::DetClock`]. Follow Marchand, Martin, Weismantel, and Wolsey (2002),
//! *Cutting Planes in Integer and Mixed Integer Programming*, Discrete Applied
//! Mathematics 123:397-446, for clique/cover structure reduction.

mod build;
mod tracker;

use std::sync::Arc;

use milp_core::{clock, problem};
use milp_model::kernel::{model, propagation, structure, trail};
use milp_model::policy;

use self::tracker::ClauseTracker;
use crate as heur;
use crate::{interval_sweep, row_eval, verify};

pub(crate) struct RapidCliqueSuiteOpts<'a> {
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

const DEFAULT_MAX_RESTARTS: usize = 2;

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

    let rule = Some(heur::RuleFamily::RapidClique);
    let target = verify::CompletionTarget::new(
        heur::CandidateSource::Rounding,
        rule,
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

    if tracker.graph.clauses.is_empty() {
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
    let passes = DEFAULT_MAX_RESTARTS;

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
        let backtracks_left = usize::MAX;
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
            rule,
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
    rule: Option<heur::RuleFamily>,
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
                        ctx.rule,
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
            let Some(cl) = state.tracker.graph.clauses.get(cid) else {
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
                                .graph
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
                        .graph
                        .col_couple_deg
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);
                    let total_deg = state
                        .tracker
                        .graph
                        .col_total_deg
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);
                    let mut span_score = state
                        .tracker
                        .graph
                        .col_span_score
                        .get(lit.col)
                        .copied()
                        .unwrap_or(0);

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
                        && let Some(hub_spec) = ctx.km.columns().get(hub_col)
                        && let Some(hub_box) = state.cur_trail.box_of(hub_spec.id)
                        && let (Some(h_lo), Some(h_hi)) =
                            (hub_box.lower.finite(), hub_box.upper.finite())
                    {
                        span_score = span_score.max(
                            state
                                .tracker
                                .graph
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
    fn run_rapid_clique(
        km: &milp_model::kernel::model::Model,
        st_opt: Option<&milp_model::kernel::structure::Structure>,
        lp_policy: &milp_model::policy::LpBridgePolicy,
        cancel: Option<&milp_core::clock::CancelToken>,
        clock: &mut milp_core::clock::DetClock,
    ) -> Result<Option<crate::PrimalCandidate>, crate::HeurError> {
        let opts = super::RapidCliqueSuiteOpts {
            shared_model: None,
            local_boxes: None,
            defer_completion: false,
            active_slot: 0,
        };
        match super::run_rapid_clique_in_suite(km, st_opt, lp_policy, opts, cancel, clock)? {
            crate::verify::RuleOutcome::Candidate(cand) => Ok(Some(cand)),
            crate::verify::RuleOutcome::PendingSkeletons(_) | crate::verify::RuleOutcome::None => {
                Ok(None)
            }
        }
    }
    use milp_core::{clock, domain, problem};
    use milp_model::kernel::{model, trail};
    use milp_model::policy;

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
            let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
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
                let before = tracker.nogoods.nogoods.len();
                tracker.add_nogood(&forbidden, &mut frame);
                assert_eq!(tracker.nogoods.nogoods.len(), before + 1);
                let got: Vec<(usize, i64)> = tracker
                    .nogoods
                    .nogoods
                    .last()
                    .expect("nogood")
                    .lits
                    .iter()
                    .map(|l| (l.col, l.true_val))
                    .collect();
                assert_eq!(got, naive_nogood_lits(&forbidden), "k={k} round={round}");
            }
            let before = tracker.nogoods.nogoods.len();
            tracker.add_nogood(&[(0, 1), (ncols, 0)], &mut frame);
            assert_eq!(tracker.nogoods.nogoods.len(), before);
            tracker.add_nogood(&[(0, 0), (1, 1)], &mut frame);
            let got: Vec<(usize, i64)> = tracker
                .nogoods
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

        let mut work = Vec::new();
        for &n_vars in &[99_usize, 999_usize, 9_999_usize] {
            let km = build_sparse_partition_model(n_vars / 3);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand = run_rapid_clique(&km, None, &lp_pol, None, frame.clock_mut()).expect("ok");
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
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res = run_rapid_clique(&km, Some(&st), &lp_pol, None, frame.clock_mut()).expect("ok");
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
            let cand = run_rapid_clique(
                &km,
                None,
                &policy::LpBridgePolicy::default(),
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
                let cand = run_rapid_clique(
                    &km,
                    None,
                    &policy::LpBridgePolicy::default(),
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
            let st = milp_model::kernel::structure::Structure::extract_from_model(&km, &mut clk);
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
