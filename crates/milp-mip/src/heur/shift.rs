//! Sparse `O(deg)` multi-start shift-and-propagate constructive heuristic.
//!
//! Replaces quadratic column rescanning and arbitrary NNZ cutoffs with a
//! `BinaryHeap` + lazy invalidation queue, strided `WidthSyncCursor`,
//! exact integer-row violation evaluation via [`row_eval::IncrementalRows`],
//! and bounded multi-pass breakpoint coordinate shifts metered by
//! [`clock::DetClock`]. Follow Achterberg (2007), *Constraint Integer
//! Programming*, PhD thesis, TU Berlin.

use std::collections::BinaryHeap;
use std::sync::Arc;

use milp_core::{clock, problem, space};

use crate::heur::{row_eval, suite, verify};
use crate::kernel::{model, propagation, structure, trail};
use crate::{heur, policy};

/// Tuning parameters for [`run_shift`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftConfig {
    /// Maximum initial seed starts explored within budget (`<= 8`).
    #[deprecated(note = "governed by DetClock budget in run_shift")]
    pub max_starts: usize,
    /// Number of breakpoint repair sweeps per start.
    #[deprecated(note = "governed by DetClock budget in run_shift")]
    pub repair_passes: usize,
    /// Stride length per incremental bound synchronization chunk.
    #[deprecated(note = "governed by internal adaptive synchronization stride")]
    pub width_sync_stride: usize,
    /// Optional local rule frame budget used to reserve continuous LP completion headroom.
    pub(crate) frame_budget_sub_ticks: Option<u64>,
}

impl ShiftConfig {
    #[must_use]
    pub(crate) const fn with_frame_budget(mut self, sub_ticks: Option<u64>) -> Self {
        self.frame_budget_sub_ticks = sub_ticks;
        self
    }
}

impl Default for ShiftConfig {
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            max_starts: 8,
            repair_passes: 4,
            width_sync_stride: 64,
            frame_budget_sub_ticks: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ShiftQueueItem {
    score_improvement: i128,
    neg_obj_gain: i128,
    rev_col: usize,
    stamp: u64,
    col: usize,
    next_val: i64,
}

struct WidthSyncCursor {
    cursor: usize,
    stride: usize,
}

struct DirtyColTracker {
    cols: Vec<usize>,
    mark: Vec<u32>,
    epoch: u32,
}

impl DirtyColTracker {
    fn new(ncols: usize) -> Self {
        Self {
            cols: Vec::new(),
            mark: vec![0_u32; ncols],
            epoch: 1,
        }
    }

    fn push(&mut self, col: usize) -> bool {
        if let Some(slot) = self.mark.get_mut(col)
            && *slot != self.epoch
        {
            *slot = self.epoch;
            self.cols.push(col);
            return true;
        }

        false
    }

    fn clear_and_advance(&mut self) {
        self.cols.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.fill(0);
            self.epoch = 1;
        }
    }
}

struct SyncBuffers<'a> {
    vals: &'a mut [i64],
    inc: &'a mut row_eval::IncrementalRows,
    col_stamps: &'a mut [u64],
    dirty: &'a mut DirtyColTracker,
}

impl WidthSyncCursor {
    fn new(stride: usize) -> Self {
        Self {
            cursor: 0,
            stride: stride.max(1),
        }
    }

    fn sync_chunk(
        &mut self,
        km: &model::Model,
        trail_state: &trail::Trail,
        buf: &mut SyncBuffers<'_>,
        frame: &mut clock::ClockFrame<'_>,
    ) {
        let ncols = km.num_cols();
        if ncols == 0 {
            return;
        }
        let steps = self.stride.min(ncols);
        for _ in 0..steps {
            if frame.is_expired() {
                break;
            }
            let c = self.cursor % ncols;
            self.cursor = (c + 1) % ncols;
            let Some(spec) = km.columns().get(c) else {
                continue;
            };
            if spec.integrality != problem::column::Integrality::Integer {
                continue;
            }
            let Some(cbox) = trail_state.box_of(spec.id) else {
                continue;
            };
            let cur_v = buf.vals.get(c).copied().unwrap_or(0);
            let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cur_v);
            if clamped != cur_v {
                if let Some(slot) = buf.vals.get_mut(c) {
                    *slot = clamped;
                }
                buf.inc
                    .update_column(km, c, cur_v, clamped, buf.vals, frame);
                bump_neighbors(km, c, buf.col_stamps, buf.dirty, frame);
            }
            frame.record(clock::CounterFamily::Polish, 1);
        }
    }
}

fn bump_neighbors(
    km: &model::Model,
    col: usize,
    col_stamps: &mut [u64],
    dirty: &mut DirtyColTracker,
    frame: &mut clock::ClockFrame<'_>,
) {
    let Some(spec) = km.columns().get(col) else {
        return;
    };
    if dirty.push(col)
        && let Some(s) = col_stamps.get_mut(col)
    {
        *s = s.saturating_add(1);
    }
    for entry in km.col_linear_entries(spec.id) {
        if frame.is_expired() {
            break;
        }
        let terms = km.linear_terms(entry.row_slot);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(terms.len().max(1)).unwrap_or(1),
        );
        for term in terms {
            let nb = term.column.slot();
            if dirty.push(nb)
                && let Some(s) = col_stamps.get_mut(nb)
            {
                *s = s.saturating_add(1);
            }
        }
    }
}

struct IntegerStepView<'a> {
    km: &'a model::Model,
    inc: &'a row_eval::IncrementalRows,
    obj_coeffs: &'a [i64],
    lin_weights: &'a [u64],
}

fn best_integer_step_for_col(
    view: &IntegerStepView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(i128, i128, i64)> {
    let km = view.km;
    let inc = view.inc;
    let obj_coeffs = view.obj_coeffs;
    let lin_weights = view.lin_weights;
    let spec = km.columns().get(col)?;
    if spec.integrality != problem::column::Integrality::Integer {
        return None;
    }
    let (lo, hi) = verify::box_bounds_i64(cbox);
    if lo >= hi {
        return None;
    }

    let mut candidates: Vec<i64> = Vec::with_capacity(8);
    for cand in [
        lo,
        hi,
        cur_val.saturating_sub(1),
        cur_val.saturating_add(1),
        0,
    ] {
        let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cand);
        if clamped != cur_val && !candidates.contains(&clamped) {
            candidates.push(clamped);
        }
    }

    let entries = km.col_linear_entries(spec.id);
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(entries.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let act_map = |r: usize| inc.linear_activity(r);
    for entry in entries {
        if frame.is_expired() {
            break;
        }
        if entry.row_slot >= km.num_linear() {
            continue;
        }
        let Some(act) = act_map(entry.row_slot) else {
            continue;
        };
        let a = i128::from(entry.coeff);
        if a == 0 {
            continue;
        }
        let (r_lo, r_hi) = inc.linear_range(entry.row_slot);
        for rhs in [r_lo, r_hi].into_iter().flatten() {
            let slack = rhs.saturating_sub(act);
            let step_floor = slack.div_euclid(a);
            let step_ceil = if slack % a == 0 {
                step_floor
            } else {
                step_floor + if (slack > 0) == (a > 0) { 1 } else { 0 }
            };
            for delta in [step_floor, step_ceil] {
                if let Ok(d_i64) = i64::try_from(delta) {
                    let cand = verify::clamp_i64_to_box(
                        cbox.lower,
                        cbox.upper,
                        cur_val.saturating_add(d_i64),
                    );
                    if cand != cur_val && !candidates.contains(&cand) {
                        candidates.push(cand);
                    }
                }
            }
        }
    }

    let mut best: Option<(i128, i128, i64)> = None;
    let deg_work = u64::try_from(entries.len().div_ceil(4).max(1)).unwrap_or(1);
    for cand in candidates {
        if frame.is_expired() {
            break;
        }
        frame.record(clock::CounterFamily::Polish, deg_work);
        let delta_v = inc.delta_weighted_violation(km, col, cur_val, cand, lin_weights);
        let obj_d = row_eval::IncrementalRows::delta_objective(obj_coeffs, col, cur_val, cand);
        let improv = -delta_v;
        let better = if improv > 0 {
            true
        } else {
            improv == 0 && inc.total_violated() == 0 && obj_d < 0
        };
        if !better {
            continue;
        }
        let neg_obj = -obj_d;
        let take = best.is_none_or(|(bi, bo, _)| (improv, neg_obj) > (bi, bo));
        if take {
            best = Some((improv, neg_obj, cand));
        }
    }

    best
}

pub(crate) struct ShiftSuiteOpts<'a> {
    pub(crate) cfg: ShiftConfig,
    pub(crate) shared_model: Option<&'a Arc<model::Model>>,
    pub(crate) local_boxes: Option<&'a [trail::ColBox]>,
    pub(crate) defer_completion: bool,
    pub(crate) active_slot: usize,
}

/// Runs sparse `O(deg)` multi-start shift-and-propagate primal search within
/// `clock`'s active budget frame.
pub fn run_shift(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    cfg: ShiftConfig,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<Option<heur::PrimalCandidate>, heur::HeurError> {
    let opts = ShiftSuiteOpts {
        cfg,
        shared_model: None,
        local_boxes: None,
        defer_completion: false,
        active_slot: 0,
    };
    match run_shift_in_suite(km, st_opt, relaxation, lp_policy, opts, cancel, clock)? {
        verify::RuleOutcome::Candidate(c) => Ok(Some(c)),
        verify::RuleOutcome::PendingSkeletons(_) | verify::RuleOutcome::None => Ok(None),
    }
}

pub(crate) fn run_shift_in_suite(
    km: &model::Model,
    st_opt: Option<&structure::Structure>,
    relaxation: Option<&space::Relaxed>,
    lp_policy: &policy::LpBridgePolicy,
    opts: ShiftSuiteOpts<'_>,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let cfg = opts.cfg;
    let frame_start = clock.spent_sub_ticks();
    let mixed_split = (!opts.defer_completion)
        .then(|| suite::split_mixed_integer_frame_budget(km, lp_policy, cfg.frame_budget_sub_ticks))
        .flatten();
    let slot = heur::ledger::RuleFamily::Shift.slot();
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
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
    );
    if clock.is_frame_expired() || clock::CancelToken::any_cancelled(cancel) {
        return Ok(verify::RuleOutcome::None);
    }

    let obj_coeffs = verify::objective_coeffs_i64_at(km, opts.active_slot);
    let relaxed_vec = verify::relaxation_values(km, relaxation);
    clock.record(
        clock::CounterFamily::Scan,
        verify::objective_coeffs_ops(km, opts.active_slot)
            .saturating_add(u64::try_from(ncols.div_ceil(8).max(1)).unwrap_or(1)),
    );
    if !verify::setup_fits_frame(
        clock,
        verify::propagation_setup_ops(km, opts.shared_model, opts.local_boxes),
    ) {
        return Ok(verify::RuleOutcome::None);
    }
    let km_arc = verify::shared_or_cloned_model(km, opts.shared_model, clock);
    let mut prop = propagation::Propagation::new(Arc::clone(&km_arc));
    clock.record(clock::CounterFamily::Scan, prop.setup_ops());
    let Some(mut base_trail) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
        return Ok(verify::RuleOutcome::None);
    };
    clock.record(
        clock::CounterFamily::Scan,
        verify::trail_setup_ops(km, opts.local_boxes),
    );
    let level_id = km
        .levels()
        .get(opts.active_slot)
        .map_or(problem::objective::LevelId::new(0), |l| l.id);

    let init_prop_cap = verify::initial_propagation_cap_sub_ticks(clock, km);
    let mut initial_prop_ok = true;
    {
        let mut pframe = clock.push_frame_sub_ticks(init_prop_cap.max(1));
        let init_out = prop.propagate(&mut base_trail, st, level_id, None, pframe.clock_mut());
        let _ = pframe.finish();
        match init_out {
            propagation::PropagateOutcome::Consistent { .. } => {}
            propagation::PropagateOutcome::BudgetExpired { .. } => {
                if !verify::setup_fits_frame(
                    clock,
                    verify::propagation_setup_ops(km, Some(&km_arc), opts.local_boxes),
                ) {
                    return Ok(verify::RuleOutcome::None);
                }
                let Some(fresh) = verify::trail_from_model_and_boxes(km, opts.local_boxes) else {
                    return Ok(verify::RuleOutcome::None);
                };
                clock.record(
                    clock::CounterFamily::Scan,
                    verify::trail_setup_ops(km, opts.local_boxes),
                );
                base_trail = fresh;
                prop = propagation::Propagation::new(Arc::clone(&km_arc));
                clock.record(clock::CounterFamily::Scan, prop.setup_ops());
                initial_prop_ok = false;
            }
            propagation::PropagateOutcome::Conflict { .. } => return Ok(verify::RuleOutcome::None),
        }
    }
    let base_prop_mark = prop.mark();

    let lin_weights = vec![1_u64; km.num_linear()];
    clock.record(
        clock::CounterFamily::Scan,
        u64::try_from(km.num_linear().div_ceil(8).max(1)).unwrap_or(1),
    );
    let mut best: Option<heur::PrimalCandidate> = None;
    let mut best_partial: Option<(usize, Vec<i64>)> = None;
    let mut skeletons: Vec<verify::PendingSkeleton> = Vec::new();
    #[allow(deprecated)]
    let starts = cfg.max_starts.clamp(1, 8);

    for start_idx in 0..starts {
        let search_rem = mixed_split.map(|(cap, _)| {
            cap.saturating_sub(clock.spent_sub_ticks().saturating_sub(frame_start))
        });
        if clock.is_frame_expired()
            || search_rem == Some(0)
            || clock::CancelToken::any_cancelled(cancel)
        {
            break;
        }
        let avail = match (search_rem, clock.frame_budget_remaining_sub_ticks()) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let slice = avail.map_or(u64::MAX / 4, |a| {
            start_slice_sub_ticks(a, start_idx, starts, relaxation)
        });
        let mut frame = clock.push_frame_sub_ticks(slice);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.div_ceil(16).max(1)).unwrap_or(1),
        );
        let mut vals = vec![0_i64; ncols];

        for (c, spec) in km.columns().iter().enumerate() {
            if frame.is_expired() {
                break;
            }
            let cbox = base_trail.box_of(spec.id).unwrap_or(trail::ColBox {
                lower: spec.lower,
                upper: spec.upper,
                integrality: spec.integrality,
            });
            let obj_c = obj_coeffs.get(c).copied().unwrap_or(0);
            let locks = st.locks.get(spec.id);
            let init_v = match start_idx {
                0 => {
                    let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                    verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
                }
                1 => verify::initial_integer_seed_in_box(&cbox, obj_c, locks),
                2 => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
                3 => {
                    if let Some(hi) = cbox.upper.finite() {
                        hi
                    } else {
                        verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
                    }
                }
                4 => {
                    if let Some(lo) = cbox.lower.finite() {
                        lo
                    } else {
                        verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)
                    }
                }
                5 => {
                    if relaxation.is_some() {
                        let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                        verify::round_f64_in_box(cbox.lower, cbox.upper, rx.floor())
                    } else if locks.down <= locks.up {
                        cbox.lower
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    } else {
                        cbox.upper
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    }
                }
                6 => {
                    if relaxation.is_some() {
                        let rx = relaxed_vec.get(c).copied().unwrap_or(0.0);
                        verify::round_f64_in_box(cbox.lower, cbox.upper, rx.ceil())
                    } else if obj_c >= 0 {
                        cbox.lower
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    } else {
                        cbox.upper
                            .finite()
                            .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0))
                    }
                }
                _ => match (cbox.lower.finite(), cbox.upper.finite()) {
                    (Some(lo), Some(hi)) => {
                        lo.checked_add_unsigned(hi.abs_diff(lo) / 2).unwrap_or(lo)
                    }
                    _ => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
                },
            };
            if let Some(target_v) = vals.get_mut(c) {
                *target_v = init_v;
            }
        }

        // True shift-and-propagate: iterative variable fixing + domain
        // propagation with reversible trail backtracking bounded by `DetClock`.
        let mut active_trail = base_trail.clone();
        frame.record(
            clock::CounterFamily::Scan,
            verify::trail_setup_ops(km, opts.local_boxes),
        );
        prop.rollback_to(base_prop_mark);
        if initial_prop_ok && !frame.is_expired() && !clock::CancelToken::any_cancelled(cancel) {
            let mut prop_ctx = ShiftPropCtx {
                km,
                st,
                level_id,
                obj_coeffs: &obj_coeffs,
                relaxed: &relaxed_vec,
                confidence_order: relaxation.is_some() && matches!(start_idx, 0 | 5),
            };
            let _ = run_prop_fixing_pass(
                &mut prop_ctx,
                &mut active_trail,
                &mut prop,
                &mut vals,
                cancel,
                &mut frame,
            );
        }
        let eval_boxes = base_trail.boxes();

        let Some(mut inc) =
            row_eval::IncrementalRows::from_model_widened_continuous(km, &vals, &mut frame)
        else {
            let _ = frame.finish();
            // A start whose slice ran out leaves the rest of the rule frame to later starts.
            if start_idx.saturating_add(1) < starts
                && !clock.is_frame_expired()
                && !clock::CancelToken::any_cancelled(cancel)
            {
                continue;
            }
            if !clock::CancelToken::any_cancelled(cancel) {
                let emitted = emit_shift_partial_or_current(
                    km,
                    &vals,
                    best_partial.as_ref().map(|(_, p)| p.as_slice()),
                    lp_policy,
                    target,
                    cancel,
                    clock,
                )?;
                record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
            }
            break;
        };

        let mut col_stamps = vec![0_u64; ncols];
        let mut heap: BinaryHeap<ShiftQueueItem> = BinaryHeap::new();
        let mut dirty = DirtyColTracker::new(ncols);
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(ncols.saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
        );
        #[allow(deprecated)]
        let width_sync_stride = cfg.width_sync_stride;
        let mut sync_cursor = WidthSyncCursor::new(width_sync_stride);

        if !inc.is_all_satisfied() {
            let step_view = IntegerStepView {
                km,
                inc: &inc,
                obj_coeffs: &obj_coeffs,
                lin_weights: &lin_weights,
            };
            for (c, cbox) in eval_boxes.iter().enumerate() {
                if frame.is_expired() {
                    break;
                }
                frame.record(clock::CounterFamily::Polish, 1);
                let cur_v = vals.get(c).copied().unwrap_or(0);
                if let Some((improv, neg_obj, next_v)) =
                    best_integer_step_for_col(&step_view, c, cur_v, cbox, &mut frame)
                {
                    heap.push(ShiftQueueItem {
                        score_improvement: improv,
                        neg_obj_gain: neg_obj,
                        rev_col: ncols.saturating_sub(c),
                        stamp: 0,
                        col: c,
                        next_val: next_v,
                    });
                }
            }

            #[allow(deprecated)]
            let max_moves = ncols.saturating_mul(cfg.repair_passes.max(1)).max(16);
            #[allow(deprecated)]
            let width_stride = cfg.width_sync_stride.max(1);
            for move_idx in 0..max_moves {
                if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                    break;
                }
                if move_idx % width_stride == 0 {
                    let mut buf = SyncBuffers {
                        vals: &mut vals,
                        inc: &mut inc,
                        col_stamps: &mut col_stamps,
                        dirty: &mut dirty,
                    };
                    sync_cursor.sync_chunk(km, &base_trail, &mut buf, &mut frame);
                }
                for &dc in &dirty.cols {
                    if frame.is_expired() {
                        break;
                    }
                    let eval_work = km.columns().get(dc).map_or(1, |spec| {
                        let deg = km
                            .col_linear_entries(spec.id)
                            .len()
                            .saturating_add(km.literal_indicator_slots(spec.id).len())
                            .saturating_add(km.col_indicator_payload_entries(spec.id).len())
                            .saturating_add(km.col_cardinality_slots(spec.id).len());
                        u64::try_from(deg.max(1)).unwrap_or(1)
                    });
                    frame.record(clock::CounterFamily::Polish, eval_work);
                    let step_view = IntegerStepView {
                        km,
                        inc: &inc,
                        obj_coeffs: &obj_coeffs,
                        lin_weights: &lin_weights,
                    };
                    if let (Some(&cur_v), Some(cbox), Some(&stamp)) =
                        (vals.get(dc), eval_boxes.get(dc), col_stamps.get(dc))
                        && let Some((improv, neg_obj, next_v)) =
                            best_integer_step_for_col(&step_view, dc, cur_v, cbox, &mut frame)
                    {
                        heap.push(ShiftQueueItem {
                            score_improvement: improv,
                            neg_obj_gain: neg_obj,
                            rev_col: ncols.saturating_sub(dc),
                            stamp,
                            col: dc,
                            next_val: next_v,
                        });
                    }
                }
                dirty.clear_and_advance();

                let Some(top) = heap.pop() else {
                    break;
                };
                frame.record(clock::CounterFamily::Polish, 1);
                if top.stamp != col_stamps.get(top.col).copied().unwrap_or(u64::MAX) {
                    continue;
                }
                let cur_v = vals.get(top.col).copied().unwrap_or(0);
                if top.next_val == cur_v {
                    continue;
                }
                if let Some(slot_ref) = vals.get_mut(top.col) {
                    *slot_ref = top.next_val;
                }
                inc.update_column(km, top.col, cur_v, top.next_val, &vals, &mut frame);
                bump_neighbors(km, top.col, &mut col_stamps, &mut dirty, &mut frame);
            }
        }

        let inc_viol = inc.total_violated();
        if best_partial.as_ref().is_none_or(|(bv, _)| inc_viol < *bv) {
            best_partial = Some((inc_viol, vals.clone()));
        }

        let int_viols = if verify::has_continuous_columns(km) {
            None
        } else {
            verify::count_pure_int_violations_metered(km, &vals, frame.clock_mut())
        };
        let search_frame_expired = frame.is_expired();
        let _ = frame.finish();

        if clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if clock.is_frame_expired() {
            let emitted = emit_shift_partial_or_current(
                km,
                &vals,
                best_partial.as_ref().map(|(_, p)| p.as_slice()),
                lp_policy,
                target,
                cancel,
                clock,
            )?;
            record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
            break;
        }
        if !verify::has_continuous_columns(km)
            && (search_frame_expired || int_viols.is_none_or(|v| v > 0))
        {
            continue;
        }

        match verify::complete_or_defer_i64(km, &vals, lp_policy, target, cancel, clock)? {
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
    }

    if best.is_none()
        && skeletons.is_empty()
        && !clock::CancelToken::any_cancelled(cancel)
        && let Some((_, ref partial_vals)) = best_partial
    {
        let emitted =
            verify::complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock)?;
        record_shift_outcome(emitted, &mut best, &mut skeletons, clock);
    }

    if let Some(cand) = best {
        Ok(verify::RuleOutcome::Candidate(cand))
    } else if !skeletons.is_empty() {
        Ok(verify::RuleOutcome::PendingSkeletons(skeletons))
    } else {
        Ok(verify::RuleOutcome::None)
    }
}

struct ShiftPropCtx<'a> {
    km: &'a model::Model,
    st: &'a structure::Structure,
    level_id: problem::objective::LevelId,
    obj_coeffs: &'a [i64],
    relaxed: &'a [f64],
    confidence_order: bool,
}

struct ShiftBacktrackFrame {
    pos: usize,
    col_id: problem::column::Id,
    col_slot: usize,
    trail_mark: trail::TrailMark,
    prop_mark: propagation::Checkpoint,
    undo_len: usize,
    remaining: Vec<i64>,
}

/// Outcome of fixing one column to one value inside a fixing pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixStep {
    /// The value holds (propagation reached a fixpoint, or paused with its queue kept for the
    /// next step).
    Holds,
    /// Propagation proved the value infeasible.
    Conflict,
    /// The start's slice is spent.
    Expired,
}

/// Mutable walk state shared by every fixing step of one pass.
struct FixWalk<'a, 'f> {
    work_vals: &'a mut Vec<i64>,
    undo_log: Vec<(usize, i64)>,
    frame: &'a mut clock::ClockFrame<'f>,
}

fn apply_shift_val(
    work_vals: &mut [i64],
    undo_log: &mut Vec<(usize, i64)>,
    slot: usize,
    next: i64,
) {
    if let Some(cell) = work_vals.get_mut(slot)
        && *cell != next
    {
        undo_log.push((slot, *cell));
        *cell = next;
    }
}

fn rollback_shift_vals(work_vals: &mut [i64], undo_log: &mut Vec<(usize, i64)>, target_len: usize) {
    while undo_log.len() > target_len {
        if let Some((slot, old)) = undo_log.pop()
            && let Some(cell) = work_vals.get_mut(slot)
        {
            *cell = old;
        }
    }
}

/// Slice of `avail` for start `start_idx`. With an LP point the first start follows it in
/// confidence order and keeps the whole remainder: its discrepancy revisions are where the LP
/// point pays off, while the uninformed seeds repeat the pre-LP run. Without one, every start
/// takes an even share of what is left. Unused work flows forward either way.
fn start_slice_sub_ticks(
    avail: u64,
    start_idx: usize,
    starts: usize,
    relaxation: Option<&space::Relaxed>,
) -> u64 {
    if start_idx == 0 && relaxation.is_some() {
        return avail.max(1);
    }
    let starts_left = u64::try_from(starts.saturating_sub(start_idx).max(1)).unwrap_or(1);

    (avail / starts_left).max(1)
}

/// Fixes `col_slot` to `val` and propagates to a fixpoint inside the start's slice. A
/// propagation pass that pauses without exhausting the slice keeps the decision and leaves
/// its queue for the next step; an exhausted slice ends the start.
fn try_fix_shift_col(
    ctx: &ShiftPropCtx<'_>,
    (col_id, col_slot, val): (problem::column::Id, usize, i64),
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    walk: &mut FixWalk<'_, '_>,
) -> FixStep {
    let prev_entries = cur_trail.entries().len();
    apply_shift_val(walk.work_vals, &mut walk.undo_log, col_slot, val);
    let ok_lo = cur_trail.push_decision(trail::Literal::lower(col_id, val))
        != Ok(trail::TightenOutcome::Conflict);
    let ok_hi = ok_lo
        && cur_trail.propagate(
            trail::Literal::upper(col_id, val),
            trail::TrailReason::Decision,
        ) != Ok(trail::TightenOutcome::Conflict);
    if !ok_hi {
        return FixStep::Conflict;
    }
    let out = prop.propagate(
        cur_trail,
        ctx.st,
        ctx.level_id,
        None,
        walk.frame.clock_mut(),
    );
    match out {
        propagation::PropagateOutcome::Conflict { .. } => FixStep::Conflict,
        propagation::PropagateOutcome::BudgetExpired { .. } if walk.frame.is_expired() => {
            FixStep::Expired
        }
        propagation::PropagateOutcome::Consistent { .. }
        | propagation::PropagateOutcome::BudgetExpired { .. } => {
            for entry in cur_trail.entries().get(prev_entries..).unwrap_or(&[]) {
                let eslot = entry.column.slot();
                if let Some(nb) = cur_trail.box_of(entry.column)
                    && let Some(&cur_v) = walk.work_vals.get(eslot)
                {
                    let clamped = verify::clamp_i64_to_box(nb.lower, nb.upper, cur_v);
                    apply_shift_val(walk.work_vals, &mut walk.undo_log, eslot, clamped);
                }
            }
            FixStep::Holds
        }
    }
}

/// Candidate values for `col` ordered by distance from the current value, then objective
/// change, then value.
fn shift_candidates(
    ctx: &ShiftPropCtx<'_>,
    col: usize,
    cbox: &trail::ColBox,
    cur: i64,
    out: &mut Vec<i64>,
) {
    let (lo, hi) = verify::box_bounds_i64(cbox);
    let lp_val = ctx.relaxed.get(col).copied().unwrap_or(cur as f64);
    out.clear();
    out.push(cur);
    if lp_val.is_finite() {
        out.push(verify::round_f64_in_box(
            cbox.lower,
            cbox.upper,
            lp_val.floor(),
        ));
        out.push(verify::round_f64_in_box(
            cbox.lower,
            cbox.upper,
            lp_val.ceil(),
        ));
    }
    out.push(lo);
    out.push(hi);
    let col_cost = i128::from(ctx.obj_coeffs.get(col).copied().unwrap_or(0));
    out.sort_by(|&a, &b| {
        let da = a.abs_diff(cur);
        let db = b.abs_diff(cur);
        let ca = col_cost.saturating_mul(i128::from(a) - i128::from(cur));
        let cb = col_cost.saturating_mul(i128::from(b) - i128::from(cur));
        da.cmp(&db)
            .then_with(|| ca.cmp(&cb))
            .then_with(|| a.cmp(&b))
    });
    out.dedup();
}

/// Column order of one fixing pass: LP fractionality first (least fractional first in
/// confidence order, most fractional first otherwise), then the smallest domain first
/// (Haralick and Elliott's first-fail principle), then column index.
fn fixing_order(
    ctx: &ShiftPropCtx<'_>,
    cur_trail: &trail::Trail,
    frame: &mut clock::ClockFrame<'_>,
) -> Vec<usize> {
    let mut ordered: Vec<(u64, u128, usize)> = Vec::new();
    for (c, spec) in ctx.km.columns().iter().enumerate() {
        if spec.integrality != problem::column::Integrality::Integer {
            continue;
        }
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo >= hi {
            continue;
        }
        let rx = ctx.relaxed.get(c).copied().unwrap_or(0.0);
        let frac = if rx.is_finite() {
            (rx - rx.round()).abs()
        } else {
            0.5
        };
        let frac_q = ((frac.clamp(0.0, 1.0) * 1_000_000.0).round() as u64).min(1_000_000);
        ordered.push((frac_q, u128::from(hi.abs_diff(lo)), c));
    }
    let sort_log = usize::BITS
        .saturating_sub(ordered.len().max(1).leading_zeros())
        .max(1) as usize;
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(
            ctx.km
                .num_cols()
                .saturating_add(ordered.len().saturating_mul(sort_log).div_ceil(8))
                .max(1),
        )
        .unwrap_or(u64::MAX),
    );
    let confidence = ctx.confidence_order;
    ordered.sort_unstable_by(|a, b| {
        let by_frac = if confidence {
            a.0.cmp(&b.0)
        } else {
            b.0.cmp(&a.0)
        };
        by_frac
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    ordered.into_iter().map(|(_, _, c)| c).collect()
}

/// How one descent of a fixing pass ended.
enum Descent {
    /// Every integer column is fixed consistently.
    Complete,
    /// The slice is spent or the run was cancelled.
    Stopped,
    /// Every branch within the discrepancy depth hit a dead end; `deeper` reports whether a
    /// choice point with untried values lay below that depth.
    Exhausted { deeper: bool },
}

/// Fix-and-propagate with depth-bounded discrepancy search: descent `d` may revise only the
/// first `d` choice points and follows the value order below them, and `d` grows by one after
/// each exhausted descent until the start's slice is spent. Revising early decisions first
/// avoids the thrashing of unbounded chronological backtracking deep in the order. Walsh
/// (1997). Depth-bounded discrepancy search. IJCAI.
fn run_prop_fixing_pass(
    ctx: &mut ShiftPropCtx<'_>,
    cur_trail: &mut trail::Trail,
    prop: &mut propagation::Propagation,
    work_vals: &mut Vec<i64>,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) -> bool {
    let col_order = fixing_order(ctx, cur_trail, frame);
    if col_order.is_empty() {
        return true;
    }
    let base_trail = cur_trail.mark();
    let base_prop = prop.mark();
    let mut walk = FixWalk {
        work_vals,
        undo_log: Vec::new(),
        frame,
    };
    let mut deepest_pos = 0_usize;
    let mut deepest_vals: Vec<i64> = Vec::new();
    let mut depth_limit = 0_usize;
    let mut complete = false;
    loop {
        let descent = run_fixing_descent(
            ctx,
            &col_order,
            depth_limit,
            (cur_trail, &mut *prop),
            &mut walk,
            (&mut deepest_pos, &mut deepest_vals),
            cancel,
        );
        match descent {
            Descent::Complete => {
                complete = true;
                break;
            }
            Descent::Stopped | Descent::Exhausted { deeper: false } => break,
            Descent::Exhausted { deeper: true } => {
                cur_trail.rollback_to(base_trail);
                prop.rollback_to(base_prop);
                rollback_shift_vals(walk.work_vals, &mut walk.undo_log, 0);
                depth_limit = depth_limit.saturating_add(1);
            }
        }
    }
    if complete {
        return true;
    }
    if deepest_pos > 0 && !deepest_vals.is_empty() {
        *walk.work_vals = deepest_vals;
    }

    false
}

fn run_fixing_descent(
    ctx: &ShiftPropCtx<'_>,
    col_order: &[usize],
    depth_limit: usize,
    (cur_trail, prop): (&mut trail::Trail, &mut propagation::Propagation),
    walk: &mut FixWalk<'_, '_>,
    (deepest_pos, deepest_vals): (&mut usize, &mut Vec<i64>),
    cancel: Option<&clock::CancelToken>,
) -> Descent {
    let mut stack: Vec<ShiftBacktrackFrame> = Vec::new();
    let mut candidates: Vec<i64> = Vec::with_capacity(8);
    let mut deeper = false;
    let mut pos = 0_usize;
    while pos < col_order.len() {
        if walk.frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            return Descent::Stopped;
        }
        let Some(&col) = col_order.get(pos) else {
            break;
        };
        walk.frame.record(clock::CounterFamily::Scan, 1);
        let Some(spec) = ctx.km.columns().get(col) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let Some(cbox) = cur_trail.box_of(spec.id) else {
            pos = pos.saturating_add(1);
            continue;
        };
        let (lo, hi) = verify::box_bounds_i64(&cbox);
        if lo > hi {
            return Descent::Stopped;
        }
        if lo == hi {
            apply_shift_val(walk.work_vals, &mut walk.undo_log, col, lo);
            pos = pos.saturating_add(1);
            continue;
        }

        let cur = walk.work_vals.get(col).copied().unwrap_or(lo).clamp(lo, hi);
        shift_candidates(ctx, col, &cbox, cur, &mut candidates);
        let mut fixed_ok = false;
        let mut idx = 0_usize;
        while let Some(&val) = candidates.get(idx) {
            idx = idx.saturating_add(1);
            let t_mark = cur_trail.mark();
            let p_mark = prop.mark();
            let undo_len = walk.undo_log.len();
            match try_fix_shift_col(ctx, (spec.id, col, val), cur_trail, prop, walk) {
                FixStep::Holds => {
                    if idx < candidates.len() {
                        if stack.len() < depth_limit {
                            stack.push(ShiftBacktrackFrame {
                                pos,
                                col_id: spec.id,
                                col_slot: col,
                                trail_mark: t_mark,
                                prop_mark: p_mark,
                                undo_len,
                                remaining: candidates.get(idx..).unwrap_or(&[]).to_vec(),
                            });
                        } else {
                            deeper = true;
                        }
                    }
                    fixed_ok = true;
                    break;
                }
                FixStep::Conflict => {
                    cur_trail.rollback_to(t_mark);
                    prop.rollback_to(p_mark);
                    rollback_shift_vals(walk.work_vals, &mut walk.undo_log, undo_len);
                }
                FixStep::Expired => {
                    cur_trail.rollback_to(t_mark);
                    prop.rollback_to(p_mark);
                    rollback_shift_vals(walk.work_vals, &mut walk.undo_log, undo_len);
                    return Descent::Stopped;
                }
            }
        }
        if fixed_ok {
            pos = pos.saturating_add(1);
            continue;
        }

        if pos > *deepest_pos {
            *deepest_pos = pos;
            deepest_vals.clone_from(walk.work_vals);
            walk.frame.record(
                clock::CounterFamily::Scan,
                u64::try_from(deepest_vals.len().max(1)).unwrap_or(u64::MAX),
            );
        }
        let mut resumed = false;
        while let Some(top) = stack.pop() {
            if walk.frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
                return Descent::Stopped;
            }
            cur_trail.rollback_to(top.trail_mark);
            prop.rollback_to(top.prop_mark);
            rollback_shift_vals(walk.work_vals, &mut walk.undo_log, top.undo_len);
            let mut rest = top.remaining.iter().copied();
            while let Some(next_val) = rest.next() {
                let t_mark = cur_trail.mark();
                let p_mark = prop.mark();
                let undo_len = walk.undo_log.len();
                match try_fix_shift_col(
                    ctx,
                    (top.col_id, top.col_slot, next_val),
                    cur_trail,
                    prop,
                    walk,
                ) {
                    FixStep::Holds => {
                        let tail: Vec<i64> = rest.collect();
                        if !tail.is_empty() {
                            stack.push(ShiftBacktrackFrame {
                                pos: top.pos,
                                col_id: top.col_id,
                                col_slot: top.col_slot,
                                trail_mark: t_mark,
                                prop_mark: p_mark,
                                undo_len,
                                remaining: tail,
                            });
                        }
                        pos = top.pos.saturating_add(1);
                        resumed = true;
                        break;
                    }
                    FixStep::Conflict => {
                        cur_trail.rollback_to(t_mark);
                        prop.rollback_to(p_mark);
                        rollback_shift_vals(walk.work_vals, &mut walk.undo_log, undo_len);
                    }
                    FixStep::Expired => {
                        cur_trail.rollback_to(t_mark);
                        prop.rollback_to(p_mark);
                        rollback_shift_vals(walk.work_vals, &mut walk.undo_log, undo_len);
                        return Descent::Stopped;
                    }
                }
            }
            if resumed {
                break;
            }
        }
        if !resumed {
            return Descent::Exhausted { deeper };
        }
    }

    Descent::Complete
}

fn emit_shift_partial_or_current(
    km: &model::Model,
    current_vals: &[i64],
    best_partial: Option<&[i64]>,
    lp_policy: &policy::LpBridgePolicy,
    target: verify::CompletionTarget,
    cancel: Option<&clock::CancelToken>,
    clock: &mut clock::DetClock,
) -> Result<verify::RuleOutcome, heur::HeurError> {
    let first = verify::complete_or_defer_i64(km, current_vals, lp_policy, target, cancel, clock)?;
    if !matches!(first, verify::RuleOutcome::None) {
        return Ok(first);
    }
    if let Some(partial_vals) = best_partial
        && partial_vals != current_vals
    {
        return verify::complete_or_defer_i64(km, partial_vals, lp_policy, target, cancel, clock);
    }

    Ok(verify::RuleOutcome::None)
}

fn record_shift_outcome(
    outcome: verify::RuleOutcome,
    best: &mut Option<heur::PrimalCandidate>,
    skeletons: &mut Vec<verify::PendingSkeleton>,
    clock: &mut clock::DetClock,
) {
    match outcome {
        verify::RuleOutcome::Candidate(cand) => {
            let better = best
                .as_ref()
                .is_none_or(|prev| cand.objective < prev.objective);
            if better {
                *best = Some(cand);
            }
        }
        verify::RuleOutcome::PendingSkeletons(list) => {
            for skel in list {
                verify::push_unique_skeleton(skeletons, skel, clock);
            }
        }
        verify::RuleOutcome::None => {}
    }
}

#[cfg(test)]
mod tests {
    use milp_core::{clock, problem};

    use crate::kernel::model;
    use crate::policy;

    fn build_sparse_knapsack_shift(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let mut cols = Vec::with_capacity(n);
        for _ in 0..n {
            cols.push(b.add_integer(0, 4).expect("int"));
        }
        let mut obj_terms = Vec::with_capacity(n);
        for (i, &c) in cols.iter().enumerate() {
            obj_terms.push((c, if i % 2 == 0 { 1_i64 } else { 2_i64 }));
            if i + 1 < n {
                let Some(&c_next) = cols.get(i + 1) else {
                    continue;
                };
                b.add_linear(
                    [(c, 1_i64), (c_next, 1_i64)],
                    problem::scalar::LinearRange::between(3_i64, 6_i64).expect("range"),
                    problem::constraint::Origin::Model(problem::constraint::Tag::new(
                        u32::try_from(i).unwrap_or(0),
                    )),
                )
                .expect("pair row");
            }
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
    fn shift_solves_sparse_integer_chain_and_scales_linearly() {
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();

        let mut work = Vec::new();
        for &n in &[100_usize, 1_000_usize, 10_000_usize] {
            let km = build_sparse_knapsack_shift(n);
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_ticks(10_000_000));
            let cand = super::run_shift(&km, None, None, &lp_pol, cfg, None, frame.clock_mut())
                .expect("ok");
            let spent = frame.finish();
            assert!(cand.is_some(), "shift must find solution for n={n}");
            work.push(spent.max(1));
        }

        let w100 = work.first().copied().unwrap_or(1);
        let w10k = work.get(2).copied().unwrap_or(1);
        assert!(
            w10k <= w100.saturating_mul(250),
            "shift work should scale linearly: w100={w100}, w10k={w10k}"
        );
    }

    #[test]
    fn shift_aborts_promptly_on_tight_budget() {
        let km = build_sparse_knapsack_shift(2_000);
        let lp_pol = policy::LpBridgePolicy::default();
        let cfg = super::ShiftConfig::default();
        let mut setup_clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(4));
        let res = super::run_shift(&km, Some(&st), None, &lp_pol, cfg, None, frame.clock_mut())
            .expect("ok");
        let spent = frame.finish();
        assert!(res.is_none());
        assert!(spent <= 5_000, "tight budget overspent: {spent}");
    }

    #[test]
    fn shift_reserves_completion_budget_on_mixed_integer_model() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 1_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");
        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(24_576);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let res = super::run_shift(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::ShiftConfig::default().with_frame_budget(Some(budget)),
            None,
            frame.clock_mut(),
        )
        .expect("ok");
        let _ = frame.finish();
        assert!(
            res.is_some(),
            "shift with frame budget reserve must complete continuous columns"
        );
    }

    #[test]
    fn shift_deferred_completion_emits_skeleton_and_propagates_implications() {
        let mut b = problem::builder::Builder::new();
        let x0 = b.add_binary().expect("x0");
        let x1 = b.add_binary().expect("x1");
        let z = b.add_continuous(0_i64, 10_i64).expect("z");
        b.add_linear(
            [(x0, 1_i64), (x1, 1_i64)],
            problem::scalar::LinearRange::ge(1_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("cov");
        b.add_linear(
            [(x0, 2_i64), (x1, 3_i64), (z, -1_i64)],
            problem::scalar::LinearRange::le(0_i64),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(1)),
        )
        .expect("epi");
        b.add_level(
            problem::objective::Sense::Minimize,
            [(z, 1_i64)],
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("obj");

        let prob = b.build().expect("prob");
        let km = model::Model::from_problem(&prob).expect("km");
        let budget = clock::DetClock::work_units_to_sub_ticks(16_384);
        let mut clk =
            clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
        let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
        let out = super::run_shift_in_suite(
            &km,
            None,
            None,
            &policy::LpBridgePolicy::default(),
            super::ShiftSuiteOpts {
                cfg: super::ShiftConfig::default().with_frame_budget(Some(budget)),
                shared_model: None,
                local_boxes: None,
                defer_completion: true,
                active_slot: 0,
            },
            None,
            frame.clock_mut(),
        )
        .expect("shift ok");
        let _ = frame.finish();
        assert!(matches!(
            out,
            crate::heur::verify::RuleOutcome::PendingSkeletons(_)
        ));
    }

    /// `x + 2 * sum(z) = 2k + 1` with `x` first in the fixing order: fixing `x = 0` is
    /// refuted by bound propagation only after every `z` is fixed, so the pass must revise
    /// its first choice point rather than thrash over the late ones.
    fn build_parity_chain(n: usize) -> model::Model {
        let mut b = problem::builder::Builder::new();
        let x = b.add_binary().expect("x");
        let mut terms = vec![(x, 1_i64)];
        for _ in 0..n {
            terms.push((b.add_binary().expect("z"), 2_i64));
        }
        let rhs = i64::try_from(n).unwrap_or(0) + 1;
        b.add_linear(
            terms.clone(),
            problem::scalar::LinearRange::between(rhs, rhs).expect("range"),
            problem::constraint::Origin::Model(problem::constraint::Tag::new(0)),
        )
        .expect("parity row");
        b.add_level(
            problem::objective::Sense::Minimize,
            terms,
            0_i64,
            problem::objective::HoldRule::Exact,
        )
        .expect("level");
        let prob = b.build().expect("prob");
        model::Model::from_problem(&prob).expect("km")
    }

    #[test]
    fn shift_revises_early_decision_across_parity_ladder() {
        let lp_pol = policy::LpBridgePolicy::default();
        for &n in &[8_usize, 64, 512] {
            let km = build_parity_chain(n);
            let mut setup_clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let st = crate::kernel::structure::Structure::extract_from_model(&km, &mut setup_clk);
            let budget = clock::DetClock::work_units_to_sub_ticks(
                u64::try_from(n).unwrap_or(1).saturating_mul(4_096),
            );
            let mut clk =
                clock::DetClock::new(clock::WorkerId::new(0), clock::FamilyWeights::default());
            let mut frame = clk.push_frame(clock::QuantizedCap::from_sub_ticks(budget));
            let cand = super::run_shift(
                &km,
                Some(&st),
                None,
                &lp_pol,
                super::ShiftConfig::default().with_frame_budget(Some(budget)),
                None,
                frame.clock_mut(),
            )
            .expect("ok");
            let _ = frame.finish();
            assert!(cand.is_some(), "parity chain must be solved for n={n}");
        }
    }

    #[test]
    fn lp_confidence_start_keeps_the_remainder_across_budget_ladder() {
        let relaxed = milp_core::space::Relaxed::new(vec![0.5; 4]);
        for avail in [1_u64, 1_000, 1_000_000, u64::MAX / 8] {
            for starts in [1_usize, 2, 8] {
                assert_eq!(
                    super::start_slice_sub_ticks(avail, 0, starts, Some(&relaxed)),
                    avail
                );
                let even = (avail / u64::try_from(starts).unwrap_or(1)).max(1);
                assert_eq!(super::start_slice_sub_ticks(avail, 0, starts, None), even);
                if starts > 1 {
                    // Later starts split what the LP-confidence start left.
                    let left = u64::try_from(starts - 1).unwrap_or(1);
                    assert_eq!(
                        super::start_slice_sub_ticks(avail, 1, starts, Some(&relaxed)),
                        (avail / left).max(1)
                    );
                }
            }
        }
    }

    #[test]
    fn dirty_col_tracker_deduplicates_within_epoch_and_survives_wraparound() {
        let mut tracker = super::DirtyColTracker::new(4);
        assert!(tracker.push(1));
        assert!(!tracker.push(1));
        assert!(tracker.push(3));
        assert!(!tracker.push(3));
        assert_eq!(tracker.cols, vec![1, 3]);

        tracker.epoch = u32::MAX;
        tracker.clear_and_advance();
        assert_eq!(tracker.epoch, 1);
        assert!(tracker.cols.is_empty());
        assert!(tracker.push(1));
        assert!(tracker.push(2));
        assert!(!tracker.push(1));
        assert_eq!(tracker.cols, vec![1, 2]);
    }
}
