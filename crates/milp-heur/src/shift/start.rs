//! Reusable per-start scratch buffers, seeding, and local priority-queue repair
//! backing [`super::run_shift_in_suite`].

use std::collections::BinaryHeap;

use milp_core::{clock, space};
use milp_model::kernel::{model, structure, trail};

use super::{local_step, prop_pass};
use crate::{row_eval, verify};

/// Buffers reused across every start of one shift-and-propagate invocation.
pub(super) struct ShiftScratch {
    pub(super) vals: Vec<i64>,
    pub(super) col_stamps: Vec<u64>,
    pub(super) heap: BinaryHeap<local_step::ShiftQueueItem>,
    pub(super) dirty: local_step::DirtyColTracker,
    pub(super) cand_buf: Vec<i64>,
    pub(super) row_cache: Vec<local_step::CachedLinearRow>,
    pub(super) active_trail: trail::Trail,
    pub(super) active_base_mark: trail::TrailMark,
    pub(super) prop_scratch: prop_pass::PropPassScratch,
}

impl ShiftScratch {
    pub(super) fn new(ncols: usize, base_trail: &trail::Trail) -> Self {
        let active_trail = base_trail.clone();
        let active_base_mark = active_trail.mark();
        Self {
            vals: vec![0_i64; ncols],
            col_stamps: vec![0_u64; ncols],
            heap: BinaryHeap::new(),
            dirty: local_step::DirtyColTracker::new(ncols),
            cand_buf: Vec::with_capacity(8),
            row_cache: Vec::with_capacity(16),
            active_trail,
            active_base_mark,
            prop_scratch: prop_pass::PropPassScratch::default(),
        }
    }

    pub(super) fn reset_repair(&mut self) {
        self.col_stamps.fill(0);
        self.heap.clear();
        self.dirty.clear_and_advance();
    }
}

pub(super) struct SeedCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) st: &'a structure::Structure,
    pub(super) base_trail: &'a trail::Trail,
    pub(super) obj_coeffs: &'a [i64],
    pub(super) relaxed_vec: &'a [f64],
    pub(super) has_relaxation: bool,
    pub(super) start_idx: usize,
}

/// Seeds `vals` for `start_idx` using exact bounds from `base_trail`, preserving
/// zero defaults if `frame` expires mid-loop.
pub(super) fn seed_start_values(
    ctx: &SeedCtx<'_>,
    vals: &mut [i64],
    frame: &mut clock::ClockFrame<'_>,
) {
    vals.fill(0);
    for (c, (spec, target_v)) in ctx.km.columns().iter().zip(vals.iter_mut()).enumerate() {
        if frame.is_expired() {
            break;
        }
        let cbox = ctx.base_trail.box_of(spec.id).unwrap_or(trail::ColBox {
            lower: spec.lower,
            upper: spec.upper,
            integrality: spec.integrality,
        });
        let obj_c = ctx.obj_coeffs.get(c).copied().unwrap_or(0);
        let locks = ctx.st.locks.get(spec.id);
        let init_v = match ctx.start_idx {
            0 => {
                let rx = ctx.relaxed_vec.get(c).copied().unwrap_or(0.0);
                verify::round_f64_in_box(cbox.lower, cbox.upper, rx)
            }
            1 => verify::initial_integer_seed_in_box(&cbox, obj_c, locks),
            2 => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
            3 => cbox
                .upper
                .finite()
                .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)),
            4 => cbox
                .lower
                .finite()
                .unwrap_or_else(|| verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0)),
            5 => {
                if ctx.has_relaxation {
                    let rx = ctx.relaxed_vec.get(c).copied().unwrap_or(0.0);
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
                if ctx.has_relaxation {
                    let rx = ctx.relaxed_vec.get(c).copied().unwrap_or(0.0);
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
                (Some(lo), Some(hi)) => lo.checked_add_unsigned(hi.abs_diff(lo) / 2).unwrap_or(lo),
                _ => verify::clamp_i64_to_box(cbox.lower, cbox.upper, 0),
            },
        };
        *target_v = init_v;
    }
}

pub(super) struct RepairCtx<'a> {
    pub(super) km: &'a model::Model,
    pub(super) base_trail: &'a trail::Trail,
    pub(super) eval_boxes: &'a [trail::ColBox],
    pub(super) obj_coeffs: &'a [i64],
    pub(super) repair_passes: usize,
    pub(super) width_sync_stride: usize,
}

/// Runs the sparse `O(deg)` priority-queue local shift repair loop reusing
/// `scratch` buffers across starts.
pub(super) fn run_repair_loop(
    ctx: &RepairCtx<'_>,
    inc: &mut row_eval::IncrementalRows,
    scratch: &mut ShiftScratch,
    cancel: Option<&clock::CancelToken>,
    frame: &mut clock::ClockFrame<'_>,
) {
    let ncols = ctx.km.num_cols();
    let cols = ctx.km.columns();
    scratch.reset_repair();
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(ncols.saturating_mul(2).div_ceil(8).max(1)).unwrap_or(1),
    );
    if inc.is_all_satisfied() {
        return;
    }

    let mut sync_cursor = local_step::WidthSyncCursor::new(ctx.width_sync_stride);
    let step_view = local_step::IntegerStepView {
        km: ctx.km,
        inc,
        obj_coeffs: ctx.obj_coeffs,
    };
    for (c, cbox) in ctx.eval_boxes.iter().enumerate() {
        if frame.is_expired() {
            break;
        }
        frame.record(clock::CounterFamily::Polish, 1);
        let cur_v = scratch.vals.get(c).copied().unwrap_or(0);
        if let Some((improv, neg_obj, next_v)) = local_step::best_integer_step_for_col(
            &step_view,
            c,
            cur_v,
            cbox,
            &mut scratch.cand_buf,
            &mut scratch.row_cache,
            frame,
        ) {
            scratch.heap.push(local_step::ShiftQueueItem {
                score_improvement: improv,
                neg_obj_gain: neg_obj,
                rev_col: ncols.saturating_sub(c),
                stamp: 0,
                col: c,
                next_val: next_v,
            });
        }
    }

    let max_moves = ncols.saturating_mul(ctx.repair_passes).max(16);
    let width_stride = ctx.width_sync_stride;
    for move_idx in 0..max_moves {
        if frame.is_expired() || clock::CancelToken::any_cancelled(cancel) {
            break;
        }
        if move_idx % width_stride == 0 {
            let mut buf = local_step::SyncBuffers {
                vals: &mut scratch.vals,
                inc,
                col_stamps: &mut scratch.col_stamps,
                dirty: &mut scratch.dirty,
            };
            sync_cursor.sync_chunk(ctx.km, ctx.base_trail, &mut buf, frame);
        }
        let step_view = local_step::IntegerStepView {
            km: ctx.km,
            inc,
            obj_coeffs: ctx.obj_coeffs,
        };
        for &dc in &scratch.dirty.cols {
            if frame.is_expired() {
                break;
            }
            let eval_work = cols.get(dc).map_or(1, |spec| {
                let deg = ctx
                    .km
                    .col_linear_entries(spec.id)
                    .len()
                    .saturating_add(ctx.km.literal_indicator_slots(spec.id).len())
                    .saturating_add(ctx.km.col_indicator_payload_entries(spec.id).len())
                    .saturating_add(ctx.km.col_cardinality_slots(spec.id).len());
                u64::try_from(deg.max(1)).unwrap_or(1)
            });
            frame.record(clock::CounterFamily::Polish, eval_work);
            if let (Some(&cur_v), Some(cbox), Some(&stamp)) = (
                scratch.vals.get(dc),
                ctx.eval_boxes.get(dc),
                scratch.col_stamps.get(dc),
            ) && let Some((improv, neg_obj, next_v)) = local_step::best_integer_step_for_col(
                &step_view,
                dc,
                cur_v,
                cbox,
                &mut scratch.cand_buf,
                &mut scratch.row_cache,
                frame,
            ) {
                scratch.heap.push(local_step::ShiftQueueItem {
                    score_improvement: improv,
                    neg_obj_gain: neg_obj,
                    rev_col: ncols.saturating_sub(dc),
                    stamp,
                    col: dc,
                    next_val: next_v,
                });
            }
        }
        scratch.dirty.clear_and_advance();

        let Some(top) = scratch.heap.pop() else {
            break;
        };
        frame.record(clock::CounterFamily::Polish, 1);
        if top.stamp != scratch.col_stamps.get(top.col).copied().unwrap_or(u64::MAX) {
            continue;
        }
        let cur_v = scratch.vals.get(top.col).copied().unwrap_or(0);
        if top.next_val == cur_v {
            continue;
        }
        if let Some(slot_ref) = scratch.vals.get_mut(top.col) {
            *slot_ref = top.next_val;
        }
        inc.update_column(ctx.km, top.col, cur_v, top.next_val, &scratch.vals, frame);
        local_step::bump_neighbors(
            ctx.km,
            top.col,
            &mut scratch.col_stamps,
            &mut scratch.dirty,
            frame,
        );
    }
}

/// Updates `best_partial` in place, reusing its backing vector when improved.
pub(super) fn update_best_partial(
    best_partial: &mut Option<(usize, Vec<i64>)>,
    inc_viol: usize,
    vals: &[i64],
) {
    match best_partial {
        Some((bv, buf)) if inc_viol < *bv => {
            *bv = inc_viol;
            buf.clear();
            buf.extend_from_slice(vals);
        }
        None => {
            *best_partial = Some((inc_viol, vals.to_vec()));
        }
        Some(_) => {}
    }
}

/// Slice of `avail` for start `start_idx`. With an LP point the first start follows it in
/// confidence order and keeps the whole remainder: its discrepancy revisions are where the LP
/// point pays off, while the uninformed seeds repeat the pre-LP run. Without one, every start
/// takes an even share of what is left. Unused work flows forward either way.
pub(super) fn start_slice_sub_ticks(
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
