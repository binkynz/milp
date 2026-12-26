//! Priority-queue breakpoint neighborhood step and width synchronization helpers.

use milp_core::{clock, problem};
use milp_model::kernel::{model, trail};

use crate::{row_eval, verify};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ShiftQueueItem {
    pub(super) score_improvement: i128,
    pub(super) neg_obj_gain: i128,
    pub(super) rev_col: usize,
    pub(super) stamp: u64,
    pub(super) col: usize,
    pub(super) next_val: i64,
}

pub(super) struct WidthSyncCursor {
    cursor: usize,
    stride: usize,
}

pub(super) struct DirtyColTracker {
    pub(super) cols: Vec<usize>,
    mark: Vec<u32>,
    pub(super) epoch: u32,
}

impl DirtyColTracker {
    pub(super) fn new(ncols: usize) -> Self {
        Self {
            cols: Vec::new(),
            mark: vec![0_u32; ncols],
            epoch: 1,
        }
    }

    pub(super) fn push(&mut self, col: usize) -> bool {
        if let Some(slot) = self.mark.get_mut(col)
            && *slot != self.epoch
        {
            *slot = self.epoch;
            self.cols.push(col);
            return true;
        }

        false
    }

    pub(super) fn clear_and_advance(&mut self) {
        self.cols.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.mark.fill(0);
            self.epoch = 1;
        }
    }
}

pub(super) struct SyncBuffers<'a> {
    pub(super) vals: &'a mut [i64],
    pub(super) inc: &'a mut row_eval::IncrementalRows,
    pub(super) col_stamps: &'a mut [u64],
    pub(super) dirty: &'a mut DirtyColTracker,
}

impl WidthSyncCursor {
    pub(super) fn new(stride: usize) -> Self {
        Self {
            cursor: 0,
            stride: stride.max(1),
        }
    }

    pub(super) fn sync_chunk(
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

pub(super) fn bump_neighbors(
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

pub(super) struct CachedLinearRow {
    cur_act: i128,
    lo: i128,
    hi: i128,
    old_v: u128,
    coeff: i64,
}

pub(super) struct IntegerStepView<'a> {
    pub(super) km: &'a model::Model,
    pub(super) inc: &'a row_eval::IncrementalRows,
    pub(super) obj_coeffs: &'a [i64],
}

/// Adds `cand`, clamped to the box, unless it is the current value or already listed.
fn push_candidate(candidates: &mut Vec<i64>, cbox: &trail::ColBox, cur_val: i64, cand: i64) {
    let clamped = verify::clamp_i64_to_box(cbox.lower, cbox.upper, cand);
    if clamped != cur_val && !candidates.contains(&clamped) {
        candidates.push(clamped);
    }
}

/// Adds the values around which a row of activity `act` and coefficient `a` meets either side of
/// its `range`.
fn push_row_breakpoints(
    candidates: &mut Vec<i64>,
    cbox: &trail::ColBox,
    cur_val: i64,
    range: (Option<i128>, Option<i128>),
    act: i128,
    a: i128,
) {
    for rhs in [range.0, range.1].into_iter().flatten() {
        let Some(slack) = rhs.checked_sub(act) else {
            continue;
        };
        let Some((step_floor, rem)) = euclid_div_rem_i128(slack, a) else {
            continue;
        };
        let step_ceil = if rem == 0 {
            step_floor
        } else {
            let step_dir = if a > 0 { 1_i128 } else { -1_i128 };
            step_floor.checked_add(step_dir).unwrap_or(step_floor)
        };
        for delta in [step_floor, step_ceil] {
            if let Ok(d_i64) = i64::try_from(delta) {
                push_candidate(candidates, cbox, cur_val, cur_val.saturating_add(d_i64));
            }
        }
    }
}
pub(super) fn best_integer_step_for_col(
    view: &IntegerStepView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    candidates: &mut Vec<i64>,
    row_cache: &mut Vec<CachedLinearRow>,
    frame: &mut clock::ClockFrame<'_>,
) -> Option<(i128, i128, i64)> {
    let km = view.km;
    let inc = view.inc;
    let obj_coeffs = view.obj_coeffs;
    let spec = km.columns().get(col)?;
    if spec.integrality != problem::column::Integrality::Integer {
        return None;
    }
    let (lo, hi) = verify::box_bounds_i64(cbox);
    if lo >= hi {
        return None;
    }

    candidates.clear();
    for cand in [
        lo,
        hi,
        cur_val.saturating_sub(1),
        cur_val.saturating_add(1),
        0,
    ] {
        push_candidate(candidates, cbox, cur_val, cand);
    }

    let entries = km.col_linear_entries(spec.id);
    let pure_linear = inc.linear.active.is_empty()
        && km.literal_indicator_slots(spec.id).is_empty()
        && km.col_indicator_payload_entries(spec.id).is_empty()
        && km.col_cardinality_slots(spec.id).is_empty();
    if pure_linear {
        row_cache.clear();
    }
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(entries.len().div_ceil(8).max(1)).unwrap_or(1),
    );
    let num_linear = km.num_linear();
    let lin_acts = inc.linear.acts.as_slice();
    let lin_ovf = inc.linear.overflowed.as_slice();
    let lin_ranges = inc.linear.ranges.as_slice();
    for entry in entries {
        if frame.is_expired() {
            break;
        }
        let r = entry.row_slot;
        if r >= num_linear || !inc.is_linear_active(r) || lin_ovf.get(r).copied().unwrap_or(true) {
            continue;
        }
        let Some(&act) = lin_acts.get(r) else {
            continue;
        };
        let a = i128::from(entry.coeff);
        if a == 0 {
            continue;
        }
        let range = lin_ranges.get(r).copied().unwrap_or((None, None));
        if pure_linear {
            row_cache.push(CachedLinearRow {
                cur_act: act,
                lo: range.0.unwrap_or(i128::MIN),
                hi: range.1.unwrap_or(i128::MAX),
                old_v: row_eval::range_exact_violation_i128(range, act),
                coeff: entry.coeff,
            });
        }
        push_row_breakpoints(candidates, cbox, cur_val, range, act, a);
    }

    let mut best: Option<(i128, i128, i64)> = None;
    let inc_total_viol = inc.total_violated();
    let obj_c = i128::from(obj_coeffs.get(col).copied().unwrap_or(0));
    let cur_i128 = i128::from(cur_val);
    let deg_work = u64::try_from(entries.len().div_ceil(4).max(1)).unwrap_or(1);
    for &cand in candidates.iter() {
        if frame.is_expired() {
            break;
        }
        frame.record(clock::CounterFamily::Polish, deg_work);
        let delta_v = if pure_linear {
            eval_cached_linear_delta(row_cache, i128::from(cand) - cur_i128)
        } else {
            inc.delta_weighted_violation(km, col, cur_val, cand, &[])
        };
        let obj_d = obj_c.saturating_mul(i128::from(cand) - cur_i128);
        let improv = -delta_v;
        let better = if improv > 0 {
            true
        } else {
            improv == 0 && inc_total_viol == 0 && obj_d < 0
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

pub(super) fn eval_cached_linear_delta(row_cache: &[CachedLinearRow], delta: i128) -> i128 {
    let mut net = 0_i128;
    for row in row_cache {
        // `i64` coeff times the difference of two `i64` values always fits in `i128`.
        let d_act = i128::from(row.coeff).wrapping_mul(delta);
        let new_v = match row.cur_act.checked_add(d_act) {
            Some(new_act) if new_act < row.lo => row.lo.abs_diff(new_act),
            Some(new_act) if new_act > row.hi => new_act.abs_diff(row.hi),
            Some(_) => 0,
            None => u128::MAX,
        };
        if new_v == row.old_v {
            continue;
        }
        let signed_diff = if new_v >= row.old_v {
            i128::try_from(new_v - row.old_v).unwrap_or(i128::MAX / 4)
        } else {
            -i128::try_from(row.old_v - new_v).unwrap_or(i128::MAX / 4)
        };
        net = net.saturating_add(signed_diff);
    }

    net
}

#[inline]
fn euclid_div_rem_i128(num: i128, den: i128) -> Option<(i128, i128)> {
    if den == 0 {
        return None;
    }
    if den == 1 {
        return Some((num, 0));
    }
    if den == -1 {
        return num.checked_neg().map(|q| (q, 0));
    }
    if let (Ok(n64), Ok(d64)) = (i64::try_from(num), i64::try_from(den)) {
        return Some((
            i128::from(n64.div_euclid(d64)),
            i128::from(n64.rem_euclid(d64)),
        ));
    }
    Some((num.checked_div_euclid(den)?, num.checked_rem_euclid(den)?))
}
