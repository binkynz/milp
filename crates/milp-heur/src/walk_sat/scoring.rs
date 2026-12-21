//! Exact piecewise-linear jump scoring, interval events, and deterministic scan pricing.

use milp_core::clock;
use milp_model::kernel::{model, trail};

use super::rows::{JumpScratch, ScoreView};
use super::{JUMP_LARGEST_COEFF, JUMP_LARGEST_VIOL};
use crate::{row_eval, verify};

#[inline]
pub(super) fn exact_interval_floor(num: i128, pos_den: i128) -> Option<i128> {
    if pos_den <= 0 {
        return None;
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(pos_den)) {
        return Some(i128::from(n.div_euclid(d)));
    }
    num.checked_div_euclid(pos_den)
}

#[inline]
pub(super) fn exact_interval_ceil(num: i128, pos_den: i128) -> Option<i128> {
    if pos_den <= 0 {
        return None;
    }
    if let (Ok(n), Ok(d)) = (i64::try_from(num), i64::try_from(pos_den)) {
        let (q, r) = (n / d, n % d);
        return Some(i128::from(q + i64::from(r > 0)));
    }
    let floor = num.checked_div_euclid(pos_den)?;
    let rem = num.checked_rem_euclid(pos_den)?;
    Some(floor.saturating_add(i128::from(rem != 0)))
}

pub(super) fn push_linear_interval_events(
    range: (Option<i128>, Option<i128>),
    act: i128,
    coeff: i128,
    weight: i128,
    least: i128,
    most: i128,
    state: &mut SweepAccum<'_>,
) -> bool {
    let mut skipped = false;
    let (r_lo, r_hi) = range;
    if coeff > 0 {
        if let Some(lo) = r_lo {
            if let Some(gap) = lo.checked_sub(act) {
                if gap.unsigned_abs() > JUMP_LARGEST_VIOL as u128 {
                    skipped = true;
                } else if let Some(end) = exact_interval_ceil(gap, coeff) {
                    let bw = weight.saturating_mul(gap);
                    let rw = weight.saturating_mul(-coeff);
                    if least < end {
                        state.start = state.start.saturating_add(bw);
                        state.slope = state.slope.saturating_add(rw);
                        if end <= most {
                            state
                                .events
                                .push((end, bw.saturating_neg(), rw.saturating_neg()));
                        }
                    }
                    state.candidates.push(end.saturating_sub(1));
                    state.candidates.push(end);
                } else {
                    skipped = true;
                }
            } else {
                skipped = true;
            }
        }
        if let Some(hi) = r_hi {
            if let Some(gap) = hi.checked_sub(act) {
                if gap.unsigned_abs() > JUMP_LARGEST_VIOL as u128 {
                    skipped = true;
                } else if let Some(end) = exact_interval_floor(gap, coeff) {
                    let bw = weight.saturating_mul(gap.saturating_neg());
                    let rw = weight.saturating_mul(coeff);
                    if least > end {
                        state.start = state.start.saturating_add(bw);
                        state.slope = state.slope.saturating_add(rw);
                    } else if end < most {
                        state.events.push((end.saturating_add(1), bw, rw));
                    }
                    state.candidates.push(end);
                    state.candidates.push(end.saturating_add(1));
                } else {
                    skipped = true;
                }
            } else {
                skipped = true;
            }
        }
    } else {
        let a = coeff.abs();
        if let Some(hi) = r_hi {
            if let Some(gap) = act.checked_sub(hi) {
                if gap.unsigned_abs() > JUMP_LARGEST_VIOL as u128 {
                    skipped = true;
                } else if let Some(end) = exact_interval_ceil(gap, a) {
                    let bw = weight.saturating_mul(gap);
                    let rw = weight.saturating_mul(coeff);
                    if least < end {
                        state.start = state.start.saturating_add(bw);
                        state.slope = state.slope.saturating_add(rw);
                        if end <= most {
                            state
                                .events
                                .push((end, bw.saturating_neg(), rw.saturating_neg()));
                        }
                    }
                    state.candidates.push(end.saturating_sub(1));
                    state.candidates.push(end);
                } else {
                    skipped = true;
                }
            } else {
                skipped = true;
            }
        }
        if let Some(lo) = r_lo {
            if let Some(gap) = act.checked_sub(lo) {
                if gap.unsigned_abs() > JUMP_LARGEST_VIOL as u128 {
                    skipped = true;
                } else if let Some(end) = exact_interval_floor(gap, a) {
                    let bw = weight.saturating_mul(gap.saturating_neg());
                    let rw = weight.saturating_mul(-coeff);
                    if least > end {
                        state.start = state.start.saturating_add(bw);
                        state.slope = state.slope.saturating_add(rw);
                    } else if end < most {
                        state.events.push((end.saturating_add(1), bw, rw));
                    }
                    state.candidates.push(end);
                    state.candidates.push(end.saturating_add(1));
                } else {
                    skipped = true;
                }
            } else {
                skipped = true;
            }
        }
    }
    skipped
}

pub(super) struct SweepAccum<'a> {
    pub(super) start: i128,
    pub(super) slope: i128,
    pub(super) events: &'a mut Vec<(i128, i128, i128)>,
    pub(super) candidates: &'a mut Vec<i128>,
}

pub(super) fn linear_row_saving(
    range: (Option<i128>, Option<i128>),
    weight: u64,
    before: i128,
    coeff: i64,
    shift: i128,
) -> i128 {
    let now = row_eval::range_exact_violation_i128(range, before);
    if now > JUMP_LARGEST_VIOL as u128 {
        return 0;
    }
    let moved = before.saturating_add(i128::from(coeff).saturating_mul(shift));
    let after = row_eval::range_exact_violation_i128(range, moved);
    let w = i128::from(weight);
    let now_s = i128::try_from(now).unwrap_or(i128::MAX / 4);
    let after_s = i128::try_from(after).unwrap_or(i128::MAX / 4);

    w.saturating_mul(now_s)
        .saturating_sub(w.saturating_mul(after_s))
}

pub(super) fn compute_best_jump_with_scratch(
    ctx: &ScoreView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    scratch: &mut JumpScratch,
) -> (Option<i128>, i128, u64) {
    let Some(spec) = ctx.km.columns().get(col) else {
        return (None, 0, 1);
    };
    let (blo, bhi) = verify::box_bounds_i64(cbox);
    let least = i128::from(blo) - i128::from(cur_val);
    let most = i128::from(bhi) - i128::from(cur_val);
    if least >= most {
        return (None, 0, 1);
    }

    let entries = ctx.km.col_linear_entries(spec.id);
    let has_cutoff_term =
        ctx.cutoff.is_some() && ctx.obj_coeffs.get(col).copied().unwrap_or(0) != 0;
    let sweep_work = u64::try_from(entries.len())
        .unwrap_or(u64::MAX)
        .saturating_add(u64::from(has_cutoff_term))
        .saturating_mul(3)
        .saturating_add(1);
    let events = &mut scratch.events;
    events.clear();
    let candidates = &mut scratch.candidates;
    candidates.clear();
    candidates.extend([least, most, -1, 1, -i128::from(cur_val)]);

    let mut cur_viol_sum = 0_i128;
    let mut any_inverted_or_skipped = false;
    let mut accum = SweepAccum {
        start: 0,
        slope: 0,
        events,
        candidates,
    };

    for entry in entries {
        if entry.coeff == 0 {
            continue;
        }
        let coeff = i128::from(entry.coeff);
        if coeff.abs() > JUMP_LARGEST_COEFF {
            any_inverted_or_skipped = true;
            continue;
        }
        if !ctx.inc.is_linear_active(entry.row_slot) {
            continue;
        }
        let Some(act) = ctx.inc.linear_activity(entry.row_slot) else {
            any_inverted_or_skipped = true;
            continue;
        };
        let range = ctx.inc.linear_range(entry.row_slot);
        if let (Some(lo), Some(hi)) = range
            && lo > hi
        {
            any_inverted_or_skipped = true;
        }
        let v0 = row_eval::range_exact_violation_i128(range, act);
        if v0 > JUMP_LARGEST_VIOL as u128 {
            any_inverted_or_skipped = true;
            continue;
        }
        let w = i128::from(ctx.lin_weights.get(entry.row_slot).copied().unwrap_or(1));
        cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
        any_inverted_or_skipped |=
            push_linear_interval_events(range, act, coeff, w, least, most, &mut accum);
    }

    if let Some(cut) = ctx.cutoff {
        let oc = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
        if oc != 0 && i128::from(oc).abs() <= JUMP_LARGEST_COEFF {
            let v0 = cut.violation_at(cut.act);
            if v0 <= JUMP_LARGEST_VIOL as u128 {
                let w = i128::from(cut.weight);
                cur_viol_sum = cur_viol_sum.saturating_add(w.saturating_mul(v0 as i128));
                any_inverted_or_skipped |= push_linear_interval_events(
                    (None, Some(cut.target)),
                    cut.act,
                    i128::from(oc),
                    w,
                    least,
                    most,
                    &mut accum,
                );
            } else {
                any_inverted_or_skipped = true;
            }
        }
    }

    let (mut start, mut slope) = (accum.start, accum.slope);

    let touches_ind_card = !ctx.km.literal_indicator_slots(spec.id).is_empty()
        || !ctx.km.col_indicator_payload_entries(spec.id).is_empty()
        || !ctx.km.col_cardinality_slots(spec.id).is_empty();

    candidates.retain(|&s| s != 0 && least <= s && s <= most);
    candidates.sort_unstable();
    candidates.dedup();
    if candidates.is_empty() {
        return (None, 0, sweep_work);
    }

    if touches_ind_card || any_inverted_or_skipped {
        let exact_work = u64::try_from(candidates.len())
            .unwrap_or(u64::MAX)
            .saturating_mul(column_touches(ctx.km, col).saturating_add(1));
        let work = sweep_work.saturating_add(exact_work);
        let mut best: Option<(i128, i128)> = None;
        for &s in candidates.iter() {
            let Some(s_i64) = i64::try_from(s).ok() else {
                continue;
            };
            let next_v =
                verify::clamp_i64_to_box(cbox.lower, cbox.upper, cur_val.saturating_add(s_i64));
            if next_v == cur_val {
                continue;
            }
            let exact_shift = i128::from(next_v) - i128::from(cur_val);
            let mut saving =
                -ctx.inc
                    .delta_weighted_violation(ctx.km, col, cur_val, next_v, ctx.lin_weights);
            if let Some(cut) = ctx.cutoff {
                let oc = ctx.obj_coeffs.get(col).copied().unwrap_or(0);
                if oc != 0 {
                    saving = saving.saturating_add(cut.saving_for_move(oc, exact_shift));
                }
            }
            if best.is_none_or(|(bs, bt)| {
                saving > bs
                    || (saving == bs
                        && (exact_shift.abs() < bt.abs()
                            || (exact_shift.abs() == bt.abs() && exact_shift < bt)))
            }) {
                best = Some((saving, exact_shift));
            }
        }
        return match best {
            Some((score, shift)) => (Some(shift), score, work),
            None => (None, 0, work),
        };
    }

    events.sort_unstable();
    let mut next_idx = 0_usize;
    let mut best: Option<(i128, i128)> = None;

    for &shift in candidates.iter() {
        while let Some(&(at, d_start, d_slope)) = events.get(next_idx) {
            if at > shift {
                break;
            }
            start = start.saturating_add(d_start);
            slope = slope.saturating_add(d_slope);
            next_idx += 1;
        }
        let summed = start.saturating_add(slope.saturating_mul(shift));
        if best.is_none_or(|(held, at)| {
            summed < held
                || (summed == held
                    && (shift.abs() < at.abs() || (shift.abs() == at.abs() && shift < at)))
        }) {
            best = Some((summed, shift));
        }
    }

    match best {
        Some((best_summed, shift)) => {
            let saving = cur_viol_sum.saturating_sub(best_summed);
            (Some(shift), saving, sweep_work)
        }
        None => (None, 0, sweep_work),
    }
}

pub(super) fn evaluate_i64_obj(obj_coeffs: &[i64], vals: &[i64]) -> i128 {
    obj_coeffs
        .iter()
        .zip(vals.iter().copied().chain(std::iter::repeat(0)))
        .fold(0_i128, |acc, (&c, v)| {
            acc.saturating_add(i128::from(c).saturating_mul(i128::from(v)))
        })
}

/// Charges one dense pass over `len` contiguous entries (allocation, copy, or linear scan) at
/// the walk's dense-scan rate of one [`clock::CounterFamily::Scan`] operation per 8 entries.
pub(super) fn charge_dense_scan(frame: &mut clock::ClockFrame<'_>, len: usize) {
    frame.record(
        clock::CounterFamily::Scan,
        u64::try_from(len.div_ceil(8).max(1)).unwrap_or(u64::MAX),
    );
}

/// Charges every whole dense-scan operation accumulated in `backlog` (one per 8 entries, the
/// rate of [`charge_dense_scan`]), keeps the sub-operation remainder, and reports whether the
/// frame has expired so a row-by-row scan can stop smoothly with the work already done.
pub(super) fn charge_scan_backlog(frame: &mut clock::ClockFrame<'_>, backlog: &mut usize) -> bool {
    let whole = *backlog / 8;
    if whole > 0 {
        frame.record(
            clock::CounterFamily::Scan,
            u64::try_from(whole).unwrap_or(u64::MAX),
        );
        *backlog %= 8;
    }
    frame.is_expired()
}

/// Number of linear, indicator, and cardinality incidences of `col`: the exact entry count
/// touched by one `IncrementalRows::delta_weighted_violation` or `update_column` call.
pub(super) fn column_touches(km: &model::Model, col: usize) -> u64 {
    let Some(spec) = km.columns().get(col) else {
        return 1;
    };
    let touches = km
        .col_linear_entries(spec.id)
        .len()
        .saturating_add(km.literal_indicator_slots(spec.id).len())
        .saturating_add(km.col_indicator_payload_entries(spec.id).len())
        .saturating_add(km.col_cardinality_slots(spec.id).len())
        .max(1);
    u64::try_from(touches).unwrap_or(u64::MAX)
}
