//! Binary unit-shift fast path, exact fallback candidate scoring, and event-sweep reduction.

use milp_model::kernel::trail;

use super::super::rows;
use crate::{row_eval, verify};

const MAX_VIOL_U128: u128 = super::super::JUMP_LARGEST_VIOL as u128;
const MAX_COEFF_U64: u64 = super::super::JUMP_LARGEST_COEFF as u64;

/// Checks current violation, gap-limit feasibility, and post-shift violation for one row under
/// a unit shift (`+coeff` or `-coeff`) in a single pass over the row bounds.
#[inline]
fn eval_unit_shift_row(
    range: (Option<i128>, Option<i128>),
    act: i128,
    coeff_pos: bool,
    delta: i128,
) -> Option<(i128, i128)> {
    let (r_lo, r_hi) = range;
    if let (Some(lo), Some(hi)) = (r_lo, r_hi)
        && lo > hi
    {
        return None;
    }

    let (v0_lo, v1_lo) = if let Some(lo) = r_lo {
        let gap = if coeff_pos {
            lo.checked_sub(act)?
        } else {
            act.checked_sub(lo)?
        };
        if gap.unsigned_abs() > MAX_VIOL_U128 {
            return None;
        }
        let lo_diff = if coeff_pos { gap } else { -gap };
        (lo_diff.max(0), (lo_diff - delta).max(0))
    } else {
        (0, 0)
    };
    let (v0_hi, v1_hi) = if let Some(hi) = r_hi {
        let gap = if coeff_pos {
            hi.checked_sub(act)?
        } else {
            act.checked_sub(hi)?
        };
        if gap.unsigned_abs() > MAX_VIOL_U128 {
            return None;
        }
        let hi_diff = if coeff_pos { gap } else { -gap };
        ((-hi_diff).max(0), (delta - hi_diff).max(0))
    } else {
        (0, 0)
    };
    let v0 = if v0_lo > 0 { v0_lo } else { v0_hi };
    let v1 = if v1_lo > 0 { v1_lo } else { v1_hi };
    Some((v0, v1))
}

/// Evaluates a binary column's unique unit shift (`+1` or `-1`) when it touches no indicator or
/// cardinality constraints, returning `None` if any row must fall back to exact evaluation.
#[inline]
pub(super) fn try_binary_unit_shift(
    ctx: &rows::ScoreView<'_>,
    entries: &[milp_model::kernel::model::ColRowEntry],
    col_oc: i64,
    shift: i128,
) -> Option<i128> {
    let filter_active = ctx.inc.mode() == row_eval::RowFilterMode::PureIntegerRows;
    let active_linear = ctx.inc.linear.active.as_slice();
    let overflowed = ctx.inc.linear.overflowed.as_slice();
    let acts = ctx.inc.linear.acts.as_slice();
    let ranges = ctx.inc.linear.ranges.as_slice();
    let lin_weights = ctx.lin_weights;
    let shift_pos = shift > 0;

    let mut cur_viol_sum = 0_i128;
    let mut next_viol_sum = 0_i128;
    if !filter_active {
        let n_acts = acts.len();
        for entry in entries {
            if entry.coeff == 0 {
                continue;
            }
            if entry.coeff.unsigned_abs() > MAX_COEFF_U64 {
                return None;
            }
            let r = entry.row_slot;
            if r >= n_acts {
                continue;
            }
            if overflowed.get(r).copied().unwrap_or(true) {
                return None;
            }
            let &act = acts.get(r)?;
            let range = ranges.get(r).copied().unwrap_or((None, None));
            let coeff = i128::from(entry.coeff);
            let delta = if shift_pos { coeff } else { -coeff };
            let (v0, v1) = eval_unit_shift_row(range, act, entry.coeff > 0, delta)?;
            let w = lin_weights.get(r).copied().unwrap_or(1);
            if w <= (1_u64 << 63) {
                let wi = i128::from(w);
                cur_viol_sum = cur_viol_sum.saturating_add(wi * v0);
                next_viol_sum = next_viol_sum.saturating_add(wi * v1);
            } else {
                cur_viol_sum = cur_viol_sum.saturating_add(super::mul_weight_i128(w, v0));
                next_viol_sum = next_viol_sum.saturating_add(super::mul_weight_i128(w, v1));
            }
        }
    } else {
        for entry in entries {
            if entry.coeff == 0 {
                continue;
            }
            if entry.coeff.unsigned_abs() > MAX_COEFF_U64 {
                return None;
            }
            let r = entry.row_slot;
            if !active_linear.get(r).copied().unwrap_or(false) {
                continue;
            }
            if overflowed.get(r).copied().unwrap_or(true) {
                return None;
            }
            let &act = acts.get(r)?;
            let range = ranges.get(r).copied().unwrap_or((None, None));
            let coeff = i128::from(entry.coeff);
            let delta = if shift_pos { coeff } else { -coeff };
            let (v0, v1) = eval_unit_shift_row(range, act, entry.coeff > 0, delta)?;
            let w = lin_weights.get(r).copied().unwrap_or(1);
            if w <= (1_u64 << 63) {
                let wi = i128::from(w);
                cur_viol_sum = cur_viol_sum.saturating_add(wi * v0);
                next_viol_sum = next_viol_sum.saturating_add(wi * v1);
            } else {
                cur_viol_sum = cur_viol_sum.saturating_add(super::mul_weight_i128(w, v0));
                next_viol_sum = next_viol_sum.saturating_add(super::mul_weight_i128(w, v1));
            }
        }
    }

    if let Some(cut) = ctx.cutoff
        && col_oc != 0
        && col_oc.unsigned_abs() <= MAX_COEFF_U64
    {
        let oc = i128::from(col_oc);
        let delta = if shift_pos { oc } else { -oc };
        let (v0, v1) = eval_unit_shift_row((None, Some(cut.target)), cut.act, col_oc > 0, delta)?;
        cur_viol_sum = cur_viol_sum.saturating_add(super::mul_weight_i128(cut.weight, v0));
        next_viol_sum = next_viol_sum.saturating_add(super::mul_weight_i128(cut.weight, v1));
    }

    Some(cur_viol_sum.saturating_sub(next_viol_sum))
}

/// Evaluates candidate shifts directly through [`row_eval::IncrementalRows::delta_weighted_violation`]
/// when a column touches indicators/cardinalities or any row was skipped during event generation.
pub(super) fn eval_fallback_candidates(
    ctx: &rows::ScoreView<'_>,
    col: usize,
    cur_val: i64,
    cbox: &trail::ColBox,
    col_oc: i64,
    candidates: &[i128],
    sweep_work: u64,
) -> (Option<i128>, i128, u64) {
    let exact_work = u64::try_from(candidates.len())
        .unwrap_or(u64::MAX)
        .saturating_mul(super::column_touches(ctx.km, col).saturating_add(1));
    let work = sweep_work.saturating_add(exact_work);
    let mut best: Option<(i128, i128)> = None;
    for &s in candidates {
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
        if let Some(cut) = ctx.cutoff
            && col_oc != 0
        {
            saving = saving.saturating_add(cut.saving_for_move(col_oc, exact_shift));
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
    match best {
        Some((score, shift)) => (Some(shift), score, work),
        None => (None, 0, work),
    }
}

/// Sweeps sorted piecewise-linear breakpoints across sorted candidate shifts to pick the best
/// landing shift and saving.
pub(super) fn sweep_events_best(
    mut start: i128,
    mut slope: i128,
    cur_viol_sum: i128,
    events: &mut [(i128, i128, i128)],
    candidates: &[i128],
    sweep_work: u64,
) -> (Option<i128>, i128, u64) {
    if events.len() > 1 {
        events.sort_unstable();
    }
    let mut next_idx = 0_usize;
    let mut best: Option<(i128, i128)> = None;

    for &shift in candidates {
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
