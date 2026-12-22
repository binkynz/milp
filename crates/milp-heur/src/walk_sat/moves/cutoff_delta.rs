//! Fast `i64`-bounded unit-weight breakout bumping and objective-cutoff row score deltas.

use milp_core::clock;
use milp_model::kernel::model;

use super::super::{rows, scoring};
use super::delta;

/// Applies unit-weight saving increments for one violated row during breakout weight bumping.
pub(super) fn apply_unit_row_bump(
    terms: &[model::CsrTerm],
    cache: scoring::RowSavingCache,
    scores: &mut rows::JumpScores,
    frame: &mut clock::ClockFrame<'_>,
) {
    if !cache.is_valid() {
        delta::charge_skipped_terms(terms.len(), 1_024, 1, frame);
        return;
    }
    let act = cache.act();
    let i64_safe = act.unsigned_abs() < delta::I64_FAST_LIM;
    let range = cache.range();
    let mut s = delta::ScoreSlices::from_scores(scores);

    for chunk in terms.chunks(1_024) {
        match range {
            (Some(lo), None) if i64_safe && lo.unsigned_abs() < delta::I64_FAST_LIM => {
                let gap = (lo - act) as i64;
                let v0 = gap.max(0);
                s.scan_chunk(chunk, usize::MAX, |c, sh| {
                    delta::term_delta_i64_fast(c, sh).map_or_else(
                        || cache.saving_for_delta(scoring::term_delta_sat(c, sh)),
                        |d64| i128::from(v0 - gap.wrapping_sub(d64).max(0)),
                    )
                });
            }
            (None, Some(hi)) if i64_safe && hi.unsigned_abs() < delta::I64_FAST_LIM => {
                let gap = (act - hi) as i64;
                let v0 = gap.max(0);
                s.scan_chunk(chunk, usize::MAX, |c, sh| {
                    delta::term_delta_i64_fast(c, sh).map_or_else(
                        || cache.saving_for_delta(scoring::term_delta_sat(c, sh)),
                        |d64| i128::from(v0 - gap.wrapping_add(d64).max(0)),
                    )
                });
            }
            _ => s.scan_chunk(chunk, usize::MAX, |c, sh| {
                cache.saving_for_delta(scoring::term_delta_sat(c, sh))
            }),
        }
        frame.record(clock::CounterFamily::Polish, chunk.len() as u64);
        if chunk.len() == 1_024 && frame.is_expired() {
            break;
        }
    }
}

pub(super) struct CutoffDeltaCtx {
    pub(super) col: usize,
    pub(super) target: i128,
    pub(super) cut_w: u64,
    pub(super) before_act: i128,
    pub(super) after_act: i128,
    pub(super) has_ind_card: bool,
}

/// Applies objective-cutoff row score deltas across `obj_terms`.
///
/// Full 1,024-term chunks flush immediately with expiration checks. Any trailing partial chunk is
/// returned un-flushed so the caller can carry it into follow-up `skipped_cut` relands without
/// shifting `DetClock` expiration boundaries.
pub(super) fn apply_cutoff_deltas(
    ctx: &CutoffDeltaCtx,
    obj_terms: &[model::CsrTerm],
    scores: &mut rows::JumpScores,
    skipped_cut: &mut Vec<usize>,
    frame: &mut clock::ClockFrame<'_>,
) -> u64 {
    let (target, cut_w, before_act, after_act) =
        (ctx.target, ctx.cut_w, ctx.before_act, ctx.after_act);
    let viol_b_s = if before_act > target {
        i128::try_from(before_act.abs_diff(target)).unwrap_or(i128::MAX / 4)
    } else {
        0
    };
    let viol_a_s = if after_act > target {
        i128::try_from(after_act.abs_diff(target)).unwrap_or(i128::MAX / 4)
    } else {
        0
    };
    let i64_safe = before_act.unsigned_abs() < delta::I64_FAST_LIM
        && after_act.unsigned_abs() < delta::I64_FAST_LIM
        && target.unsigned_abs() < delta::I64_FAST_LIM;
    let b_gap = if i64_safe {
        (before_act - target) as i64
    } else {
        0
    };
    let a_gap = if i64_safe {
        (after_act - target) as i64
    } else {
        0
    };
    let margin = if i64_safe {
        delta::same_sign_margin(b_gap, a_gap)
    } else {
        0
    };
    let (vb64, va64) = (b_gap.max(0), a_gap.max(0));

    let eval_cutoff = |coeff: i64, o_shift: i128| -> i128 {
        if i64_safe && let Some(d64) = delta::term_delta_i64_fast(coeff, o_shift) {
            if d64.unsigned_abs() <= margin {
                return 0;
            }
            let diff_b = vb64 - b_gap.wrapping_add(d64).max(0);
            let diff_a = va64 - a_gap.wrapping_add(d64).max(0);
            return if diff_a != diff_b {
                delta::weight_diff_delta(cut_w, diff_a, diff_b)
            } else {
                0
            };
        }
        let d = scoring::term_delta_sat(coeff, o_shift);
        let moved_b = before_act.saturating_add(d);
        let moved_a = after_act.saturating_add(d);
        let mv_b_s = if moved_b > target {
            i128::try_from(moved_b.abs_diff(target)).unwrap_or(i128::MAX / 4)
        } else {
            0
        };
        let mv_a_s = if moved_a > target {
            i128::try_from(moved_a.abs_diff(target)).unwrap_or(i128::MAX / 4)
        } else {
            0
        };
        let (diff_b, diff_a) = (viol_b_s - mv_b_s, viol_a_s - mv_a_s);
        if diff_a != diff_b {
            scoring::mul_weight_i128(cut_w, diff_a)
                .saturating_sub(scoring::mul_weight_i128(cut_w, diff_b))
        } else {
            0
        }
    };

    let touches = scores.touches_ind_or_card.as_slice();
    let mut s = delta::ScoreSlices {
        movable: scores.movable.as_slice(),
        landings: scores.landings.as_slice(),
        scores_mut: &mut scores.scores,
        good_cols: &mut scores.good_cols,
        good_pos: &mut scores.good_pos,
    };
    let mut carried = 0_u64;
    for chunk in obj_terms.chunks(1_024) {
        if !ctx.has_ind_card {
            s.scan_chunk(chunk, ctx.col, eval_cutoff);
        } else {
            for t in chunk {
                let other = t.column.slot();
                if other != ctx.col && s.movable.get(other).copied().unwrap_or(false) {
                    if touches.get(other).copied().unwrap_or(false) {
                        skipped_cut.push(other);
                    } else if t.coeff != 0
                        && let Some(o_shift) = s.landings.get(other).copied().flatten()
                    {
                        let ds = eval_cutoff(t.coeff, o_shift);
                        if ds != 0 {
                            rows::JumpScores::add_score_fields(
                                s.scores_mut,
                                s.good_cols,
                                s.good_pos,
                                other,
                                ds,
                            );
                        }
                    }
                }
            }
        }
        let w_chunk = chunk.len() as u64;
        if chunk.len() == 1_024 {
            frame.record(clock::CounterFamily::Polish, w_chunk);
            if frame.is_expired() {
                return 0;
            }
        } else {
            carried = w_chunk;
        }
    }
    carried
}
