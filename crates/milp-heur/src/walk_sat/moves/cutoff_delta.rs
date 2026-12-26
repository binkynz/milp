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

/// Weighted cutoff savings of a landing before and after the move, as one difference.
struct CutoffSavings {
    target: i128,
    cut_w: u64,
    before_act: i128,
    after_act: i128,
    /// Signed activity excess before and after, when all magnitudes fit the `i64` kernel.
    fast_gaps: Option<(i64, i64)>,
    /// Shifts up to this size change neither side's violation differently.
    margin: u64,
}

impl CutoffSavings {
    fn new(ctx: &CutoffDeltaCtx) -> Self {
        let (target, before_act, after_act) = (ctx.target, ctx.before_act, ctx.after_act);
        let i64_safe = before_act.unsigned_abs() < delta::I64_FAST_LIM
            && after_act.unsigned_abs() < delta::I64_FAST_LIM
            && target.unsigned_abs() < delta::I64_FAST_LIM;
        let fast_gaps =
            i64_safe.then_some(((before_act - target) as i64, (after_act - target) as i64));

        Self {
            target,
            cut_w: ctx.cut_w,
            before_act,
            after_act,
            fast_gaps,
            margin: fast_gaps.map_or(0, |(b_gap, a_gap)| delta::same_sign_margin(b_gap, a_gap)),
        }
    }

    /// Saturated violation of the cutoff at activity `act`.
    #[inline]
    fn violation(&self, act: i128) -> i128 {
        if act > self.target {
            i128::try_from(act.abs_diff(self.target)).unwrap_or(i128::MAX / 4)
        } else {
            0
        }
    }

    #[inline]
    fn delta(&self, coeff: i64, o_shift: i128) -> i128 {
        if let Some((b_gap, a_gap)) = self.fast_gaps
            && let Some(d64) = delta::term_delta_i64_fast(coeff, o_shift)
        {
            if d64.unsigned_abs() <= self.margin {
                return 0;
            }
            let diff_b = b_gap.max(0) - b_gap.wrapping_add(d64).max(0);
            let diff_a = a_gap.max(0) - a_gap.wrapping_add(d64).max(0);
            return if diff_a != diff_b {
                delta::weight_diff_delta(self.cut_w, diff_a, diff_b)
            } else {
                0
            };
        }
        let d = scoring::term_delta_sat(coeff, o_shift);
        let saving = |act: i128| self.violation(act) - self.violation(act.saturating_add(d));
        let (diff_b, diff_a) = (saving(self.before_act), saving(self.after_act));
        if diff_a != diff_b {
            scoring::mul_weight_i128(self.cut_w, diff_a)
                .saturating_sub(scoring::mul_weight_i128(self.cut_w, diff_b))
        } else {
            0
        }
    }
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
    let savings = CutoffSavings::new(ctx);
    let eval = |coeff: i64, o_shift: i128| savings.delta(coeff, o_shift);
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
        if ctx.has_ind_card {
            s.scan_chunk_skipping(chunk, ctx.col, touches, skipped_cut, eval);
        } else {
            s.scan_chunk(chunk, ctx.col, eval);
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
