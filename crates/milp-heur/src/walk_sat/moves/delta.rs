//! Fast `i64`-bounded incremental linear-row score delta kernels and chunked clock accounting.

use milp_core::clock;
use milp_model::kernel::model;

use super::super::{rows, scoring};

pub(super) const I64_FAST_LIM: u128 = 1_u128 << 61;
const I64_FAST_COEFF_LIM: u64 = 1_u64 << 61;

#[inline]
pub(super) fn term_delta_i64_fast(coeff: i64, shift: i128) -> Option<i64> {
    if shift == 1 {
        (coeff.unsigned_abs() < I64_FAST_COEFF_LIM).then_some(coeff)
    } else if shift == -1 {
        (coeff.unsigned_abs() < I64_FAST_COEFF_LIM).then_some(-coeff)
    } else if let Ok(s) = i64::try_from(shift)
        && let Some(p) = coeff.checked_mul(s)
        && p.unsigned_abs() < I64_FAST_COEFF_LIM
    {
        Some(p)
    } else {
        None
    }
}

#[inline]
pub(super) fn weight_diff_delta(w: u64, diff_a: i64, diff_b: i64) -> i128 {
    if w == 1 {
        i128::from(diff_a) - i128::from(diff_b)
    } else if w <= (1_u64 << 63) {
        i128::from(w) * (i128::from(diff_a) - i128::from(diff_b))
    } else {
        scoring::mul_weight_i128(w, i128::from(diff_a))
            .saturating_sub(scoring::mul_weight_i128(w, i128::from(diff_b)))
    }
}

#[inline]
pub(super) fn same_sign_margin(a: i64, b: i64) -> u64 {
    if (a > 0 && b > 0) || (a < 0 && b < 0) {
        a.unsigned_abs().min(b.unsigned_abs())
    } else {
        0
    }
}

#[inline]
pub(super) fn charge_skipped_terms(
    len: usize,
    chunk_len: usize,
    per_term_work: u64,
    frame: &mut clock::ClockFrame<'_>,
) {
    let full = chunk_len.saturating_mul(per_term_work as usize) as u64;
    for chunk_start in (0..len).step_by(chunk_len) {
        let count = (len - chunk_start).min(chunk_len);
        if count == chunk_len {
            frame.record(clock::CounterFamily::Polish, full);
            if frame.is_expired() {
                break;
            }
        } else {
            frame.record(
                clock::CounterFamily::Polish,
                (count as u64).saturating_mul(per_term_work),
            );
        }
    }
}

enum LinearDeltaMode {
    Ge {
        b_gap: i64,
        a_gap: i64,
        vb: i64,
        va: i64,
    },
    Le {
        b_gap: i64,
        a_gap: i64,
        vb: i64,
        va: i64,
    },
    Eq {
        lo_b: i64,
        lo_a: i64,
        vb: i64,
        va: i64,
    },
    Band {
        lo_b: i64,
        hi_b: i64,
        lo_a: i64,
        hi_a: i64,
        vb: i64,
        va: i64,
    },
    General,
}

impl LinearDeltaMode {
    #[inline]
    fn from_caches(
        before_cache: scoring::RowSavingCache,
        after_cache: scoring::RowSavingCache,
    ) -> Self {
        if !before_cache.is_valid() || !after_cache.is_valid() {
            return Self::General;
        }
        let (before, after) = (before_cache.act(), after_cache.act());
        if before.unsigned_abs() >= I64_FAST_LIM || after.unsigned_abs() >= I64_FAST_LIM {
            return Self::General;
        }
        match before_cache.range() {
            (Some(lo), None) if lo.unsigned_abs() < I64_FAST_LIM => {
                let (b_gap, a_gap) = ((lo - before) as i64, (lo - after) as i64);
                Self::Ge {
                    b_gap,
                    a_gap,
                    vb: b_gap.max(0),
                    va: a_gap.max(0),
                }
            }
            (None, Some(hi)) if hi.unsigned_abs() < I64_FAST_LIM => {
                let (b_gap, a_gap) = ((before - hi) as i64, (after - hi) as i64);
                Self::Le {
                    b_gap,
                    a_gap,
                    vb: b_gap.max(0),
                    va: a_gap.max(0),
                }
            }
            (Some(lo), Some(hi)) if lo == hi && lo.unsigned_abs() < I64_FAST_LIM => {
                let (lo_b, lo_a) = ((lo - before) as i64, (lo - after) as i64);
                Self::Eq {
                    lo_b,
                    lo_a,
                    vb: lo_b.unsigned_abs() as i64,
                    va: lo_a.unsigned_abs() as i64,
                }
            }
            (Some(lo), Some(hi))
                if lo < hi
                    && lo.unsigned_abs() < I64_FAST_LIM
                    && hi.unsigned_abs() < I64_FAST_LIM =>
            {
                let (lo_b, hi_b) = ((lo - before) as i64, (before - hi) as i64);
                let (lo_a, hi_a) = ((lo - after) as i64, (after - hi) as i64);
                Self::Band {
                    lo_b,
                    hi_b,
                    lo_a,
                    hi_a,
                    vb: lo_b.max(0) + hi_b.max(0),
                    va: lo_a.max(0) + hi_a.max(0),
                }
            }
            _ => Self::General,
        }
    }

    #[inline]
    fn delta_saving(
        &self,
        coeff: i64,
        o_shift: i128,
        w: u64,
        bc: scoring::RowSavingCache,
        ac: scoring::RowSavingCache,
    ) -> i128 {
        if let Some(d64) = term_delta_i64_fast(coeff, o_shift) {
            let (da, db) = match *self {
                Self::Ge {
                    b_gap,
                    a_gap,
                    vb,
                    va,
                } => (
                    va - a_gap.wrapping_sub(d64).max(0),
                    vb - b_gap.wrapping_sub(d64).max(0),
                ),
                Self::Le {
                    b_gap,
                    a_gap,
                    vb,
                    va,
                } => (
                    va - a_gap.wrapping_add(d64).max(0),
                    vb - b_gap.wrapping_add(d64).max(0),
                ),
                Self::Eq { lo_b, lo_a, vb, va } => (
                    va - (lo_a.wrapping_sub(d64).unsigned_abs() as i64),
                    vb - (lo_b.wrapping_sub(d64).unsigned_abs() as i64),
                ),
                Self::Band {
                    lo_b,
                    hi_b,
                    lo_a,
                    hi_a,
                    vb,
                    va,
                } => (
                    va - (lo_a.wrapping_sub(d64).max(0) + hi_a.wrapping_add(d64).max(0)),
                    vb - (lo_b.wrapping_sub(d64).max(0) + hi_b.wrapping_add(d64).max(0)),
                ),
                Self::General => return fallback_saving_diff(coeff, o_shift, bc, ac),
            };
            return if da != db {
                weight_diff_delta(w, da, db)
            } else {
                0
            };
        }
        fallback_saving_diff(coeff, o_shift, bc, ac)
    }
}

#[inline]
fn fallback_saving_diff(
    coeff: i64,
    o_shift: i128,
    bc: scoring::RowSavingCache,
    ac: scoring::RowSavingCache,
) -> i128 {
    let d = scoring::term_delta_sat(coeff, o_shift);
    ac.saving_for_delta(d)
        .saturating_sub(bc.saving_for_delta(d))
}

#[inline]
fn fast_or_fallback(
    coeff: i64,
    o_shift: i128,
    w: u64,
    bc: scoring::RowSavingCache,
    ac: scoring::RowSavingCache,
    eval_i64: impl Fn(i64) -> (i64, i64),
) -> i128 {
    if let Some(d64) = term_delta_i64_fast(coeff, o_shift) {
        let (da, db) = eval_i64(d64);
        if da != db {
            weight_diff_delta(w, da, db)
        } else {
            0
        }
    } else {
        fallback_saving_diff(coeff, o_shift, bc, ac)
    }
}

pub(super) struct ScoreSlices<'a> {
    pub(super) movable: &'a [bool],
    pub(super) landings: &'a [Option<i128>],
    pub(super) scores_mut: &'a mut [i128],
    pub(super) good_cols: &'a mut Vec<usize>,
    pub(super) good_pos: &'a mut [Option<usize>],
}

impl<'a> ScoreSlices<'a> {
    #[inline]
    pub(super) fn from_scores(scores: &'a mut rows::JumpScores) -> Self {
        Self {
            movable: scores.movable.as_slice(),
            landings: scores.landings.as_slice(),
            scores_mut: &mut scores.scores,
            good_cols: &mut scores.good_cols,
            good_pos: &mut scores.good_pos,
        }
    }

    #[inline]
    pub(super) fn scan_chunk(
        &mut self,
        chunk: &[model::CsrTerm],
        col: usize,
        eval: impl Fn(i64, i128) -> i128,
    ) {
        for term in chunk {
            if term.coeff == 0 {
                continue;
            }
            let other = term.column.slot();
            if other != col
                && self.movable.get(other).copied().unwrap_or(false)
                && let Some(o_shift) = self.landings.get(other).copied().flatten()
            {
                let ds = eval(term.coeff, o_shift);
                if ds != 0 {
                    rows::JumpScores::add_score_fields(
                        self.scores_mut,
                        self.good_cols,
                        self.good_pos,
                        other,
                        ds,
                    );
                }
            }
        }
    }
}

impl ScoreSlices<'_> {
    /// Like [`Self::scan_chunk`], but only lists the columns in `touches` in `skipped`: a delta
    /// cannot update them.
    #[inline]
    pub(super) fn scan_chunk_skipping(
        &mut self,
        chunk: &[model::CsrTerm],
        col: usize,
        touches: &[bool],
        skipped: &mut Vec<usize>,
        eval: impl Fn(i64, i128) -> i128,
    ) {
        for term in chunk {
            let other = term.column.slot();
            if other == col || !self.movable.get(other).copied().unwrap_or(false) {
                continue;
            }
            if touches.get(other).copied().unwrap_or(false) {
                skipped.push(other);
            } else if term.coeff != 0
                && let Some(o_shift) = self.landings.get(other).copied().flatten()
            {
                let ds = eval(term.coeff, o_shift);
                if ds != 0 {
                    rows::JumpScores::add_score_fields(
                        self.scores_mut,
                        self.good_cols,
                        self.good_pos,
                        other,
                        ds,
                    );
                }
            }
        }
    }
}

pub(super) struct LinearDeltaCtx {
    pub(super) col: usize,
    pub(super) before_cache: scoring::RowSavingCache,
    pub(super) after_cache: scoring::RowSavingCache,
    pub(super) w: u64,
    pub(super) has_ind_card: bool,
}

/// Applies one linear row's score deltas across all movable neighbours.
///
/// Full 512-term chunks (`1_024` Polish ops) flush immediately with expiration checks. Any
/// trailing partial chunk is returned un-flushed so the caller can carry it into follow-up
/// `skipped_ind_card` relands without shifting `DetClock` expiration boundaries.
pub(super) fn apply_linear_row_deltas(
    ctx: &LinearDeltaCtx,
    terms: &[model::CsrTerm],
    scores: &mut rows::JumpScores,
    skipped_ind_card: &mut Vec<usize>,
    frame: &mut clock::ClockFrame<'_>,
) -> u64 {
    let both_invalid = !ctx.before_cache.is_valid() && !ctx.after_cache.is_valid();
    let mode = LinearDeltaMode::from_caches(ctx.before_cache, ctx.after_cache);
    let (col, w, bc, ac) = (ctx.col, ctx.w, ctx.before_cache, ctx.after_cache);
    if both_invalid && !ctx.has_ind_card {
        charge_skipped_terms(terms.len(), 512, 2, frame);
        return 0;
    }

    let touches = scores.touches_ind_or_card.as_slice();
    let mut s = ScoreSlices {
        movable: scores.movable.as_slice(),
        landings: scores.landings.as_slice(),
        scores_mut: &mut scores.scores,
        good_cols: &mut scores.good_cols,
        good_pos: &mut scores.good_pos,
    };
    let mut carried = 0_u64;
    for chunk in terms.chunks(512) {
        if ctx.has_ind_card {
            s.scan_chunk_skipping(chunk, col, touches, skipped_ind_card, |c, sh| {
                if both_invalid {
                    0
                } else {
                    mode.delta_saving(c, sh, w, bc, ac)
                }
            });
        } else {
            scan_mode_chunk(&mut s, chunk, &mode, ctx);
        }
        let w_chunk = (chunk.len() as u64).saturating_mul(2);
        if chunk.len() == 512 {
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

/// Scans one chunk with the kernel of `mode` chosen outside the term loop.
#[inline]
fn scan_mode_chunk(
    s: &mut ScoreSlices<'_>,
    chunk: &[model::CsrTerm],
    mode: &LinearDeltaMode,
    ctx: &LinearDeltaCtx,
) {
    let (col, w, bc, ac) = (ctx.col, ctx.w, ctx.before_cache, ctx.after_cache);
    match *mode {
        LinearDeltaMode::Ge {
            b_gap,
            a_gap,
            vb,
            va,
        } => s.scan_chunk(chunk, col, |c, sh| {
            fast_or_fallback(c, sh, w, bc, ac, |d64| {
                (
                    va - a_gap.wrapping_sub(d64).max(0),
                    vb - b_gap.wrapping_sub(d64).max(0),
                )
            })
        }),
        LinearDeltaMode::Le {
            b_gap,
            a_gap,
            vb,
            va,
        } => s.scan_chunk(chunk, col, |c, sh| {
            fast_or_fallback(c, sh, w, bc, ac, |d64| {
                (
                    va - a_gap.wrapping_add(d64).max(0),
                    vb - b_gap.wrapping_add(d64).max(0),
                )
            })
        }),
        LinearDeltaMode::Eq { lo_b, lo_a, vb, va } => s.scan_chunk(chunk, col, |c, sh| {
            fast_or_fallback(c, sh, w, bc, ac, |d64| {
                (
                    va - (lo_a.wrapping_sub(d64).unsigned_abs() as i64),
                    vb - (lo_b.wrapping_sub(d64).unsigned_abs() as i64),
                )
            })
        }),
        LinearDeltaMode::Band { .. } | LinearDeltaMode::General => {
            s.scan_chunk(chunk, col, |c, sh| mode.delta_saving(c, sh, w, bc, ac));
        }
    }
}
