//! Dense breakpoint scan fused with sub-tolerance tidying.
//!
//! # References
//!
//! - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
//! - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.

use milp_core::index::Key as _;

use crate::dual::{ratio, ratio_breakpoints as breakpoint, ratio_collect as collect};
use crate::slot;
use crate::sparse::{bitmap, scattered};
use crate::state::{self, domain};
use crate::{policy, session};

impl breakpoint::Breakpoints {
    // Fuses sub-tolerance tidying with the bounded Group-1 scan in a single pass over an
    // untidy dense row, retaining `Index::Listed` when nonzeros stay below 1/4 so
    // downstream passes skip zeros instead of scanning densely.
    pub(super) fn try_scan_dense_fused(
        &mut self,
        row: &mut scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        filter: &mut collect::Filter,
    ) -> Result<bool, session::InvariantError> {
        if direction.abs() != 1.0 {
            return Ok(false);
        }
        let zero_bits = policy::ZERO.to_bits();
        if !row.samples_at_least(zero_bits, 192) {
            return Ok(false);
        }
        let fixed = state.domain().fixed_bitmap();
        let fast_lower = state.partition().upper_structurals() == 0 && fixed.1 == 0;
        if filter.threshold_mode == collect::ThresholdMode::Dynamic {
            breakpoint::Breakpoints::probe(row, state, (direction, limits), filter);
        }
        let values = row.begin_dense_only_tidy();
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let sides = state.partition().side_slice();
        let scaled = state.domain().scaled_slice();
        let reduced = state.price().reduced_slice();
        let n = values.len();
        if sides.len() < n || scaled.len() < n || reduced.len() < n {
            return Err(missing);
        }
        if !fast_lower {
            let count = self.try_scan_dense_fused_general(
                values,
                (sides, scaled, reduced),
                (direction, limits),
                (fixed, zero_bits),
                filter,
            )?;
            row.finish_dense_only_tidy(count);
            if count.saturating_mul(4) < n {
                row.rebuild_listed_from_tidy_dense();
            }
            return Ok(true);
        }
        let structurals = (state.partition().structurals() as usize).min(n);
        let (struct_vals, tail_vals) = values.split_at_mut(structurals);
        let (alpha_chunks, alpha_rem) = struct_vals.as_chunks_mut::<8>();
        let (side_chunks, side_rem) = sides.get(..structurals).ok_or(missing)?.as_chunks::<8>();
        let (d_chunks, d_rem) = reduced.get(..structurals).ok_or(missing)?.as_chunks::<8>();
        let (scaled_chunks, scaled_rem) =
            scaled.get(..structurals).ok_or(missing)?.as_chunks::<8>();

        let mut count = 0_usize;
        let mut base = 0_u32;
        if direction > 0.0 {
            for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
                .iter_mut()
                .zip(side_chunks)
                .zip(d_chunks)
                .zip(scaled_chunks)
            {
                let (kept, dir_mask) =
                    breakpoint::Breakpoints::tidy_and_dir_chunk8::<true>(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    if dir_mask != 0 {
                        self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, true>(
                            base,
                            dir_mask,
                            (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                            limits,
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
        } else {
            for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
                .iter_mut()
                .zip(side_chunks)
                .zip(d_chunks)
                .zip(scaled_chunks)
            {
                let (kept, dir_mask) =
                    breakpoint::Breakpoints::tidy_and_dir_chunk8::<false>(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    if dir_mask != 0 {
                        self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, false>(
                            base,
                            dir_mask,
                            (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                            limits,
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
        }
        if !alpha_rem.is_empty() {
            let kept = scattered::Scattered::<slot::Var>::tidy_subchunk_mask(alpha_rem, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                self.scan_dense_lower_rem::<{ collect::SCAN_BOUNDED }>(
                    base,
                    direction > 0.0,
                    (alpha_rem, side_rem, d_rem, scaled_rem),
                    limits,
                    filter,
                )?;
            }
            base = base.saturating_add(u32::try_from(alpha_rem.len()).map_err(|_| missing)?);
        }

        let tail_sides = sides.get(structurals..n).ok_or(missing)?;
        let tail_d = reduced.get(structurals..n).ok_or(missing)?;
        let tail_scaled = scaled.get(structurals..n).ok_or(missing)?;
        let (tail_chunks, tail_rem) = tail_vals.as_chunks_mut::<8>();
        let (tail_side_chunks, tail_side_rem) = tail_sides.as_chunks::<8>();
        let (tail_d_chunks, _) = tail_d.as_chunks::<8>();
        let (tail_scaled_chunks, _) = tail_scaled.as_chunks::<8>();
        let dir_pos = direction > 0.0;
        for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in tail_chunks
            .iter_mut()
            .zip(tail_side_chunks)
            .zip(tail_d_chunks)
            .zip(tail_scaled_chunks)
        {
            let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                if dir_pos {
                    self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, true>(
                        base,
                        kept,
                        (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                        limits,
                        filter,
                    )?;
                } else {
                    self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, false>(
                        base,
                        kept,
                        (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                        limits,
                        filter,
                    )?;
                }
            }
            base = base.saturating_add(8);
        }
        if !tail_rem.is_empty() {
            let kept = scattered::Scattered::<slot::Var>::tidy_subchunk_mask(tail_rem, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                for (offset, (&alpha, &side)) in (0_u32..).zip(tail_rem.iter().zip(tail_side_rem)) {
                    if alpha == 0.0 || side == 0 {
                        continue;
                    }
                    self.push_entry::<{ collect::SCAN_BOUNDED }>(
                        (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                        side,
                        (direction, limits),
                        (scaled, reduced, fixed),
                        filter,
                    )?;
                }
            }
        }
        row.finish_dense_only_tidy(count);
        if count.saturating_mul(4) < n {
            row.rebuild_listed_from_tidy_dense();
        }
        Ok(true)
    }

    fn try_scan_dense_fused_general(
        &mut self,
        values: &mut [f64],
        (sides, scaled, reduced): (&[i8], &[domain::Scaled], &[f64]),
        (direction, limits): (f64, ratio::Limits),
        (fixed, zero_bits): ((&bitmap::Bitmap, u32), u64),
        filter: &mut collect::Filter,
    ) -> Result<usize, session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let n = values.len();
        let (alpha_chunks, alpha_rem) = values.as_chunks_mut::<8>();
        let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (scaled_chunks, _) = scaled.get(..n).ok_or(missing)?.as_chunks::<8>();
        let fixed_words = fixed.0.words_slice();
        let has_fixed = fixed.1 != 0;
        let dir_pos = direction > 0.0;
        let mut count = 0_usize;
        let mut base = 0_u32;

        if dir_pos {
            for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
                .iter_mut()
                .zip(side_chunks)
                .zip(d_chunks)
                .zip(scaled_chunks)
            {
                let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    let unfixed = if !has_fixed {
                        0xff_u8
                    } else {
                        unfixed_mask(fixed_words, base)
                    };
                    let active = kept & unfixed;
                    if active != 0 {
                        self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, true>(
                            base,
                            active,
                            (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                            limits,
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
        } else {
            for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
                .iter_mut()
                .zip(side_chunks)
                .zip(d_chunks)
                .zip(scaled_chunks)
            {
                let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    let unfixed = if !has_fixed {
                        0xff_u8
                    } else {
                        unfixed_mask(fixed_words, base)
                    };
                    let active = kept & unfixed;
                    if active != 0 {
                        self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, false>(
                            base,
                            active,
                            (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                            limits,
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
        }
        if !alpha_rem.is_empty() {
            let kept = scattered::Scattered::<slot::Var>::tidy_subchunk_mask(alpha_rem, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
                    if alpha == 0.0 || side == 0 {
                        continue;
                    }
                    self.push_entry::<{ collect::SCAN_BOUNDED }>(
                        (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                        side,
                        (direction, limits),
                        (scaled, reduced, fixed),
                        filter,
                    )?;
                }
            }
        }
        Ok(count)
    }

    #[inline]
    pub(super) fn scan_dense_general<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        start_base: u32,
        (alphas, sides): (&[f64], &[i8]),
        (scaled, reduced, fixed): (&[domain::Scaled], &[f64], (&bitmap::Bitmap, u32)),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let n = alphas.len();
        let offset_base = start_base as usize;
        let end = offset_base.checked_add(n).ok_or(missing)?;
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (d_chunks, _) = reduced
            .get(offset_base..end)
            .ok_or(missing)?
            .as_chunks::<8>();
        let (scaled_chunks, _) = scaled
            .get(offset_base..end)
            .ok_or(missing)?
            .as_chunks::<8>();
        let fixed_words = fixed.0.words_slice();
        let has_fixed = fixed.1 != 0;
        let direction = if DIR_POS { 1.0 } else { -1.0 };
        let mut base = start_base;

        for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
            .iter()
            .zip(side_chunks)
            .zip(d_chunks)
            .zip(scaled_chunks)
        {
            if alpha_chunk
                .iter()
                .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                != 0
            {
                let unfixed = if !has_fixed {
                    0xff_u8
                } else {
                    unfixed_mask(fixed_words, base)
                };
                self.scan_dense_general_chunk::<MODE, DIR_POS>(
                    base,
                    unfixed,
                    (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                    limits,
                    filter,
                )?;
            }
            base = base.saturating_add(8);
        }
        for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
            if alpha == 0.0 || side == 0 {
                continue;
            }
            self.push_entry::<MODE>(
                (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                side,
                (direction, limits),
                (scaled, reduced, fixed),
                filter,
            )?;
        }
        Ok(())
    }

    #[inline]
    fn scan_dense_general_chunk<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        mut active: u8,
        (alpha_chunk, side_chunk, d_chunk, scaled_chunk): (
            &[f64; 8],
            &[i8; 8],
            &[f64; 8],
            &[domain::Scaled; 8],
        ),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let mut eligible = filter.eligible;
        let mut skip = filter.skip;
        let mut thresh = filter.thresh;
        active &= blocking_mask::<DIR_POS>(alpha_chunk, side_chunk);
        while active != 0 {
            let bit = active.trailing_zeros();
            active &= active - 1;
            let lane = (bit & 7) as usize;
            let side = *side_chunk.get(lane).ok_or(missing)?;
            if side == 0 {
                continue;
            }
            let alpha = *alpha_chunk.get(lane).ok_or(missing)?;
            let directed = if DIR_POS { alpha } else { -alpha };
            let side_f = f64::from(side);
            if side_f * directed <= 0.0 {
                continue;
            }
            let abs_alpha = alpha.abs();
            if !limits.admits(alpha) {
                if MODE != collect::SCAN_ABOVE {
                    let bounds = *scaled_chunk.get(lane).ok_or(missing)?;
                    filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
                }
                continue;
            }
            if MODE != collect::SCAN_ABOVE {
                eligible += 1;
            }
            let d = *d_chunk.get(lane).ok_or(missing)?;
            if MODE == collect::SCAN_BOUNDED && side_f * d > thresh * abs_alpha {
                skip = collect::FilterSkip::SkippedSome;
                continue;
            }
            if MODE == collect::SCAN_ABOVE
                && (side_f * d).partial_cmp(&(thresh * abs_alpha))
                    != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled_chunk.get(lane).ok_or(missing)?;
            let relaxed = (d + side_f * dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
                thresh = filter.thresh;
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(base.saturating_add(bit)),
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
        }
        filter.eligible = eligible;
        filter.skip = skip;
        Ok(())
    }

    #[inline]
    pub(super) fn scan_dense_lower<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        (alphas, sides): (&[f64], &[i8]),
        (scaled, reduced): (&[domain::Scaled], &[f64]),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let n = alphas.len();
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.as_chunks::<8>();
        let (d_chunks, d_rem) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (scaled_chunks, scaled_rem) = scaled.get(..n).ok_or(missing)?.as_chunks::<8>();
        let mut base = 0_u32;
        for (((alpha_chunk, side_chunk), d_chunk), scaled_chunk) in alpha_chunks
            .iter()
            .zip(side_chunks)
            .zip(d_chunks)
            .zip(scaled_chunks)
        {
            if alpha_chunk
                .iter()
                .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                != 0
            {
                self.scan_dense_lower_chunk::<MODE, DIR_POS>(
                    base,
                    (alpha_chunk, side_chunk, d_chunk, scaled_chunk),
                    limits,
                    filter,
                )?;
            }
            base = base.saturating_add(8);
        }
        self.scan_dense_lower_rem::<MODE>(
            base,
            DIR_POS,
            (alpha_rem, side_rem, d_rem, scaled_rem),
            limits,
            filter,
        )
    }

    #[inline]
    fn scan_dense_lower_chunk<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        chunks: (&[f64; 8], &[i8; 8], &[f64; 8], &[domain::Scaled; 8]),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let mut dir_mask = 0_u8;
        for (offset, &alpha) in (0_u32..).zip(chunks.0) {
            let active = if DIR_POS {
                alpha > 0.0 || alpha.is_nan()
            } else {
                alpha < 0.0 || alpha.is_nan()
            };
            dir_mask |= u8::from(active) << offset;
        }
        if dir_mask == 0 {
            return Ok(());
        }
        self.scan_dense_lower_masked::<MODE, DIR_POS>(base, dir_mask, chunks, limits, filter)
    }

    #[inline]
    fn tidy_and_dir_chunk8<const DIR_POS: bool>(sub: &mut [f64; 8], zero_bits: u64) -> (u8, u8) {
        let any = sub.iter().fold(0_u64, |acc, v| acc | v.to_bits());
        if any == 0 {
            return (0, 0);
        }
        const SIGN_BIT: u64 = 0x8000_0000_0000_0000;
        const INF_BITS: u64 = 0x7ff0_0000_0000_0000;
        let mut kept = 0_u8;
        let mut dir_mask = 0_u8;
        for (offset, value) in sub.iter_mut().enumerate() {
            let bits = value.to_bits();
            let abs_bits = bits & !SIGN_BIT;
            let keep = abs_bits >= zero_bits;
            let nonzero = bits != 0;
            let is_nan = abs_bits > INF_BITS;
            let sign_ok = if DIR_POS {
                (bits & SIGN_BIT) == 0
            } else {
                (bits & SIGN_BIT) != 0
            };
            kept |= u8::from(keep) << offset;
            dir_mask |= u8::from(keep & (is_nan | sign_ok)) << offset;
            if nonzero != keep {
                *value = 0.0;
            }
        }
        (kept, dir_mask)
    }

    #[inline]
    fn scan_dense_lower_masked<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        mut dir_mask: u8,
        (alpha_chunk, side_chunk, d_chunk, scaled_chunk): (
            &[f64; 8],
            &[i8; 8],
            &[f64; 8],
            &[domain::Scaled; 8],
        ),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let mut thresh = filter.thresh;
        let mut eligible = filter.eligible;
        let mut skip = filter.skip;
        while dir_mask != 0 {
            let bit = dir_mask.trailing_zeros();
            dir_mask &= dir_mask - 1;
            let lane = (bit & 7) as usize;
            if *side_chunk.get(lane).ok_or(missing)? == 0 {
                continue;
            }
            let alpha = *alpha_chunk.get(lane).ok_or(missing)?;
            let directed = if DIR_POS { alpha } else { -alpha };
            if !limits.admits(directed) {
                if MODE != collect::SCAN_ABOVE {
                    let bounds = *scaled_chunk.get(lane).ok_or(missing)?;
                    filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                }
                continue;
            }
            if MODE != collect::SCAN_ABOVE {
                eligible += 1;
            }
            let d = *d_chunk.get(lane).ok_or(missing)?;
            if MODE == collect::SCAN_BOUNDED && d > thresh * directed {
                skip = collect::FilterSkip::SkippedSome;
                continue;
            }
            if MODE == collect::SCAN_ABOVE
                && d.partial_cmp(&(thresh * directed)) != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled_chunk.get(lane).ok_or(missing)?;
            let relaxed = (d + dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
                thresh = filter.thresh;
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(base.saturating_add(bit)),
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
        }
        filter.eligible = eligible;
        filter.skip = skip;
        Ok(())
    }

    fn scan_dense_lower_rem<const MODE: u8>(
        &mut self,
        base: u32,
        dir_pos: bool,
        (alpha_rem, side_rem, d_rem, scaled_rem): (&[f64], &[i8], &[f64], &[domain::Scaled]),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let dual_tol = limits.dual();
        for (offset, (((&alpha, &side), &d), &bounds)) in
            (0_u32..).zip(alpha_rem.iter().zip(side_rem).zip(d_rem).zip(scaled_rem))
        {
            let directed = if dir_pos { alpha } else { -alpha };
            if directed <= 0.0 || side == 0 {
                continue;
            }
            if !limits.admits(directed) {
                if MODE != collect::SCAN_ABOVE {
                    filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                }
                continue;
            }
            if MODE != collect::SCAN_ABOVE {
                filter.eligible += 1;
            }
            if MODE == collect::SCAN_BOUNDED && d > filter.thresh * directed {
                filter.skip = collect::FilterSkip::SkippedSome;
                continue;
            }
            if MODE == collect::SCAN_ABOVE
                && d.partial_cmp(&(filter.thresh * directed)) != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let relaxed = (d + dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(base.saturating_add(offset)),
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
        }
        Ok(())
    }
}

#[inline]
fn unfixed_mask(fixed_words: &[u64], base: u32) -> u8 {
    let w_idx = usize::try_from(base >> 6).unwrap_or(usize::MAX);
    let word = fixed_words.get(w_idx).copied().unwrap_or(0);
    let byte = u8::try_from((word >> (base & 63)) & 0xff).unwrap_or(0);
    !byte
}

// The lanes the step can block in, by sign alone: a nonbasic whose entry pushes its reduced cost
// toward zero. Signs follow no pattern a processor can predict, so they are read without a
// branch. A zero entry may be kept and a chunk with a NaN keeps every nonbasic; the scan tests
// each lane kept in full.
#[inline]
fn blocking_mask<const DIR_POS: bool>(alphas: &[f64; 8], sides: &[i8; 8]) -> u8 {
    const LOW_BITS: u64 = 0x0101_0101_0101_0101;
    let gather = |bytes: u64| (bytes & LOW_BITS).wrapping_mul(0x0102_0408_1020_4080) >> 56;
    // Tags are 0 for a basic variable, 1 at the lower bound and -1 at the upper.
    let tags = u64::from_le_bytes(sides.map(i8::cast_unsigned));
    let nonbasic = gather(tags);
    let upper = gather(tags >> 7);
    let mut negative = 0_u64;
    let mut unordered = false;
    for (lane, &alpha) in alphas.iter().enumerate() {
        negative |= (alpha.to_bits() >> 63) << lane;
        unordered |= alpha.is_nan();
    }
    let against = if DIR_POS { negative } else { !negative } ^ upper;
    let mask = if unordered {
        nonbasic
    } else {
        nonbasic & !against
    };
    u8::try_from(mask & 0xff).unwrap_or(u8::MAX)
}

#[cfg(test)]
mod tests {
    // A lane left out of the mask is one the scan would skip, and without a NaN in the chunk a
    // lane kept is one it takes, or a zero entry.
    #[test]
    fn blocking_mask_drops_only_lanes_the_scan_skips() {
        let entries = [
            1.5,
            -1.5,
            0.0,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -1e-300,
        ];
        for shift in 0..entries.len() {
            for tags in 0..3_usize.pow(8) {
                let mut alphas = entries;
                alphas.rotate_left(shift);
                if tags % 2 == 0 {
                    for alpha in alphas.iter_mut().filter(|alpha| alpha.is_nan()) {
                        *alpha = 2.0;
                    }
                }
                let mut rest = tags;
                let sides = [0_i8; 8].map(|_| {
                    let side = [0, 1, -1].get(rest % 3).copied().unwrap();
                    rest /= 3;
                    side
                });
                let unordered = alphas.iter().any(|alpha| alpha.is_nan());
                for (mask, sign) in [
                    (super::blocking_mask::<true>(&alphas, &sides), 1.0),
                    (super::blocking_mask::<false>(&alphas, &sides), -1.0),
                ] {
                    for (lane, (&alpha, &side)) in alphas.iter().zip(&sides).enumerate() {
                        let kept = mask >> lane & 1 == 1;
                        let skipped = side == 0 || f64::from(side) * (sign * alpha) <= 0.0;
                        assert!(kept || skipped, "{alphas:?} {sides:?} lane {lane}");
                        assert!(
                            unordered || !kept || !skipped || (alpha == 0.0 && side != 0),
                            "{alphas:?} {sides:?} lane {lane}"
                        );
                    }
                }
            }
        }
    }
}
