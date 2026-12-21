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
            at: "breakpoint::collect",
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
        let (d_chunks, _) = reduced.get(..structurals).ok_or(missing)?.as_chunks::<8>();

        let mut count = 0_usize;
        let mut base = 0_u32;
        if direction > 0.0 {
            for ((alpha_chunk, side_chunk), d_chunk) in
                alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
            {
                let (kept, dir_mask) =
                    breakpoint::Breakpoints::tidy_and_dir_chunk8::<true>(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    if dir_mask != 0 {
                        self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, true>(
                            base,
                            dir_mask,
                            (alpha_chunk, side_chunk, d_chunk),
                            scaled,
                            limits,
                            filter,
                        )?;
                    }
                }
                base = base.saturating_add(8);
            }
        } else {
            for ((alpha_chunk, side_chunk), d_chunk) in
                alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
            {
                let (kept, dir_mask) =
                    breakpoint::Breakpoints::tidy_and_dir_chunk8::<false>(alpha_chunk, zero_bits);
                if kept != 0 {
                    count += kept.count_ones() as usize;
                    if dir_mask != 0 {
                        self.scan_dense_lower_masked::<{ collect::SCAN_BOUNDED }, false>(
                            base,
                            dir_mask,
                            (alpha_chunk, side_chunk, d_chunk),
                            scaled,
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
                    (alpha_rem, side_rem),
                    (scaled, reduced),
                    limits,
                    filter,
                )?;
            }
            base = base.saturating_add(u32::try_from(alpha_rem.len()).map_err(|_| missing)?);
        }

        let tail_sides = sides.get(structurals..n).ok_or(missing)?;
        let (tail_chunks, tail_rem) = tail_vals.as_chunks_mut::<8>();
        let (tail_side_chunks, tail_side_rem) = tail_sides.as_chunks::<8>();
        for (alpha_chunk, side_chunk) in tail_chunks.iter_mut().zip(tail_side_chunks) {
            let kept = scattered::Scattered::<slot::Var>::tidy_chunk8(alpha_chunk, zero_bits);
            if kept != 0 {
                count += kept.count_ones() as usize;
                for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_chunk.iter().zip(side_chunk)) {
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
            at: "breakpoint::collect",
        };
        let n = values.len();
        let (alpha_chunks, alpha_rem) = values.as_chunks_mut::<8>();
        let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
        let fixed_words = fixed.0.words_slice();
        let has_fixed = fixed.1 != 0;
        let dir_pos = direction > 0.0;
        let mut count = 0_usize;
        let mut base = 0_u32;

        for ((alpha_chunk, side_chunk), d_chunk) in
            alpha_chunks.iter_mut().zip(side_chunks).zip(d_chunks)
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
                    if dir_pos {
                        self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, true>(
                            base,
                            active,
                            (alpha_chunk, side_chunk, d_chunk),
                            scaled,
                            limits,
                            filter,
                        )?;
                    } else {
                        self.scan_dense_general_chunk::<{ collect::SCAN_BOUNDED }, false>(
                            base,
                            active,
                            (alpha_chunk, side_chunk, d_chunk),
                            scaled,
                            limits,
                            filter,
                        )?;
                    }
                }
            }
            base = base.saturating_add(8);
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
        (alphas, sides): (&[f64], &[i8]),
        (scaled, reduced, fixed): (&[domain::Scaled], &[f64], (&bitmap::Bitmap, u32)),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let n = alphas.len();
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
        let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
        let fixed_words = fixed.0.words_slice();
        let has_fixed = fixed.1 != 0;
        let direction = if DIR_POS { 1.0 } else { -1.0 };
        let mut base = 0_u32;

        for ((alpha_chunk, side_chunk), d_chunk) in
            alpha_chunks.iter().zip(side_chunks).zip(d_chunks)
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
                    (alpha_chunk, side_chunk, d_chunk),
                    scaled,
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
        unfixed: u8,
        (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
        scaled: &[domain::Scaled],
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let pivot_tol = limits.pivot();
        let thresh = filter.thresh;
        let mut eligible_mask = 0_u8;
        let mut hidden_mask = 0_u8;
        let mut push_mask = 0_u8;
        let mut skipped = false;
        for (offset, ((&alpha, &side), &d)) in
            (0_u32..).zip(alpha_chunk.iter().zip(side_chunk).zip(d_chunk))
        {
            let bit = 1_u8 << offset;
            let directed = if DIR_POS { alpha } else { -alpha };
            let side_f = f64::from(side);
            let dir_ok = ((unfixed & bit) != 0)
                && (side_f * directed > 0.0 || (side != 0 && alpha.is_nan()));
            let abs_alpha = alpha.abs();
            let admits = abs_alpha >= pivot_tol;
            let above = (side_f * d).partial_cmp(&(thresh * abs_alpha))
                == Some(std::cmp::Ordering::Greater);
            if MODE != collect::SCAN_ABOVE {
                eligible_mask |= u8::from(dir_ok & admits) << offset;
                hidden_mask |= u8::from(dir_ok & !admits) << offset;
            }
            let want = match MODE {
                collect::SCAN_BOUNDED => !above,
                collect::SCAN_ABOVE => above,
                _ => true,
            };
            push_mask |= u8::from(dir_ok & admits & want) << offset;
            skipped |= (MODE == collect::SCAN_BOUNDED) & dir_ok & admits & above;
        }
        if MODE != collect::SCAN_ABOVE {
            filter.eligible += eligible_mask.count_ones() as usize;
            if skipped {
                filter.skip = collect::FilterSkip::SkippedSome;
            }
        }
        let slow = hidden_mask | push_mask;
        if slow == 0 {
            return Ok(());
        }
        self.scan_dense_general_slow::<MODE, DIR_POS>(
            base,
            slow,
            (alpha_chunk, side_chunk, d_chunk),
            scaled,
            limits,
            filter,
        )
    }

    #[inline(never)]
    fn scan_dense_general_slow<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        mut active: u8,
        (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
        scaled: &[domain::Scaled],
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let mut skip = filter.skip;
        let mut thresh = filter.thresh;
        while active != 0 {
            let bit = active.trailing_zeros();
            active &= active - 1;
            let lane = usize::try_from(bit).unwrap_or(8);
            let side = *side_chunk.get(lane).ok_or(missing)?;
            let alpha = *alpha_chunk.get(lane).ok_or(missing)?;
            let directed = if DIR_POS { alpha } else { -alpha };
            let side_f = f64::from(side);
            let slot = base.saturating_add(bit);
            let idx = usize::try_from(slot).map_err(|_| missing)?;
            if !limits.admits(alpha) {
                if MODE != collect::SCAN_ABOVE {
                    let bounds = *scaled.get(idx).ok_or(missing)?;
                    filter.hidden += alpha.abs() * (bounds.upper - bounds.lower);
                }
                continue;
            }
            let d = *d_chunk.get(lane).ok_or(missing)?;
            if MODE == collect::SCAN_BOUNDED && side_f * d > thresh * directed.abs() {
                skip = collect::FilterSkip::SkippedSome;
                continue;
            }
            let bounds = *scaled.get(idx).ok_or(missing)?;
            let relaxed = (d + side_f * dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
                thresh = filter.thresh;
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(slot),
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
        }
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
            at: "breakpoint::collect",
        };
        let n = alphas.len();
        let (alpha_chunks, alpha_rem) = alphas.as_chunks::<8>();
        let (side_chunks, side_rem) = sides.as_chunks::<8>();
        let (d_chunks, _) = reduced.get(..n).ok_or(missing)?.as_chunks::<8>();
        let mut base = 0_u32;
        for ((alpha_chunk, side_chunk), d_chunk) in
            alpha_chunks.iter().zip(side_chunks).zip(d_chunks)
        {
            if alpha_chunk
                .iter()
                .fold(0_u64, |acc, v| acc | (v.to_bits() << 1))
                != 0
            {
                self.scan_dense_lower_chunk::<MODE, DIR_POS>(
                    base,
                    (alpha_chunk, side_chunk, d_chunk),
                    scaled,
                    limits,
                    filter,
                )?;
            }
            base = base.saturating_add(8);
        }
        self.scan_dense_lower_rem::<MODE>(
            base,
            DIR_POS,
            (alpha_rem, side_rem),
            (scaled, reduced),
            limits,
            filter,
        )
    }

    #[inline]
    fn scan_dense_lower_chunk<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
        scaled: &[domain::Scaled],
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let mut dir_mask = 0_u8;
        for (offset, &alpha) in (0_u32..).zip(alpha_chunk) {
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
        self.scan_dense_lower_masked::<MODE, DIR_POS>(
            base,
            dir_mask,
            (alpha_chunk, side_chunk, d_chunk),
            scaled,
            limits,
            filter,
        )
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
        let mut clear = 0_u8;
        let mut dir_mask = 0_u8;
        for (offset, &value) in sub.iter().enumerate() {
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
            clear |= u8::from(nonzero != keep) << offset;
            dir_mask |= u8::from(keep & (is_nan | sign_ok)) << offset;
        }
        while clear != 0 {
            let offset = clear.trailing_zeros() as usize;
            clear &= clear - 1;
            if let Some(entry) = sub.get_mut(offset) {
                *entry = 0.0;
            }
        }
        (kept, dir_mask)
    }

    #[inline]
    fn scan_dense_lower_masked<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        base: u32,
        mut dir_mask: u8,
        (alpha_chunk, side_chunk, d_chunk): (&[f64; 8], &[i8; 8], &[f64; 8]),
        scaled: &[domain::Scaled],
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let pivot_tol = limits.pivot();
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
            let slot = base.saturating_add(bit);
            let idx = slot as usize;
            if directed < pivot_tol || directed.is_nan() {
                if MODE != collect::SCAN_ABOVE {
                    let bounds = *scaled.get(idx).ok_or(missing)?;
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
            let bounds = *scaled.get(idx).ok_or(missing)?;
            let relaxed = (d + dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
                thresh = filter.thresh;
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(slot),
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
        (alpha_rem, side_rem): (&[f64], &[i8]),
        (scaled, reduced): (&[domain::Scaled], &[f64]),
        limits: ratio::Limits,
        filter: &mut collect::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let dual_tol = limits.dual();
        for (offset, (&alpha, &side)) in (0_u32..).zip(alpha_rem.iter().zip(side_rem)) {
            let directed = if dir_pos { alpha } else { -alpha };
            if directed <= 0.0 || side == 0 {
                continue;
            }
            let slot = base.saturating_add(offset);
            let idx = slot as usize;
            if !limits.admits(directed) {
                if MODE != collect::SCAN_ABOVE {
                    let bounds = *scaled.get(idx).ok_or(missing)?;
                    filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                }
                continue;
            }
            if MODE != collect::SCAN_ABOVE {
                filter.eligible += 1;
            }
            let d = *reduced.get(idx).ok_or(missing)?;
            if MODE == collect::SCAN_BOUNDED && d > filter.thresh * directed {
                filter.skip = collect::FilterSkip::SkippedSome;
                continue;
            }
            if MODE == collect::SCAN_ABOVE
                && d.partial_cmp(&(filter.thresh * directed)) != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled.get(idx).ok_or(missing)?;
            let relaxed = (d + dual_tol) / directed;
            if MODE == collect::SCAN_BOUNDED {
                filter.seed(relaxed);
            }
            self.candidates.push(breakpoint::Candidate {
                var: slot::Var::from_slot(slot),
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
