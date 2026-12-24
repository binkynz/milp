//! Dispatch and sparse row scanners for breakpoint collection.

use std::cmp::Ordering;

use milp_core::index::Key as _;

use crate::dual::{ratio, ratio_breakpoints as breakpoint};
use crate::slot;
use crate::sparse::{bitmap, scattered};
use crate::state::{self, domain};
use crate::{policy, session};

// How many keys a sparse scan tests for blocking at a time.
const BLOCKING_KEYS: usize = 32;

impl breakpoint::Breakpoints {
    pub(super) fn scan<const MODE: u8>(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        step: (f64, ratio::Limits),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let from = self.candidates.len();
        self.scan_row::<MODE>(row, state, step, filter)?;
        self.narrow_free(from, state)
    }

    // Gives the candidates collected since `from` that rest inside a free box the width a flip
    // moves them across: to the stand-in ahead, not from one stand-in to the other.
    pub(super) fn narrow_free(
        &mut self,
        from: usize,
        state: &state::State,
    ) -> Result<(), session::InvariantError> {
        if !state.domain().has_free_steered() {
            return Ok(());
        }
        for candidate in self.candidates.iter_mut().skip(from) {
            let value = state.primal().value(candidate.var)?;
            if state.domain().is_free_interior(candidate.var, value) {
                candidate.width = state.flip_delta(candidate.var)?.abs();
            }
        }
        Ok(())
    }

    fn scan_row<const MODE: u8>(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let sides = state.partition().side_slice();
        let scaled = state.domain().scaled_slice();
        let fixed = state.domain().fixed_bitmap();
        let reduced = state.price().reduced_slice();
        let row_values = row.values();
        let fast_lower =
            state.partition().upper_structurals() == 0 && fixed.1 == 0 && direction.abs() == 1.0;
        let structurals = (state.partition().structurals() as usize).min(row_values.len());

        if row.is_dense_tidy() {
            if sides.len() < row_values.len()
                || scaled.len() < row_values.len()
                || reduced.len() < row_values.len()
            {
                return Err(missing);
            }
            if fast_lower {
                if direction > 0.0 {
                    self.scan_dense_lower::<MODE, true>(
                        (
                            row_values.get(..structurals).ok_or(missing)?,
                            sides.get(..structurals).ok_or(missing)?,
                        ),
                        (scaled, reduced),
                        limits,
                        filter,
                    )?;
                } else {
                    self.scan_dense_lower::<MODE, false>(
                        (
                            row_values.get(..structurals).ok_or(missing)?,
                            sides.get(..structurals).ok_or(missing)?,
                        ),
                        (scaled, reduced),
                        limits,
                        filter,
                    )?;
                }
                let start = u32::try_from(structurals).map_err(|_| missing)?;
                let tail = (
                    row_values.get(structurals..).ok_or(missing)?,
                    sides.get(structurals..).ok_or(missing)?,
                );
                if direction > 0.0 {
                    self.scan_dense_general::<MODE, true>(
                        start,
                        tail,
                        (scaled, reduced, fixed),
                        limits,
                        filter,
                    )?;
                } else {
                    self.scan_dense_general::<MODE, false>(
                        start,
                        tail,
                        (scaled, reduced, fixed),
                        limits,
                        filter,
                    )?;
                }
                return Ok(());
            }
            if direction.abs() == 1.0 {
                if direction > 0.0 {
                    return self.scan_dense_general::<MODE, true>(
                        0,
                        (row_values, sides),
                        (scaled, reduced, fixed),
                        limits,
                        filter,
                    );
                }
                return self.scan_dense_general::<MODE, false>(
                    0,
                    (row_values, sides),
                    (scaled, reduced, fixed),
                    limits,
                    filter,
                );
            }
            let n = row_values.len();
            let (alpha_chunks, alpha_rem) = row_values.as_chunks::<8>();
            let (side_chunks, side_rem) = sides.get(..n).ok_or(missing)?.as_chunks::<8>();
            let mut base = 0_u32;
            for (alpha_chunk, side_chunk) in alpha_chunks.iter().zip(side_chunks) {
                let any = alpha_chunk.iter().fold(0_u64, |acc, v| acc | v.to_bits());
                if any != 0 {
                    for (offset, (&alpha, &side)) in
                        (0_u32..).zip(alpha_chunk.iter().zip(side_chunk))
                    {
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
        } else if row.pattern() == scattered::Pattern::Tidy && direction.abs() == 1.0 {
            let sorted = row.tracking() == scattered::Index::Listed;
            if fast_lower {
                if direction > 0.0 {
                    self.scan_sparse_lower::<MODE, true>(
                        (row.keys_slice(), structurals, sorted),
                        (row_values, sides, scaled, reduced),
                        limits,
                        fixed,
                        filter,
                    )?;
                } else {
                    self.scan_sparse_lower::<MODE, false>(
                        (row.keys_slice(), structurals, sorted),
                        (row_values, sides, scaled, reduced),
                        limits,
                        fixed,
                        filter,
                    )?;
                }
            } else if direction > 0.0 {
                self.scan_sparse_general::<MODE, true>(
                    row.keys_slice(),
                    (row_values, sides, scaled, reduced),
                    limits,
                    fixed,
                    filter,
                )?;
            } else {
                self.scan_sparse_general::<MODE, false>(
                    row.keys_slice(),
                    (row_values, sides, scaled, reduced),
                    limits,
                    fixed,
                    filter,
                )?;
            }
        } else {
            let tidy = row.pattern() == scattered::Pattern::Tidy;
            for &var in row.keys_slice() {
                let slot = var.slot();
                let alpha = *row_values.get(slot).ok_or(missing)?;
                if !tidy && alpha.abs() < policy::ZERO {
                    continue;
                }
                let side = *sides.get(slot).ok_or(missing)?;
                if side == 0 {
                    continue;
                }
                self.push_entry::<MODE>(
                    (var, alpha),
                    side,
                    (direction, limits),
                    (scaled, reduced, fixed),
                    filter,
                )?;
            }
        }
        Ok(())
    }

    fn scan_sparse_lower<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        (keys, structurals, sorted): (&[slot::Var], usize, bool),
        (row_values, sides, scaled, reduced): (&[f64], &[i8], &[domain::Scaled], &[f64]),
        limits: ratio::Limits,
        fixed: (&bitmap::Bitmap, u32),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let pivot_tol = limits.pivot();
        let mut eligible = filter.eligible;
        let mut skipped = filter.skip;
        let mut thresh = filter.thresh;
        let (struct_keys, tail_keys) = if sorted {
            keys.split_at(keys.partition_point(|var| var.slot() < structurals))
        } else {
            (&[][..], keys)
        };
        for &var in struct_keys {
            let slot = var.slot();
            let alpha = *row_values.get(slot).ok_or(missing)?;
            let directed = if DIR_POS { alpha } else { -alpha };
            if directed
                .partial_cmp(&pivot_tol)
                .is_none_or(|ord| ord == Ordering::Less)
            {
                if MODE == super::SCAN_ABOVE
                    || directed <= 0.0
                    || *sides.get(slot).ok_or(missing)? == 0
                {
                    continue;
                }
                let bounds = *scaled.get(slot).ok_or(missing)?;
                filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                continue;
            }
            if *sides.get(slot).ok_or(missing)? == 0 {
                continue;
            }
            if MODE != super::SCAN_ABOVE {
                eligible += 1;
            }
            let d = *reduced.get(slot).ok_or(missing)?;
            if MODE == super::SCAN_BOUNDED && d > thresh * directed {
                skipped = super::FilterSkip::SkippedSome;
                continue;
            }
            if MODE == super::SCAN_ABOVE
                && d.partial_cmp(&(thresh * directed)) != Some(Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled.get(slot).ok_or(missing)?;
            let relaxed = (d + dual_tol) / directed;
            if MODE == super::SCAN_BOUNDED {
                filter.seed(relaxed);
                thresh = filter.thresh;
            }
            self.candidates.push(breakpoint::Candidate {
                var,
                alpha,
                step: (d / directed).max(0.0),
                relaxed,
                width: bounds.upper - bounds.lower,
            });
        }
        filter.eligible = eligible;
        filter.skip = skipped;
        self.scan_sparse_general::<MODE, DIR_POS>(
            tail_keys,
            (row_values, sides, scaled, reduced),
            limits,
            fixed,
            filter,
        )
    }

    fn scan_sparse_general<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        keys: &[slot::Var],
        (row_values, sides, scaled, reduced): (&[f64], &[i8], &[domain::Scaled], &[f64]),
        limits: ratio::Limits,
        fixed: (&bitmap::Bitmap, u32),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let mut eligible = filter.eligible;
        let mut skipped = filter.skip;
        let mut thresh = filter.thresh;
        let mut blocking = [slot::Var::from_slot(0); BLOCKING_KEYS];
        for keys in keys.chunks(BLOCKING_KEYS) {
            let count =
                blocking_keys::<DIR_POS>(keys, (row_values, sides), fixed, &mut blocking, missing)?;
            for &var in blocking.get(..count).ok_or(missing)? {
                let slot = var.slot();
                let alpha = *row_values.get(slot).ok_or(missing)?;
                let directed = if DIR_POS { alpha } else { -alpha };
                let side_f = f64::from(*sides.get(slot).ok_or(missing)?);
                let abs_alpha = alpha.abs();
                if !limits.admits(alpha) {
                    if MODE != super::SCAN_ABOVE {
                        let bounds = *scaled.get(slot).ok_or(missing)?;
                        filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
                    }
                    continue;
                }
                if MODE != super::SCAN_ABOVE {
                    eligible += 1;
                }
                let &d = reduced.get(slot).ok_or(missing)?;
                if MODE == super::SCAN_BOUNDED && side_f * d > thresh * abs_alpha {
                    skipped = super::FilterSkip::SkippedSome;
                    continue;
                }
                if MODE == super::SCAN_ABOVE
                    && (side_f * d).partial_cmp(&(thresh * abs_alpha)) != Some(Ordering::Greater)
                {
                    continue;
                }
                let bounds = *scaled.get(slot).ok_or(missing)?;
                let relaxed = (d + side_f * dual_tol) / directed;
                if MODE == super::SCAN_BOUNDED {
                    filter.seed(relaxed);
                    thresh = filter.thresh;
                }
                self.candidates.push(breakpoint::Candidate {
                    var,
                    alpha,
                    step: (d / directed).max(0.0),
                    relaxed,
                    width: bounds.upper - bounds.lower,
                });
            }
        }
        filter.eligible = eligible;
        filter.skip = skipped;
        Ok(())
    }
}

// The keys the step can block in, written to the front of `blocking`: the unfixed nonbasics whose
// entry pushes their reduced cost toward zero. Which ones do follows no pattern a processor can
// predict, so every key is written at the end and only a blocking one moves it.
#[inline]
fn blocking_keys<const DIR_POS: bool>(
    keys: &[slot::Var],
    (row_values, sides): (&[f64], &[i8]),
    (fixed, fixed_count): (&bitmap::Bitmap, u32),
    blocking: &mut [slot::Var; BLOCKING_KEYS],
    missing: session::InvariantError,
) -> Result<usize, session::InvariantError> {
    let has_fixed = fixed_count != 0;
    let mut end = 0_usize;
    for &var in keys {
        let slot = var.slot();
        let side = *sides.get(slot).ok_or(missing)?;
        let alpha = *row_values.get(slot).ok_or(missing)?;
        let directed = if DIR_POS { alpha } else { -alpha };
        let away = f64::from(side) * directed <= 0.0;
        let held = has_fixed && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX));
        *blocking.get_mut(end).ok_or(missing)? = var;
        end += usize::from((side != 0) & !away & !held);
    }
    Ok(end)
}

#[cfg(test)]
mod tests {
    use milp_core::index::Key as _;

    use crate::sparse::bitmap;
    use crate::{session, slot};

    #[test]
    fn blocking_keys_are_the_unfixed_nonbasics_whose_entry_faces_the_step() {
        let entries = [2.0, -2.0, 0.0, -0.0, f64::NAN, f64::INFINITY, 1e-300];
        let slots = 32_usize;
        let values: Vec<f64> = entries.iter().copied().cycle().take(slots).collect();
        let sides: Vec<i8> = [1, 0, -1, 1, -1]
            .iter()
            .copied()
            .cycle()
            .take(slots)
            .collect();
        let keys: Vec<slot::Var> = (0_u32..32).rev().map(slot::Var::from_slot).collect();
        let mut fixed = bitmap::Bitmap::new(32);
        for slot in [0, 5, 14, 31] {
            fixed.insert(slot);
        }
        let missing = session::InvariantError { at: &"test" };
        for fixed_count in [0_u32, 4] {
            for (sign, positive) in [(1.0, true), (-1.0, false)] {
                let mut found = [slot::Var::from_slot(0); super::BLOCKING_KEYS];
                let row = (values.as_slice(), sides.as_slice());
                let held = (&fixed, fixed_count);
                let count = if positive {
                    super::blocking_keys::<true>(&keys, row, held, &mut found, missing)
                } else {
                    super::blocking_keys::<false>(&keys, row, held, &mut found, missing)
                }
                .unwrap();
                let expected: Vec<slot::Var> = keys
                    .iter()
                    .copied()
                    .filter(|key| {
                        let side = *sides.get(key.slot()).unwrap();
                        let alpha = *values.get(key.slot()).unwrap();
                        let away = f64::from(side) * (sign * alpha) <= 0.0;
                        side != 0
                            && !away
                            && !(fixed_count != 0
                                && fixed.contains(u32::try_from(key.slot()).unwrap()))
                    })
                    .collect();
                assert_eq!(found.get(..count).unwrap(), expected.as_slice());
            }
        }

        let mut found = [slot::Var::from_slot(0); super::BLOCKING_KEYS];
        let outside = [slot::Var::from_slot(32)];
        let row = (values.as_slice(), sides.as_slice());
        assert!(
            super::blocking_keys::<true>(&outside, row, (&fixed, 0), &mut found, missing).is_err()
        );
    }
}
