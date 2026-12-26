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
// What a scan reads: the pivot row, and the side, box and reduced cost of each variable.
#[derive(Clone, Copy)]
struct Lines<'a> {
    values: &'a [f64],
    sides: &'a [i8],
    scaled: &'a [domain::Scaled],
    reduced: &'a [f64],
    fixed: (&'a bitmap::Bitmap, u32),
    structurals: usize,
    // No structural rests at its upper bound and none is fixed.
    all_lower: bool,
}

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
        let fixed = state.domain().fixed_bitmap();
        let values = row.values();
        let unit = direction.abs() == 1.0;
        let lines = Lines {
            values,
            sides: state.partition().side_slice(),
            scaled: state.domain().scaled_slice(),
            reduced: state.price().reduced_slice(),
            fixed,
            structurals: (state.partition().structurals() as usize).min(values.len()),
            all_lower: state.partition().upper_structurals() == 0 && fixed.1 == 0,
        };

        if row.is_dense_tidy() {
            if lines.sides.len() < values.len()
                || lines.scaled.len() < values.len()
                || lines.reduced.len() < values.len()
            {
                return Err(missing);
            }
            return match (unit, direction > 0.0) {
                (false, _) => self.scan_dense_scaled::<MODE>(lines, (direction, limits), filter),
                (true, true) => self.scan_dense_unit::<MODE, true>(lines, limits, filter),
                (true, false) => self.scan_dense_unit::<MODE, false>(lines, limits, filter),
            };
        }
        let tidy = row.pattern() == scattered::Pattern::Tidy;
        if tidy && unit {
            return if direction > 0.0 {
                self.scan_sparse_unit::<MODE, true>(row, lines, limits, filter)
            } else {
                self.scan_sparse_unit::<MODE, false>(row, lines, limits, filter)
            };
        }
        for &var in row.keys_slice() {
            let slot = var.slot();
            let alpha = *values.get(slot).ok_or(missing)?;
            if !tidy && alpha.abs() < policy::ZERO {
                continue;
            }
            let side = *lines.sides.get(slot).ok_or(missing)?;
            if side == 0 {
                continue;
            }
            self.push_entry::<MODE>(
                (var, alpha),
                side,
                (direction, limits),
                (lines.scaled, lines.reduced, fixed),
                filter,
            )?;
        }
        Ok(())
    }

    // A dense row under a direction of ±1.
    fn scan_dense_unit<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        lines: Lines<'_>,
        limits: ratio::Limits,
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let Lines {
            values,
            sides,
            scaled,
            reduced,
            fixed,
            ..
        } = lines;
        let split = if lines.all_lower {
            lines.structurals
        } else {
            0
        };
        if lines.all_lower {
            self.scan_dense_lower::<MODE, DIR_POS>(
                (
                    values.get(..split).ok_or(missing)?,
                    sides.get(..split).ok_or(missing)?,
                ),
                (scaled, reduced),
                limits,
                filter,
            )?;
        }
        self.scan_dense_general::<MODE, DIR_POS>(
            u32::try_from(split).map_err(|_| missing)?,
            (
                values.get(split..).ok_or(missing)?,
                sides.get(split..).ok_or(missing)?,
            ),
            (scaled, reduced, fixed),
            limits,
            filter,
        )
    }

    // A dense row under any other direction.
    fn scan_dense_scaled<const MODE: u8>(
        &mut self,
        lines: Lines<'_>,
        step: (f64, ratio::Limits),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: &"breakpoint::collect",
        };
        let sides = lines.sides.get(..lines.values.len()).ok_or(missing)?;
        let mut base = 0_u32;
        for (alphas, sides) in lines.values.chunks(8).zip(sides.chunks(8)) {
            let any = alphas.iter().fold(0_u64, |acc, v| acc | v.to_bits());
            if any != 0 {
                for (offset, (&alpha, &side)) in (0_u32..).zip(alphas.iter().zip(sides)) {
                    if alpha == 0.0 || side == 0 {
                        continue;
                    }
                    self.push_entry::<MODE>(
                        (slot::Var::from_slot(base.saturating_add(offset)), alpha),
                        side,
                        step,
                        (lines.scaled, lines.reduced, lines.fixed),
                        filter,
                    )?;
                }
            }
            base = base.saturating_add(8);
        }
        Ok(())
    }

    // The entries of a tidy sparse row under a direction of ±1.
    fn scan_sparse_unit<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        lines: Lines<'_>,
        limits: ratio::Limits,
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let slices = (lines.values, lines.sides, lines.scaled, lines.reduced);
        if lines.all_lower {
            let sorted = row.tracking() == scattered::Index::Listed;
            self.scan_sparse_lower::<MODE, DIR_POS>(
                (row.keys_slice(), lines.structurals, sorted),
                slices,
                limits,
                lines.fixed,
                filter,
            )
        } else {
            self.scan_sparse_general::<MODE, DIR_POS>(
                row.keys_slice(),
                slices,
                limits,
                lines.fixed,
                filter,
            )
        }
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
