//! Dispatch and sparse row scanners for breakpoint collection.

use std::cmp::Ordering;

use milp_core::index::Key as _;

use crate::dual::{ratio, ratio_breakpoints as breakpoint};
use crate::slot;
use crate::sparse::{bitmap, scattered};
use crate::state::{self, domain};
use crate::{policy, session};

impl breakpoint::Breakpoints {
    pub(super) fn scan<const MODE: u8>(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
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
                for (slot, (&alpha, &side)) in (start..).zip(
                    row_values
                        .get(structurals..)
                        .ok_or(missing)?
                        .iter()
                        .zip(sides.get(structurals..).ok_or(missing)?),
                ) {
                    if alpha == 0.0 || side == 0 {
                        continue;
                    }
                    self.push_entry::<MODE>(
                        (slot::Var::from_slot(slot), alpha),
                        side,
                        (direction, limits),
                        (scaled, reduced, fixed),
                        filter,
                    )?;
                }
                return Ok(());
            }
            if direction.abs() == 1.0 {
                if direction > 0.0 {
                    return self.scan_dense_general::<MODE, true>(
                        (row_values, sides),
                        (scaled, reduced, fixed),
                        limits,
                        filter,
                    );
                }
                return self.scan_dense_general::<MODE, false>(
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
                        (direction, limits),
                        fixed,
                        filter,
                    )?;
                } else {
                    self.scan_sparse_lower::<MODE, false>(
                        (row.keys_slice(), structurals, sorted),
                        (row_values, sides, scaled, reduced),
                        (direction, limits),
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
        (direction, limits): (f64, ratio::Limits),
        fixed: (&bitmap::Bitmap, u32),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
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
            if directed < pivot_tol || directed.is_nan() {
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
        for &var in tail_keys {
            let slot = var.slot();
            let alpha = *row_values.get(slot).ok_or(missing)?;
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
        Ok(())
    }

    fn scan_sparse_general<const MODE: u8, const DIR_POS: bool>(
        &mut self,
        keys: &[slot::Var],
        (row_values, sides, scaled, reduced): (&[f64], &[i8], &[domain::Scaled], &[f64]),
        limits: ratio::Limits,
        (fixed, fixed_count): (&bitmap::Bitmap, u32),
        filter: &mut super::Filter,
    ) -> Result<(), session::InvariantError> {
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let dual_tol = limits.dual();
        let pivot_tol = limits.pivot();
        let has_fixed = fixed_count != 0;
        let mut eligible = filter.eligible;
        let mut skipped = filter.skip;
        let mut thresh = filter.thresh;
        for &var in keys {
            let slot = var.slot();
            let &side = sides.get(slot).ok_or(missing)?;
            if side == 0 {
                continue;
            }
            let alpha = *row_values.get(slot).ok_or(missing)?;
            let directed = if DIR_POS { alpha } else { -alpha };
            let side_f = f64::from(side);
            if side_f * directed <= 0.0 {
                continue;
            }
            if has_fixed && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
                continue;
            }
            let abs_alpha = alpha.abs();
            if abs_alpha < pivot_tol || abs_alpha.is_nan() {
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
        filter.eligible = eligible;
        filter.skip = skipped;
        Ok(())
    }
}
