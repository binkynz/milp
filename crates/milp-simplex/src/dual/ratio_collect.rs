//! Single-pass Group-1 bounded collection for the bound-flipping ratio test.
//!
//! Probes evenly spaced row entries to seed a safe relaxed-breakpoint cutoff before scanning, fuses sub-tolerance tidying with the bounded Group-1 scan on dense rows (`ratio/dense.rs`), checks fixed status via a compact bitmap so scaled bounds are loaded only for candidates below the cutoff, and falls back to full collection only when Group 1 passes.
//!
//! # References
//!
//! - Robert Fourer (1994). Notes on the dual simplex method. Unpublished draft report, Northwestern University, March 1994.
//! - István Maros (2003). A generalized dual phase-2 simplex algorithm. European Journal of Operational Research 149(1):1-16.

use crate::dual::{ratio, ratio_breakpoints as breakpoint};
use crate::index::Key as _;
use crate::slot;
use crate::sparse::{bitmap, scattered};
use crate::state::{self, domain};
use crate::{policy, session};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ThresholdMode {
    Dynamic,
    Fixed,
}

pub(super) const SCAN_ALL: u8 = 0;
pub(super) const SCAN_BOUNDED: u8 = 1;
pub(super) const SCAN_ABOVE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FilterSkip {
    None,
    SkippedSome,
}

#[derive(Clone, Copy)]
pub(super) struct Filter {
    pub(super) hidden: f64,
    pub(super) eligible: usize,
    pub(super) min_relaxed: f64,
    pub(super) thresh: f64,
    pub(super) skip: FilterSkip,
    pub(super) threshold_mode: ThresholdMode,
}

impl Filter {
    fn new() -> Filter {
        Filter {
            hidden: 0.0,
            eligible: 0,
            min_relaxed: f64::INFINITY,
            thresh: f64::INFINITY,
            skip: FilterSkip::None,
            threshold_mode: ThresholdMode::Dynamic,
        }
    }

    #[inline]
    pub(super) fn seed(&mut self, relaxed: f64) {
        if self.threshold_mode == ThresholdMode::Dynamic && relaxed < self.min_relaxed {
            self.min_relaxed = relaxed;
            self.thresh = breakpoint::Breakpoints::threshold(relaxed);
        }
    }
}

impl breakpoint::Breakpoints {
    const BOUNDED_MIN_KEYS: usize = 64;
    const MIN_PROBE_SAMPLES: usize = 32;
    const MAX_PROBE_SAMPLES: usize = 256;

    // The nonbasics of the pivot row that the step can drive to a breakpoint. Returns
    // Σ |α_rj|·(u_j − l_j) over the entries below the pivot tolerance that the step would also
    // drive to one.
    pub(crate) fn collect(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        direction: f64,
        limits: ratio::Limits,
    ) -> Result<f64, session::InvariantError> {
        self.clear();
        let mut filter = Filter::new();
        self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
        Ok(filter.hidden)
    }

    // Appends only the candidates skipped by an earlier `Fixed(threshold(min_relaxed))` scan,
    // keeping previously collected prefixes and flips untouched.
    pub(crate) fn collect_above(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        direction: f64,
        limits: ratio::Limits,
        min_relaxed: f64,
    ) -> Result<(), session::InvariantError> {
        self.prepare_tail();
        let mut filter = Filter::new();
        filter.min_relaxed = min_relaxed;
        filter.thresh = breakpoint::Breakpoints::threshold(min_relaxed);
        filter.threshold_mode = ThresholdMode::Fixed;
        self.scan::<SCAN_ABOVE>(row, state, (direction, limits), &mut filter)
    }

    // Second-pass bounded scan using a sampled slope-absorbing window cutoff. When any
    // candidate above `limit` is skipped, `ScanMode::Window(window)` records `window` so
    // `walk_within` remains bit-identical to full collection while `threshold(window)`
    // maintains a floating-point safety margin above `window`.
    pub(crate) fn collect_windowed(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        direction: f64,
        limits: ratio::Limits,
        rem_slope: f64,
    ) -> Result<breakpoint::Scan, session::InvariantError> {
        self.clear();
        let mut filter = Filter::new();
        let (inner, outer) =
            breakpoint::Breakpoints::probe_window(row, state, (direction, limits), rem_slope);
        if outer.is_finite() {
            let limit = breakpoint::Breakpoints::threshold(outer);
            filter.min_relaxed = outer;
            filter.thresh = limit;
            filter.threshold_mode = ThresholdMode::Fixed;
            self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
            let mode = if filter.skip == FilterSkip::None {
                breakpoint::ScanMode::Complete
            } else if inner.is_finite() && outer > inner {
                let inner_thresh = breakpoint::Breakpoints::threshold(inner);
                self.partition_overflow(inner_thresh);
                breakpoint::ScanMode::TwoBucket { inner, outer }
            } else {
                breakpoint::ScanMode::Window(outer)
            };
            Ok(breakpoint::Scan {
                hidden: filter.hidden,
                eligible: filter.eligible,
                mode,
            })
        } else {
            self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
            Ok(breakpoint::Scan {
                hidden: filter.hidden,
                eligible: filter.eligible,
                mode: breakpoint::ScanMode::Complete,
            })
        }
    }

    fn probe_window(
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        rem_slope: f64,
    ) -> (f64, f64) {
        const WINDOW_SAMPLES: usize = 192;
        let sides = state.partition().side_slice();
        let scaled = state.domain().scaled_slice();
        let (fixed, fixed_count) = state.domain().fixed_bitmap();
        let reduced = state.price().reduced_slice();
        let row_values = row.values();
        let mut samples = [(0.0_f64, 0.0_f64); WINDOW_SAMPLES];
        let mut n_samples = 0_usize;

        let step = if row.is_dense_tidy() || row.is_dense_dirty() {
            let total = row_values.len();
            let stride = (total / WINDOW_SAMPLES).max(1);
            let tidy = row.pattern() == scattered::Pattern::Tidy;
            let mut slot = 0;
            while let Some(&alpha) = row_values.get(slot) {
                if alpha != 0.0
                    && (tidy || alpha.abs() >= policy::ZERO)
                    && let Some(&side) = sides.get(slot)
                    && side != 0
                {
                    let directed = direction * alpha;
                    let side_f = f64::from(side);
                    if side_f * directed > 0.0
                        && limits.admits(alpha)
                        && (fixed_count == 0
                            || !fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)))
                        && let (Some(&d), Some(b), Some(dst)) = (
                            reduced.get(slot),
                            scaled.get(slot),
                            samples.get_mut(n_samples),
                        )
                    {
                        let relaxed = (d + side_f * limits.dual()) / directed;
                        let drop = (b.upper - b.lower) * alpha.abs();
                        *dst = (relaxed, drop);
                        n_samples += 1;
                    }
                }
                slot = slot.saturating_add(stride);
            }
            stride as f64
        } else {
            let keys = row.keys_slice();
            let stride = (keys.len() / WINDOW_SAMPLES).max(1);
            let tidy = row.pattern() == scattered::Pattern::Tidy;
            let mut at = 0;
            while let Some(&var) = keys.get(at) {
                let slot = var.slot();
                if let (Some(&alpha), Some(&side)) = (row_values.get(slot), sides.get(slot))
                    && (tidy || alpha.abs() >= policy::ZERO)
                    && side != 0
                {
                    let directed = direction * alpha;
                    let side_f = f64::from(side);
                    if side_f * directed > 0.0
                        && limits.admits(alpha)
                        && (fixed_count == 0
                            || !fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)))
                        && let (Some(&d), Some(b), Some(dst)) = (
                            reduced.get(slot),
                            scaled.get(slot),
                            samples.get_mut(n_samples),
                        )
                    {
                        let relaxed = (d + side_f * limits.dual()) / directed;
                        let drop = (b.upper - b.lower) * alpha.abs();
                        *dst = (relaxed, drop);
                        n_samples += 1;
                    }
                }
                at = at.saturating_add(stride);
            }
            stride as f64
        };

        let Some(used) = samples.get_mut(..n_samples) else {
            return (f64::INFINITY, f64::INFINITY);
        };
        if used.len() < 8 {
            return (f64::INFINITY, f64::INFINITY);
        }
        used.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let inner_target = rem_slope * 4.0;
        let outer_target = rem_slope * 12.0;
        let mut inner = f64::INFINITY;
        let mut outer = f64::INFINITY;
        let mut cum = 0.0;
        for &(relaxed, drop) in used.iter() {
            cum += drop * step;
            if !inner.is_finite() && cum >= inner_target {
                inner = relaxed;
            }
            if cum >= outer_target {
                outer = relaxed;
                break;
            }
        }
        (inner, outer)
    }

    // Same bounded scan, fusing dense row tidying with scanning when `row` is untidy dense.
    // When `window_slope` is provided on a large row, seeds the scan directly from a
    // sampled BFRT window so flipping pivots avoid a second full scan.
    pub(crate) fn collect_bounded_mut(
        &mut self,
        row: &mut scattered::Scattered<slot::Var>,
        state: &state::State,
        direction: f64,
        limits: ratio::Limits,
        window_slope: Option<f64>,
    ) -> Result<breakpoint::Scan, session::InvariantError> {
        self.clear();
        let mut filter = Filter::new();
        if let Some(slope) = window_slope {
            let (window, _) =
                breakpoint::Breakpoints::probe_window(row, state, (direction, limits), slope);
            if window.is_finite() {
                filter.min_relaxed = window;
                filter.thresh = breakpoint::Breakpoints::threshold(window);
                filter.threshold_mode = ThresholdMode::Fixed;
            }
        }
        if row.is_dense_dirty() {
            if self.try_scan_dense_fused(row, state, (direction, limits), &mut filter)? {
                return Ok(self.finish_bounded(filter));
            }
            row.tidy_dense();
        }
        let bounded = row.is_dense_tidy()
            || row.keys_slice().len() >= breakpoint::Breakpoints::BOUNDED_MIN_KEYS;
        if bounded {
            if filter.threshold_mode == ThresholdMode::Dynamic {
                breakpoint::Breakpoints::probe(row, state, (direction, limits), &mut filter);
            }
            self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
        } else {
            self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
        }
        Ok(self.finish_bounded(filter))
    }

    fn finish_bounded(&mut self, filter: Filter) -> breakpoint::Scan {
        if filter.skip == FilterSkip::None {
            return breakpoint::Scan {
                hidden: filter.hidden,
                eligible: filter.eligible,
                mode: breakpoint::ScanMode::Complete,
            };
        }
        if filter.threshold_mode == ThresholdMode::Fixed {
            return breakpoint::Scan {
                hidden: filter.hidden,
                eligible: filter.eligible,
                mode: breakpoint::ScanMode::Window(filter.min_relaxed),
            };
        }
        let cutoff = filter.min_relaxed.max(0.0);
        self.candidates
            .retain(|candidate| candidate.step() <= cutoff);
        let loose_end = self.candidates.len();
        self.set_loose(0..loose_end);
        breakpoint::Scan {
            hidden: filter.hidden,
            eligible: filter.eligible,
            mode: breakpoint::ScanMode::FirstGroup,
        }
    }

    #[inline]
    pub(super) fn threshold(min_relaxed: f64) -> f64 {
        if !min_relaxed.is_finite() {
            return f64::INFINITY;
        }
        min_relaxed.max(0.0) * (1.0 + 1e-10) + 1e-14
    }

    // Samples evenly spaced positions across the row to seed `filter.thresh` before slot 0.
    pub(super) fn probe(
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        filter: &mut Filter,
    ) {
        let sides = state.partition().side_slice();
        let (fixed, fixed_count) = state.domain().fixed_bitmap();
        let reduced = state.price().reduced_slice();
        let row_values = row.values();
        let mut try_slot = |slot: usize, alpha: f64| {
            let Some(&side) = sides.get(slot) else {
                return;
            };
            if side == 0 {
                return;
            }
            let directed = direction * alpha;
            let side = f64::from(side);
            if side * directed <= 0.0 || !limits.admits(alpha) {
                return;
            }
            if fixed_count != 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
                return;
            }
            if let Some(&d) = reduced.get(slot) {
                filter.seed((d + side * limits.dual()) / directed);
            }
        };
        if row.is_dense_tidy() || row.is_dense_dirty() {
            let tidy = row.pattern() == scattered::Pattern::Tidy;
            let samples = (row_values.len() / 512).clamp(
                breakpoint::Breakpoints::MIN_PROBE_SAMPLES,
                breakpoint::Breakpoints::MAX_PROBE_SAMPLES,
            );
            let step = (row_values.len() / samples).max(1);
            let mut slot = 0;
            while let Some(&alpha) = row_values.get(slot) {
                if alpha != 0.0 && (tidy || alpha.abs() >= policy::ZERO) {
                    try_slot(slot, alpha);
                }
                slot = slot.saturating_add(step);
            }
        } else {
            let tidy = row.pattern() == scattered::Pattern::Tidy;
            let keys = row.keys_slice();
            let samples = (keys.len() / 512).clamp(
                breakpoint::Breakpoints::MIN_PROBE_SAMPLES,
                breakpoint::Breakpoints::MAX_PROBE_SAMPLES,
            );
            let step = (keys.len() / samples).max(1);
            let mut at = 0;
            while let Some(&var) = keys.get(at) {
                if let Some(&alpha) = row_values.get(var.slot())
                    && (tidy || alpha.abs() >= policy::ZERO)
                {
                    try_slot(var.slot(), alpha);
                }
                at = at.saturating_add(step);
            }
        }
    }

    fn scan<const MODE: u8>(
        &mut self,
        row: &scattered::Scattered<slot::Var>,
        state: &state::State,
        (direction, limits): (f64, ratio::Limits),
        filter: &mut Filter,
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
        filter: &mut Filter,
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
                if MODE == SCAN_ABOVE || directed <= 0.0 || *sides.get(slot).ok_or(missing)? == 0 {
                    continue;
                }
                let bounds = *scaled.get(slot).ok_or(missing)?;
                filter.hidden += directed.abs() * (bounds.upper - bounds.lower);
                continue;
            }
            if *sides.get(slot).ok_or(missing)? == 0 {
                continue;
            }
            if MODE != SCAN_ABOVE {
                eligible += 1;
            }
            let d = *reduced.get(slot).ok_or(missing)?;
            if MODE == SCAN_BOUNDED && d > thresh * directed {
                skipped = FilterSkip::SkippedSome;
                continue;
            }
            if MODE == SCAN_ABOVE
                && d.partial_cmp(&(thresh * directed)) != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled.get(slot).ok_or(missing)?;
            let relaxed = (d + dual_tol) / directed;
            if MODE == SCAN_BOUNDED {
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
        filter: &mut Filter,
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
                if MODE != SCAN_ABOVE {
                    let bounds = *scaled.get(slot).ok_or(missing)?;
                    filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
                }
                continue;
            }
            if MODE != SCAN_ABOVE {
                eligible += 1;
            }
            let &d = reduced.get(slot).ok_or(missing)?;
            if MODE == SCAN_BOUNDED && side_f * d > thresh * abs_alpha {
                skipped = FilterSkip::SkippedSome;
                continue;
            }
            if MODE == SCAN_ABOVE
                && (side_f * d).partial_cmp(&(thresh * abs_alpha))
                    != Some(std::cmp::Ordering::Greater)
            {
                continue;
            }
            let bounds = *scaled.get(slot).ok_or(missing)?;
            let relaxed = (d + side_f * dual_tol) / directed;
            if MODE == SCAN_BOUNDED {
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

    #[inline]
    pub(super) fn push_entry<const MODE: u8>(
        &mut self,
        (var, alpha): (slot::Var, f64),
        side: i8,
        (direction, limits): (f64, ratio::Limits),
        (scaled, reduced, (fixed, fixed_count)): (
            &[domain::Scaled],
            &[f64],
            (&bitmap::Bitmap, u32),
        ),
        filter: &mut Filter,
    ) -> Result<(), session::InvariantError> {
        let directed = direction * alpha;
        let side = f64::from(side);
        if side * directed <= 0.0 {
            return Ok(());
        }
        let missing = session::InvariantError {
            at: "breakpoint::collect",
        };
        let slot = var.slot();
        if fixed_count != 0 && fixed.contains(u32::try_from(slot).unwrap_or(u32::MAX)) {
            return Ok(());
        }
        let abs_alpha = alpha.abs();
        if !limits.admits(alpha) {
            if MODE != SCAN_ABOVE {
                let bounds = *scaled.get(slot).ok_or(missing)?;
                filter.hidden += abs_alpha * (bounds.upper - bounds.lower);
            }
            return Ok(());
        }
        if MODE != SCAN_ABOVE {
            filter.eligible += 1;
        }
        let d = *reduced.get(slot).ok_or(missing)?;
        if MODE == SCAN_BOUNDED && side * d > filter.thresh * directed.abs() {
            filter.skip = FilterSkip::SkippedSome;
            return Ok(());
        }
        if MODE == SCAN_ABOVE
            && (side * d).partial_cmp(&(filter.thresh * directed.abs()))
                != Some(std::cmp::Ordering::Greater)
        {
            return Ok(());
        }
        let bounds = *scaled.get(slot).ok_or(missing)?;
        let relaxed = (d + side * limits.dual()) / directed;
        if MODE == SCAN_BOUNDED {
            filter.seed(relaxed);
        }
        self.candidates.push(breakpoint::Candidate {
            var,
            alpha,
            step: (d / directed).max(0.0),
            relaxed,
            width: bounds.upper - bounds.lower,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Filter, SCAN_ALL, SCAN_BOUNDED};
    use crate::dual::{ratio, ratio_breakpoints as breakpoint};
    use crate::sparse::scattered;
    use crate::{session, slot, state};

    impl breakpoint::Breakpoints {
        // Single-pass scan that skips divisions and pushes for candidates provably beyond the
        // lowest relaxed breakpoint seen so far; when any candidate is skipped, `candidates` holds
        // Group 1.
        pub(crate) fn collect_bounded(
            &mut self,
            row: &scattered::Scattered<slot::Var>,
            state: &state::State,
            direction: f64,
            limits: ratio::Limits,
        ) -> Result<breakpoint::Scan, session::InvariantError> {
            self.clear();
            let mut filter = Filter::new();
            let bounded = row.is_dense_tidy()
                || row.keys_slice().len() >= breakpoint::Breakpoints::BOUNDED_MIN_KEYS;
            if bounded {
                breakpoint::Breakpoints::probe(row, state, (direction, limits), &mut filter);
                self.scan::<SCAN_BOUNDED>(row, state, (direction, limits), &mut filter)?;
            } else {
                self.scan::<SCAN_ALL>(row, state, (direction, limits), &mut filter)?;
            }
            Ok(self.finish_bounded(filter))
        }
    }
}
