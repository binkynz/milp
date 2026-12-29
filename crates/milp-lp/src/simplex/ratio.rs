//! Unified Harris two-pass ratio tests with exact BFRT split (`win_start`/`win_end`/`rem_slope`)
//! and smallest-index Bland tie-breaking for both dual and primal simplex.

use milp_core::domain::BoundSide;
use milp_core::index::IndexVec;
use milp_core::units::{Peak, PositiveFiniteF64, Sign};
use milp_core::util::{f64_max, f64_min};

pub(super) use super::pricing::{BoundFlip, NonZeroFiniteF64};
use super::primal::PrimalPhase;
use super::schedule::PricingRule;
use crate::error::{Error, Stage};
use crate::lp::{Col, Position};

/// Pivots below this fraction of the largest candidate are avoided when a stable one exists.
const DUAL_STABLE_PIVOT_FRACTION: f64 = 1e-6;
/// Primal Phase-I pivot stability preference relative to largest candidate.
const PRIMAL_STABLE_PIVOT: f64 = 1e-5;
/// Relative tie tolerance used by Bland's smallest-index rule.
const BLAND_TIE_TOL: f64 = 1e-12;
/// Maximum entry-history penalty applied in Harris tie-breaking.
const MAX_ENTRY_PENALTY: u32 = 16;
/// Minimum dual candidate count triggering linear-time BFRT partitioning instead of full sort.
const BFRT_PARTITION_THRESHOLD: usize = 64;

/// Nonbasic column whose reduced cost moves toward zero along the dual step.
#[derive(Clone, Copy, Debug)]
pub(super) struct DualCandidate {
    /// Nonbasic column index.
    col: Col,
    /// Non-negative reduced-cost magnitude `max(rc * sign(oriented), 0)`.
    rc_mag: f64,
    /// Oriented pivot-row coefficient (`row_val * leaving_dir`), guaranteed nonzero finite.
    oriented: NonZeroFiniteF64,
    /// Column-scaled dual tolerance.
    dual_tol: f64,
    /// Strictly positive finite bound width `upper - lower`, or `None` if one-sided/free.
    width: Option<PositiveFiniteF64>,
    /// Precomputed exact breakpoint ratio `rc_mag / |oriented|`.
    ratio: f64,
    /// Per-candidate Harris relaxed ratio `(rc_mag + dual_tol) / |oriented|` (never overwritten).
    relaxed_floor: f64,
}

impl DualCandidate {
    /// Validates inputs and constructs a dual ratio-test candidate, precomputing `ratio` and
    /// `relaxed_floor` once.
    /// # Errors
    /// Returns [`Error::NumericalFailure`] if `oriented` is zero or non-finite, or if `rc_mag`,
    /// `dual_tol`, `ratio`, `relaxed_floor`, or `width` is invalid.
    pub(super) fn try_new(
        col: Col,
        rc_mag: f64,
        oriented: f64,
        dual_tol: f64,
        width: Option<PositiveFiniteF64>,
    ) -> Result<Self, Error> {
        let oriented = NonZeroFiniteF64::new(oriented)?;
        if !rc_mag.is_finite() || !dual_tol.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let inv_abs = 1.0 / oriented.abs().get();
        let ratio = rc_mag * inv_abs;
        let relaxed_floor = (rc_mag + dual_tol) * inv_abs;
        if !inv_abs.is_finite() || !ratio.is_finite() || !relaxed_floor.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        Ok(Self {
            col,
            rc_mag,
            oriented,
            dual_tol,
            width,
            ratio,
            relaxed_floor,
        })
    }

    #[inline]
    #[must_use]
    pub(super) const fn col(&self) -> Col {
        self.col
    }

    #[inline]
    #[must_use]
    pub(super) const fn rc_mag(&self) -> f64 {
        self.rc_mag
    }

    /// Precomputed exact breakpoint ratio `rc_mag / |oriented|`.
    #[inline]
    #[must_use]
    pub(super) const fn ratio(&self) -> f64 {
        self.ratio
    }

    #[inline]
    #[must_use]
    pub(super) const fn relaxed_floor(&self) -> f64 {
        self.relaxed_floor
    }

    #[cfg(test)]
    pub(super) const fn set_relaxed_floor(&mut self, value: f64) {
        self.relaxed_floor = value;
    }
}

#[derive(Clone, Copy, Debug)]
struct DualLongStep {
    win_start: usize,
    win_end: usize,
    slope_before: f64,
    entering: DualCandidate,
}

/// Basic-variable breakpoint encountered during a primal simplex step.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrimalBreakpoint {
    /// Basis slot index.
    pub(super) pos: Position,
    /// Basic extended column index.
    pub(super) col: Col,
    /// Bound side hit at this breakpoint.
    pub(super) side: BoundSide,
    /// Exact step length to reach `side`.
    pub(super) exact: f64,
    /// Harris-relaxed step length allowing tolerance slack.
    pub(super) relaxed: f64,
    /// Magnitude `|alpha_i|` of the step rate.
    pub(super) rate: f64,
}

/// Reusable scratch storage for dual/primal Harris & Bland ratio tests, BFRT bound flips, and
/// sparse changed-row tracking.
#[derive(Clone, Debug, Default)]
pub(crate) struct RatioScratch {
    flips: Vec<BoundFlip>,
    changed_rows: Vec<Position>,
    dual_cands: Vec<DualCandidate>,
    suffix_floors: Vec<f64>,
    primal_bps: Vec<PrimalBreakpoint>,
    entry_penalty: IndexVec<Col, u32>,
    slack: f64,
}

impl RatioScratch {
    /// Creates an empty reusable ratio workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Ensures the column-indexed entry-penalty table covers `col_count` without shrinking.
    pub(crate) fn ensure_col_capacity(&mut self, col_count: usize) -> Result<(), Error> {
        if self.entry_penalty.len() < col_count {
            self.entry_penalty.try_fill(col_count, 0)?;
        }
        Ok(())
    }

    /// Records a column entry during a degenerate/stalled pivot for Harris tie-break aging.
    pub(super) fn bump_entry_penalty(&mut self, col: Col) {
        let needed = col.index().saturating_add(1);
        if needed > self.entry_penalty.len() && self.entry_penalty.try_fill(needed, 0).is_err() {
            return;
        }
        if let Some(slot) = self.entry_penalty.get_mut(col) {
            *slot = (*slot).saturating_add(1).min(MAX_ENTRY_PENALTY);
        }
    }

    /// Clears entry-history penalties on refactorization or clean-up.
    pub(super) fn clear_entry_penalties(&mut self) {
        self.entry_penalty.as_mut_slice().fill(0);
    }

    #[inline]
    fn penalized_mag(&self, col: Col, oriented: NonZeroFiniteF64) -> f64 {
        let mag = oriented.abs().get();
        let pen = self.entry_penalty.get(col).copied().unwrap_or(0);
        if pen == 0 {
            mag
        } else {
            mag / (1.0 + 0.1 * f64::from(pen))
        }
    }

    /// Selected BFRT bound flips for the current pivot.
    #[must_use]
    pub(crate) fn flips(&self) -> &[BoundFlip] {
        &self.flips
    }

    /// Basis positions whose primal values changed during the latest transactional pivot.
    #[must_use]
    pub(crate) fn changed_rows(&self) -> &[Position] {
        &self.changed_rows
    }

    pub(super) fn changed_rows_mut(&mut self) -> &mut Vec<Position> {
        &mut self.changed_rows
    }

    /// Clears dual candidate storage and absorbed tiny-pivot slack.
    pub(super) fn clear_dual(&mut self) {
        self.dual_cands.clear();
        self.flips.clear();
        self.slack = 0.0;
    }

    /// Records one validated dual candidate column.
    pub(super) fn push_dual(&mut self, cand: DualCandidate) {
        self.dual_cands.push(cand);
    }

    /// Accumulates primal slope absorbed by sub-pivot-tolerance genuine row entries.
    pub(super) fn absorb_slack(&mut self, amount: f64) {
        self.slack += amount;
    }

    /// Remaining primal infeasibility margin after flipping every dual candidate.
    #[must_use]
    pub(super) fn dual_margin(&self, excess: f64) -> f64 {
        let reach: f64 = self
            .dual_cands
            .iter()
            .map(|cand| {
                cand.width
                    .map_or(f64::INFINITY, |w| w.get() * cand.oriented.abs().get())
            })
            .sum();
        excess - self.slack - reach
    }

    /// Executes the dual ratio test (Harris long-step with exact BFRT split, or Bland's rule).
    /// Populates `self.flips` with the validated flips.
    /// # Errors
    /// Returns [`Error::NumericalFailure`] if any candidate carries a non-finite relaxed floor.
    pub(super) fn select_dual(
        &mut self,
        rule: PricingRule,
        excess: f64,
        primal_tol: f64,
    ) -> Result<Option<DualCandidate>, Error> {
        self.flips.clear();
        if self
            .dual_cands
            .iter()
            .any(|cand| !cand.relaxed_floor.is_finite())
        {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        if rule == PricingRule::Bland {
            return Ok(self.select_dual_bland());
        }
        let total_len = self.dual_cands.len();
        let (active_end, tail_floor) = if total_len > BFRT_PARTITION_THRESHOLD {
            partition_dual_bfrt(
                &mut self.dual_cands,
                BFRT_PARTITION_THRESHOLD,
                excess,
                primal_tol,
            )
        } else {
            (total_len, f64::INFINITY)
        };
        if let Some(prefix) = self.dual_cands.get_mut(..active_end) {
            prefix.sort_unstable_by(|a, b| {
                a.ratio.total_cmp(&b.ratio).then_with(|| a.col.cmp(&b.col))
            });
        }
        let step_opt = self
            .select_dual_long_step(active_end, tail_floor, excess, primal_tol)
            .or_else(|| {
                if active_end < total_len {
                    self.dual_cands.sort_unstable_by(|a, b| {
                        a.ratio.total_cmp(&b.ratio).then_with(|| a.col.cmp(&b.col))
                    });
                    self.select_dual_long_step(total_len, f64::INFINITY, excess, primal_tol)
                } else {
                    None
                }
            });
        let Some(DualLongStep {
            win_start,
            win_end,
            slope_before,
            entering,
        }) = step_opt
        else {
            return Ok(None);
        };
        let dual_step = entering.ratio;
        let mut rem_slope = slope_before;
        for (idx, cand) in self.dual_cands.iter().take(win_end).copied().enumerate() {
            if cand.col == entering.col {
                continue;
            }
            let Some(width) = cand.width else {
                continue;
            };
            let abs_oriented = cand.oriented.abs().get();
            let keep = if idx < win_start {
                cand.rc_mag
                    .total_cmp(&(dual_step * abs_oriented + cand.dual_tol))
                    .is_le()
            } else if cand.ratio.total_cmp(&dual_step).is_gt() {
                false
            } else {
                let next_slope = rem_slope - width.get() * abs_oriented;
                if next_slope.total_cmp(&primal_tol).is_gt() {
                    rem_slope = next_slope;
                    true
                } else {
                    false
                }
            };
            if keep {
                let target = match cand.oriented.sign() {
                    Sign::Pos => BoundSide::Upper,
                    Sign::Neg => BoundSide::Lower,
                };
                self.flips.push(BoundFlip::new(cand.col, target, width));
            }
        }
        Ok(Some(entering))
    }

    fn select_dual_bland(&self) -> Option<DualCandidate> {
        let min_ratio = self
            .dual_cands
            .iter()
            .map(DualCandidate::ratio)
            .min_by(f64::total_cmp)?;
        let tie_limit = min_ratio + BLAND_TIE_TOL * f64_max(min_ratio, 1.0);
        self.dual_cands
            .iter()
            .filter(|cand| cand.ratio.total_cmp(&tie_limit).is_le())
            .min_by_key(|cand| cand.col)
            .copied()
    }

    fn select_dual_long_step(
        &mut self,
        active_end: usize,
        tail_floor: f64,
        excess: f64,
        primal_tol: f64,
    ) -> Option<DualLongStep> {
        self.suffix_floors.resize(active_end, f64::INFINITY);
        let mut floor = tail_floor;
        let mut largest = Peak::ZERO;
        if let (Some(prefix), Some(suffix)) = (
            self.dual_cands.get(..active_end),
            self.suffix_floors.get_mut(..active_end),
        ) {
            for (cand, out) in prefix.iter().rev().zip(suffix.iter_mut().rev()) {
                floor = f64_min(floor, cand.relaxed_floor);
                *out = floor;
                largest.raise(cand.oriented.abs().get());
            }
        }
        let stable = largest.get() * DUAL_STABLE_PIVOT_FRACTION;

        let mut slope = excess;
        let mut passed = 0_usize;
        let mut chosen: Option<DualLongStep> = None;
        while passed < active_end
            && let Some(rest) = self.dual_cands.get(passed..active_end)
            && let Some(head) = rest.first()
            && let Some(&bound) = self.suffix_floors.get(passed)
        {
            let slope_before = slope;
            let mut best = *head;
            let mut best_pen = self.penalized_mag(best.col, best.oriented);
            let mut size = 0_usize;
            for (_, cand) in rest
                .iter()
                .enumerate()
                .take_while(|&(offset, cand)| offset == 0 || cand.ratio.total_cmp(&bound).is_le())
            {
                size = size.saturating_add(1);
                let cand_pen = self.penalized_mag(cand.col, cand.oriented);
                if cand_pen.total_cmp(&best_pen).is_gt() {
                    best = *cand;
                    best_pen = cand_pen;
                }
                slope = cand.width.map_or(f64::NEG_INFINITY, |width| {
                    slope - width.get() * cand.oriented.abs().get()
                });
            }
            let bucket_end = passed.saturating_add(size);
            let improves = chosen.is_none_or(|prev| {
                best.oriented.abs().get().total_cmp(&stable).is_ge()
                    || best
                        .oriented
                        .abs()
                        .get()
                        .total_cmp(&prev.entering.oriented.abs().get())
                        .is_gt()
            });
            if improves {
                chosen = Some(DualLongStep {
                    win_start: passed,
                    win_end: bucket_end,
                    slope_before,
                    entering: best,
                });
            }
            if slope.total_cmp(&primal_tol).is_le() {
                return chosen;
            }
            passed = bucket_end;
        }
        None
    }

    /// Clears primal breakpoint storage.
    pub(super) fn clear_primal(&mut self) {
        self.primal_bps.clear();
    }

    /// Records one primal breakpoint.
    pub(super) fn push_primal(&mut self, bp: PrimalBreakpoint) {
        self.primal_bps.push(bp);
    }

    /// Selects the blocking primal breakpoint and relaxed upper ratio limit.
    pub(super) fn select_primal(
        &mut self,
        rule: PricingRule,
        phase: PrimalPhase,
        slope: f64,
    ) -> Option<(PrimalBreakpoint, f64)> {
        if rule == PricingRule::Bland {
            return self.select_primal_bland();
        }
        let is_phase1 = phase.is_phase_one();
        let anchor = if is_phase1 {
            self.primal_slope_change_anchor(slope)?
        } else {
            self.primal_bps
                .iter()
                .min_by(|a, b| {
                    a.relaxed
                        .total_cmp(&b.relaxed)
                        .then_with(|| a.col.cmp(&b.col))
                        .then_with(|| a.side.cmp(&b.side))
                })
                .copied()?
        };
        let limit = anchor.relaxed;
        let best = self.select_primal_harris_window(anchor.exact, limit)?;
        if is_phase1 && best.rate.total_cmp(&PRIMAL_STABLE_PIVOT).is_lt() {
            return self
                .select_primal_harris_window(0.0, limit)
                .map(|early| (early, limit));
        }
        Some((best, limit))
    }

    fn primal_slope_change_anchor(&mut self, slope: f64) -> Option<PrimalBreakpoint> {
        self.primal_bps.sort_unstable_by(|a, b| {
            a.relaxed
                .total_cmp(&b.relaxed)
                .then_with(|| a.col.cmp(&b.col))
                .then_with(|| a.side.cmp(&b.side))
        });
        let mut remaining = slope;
        for point in &self.primal_bps {
            remaining -= point.rate;
            if remaining.total_cmp(&0.0).is_le() {
                return Some(*point);
            }
        }
        self.primal_bps.last().copied()
    }

    fn select_primal_harris_window(&self, min_exact: f64, limit: f64) -> Option<PrimalBreakpoint> {
        let pick = |floor: f64| {
            let mut best: Option<PrimalBreakpoint> = None;
            for &bp in &self.primal_bps {
                if bp.exact.total_cmp(&floor).is_lt() || bp.exact.total_cmp(&limit).is_gt() {
                    continue;
                }
                let better = best.is_none_or(|cur| {
                    bp.rate.total_cmp(&cur.rate).is_gt()
                        || (bp.rate.total_cmp(&cur.rate).is_eq() && bp.col < cur.col)
                });
                if better {
                    best = Some(bp);
                }
            }
            best
        };
        pick(min_exact).or_else(|| (min_exact > 0.0).then(|| pick(0.0)).flatten())
    }

    fn select_primal_bland(&self) -> Option<(PrimalBreakpoint, f64)> {
        let min_exact = self
            .primal_bps
            .iter()
            .map(|bp| bp.exact)
            .min_by(f64::total_cmp)?;
        let limit = min_exact + BLAND_TIE_TOL * f64_max(min_exact, 1.0);
        self.primal_bps
            .iter()
            .filter(|bp| bp.exact.total_cmp(&limit).is_le())
            .min_by_key(|bp| (bp.col, bp.side))
            .map(|bp| (*bp, bp.exact))
    }
}

/// Linear-time deterministic median-of-3 quickselect partitioning isolating the active BFRT
/// prefix `0..active_end` while preserving the exact suffix `relaxed_floor` minimum over the
/// discarded tail `active_end..`.
fn partition_dual_bfrt(
    cands: &mut [DualCandidate],
    threshold: usize,
    excess: f64,
    primal_tol: f64,
) -> (usize, f64) {
    let mut lo = 0_usize;
    let mut hi = cands.len();
    let mut rem_slope = excess;
    let mut tail_floor = f64::INFINITY;
    while hi.saturating_sub(lo) > threshold {
        let mid_idx = lo + (hi - lo) / 2;
        let (Some(a), Some(b), Some(c)) = (
            cands.get(lo).map(|x| x.ratio),
            cands.get(mid_idx).map(|x| x.ratio),
            cands.get(hi - 1).map(|x| x.ratio),
        ) else {
            break;
        };
        let pivot = if a.total_cmp(&b).is_le() {
            if b.total_cmp(&c).is_le() {
                b
            } else if a.total_cmp(&c).is_le() {
                c
            } else {
                a
            }
        } else if a.total_cmp(&c).is_le() {
            a
        } else if b.total_cmp(&c).is_le() {
            c
        } else {
            b
        };
        let Some(slice) = cands.get_mut(lo..hi) else {
            break;
        };
        let (mut lt, mut i, mut gt) = (0_usize, 0_usize, slice.len());
        while i < gt {
            let Some(item) = slice.get(i) else {
                break;
            };
            let cmp = item.ratio.total_cmp(&pivot);
            if cmp.is_lt() {
                slice.swap(lt, i);
                lt += 1;
                i += 1;
            } else if cmp.is_gt() {
                gt -= 1;
                slice.swap(i, gt);
            } else {
                i += 1;
            }
        }
        let eq_end = lo + gt;
        let left_end = lo + lt;
        let mut left_slope = 0.0_f64;
        for cand in cands.iter().take(left_end).skip(lo) {
            left_slope = cand.width.map_or(f64::INFINITY, |w| {
                if left_slope.is_infinite() {
                    f64::INFINITY
                } else {
                    left_slope + w.get() * cand.oriented.abs().get()
                }
            });
        }
        if (rem_slope - left_slope).total_cmp(&primal_tol).is_le() {
            for cand in cands.iter().take(hi).skip(left_end) {
                tail_floor = f64_min(tail_floor, cand.relaxed_floor);
            }
            hi = left_end;
            continue;
        }
        let mut band_slope = left_slope;
        for cand in cands.iter().take(eq_end).skip(left_end) {
            band_slope = cand.width.map_or(f64::INFINITY, |w| {
                if band_slope.is_infinite() {
                    f64::INFINITY
                } else {
                    band_slope + w.get() * cand.oriented.abs().get()
                }
            });
        }
        if (rem_slope - band_slope).total_cmp(&primal_tol).is_le() {
            for cand in cands.iter().take(hi).skip(eq_end) {
                tail_floor = f64_min(tail_floor, cand.relaxed_floor);
            }
            return (eq_end, tail_floor);
        }
        rem_slope -= band_slope;
        lo = eq_end;
    }
    (hi, tail_floor)
}
