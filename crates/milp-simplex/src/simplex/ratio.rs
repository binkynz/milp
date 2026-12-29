//! Unified Harris two-pass ratio tests with exact BFRT split (`win_start`/`win_end`/`rem_slope`)
//! and smallest-index Bland tie-breaking for both dual and primal simplex.

use milp_core::domain::BoundSide;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use super::primal::phase::PrimalPhase;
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
    pub(super) col: Col,
    /// Non-negative reduced-cost magnitude `max(rc * sign(oriented), 0)`.
    pub(super) rc_mag: f64,
    /// Oriented pivot-row coefficient (`row_val * leaving_dir`).
    pub(super) oriented: f64,
    /// Column-scaled dual tolerance.
    pub(super) dual_tol: f64,
    /// Finite bound width `upper - lower`, or `None` if one-sided/free.
    pub(super) width: Option<f64>,
    /// Precomputed exact breakpoint ratio `rc_mag / |oriented|`.
    pub(super) ratio: f64,
    /// Running suffix minimum of `(rc_mag + dual_tol) / |oriented|`.
    pub(super) relaxed_floor: f64,
}

impl DualCandidate {
    /// Constructs a dual ratio-test candidate, precomputing `ratio` and `relaxed_floor` once.
    #[must_use]
    pub(super) fn new(
        col: Col,
        rc_mag: f64,
        oriented: f64,
        dual_tol: f64,
        width: Option<f64>,
    ) -> Self {
        let inv_abs = 1.0 / oriented.abs();
        Self {
            col,
            rc_mag,
            oriented,
            dual_tol,
            width,
            ratio: rc_mag * inv_abs,
            relaxed_floor: (rc_mag + dual_tol) * inv_abs,
        }
    }

    /// Precomputed exact breakpoint ratio `rc_mag / |oriented|`.
    #[inline]
    #[must_use]
    pub(super) const fn ratio(&self) -> f64 {
        self.ratio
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
    flips: Vec<(Col, BoundSide, f64)>,
    changed_rows: Vec<Position>,
    dual_cands: Vec<DualCandidate>,
    primal_bps: Vec<PrimalBreakpoint>,
    entry_penalty: Vec<u32>,
    slack: f64,
}

impl RatioScratch {
    /// Creates an empty reusable ratio workspace.
    #[must_use]
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Records a column entry during a degenerate/stalled pivot for Harris tie-break aging.
    pub(super) fn bump_entry_penalty(&mut self, col: Col) {
        let idx = col.index();
        if idx >= self.entry_penalty.len() {
            self.entry_penalty.resize(idx.saturating_add(1), 0);
        }
        if let Some(slot) = self.entry_penalty.get_mut(idx) {
            *slot = (*slot).saturating_add(1).min(MAX_ENTRY_PENALTY);
        }
    }

    /// Clears entry-history penalties on refactorization or clean-up.
    pub(super) fn clear_entry_penalties(&mut self) {
        self.entry_penalty.fill(0);
    }

    #[inline]
    fn penalized_mag(&self, col: Col, oriented: f64) -> f64 {
        let pen = self.entry_penalty.get(col.index()).copied().unwrap_or(0);
        if pen == 0 {
            oriented.abs()
        } else {
            oriented.abs() / (1.0 + 0.1 * f64::from(pen))
        }
    }

    /// Selected BFRT bound flips `(col, target_side, width)` for the current pivot.
    #[must_use]
    pub(crate) fn flips(&self) -> &[(Col, BoundSide, f64)] {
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

    /// Records one dual candidate column.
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
                    .map_or(f64::INFINITY, |width| width * cand.oriented.abs())
            })
            .sum();
        excess - self.slack - reach
    }

    /// Executes the dual ratio test (Harris long-step with exact BFRT split, or Bland's rule).
    /// Populates `self.flips` with the validated flips.
    /// # Errors
    /// Returns [`Error::NumericalFailure`] if any candidate has non-finite or zero ratio data.
    pub(super) fn select_dual(
        &mut self,
        rule: PricingRule,
        excess: f64,
        primal_tol: f64,
    ) -> Result<Option<DualCandidate>, Error> {
        self.flips.clear();
        if self.dual_cands.iter().any(|cand| {
            !cand.oriented.is_finite()
                || cand.oriented == 0.0
                || !cand.ratio().is_finite()
                || !cand.relaxed_floor.is_finite()
        }) {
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
            let keep = if idx < win_start {
                cand.rc_mag
                    .total_cmp(&(dual_step * cand.oriented.abs() + cand.dual_tol))
                    .is_le()
            } else if cand.ratio.total_cmp(&dual_step).is_gt() {
                false
            } else {
                let next_slope = rem_slope - width * cand.oriented.abs();
                if next_slope.total_cmp(&primal_tol).is_gt() {
                    rem_slope = next_slope;
                    true
                } else {
                    false
                }
            };
            if keep {
                let target = if cand.oriented.total_cmp(&0.0).is_gt() {
                    BoundSide::Upper
                } else {
                    BoundSide::Lower
                };
                self.flips.push((cand.col, target, width));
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
        let mut floor = tail_floor;
        let mut largest = Peak::ZERO;
        if let Some(prefix) = self.dual_cands.get_mut(..active_end) {
            for cand in prefix.iter_mut().rev() {
                floor = f64_min(floor, cand.relaxed_floor);
                cand.relaxed_floor = floor;
                largest.raise_abs(cand.oriented);
            }
        }
        let stable = largest.get() * DUAL_STABLE_PIVOT_FRACTION;

        let mut slope = excess;
        let mut passed = 0_usize;
        let mut chosen: Option<DualLongStep> = None;
        while passed < active_end
            && let Some(rest) = self.dual_cands.get(passed..active_end)
            && let Some(head) = rest.first()
        {
            let slope_before = slope;
            let bound = head.relaxed_floor;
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
                    slope - width * cand.oriented.abs()
                });
            }
            let bucket_end = passed.saturating_add(size);
            let improves = chosen.is_none_or(|prev| {
                best.oriented.abs().total_cmp(&stable).is_ge()
                    || best
                        .oriented
                        .abs()
                        .total_cmp(&prev.entering.oriented.abs())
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
                    left_slope + w * cand.oriented.abs()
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
                    band_slope + w * cand.oriented.abs()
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
