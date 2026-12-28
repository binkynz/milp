//! Harris two-pass dual ratio test with bound flipping, and Bland's fallback rule.

use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use crate::error::{Error, Stage};
use crate::slot::Col;

/// Pivots below this fraction of the largest candidate are avoided when possible.
const STABLE_PIVOT_FRACTION: f64 = 1e-6;
/// Relative tie window for smallest-index Bland selection.
const BLAND_TIE_TOL: f64 = 1e-12;

/// Nonbasic column whose reduced cost moves toward zero along the dual step.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) col: Col,
    pub(super) rc_mag: f64,
    pub(super) oriented: f64,
    pub(super) dual_tol: f64,
    pub(super) width: Option<f64>,
    pub(super) relaxed_floor: f64,
}

impl Candidate {
    pub(super) fn new(
        col: Col,
        rc_mag: f64,
        oriented: f64,
        dual_tol: f64,
        width: Option<f64>,
    ) -> Candidate {
        Candidate {
            col,
            rc_mag,
            oriented,
            dual_tol,
            width,
            relaxed_floor: (rc_mag + dual_tol) / oriented.abs(),
        }
    }

    fn ratio(&self) -> f64 {
        self.rc_mag / self.oriented.abs()
    }
}

/// Reusable candidate storage for the dual ratio test.
#[derive(Debug, Default)]
pub(super) struct RatioTest {
    candidates: Vec<Candidate>,
    slack: f64,
}

impl RatioTest {
    pub(super) fn clear(&mut self) {
        self.candidates.clear();
        self.slack = 0.0;
    }

    pub(super) fn push(&mut self, candidate: Candidate) {
        self.candidates.push(candidate);
    }

    pub(super) fn absorb(&mut self, amount: f64) {
        self.slack += amount;
    }

    pub(super) fn flips(&self) -> &[Candidate] {
        &self.candidates
    }

    pub(super) fn margin(&self, excess: f64) -> f64 {
        let reach: f64 = self
            .candidates
            .iter()
            .map(|cand| {
                cand.width
                    .map_or(f64::INFINITY, |width| width * cand.oriented.abs())
            })
            .sum();
        excess - self.slack - reach
    }

    pub(super) fn select(
        &mut self,
        is_bland: bool,
        excess: f64,
        primal_tol: f64,
    ) -> Result<Option<Candidate>, Error> {
        if self.candidates.iter().any(|cand| {
            !cand.oriented.is_finite()
                || cand.oriented == 0.0
                || !cand.ratio().is_finite()
                || !cand.relaxed_floor.is_finite()
        }) {
            return Err(Error::NumericalFailure {
                stage: Stage::DualRatioTest,
            });
        }
        if is_bland {
            return Ok(self.select_bland());
        }
        self.candidates.sort_unstable_by(|a, b| {
            a.ratio()
                .total_cmp(&b.ratio())
                .then_with(|| a.col.cmp(&b.col))
        });
        let Some((win_start, win_end, slope_before, entering)) =
            self.select_long_step(excess, primal_tol)
        else {
            return Ok(None);
        };
        self.candidates.truncate(win_end);
        self.filter_valid_flips(
            win_start,
            entering.col,
            entering.ratio(),
            slope_before,
            primal_tol,
        );
        Ok(Some(entering))
    }

    /// Selects the smallest-index candidate among ratios tied with the minimum ratio
    /// without sorting by `(ratio, col)`.
    fn select_bland(&mut self) -> Option<Candidate> {
        let min_ratio = self
            .candidates
            .iter()
            .map(Candidate::ratio)
            .min_by(f64::total_cmp)?;
        let tie_limit = min_ratio + BLAND_TIE_TOL * f64_max(min_ratio, 1.0);
        let chosen = self
            .candidates
            .iter()
            .filter(|cand| cand.ratio().total_cmp(&tie_limit).is_le())
            .min_by_key(|cand| cand.col)
            .copied();
        self.candidates.clear();
        chosen
    }

    fn select_long_step(
        &mut self,
        excess: f64,
        primal_tol: f64,
    ) -> Option<(usize, usize, f64, Candidate)> {
        let mut floor = f64::INFINITY;
        let mut largest = Peak::ZERO;
        for cand in self.candidates.iter_mut().rev() {
            floor = f64_min(floor, cand.relaxed_floor);
            cand.relaxed_floor = floor;
            largest.raise_abs(cand.oriented);
        }
        let stable = largest.get() * STABLE_PIVOT_FRACTION;

        let mut slope = excess;
        let mut passed = 0;
        let mut chosen: Option<(usize, usize, f64, Candidate)> = None;
        while let Some(rest) = self.candidates.get(passed..)
            && let Some(head) = rest.first()
        {
            let slope_before = slope;
            let bound = head.relaxed_floor;
            let mut best = *head;
            let mut size = 0;
            for cand in rest
                .iter()
                .take_while(|cand| cand.ratio().total_cmp(&bound).is_le())
            {
                size += 1;
                if cand.oriented.abs().total_cmp(&best.oriented.abs()).is_gt() {
                    best = *cand;
                }
                slope = cand.width.map_or(f64::NEG_INFINITY, |width| {
                    slope - width * cand.oriented.abs()
                });
            }
            let bucket_end = passed + size.max(1);
            let improves = chosen.is_none_or(|(_, _, _, prev)| {
                best.oriented.abs().total_cmp(&stable).is_ge()
                    || best.oriented.abs().total_cmp(&prev.oriented.abs()).is_gt()
            });
            if improves {
                chosen = Some((passed, bucket_end, slope_before, best));
            }
            if slope.total_cmp(&primal_tol).is_le() {
                return chosen;
            }
            passed = bucket_end;
        }
        None
    }

    fn filter_valid_flips(
        &mut self,
        win_start: usize,
        entering: Col,
        dual_step: f64,
        mut rem_slope: f64,
        primal_tol: f64,
    ) {
        let mut idx = 0_usize;
        self.candidates.retain(|cand| {
            let in_earlier = idx < win_start;
            idx += 1;
            if cand.col == entering {
                return false;
            }
            let Some(width) = cand.width else {
                return false;
            };
            if in_earlier {
                return cand
                    .rc_mag
                    .total_cmp(&(dual_step * cand.oriented.abs() + cand.dual_tol))
                    .is_le();
            }
            if cand.ratio().total_cmp(&dual_step).is_gt() {
                return false;
            }
            let next_slope = rem_slope - width * cand.oriented.abs();
            if next_slope.total_cmp(&primal_tol).is_gt() {
                rem_slope = next_slope;
                true
            } else {
                false
            }
        });
    }
}
