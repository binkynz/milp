//! Harris two-pass dual ratio test with bound flipping, and Bland's fallback rule.

use milp_core::units::Peak;
use milp_core::util::f64_min;

use crate::error::{Error, Stage};
use crate::slot::Col;

/// Pivots below this fraction of the largest candidate are avoided when possible.
const STABLE_PIVOT_FRACTION: f64 = 1e-6;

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
        self.candidates.sort_unstable_by(|a, b| {
            a.ratio()
                .total_cmp(&b.ratio())
                .then_with(|| a.col.cmp(&b.col))
        });
        let chosen = if is_bland {
            self.candidates.first().map(|&cand| (0, cand))
        } else {
            self.select_long_step(excess, primal_tol)
        };
        let Some((passed, entering)) = chosen else {
            return Ok(None);
        };
        self.candidates.truncate(passed);
        self.filter_valid_flips(entering.ratio());
        Ok(Some(entering))
    }

    fn select_long_step(&mut self, excess: f64, primal_tol: f64) -> Option<(usize, Candidate)> {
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
        let mut chosen: Option<(usize, Candidate)> = None;
        while let Some(rest) = self.candidates.get(passed..)
            && let Some(head) = rest.first()
        {
            let bound = head.relaxed_floor;
            let mut best = *head;
            let mut size = 0;
            for cand in rest.iter().take_while(|cand| cand.ratio() <= bound) {
                size += 1;
                if cand.oriented.abs().total_cmp(&best.oriented.abs()).is_gt() {
                    best = *cand;
                }
                slope = cand.width.map_or(f64::NEG_INFINITY, |width| {
                    slope - width * cand.oriented.abs()
                });
            }
            let improves = chosen.is_none_or(|(_, prev)| {
                best.oriented.abs().total_cmp(&stable).is_ge()
                    || best.oriented.abs().total_cmp(&prev.oriented.abs()).is_gt()
            });
            if improves {
                chosen = Some((passed, best));
            }
            if slope.total_cmp(&primal_tol).is_le() {
                return chosen;
            }
            passed += size.max(1);
        }
        None
    }

    fn filter_valid_flips(&mut self, dual_step: f64) {
        self.candidates.retain(|cand| {
            cand.width.is_some()
                && cand
                    .rc_mag
                    .total_cmp(&(dual_step * cand.oriented.abs() + cand.dual_tol))
                    .is_le()
        });
    }
}
