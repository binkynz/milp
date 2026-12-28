//! Harris two-pass ratio test with bound flipping, and Bland's fallback rule.

use crate::error::Error;
use crate::slot::Col;

/// Pivots below this fraction of the largest candidate are avoided when possible.
const STABLE_PIVOT_FRACTION: f64 = 1e-6;

/// Rule selecting the leaving row and entering column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RatioRule {
    /// Weighted pricing with the Harris two-pass bound-flipping ratio test.
    HarrisFlip,
    /// Lowest-index selection without bound flips, which cannot cycle.
    Bland,
}

/// Nonbasic column whose reduced cost moves toward zero along the dual step.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) col: Col,
    /// Reduced cost magnitude left before the sign flips (`>= 0`).
    pub(super) rc_mag: f64,
    /// Pivot row entry times the sign of the dual step.
    pub(super) oriented: f64,
    /// Local dual tolerance of the column.
    pub(super) dual_tol: f64,
    /// Finite distance to the opposite bound, if any.
    pub(super) width: Option<f64>,
    /// Smallest relaxed ratio among this and all later candidates in ratio order.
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
    /// Infeasibility that columns with negligible pivots could still absorb.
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

    /// Accounts for infeasibility a column could absorb though its pivot is too small to
    /// enter (infinite for a column without an opposite bound).
    pub(super) fn absorb(&mut self, amount: f64) {
        self.slack += amount;
    }

    /// Returns the columns to flip after [`RatioTest::select`].
    pub(super) fn flips(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Returns the infeasibility left once every candidate sits at its opposite bound.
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

    /// Chooses the entering column for a row violated by `excess`, leaving in
    /// [`RatioTest::flips`] exactly the columns the dual step passes.
    ///
    /// Returns `None` when flipping every candidate still leaves more than `primal_tol`.
    pub(super) fn select(
        &mut self,
        rule: RatioRule,
        excess: f64,
        primal_tol: f64,
    ) -> Result<Option<Candidate>, Error> {
        if self.candidates.iter().any(|cand| {
            // An infinite entry would pass as a finite ratio of zero.
            !cand.oriented.is_finite()
                || cand.oriented == 0.0
                || !cand.ratio().is_finite()
                || !cand.relaxed_floor.is_finite()
        }) {
            return Err(Error::NumericalFailure {
                stage: "dual_ratio_test",
            });
        }
        self.candidates.sort_unstable_by(|a, b| {
            a.ratio()
                .total_cmp(&b.ratio())
                .then_with(|| a.col.cmp(&b.col))
        });
        let chosen = match rule {
            RatioRule::Bland => self.candidates.first().map(|&cand| (0, cand)),
            RatioRule::HarrisFlip => self.select_long_step(excess, primal_tol),
        };
        let Some((passed, entering)) = chosen else {
            return Ok(None);
        };
        self.candidates.truncate(passed);
        self.filter_valid_flips(entering.ratio());
        Ok(Some(entering))
    }

    /// Walks Harris groups while the dual objective still improves. Returns the entering
    /// candidate and how many candidates precede its group.
    fn select_long_step(&mut self, excess: f64, primal_tol: f64) -> Option<(usize, Candidate)> {
        let mut floor = f64::INFINITY;
        let mut largest = milp_core::units::Peak::ZERO;
        for cand in self.candidates.iter_mut().rev() {
            floor = milp_core::util::f64_min(floor, cand.relaxed_floor);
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
                if cand.oriented.abs() > best.oriented.abs() {
                    best = *cand;
                }
                slope = cand.width.map_or(f64::NEG_INFINITY, |width| {
                    slope - width * cand.oriented.abs()
                });
            }
            let improves = chosen.is_none_or(|(_, prev)| {
                best.oriented.abs() >= stable || best.oriented.abs() > prev.oriented.abs()
            });
            if improves {
                chosen = Some((passed, best));
            }
            if slope <= primal_tol {
                return chosen;
            }
            // `head` always satisfies its own bound; `max` guards the loop against NaN.
            passed += size.max(1);
        }
        None
    }

    /// Keeps only the columns whose reduced cost really reaches zero within `dual_step`,
    /// so no flipped column ends up dual infeasible beyond its tolerance.
    pub(super) fn filter_valid_flips(&mut self, dual_step: f64) {
        self.candidates.retain(|cand| {
            cand.width.is_some() && cand.rc_mag <= dual_step * cand.oriented.abs() + cand.dual_tol
        });
    }
}
