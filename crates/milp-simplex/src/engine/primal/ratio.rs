//! Harris two-pass primal ratio test over piecewise-linear breakpoints.

use milp_core::domain::BoundSide;
use milp_core::util::f64_max;

use super::{EnteringCol, Phase, PrimalEngine};
use crate::engine::kernel::{HarrisCandidate, select_harris};
use crate::engine::state::SimplexWorkspace;
use crate::error::{Error, Stage};
use crate::slot::{Col, Position};

const HARRIS_FRACTION: f64 = 0.5;
const STABLE_PIVOT: f64 = 1e-5;
const TIE_TOL: f64 = 1e-12;

#[derive(Clone, Copy, Debug)]
pub(super) struct Breakpoint {
    pos: Position,
    col: Col,
    side: BoundSide,
    exact: f64,
    relaxed: f64,
    rate: f64,
    is_past: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Blocking {
    pub(super) pos: Position,
    pub(super) col: Col,
    pub(super) side: BoundSide,
    pub(super) step: f64,
    pub(super) is_past: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum StepChoice {
    Flip { travel: f64 },
    Pivot(Blocking),
    Unbounded,
}

impl PrimalEngine<'_, '_> {
    pub(super) fn ratio_test(
        &mut self,
        entering: EnteringCol,
        ws: &SimplexWorkspace,
    ) -> Result<StepChoice, Error> {
        let travel = self.travel(entering)?;
        self.collect_breakpoints(entering.sign, ws)?;
        let choice = if self.progress.is_bland() {
            self.bland_breakpoint()
        } else {
            self.harris_breakpoint(entering.rc.abs())
        };
        let Some((chosen, max_ratio)) = choice else {
            return Ok(if travel.is_finite() {
                StepChoice::Flip { travel }
            } else {
                StepChoice::Unbounded
            });
        };
        if travel.is_finite() && travel.total_cmp(&max_ratio).is_le() {
            return Ok(StepChoice::Flip { travel });
        }
        Ok(StepChoice::Pivot(Blocking {
            pos: chosen.pos,
            col: chosen.col,
            side: chosen.side,
            step: chosen.exact,
            is_past: chosen.is_past,
        }))
    }

    fn travel(&self, entering: EnteringCol) -> Result<f64, Error> {
        let x = self
            .state
            .iterate
            .primal
            .get(entering.col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        let side = entering.target_side();
        let gap =
            (self
                .scratch
                .overlay
                .endpoint(self.env.view, self.env.scaling, entering.col, side)?
                - x)
                * entering.sign;
        if gap.is_nan() {
            return Err(Error::NumericalFailure {
                stage: Stage::PrimalTravel,
            });
        }
        Ok(f64_max(gap, 0.0))
    }

    fn collect_breakpoints(&mut self, sign: f64, ws: &SimplexWorkspace) -> Result<(), Error> {
        self.scratch.breakpoints.clear();
        let slack = self.env.numerics.primal_tol().get() * HARRIS_FRACTION;
        let pivot_tol = self.env.numerics.pivot_tol().get();
        for &pos in ws.tableau.alpha.touched() {
            let alpha = ws.tableau.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let rate = alpha.abs();
            if rate.total_cmp(&pivot_tol).is_le() {
                continue;
            }
            let col = self
                .state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = self
                .state
                .iterate
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let cost = self
                .objective
                .phase_costs
                .get(pos)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let rises = (sign * alpha).total_cmp(&0.0).is_lt();
            let (heading, near) = if rises {
                (1.0, BoundSide::Lower)
            } else {
                (-1.0, BoundSide::Upper)
            };
            let sides = if cost == 0.0 {
                [None, Some(near.other())]
            } else if (cost * heading).total_cmp(&0.0).is_lt() {
                [Some(near), Some(near.other())]
            } else {
                [None, None]
            };
            for side in sides.into_iter().flatten() {
                let bound =
                    self.scratch
                        .overlay
                        .endpoint(self.env.view, self.env.scaling, col, side)?;
                let gap = (bound - x) * heading;
                if gap.is_nan() {
                    return Err(Error::NumericalFailure {
                        stage: Stage::PrimalRatio,
                    });
                }
                if gap.is_infinite() {
                    continue;
                }
                self.scratch.breakpoints.push(Breakpoint {
                    pos,
                    col,
                    side,
                    exact: f64_max(gap / rate, 0.0),
                    relaxed: f64_max((gap + slack) / rate, 0.0),
                    rate,
                    is_past: gap.total_cmp(&-0.0).is_lt(),
                });
            }
        }
        Ok(())
    }

    fn harris_breakpoint(&mut self, slope: f64) -> Option<(Breakpoint, f64)> {
        let anchor = match self.objective.phase {
            Phase::Phase2 => self
                .scratch
                .breakpoints
                .iter()
                .min_by(|a, b| a.relaxed.total_cmp(&b.relaxed))
                .copied()?,
            Phase::Phase1 { .. } => self.slope_change_breakpoint(slope)?,
        };
        let limit = anchor.relaxed;
        let mapped: Vec<HarrisCandidate<Breakpoint>> = self
            .scratch
            .breakpoints
            .iter()
            .copied()
            .map(|bp| HarrisCandidate {
                payload: bp,
                exact_ratio: bp.exact,
                relaxed_ratio: bp.relaxed,
                pivot_mag: bp.rate,
                tie_key: bp.col,
            })
            .collect();
        let best = select_harris(&mapped, anchor.exact, limit)?;
        if self.objective.is_phase1() && best.rate.total_cmp(&STABLE_PIVOT).is_lt() {
            return select_harris(&mapped, 0.0, limit).map(|early| (early, limit));
        }
        Some((best, limit))
    }

    fn slope_change_breakpoint(&mut self, slope: f64) -> Option<Breakpoint> {
        self.scratch.breakpoints.sort_unstable_by(|a, b| {
            a.relaxed
                .total_cmp(&b.relaxed)
                .then_with(|| a.col.cmp(&b.col))
                .then_with(|| a.side.cmp(&b.side))
        });
        let mut remaining = slope;
        for point in &self.scratch.breakpoints {
            remaining -= point.rate;
            if remaining.total_cmp(&0.0).is_le() {
                return Some(*point);
            }
        }
        self.scratch.breakpoints.last().copied()
    }

    fn bland_breakpoint(&self) -> Option<(Breakpoint, f64)> {
        let first = self
            .scratch
            .breakpoints
            .iter()
            .map(|point| point.exact)
            .min_by(f64::total_cmp)?;
        let limit = first + TIE_TOL * f64_max(first, 1.0);
        self.scratch
            .breakpoints
            .iter()
            .filter(|point| point.exact.total_cmp(&limit).is_le())
            .min_by_key(|point| (point.col, point.side))
            .map(|point| (*point, point.exact))
    }
}

impl EnteringCol {
    pub(super) fn target_side(self) -> BoundSide {
        if self.sign.total_cmp(&0.0).is_gt() {
            BoundSide::Upper
        } else {
            BoundSide::Lower
        }
    }
}
