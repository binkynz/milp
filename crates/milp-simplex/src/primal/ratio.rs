//! Harris two-pass primal ratio test over piecewise-linear breakpoints.

use milp_core::domain::BoundSide;

use super::{EnteringCol, Phase, PrimalEngine};
use crate::error::Error;
use crate::slot::{Col, Position};

/// Fraction of the primal tolerance by which pass 1 relaxes each bound.
const HARRIS_FRACTION: f64 = 0.5;

/// Pivot magnitude below which Phase I considers earlier breakpoints instead.
const STABLE_PIVOT: f64 = 1e-5;

/// Relative width within which Bland's rule treats two ratios as tied.
const TIE_TOL: f64 = 1e-12;

/// Point along the step where a basic column reaches one of its bounds.
#[derive(Clone, Copy, Debug)]
pub(super) struct Breakpoint {
    pos: Position,
    col: Col,
    side: BoundSide,
    /// Step at which the bound is reached, clamped at zero.
    exact: f64,
    /// Step at which the relaxed bound is reached, clamped at zero.
    relaxed: f64,
    /// Magnitude of the pivot element.
    rate: f64,
    /// The column already lies past this bound, within tolerance.
    is_past: bool,
}

/// Basic column leaving the basis and the step taking it there.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocking {
    pub(super) pos: Position,
    pub(super) col: Col,
    pub(super) side: BoundSide,
    pub(super) step: f64,
    /// The column leaves from slightly past its bound, which must move to meet it.
    pub(super) is_past: bool,
}

/// Move selected for an entering column.
#[derive(Clone, Copy, Debug)]
pub(super) enum StepChoice {
    /// The entering column reaches its own opposite bound first.
    Flip { travel: f64 },
    /// A basic column blocks and leaves the basis.
    Pivot(Blocking),
    /// Nothing limits the step.
    Unbounded,
}

impl PrimalEngine<'_, '_> {
    /// Chooses the step for `entering` along the transformed column in `alpha_col`.
    ///
    /// Pass 1 finds the largest step keeping every basic column within its relaxed
    /// bounds. Pass 2 takes the largest pivot among the breakpoints reached by then. A
    /// step the entering column can finish on its own is a bound flip, so it never
    /// passes its opposite bound.
    pub(super) fn ratio_test(&mut self, entering: EnteringCol) -> Result<StepChoice, Error> {
        let travel = self.travel(entering)?;
        self.collect_breakpoints(entering.sign)?;
        let choice = if self.loop_state.is_bland {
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

    /// Returns the distance from `entering` to its own bound in the step direction.
    fn travel(&self, entering: EnteringCol) -> Result<f64, Error> {
        let x = *self
            .core
            .state()
            .primal()
            .get(entering.col)
            .ok_or(Error::DimensionMismatch)?;
        let side = entering.target_side();
        let gap = (self.bounds.endpoint(entering.col, side)? - x) * entering.sign;
        if gap.is_nan() {
            return Err(Error::NumericalFailure {
                stage: "primal_travel",
            });
        }
        Ok(milp_core::util::f64_max(gap, 0.0))
    }

    /// Lists every bound a basic column meets while the entering column moves by `sign`.
    ///
    /// In Phase I an infeasible column moving inward meets its violated bound and then
    /// the opposite one; moving outward it meets none.
    fn collect_breakpoints(&mut self, sign: f64) -> Result<(), Error> {
        self.breakpoints.clear();
        let slack = self.core.policy().primal_tol().get() * HARRIS_FRACTION;
        let pivot_tol = self.core.policy().pivot_tol().get();
        let state = self.core.state();
        for &pos in self.alpha_col.touched() {
            let alpha = self.alpha_col.get(pos).ok_or(Error::DimensionMismatch)?;
            let rate = alpha.abs();
            if rate.total_cmp(&pivot_tol).is_le() {
                continue;
            }
            let col = state
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            let x = *state.primal().get(col).ok_or(Error::DimensionMismatch)?;
            let cost = *self.phase_costs.get(pos).ok_or(Error::DimensionMismatch)?;
            let rises = (sign * alpha).total_cmp(&0.0).is_lt();
            let (heading, near) = if rises {
                (1.0, BoundSide::Lower)
            } else {
                (-1.0, BoundSide::Upper)
            };
            let sides = if cost == 0.0 {
                [None, Some(near.other())]
            } else if cost * heading < 0.0 {
                [Some(near), Some(near.other())]
            } else {
                [None, None]
            };
            for side in sides.into_iter().flatten() {
                let gap = (self.bounds.endpoint(col, side)? - x) * heading;
                if gap.is_nan() {
                    return Err(Error::NumericalFailure {
                        stage: "primal_ratio",
                    });
                }
                if gap.is_infinite() {
                    continue;
                }
                self.breakpoints.push(Breakpoint {
                    pos,
                    col,
                    side,
                    exact: milp_core::util::f64_max(gap / rate, 0.0),
                    relaxed: milp_core::util::f64_max((gap + slack) / rate, 0.0),
                    rate,
                    is_past: gap.total_cmp(&-0.0).is_lt(),
                });
            }
        }
        Ok(())
    }

    /// Returns the Harris breakpoint and the pass-1 step limit.
    ///
    /// `slope` is the objective decrease per unit step before any breakpoint.
    fn harris_breakpoint(&mut self, slope: f64) -> Option<(Breakpoint, f64)> {
        let anchor = match self.phase {
            Phase::Phase2 => self
                .breakpoints
                .iter()
                .min_by(|a, b| a.relaxed.total_cmp(&b.relaxed))
                .copied()?,
            Phase::Phase1 => self.slope_change_breakpoint(slope)?,
        };
        let limit = anchor.relaxed;
        let best = self.largest_pivot(anchor.exact, limit)?;
        if self.phase == Phase::Phase1 && best.rate.total_cmp(&STABLE_PIVOT).is_lt() {
            return self.largest_pivot(0.0, limit).map(|early| (early, limit));
        }
        Some((best, limit))
    }

    /// Returns the breakpoint past which the Phase I objective stops decreasing.
    fn slope_change_breakpoint(&mut self, slope: f64) -> Option<Breakpoint> {
        self.breakpoints.sort_unstable_by(|a, b| {
            a.relaxed
                .total_cmp(&b.relaxed)
                .then_with(|| a.col.cmp(&b.col))
                .then_with(|| a.side.cmp(&b.side))
        });
        let mut remaining = slope;
        for point in &self.breakpoints {
            remaining -= point.rate;
            if remaining.total_cmp(&0.0).is_le() {
                return Some(*point);
            }
        }
        self.breakpoints.last().copied()
    }

    /// Returns the largest pivot whose bound is met between steps `from` and `limit`,
    /// allowing for the relaxation at the near end.
    fn largest_pivot(&self, from: f64, limit: f64) -> Option<Breakpoint> {
        self.breakpoints
            .iter()
            .filter(|point| {
                point.exact.total_cmp(&limit).is_le() && point.relaxed.total_cmp(&from).is_ge()
            })
            .max_by(|a, b| {
                a.rate
                    .total_cmp(&b.rate)
                    .then_with(|| b.col.cmp(&a.col))
                    .then_with(|| a.exact.total_cmp(&b.exact))
            })
            .copied()
    }

    /// Returns the first breakpoint, breaking ties by lowest basic column.
    fn bland_breakpoint(&self) -> Option<(Breakpoint, f64)> {
        let first = self
            .breakpoints
            .iter()
            .map(|point| point.exact)
            .min_by(f64::total_cmp)?;
        let limit = first + TIE_TOL * milp_core::util::f64_max(first, 1.0);
        self.breakpoints
            .iter()
            .filter(|point| point.exact.total_cmp(&limit).is_le())
            .min_by_key(|point| (point.col, point.side))
            .map(|point| (*point, point.exact))
    }
}

impl EnteringCol {
    /// Returns the bound the column moves toward.
    pub(super) fn target_side(self) -> BoundSide {
        if self.sign.total_cmp(&0.0).is_gt() {
            BoundSide::Upper
        } else {
            BoundSide::Lower
        }
    }
}
