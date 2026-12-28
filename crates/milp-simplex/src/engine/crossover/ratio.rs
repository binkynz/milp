//! Optimal-face primal ratio test along the loaded basis image for crossover push.

use milp_core::domain::BoundSide;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min};

use super::CrossoverEngine;
use crate::engine::state::Status;
use crate::error::{Error, Stage};
use crate::slot::{Col, Position};

/// Basic variable stopping a primal push move on the optimal face.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocker {
    pub(super) position: Position,
    pub(super) step: f64,
    pub(super) status: Status,
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    position: Position,
    col: Col,
    side: BoundSide,
    ratio: f64,
    speed: f64,
}

impl CrossoverEngine<'_> {
    pub(super) fn pinned_bound(&self, col: Col) -> Result<Option<(f64, BoundSide)>, Error> {
        let cost = self.reduced_cost(col)?;
        if cost
            .abs()
            .total_cmp(&self.numerics.dual_tol().get())
            .is_le()
        {
            return Ok(None);
        }
        let (lower, upper) = self.bounds(col)?;
        let (bound, side) = if cost.total_cmp(&0.0).is_gt() {
            (lower, BoundSide::Lower)
        } else {
            (upper, BoundSide::Upper)
        };
        let value = self.value(col)?;
        Ok(bound
            .filter(|&bound| Self::is_near(value, bound, cost.abs()))
            .map(|bound| (bound, side)))
    }

    pub(super) fn find_face_blocker(&self, sign: f64) -> Result<Option<Blocker>, Error> {
        let tol = self.numerics.primal_tol().get();
        let mut peak = Peak::ZERO;
        for &position in self.ws.tableau.alpha.touched() {
            if let Some(value) = self.ws.tableau.alpha.get(position) {
                peak.raise_abs(value);
            }
        }
        let pivot_tol = self.numerics.pivot_floor(peak.get());
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut reach = f64::INFINITY;
        for &position in self.ws.tableau.alpha.touched() {
            let rate = -sign * self.image_at(position)?;
            let speed = rate.abs();
            if speed.total_cmp(&pivot_tol).is_le() {
                continue;
            }
            let col = self.basic_col(position)?;
            let value = self.value(col)?;
            let (lower, upper) = self.bounds(col)?;
            let below = lower.filter(|bound| value.total_cmp(&(bound - tol)).is_lt());
            let above = upper.filter(|bound| value.total_cmp(&(bound + tol)).is_gt());
            let pinned = self.pinned_bound(col)?;
            let target = if pinned.is_some() {
                pinned
            } else if rate.total_cmp(&0.0).is_gt() {
                match (below, above) {
                    (Some(bound), _) => Some((bound, BoundSide::Lower)),
                    (None, Some(_)) => None,
                    (None, None) => upper.map(|bound| (bound, BoundSide::Upper)),
                }
            } else {
                match (above, below) {
                    (Some(bound), _) => Some((bound, BoundSide::Upper)),
                    (None, Some(_)) => None,
                    (None, None) => lower.map(|bound| (bound, BoundSide::Lower)),
                }
            };
            let Some((bound, side)) = target else {
                continue;
            };
            let signed = (bound - value) / rate;
            if !signed.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::CrossoverRatio,
                });
            }
            let ratio = f64_max(signed, 0.0);
            reach = f64_min(reach, f64_max(signed + tol / speed, 0.0));
            candidates.push(Candidate {
                position,
                col,
                side,
                ratio,
                speed,
            });
        }
        let chosen = candidates
            .into_iter()
            .filter(|candidate| candidate.ratio.total_cmp(&reach).is_le())
            .min_by(|a, b| b.speed.total_cmp(&a.speed).then_with(|| a.col.cmp(&b.col)));
        let Some(chosen) = chosen else {
            return Ok(None);
        };
        Ok(Some(Blocker {
            position: chosen.position,
            step: chosen.ratio,
            status: self.bound_status(chosen.col, chosen.side)?,
        }))
    }
}
