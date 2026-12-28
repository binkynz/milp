//! Primal ratio tests along the loaded basis image.

use milp_core::domain::BoundSide;

use super::CrossoverEngine;
use crate::error::Error;
use crate::slot::{Col, Position};
use crate::state::Status;
use crate::vector::Table;

/// Smallest usable pivot relative to the largest entry of its row or column.
const RELATIVE_PIVOT_TOL: f64 = 1e-7;

/// Tie-breaking rule used by ratio tests and pricing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Rule {
    /// Like [`Rule::Stable`], but basic variables held at a bound by their reduced cost
    /// block both ways, which keeps the move on the optimal face.
    Face,
    /// Prefers large pivots among steps within the feasibility tolerance.
    Stable,
    /// Prefers the lowest column index, which cannot cycle.
    LowestIndex,
}

/// Basic variable that stops a primal move.
#[derive(Clone, Copy, Debug)]
pub(super) struct Blocker {
    /// Basis position of the blocking variable.
    pub(super) position: Position,
    /// Nonnegative move length at which it reaches its bound; zero if it is already past it
    /// or is held there while the move leads away.
    pub(super) step: f64,
    /// Status of the variable once it rests on that bound.
    pub(super) status: Status,
}

/// One basic variable approaching a bound.
#[derive(Clone, Copy, Debug)]
struct Candidate {
    position: Position,
    col: Col,
    side: BoundSide,
    /// Move length to the bound, clamped at zero.
    ratio: f64,
    speed: f64,
}

impl CrossoverEngine<'_> {
    /// Returns the magnitude below which an entry of a vector with largest entry `largest`
    /// is treated as roundoff rather than as a pivot.
    pub(super) fn pivot_floor(&self, largest: f64) -> f64 {
        milp_core::util::f64_max(
            RELATIVE_PIVOT_TOL * largest,
            self.core.policy().pivot_tol().get(),
        )
    }

    /// Returns the bound at which the reduced cost of `col` holds it, if it is close to one.
    pub(super) fn pinned_bound(&self, col: Col) -> Result<Option<(f64, BoundSide)>, Error> {
        let cost = self.reduced.at(col)?;
        if cost
            .abs()
            .total_cmp(&self.core.policy().dual_tol().get())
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

    /// Finds the basic variable blocking a move of the loaded column in direction `sign`.
    ///
    /// A basic variable outside its bounds blocks only at the bound it violates, and only
    /// when it moves toward it. Steps never point backward: a blocker slightly past its
    /// bound, or pinned to a bound the move leads away from, blocks at zero.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NumericalFailure`] when a ratio is not finite.
    pub(super) fn find_blocker(&self, sign: f64, rule: Rule) -> Result<Option<Blocker>, Error> {
        let tol = self.core.policy().primal_tol().get();
        let mut peak = milp_core::units::Peak::ZERO;
        for &position in self.image.touched() {
            if let Some(value) = self.image.get(position) {
                peak.raise_abs(value);
            }
        }
        let largest = peak.get();
        let pivot_tol = self.pivot_floor(largest);
        let mut candidates: Vec<Candidate> = Vec::new();
        let mut reach = f64::INFINITY;
        for &position in self.image.touched() {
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
            let pinned = match rule {
                Rule::Face => self.pinned_bound(col)?,
                Rule::Stable | Rule::LowestIndex => None,
            };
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
                    stage: "crossover_ratio",
                });
            }
            let ratio = milp_core::util::f64_max(signed, 0.0);
            let relaxed = match rule {
                Rule::Face | Rule::Stable => milp_core::util::f64_max(signed + tol / speed, 0.0),
                Rule::LowestIndex => ratio,
            };
            reach = milp_core::util::f64_min(reach, relaxed);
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
            .min_by(|a, b| match rule {
                Rule::Face | Rule::Stable => {
                    b.speed.total_cmp(&a.speed).then_with(|| a.col.cmp(&b.col))
                }
                Rule::LowestIndex => a.col.cmp(&b.col),
            });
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
