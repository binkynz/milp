//! Row multipliers that prove infeasibility or bound an objective.

use std::collections::BTreeMap;

use milp_exact::Rational;

use super::{Error, supporting_side};
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{BoundSide, Endpoint, ObjSense};
use crate::problem::Problem;

/// Row multipliers that prove a problem infeasible.
///
/// For multipliers `y` the identity `0 = y'(Ax) - (y'A)x` bounds zero from below: a row counts with
/// its lower side when its multiplier is positive and with its upper side otherwise, and a column
/// with the bound that suits the sign of `-(y'A)`. The problem is infeasible if the bound is
/// positive.
///
/// Rows are indexed as in the model that the certificate is checked against.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Farkas {
    multipliers: Vec<(OrigRow, Rational)>,
}

impl Farkas {
    /// Wraps nonzero multipliers in ascending row order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnorderedRow`] or [`Error::ZeroMultiplier`] when they are not canonical.
    pub fn new(multipliers: Vec<(OrigRow, Rational)>) -> Result<Farkas, Error> {
        check_multipliers(&multipliers)?;
        Ok(Farkas { multipliers })
    }

    /// Returns the multipliers in ascending row order.
    #[must_use]
    pub fn multipliers(&self) -> &[(OrigRow, Rational)] {
        &self.multipliers
    }

    /// Verifies the proof and returns the positive lower bound on zero that it derives.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoContradiction`] when the bound is not positive, and another error when
    /// `problem` lacks a row, side, or bound that the certificate needs.
    pub fn verify(&self, problem: &Problem) -> Result<Rational, Error> {
        let bound = implied_bound(problem, &self.multipliers, &[], BoundSide::Lower)?;
        if !bound.is_positive() {
            return Err(Error::NoContradiction { bound });
        }
        Ok(bound)
    }
}

/// Row multipliers that bound an objective: from below if it is minimized, from above if maximized.
///
/// For costs `c` and multipliers `y` the objective equals `y'(Ax) + (c - y'A)x` plus its offset.
/// Rows and columns are bounded as in [`Farkas`], on the side given by the sense.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DualBound {
    objective_index: usize,
    bound: Rational,
    multipliers: Vec<(OrigRow, Rational)>,
}

impl DualBound {
    /// Claims `bound`, offset included, for the objective at position `objective_index`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnorderedRow`] or [`Error::ZeroMultiplier`] unless the multipliers are
    /// nonzero and in ascending row order.
    pub fn new(
        objective_index: usize,
        bound: Rational,
        multipliers: Vec<(OrigRow, Rational)>,
    ) -> Result<DualBound, Error> {
        check_multipliers(&multipliers)?;
        Ok(DualBound {
            objective_index,
            bound,
            multipliers,
        })
    }

    /// Returns the position of the bounded objective.
    #[must_use]
    pub const fn objective_index(&self) -> usize {
        self.objective_index
    }

    /// Returns the claimed bound, offset included.
    #[must_use]
    pub const fn bound(&self) -> &Rational {
        &self.bound
    }

    /// Returns the multipliers in ascending row order.
    #[must_use]
    pub fn multipliers(&self) -> &[(OrigRow, Rational)] {
        &self.multipliers
    }

    /// Verifies the proof and returns the bound that it derives, which may beat the claimed one.
    ///
    /// # Errors
    ///
    /// Returns [`Error::WeakBound`] when the derived bound is worse than the claimed one, and
    /// another error when `problem` lacks an objective, row, side, or bound that is needed.
    pub fn verify(&self, problem: &Problem) -> Result<Rational, Error> {
        let index = self.objective_index;
        let objective = problem
            .objectives()
            .get(index)
            .ok_or(Error::UnknownObjective { index })?;
        let side = dual_side(objective.sense);
        let linear = implied_bound(problem, &self.multipliers, &objective.terms, side)?;
        self.accept(linear + &objective.offset, side)
    }

    /// Compares a derived bound on `side` with the claimed one.
    pub(crate) fn accept(&self, implied: Rational, side: BoundSide) -> Result<Rational, Error> {
        let is_weaker = match side {
            BoundSide::Lower => implied < self.bound,
            BoundSide::Upper => implied > self.bound,
        };
        if is_weaker {
            return Err(Error::WeakBound {
                implied,
                claimed: self.bound.clone(),
            });
        }
        Ok(implied)
    }
}

/// Returns the side on which a dual proof bounds an objective.
pub(crate) const fn dual_side(sense: ObjSense) -> BoundSide {
    match sense {
        ObjSense::Minimize => BoundSide::Lower,
        ObjSense::Maximize => BoundSide::Upper,
    }
}

fn check_multipliers(multipliers: &[(OrigRow, Rational)]) -> Result<(), Error> {
    let mut last = None;
    for (row, value) in multipliers {
        if last >= Some(*row) {
            return Err(Error::UnorderedRow { row: *row });
        }
        if value.is_zero() {
            return Err(Error::ZeroMultiplier { row: *row });
        }
        last = Some(*row);
    }
    Ok(())
}

/// Bounds the linear form `costs` on `side` over the linear relaxation of `problem`.
fn implied_bound(
    problem: &Problem,
    multipliers: &[(OrigRow, Rational)],
    costs: &[(OrigCol, i64)],
    side: BoundSide,
) -> Result<Rational, Error> {
    let mut reduced: BTreeMap<OrigCol, Rational> = costs
        .iter()
        .map(|&(col, cost)| (col, Rational::from(cost)))
        .collect();
    let mut total = Rational::ZERO;
    for (row, weight) in multipliers {
        let row = *row;
        let constraint = problem.rows().get(row).ok_or(Error::UnknownRow { row })?;
        let side = supporting_side(side, weight);
        let (lower, upper) = constraint.kind.sides();
        let limit = match side {
            BoundSide::Lower => lower,
            BoundSide::Upper => upper,
        };
        let Endpoint::Finite(limit) = limit else {
            return Err(Error::MissingSide { row, side });
        };
        total += weight * Rational::from(limit);
        for &(col, coefficient) in &constraint.terms {
            *reduced.entry(col).or_default() -= weight * Rational::from(coefficient);
        }
    }
    for (col, weight) in reduced {
        if weight.is_zero() {
            continue;
        }
        let column = problem.cols().get(col).ok_or(Error::UnknownCol { col })?;
        let side = supporting_side(side, &weight);
        let Endpoint::Finite(bound) = column.bounds.side(side) else {
            return Err(Error::MissingBound { col, side });
        };
        total += weight * Rational::from(*bound);
    }
    Ok(total)
}
