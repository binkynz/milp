//! Directions along which an objective improves without end.

use milp_exact::Rational;

use super::Error;
use crate::coord::OrigCol;
use crate::domain::{BoundSide, ObjSense};
use crate::problem::Problem;

/// Direction that keeps every bound and row satisfied for steps of any length.
///
/// A verified ray proves that the problem is unbounded once it has any feasible point: all data is
/// rational, so some multiple of the ray is integral and can be added to that point repeatedly.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Ray {
    entries: Vec<(OrigCol, Rational)>,
}

impl Ray {
    /// Wraps nonzero entries in ascending column order.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnorderedCol`] or [`Error::ZeroStep`] when they are not canonical.
    pub fn new(entries: Vec<(OrigCol, Rational)>) -> Result<Ray, Error> {
        let mut last = None;
        for (col, step) in &entries {
            if last >= Some(*col) {
                return Err(Error::UnorderedCol { col: *col });
            }
            if step.is_zero() {
                return Err(Error::ZeroStep { col: *col });
            }
            last = Some(*col);
        }
        Ok(Ray { entries })
    }

    /// Returns the nonzero entries in ascending column order.
    #[must_use]
    pub fn entries(&self) -> &[(OrigCol, Rational)] {
        &self.entries
    }

    /// Returns the change of the objective at position `index` per unit step, in its own sense.
    ///
    /// In a hierarchy, a ray that improves one level must also not worsen the levels held before
    /// it, which callers check with this method.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnknownObjective`] when there is no such objective.
    pub fn slope(&self, problem: &Problem, index: usize) -> Result<Rational, Error> {
        let objective = problem
            .objectives()
            .get(index)
            .ok_or(Error::UnknownObjective { index })?;
        Ok(self.dot(&objective.terms))
    }

    /// Verifies that the ray stays feasible and improves the objective at position `index`, and
    /// returns the change of the objective per unit step.
    ///
    /// # Errors
    ///
    /// Returns an error that names the bound or row in the way, or [`Error::RayNotImproving`].
    pub fn verify(&self, problem: &Problem, index: usize) -> Result<Rational, Error> {
        for (col, step) in &self.entries {
            let col = *col;
            let column = problem.cols().get(col).ok_or(Error::UnknownCol { col })?;
            let side = Self::heading(step);
            if column.bounds.side(side).is_finite() {
                return Err(Error::RayCrossesBound { col, side });
            }
        }
        for (row, constraint) in problem.rows().iter() {
            let (lower, upper) = constraint.kind.sides();
            let rate = self.dot(&constraint.terms);
            let side = Self::heading(&rate);
            let limit = match side {
                BoundSide::Lower => lower,
                BoundSide::Upper => upper,
            };
            if limit.is_finite() && !rate.is_zero() {
                return Err(Error::RayCrossesRow { row, side });
            }
        }
        let objective = problem
            .objectives()
            .get(index)
            .ok_or(Error::UnknownObjective { index })?;
        Self::accept_slope(self.dot(&objective.terms), objective.sense)
    }

    fn dot(&self, terms: &[(OrigCol, i64)]) -> Rational {
        let mut sum = Rational::ZERO;
        for (col, coefficient) in terms {
            if let Ok(position) = self.entries.binary_search_by_key(col, |(col, _)| *col)
                && let Some((_, step)) = self.entries.get(position)
            {
                sum += Rational::from(*coefficient) * step;
            }
        }
        sum
    }

    /// Returns the side that a quantity with this nonzero rate of change approaches.
    fn heading(rate: &Rational) -> BoundSide {
        BoundSide::Upper.supporting(rate.is_negative())
    }

    /// Accepts a slope that improves an objective of the given sense.
    fn accept_slope(slope: Rational, sense: ObjSense) -> Result<Rational, Error> {
        let is_improving = match sense {
            ObjSense::Minimize => slope.is_negative(),
            ObjSense::Maximize => slope.is_positive(),
        };
        if !is_improving {
            return Err(Error::RayNotImproving { slope });
        }
        Ok(slope)
    }
}

impl crate::scale::ScaleFactors {
    /// Converts a scaled recession [`Ray`] to the original variable space (`d_j = s_j * d'_j`).
    ///
    /// # Errors
    ///
    /// Returns [`crate::scale::Error::UnknownCol`] when any ray entry names an unknown column.
    pub fn unscale_ray(&self, ray: &Ray) -> Result<Ray, crate::scale::Error> {
        let entries = ray
            .entries()
            .iter()
            .map(|(col, step)| Ok((*col, self.col_scale(*col)? * step)))
            .collect::<Result<Vec<_>, crate::scale::Error>>()?;
        Ray::new(entries).map_err(|_| {
            crate::invariant::Error::new(
                crate::invariant::Origin::Core,
                "unscaled ray broke canonical form",
            )
            .into()
        })
    }
}
