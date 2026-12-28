//! Second, independent verification of points and certificates.
//!
//! The solver proves its answers on the scaled integer problem. This module repeats every check in
//! different arithmetic and accepts the raw rational model as well, so a mistake in scaling or in
//! the solver's own evaluation does not go unnoticed:
//!
//! - [`primal`] checks bounds, integrality, and rows at a point and evaluates every objective;
//! - [`objective`] checks a claimed objective value;
//! - [`farkas`], [`dual`], and [`ray`] check the certificates of [`proof`].
//!
//! # Method
//!
//! Every check comes down to the sign of dot products minus a side. They are summed over integers
//! after bringing coefficients and coordinates to common denominators, in fixed 384-bit words. If
//! anything leaves that range, the same dot product is evaluated over [`Rational`] instead. Either
//! way the result is exact and there is no tolerance.
//!
//! # References
//!
//! - W. Cook, T. Koch, D. E. Steffy, K. Wolter (2013), "A hybrid branch-and-bound approach for exact
//!   rational mixed-integer programming", *Mathematical Programming Computation* 5(3):305-344.

mod model;
mod scaled;
#[cfg(test)]
mod tests;

use milp_exact::Rational;

pub use self::model::Model;
use self::model::{Costs, Terms};
use self::scaled::Evaluator;
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{BoundSide, Endpoint, ObjSense};
use crate::index::IndexVec;
use crate::invariant;
use crate::proof::{self, DualBound, Farkas, Ray};

/// Requirements that [`primal`] enforces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Requirement {
    /// Bounds, rows, and integrality.
    Integral,
    /// Bounds and rows only, as in the linear relaxation.
    Relaxed,
}

/// Reasons a point or certificate is refused.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Violation {
    /// The point does not have one value per column.
    #[error("expected a point with {expected} values, got {actual}")]
    PointLength {
        /// Number of columns.
        expected: usize,
        /// Number of values given.
        actual: usize,
    },
    /// The value of a column is past a bound.
    #[error("{col} is past its {side} bound")]
    Bound {
        /// Column at fault.
        col: OrigCol,
        /// Violated bound.
        side: BoundSide,
        /// Distance from the bound, which is positive.
        excess: Rational,
    },
    /// An integral column has a fractional value.
    #[error("{col} has the fractional value {value}")]
    Fractional {
        /// Column at fault.
        col: OrigCol,
        /// Its value.
        value: Rational,
    },
    /// The activity of a row is past a side.
    #[error("the activity of {row} is past its {side} side")]
    Row {
        /// Row at fault.
        row: OrigRow,
        /// Violated side.
        side: BoundSide,
        /// Distance from the side, which is positive.
        excess: Rational,
    },
    /// The claimed objective value is wrong.
    #[error("the objective value is {actual}, not {claimed}")]
    Objective {
        /// Exact value at the point.
        actual: Rational,
        /// Value that was claimed.
        claimed: Rational,
    },
    /// A certificate does not prove its claim.
    #[error(transparent)]
    Proof(#[from] proof::Error),
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Checks `point` and returns the exact value of every objective, offsets included.
///
/// # Errors
///
/// Returns the first violation in the order columns, rows, or an error when the model refers to a
/// column that does not exist.
pub fn primal<'a>(
    model: impl Into<Model<'a>>,
    point: &IndexVec<OrigCol, Rational>,
    requirement: Requirement,
) -> Result<Vec<Rational>, Violation> {
    let model = model.into();
    check_length(model, point)?;
    for ((col, value), domain) in point.iter().zip(model.domains()) {
        for side in [BoundSide::Lower, BoundSide::Upper] {
            if let Endpoint::Finite(bound) = domain.bound(side) {
                let excess = Violation::excess(value, bound, side);
                if excess.is_positive() {
                    return Err(Violation::Bound { col, side, excess });
                }
            }
        }
        if requirement == Requirement::Integral && domain.is_integral() && !value.is_integer() {
            let value = value.clone();
            return Err(Violation::Fractional { col, value });
        }
    }

    let evaluator = Evaluator::new(point);
    for line in model.rows() {
        let activity = evaluator.dot(&line.terms).map_err(unknown_col)?;
        for (side, limit) in [
            (BoundSide::Lower, &line.lower),
            (BoundSide::Upper, &line.upper),
        ] {
            let Endpoint::Finite(limit) = limit else {
                continue;
            };
            let order = activity.compare(limit);
            let is_past = match side {
                BoundSide::Lower => order.is_lt(),
                BoundSide::Upper => order.is_gt(),
            };
            if is_past {
                return Err(Violation::Row {
                    row: line.row,
                    side,
                    excess: Violation::excess(&activity.value(), limit, side),
                });
            }
        }
    }
    (0..model.objective_count())
        .map(|index| objective_value(model, index, &evaluator))
        .collect()
}

/// Checks that the objective at position `index` has the value `claimed` at `point`.
///
/// Feasibility is not checked; see [`primal`].
///
/// # Errors
///
/// Returns [`Violation::Objective`] with the exact value when the claim is wrong, and another error
/// when the point is too short or there is no such objective.
pub fn objective<'a>(
    model: impl Into<Model<'a>>,
    index: usize,
    point: &IndexVec<OrigCol, Rational>,
    claimed: &Rational,
) -> Result<(), Violation> {
    let model = model.into();
    check_length(model, point)?;
    let actual = objective_value(model, index, &Evaluator::new(point))?;
    if actual != *claimed {
        return Err(Violation::Objective {
            actual,
            claimed: claimed.clone(),
        });
    }
    Ok(())
}

/// Checks a proof of infeasibility and returns the positive lower bound on zero that it derives.
///
/// # Errors
///
/// Returns [`Violation::Proof`] with the reason when the certificate is refused.
pub fn farkas<'a>(
    model: impl Into<Model<'a>>,
    certificate: &Farkas,
) -> Result<Rational, Violation> {
    let costs = Vec::new();
    let bound = implied_bound(
        model.into(),
        certificate.multipliers(),
        costs,
        BoundSide::Lower,
    )?;
    if !bound.is_positive() {
        return Err(proof::Error::NoContradiction { bound }.into());
    }
    Ok(bound)
}

/// Checks the bound on an objective and returns the bound that its multipliers derive.
///
/// Together with [`primal`], a bound equal to the objective value proves a point optimal for the
/// relaxation, and optimal overall if the point is integral.
///
/// # Errors
///
/// Returns [`Violation::Proof`] with the reason when the certificate is refused.
pub fn dual<'a>(
    model: impl Into<Model<'a>>,
    certificate: &DualBound,
) -> Result<Rational, Violation> {
    let model = model.into();
    let costs = objective_line(model, certificate.objective_index())?;
    let side = match costs.sense {
        ObjSense::Minimize => BoundSide::Lower,
        ObjSense::Maximize => BoundSide::Upper,
    };
    let linear = implied_bound(model, certificate.multipliers(), costs.terms, side)?;
    let implied = linear + costs.offset;
    let shortfall = Violation::excess(&implied, certificate.bound(), side);
    if shortfall.is_positive() {
        return Err(proof::Error::WeakBound {
            implied,
            claimed: certificate.bound().clone(),
        }
        .into());
    }
    Ok(implied)
}

/// Checks that a ray stays feasible and improves the objective at position `index`, and returns the
/// change of the objective per unit step.
///
/// # Errors
///
/// Returns [`Violation::Proof`] with the reason when the ray is refused.
pub fn ray<'a>(
    model: impl Into<Model<'a>>,
    index: usize,
    certificate: &Ray,
) -> Result<Rational, Violation> {
    let model = model.into();
    let mut direction = IndexVec::new();
    direction.fill(model.col_count(), Rational::ZERO);
    for (col, step) in certificate.entries() {
        let col = *col;
        *direction
            .get_mut(col)
            .ok_or(proof::Error::UnknownCol { col })? = step.clone();
    }
    for ((col, step), domain) in direction.iter().zip(model.domains()) {
        for side in [BoundSide::Lower, BoundSide::Upper] {
            let is_blocked = Violation::excess(step, &Rational::ZERO, side).is_positive();
            if is_blocked && domain.bound(side).is_finite() {
                return Err(proof::Error::RayCrossesBound { col, side }.into());
            }
        }
    }

    let evaluator = Evaluator::new(&direction);
    for line in model.rows() {
        let rate = evaluator.dot(&line.terms).map_err(unknown_col)?;
        let order = rate.compare(&Rational::ZERO);
        let row = line.row;
        if order.is_lt() && line.lower.is_finite() {
            let side = BoundSide::Lower;
            return Err(proof::Error::RayCrossesRow { row, side }.into());
        }
        if order.is_gt() && line.upper.is_finite() {
            let side = BoundSide::Upper;
            return Err(proof::Error::RayCrossesRow { row, side }.into());
        }
    }
    let costs = objective_line(model, index)?;
    let slope = evaluator.dot(&costs.terms).map_err(unknown_col)?.value();
    let is_improving = match costs.sense {
        ObjSense::Minimize => slope.is_negative(),
        ObjSense::Maximize => slope.is_positive(),
    };
    if !is_improving {
        return Err(proof::Error::RayNotImproving { slope }.into());
    }
    Ok(slope)
}

/// Bounds the linear form `costs` on `side` over the linear relaxation of `model`.
///
/// Works by columns: the combined coefficient of a column is a dot product of the column with the
/// multipliers.
fn implied_bound(
    model: Model<'_>,
    multipliers: &[(OrigRow, Rational)],
    costs: Terms<'_, OrigCol>,
    side: BoundSide,
) -> Result<Rational, Violation> {
    let mut weights = IndexVec::new();
    weights.fill(model.row_count(), Rational::ZERO);
    for (row, weight) in multipliers {
        let row = *row;
        *weights
            .get_mut(row)
            .ok_or(proof::Error::UnknownRow { row })? = weight.clone();
    }

    let mut limits: Terms<'_, OrigRow> = Vec::with_capacity(multipliers.len());
    let mut columns = IndexVec::<OrigCol, Terms<'_, OrigRow>>::new();
    columns.fill(model.col_count(), Vec::new());
    for ((row, weight), line) in weights.iter().zip(model.rows()) {
        if weight.is_zero() {
            continue;
        }
        let side = side.supporting(weight.is_negative());
        let limit = match side {
            BoundSide::Lower => line.lower,
            BoundSide::Upper => line.upper,
        };
        let Endpoint::Finite(limit) = limit else {
            return Err(proof::Error::MissingSide { row, side }.into());
        };
        limits.push((row, limit));
        for (col, coefficient) in line.terms {
            let column = columns.get_mut(col).ok_or_else(|| unknown_col(col))?;
            column.push((row, coefficient));
        }
    }

    let mut reduced = IndexVec::new();
    reduced.fill(model.col_count(), Rational::ZERO);
    for (col, cost) in costs {
        *reduced.get_mut(col).ok_or_else(|| unknown_col(col))? += &*cost;
    }
    let evaluator = Evaluator::new(&weights);
    let mut total = evaluator.dot(&limits).map_err(unknown_row)?.value();
    for (((col, cost), (_, column)), domain) in
        reduced.iter().zip(columns.iter()).zip(model.domains())
    {
        let combined = evaluator.dot(column).map_err(unknown_row)?;
        if combined.compare(cost).is_eq() {
            continue;
        }
        let rest = cost - combined.value();
        let side = side.supporting(rest.is_negative());
        let Endpoint::Finite(bound) = domain.bound(side) else {
            return Err(proof::Error::MissingBound { col, side }.into());
        };
        total += rest * &**bound;
    }
    Ok(total)
}

impl Violation {
    /// Distance of `value` past `limit` on `side`, negative or zero if it is not past it.
    fn excess(value: &Rational, limit: &Rational, side: BoundSide) -> Rational {
        match side {
            BoundSide::Lower => limit - value,
            BoundSide::Upper => value - limit,
        }
    }
}

fn check_length(model: Model<'_>, point: &IndexVec<OrigCol, Rational>) -> Result<(), Violation> {
    let (expected, actual) = (model.col_count(), point.len());
    if expected != actual {
        return Err(Violation::PointLength { expected, actual });
    }
    Ok(())
}

fn objective_line(model: Model<'_>, index: usize) -> Result<Costs<'_>, Violation> {
    model
        .objective(index)
        .ok_or_else(|| proof::Error::UnknownObjective { index }.into())
}

fn objective_value(
    model: Model<'_>,
    index: usize,
    evaluator: &Evaluator<'_, OrigCol>,
) -> Result<Rational, Violation> {
    let costs = objective_line(model, index)?;
    let linear = evaluator.dot(&costs.terms).map_err(unknown_col)?;
    Ok(linear.value() + costs.offset)
}

fn unknown_col(col: OrigCol) -> Violation {
    proof::Error::UnknownCol { col }.into()
}

fn unknown_row(row: OrigRow) -> Violation {
    proof::Error::UnknownRow { row }.into()
}
