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
use self::model::Terms;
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

/// Malformed model or caller input errors that prevent verification from completing.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    /// The point does not have one value per column.
    #[error("expected a point with {expected} values, got {actual}")]
    PointLength {
        /// Number of columns.
        expected: usize,
        /// Number of values given.
        actual: usize,
    },
    /// A binary column's bounds do not intersect `[0, 1]`.
    #[error("binary column {col} has bounds outside [0, 1]")]
    InvalidBinaryBounds {
        /// Column at fault.
        col: OrigCol,
    },
    /// A model row or objective refers to a column that does not exist.
    #[error("unknown column {col}")]
    UnknownCol {
        /// Column referred to.
        col: OrigCol,
    },
    /// A model lookup refers to a row that does not exist.
    #[error("unknown row {row}")]
    UnknownRow {
        /// Row referred to.
        row: OrigRow,
    },
    /// No objective exists at the requested position.
    #[error("no objective at position {index}")]
    UnknownObjective {
        /// Position referred to.
        index: usize,
    },
    /// Internal invariant failure.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}

/// Reasons a candidate point or certificate is rejected against a valid model.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Rejection {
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
}

/// Checks `point` and returns the exact value of every objective, offsets included.
///
/// # Errors
///
/// Returns `Err(Error)` if the model or point length is invalid, or `Ok(Err(Rejection))` for the
/// first feasibility violation in the order columns, rows.
pub fn primal<'a>(
    model: impl Into<Model<'a>>,
    point: &IndexVec<OrigCol, Rational>,
    requirement: Requirement,
) -> Result<Result<Vec<Rational>, Rejection>, Error> {
    let model = model.into();
    check_length(model, point)?;
    let domains = model.domains()?;
    for ((col, value), domain) in point.iter().zip(&domains) {
        for side in [BoundSide::Lower, BoundSide::Upper] {
            if let Endpoint::Finite(bound) = domain.bound(side) {
                let excess = Rejection::excess(value, bound, side);
                if excess.is_positive() {
                    return Ok(Err(Rejection::Bound { col, side, excess }));
                }
            }
        }
        if requirement == Requirement::Integral && domain.is_integral() && !value.is_integer() {
            let value = value.clone();
            return Ok(Err(Rejection::Fractional { col, value }));
        }
    }

    let evaluator = Evaluator::new(point);
    for line in model.rows() {
        let activity = evaluator
            .dot(&line.terms)
            .map_err(|col| Error::UnknownCol { col })?;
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
                return Ok(Err(Rejection::Row {
                    row: line.row,
                    side,
                    excess: Rejection::excess(&activity.value(), limit, side),
                }));
            }
        }
    }
    let values = (0..model.objective_count())
        .map(|index| objective_value(model, index, &evaluator))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Ok(values))
}

/// Checks that the objective at position `index` has the value `claimed` at `point`.
///
/// Feasibility is not checked; see [`primal`].
///
/// # Errors
///
/// Returns `Err(Error)` when the point length is wrong, the objective does not exist, or the
/// objective references an unknown column; returns `Ok(Err(Rejection::Objective))` when the claim
/// differs from the exact value.
pub fn objective<'a>(
    model: impl Into<Model<'a>>,
    index: usize,
    point: &IndexVec<OrigCol, Rational>,
    claimed: &Rational,
) -> Result<Result<(), Rejection>, Error> {
    let model = model.into();
    check_length(model, point)?;
    let actual = objective_value(model, index, &Evaluator::new(point))?;
    if actual != *claimed {
        return Ok(Err(Rejection::Objective {
            actual,
            claimed: claimed.clone(),
        }));
    }
    Ok(Ok(()))
}

/// Checks a proof of infeasibility and returns the positive lower bound on zero that it derives.
///
/// # Errors
///
/// Returns `Err(Error)` if the model is malformed, or `Ok(Err(Rejection::Proof))` when the
/// certificate is refused.
pub fn farkas<'a>(
    model: impl Into<Model<'a>>,
    certificate: &Farkas,
) -> Result<Result<Rational, Rejection>, Error> {
    let costs = Vec::new();
    let bound = match implied_bound(
        model.into(),
        certificate.multipliers(),
        costs,
        BoundSide::Lower,
    )? {
        Ok(bound) => bound,
        Err(rejection) => return Ok(Err(rejection)),
    };
    if !bound.is_positive() {
        return Ok(Err(proof::Error::NoContradiction { bound }.into()));
    }
    Ok(Ok(bound))
}

/// Checks the bound on an objective and returns the bound that its multipliers derive.
///
/// Together with [`primal`], a bound equal to the objective value proves a point optimal for the
/// relaxation, and optimal overall if the point is integral.
///
/// # Errors
///
/// Returns `Err(Error)` if the model is malformed or the objective index is unknown, or
/// `Ok(Err(Rejection::Proof))` when the certificate is refused.
pub fn dual<'a>(
    model: impl Into<Model<'a>>,
    certificate: &DualBound,
) -> Result<Result<Rational, Rejection>, Error> {
    let model = model.into();
    let Some(costs) = model.objective(certificate.objective_index()) else {
        return Ok(Err(proof::Error::UnknownObjective {
            index: certificate.objective_index(),
        }
        .into()));
    };
    let side = match costs.sense {
        ObjSense::Minimize => BoundSide::Lower,
        ObjSense::Maximize => BoundSide::Upper,
    };
    let linear = match implied_bound(model, certificate.multipliers(), costs.terms, side)? {
        Ok(linear) => linear,
        Err(rejection) => return Ok(Err(rejection)),
    };
    let implied = linear + costs.offset;
    let shortfall = Rejection::excess(&implied, certificate.bound(), side);
    if shortfall.is_positive() {
        return Ok(Err(proof::Error::WeakBound {
            implied,
            claimed: certificate.bound().clone(),
        }
        .into()));
    }
    Ok(Ok(implied))
}

/// Checks that a ray stays feasible and improves the objective at position `index`, and returns the
/// change of the objective per unit step.
///
/// # Errors
///
/// Returns `Err(Error)` if the model is malformed, or `Ok(Err(Rejection::Proof))` when the ray is
/// refused.
pub fn ray<'a>(
    model: impl Into<Model<'a>>,
    index: usize,
    certificate: &Ray,
) -> Result<Result<Rational, Rejection>, Error> {
    let model = model.into();
    let domains = model.domains()?;
    let mut direction = IndexVec::new();
    direction.fill(model.col_count(), Rational::ZERO);
    for (col, step) in certificate.entries() {
        let col = *col;
        let Some(slot) = direction.get_mut(col) else {
            return Ok(Err(proof::Error::UnknownCol { col }.into()));
        };
        *slot = step.clone();
    }
    for ((col, step), domain) in direction.iter().zip(&domains) {
        for side in [BoundSide::Lower, BoundSide::Upper] {
            let is_blocked = Rejection::excess(step, &Rational::ZERO, side).is_positive();
            if is_blocked && domain.bound(side).is_finite() {
                return Ok(Err(proof::Error::RayCrossesBound { col, side }.into()));
            }
        }
    }

    let evaluator = Evaluator::new(&direction);
    for line in model.rows() {
        let rate = evaluator
            .dot(&line.terms)
            .map_err(|col| Error::UnknownCol { col })?;
        let order = rate.compare(&Rational::ZERO);
        let row = line.row;
        if order.is_lt() && line.lower.is_finite() {
            let side = BoundSide::Lower;
            return Ok(Err(proof::Error::RayCrossesRow { row, side }.into()));
        }
        if order.is_gt() && line.upper.is_finite() {
            let side = BoundSide::Upper;
            return Ok(Err(proof::Error::RayCrossesRow { row, side }.into()));
        }
    }
    let Some(costs) = model.objective(index) else {
        return Ok(Err(proof::Error::UnknownObjective { index }.into()));
    };
    let slope = evaluator
        .dot(&costs.terms)
        .map_err(|col| Error::UnknownCol { col })?
        .value();
    let is_improving = match costs.sense {
        ObjSense::Minimize => slope.is_negative(),
        ObjSense::Maximize => slope.is_positive(),
    };
    if !is_improving {
        return Ok(Err(proof::Error::RayNotImproving { slope }.into()));
    }
    Ok(Ok(slope))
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
) -> Result<Result<Rational, Rejection>, Error> {
    let domains = model.domains()?;
    let mut weights = IndexVec::new();
    weights.fill(model.row_count(), Rational::ZERO);
    for (row, weight) in multipliers {
        let row = *row;
        let Some(slot) = weights.get_mut(row) else {
            return Ok(Err(proof::Error::UnknownRow { row }.into()));
        };
        *slot = weight.clone();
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
            return Ok(Err(proof::Error::MissingSide { row, side }.into()));
        };
        limits.push((row, limit));
        for (col, coefficient) in line.terms {
            let column = columns.get_mut(col).ok_or(Error::UnknownCol { col })?;
            column.push((row, coefficient));
        }
    }

    let mut reduced = IndexVec::new();
    reduced.fill(model.col_count(), Rational::ZERO);
    for (col, cost) in costs {
        *reduced.get_mut(col).ok_or(Error::UnknownCol { col })? += &*cost;
    }
    let evaluator = Evaluator::new(&weights);
    let mut total = evaluator
        .dot(&limits)
        .map_err(|row| Error::UnknownRow { row })?
        .value();
    for (((col, cost), (_, column)), domain) in reduced.iter().zip(columns.iter()).zip(&domains) {
        let combined = evaluator
            .dot(column)
            .map_err(|row| Error::UnknownRow { row })?;
        if combined.compare(cost).is_eq() {
            continue;
        }
        let rest = cost - combined.value();
        let side = side.supporting(rest.is_negative());
        let Endpoint::Finite(bound) = domain.bound(side) else {
            return Ok(Err(proof::Error::MissingBound { col, side }.into()));
        };
        total += rest * &**bound;
    }
    Ok(Ok(total))
}

impl Rejection {
    /// Distance of `value` past `limit` on `side`, negative or zero if it is not past it.
    fn excess(value: &Rational, limit: &Rational, side: BoundSide) -> Rational {
        match side {
            BoundSide::Lower => limit - value,
            BoundSide::Upper => value - limit,
        }
    }
}

fn check_length(model: Model<'_>, point: &IndexVec<OrigCol, Rational>) -> Result<(), Error> {
    let (expected, actual) = (model.col_count(), point.len());
    if expected != actual {
        return Err(Error::PointLength { expected, actual });
    }
    Ok(())
}

fn objective_value(
    model: Model<'_>,
    index: usize,
    evaluator: &Evaluator<'_, OrigCol>,
) -> Result<Rational, Error> {
    let costs = model
        .objective(index)
        .ok_or(Error::UnknownObjective { index })?;
    let linear = evaluator
        .dot(&costs.terms)
        .map_err(|col| Error::UnknownCol { col })?;
    Ok(linear.value() + costs.offset)
}
