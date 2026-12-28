//! Steps from a raw problem to a scaled one.

use milp_exact::{PositiveRational, Rational};

use super::divisor::{GridLimit, Magnitude};
use super::line::{Entry, Line, Owner, PrimitiveLine};
use super::shifts::{Node, System};
use super::{BOUND_LIMIT, COEFFICIENT_LIMIT, Error, ScaleFactors, ScaledProblem};
use crate::coord::OrigCol;
use crate::domain::{Endpoint, Interval};
use crate::index::IndexVec;
use crate::invariant::{self, Origin};
use crate::problem::{self, Builder, Column, Constraint, ConstraintKind, Level, Objective};
use crate::raw::{RawColumn, RawConstraint, RawProblem};
use crate::row_origin::RowRef;

type Domains = IndexVec<OrigCol, Interval<Rational>>;
type Scales = IndexVec<OrigCol, PositiveRational>;

/// Scales `raw` onto the integer grid.
///
/// Free rows constrain nothing and are left out; the origin of every other row names its raw row.
///
/// # Errors
///
/// Returns an error when `raw` is invalid, an integral column admits no integer, or no power-of-two
/// scaling of the continuous columns brings every entry within its limit.
pub fn scale_problem(raw: &RawProblem) -> Result<ScaledProblem, Error> {
    raw.validate()?;
    let mut domains = Domains::with_capacity(raw.cols.len());
    let mut col_scales = Scales::with_capacity(raw.cols.len());
    for (col, column) in raw.cols.iter() {
        let domain = integral_hull(col, column)?;
        col_scales.push(if column.kind.is_integral() {
            PositiveRational::ONE
        } else {
            ScaleFactors::base_scale(&domain)
        })?;
        domains.push(domain)?;
    }
    let lines = Line::collect(raw);
    let primitives = equilibrate(raw, &domains, &lines, &mut col_scales)?;
    assemble(raw, &domains, &lines, col_scales, primitives)
}

/// Rounds the bounds of an integral column inward; other domains are returned as they are.
fn integral_hull(col: OrigCol, column: &RawColumn) -> Result<Interval<Rational>, Error> {
    if !column.kind.is_integral() {
        return Ok(column.bounds.clone());
    }
    let (lower, upper) = (
        column.bounds.lower().as_ref(),
        column.bounds.upper().as_ref(),
    );
    Interval::new(
        lower.map(|lower| Rational::from(lower.ceil())),
        upper.map(|upper| Rational::from(upper.floor())),
    )
    .map_err(|_| Error::EmptyInterval {
        col,
        name: column.name.clone(),
    })
}

impl ScaleFactors {
    /// Finite endpoints of a domain.
    fn finite_bounds(domain: &Interval<Rational>) -> impl Iterator<Item = &Rational> + Clone {
        [domain.lower(), domain.upper()]
            .into_iter()
            .filter_map(Endpoint::as_finite)
    }

    /// Starting scale of a continuous column.
    ///
    /// Clears the denominators of the bounds. If their odd parts would still be too large for any
    /// power of two to help, common factors of the numerators are divided out as well.
    fn base_scale(domain: &Interval<Rational>) -> PositiveRational {
        let bounds = Self::finite_bounds(domain);
        let scale = bounds
            .clone()
            .fold(PositiveRational::ONE, |acc, bound| acc.gcd_rational(bound));
        for bound in bounds.clone() {
            let magnitude = Magnitude::of(&(bound / &scale));
            if magnitude.is_some_and(|size| size.odd_bits > i64::from(BOUND_LIMIT.ilog2())) {
                return PositiveRational::common_divisor(bounds).unwrap_or(scale);
            }
        }
        scale
    }
}

struct ShiftSystem {
    system: System,
    nodes: IndexVec<OrigCol, Node>,
    primitives: Vec<PrimitiveLine>,
}

/// Rescales continuous columns by powers of two until every entry fits its limit.
///
/// Returns the already-computed primitive lines when no rescaling was needed so `assemble`
/// does not recompute them.
fn equilibrate(
    raw: &RawProblem,
    domains: &Domains,
    lines: &[Line<'_>],
    col_scales: &mut Scales,
) -> Result<Option<Vec<PrimitiveLine>>, Error> {
    let ShiftSystem {
        mut system,
        nodes,
        primitives,
    } = build_shift_system(raw, domains, lines, col_scales)?;
    if system.is_satisfied() {
        return Ok(Some(primitives));
    }

    for line in lines {
        line.refute_integral_part(raw)?;
    }
    if let Some(entry) = system.solve()? {
        return Err(entry.unrepresentable(raw));
    }
    apply_shifts(&system, &nodes, col_scales)?;
    Ok(None)
}

fn build_shift_system(
    raw: &RawProblem,
    domains: &Domains,
    lines: &[Line<'_>],
    col_scales: &Scales,
) -> Result<ShiftSystem, Error> {
    let bound_bits = BOUND_LIMIT.ilog2();
    let coeff_bits = COEFFICIENT_LIMIT.ilog2();
    let mut system = System::new();
    let mut nodes = IndexVec::<OrigCol, _>::with_capacity(raw.cols.len());
    for (col, column) in raw.cols.iter() {
        if column.kind.is_integral() {
            nodes.push(System::ORIGIN)?;
            continue;
        }
        let node = system.add_node();
        nodes.push(node)?;
        let scale = col_scales.get_checked(col)?;
        for bound in ScaleFactors::finite_bounds(domains.get_checked(col)?) {
            if let Some(size) = Magnitude::of(&(bound / scale)) {
                system.constrain(System::ORIGIN, node, size, bound_bits, Entry::Bound(col))?;
            }
        }
    }
    let mut primitives = Vec::with_capacity(lines.len());
    for line in lines {
        let unit = system.add_node();
        let primitive = line.primitive(col_scales)?;
        for (col, value) in &primitive.terms {
            if let Some(size) = Magnitude::of(value) {
                let entry = Entry::Coefficient(line.owner, *col);
                system.constrain(*nodes.get_checked(*col)?, unit, size, coeff_bits, entry)?;
            }
        }
        if let Owner::Row(row) = line.owner {
            for size in primitive.sides.iter().filter_map(Magnitude::of) {
                system.constrain(System::ORIGIN, unit, size, bound_bits, Entry::Side(row))?;
            }
        }
        primitives.push(primitive);
    }
    Ok(ShiftSystem {
        system,
        nodes,
        primitives,
    })
}

fn apply_shifts(
    system: &System,
    nodes: &IndexVec<OrigCol, Node>,
    col_scales: &mut Scales,
) -> Result<(), Error> {
    for (col, scale) in col_scales.iter_mut() {
        let exponent = system.exponent(*nodes.get_checked(col)?)?;
        let exponent = i32::try_from(exponent)
            .map_err(|_| invariant::Error::new(Origin::Core, "scaling exponent exceeds i32"))?;
        *scale = scale.mul_pow2(exponent);
    }
    Ok(())
}

/// Builds the integer problem for final column scales.
fn assemble(
    raw: &RawProblem,
    domains: &Domains,
    lines: &[Line<'_>],
    col_scales: Scales,
    cached_primitives: Option<Vec<PrimitiveLine>>,
) -> Result<ScaledProblem, Error> {
    let mut builder = Builder::new(raw.name.clone());
    let bound_limit = GridLimit(BOUND_LIMIT);
    let coeff_limit = GridLimit(COEFFICIENT_LIMIT);
    for (col, column) in raw.cols.iter() {
        let scale = col_scales.get_checked(col)?;
        let side = |bound: &Endpoint<Rational>| -> Result<Endpoint<i64>, Error> {
            let Endpoint::Finite(bound) = bound else {
                return Ok(Endpoint::Unbounded);
            };
            bound_limit
                .convert(&(bound / scale))
                .map(Endpoint::Finite)
                .ok_or_else(|| Entry::Bound(col).unrepresentable(raw))
        };
        let domain = domains.get_checked(col)?;
        builder.add_col(Column {
            name: column.name.clone(),
            kind: column.kind,
            bounds: Interval::new(side(domain.lower())?, side(domain.upper())?)
                .map_err(|_| invariant::Error::new(Origin::Core, "scaling inverted a domain"))?,
        })?;
    }

    let primitives = match cached_primitives {
        Some(primitives) => primitives,
        None => lines
            .iter()
            .map(|line| line.primitive(&col_scales))
            .collect::<Result<Vec<_>, _>>()?,
    };

    let mut row_scales = IndexVec::new();
    row_scales.fill(raw.rows.len(), PositiveRational::ONE);
    let mut obj_scales = Vec::with_capacity(raw.objectives.len());
    for (line, primitive) in lines.iter().zip(primitives) {
        let multiplier = primitive.multiplier;
        let terms = primitive
            .terms
            .iter()
            .map(|(col, value)| {
                coeff_limit
                    .convert(value)
                    .map(|word| (*col, word))
                    .ok_or_else(|| Entry::Coefficient(line.owner, *col).unrepresentable(raw))
            })
            .collect::<Result<Vec<_>, Error>>()?;
        match line.owner {
            Owner::Row(row) => {
                let source = raw.rows.get_checked(row)?;
                let convert_side = |value: &Rational| {
                    bound_limit
                        .convert(value)
                        .ok_or_else(|| Entry::Side(row).unrepresentable(raw))
                };
                let kind = match (&source.constraint, primitive.sides.as_slice()) {
                    (RawConstraint::Le(_), [rhs]) => ConstraintKind::Le(convert_side(rhs)?),
                    (RawConstraint::Eq(_), [rhs, _]) => ConstraintKind::Eq(convert_side(rhs)?),
                    (RawConstraint::Ge(_), [rhs]) => ConstraintKind::Ge(convert_side(rhs)?),
                    (RawConstraint::Range { .. }, [lower, upper]) => ConstraintKind::Range {
                        lower: convert_side(lower)?,
                        upper: convert_side(upper)?,
                    },
                    (RawConstraint::Free, _) => continue,
                    _ => {
                        return Err(invariant::Error::new(
                            Origin::Core,
                            "primitive row side count mismatch",
                        )
                        .into());
                    }
                };
                builder.add_row(Constraint {
                    name: source.name.clone(),
                    origin: RowRef::Original(row),
                    kind,
                    terms,
                })?;
                *row_scales.get_checked_mut(row)? = multiplier;
            }
            Owner::Objective(index) => {
                let source = raw
                    .objectives
                    .get(index)
                    .ok_or(problem::Error::InvalidObjectiveIndex { index })?;
                builder.add_objective(Objective {
                    name: source.name.clone(),
                    sense: source.sense,
                    offset: &source.offset * &multiplier,
                    terms,
                })?;
                obj_scales.push(multiplier);
            }
        }
    }

    for level in &raw.levels {
        let index = level.objective.index();
        let scale = obj_scales
            .get(index)
            .ok_or(problem::Error::InvalidObjectiveIndex { index })?;
        builder.add_level(Level {
            priority: level.priority,
            // Dividing by the objective scale keeps weighted sums of objectives unchanged.
            weight: &level.weight / scale,
            objective: level.objective,
        });
    }
    Ok(ScaledProblem {
        problem: builder.build()?,
        factors: ScaleFactors::new(col_scales, row_scales, obj_scales),
    })
}
