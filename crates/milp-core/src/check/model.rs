//! Common rational view of raw and scaled models.

use std::borrow::Cow;

use milp_exact::Rational;

use super::Error;
use crate::coord::{OrigCol, OrigRow};
use crate::domain::{BoundSide, Endpoint, Interval, ObjSense, VarKind};
use crate::problem::{Constraint, Problem};
use crate::raw::{RawProblem, RawRow};

/// Model that a point or certificate is checked against.
#[derive(Clone, Copy, Debug)]
pub enum Model<'a> {
    /// Rational input model.
    Raw(&'a RawProblem),
    /// Integer problem.
    Grid(&'a Problem),
}

impl<'a> From<&'a RawProblem> for Model<'a> {
    fn from(raw: &'a RawProblem) -> Model<'a> {
        Model::Raw(raw)
    }
}

impl<'a> From<&'a Problem> for Model<'a> {
    fn from(problem: &'a Problem) -> Model<'a> {
        Model::Grid(problem)
    }
}

/// Coefficients of a linear form over the keys of one space; repeated keys add up.
pub(super) type Terms<'a, K> = Vec<(K, Cow<'a, Rational>)>;

/// Domain of a column, with the bounds of a binary column inside `[0, 1]`.
pub(super) struct Domain<'a> {
    lower: Endpoint<Cow<'a, Rational>>,
    upper: Endpoint<Cow<'a, Rational>>,
    is_integral: bool,
}

impl Domain<'_> {
    pub(super) const fn is_integral(&self) -> bool {
        self.is_integral
    }

    pub(super) const fn bound(&self, side: BoundSide) -> &Endpoint<Cow<'_, Rational>> {
        match side {
            BoundSide::Lower => &self.lower,
            BoundSide::Upper => &self.upper,
        }
    }
}

/// Row with its finite sides.
pub(super) struct Line<'a> {
    pub(super) row: OrigRow,
    pub(super) terms: Terms<'a, OrigCol>,
    pub(super) lower: Endpoint<Cow<'a, Rational>>,
    pub(super) upper: Endpoint<Cow<'a, Rational>>,
}

/// Objective.
pub(super) struct Costs<'a> {
    pub(super) sense: ObjSense,
    pub(super) offset: &'a Rational,
    pub(super) terms: Terms<'a, OrigCol>,
}

impl<'a> Model<'a> {
    pub(super) fn col_count(self) -> usize {
        match self {
            Model::Raw(raw) => raw.cols.len(),
            Model::Grid(problem) => problem.cols().len(),
        }
    }

    pub(super) fn row_count(self) -> usize {
        match self {
            Model::Raw(raw) => raw.rows.len(),
            Model::Grid(problem) => problem.rows().len(),
        }
    }

    pub(super) fn objective_count(self) -> usize {
        match self {
            Model::Raw(raw) => raw.objectives.len(),
            Model::Grid(problem) => problem.objectives().len(),
        }
    }

    /// Collects and validates the column domains in column order.
    pub(super) fn domains(self) -> Result<Vec<Domain<'a>>, Error> {
        match self {
            Model::Raw(raw) => raw
                .cols
                .iter()
                .map(|(col, column)| {
                    let bounds = &column.bounds;
                    domain(col, column.kind, |side| {
                        bounds.side(side).as_ref().map(Cow::Borrowed)
                    })
                })
                .collect(),
            Model::Grid(problem) => problem
                .cols()
                .iter()
                .map(|(col, column)| {
                    let bounds: &Interval<i64> = &column.bounds;
                    domain(col, column.kind, |side| {
                        bounds.side(side).map(|v| Cow::Owned(Rational::from(v)))
                    })
                })
                .collect(),
        }
    }

    /// Iterates over the rows in order without heap-allocating a trait object.
    pub(super) fn rows(self) -> RowsIter<'a> {
        match self {
            Model::Raw(raw) => RowsIter::Raw(raw.rows.as_slice().iter(), 0),
            Model::Grid(problem) => RowsIter::Grid(problem.rows().as_slice().iter(), 0),
        }
    }

    pub(super) fn objective(self, index: usize) -> Option<Costs<'a>> {
        match self {
            Model::Raw(raw) => raw.objectives.get(index).map(|objective| Costs {
                sense: objective.sense,
                offset: &objective.offset,
                terms: Model::borrowed(&objective.terms),
            }),
            Model::Grid(problem) => problem.objectives().get(index).map(|objective| Costs {
                sense: objective.sense,
                offset: &objective.offset,
                terms: Model::widened(&objective.terms),
            }),
        }
    }
}

/// Static iterator over raw or grid constraint rows.
pub(super) enum RowsIter<'a> {
    Raw(std::slice::Iter<'a, RawRow>, u32),
    Grid(std::slice::Iter<'a, Constraint>, u32),
}

impl<'a> Iterator for RowsIter<'a> {
    type Item = Line<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            RowsIter::Raw(iter, next_id) => {
                let row = iter.next()?;
                let id = OrigRow::new(*next_id);
                *next_id = next_id.saturating_add(1);
                let (lower, upper) = row.constraint.sides();
                Some(Line {
                    row: id,
                    terms: Model::borrowed(&row.terms),
                    lower: lower.map(Cow::Borrowed),
                    upper: upper.map(Cow::Borrowed),
                })
            }
            RowsIter::Grid(iter, next_id) => {
                let row = iter.next()?;
                let id = OrigRow::new(*next_id);
                *next_id = next_id.saturating_add(1);
                let (lower, upper) = row.kind.sides();
                Some(Line {
                    row: id,
                    terms: Model::widened(&row.terms),
                    lower: lower.map(|v| Cow::Owned(Rational::from(v))),
                    upper: upper.map(|v| Cow::Owned(Rational::from(v))),
                })
            }
        }
    }
}

fn domain<'a>(
    col: OrigCol,
    kind: VarKind,
    bound: impl Fn(BoundSide) -> Endpoint<Cow<'a, Rational>>,
) -> Result<Domain<'a>, Error> {
    let (mut lower, mut upper) = (bound(BoundSide::Lower), bound(BoundSide::Upper));
    if kind == VarKind::Binary {
        // Raw models are plain data, so their bounds need not respect the kind.
        // Reject domains disjoint from [0, 1] rather than clamping one side into an inverted pair.
        let (zero, one) = (
            Cow::Owned(Rational::from(0_i64)),
            Cow::Owned(Rational::from(1_i64)),
        );
        if lower.as_finite().is_some_and(|lower| *lower > one)
            || upper.as_finite().is_some_and(|upper| *upper < zero)
        {
            return Err(Error::InvalidBinaryBounds { col });
        }
        if lower.as_finite().is_none_or(|lower| *lower < zero) {
            lower = Endpoint::Finite(zero);
        }
        if upper.as_finite().is_none_or(|upper| *upper > one) {
            upper = Endpoint::Finite(one);
        }
    }
    Ok(Domain {
        lower,
        upper,
        is_integral: kind.is_integral(),
    })
}

impl<'a> Model<'a> {
    fn borrowed(terms: &[(OrigCol, Rational)]) -> Terms<'_, OrigCol> {
        terms
            .iter()
            .map(|(col, value)| (*col, Cow::Borrowed(value)))
            .collect()
    }

    fn widened(terms: &[(OrigCol, i64)]) -> Terms<'a, OrigCol> {
        terms
            .iter()
            .map(|&(col, value)| (col, Cow::Owned(Rational::from(value))))
            .collect()
    }
}
