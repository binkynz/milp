//! Uniform view of the rows and objectives that share the coefficient grid.

use milp_exact::{PositiveRational, Rational};

use super::divisor::GridLimit;
use super::{COEFFICIENT_LIMIT, Error};
use crate::coord::{OrigCol, OrigRow};
use crate::index::IndexVec;
use crate::invariant::{self, Origin};
use crate::raw::{RawConstraint, RawProblem};

/// Raw row or objective behind a [`Line`].
#[derive(Clone, Copy, Debug)]
pub(super) enum Owner {
    Row(OrigRow),
    Objective(usize),
}

/// Entry that has to stay within a limit.
#[derive(Clone, Copy, Debug)]
pub(super) enum Entry {
    Coefficient(Owner, OrigCol),
    Side(OrigRow),
    Bound(OrigCol),
}

impl Entry {
    /// Reports that this entry cannot be brought within its limit.
    pub(super) fn unrepresentable(self, raw: &RawProblem) -> Error {
        match self.describe(raw) {
            Ok(error) => error,
            Err(error) => error.into(),
        }
    }

    fn describe(self, raw: &RawProblem) -> Result<Error, invariant::Error> {
        Ok(match self {
            Entry::Coefficient(Owner::Row(row), col) => Error::UnrepresentableCoefficient {
                row,
                name: raw.rows.get_checked(row)?.name.clone(),
                col,
            },
            Entry::Coefficient(Owner::Objective(index), col) => {
                let objective = raw.objectives.get(index);
                Error::UnrepresentableCost {
                    index,
                    name: objective
                        .ok_or_else(|| {
                            invariant::Error::new(Origin::Core, "scaled objective is missing")
                        })?
                        .name
                        .clone(),
                    col,
                }
            }
            Entry::Side(row) => Error::UnrepresentableRhs {
                row,
                name: raw.rows.get_checked(row)?.name.clone(),
            },
            Entry::Bound(col) => Error::UnrepresentableBound {
                col,
                name: raw.cols.get_checked(col)?.name.clone(),
            },
        })
    }
}

/// Row or objective with merged terms and its finite sides.
#[derive(Clone, Debug)]
pub(super) struct Line<'a> {
    pub(super) owner: Owner,
    pub(super) terms: Vec<(OrigCol, Rational)>,
    pub(super) sides: Vec<&'a Rational>,
}

/// Smallest integer image of a [`Line`] for given column scales.
#[derive(Clone, Debug)]
pub(super) struct PrimitiveLine {
    pub(super) multiplier: PositiveRational,
    pub(super) terms: Vec<(OrigCol, Rational)>,
    pub(super) sides: Vec<Rational>,
}

impl<'a> Line<'a> {
    /// Collects every row that is not free, then every objective.
    pub(super) fn collect(raw: &'a RawProblem) -> Vec<Line<'a>> {
        let rows = raw
            .rows
            .iter()
            .filter(|(_, row)| row.constraint != RawConstraint::Free)
            .map(|(id, row)| {
                let (lower, upper) = row.constraint.sides();
                Line {
                    owner: Owner::Row(id),
                    terms: RawProblem::merge_terms(&row.terms),
                    sides: lower.finite().into_iter().chain(upper.finite()).collect(),
                }
            });
        let objectives = raw
            .objectives
            .iter()
            .enumerate()
            .map(|(index, objective)| Line {
                owner: Owner::Objective(index),
                terms: RawProblem::merge_terms(&objective.terms),
                sides: Vec::new(),
            });
        rows.chain(objectives).collect()
    }

    /// Applies the column scales and the primitive multiplier.
    pub(super) fn primitive(
        &self,
        col_scales: &IndexVec<OrigCol, PositiveRational>,
    ) -> Result<PrimitiveLine, invariant::Error> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for (col, value) in &self.terms {
            terms.push((*col, value * col_scales.get_checked(*col)?));
        }
        let values = terms.iter().map(|(_, value)| value);
        // An all-zero line has no divisor and is already integral.
        let multiplier = PositiveRational::common_divisor(values.chain(self.sides.iter().copied()))
            .map_or(PositiveRational::ONE, |divisor| divisor.recip());
        for (_, value) in &mut terms {
            *value = &*value * &multiplier;
        }
        Ok(PrimitiveLine {
            terms,
            sides: self.sides.iter().map(|side| *side * &multiplier).collect(),
            multiplier,
        })
    }

    /// Rejects a line whose integral columns alone cannot reach the grid.
    ///
    /// Integral columns are never rescaled, so dividing by the common divisor of their entries
    /// gives the least magnitudes that any scaling can achieve for them.
    pub(super) fn refute_integral_part(&self, raw: &RawProblem) -> Result<(), Error> {
        let mut integral = Vec::new();
        for (col, value) in &self.terms {
            if raw.cols.get_checked(*col)?.kind.is_integral() {
                integral.push((*col, value));
            }
        }
        let Some(divisor) =
            PositiveRational::common_divisor(integral.iter().map(|(_, value)| *value))
        else {
            return Ok(());
        };
        let limit = GridLimit(COEFFICIENT_LIMIT);
        for (col, value) in integral {
            if limit.convert(&(value / &divisor)).is_none() {
                return Err(Entry::Coefficient(self.owner, col).unrepresentable(raw));
            }
        }
        Ok(())
    }
}
