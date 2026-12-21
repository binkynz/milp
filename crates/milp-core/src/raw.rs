//! Canonical unscaled exact-decimal MILP model intermediate representation.
//!
//! Represents variables, bounds, linear constraints, and multi-level objectives in exact
//! base-10 [`decimal::Decimal`] coordinates prior to rational scaling, free-side steering, or
//! LP solver lowering.

use std::fmt;

use thiserror::Error;

use milp_exact::{decimal, number};

/// Optimization direction of a raw objective.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RawSense {
    /// Minimize the objective expression.
    Minimize,
    /// Maximize the objective expression.
    Maximize,
}

impl RawSense {
    /// Returns `true` when minimizing.
    pub const fn is_minimize(self) -> bool {
        matches!(self, RawSense::Minimize)
    }

    /// Returns `true` when maximizing.
    pub const fn is_maximize(self) -> bool {
        matches!(self, RawSense::Maximize)
    }

    /// Returns `"minimize"` or `"maximize"`.
    pub const fn name(self) -> &'static str {
        match self {
            RawSense::Minimize => "minimize",
            RawSense::Maximize => "maximize",
        }
    }
}

impl fmt::Display for RawSense {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Integrality domain of a raw variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RawVarKind {
    /// Variable may take any rational or real value within its bounds.
    Continuous,
    /// Variable must take an integer value within its bounds.
    Integer,
}

impl RawVarKind {
    /// Returns `true` if the variable is constrained to integers.
    pub const fn is_integer(self) -> bool {
        matches!(self, RawVarKind::Integer)
    }

    /// Returns `true` if the variable is continuous.
    pub const fn is_continuous(self) -> bool {
        matches!(self, RawVarKind::Continuous)
    }

    /// Returns `"continuous"` or `"integer"`.
    pub const fn name(self) -> &'static str {
        match self {
            RawVarKind::Continuous => "continuous",
            RawVarKind::Integer => "integer",
        }
    }
}

/// Exact optional lower and upper bounds `[lower, upper]` in unscaled [`decimal::Decimal`] units.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawBounds {
    lower: Option<decimal::Decimal>,
    upper: Option<decimal::Decimal>,
}

impl RawBounds {
    /// Constructs raw bounds `[lower, upper]`.
    ///
    /// Inverted bounds such as MPS implicit `LO 0` paired with a negative `UP` are preserved so
    /// downstream scaling policies can either apply compatibility rules or report trivial
    /// infeasibility.
    pub fn new(lower: Option<decimal::Decimal>, upper: Option<decimal::Decimal>) -> RawBounds {
        RawBounds { lower, upper }
    }

    /// Constructs validated non-inverted bounds `[lower, upper]`, rejecting `lower > upper`.
    pub fn checked(
        lower: Option<decimal::Decimal>,
        upper: Option<decimal::Decimal>,
    ) -> Result<RawBounds, RawError> {
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && number::Rational::from_decimal(lo) > number::Rational::from_decimal(hi)
        {
            return Err(RawError::InvertedBounds {
                context: String::from("column"),
            });
        }

        Ok(RawBounds { lower, upper })
    }

    /// Doubly-unbounded (free) variable bounds `(-inf, +inf)`.
    pub fn free() -> RawBounds {
        RawBounds {
            lower: None,
            upper: None,
        }
    }

    /// Standard non-negative variable bounds `[0, +inf)`.
    pub fn nonnegative() -> RawBounds {
        RawBounds {
            lower: Some(decimal::Decimal::integer(0)),
            upper: None,
        }
    }

    /// Standard binary variable bounds `[0, 1]`.
    pub fn binary() -> RawBounds {
        RawBounds {
            lower: Some(decimal::Decimal::integer(0)),
            upper: Some(decimal::Decimal::integer(1)),
        }
    }

    /// Fixed singleton variable bounds `[value, value]`.
    pub fn fixed(value: decimal::Decimal) -> RawBounds {
        RawBounds {
            lower: Some(value.clone()),
            upper: Some(value),
        }
    }

    /// Returns the optional lower bound.
    pub fn lower(&self) -> Option<&decimal::Decimal> {
        self.lower.as_ref()
    }

    /// Returns the optional upper bound.
    pub fn upper(&self) -> Option<&decimal::Decimal> {
        self.upper.as_ref()
    }
}

/// One decision variable in a [`RawModel`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawColumn {
    /// Column name for diagnostics.
    pub name: String,
    /// Continuous or integer domain.
    pub kind: RawVarKind,
    /// Unscaled decimal lower/upper bounds.
    pub bounds: RawBounds,
}

impl RawColumn {
    /// Creates a raw variable with `name`, `kind`, and `bounds`.
    pub fn new(name: impl Into<String>, kind: RawVarKind, bounds: RawBounds) -> RawColumn {
        RawColumn {
            name: name.into(),
            kind,
            bounds,
        }
    }
}

/// One linear constraint row `lower <= sum a_j x_j <= upper` in unscaled [`decimal::Decimal`]
/// units.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawRow {
    /// Constraint name for diagnostics.
    pub name: String,
    /// Sparse `(column_index, coefficient)` entries.
    pub terms: Vec<(usize, decimal::Decimal)>,
    /// Optional finite lower limit.
    pub lower: Option<decimal::Decimal>,
    /// Optional finite upper limit.
    pub upper: Option<decimal::Decimal>,
}

impl RawRow {
    /// Creates a validated constraint row, rejecting infinite `(None, None)` or inverted bounds.
    pub fn new(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
        lower: Option<decimal::Decimal>,
        upper: Option<decimal::Decimal>,
    ) -> Result<RawRow, RawError> {
        let name = name.into();
        if lower.is_none() && upper.is_none() {
            return Err(RawError::InfiniteRow { row: name });
        }
        if let (Some(lo), Some(hi)) = (&lower, &upper)
            && number::Rational::from_decimal(lo) > number::Rational::from_decimal(hi)
        {
            return Err(RawError::InvertedBounds { context: name });
        }

        Ok(RawRow {
            name,
            terms,
            lower,
            upper,
        })
    }

    /// Creates an equality row `sum a_j x_j = rhs`.
    pub fn equal(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
        rhs: decimal::Decimal,
    ) -> RawRow {
        RawRow {
            name: name.into(),
            terms,
            lower: Some(rhs.clone()),
            upper: Some(rhs),
        }
    }

    /// Creates a lower-bounded row `sum a_j x_j >= lower`.
    pub fn at_least(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
        lower: decimal::Decimal,
    ) -> RawRow {
        RawRow {
            name: name.into(),
            terms,
            lower: Some(lower),
            upper: None,
        }
    }

    /// Creates an upper-bounded row `sum a_j x_j <= upper`.
    pub fn at_most(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
        upper: decimal::Decimal,
    ) -> RawRow {
        RawRow {
            name: name.into(),
            terms,
            lower: None,
            upper: Some(upper),
        }
    }

    /// Creates a two-sided ranged row `lower <= sum a_j x_j <= upper`.
    pub fn between(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
        lower: decimal::Decimal,
        upper: decimal::Decimal,
    ) -> Result<RawRow, RawError> {
        RawRow::new(name, terms, Some(lower), Some(upper))
    }
}

/// One linear objective function `sense (sum c_j x_j + constant)` in unscaled decimal units.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawObjective {
    /// Objective name for diagnostics.
    pub name: String,
    /// Optimization direction (`Minimize` or `Maximize`).
    pub sense: RawSense,
    /// Sparse `(column_index, cost)` entries.
    pub terms: Vec<(usize, decimal::Decimal)>,
    /// Constant offset added in original sense.
    pub constant: decimal::Decimal,
}

impl RawObjective {
    /// Creates an objective with `name`, `sense`, `terms`, and `constant`.
    pub fn new(
        name: impl Into<String>,
        sense: RawSense,
        terms: Vec<(usize, decimal::Decimal)>,
        constant: decimal::Decimal,
    ) -> RawObjective {
        RawObjective {
            name: name.into(),
            sense,
            terms,
            constant,
        }
    }

    /// Creates a minimization objective with zero constant offset.
    pub fn minimize(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
    ) -> RawObjective {
        RawObjective::new(
            name,
            RawSense::Minimize,
            terms,
            decimal::Decimal::integer(0),
        )
    }

    /// Creates a maximization objective with zero constant offset.
    pub fn maximize(
        name: impl Into<String>,
        terms: Vec<(usize, decimal::Decimal)>,
    ) -> RawObjective {
        RawObjective::new(
            name,
            RawSense::Maximize,
            terms,
            decimal::Decimal::integer(0),
        )
    }
}

/// Complete unscaled exact-decimal MILP model.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawModel {
    /// Model name.
    pub name: String,
    /// Decision variables in canonical column order.
    pub columns: Vec<RawColumn>,
    /// Linear constraint rows.
    pub rows: Vec<RawRow>,
    /// Lexicographic linear objectives in priority order.
    pub objectives: Vec<RawObjective>,
}

impl RawModel {
    /// Constructs and validates a [`RawModel`].
    pub fn new(
        name: impl Into<String>,
        columns: Vec<RawColumn>,
        rows: Vec<RawRow>,
        objectives: Vec<RawObjective>,
    ) -> Result<RawModel, RawError> {
        let model = RawModel {
            name: name.into(),
            columns,
            rows,
            objectives,
        };
        model.validate()?;

        Ok(model)
    }

    /// Validates all column references, row ranges, and non-duplicate term indices.
    pub fn validate(&self) -> Result<(), RawError> {
        let num_cols = self.columns.len();
        let mut seen = vec![0_u32; num_cols];
        let mut stamp = 0_u32;

        for row in &self.rows {
            if row.lower.is_none() && row.upper.is_none() {
                return Err(RawError::InfiniteRow {
                    row: row.name.clone(),
                });
            }
            if let (Some(lo), Some(hi)) = (&row.lower, &row.upper)
                && number::Rational::from_decimal(lo) > number::Rational::from_decimal(hi)
            {
                return Err(RawError::InvertedBounds {
                    context: row.name.clone(),
                });
            }
            validate_terms(&row.name, &row.terms, num_cols, &mut seen, &mut stamp)?;
        }

        for obj in &self.objectives {
            validate_terms(&obj.name, &obj.terms, num_cols, &mut seen, &mut stamp)?;
        }

        Ok(())
    }
}

fn advance_stamp(seen: &mut [u32], stamp: &mut u32) {
    if *stamp == u32::MAX {
        seen.fill(0);
        *stamp = 1;
    } else {
        *stamp += 1;
    }
}

fn validate_terms(
    context: &str,
    terms: &[(usize, decimal::Decimal)],
    num_cols: usize,
    seen: &mut [u32],
    stamp: &mut u32,
) -> Result<(), RawError> {
    advance_stamp(seen, stamp);
    for (col, val) in terms {
        let Some(slot) = seen.get_mut(*col) else {
            return Err(RawError::ColumnOutOfRange {
                context: context.to_owned(),
                column: *col,
                num_columns: num_cols,
            });
        };
        if !val.is_zero() {
            if *slot == *stamp {
                return Err(RawError::DuplicateTerm {
                    context: context.to_owned(),
                    column: *col,
                });
            }
            *slot = *stamp;
        }
    }

    Ok(())
}

/// Validation errors returned when constructing or verifying a [`RawModel`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum RawError {
    /// Lower bound strictly exceeded upper bound.
    #[error("{context}: lower bound exceeds upper bound")]
    InvertedBounds {
        /// Column or row name.
        context: String,
    },
    /// Constraint row had neither lower nor upper finite limit.
    #[error("row {row} has neither lower nor upper bound")]
    InfiniteRow {
        /// Row name.
        row: String,
    },
    /// Linear expression referenced a column index beyond `columns.len()`.
    #[error("{context}: column index {column} out of range (num_columns = {num_columns})")]
    ColumnOutOfRange {
        /// Row or objective name.
        context: String,
        /// Out-of-range column index.
        column: usize,
        /// Total columns in the model.
        num_columns: usize,
    },
    /// Linear expression contained duplicate non-zero terms for the same column.
    #[error("{context}: duplicate non-zero entry for column {column}")]
    DuplicateTerm {
        /// Row or objective name.
        context: String,
        /// Duplicated column index.
        column: usize,
    },
}

#[cfg(test)]
mod tests {
    use milp_exact::decimal;

    use crate::raw;

    #[test]
    fn raw_model_validates_bounds_ranges_and_terms() {
        assert!(
            raw::RawBounds::checked(
                Some(decimal::Decimal::integer(2)),
                Some(decimal::Decimal::integer(1))
            )
            .is_err()
        );
        assert!(raw::RawRow::new("empty", Vec::new(), None, None).is_err());

        let cols = vec![
            raw::RawColumn::new("x", raw::RawVarKind::Integer, raw::RawBounds::binary()),
            raw::RawColumn::new(
                "y",
                raw::RawVarKind::Continuous,
                raw::RawBounds::nonnegative(),
            ),
        ];
        let rows = vec![raw::RawRow::at_most(
            "r0",
            vec![
                (0, decimal::Decimal::integer(2)),
                (1, decimal::Decimal::integer(3)),
            ],
            decimal::Decimal::integer(5),
        )];
        let objs = vec![raw::RawObjective::maximize(
            "obj",
            vec![
                (0, decimal::Decimal::integer(1)),
                (1, decimal::Decimal::integer(2)),
            ],
        )];

        let model = raw::RawModel::new("test", cols.clone(), rows, objs.clone()).unwrap();
        assert_eq!(model.columns.len(), 2);
        assert_eq!(
            model.objectives.first().unwrap().sense,
            raw::RawSense::Maximize
        );

        let bad_col = raw::RawRow::equal(
            "bad",
            vec![(2, decimal::Decimal::integer(1))],
            decimal::Decimal::integer(0),
        );
        assert!(matches!(
            raw::RawModel::new("bad", cols.clone(), vec![bad_col], objs.clone()),
            Err(raw::RawError::ColumnOutOfRange { column: 2, .. })
        ));

        let dup = raw::RawRow::equal(
            "dup",
            vec![
                (0, decimal::Decimal::integer(1)),
                (0, decimal::Decimal::integer(2)),
            ],
            decimal::Decimal::integer(1),
        );
        assert!(matches!(
            raw::RawModel::new("dup", cols, vec![dup], objs),
            Err(raw::RawError::DuplicateTerm { column: 0, .. })
        ));
    }

    #[test]
    fn validate_terms_stamp_wraps_and_reports_first_duplicate_row() {
        let mut seen = vec![u32::MAX, 7];
        let mut stamp = u32::MAX;
        raw::advance_stamp(&mut seen, &mut stamp);
        assert_eq!(stamp, 1);
        assert_eq!(seen, vec![0, 0]);
        assert!(
            raw::validate_terms(
                "r",
                &[
                    (0, decimal::Decimal::integer(1)),
                    (1, decimal::Decimal::integer(2))
                ],
                2,
                &mut seen,
                &mut stamp
            )
            .is_ok()
        );
        assert_eq!(stamp, 2);

        let cols = vec![
            raw::RawColumn::new("x", raw::RawVarKind::Continuous, raw::RawBounds::free()),
            raw::RawColumn::new("y", raw::RawVarKind::Continuous, raw::RawBounds::free()),
        ];
        let rows = vec![
            raw::RawRow::equal(
                "r0",
                vec![
                    (0, decimal::Decimal::integer(1)),
                    (1, decimal::Decimal::integer(0)),
                    (1, decimal::Decimal::integer(2)),
                ],
                decimal::Decimal::integer(1),
            ),
            raw::RawRow::equal(
                "r1",
                vec![
                    (1, decimal::Decimal::integer(3)),
                    (1, decimal::Decimal::integer(4)),
                ],
                decimal::Decimal::integer(5),
            ),
            raw::RawRow::equal(
                "r2",
                vec![
                    (0, decimal::Decimal::integer(1)),
                    (0, decimal::Decimal::integer(2)),
                ],
                decimal::Decimal::integer(1),
            ),
        ];
        assert_eq!(
            raw::RawModel::new("dup_order", cols, rows, Vec::new()),
            Err(raw::RawError::DuplicateTerm {
                context: String::from("r1"),
                column: 1,
            })
        );
    }
}
