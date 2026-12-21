//! Independent exact rational feasibility and objective verifier.
//!
//! Checks candidate primal vectors in exact [`number::Rational`] arithmetic against either an
//! unscaled [`raw::RawModel`] or a canonical [`problem::Problem`], with zero floating-point
//! tolerance. Used to certify primal points, catch sub-tolerance (`10^-12` and smaller)
//! violations, verify native linear, indicator, and cardinality constraints, and evaluate
//! multi-level lexicographic objectives.
//!
//! # References
//!
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::fmt;

use thiserror::Error;

use milp_exact::number;

use crate::domain;
use crate::problem::{self, column, constraint};
use crate::raw;

mod scaled;
#[cfg(test)]
mod tests;

use scaled::check_raw_scaled_bigint;

/// Whether integer-variable integrality is enforced during verification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CheckMode {
    /// Enforce both linear constraints/bounds and integer-variable integrality.
    Integral,
    /// Enforce linear constraints and bounds only (LP relaxation).
    Relaxed,
}

/// Details of a column bound violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnMismatch {
    /// Zero-based column index.
    pub column: usize,
    /// Column name.
    pub name: String,
    /// Candidate value.
    pub value: number::Rational,
    /// Violated bound value.
    pub bound: number::Rational,
}

impl fmt::Display for ColumnMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "column {} ({}) value {} vs bound {}",
            self.column, self.name, self.value, self.bound
        )
    }
}

/// Details of an integrality violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntegralityMismatch {
    /// Zero-based column index.
    pub column: usize,
    /// Column name.
    pub name: String,
    /// Fractional candidate value.
    pub value: number::Rational,
}

impl fmt::Display for IntegralityMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "column {} ({}) value {} is not integral",
            self.column, self.name, self.value
        )
    }
}

/// Details of a linear row activity violation.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowMismatch {
    /// Zero-based row index.
    pub row: usize,
    /// Row name.
    pub name: String,
    /// Exact row activity.
    pub activity: number::Rational,
    /// Violated row limit.
    pub bound: number::Rational,
}

impl fmt::Display for RowMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "row {} ({}) activity {} vs limit {}",
            self.row, self.name, self.activity, self.bound
        )
    }
}

/// Details of a violated indicator constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndicatorMismatch {
    /// Zero-based constraint index.
    pub constraint: usize,
    /// Zero-based literal column index.
    pub literal: usize,
    /// Whether the indicator literal equaled its activation value at the candidate point.
    pub active: bool,
    /// Indicator implication semantics (`If`, `OnlyIf`, `Iff`).
    pub mode: constraint::IndicatorMode,
    /// Exact payload row linear activity.
    pub activity: number::Rational,
    /// Optional lower limit on the payload row.
    pub lower: Option<number::Rational>,
    /// Optional upper limit on the payload row.
    pub upper: Option<number::Rational>,
}

impl fmt::Display for IndicatorMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "indicator {} (literal {}, active={}, {:?}) payload activity {}",
            self.constraint, self.literal, self.active, self.mode, self.activity
        )
    }
}

/// Details of a violated cardinality constraint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardinalityMismatch {
    /// Zero-based constraint index.
    pub constraint: usize,
    /// Cardinality comparison sense (`AtMost`, `AtLeast`, `Equal`).
    pub sense: constraint::CardinalitySense,
    /// Exact rational sum over member binary variables.
    pub active_count: number::Rational,
    /// Right-hand-side threshold `k`.
    pub rhs: u32,
}

impl fmt::Display for CardinalityMismatch {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "cardinality {} ({:?} {}) sum was {}",
            self.constraint, self.sense, self.rhs, self.active_count
        )
    }
}

/// Exact feasibility violation detected by [`check_raw`], [`check_problem`], or
/// [`check_problem_original`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Violation {
    /// Primal slice length did not match the model's column count.
    #[error("point length {actual} does not match column count {expected}")]
    LengthMismatch {
        /// Expected number of columns.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Variable value fell strictly below its lower bound.
    #[error("lower bound violated: {0}")]
    ColumnLower(Box<ColumnMismatch>),
    /// Variable value lay strictly above its upper bound.
    #[error("upper bound violated: {0}")]
    ColumnUpper(Box<ColumnMismatch>),
    /// Integer variable took a non-integral value under [`CheckMode::Integral`].
    #[error("integrality violated: {0}")]
    Integrality(Box<IntegralityMismatch>),
    /// Linear row activity fell strictly below its lower limit.
    #[error("row lower limit violated: {0}")]
    RowLower(Box<RowMismatch>),
    /// Linear row activity lay strictly above its upper limit.
    #[error("row upper limit violated: {0}")]
    RowUpper(Box<RowMismatch>),
    /// Indicator implication between literal activation and payload linear row failed.
    #[error("indicator constraint violated: {0}")]
    Indicator(Box<IndicatorMismatch>),
    /// Cardinality sum over binary members violated `<= k`, `>= k`, or `== k`.
    #[error("cardinality constraint violated: {0}")]
    Cardinality(Box<CardinalityMismatch>),
    /// Row or objective referenced a column index beyond `num_columns`.
    #[error("expression references column {column} out of range (num_columns = {num_columns})")]
    UnknownColumn {
        /// Out-of-range column index.
        column: usize,
        /// Model column count.
        num_columns: usize,
    },
    /// Lexicographic level referenced an objective index not present in the problem.
    #[error("level {level} references unknown objective {objective}")]
    UnknownObjective {
        /// Level index.
        level: usize,
        /// Missing objective index.
        objective: usize,
    },
    /// Exact scaled arithmetic encountered an invalid zero denominator.
    #[error("exact scaled arithmetic encountered a zero denominator")]
    InvalidDenominator,
    /// Cooperative cancellation flag was signaled during verification.
    #[error("exact solution verification aborted")]
    Aborted,
}

/// Verifies `point` in exact [`number::Rational`] arithmetic against an unscaled [`raw::RawModel`].
///
/// On success, returns the exact value of each objective in `model.objectives` in priority order
/// (including each objective's constant offset).
pub fn check_raw(
    model: &raw::RawModel,
    point: &[number::Rational],
    mode: CheckMode,
) -> Result<Vec<number::Rational>, Violation> {
    if point.len() != model.columns.len() {
        return Err(Violation::LengthMismatch {
            expected: model.columns.len(),
            actual: point.len(),
        });
    }

    for (idx, (col, value)) in model.columns.iter().zip(point).enumerate() {
        if let Some(lo_dec) = col.bounds.lower() {
            let lo = number::Rational::from_decimal(lo_dec);
            if *value < lo {
                return Err(Violation::ColumnLower(Box::new(ColumnMismatch {
                    column: idx,
                    name: col.name.clone(),
                    value: value.clone(),
                    bound: lo,
                })));
            }
        }
        if let Some(hi_dec) = col.bounds.upper() {
            let hi = number::Rational::from_decimal(hi_dec);
            if *value > hi {
                return Err(Violation::ColumnUpper(Box::new(ColumnMismatch {
                    column: idx,
                    name: col.name.clone(),
                    value: value.clone(),
                    bound: hi,
                })));
            }
        }
        if mode == CheckMode::Integral
            && col.kind == raw::RawVarKind::Integer
            && !value.is_integer()
        {
            return Err(Violation::Integrality(Box::new(IntegralityMismatch {
                column: idx,
                name: col.name.clone(),
                value: value.clone(),
            })));
        }
    }

    if point.iter().any(|x| x.as_ratio_i128().is_none()) {
        return check_raw_scaled_bigint(model, point, None);
    }

    for (r_idx, row) in model.rows.iter().enumerate() {
        check_row_rational(r_idx, row, point)?;
    }

    let mut objectives = Vec::with_capacity(model.objectives.len());
    for obj in &model.objectives {
        let mut value = number::Rational::from_decimal(&obj.constant);
        for (col, coeff) in &obj.terms {
            let Some(x) = point.get(*col) else {
                return Err(Violation::UnknownColumn {
                    column: *col,
                    num_columns: point.len(),
                });
            };
            if !coeff.is_zero() && !x.is_zero() {
                value += number::Rational::from_decimal(coeff) * x;
            }
        }
        objectives.push(value);
    }

    Ok(objectives)
}

fn check_row_rational(
    r_idx: usize,
    row: &raw::RawRow,
    point: &[number::Rational],
) -> Result<(), Violation> {
    let mut activity = number::Rational::zero();
    for (col, coeff) in &row.terms {
        let Some(x) = point.get(*col) else {
            return Err(Violation::UnknownColumn {
                column: *col,
                num_columns: point.len(),
            });
        };
        if !coeff.is_zero() && !x.is_zero() {
            activity += number::Rational::from_decimal(coeff) * x;
        }
    }

    if let Some(lo_dec) = &row.lower {
        let lo = number::Rational::from_decimal(lo_dec);
        if activity < lo {
            return Err(Violation::RowLower(Box::new(RowMismatch {
                row: r_idx,
                name: row.name.clone(),
                activity,
                bound: lo,
            })));
        }
    }
    if let Some(hi_dec) = &row.upper {
        let hi = number::Rational::from_decimal(hi_dec);
        if activity > hi {
            return Err(Violation::RowUpper(Box::new(RowMismatch {
                row: r_idx,
                name: row.name.clone(),
                activity,
                bound: hi,
            })));
        }
    }

    Ok(())
}

/// Verifies `point` in exact [`number::Rational`] arithmetic against a canonical
/// [`problem::Problem`] (columns, integrality, linear constraints, native indicator constraints,
/// and native cardinality constraints).
///
/// On success, returns the exact value of each lexicographic level (or each objective when no
/// explicit levels are registered) in priority order.
pub fn check_problem(
    problem: &problem::Problem,
    point: &[number::Rational],
    mode: CheckMode,
) -> Result<Vec<number::Rational>, Violation> {
    let expected = problem.columns().len();
    if point.len() != expected {
        return Err(Violation::LengthMismatch {
            expected,
            actual: point.len(),
        });
    }

    for ((id, col), value) in problem.columns().iter().zip(point) {
        let idx = id.slot();
        let name = format!("col_{idx}");
        if let column::Side::Finite(lo) = col.lower() {
            let bound = number::Rational::from(lo);
            if *value < bound {
                return Err(Violation::ColumnLower(Box::new(ColumnMismatch {
                    column: idx,
                    name,
                    value: value.clone(),
                    bound,
                })));
            }
        }
        if let column::Side::Finite(hi) = col.upper() {
            let bound = number::Rational::from(hi);
            if *value > bound {
                return Err(Violation::ColumnUpper(Box::new(ColumnMismatch {
                    column: idx,
                    name,
                    value: value.clone(),
                    bound,
                })));
            }
        }
        if mode == CheckMode::Integral
            && col.integrality() == column::Integrality::Integer
            && !value.is_integer()
        {
            return Err(Violation::Integrality(Box::new(IntegralityMismatch {
                column: idx,
                name,
                value: value.clone(),
            })));
        }
    }

    let eval_terms = |terms: &[(column::Id, i64)]| -> Result<number::Rational, Violation> {
        let mut value = number::Rational::zero();
        for &(col, coeff) in terms {
            let Some(x) = point.get(col.slot()) else {
                return Err(Violation::UnknownColumn {
                    column: col.slot(),
                    num_columns: point.len(),
                });
            };
            if coeff != 0 && !x.is_zero() {
                value += number::Rational::from(coeff) * x;
            }
        }
        Ok(value)
    };

    for (id, item) in problem.constraints().iter() {
        let c_idx = id.slot();
        match item.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                let name = format!("row_{c_idx}");
                let activity = eval_terms(lin.terms())?;
                let (lo_opt, hi_opt) = lin.bounds();
                if let Some(lo) = lo_opt {
                    let bound = number::Rational::from(lo);
                    if activity < bound {
                        return Err(Violation::RowLower(Box::new(RowMismatch {
                            row: c_idx,
                            name,
                            activity,
                            bound,
                        })));
                    }
                }
                if let Some(hi) = hi_opt {
                    let bound = number::Rational::from(hi);
                    if activity > bound {
                        return Err(Violation::RowUpper(Box::new(RowMismatch {
                            row: c_idx,
                            name,
                            activity,
                            bound,
                        })));
                    }
                }
            }
            constraint::ConstraintKind::Indicator(ind) => {
                let Some(lit_val) = point.get(ind.literal().slot()) else {
                    return Err(Violation::UnknownColumn {
                        column: ind.literal().slot(),
                        num_columns: point.len(),
                    });
                };
                let active = *lit_val == number::Rational::from(ind.active_on().value());
                let activity = eval_terms(ind.terms())?;
                let payload_ok = range_contains(ind.range(), &activity);
                let ok = match ind.mode() {
                    constraint::IndicatorMode::If => !active || payload_ok,
                    constraint::IndicatorMode::OnlyIf => !payload_ok || active,
                    constraint::IndicatorMode::Iff => active == payload_ok,
                };
                if !ok {
                    let (lo_opt, hi_opt) = ind.bounds();
                    return Err(Violation::Indicator(Box::new(IndicatorMismatch {
                        constraint: c_idx,
                        literal: ind.literal().slot(),
                        active,
                        mode: ind.mode(),
                        activity,
                        lower: lo_opt.map(number::Rational::from),
                        upper: hi_opt.map(number::Rational::from),
                    })));
                }
            }
            constraint::ConstraintKind::Cardinality(card) => {
                let mut sum = number::Rational::zero();
                for &col in card.columns() {
                    let Some(x) = point.get(col.slot()) else {
                        return Err(Violation::UnknownColumn {
                            column: col.slot(),
                            num_columns: point.len(),
                        });
                    };
                    sum += x;
                }
                if !range_contains(card.range(), &sum) {
                    return Err(Violation::Cardinality(Box::new(CardinalityMismatch {
                        constraint: c_idx,
                        sense: card.sense(),
                        active_count: sum,
                        rhs: card.rhs(),
                    })));
                }
            }
        }
    }

    let levels: Vec<_> = problem.objectives().levels().collect();
    if levels.is_empty() {
        let mut values = Vec::with_capacity(problem.objectives().objectives().len());
        for obj in problem.objectives().objectives() {
            values.push(eval_terms(obj.terms())?);
        }
        return Ok(values);
    }

    let mut values = Vec::with_capacity(levels.len());
    for (lvl_idx, (_, lvl)) in levels.into_iter().enumerate() {
        let Some(obj) = problem.objectives().objective(lvl.objective()) else {
            return Err(Violation::UnknownObjective {
                level: lvl_idx,
                objective: lvl.objective().slot(),
            });
        };
        let linear = eval_terms(obj.terms())?;
        values.push(linear + number::Rational::from(lvl.offset()));
    }

    Ok(values)
}

/// Verifies an unscaled original-space `original_point` against `problem`, mapping coordinates
/// through [`problem::Problem::rescale`] when scaling is present and returning objective values in
/// original units and senses.
pub fn check_problem_original(
    problem: &problem::Problem,
    original_point: &[number::Rational],
    mode: CheckMode,
) -> Result<Vec<number::Rational>, Violation> {
    let Some(rescale) = problem.rescale() else {
        return check_problem(problem, original_point, mode);
    };

    let expected_orig = rescale.column_scales().len();
    if original_point.len() != expected_orig {
        return Err(Violation::LengthMismatch {
            expected: expected_orig,
            actual: original_point.len(),
        });
    }

    let mut scaled_point =
        rescale
            .scale_primal(original_point)
            .map_err(|_| Violation::LengthMismatch {
                expected: expected_orig,
                actual: original_point.len(),
            })?;

    if problem.columns().len() > scaled_point.len() {
        for (_, col) in problem.columns().iter().skip(scaled_point.len()) {
            match (col.lower(), col.upper()) {
                (column::Side::Finite(lo), column::Side::Finite(hi)) if lo == hi => {
                    scaled_point.push(number::Rational::from(lo));
                }
                _ => {
                    return Err(Violation::LengthMismatch {
                        expected: problem.columns().len(),
                        actual: scaled_point.len(),
                    });
                }
            }
        }
    }

    let levels: Vec<_> = problem.objectives().levels().collect();
    let scaled_values = check_problem(problem, &scaled_point, mode)?;
    let mut unscaled = Vec::with_capacity(scaled_values.len());
    for (idx, val) in scaled_values.iter().enumerate() {
        let obj_idx = if levels.is_empty() {
            idx
        } else {
            levels
                .get(idx)
                .map(|(_, lvl)| lvl.objective().slot())
                .ok_or(Violation::UnknownObjective {
                    level: idx,
                    objective: idx,
                })?
        };
        if obj_idx < rescale.objectives().len() {
            let orig = rescale.unscale_objective(obj_idx, val).map_err(|_| {
                Violation::UnknownObjective {
                    level: idx,
                    objective: obj_idx,
                }
            })?;
            unscaled.push(orig);
        } else {
            unscaled.push(val.clone());
        }
    }

    Ok(unscaled)
}

fn range_contains(range: domain::Range, activity: &number::Rational) -> bool {
    let (lo, hi) = range.bounds();
    if let Some(lower) = lo
        && *activity < number::Rational::from(lower)
    {
        return false;
    }
    if let Some(upper) = hi
        && *activity > number::Rational::from(upper)
    {
        return false;
    }

    true
}
