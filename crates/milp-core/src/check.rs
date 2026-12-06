//! Independent exact rational feasibility and objective verifier.
//!
//! Checks candidate primal vectors in exact [`number::Rational`] arithmetic against either an
//! unscaled [`raw::RawModel`] or a lowered [`model::problem::MipProblem`], with zero floating-point
//! tolerance. Used to certify primal points, catch sub-tolerance (`10^-12` and smaller) violations,
//! and evaluate multi-level lexicographic objectives.
//!
//! # References
//!
//! - Sander Borst, Leon Eifler, Ambros Gleixner (2024). Certified constraint propagation and dual
//!   proof analysis in a numerically exact MIP solver. arXiv:2403.13567.

use std::fmt;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::{decimal, number, rational};

use crate::{model, raw};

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

/// Exact feasibility violation detected by [`check_raw`] or [`check_problem`].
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
        return check_raw_scaled_bigint(model, point);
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
                value = value + number::Rational::from_decimal(coeff) * x;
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
            activity = activity + number::Rational::from_decimal(coeff) * x;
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

fn decimal_scaled_pow10(dec: &decimal::Decimal, extra_exp: i32) -> Option<BigInt> {
    if dec.is_zero() {
        return Some(BigInt::zero());
    }
    let total_exp = dec.exponent().checked_add(extra_exp)?;
    let exp_u32 = u32::try_from(total_exp).ok()?;
    let mant = dec.mantissa();
    if exp_u32 == 0 {
        return Some(mant.clone());
    }
    if exp_u32 <= 18
        && let Some(pow) = 10_i64.checked_pow(exp_u32)
    {
        return Some(mant * pow);
    }

    Some(mant * BigInt::from(10_u32).pow(exp_u32))
}

fn common_point_denom(point: &[number::Rational]) -> BigInt {
    let mut common_den = BigInt::one();
    for x in point {
        if x.is_zero() || x.is_integer() {
            continue;
        }
        if let Some((_, d)) = x.as_ratio_i128() {
            let d_big = BigInt::from(d);
            if !(&common_den % &d_big).is_zero() {
                common_den = rational::Rational::lcm(&common_den, &d_big);
            }
        } else {
            let r = x.to_big_rational();
            let d = r.denom();
            if !(&common_den % d).is_zero() {
                common_den = rational::Rational::lcm(&common_den, d);
            }
        }
    }

    common_den
}

fn scale_point(point: &[number::Rational], common_den: &BigInt) -> Vec<BigInt> {
    point
        .iter()
        .map(|x| {
            if x.is_zero() {
                BigInt::zero()
            } else if let Some(n) = x.as_i128() {
                common_den * n
            } else if let Some((n, d)) = x.as_ratio_i128() {
                (common_den / d) * n
            } else {
                let r = x.to_big_rational();
                (common_den / r.denom()) * r.numer()
            }
        })
        .collect()
}

fn accumulate_scaled_dot<'a>(
    terms: impl Iterator<Item = &'a (usize, decimal::Decimal)>,
    scaled_point: &[BigInt],
    shift_exp: i32,
    num_columns: usize,
) -> Result<Option<BigInt>, Violation> {
    let mut acc = BigInt::zero();
    for (col, coeff) in terms {
        let Some(sx) = scaled_point.get(*col) else {
            return Err(Violation::UnknownColumn {
                column: *col,
                num_columns,
            });
        };
        if coeff.is_zero() || sx.is_zero() {
            continue;
        }
        let Some(scaled_c) = decimal_scaled_pow10(coeff, shift_exp) else {
            return Ok(None);
        };
        if let Some(c_i64) = scaled_c.to_i64() {
            acc += sx * c_i64;
        } else {
            acc += sx * scaled_c;
        }
    }

    Ok(Some(acc))
}

fn check_raw_scaled_bigint(
    model: &raw::RawModel,
    point: &[number::Rational],
) -> Result<Vec<number::Rational>, Violation> {
    let common_den = common_point_denom(point);
    let scaled_point = scale_point(point, &common_den);
    let num_columns = point.len();

    for (r_idx, row) in model.rows.iter().enumerate() {
        let min_exp = row
            .terms
            .iter()
            .filter(|(_, coeff)| !coeff.is_zero())
            .map(|(_, coeff)| coeff.exponent())
            .chain(row.lower.as_ref().map(decimal::Decimal::exponent))
            .chain(row.upper.as_ref().map(decimal::Decimal::exponent))
            .min()
            .unwrap_or(0);
        let shift_exp = (-min_exp).max(0);
        if shift_exp > 36 {
            check_row_rational(r_idx, row, point)?;
            continue;
        }

        let Some(act_num) =
            accumulate_scaled_dot(row.terms.iter(), &scaled_point, shift_exp, num_columns)?
        else {
            check_row_rational(r_idx, row, point)?;
            continue;
        };

        let mut violated = false;
        if let Some(lo_dec) = &row.lower {
            match decimal_scaled_pow10(lo_dec, shift_exp) {
                Some(lo_scaled) => {
                    if act_num < &lo_scaled * &common_den {
                        violated = true;
                    }
                }
                None => violated = true,
            }
        }
        if !violated && let Some(hi_dec) = &row.upper {
            match decimal_scaled_pow10(hi_dec, shift_exp) {
                Some(hi_scaled) => {
                    if act_num > &hi_scaled * &common_den {
                        violated = true;
                    }
                }
                None => violated = true,
            }
        }
        if violated {
            check_row_rational(r_idx, row, point)?;
        }
    }

    let mut objectives = Vec::with_capacity(model.objectives.len());
    for obj in &model.objectives {
        let min_exp = obj
            .terms
            .iter()
            .filter(|(_, coeff)| !coeff.is_zero())
            .map(|(_, coeff)| coeff.exponent())
            .chain(std::iter::once(obj.constant.exponent()))
            .min()
            .unwrap_or(0);
        let shift_exp = (-min_exp).max(0);
        let fast = if shift_exp <= 36
            && let Some(dot) =
                accumulate_scaled_dot(obj.terms.iter(), &scaled_point, shift_exp, num_columns)?
            && let Some(const_scaled) = decimal_scaled_pow10(&obj.constant, shift_exp)
            && let Ok(pow_exp) = u32::try_from(shift_exp)
        {
            let row_scale = BigInt::from(10_u32).pow(pow_exp);
            let total_num = dot + const_scaled * &common_den;
            let total_den = &common_den * &row_scale;
            Some(
                number::Rational::from_bigint_parts(total_num.clone(), total_den.clone())
                    .unwrap_or_else(|_| {
                        number::Rational::from_big(BigRational::new(total_num, total_den))
                    }),
            )
        } else {
            None
        };
        if let Some(val) = fast {
            objectives.push(val);
            continue;
        }
        let mut value = number::Rational::from_decimal(&obj.constant);
        for (col, coeff) in &obj.terms {
            let Some(x) = point.get(*col) else {
                return Err(Violation::UnknownColumn {
                    column: *col,
                    num_columns,
                });
            };
            if !coeff.is_zero() && !x.is_zero() {
                value = value + number::Rational::from_decimal(coeff) * x;
            }
        }
        objectives.push(value);
    }

    Ok(objectives)
}

/// Verifies `point` in exact [`number::Rational`] arithmetic against a [`model::problem::MipProblem`].
///
/// On success, returns the exact value of each lexicographic level (or each objective when no
/// explicit levels are registered) in priority order.
pub fn check_problem(
    problem: &model::problem::MipProblem,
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
        if let model::column::Side::Finite(lo) = col.lower() {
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
        if let model::column::Side::Finite(hi) = col.upper() {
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
            && col.integrality() == model::column::Integrality::Integer
            && !value.is_integer()
        {
            return Err(Violation::Integrality(Box::new(IntegralityMismatch {
                column: idx,
                name,
                value: value.clone(),
            })));
        }
    }

    for (id, row) in problem.rows().iter() {
        let r_idx = id.slot();
        let name = format!("row_{r_idx}");
        let mut activity = number::Rational::zero();
        for &(col, coeff) in row.terms() {
            let Some(x) = point.get(col.slot()) else {
                return Err(Violation::UnknownColumn {
                    column: col.slot(),
                    num_columns: point.len(),
                });
            };
            if coeff != 0 && !x.is_zero() {
                activity = activity + number::Rational::from(coeff) * x;
            }
        }

        let (lo_opt, hi_opt) = row.bounds();
        if let Some(lo) = lo_opt {
            let bound = number::Rational::from(lo);
            if activity < bound {
                return Err(Violation::RowLower(Box::new(RowMismatch {
                    row: r_idx,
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
                    row: r_idx,
                    name,
                    activity,
                    bound,
                })));
            }
        }
    }

    let eval_terms = |terms: &[(model::column::Id, i64)]| -> Result<number::Rational, Violation> {
        let mut value = number::Rational::zero();
        for &(col, coeff) in terms {
            let Some(x) = point.get(col.slot()) else {
                return Err(Violation::UnknownColumn {
                    column: col.slot(),
                    num_columns: point.len(),
                });
            };
            if coeff != 0 && !x.is_zero() {
                value = value + number::Rational::from(coeff) * x;
            }
        }
        Ok(value)
    };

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

#[cfg(test)]
mod tests {
    use milp_exact::{decimal, number};

    use crate::model::{builder, column, level, row};
    use crate::{check, raw};

    fn dec(s: &str) -> decimal::Decimal {
        s.parse().unwrap()
    }

    #[test]
    fn catches_tiny_1e_minus_12_bound_row_and_integrality_violations() {
        let cols = vec![
            raw::RawColumn::new(
                "x",
                raw::RawVarKind::Continuous,
                raw::RawBounds::nonnegative(),
            ),
            raw::RawColumn::new("y", raw::RawVarKind::Integer, raw::RawBounds::binary()),
        ];
        let rows = vec![raw::RawRow::at_most(
            "cap",
            vec![(0, dec("1")), (1, dec("1"))],
            dec("2"),
        )];
        let objs = vec![
            raw::RawObjective::new(
                "primary",
                raw::RawSense::Minimize,
                vec![(0, dec("3")), (1, dec("5"))],
                dec("10"),
            ),
            raw::RawObjective::new(
                "secondary",
                raw::RawSense::Maximize,
                vec![(0, dec("-1")), (1, dec("2"))],
                dec("0.5"),
            ),
        ];
        let model = raw::RawModel::new("tiny", cols, rows, objs).unwrap();

        let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();

        // Exact feasible point (1, 1): primary = 18, secondary = 1.5.
        let feasible = vec![number::Rational::one(), number::Rational::one()];
        let vals = check::check_raw(&model, &feasible, check::CheckMode::Integral).unwrap();
        assert_eq!(
            vals,
            vec![
                number::Rational::from(18),
                number::Rational::new(3, 2).unwrap()
            ]
        );

        // 1e-12 below column lower bound.
        let low_x = vec![eps.negated(), number::Rational::one()];
        assert!(matches!(
            check::check_raw(&model, &low_x, check::CheckMode::Integral),
            Err(check::Violation::ColumnLower(m)) if m.column == 0
        ));

        // 1e-12 above row upper limit.
        let over_row = vec![number::Rational::one() + &eps, number::Rational::one()];
        assert!(matches!(
            check::check_raw(&model, &over_row, check::CheckMode::Integral),
            Err(check::Violation::RowUpper(m)) if m.row == 0
        ));

        // 1e-12 fractional integer variable: fails Integral, passes Relaxed.
        let frac_y = vec![number::Rational::zero(), number::Rational::one() - &eps];
        assert!(matches!(
            check::check_raw(&model, &frac_y, check::CheckMode::Integral),
            Err(check::Violation::Integrality(m)) if m.column == 1
        ));
        assert!(check::check_raw(&model, &frac_y, check::CheckMode::Relaxed).is_ok());
    }

    #[test]
    fn verifies_multi_level_mip_problem_objectives_and_catches_violations() {
        let mut b = builder::Builder::new();
        let x0 = b
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Finite(5),
                    column::Integrality::Integer,
                )
                .unwrap(),
            )
            .unwrap();
        let x1 = b
            .add_column(
                column::Column::sided(
                    column::Side::Finite(0),
                    column::Side::Finite(5),
                    column::Integrality::Continuous,
                )
                .unwrap(),
            )
            .unwrap();
        b.add_row(row::Row::at_least(
            vec![(x0, 2), (x1, 1)],
            3,
            row::Origin::Model(row::Tag::new(0)),
        ))
        .unwrap();
        let o0 = b.objective(vec![(x0, 1), (x1, 2)]).unwrap();
        let o1 = b.objective(vec![(x0, -1), (x1, 4)]).unwrap();
        b.level(level::Level::new(
            o0,
            7,
            Some(1),
            level::Rule::Exact,
            None,
            level::Position::Earlier,
        ))
        .unwrap();
        b.level(level::Level::new(
            o1,
            -2,
            None,
            level::Rule::Exact,
            None,
            level::Position::Last,
        ))
        .unwrap();
        let problem = b.build();

        let point = vec![number::Rational::from(1), number::Rational::from(1)];
        let vals = check::check_problem(&problem, &point, check::CheckMode::Integral).unwrap();
        // Level 0: 1*1 + 2*1 + 7 = 10; Level 1: -1*1 + 4*1 - 2 = 1.
        assert_eq!(
            vals,
            vec![number::Rational::from(10), number::Rational::from(1)]
        );

        // 1e-12 row lower violation.
        let eps = number::Rational::new(1, 1_000_000_000_000).unwrap();
        let bad = vec![number::Rational::from(1), number::Rational::from(1) - &eps];
        assert!(matches!(
            check::check_problem(&problem, &bad, check::CheckMode::Integral),
            Err(check::Violation::RowLower(m)) if m.row == 0
        ));

        // 1e-12 integrality violation on x0.
        let frac = vec![number::Rational::from(1) + &eps, number::Rational::from(1)];
        assert!(matches!(
            check::check_problem(&problem, &frac, check::CheckMode::Integral),
            Err(check::Violation::Integrality(m)) if m.column == 0
        ));
        assert!(check::check_problem(&problem, &frac, check::CheckMode::Relaxed).is_ok());
    }
}
