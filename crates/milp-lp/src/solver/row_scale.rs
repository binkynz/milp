//! Exact rational row denominator clearing, range translation, and builder error mapping.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};

use milp_core::domain;
use milp_exact::{number, rational};
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::row as simplex_row;

use crate::solver;

pub(crate) fn domain_range_to_simplex(
    range: domain::Range,
) -> Result<simplex_row::Range, solver::LpError> {
    match range {
        domain::Range::Equal(v) => Ok(simplex_row::Range::Equal(v)),
        domain::Range::AtLeast(v) => Ok(simplex_row::Range::AtLeast(v)),
        domain::Range::AtMost(v) => Ok(simplex_row::Range::AtMost(v)),
        domain::Range::Between(b) => simplex_row::Range::between(b.lower(), b.upper())
            .map_err(|_| solver::LpError::CrossedRange),
    }
}

pub(crate) fn map_builder_row_err(err: simplex_builder::Error) -> solver::LpError {
    match err {
        simplex_builder::Error::UnreachableRange { .. } => solver::LpError::UnreachableRow,
        simplex_builder::Error::UnknownColumn { column } => {
            solver::LpError::UnknownVar(solver::Var::from_slot(column.get()))
        }
        simplex_builder::Error::RowNotRepresentable { .. }
        | simplex_builder::Error::ObjectiveNotRepresentable { .. } => solver::LpError::Overflow,
        simplex_builder::Error::NoObjective => solver::LpError::NoObjective,
        simplex_builder::Error::TooMany { .. } => solver::LpError::TooManyItems {
            kind: "constraints",
        },
        _ => solver::LpError::Overflow,
    }
}

pub(crate) struct ScaledRationalRow<K> {
    pub(crate) terms: Vec<(K, i64)>,
    pub(crate) lower: Option<i64>,
    pub(crate) upper: Option<i64>,
}

pub(crate) fn scale_rational_row<K: Copy + Ord>(
    terms: impl IntoIterator<Item = (K, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<ScaledRationalRow<K>, solver::LpError> {
    if let (Some(lo), Some(hi)) = (&lower, &upper)
        && lo > hi
    {
        return Err(solver::LpError::CrossedRange);
    }

    let mut combined: BTreeMap<K, num_rational::BigRational> = BTreeMap::new();
    for (key, coeff) in terms {
        if coeff.is_zero() {
            continue;
        }
        let next = match combined.remove(&key) {
            Some(prev) => prev + coeff.into_big_rational(),
            None => coeff.into_big_rational(),
        };
        if !next.is_zero() {
            combined.insert(key, next);
        }
    }

    let lower_big = lower.map(number::Rational::into_big_rational);
    let upper_big = upper.map(number::Rational::into_big_rational);
    let common_den = rational::Rational::common_denom(
        combined
            .values()
            .chain(lower_big.as_ref())
            .chain(upper_big.as_ref()),
    );
    let scaled_terms: Vec<(K, BigInt)> = combined
        .into_iter()
        .map(|(k, v)| (k, rational::Rational::scale_to(&v, &common_den)))
        .collect();
    let scaled_lower = lower_big
        .as_ref()
        .map(|v| rational::Rational::scale_to(v, &common_den));
    let scaled_upper = upper_big
        .as_ref()
        .map(|v| rational::Rational::scale_to(v, &common_den));

    let divisor = scaled_terms
        .iter()
        .map(|(_, c)| c)
        .chain(scaled_lower.as_ref())
        .chain(scaled_upper.as_ref())
        .fold(BigInt::zero(), |acc, val| {
            if acc.is_one() {
                acc
            } else {
                rational::Rational::gcd(acc, val.abs())
            }
        });
    let reduce = |value: BigInt| -> BigInt {
        if divisor.is_zero() || divisor.is_one() {
            value
        } else {
            value / &divisor
        }
    };

    let limit = domain::COEFFICIENT_LIMIT.unsigned_abs();
    let mut out_terms = Vec::with_capacity(scaled_terms.len());
    for (k, c) in scaled_terms {
        let coeff = reduce(c).to_i64().ok_or(solver::LpError::Overflow)?;
        if coeff.unsigned_abs() > limit {
            return Err(solver::LpError::CoefficientLimitExceeded { coefficient: coeff });
        }
        out_terms.push((k, coeff));
    }

    let out_lower = scaled_lower
        .map(|v| reduce(v).to_i64().ok_or(solver::LpError::Overflow))
        .transpose()?;
    let out_upper = scaled_upper
        .map(|v| reduce(v).to_i64().ok_or(solver::LpError::Overflow))
        .transpose()?;

    Ok(ScaledRationalRow {
        terms: out_terms,
        lower: out_lower,
        upper: out_upper,
    })
}

pub(crate) fn scale_var_rational_row(
    num_vars: usize,
    terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
    lower: Option<number::Rational>,
    upper: Option<number::Rational>,
) -> Result<ScaledRationalRow<solver::Var>, solver::LpError> {
    let mut checked = Vec::new();
    for (var, coeff) in terms {
        if var.index() >= num_vars {
            return Err(solver::LpError::UnknownVar(var));
        }
        checked.push((var, coeff));
    }

    scale_rational_row(checked, lower, upper)
}
