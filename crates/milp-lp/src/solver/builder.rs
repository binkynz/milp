//! Incremental linear program builder ([`solver::LpBuilder`]).

use std::collections::BTreeMap;
use std::fmt;

use milp_core::{domain, raw};
use milp_exact::{decimal, number};
use milp_simplex::model::row as simplex_row;

use crate::solver;
use crate::solver::{rebuild, row_scale};

impl fmt::Debug for solver::LpBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LpBuilder")
            .field("vars", &self.vars.len())
            .field("rows", &self.rows.len())
            .field("has_objective", &self.objective.is_some())
            .finish()
    }
}

impl solver::LpBuilder {
    /// Creates an empty LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with validated `(lower, upper)` endpoints.
    pub fn add_var(
        &mut self,
        lower: domain::Endpoint,
        upper: domain::Endpoint,
    ) -> Result<solver::Var, solver::LpError> {
        let _ = domain::Bounds::steered(lower, upper)?;
        let slot = u32::try_from(self.vars.len())
            .map_err(|_| solver::LpError::TooManyItems { kind: "variables" })?;
        self.vars.push((lower, upper));

        Ok(solver::Var::from_slot(slot))
    }

    /// Adds a continuous variable bounded on `[lower, upper]`.
    pub fn add_bounded(&mut self, lower: i64, upper: i64) -> Result<solver::Var, solver::LpError> {
        let _ = domain::Bounds::new(lower, upper)?;

        self.add_var(
            domain::Endpoint::Finite(lower),
            domain::Endpoint::Finite(upper),
        )
    }

    /// Adds a non-negative continuous variable on `[0, +infinity)`.
    pub fn add_nonnegative(&mut self) -> Result<solver::Var, solver::LpError> {
        self.add_var(domain::Endpoint::Finite(0), domain::Endpoint::Free)
    }

    /// Adds an unbounded free continuous variable on `(-infinity, +infinity)`.
    pub fn add_free(&mut self) -> Result<solver::Var, solver::LpError> {
        self.add_var(domain::Endpoint::Free, domain::Endpoint::Free)
    }

    /// Adds a ranged linear constraint `sum(a_i * x_i) in range`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        range: domain::Range,
    ) -> Result<solver::Row, solver::LpError> {
        let summed = sum_lp_terms(self.vars.len(), terms)?;
        if summed.is_empty() {
            return Err(solver::LpError::EmptyRow);
        }
        let engine_range = row_scale::domain_range_to_simplex(range)?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| solver::LpError::TooManyItems {
            kind: "constraints",
        })?;
        self.rows.push(rebuild::PendingRow {
            terms: summed,
            range: engine_range,
        });

        Ok(solver::Row::from_slot(slot))
    }

    /// Adds `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::AtMost(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::AtLeast(rhs))
    }

    /// Adds `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        rhs: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::Equal(rhs))
    }

    /// Adds a two-sided ranged constraint `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_row(terms, domain::Range::between(lower, upper)?)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`number::Rational`] values by clearing
    /// denominators into minimal coprime integers.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`number::Rational`] values by clearing
    /// denominators into minimal coprime integers.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`number::Rational`] values by clearing
    /// denominators into minimal coprime integers.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        rhs: number::Rational,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`decimal::Decimal`] values.
    pub fn add_le_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, decimal::Decimal)>,
        rhs: &decimal::Decimal,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_le_rational(
            terms
                .into_iter()
                .map(|(v, d)| (v, number::Rational::from_decimal(&d))),
            number::Rational::from_decimal(rhs),
        )
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`decimal::Decimal`] values.
    pub fn add_ge_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, decimal::Decimal)>,
        rhs: &decimal::Decimal,
    ) -> Result<solver::Row, solver::LpError> {
        self.add_ge_rational(
            terms
                .into_iter()
                .map(|(v, d)| (v, number::Rational::from_decimal(&d))),
            number::Rational::from_decimal(rhs),
        )
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`decimal::Decimal`] values.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, decimal::Decimal)>,
        rhs: &decimal::Decimal,
    ) -> Result<solver::Row, solver::LpError> {
        let rat = number::Rational::from_decimal(rhs);
        self.add_eq_rational(
            terms
                .into_iter()
                .map(|(v, d)| (v, number::Rational::from_decimal(&d))),
            rat,
        )
    }

    /// Sets the linear objective with zero constant offset.
    pub fn set_objective(
        &mut self,
        sense: raw::RawSense,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
    ) -> Result<(), solver::LpError> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets the linear objective with an exact integer constant `offset`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: raw::RawSense,
        terms: impl IntoIterator<Item = (solver::Var, i64)>,
        offset: i64,
    ) -> Result<(), solver::LpError> {
        let summed = sum_lp_terms(self.vars.len(), terms)?;
        self.objective = Some(solver::PendingObjective {
            sense,
            terms: summed,
            offset,
        });

        Ok(())
    }

    /// Finalizes the LP with default [`solver::LpOptions`] and constructs a stateful warm-started
    /// [`solver::LpSolver`].
    pub fn build(self) -> Result<solver::LpSolver, solver::LpError> {
        self.build_with_options(solver::LpOptions::default())
    }

    /// Finalizes the LP with explicit `options` and constructs a stateful warm-started
    /// [`solver::LpSolver`].
    pub fn build_with_options(
        self,
        options: solver::LpOptions,
    ) -> Result<solver::LpSolver, solver::LpError> {
        let Some(solver::PendingObjective {
            sense,
            terms: raw_obj,
            offset,
        }) = self.objective
        else {
            return Err(solver::LpError::NoObjective);
        };

        let (costs_min, offset_min) = sum_costs_min(self.vars.len(), sense, raw_obj, offset)?;

        rebuild::build_solver_from_parts(
            self.vars, self.rows, costs_min, offset_min, sense, options,
        )
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (solver::Var, number::Rational)>,
        lower: Option<number::Rational>,
        upper: Option<number::Rational>,
    ) -> Result<solver::Row, solver::LpError> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            if var.index() >= self.vars.len() {
                return Err(solver::LpError::UnknownVar(var));
            }
            checked.push((var, coeff));
        }
        let scaled = row_scale::scale_rational_row(checked, lower, upper)?;
        let range = scaled_bounds_to_range(scaled.lower, scaled.upper)?;

        self.add_row(scaled.terms, range)
    }
}

pub(crate) fn scaled_bounds_to_range(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<domain::Range, solver::LpError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => Ok(domain::Range::between(lo, hi)?),
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(solver::LpError::CrossedRange),
    }
}

pub(crate) fn sum_lp_terms(
    num_vars: usize,
    terms: impl IntoIterator<Item = (solver::Var, i64)>,
) -> Result<Vec<(u32, i64)>, solver::LpError> {
    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for (var, coeff) in terms {
        if var.index() >= num_vars {
            return Err(solver::LpError::UnknownVar(var));
        }
        if coeff == 0 {
            continue;
        }
        let slot = u32::try_from(var.index()).map_err(|_| solver::LpError::Overflow)?;
        let entry = acc.entry(slot).or_insert(0);
        *entry = entry
            .checked_add(i128::from(coeff))
            .ok_or(solver::LpError::Overflow)?;
    }

    let limit = domain::COEFFICIENT_LIMIT.unsigned_abs();
    let mut out = Vec::with_capacity(acc.len());
    for (slot, total) in acc {
        if total == 0 {
            continue;
        }
        let coeff = i64::try_from(total).map_err(|_| solver::LpError::Overflow)?;
        if coeff.unsigned_abs() > limit {
            return Err(solver::LpError::CoefficientLimitExceeded { coefficient: coeff });
        }
        out.push((slot, coeff));
    }

    Ok(out)
}

pub(crate) fn sum_costs_min(
    num_vars: usize,
    sense: raw::RawSense,
    raw_obj: Vec<(u32, i64)>,
    offset: i64,
) -> Result<(Vec<i64>, i128), solver::LpError> {
    let mut costs_min = vec![0_i64; num_vars];
    for (slot, coeff) in raw_obj {
        let min_coeff = match sense {
            raw::RawSense::Minimize => coeff,
            raw::RawSense::Maximize => coeff.checked_neg().ok_or(solver::LpError::Overflow)?,
        };
        if let Some(c) = usize::try_from(slot)
            .ok()
            .and_then(|i| costs_min.get_mut(i))
        {
            *c = min_coeff;
        }
    }
    let offset_min = match sense {
        raw::RawSense::Minimize => i128::from(offset),
        raw::RawSense::Maximize => -i128::from(offset),
    };

    Ok((costs_min, offset_min))
}

pub(crate) fn range_magnitude(range: simplex_row::Range) -> i64 {
    match range {
        simplex_row::Range::Equal(v)
        | simplex_row::Range::AtLeast(v)
        | simplex_row::Range::AtMost(v) => v.saturating_abs(),
        simplex_row::Range::Between(b) => {
            b.lower().saturating_abs().max(b.upper().saturating_abs())
        }
    }
}
