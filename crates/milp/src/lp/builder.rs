//! Incremental builder for a stateful warm-started [`super::Solver`].

use std::fmt;

use milp_core::{domain, raw};
use milp_lp::solver as lp_solver;

use crate::{exact, lp, model};

/// Incremental builder for a stateful warm-started [`lp::Solver`].
#[derive(Default)]
pub struct Builder {
    inner: lp_solver::LpBuilder,
}

impl fmt::Debug for Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Builder").finish_non_exhaustive()
    }
}

impl Builder {
    /// Creates an empty LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with explicit [`model::Bounds`].
    pub fn add_var(&mut self, bounds: model::Bounds) -> Result<lp::Var, lp::Error> {
        let lo = endpoint_from_opt(bounds.lower())?;
        let hi = endpoint_from_opt(bounds.upper())?;

        self.inner
            .add_var(lo, hi)
            .map(lp::Var::from_inner)
            .map_err(lp::Error::from)
    }

    /// Adds a bounded continuous variable `lower <= x <= upper`.
    pub fn add_bounded(&mut self, lower: i64, upper: i64) -> Result<lp::Var, lp::Error> {
        let bounds = model::Bounds::between(lower, upper)?;
        self.add_var(bounds)
    }

    /// Adds a non-negative continuous variable `x >= 0`.
    pub fn add_nonnegative(&mut self) -> Result<lp::Var, lp::Error> {
        self.add_var(model::Bounds::nonnegative())
    }

    /// Adds a free continuous variable `-inf < x < +inf`.
    pub fn add_free(&mut self) -> Result<lp::Var, lp::Error> {
        self.add_var(model::Bounds::free())
    }

    /// Adds a ranged linear constraint `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        range: model::Range,
    ) -> Result<lp::Row, lp::Error> {
        let domain_range = domain_range_from_model(range)?;
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .add_row(mapped, domain_range)
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Adds `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Adds `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        rhs: i64,
    ) -> Result<lp::Row, lp::Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Adds `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<lp::Row, lp::Error> {
        let range = model::Range::between(lower, upper)?;
        self.add_row(terms, range)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_le_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_ge_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<lp::Row, lp::Error> {
        self.inner
            .add_eq_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Decimal`] values.
    pub fn add_le_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<lp::Row, lp::Error> {
        self.add_le_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Decimal`] values.
    pub fn add_ge_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<lp::Row, lp::Error> {
        self.add_ge_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Decimal`] values.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<lp::Row, lp::Error> {
        self.add_eq_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Sets the linear objective with zero constant offset.
    pub fn set_objective(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
    ) -> Result<(), lp::Error> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets the linear objective with exact integer constant `offset`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, i64)>,
        offset: i64,
    ) -> Result<(), lp::Error> {
        let raw_sense = match sense {
            model::Sense::Minimize => raw::RawSense::Minimize,
            model::Sense::Maximize => raw::RawSense::Maximize,
        };
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .set_objective_with_offset(raw_sense, mapped, offset)
            .map_err(lp::Error::from)
    }

    /// Finalizes the LP and constructs a stateful warm-started [`lp::Solver`].
    pub fn build(self) -> Result<lp::Solver, lp::Error> {
        Ok(lp::Solver::from_inner(self.inner.build()?))
    }
}

pub(crate) fn endpoint_from_opt(value: Option<i64>) -> Result<domain::Endpoint, lp::Error> {
    match value {
        Some(v) => domain::Endpoint::finite_checked(v)
            .map_err(|_| lp::Error::Bounds(model::BoundsError::LimitExceeded { bound: v })),
        None => Ok(domain::Endpoint::Free),
    }
}

pub(crate) fn domain_range_from_model(range: model::Range) -> Result<domain::Range, lp::Error> {
    match (range.lower(), range.upper()) {
        (Some(lo), Some(hi)) if lo == hi => Ok(domain::Range::Equal(lo)),
        (Some(lo), Some(hi)) => domain::Range::between(lo, hi).map_err(|_| lp::Error::CrossedRange),
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(lp::Error::CrossedRange),
    }
}
