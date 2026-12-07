//! Incremental [`lp::Builder`] construction and domain validation helpers.

use std::fmt;

use milp_core::{domain, raw};

use crate::{exact, lp, model};

impl fmt::Debug for lp::Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Builder").finish_non_exhaustive()
    }
}

impl lp::Builder {
    /// Creates an empty LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with explicit [`model::Bounds`].
    pub fn add_var(&mut self, bounds: model::Bounds) -> Result<lp::Var, lp::Error> {
        let lo = endpoint_from_opt(bounds.lower())?;
        let hi = endpoint_from_opt(bounds.upper())?;
        let var = self
            .inner
            .add_var(lo, hi)
            .map(lp::Var::from_inner)
            .map_err(lp::Error::from)?;
        self.num_vars = self.num_vars.saturating_add(1);

        Ok(var)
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

    /// Adds `sum(a_i * x_i) <= rhs` over any [`exact::Scalar`] (`i64`, [`exact::Rational`], or
    /// [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, None, Some(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs` over any [`exact::Scalar`] (`i64`, [`exact::Rational`], or
    /// [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(rhs), None)
    }

    /// Adds `sum(a_i * x_i) == rhs` over any [`exact::Scalar`] (`i64`, [`exact::Rational`], or
    /// [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        rhs: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds `lower <= sum(a_i * x_i) <= upper` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime integers.
    pub fn add_range<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<lp::Row, lp::Error> {
        self.add_scalar_row(terms, Some(lower), Some(upper))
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

    fn add_scalar_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::Error> {
        let (terms, range) = prepare_lp_scalar_row(self.num_vars, terms, lower, upper)?;
        self.add_row(terms, range)
    }
}

pub(super) fn prepare_lp_scalar_row<T: exact::Scalar>(
    num_vars: usize,
    terms: impl IntoIterator<Item = (lp::Var, T)>,
    lower: Option<T>,
    upper: Option<T>,
) -> Result<(Vec<(lp::Var, i64)>, model::Range), lp::Error> {
    match exact::collect_scalar_row(terms, lower, upper) {
        exact::ScalarRow::Int {
            terms,
            lower,
            upper,
        } => {
            let range = scaled_bounds_to_model_range(lower, upper)?;
            Ok((terms, range))
        }
        exact::ScalarRow::Rational {
            terms,
            lower,
            upper,
        } => scale_lp_rational_row(num_vars, terms, lower, upper),
    }
}

fn scale_lp_rational_row(
    num_vars: usize,
    terms: Vec<(lp::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
) -> Result<(Vec<(lp::Var, i64)>, model::Range), lp::Error> {
    for &(var, _) in &terms {
        if var.index() >= num_vars {
            return Err(lp::Error::UnknownVar(var));
        }
    }
    let scaled = exact::scale_rational_row(terms, lower, upper).map_err(|err| match err {
        exact::ScalingError::CrossedRange => lp::Error::CrossedRange,
        exact::ScalingError::Overflow => lp::Error::Overflow,
        exact::ScalingError::CoefficientLimitExceeded { coefficient } => {
            lp::Error::CoefficientLimitExceeded { coefficient }
        }
    })?;
    let range = scaled_bounds_to_model_range(scaled.lower, scaled.upper)?;

    Ok((scaled.terms, range))
}

pub(super) fn scaled_bounds_to_model_range(
    lower: Option<i64>,
    upper: Option<i64>,
) -> Result<model::Range, lp::Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Range::between(lo, hi).map_err(lp::Error::from),
        (Some(lo), None) => Ok(model::Range::at_least(lo)),
        (None, Some(hi)) => Ok(model::Range::at_most(hi)),
        (None, None) => Err(lp::Error::CrossedRange),
    }
}

pub(super) fn endpoint_from_opt(value: Option<i64>) -> Result<domain::Endpoint, lp::Error> {
    match value {
        Some(v) => domain::Endpoint::finite_checked(v)
            .map_err(|_| lp::Error::Bounds(model::BoundsError::LimitExceeded { bound: v })),
        None => Ok(domain::Endpoint::Free),
    }
}

pub(super) fn domain_range_from_model(range: model::Range) -> Result<domain::Range, lp::Error> {
    match (range.lower(), range.upper()) {
        (Some(lo), Some(hi)) if lo == hi => Ok(domain::Range::Equal(lo)),
        (Some(lo), Some(hi)) => domain::Range::between(lo, hi).map_err(|_| lp::Error::CrossedRange),
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(lp::Error::CrossedRange),
    }
}
