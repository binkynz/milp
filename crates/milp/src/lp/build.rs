//! Incremental [`lp::Builder`] construction and domain validation helpers.

use std::fmt;

use milp_core::{domain, raw, scale};
use milp_exact::number;

use crate::lp::runner;
use crate::{exact, lp, model};

impl fmt::Debug for lp::Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Builder")
            .field("vars", &self.col_scales.len())
            .field("rows", &self.row_scales.len())
            .finish_non_exhaustive()
    }
}

impl lp::Builder {
    /// Creates an empty LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with explicit [`model::Bounds`] over any [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    pub fn add_var<T: exact::Scalar>(
        &mut self,
        bounds: model::Bounds<T>,
    ) -> Result<lp::Var, lp::Error> {
        let (scaled_bounds, col_scale) =
            exact::scale_column_bounds(bounds, model::VarKind::Continuous).map_err(
                |err| match err {
                    exact::ColumnBoundsError::Bounds(b) => lp::Error::Bounds(b),
                    exact::ColumnBoundsError::Overflow => lp::Error::Overflow,
                },
            )?;
        let lo = endpoint_from_opt(scaled_bounds.lower())?;
        let hi = endpoint_from_opt(scaled_bounds.upper())?;
        let var = self
            .inner
            .add_var(lo, hi)
            .map(lp::Var::from_inner)
            .map_err(lp::Error::from)?;
        self.col_scales.push(col_scale);
        self.scaled_bounds
            .push((scaled_bounds.lower(), scaled_bounds.upper()));

        Ok(var)
    }

    /// Adds a bounded continuous variable `lower <= x <= upper` over any [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    pub fn add_bounded<T: exact::Scalar>(
        &mut self,
        lower: T,
        upper: T,
    ) -> Result<lp::Var, lp::Error> {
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
        let prepared = prepare_lp_int_row(&self.col_scales, terms, range)?;
        self.push_scaled_row(prepared.terms, prepared.range, prepared.row_scale)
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

    /// Sets the linear objective with zero constant offset over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    pub fn set_objective<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
    ) -> Result<(), lp::Error> {
        self.set_objective_with_offset(sense, terms, exact::zero_scalar())
    }

    /// Sets the linear objective with an exact constant `offset` over any [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    pub fn set_objective_with_offset<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        offset: T,
    ) -> Result<(), lp::Error> {
        let prepared = prepare_lp_scalar_objective(&self.col_scales, sense, terms, offset)?;
        let raw_sense = raw_sense_from_model(sense);
        let mapped = prepared.terms.iter().map(|&(v, c)| (v.to_inner(), c));

        self.inner
            .set_objective_with_offset(raw_sense, mapped, prepared.offset)
            .map_err(lp::Error::from)?;
        self.scaled_obj = Some(lp::MirrorObjective {
            sense,
            terms: prepared.terms,
            offset: prepared.offset,
        });
        self.obj_scale = prepared.obj_scale;

        Ok(())
    }

    /// Finalizes the LP and constructs a stateful warm-started [`lp::Solver`].
    pub fn build(self) -> Result<lp::Solver, lp::Error> {
        let inner = self.inner.build()?;
        let obj = self.scaled_obj.unwrap_or_else(|| lp::MirrorObjective {
            sense: model::Sense::Minimize,
            terms: Vec::new(),
            offset: 0,
        });
        let scaling = runner::ScalingState {
            col_scales: self.col_scales,
            row_scales: self.row_scales,
            obj_scale: self.obj_scale,
        };
        let mirror = runner::SolverMirror::new(self.scaled_bounds, self.scaled_rows, obj);

        Ok(lp::Solver::from_parts(inner, scaling, mirror))
    }

    fn add_scalar_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (lp::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<lp::Row, lp::Error> {
        let prepared = prepare_lp_scalar_row(&self.col_scales, terms, lower, upper)?;
        self.push_scaled_row(prepared.terms, prepared.range, prepared.row_scale)
    }

    fn push_scaled_row(
        &mut self,
        terms: Vec<(lp::Var, i64)>,
        range: model::Range,
        row_scale: number::Rational,
    ) -> Result<lp::Row, lp::Error> {
        let domain_range = domain_range_from_model(range)?;
        let mapped = terms.iter().map(|&(v, c)| (v.to_inner(), c));
        let row = self
            .inner
            .add_row(mapped, domain_range)
            .map(lp::Row::from_inner)
            .map_err(lp::Error::from)?;
        self.row_scales.push(row_scale);
        self.scaled_rows.push(lp::MirrorRow { terms, range });

        Ok(row)
    }
}

pub(super) struct PreparedLpRow {
    pub(super) terms: Vec<(lp::Var, i64)>,
    pub(super) range: model::Range,
    pub(super) row_scale: number::Rational,
}

pub(super) struct PreparedLpObjective {
    pub(super) terms: Vec<(lp::Var, i64)>,
    pub(super) offset: i64,
    pub(super) obj_scale: Option<scale::ObjectiveRescale>,
}

pub(super) fn raw_sense_from_model(sense: model::Sense) -> raw::RawSense {
    match sense {
        model::Sense::Minimize => raw::RawSense::Minimize,
        model::Sense::Maximize => raw::RawSense::Maximize,
    }
}

pub(super) fn divide_by_col_scale(
    coeff: exact::Rational,
    col_scale: &number::Rational,
) -> Result<exact::Rational, lp::Error> {
    if col_scale.as_ratio_i128() == Some((1, 1)) {
        return Ok(coeff);
    }

    coeff
        .checked_div(&exact::Rational::from_number(col_scale.clone()))
        .ok_or(lp::Error::Overflow)
}

pub(super) fn prepare_lp_int_row(
    col_scales: &[number::Rational],
    terms: impl IntoIterator<Item = (lp::Var, i64)>,
    range: model::Range,
) -> Result<PreparedLpRow, lp::Error> {
    let raw: Vec<(lp::Var, i64)> = terms.into_iter().collect();
    let mut needs_col_scale = false;
    for &(var, _) in &raw {
        let col_scale = col_scales
            .get(var.index())
            .ok_or(lp::Error::UnknownVar(var))?;
        if col_scale.as_ratio_i128() != Some((1, 1)) {
            needs_col_scale = true;
        }
    }
    if needs_col_scale {
        let rat_terms = raw
            .into_iter()
            .map(|(v, c)| (v, exact::Rational::from(c)))
            .collect();
        let lower = range.lower().map(exact::Rational::from);
        let upper = range.upper().map(exact::Rational::from);

        return scale_lp_rational_row(col_scales, rat_terms, lower, upper);
    }

    Ok(PreparedLpRow {
        terms: raw,
        range,
        row_scale: number::Rational::one(),
    })
}

pub(super) fn prepare_lp_scalar_row<T: exact::Scalar>(
    col_scales: &[number::Rational],
    terms: impl IntoIterator<Item = (lp::Var, T)>,
    lower: Option<T>,
    upper: Option<T>,
) -> Result<PreparedLpRow, lp::Error> {
    match exact::collect_scalar_row(terms, lower, upper) {
        exact::ScalarRow::Int {
            terms,
            lower,
            upper,
        } => {
            let range = scaled_bounds_to_model_range(lower, upper)?;
            prepare_lp_int_row(col_scales, terms, range)
        }
        exact::ScalarRow::Rational {
            terms,
            lower,
            upper,
        } => scale_lp_rational_row(col_scales, terms, lower, upper),
    }
}

fn scale_lp_rational_row(
    col_scales: &[number::Rational],
    terms: Vec<(lp::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
) -> Result<PreparedLpRow, lp::Error> {
    let mut scaled_in = Vec::with_capacity(terms.len());
    for (var, coeff) in terms {
        let col_scale = col_scales
            .get(var.index())
            .ok_or(lp::Error::UnknownVar(var))?;
        scaled_in.push((var, divide_by_col_scale(coeff, col_scale)?));
    }
    let (scaled, row_scale) = exact::scale_rational_row_with_scale(scaled_in, lower, upper)
        .map_err(|err| match err {
            exact::ScalingError::CrossedRange => lp::Error::CrossedRange,
            exact::ScalingError::Overflow => lp::Error::Overflow,
            exact::ScalingError::CoefficientLimitExceeded { coefficient } => {
                lp::Error::CoefficientLimitExceeded { coefficient }
            }
        })?;
    if scaled.terms.is_empty() {
        return Err(lp::Error::EmptyRow);
    }
    let range = scaled_bounds_to_model_range(scaled.lower, scaled.upper)?;

    Ok(PreparedLpRow {
        terms: scaled.terms,
        range,
        row_scale,
    })
}

fn prepare_lp_scalar_objective<T: exact::Scalar>(
    col_scales: &[number::Rational],
    sense: model::Sense,
    terms: impl IntoIterator<Item = (lp::Var, T)>,
    offset: T,
) -> Result<PreparedLpObjective, lp::Error> {
    match exact::collect_scalar_level(terms, offset) {
        exact::ScalarLevel::Int { terms, offset } => {
            let mut needs_col_scale = false;
            for &(var, _) in &terms {
                let col_scale = col_scales
                    .get(var.index())
                    .ok_or(lp::Error::UnknownVar(var))?;
                if col_scale.as_ratio_i128() != Some((1, 1)) {
                    needs_col_scale = true;
                }
            }
            if needs_col_scale {
                let rat_terms = terms
                    .into_iter()
                    .map(|(v, c)| (v, exact::Rational::from(c)))
                    .collect();

                scale_lp_rational_objective(
                    col_scales,
                    sense,
                    rat_terms,
                    exact::Rational::from(offset),
                )
            } else {
                Ok(PreparedLpObjective {
                    terms,
                    offset,
                    obj_scale: None,
                })
            }
        }
        exact::ScalarLevel::Rational { terms, offset } => {
            scale_lp_rational_objective(col_scales, sense, terms, offset)
        }
    }
}

fn scale_lp_rational_objective(
    col_scales: &[number::Rational],
    sense: model::Sense,
    terms: Vec<(lp::Var, exact::Rational)>,
    offset: exact::Rational,
) -> Result<PreparedLpObjective, lp::Error> {
    let mut scaled_in = Vec::with_capacity(terms.len());
    for (var, coeff) in terms {
        let col_scale = col_scales
            .get(var.index())
            .ok_or(lp::Error::UnknownVar(var))?;
        scaled_in.push((var, divide_by_col_scale(coeff, col_scale)?));
    }
    let scaled = exact::scale_rational_level(scaled_in, offset).map_err(|err| match err {
        exact::ScalingError::CrossedRange => lp::Error::CrossedRange,
        exact::ScalingError::Overflow => lp::Error::Overflow,
        exact::ScalingError::CoefficientLimitExceeded { coefficient } => {
            lp::Error::CoefficientLimitExceeded { coefficient }
        }
    })?;
    let identity_scale = scaled.sigma.as_ratio_i128() == Some((1, 1));
    let exact_offset = scaled
        .constant
        .as_i128()
        .and_then(|v| i64::try_from(v).ok());
    match (identity_scale, exact_offset) {
        (true, Some(off)) => Ok(PreparedLpObjective {
            terms: scaled.terms,
            offset: off,
            obj_scale: None,
        }),
        _ => Ok(PreparedLpObjective {
            terms: scaled.terms,
            offset: 0,
            obj_scale: Some(scale::ObjectiveRescale::new(
                raw_sense_from_model(sense),
                scaled.sigma,
                scaled.constant,
            )),
        }),
    }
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
