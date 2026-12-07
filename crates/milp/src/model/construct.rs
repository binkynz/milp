//! Incremental [`model::Builder`] construction helpers.

use std::fmt;
use std::sync::Arc;

use milp_core::model::{column, row as core_row, tie};
use milp_core::{domain, invariant};
use milp_exact::number;

use crate::{exact, lazy, model, solve};

impl fmt::Debug for model::Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Builder")
            .field("vars", &self.vars.len())
            .field("rows", &self.rows.len())
            .field("levels", &self.levels.len())
            .field("ties", &self.ties.len())
            .field("lazy_families", &self.lazy_families.len())
            .finish()
    }
}

impl model::Builder {
    /// Creates an empty model builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a variable with validated [`model::Bounds`] and [`model::VarKind`].
    pub fn add_var<T: exact::Scalar>(
        &mut self,
        bounds: model::Bounds<T>,
        kind: model::VarKind,
    ) -> Result<model::Var, model::BuildError> {
        self.push_var(None, bounds, kind)
    }

    /// Adds a uniquely named variable (used in exported proof files).
    ///
    /// Rejects empty names, duplicate names, whitespace, and non-printable ASCII characters with
    /// [`model::BuildError::InvalidName`].
    pub fn add_named_var<T: exact::Scalar>(
        &mut self,
        name: impl Into<String>,
        bounds: model::Bounds<T>,
        kind: model::VarKind,
    ) -> Result<model::Var, model::BuildError> {
        let name = name.into();
        if name.is_empty() {
            return Err(model::BuildError::InvalidName {
                reason: "name must not be empty",
            });
        }
        if name.chars().any(char::is_whitespace) {
            return Err(model::BuildError::InvalidName {
                reason: "name must not contain whitespace",
            });
        }
        if name
            .chars()
            .any(|c| c.is_control() || !c.is_ascii_graphic())
        {
            return Err(model::BuildError::InvalidName {
                reason: "name must contain only printable ASCII characters",
            });
        }
        if self.used_names.contains(&name) {
            return Err(model::BuildError::InvalidName {
                reason: "variable name must be unique",
            });
        }

        let var = self.push_var(Some(name.clone()), bounds, kind)?;
        self.used_names.insert(name);

        Ok(var)
    }

    /// Adds a binary variable (`VarKind::Integer` on `[0, 1]`).
    pub fn add_binary(&mut self) -> Result<model::Var, model::BuildError> {
        self.add_var(model::Bounds::binary(), model::VarKind::Integer)
    }

    /// Adds an integer variable bounded on `[lower, upper]`.
    pub fn add_integer(&mut self, lower: i64, upper: i64) -> Result<model::Var, model::BuildError> {
        self.add_var(
            model::Bounds::between(lower, upper)?,
            model::VarKind::Integer,
        )
    }

    /// Adds a non-negative integer variable on `[0, +infinity)`.
    pub fn add_nonnegative_integer(&mut self) -> Result<model::Var, model::BuildError> {
        self.add_var(model::Bounds::nonnegative(), model::VarKind::Integer)
    }

    /// Adds an unbounded free integer variable on `(-infinity, +infinity)`.
    pub fn add_free_integer(&mut self) -> Result<model::Var, model::BuildError> {
        self.add_var(model::Bounds::free(), model::VarKind::Integer)
    }

    /// Adds a continuous variable bounded on `[lower, upper]` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    pub fn add_continuous<T: exact::Scalar>(
        &mut self,
        lower: T,
        upper: T,
    ) -> Result<model::Var, model::BuildError> {
        self.add_var(
            model::Bounds::between(lower, upper)?,
            model::VarKind::Continuous,
        )
    }

    /// Adds a non-negative continuous variable on `[0, +infinity)`.
    pub fn add_nonnegative_continuous(&mut self) -> Result<model::Var, model::BuildError> {
        self.add_var(model::Bounds::nonnegative(), model::VarKind::Continuous)
    }

    /// Adds an unbounded free continuous variable on `(-infinity, +infinity)`.
    pub fn add_free_continuous(&mut self) -> Result<model::Var, model::BuildError> {
        self.add_var(model::Bounds::free(), model::VarKind::Continuous)
    }

    /// Adds a ranged linear constraint `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        range: model::Range,
    ) -> Result<model::Constraint, model::BuildError> {
        let raw: Vec<(model::Var, i64)> = terms.into_iter().collect();
        let mut needs_col_scale = false;
        for &(var, _) in &raw {
            let info = self.var_info(var)?;
            if info.col_scale.as_ratio_i128() != Some((1, 1)) {
                needs_col_scale = true;
            }
        }
        if needs_col_scale {
            let rat_terms = raw.into_iter().map(|(v, c)| (v, exact::Rational::from(c)));
            let lower = range.lower().map(exact::Rational::from);
            let upper = range.upper().map(exact::Rational::from);
            return self.add_scaled_rational_row(rat_terms, lower, upper);
        }

        let summed = self.sum_terms(raw)?;
        let domain_range = range.to_domain().ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::row_range",
            )))
        })?;

        self.push_row(summed, domain_range, None, number::Rational::one())
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime `i64` integers.
    pub fn add_le<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scalar_row(terms, None, Some(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime `i64` integers.
    pub fn add_ge<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scalar_row(terms, Some(rhs), None)
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs` over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime `i64` integers.
    pub fn add_eq<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        rhs: T,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scalar_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds a two-sided ranged linear constraint `lower <= sum(a_i * x_i) <= upper` over any
    /// [`exact::Scalar`] (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fractional values are losslessly cleared to minimal coprime `i64` integers.
    pub fn add_range<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        lower: T,
        upper: T,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scalar_row(terms, Some(lower), Some(upper))
    }

    /// Adds a general indicator constraint: when `literal == active_on`, enforce `constraint`
    /// (`Le`, `Ge`, `Eq`, or `Range`) over any [`exact::Scalar`] (`i64`, [`exact::Rational`], or
    /// [`exact::Decimal`]).
    ///
    /// Requires `literal` to be a binary integer variable (`[0, 1]`), not appearing in `terms`,
    /// and every term in `terms` to have finite bounds in the direction needed to compute an exact
    /// big-M linearization. Fractional denominators are losslessly cleared to coprime integer
    /// inequalities before computing big-M linearizations. Returns the created
    /// [`model::Constraint`] handles (one for `Le`/`Ge`, two for `Eq`/`Range`).
    pub fn add_indicator<T: exact::Scalar>(
        &mut self,
        literal: model::Var,
        active_on: model::ActiveOn,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        constraint: model::LinearRange<T>,
    ) -> Result<Vec<model::Constraint>, model::BuildError> {
        let inequalities = match exact::collect_scalar_indicator(terms, constraint) {
            exact::ScalarIndicator::Int { terms, constraint } => {
                let summed = self.sum_terms(terms)?;
                let mut needs_col_scale = false;
                for &(id, _) in &summed {
                    let info = self.var_info(model::Var::from_column(id))?;
                    if info.col_scale.as_ratio_i128() != Some((1, 1)) {
                        needs_col_scale = true;
                        break;
                    }
                }
                if needs_col_scale {
                    let mut scaled_terms = Vec::with_capacity(summed.len());
                    for (id, c) in summed {
                        let var = model::Var::from_column(id);
                        let info = self.var_info(var)?;
                        let coeff =
                            Self::divide_by_col_scale(exact::Rational::from(c), &info.col_scale)?;
                        scaled_terms.push((var, coeff));
                    }
                    let rat_constraint = match constraint {
                        model::LinearRange::Le(v) => {
                            model::LinearRange::Le(exact::Rational::from(v))
                        }
                        model::LinearRange::Ge(v) => {
                            model::LinearRange::Ge(exact::Rational::from(v))
                        }
                        model::LinearRange::Eq(v) => {
                            model::LinearRange::Eq(exact::Rational::from(v))
                        }
                        model::LinearRange::Range { lower, upper } => {
                            if lower > upper {
                                return Err(model::BoundsError::Crossed { lower, upper }.into());
                            }
                            model::LinearRange::Range {
                                lower: exact::Rational::from(lower),
                                upper: exact::Rational::from(upper),
                            }
                        }
                    };
                    Self::rational_indicator_inequalities(scaled_terms, rat_constraint)?
                } else {
                    let int_terms: Vec<(model::Var, i64)> = summed
                        .into_iter()
                        .map(|(id, c)| (model::Var::from_column(id), c))
                        .collect();
                    Self::int_indicator_inequalities(int_terms, constraint)?
                }
            }
            exact::ScalarIndicator::Rational { terms, constraint } => {
                let mut checked = Vec::with_capacity(terms.len());
                for (var, coeff) in terms {
                    let info = self.var_info(var)?;
                    let scaled_coeff = Self::divide_by_col_scale(coeff, &info.col_scale)?;
                    checked.push((var, scaled_coeff));
                }
                Self::rational_indicator_inequalities(checked, constraint)?
            }
        };

        self.push_indicator_inequalities(literal, active_on, inequalities)
    }

    /// Sets a single objective with zero offset over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fails with [`model::BuildError::ObjectiveAlreadySet`] if called more than once or after
    /// [`model::Builder::add_level`].
    pub fn set_objective<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, T)>,
    ) -> Result<model::LevelId, model::BuildError> {
        self.set_objective_with_offset(sense, terms, exact::zero_scalar())
    }

    /// Sets a single objective with an exact constant offset over any [`exact::Scalar`] (`i64`,
    /// [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Losslessly scales fractional objective terms into coprime integer coordinates and preserves
    /// exact rescaling metadata. Fails with [`model::BuildError::ObjectiveAlreadySet`] if called
    /// more than once or after [`model::Builder::add_level`].
    pub fn set_objective_with_offset<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        offset: T,
    ) -> Result<model::LevelId, model::BuildError> {
        if self.single_objective == model::ObjectiveRegistration::Single || !self.levels.is_empty()
        {
            return Err(model::BuildError::ObjectiveAlreadySet);
        }
        let id = self.push_level_scalar(sense, terms, offset, model::HoldRule::Exact)?;
        self.single_objective = model::ObjectiveRegistration::Single;

        Ok(id)
    }

    /// Appends a lexicographic objective level in priority order over any [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Losslessly scales fractional objective terms into coprime integer coordinates and preserves
    /// exact rescaling metadata so solved objectives, dual bounds, and hold tolerances stay exact
    /// in original units. Fails with [`model::BuildError::ObjectiveAlreadySet`] if
    /// [`model::Builder::set_objective`] was already used.
    pub fn add_level<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        offset: T,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        if self.single_objective == model::ObjectiveRegistration::Single {
            return Err(model::BuildError::ObjectiveAlreadySet);
        }

        self.push_level_scalar(sense, terms, offset, hold)
    }

    /// Appends a single-variable deterministic tie-break coordinate.
    ///
    /// Requires `var` to be a bounded integer variable.
    pub fn add_tie_break(
        &mut self,
        var: model::Var,
        direction: model::TieDirection,
    ) -> Result<(), model::BuildError> {
        self.add_tie_coordinate([(var, 1)], direction)
    }

    /// Appends a linear deterministic tie-break coordinate over bounded integer variables.
    ///
    /// Fails with [`model::BuildError::InvalidTieBreak`] if any variable is continuous or has a free bound.
    pub fn add_tie_coordinate(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        direction: model::TieDirection,
    ) -> Result<(), model::BuildError> {
        let summed = self.sum_terms(terms)?;
        if summed.is_empty() {
            return Err(model::BuildError::InvalidTieBreak {
                reason: "tie-break coordinate must contain at least one non-zero term",
            });
        }
        for &(col, _) in &summed {
            let info = self.var_info(model::Var::from_column(col))?;
            if info.kind != model::VarKind::Integer {
                return Err(model::BuildError::InvalidTieBreak {
                    reason: "tie-break coordinates may only reference integer variables",
                });
            }
            if info.bounds.lower().is_none() || info.bounds.upper().is_none() {
                return Err(model::BuildError::InvalidTieBreak {
                    reason: "tie-break coordinates require finite bounds on every variable",
                });
            }
        }

        let coord = tie::Coordinate::new(self.next_tie_coord);
        self.next_tie_coord =
            self.next_tie_coord
                .checked_add(1)
                .ok_or(model::BuildError::TooManyItems {
                    kind: "tie coordinates",
                })?;
        for (col, coeff) in summed {
            let scaled = match direction {
                model::TieDirection::Maximize => coeff,
                model::TieDirection::Minimize => {
                    coeff.checked_neg().ok_or(model::BuildError::Overflow)?
                }
            };
            self.ties.push(tie::Entry::new(coord, col, scaled));
        }

        Ok(())
    }

    /// Registers a deterministic lazy constraint family.
    ///
    /// Validated in full at [`model::Builder::build`]: all `support()` and `owned()` variables must be
    /// known integer variables and `support()` must be disjoint from `owned()`.
    pub fn add_lazy_family<F: lazy::LazyFamily + 'static>(
        &mut self,
        family: F,
    ) -> Result<(), model::BuildError> {
        self.lazy_families.push(model::PendingLazy {
            family: Arc::new(family),
        });

        Ok(())
    }

    fn push_indicator_inequalities(
        &mut self,
        literal: model::Var,
        active_on: model::ActiveOn,
        inequalities: Vec<IndicatorInequality>,
    ) -> Result<Vec<model::Constraint>, model::BuildError> {
        let mut prepared = Vec::with_capacity(inequalities.len());
        for ineq in inequalities {
            prepared.push(self.prepare_indicator(
                literal,
                active_on,
                &ineq.terms,
                ineq.rhs,
                ineq.row_scale,
            )?);
        }
        let extra = prepared.len().saturating_sub(1);
        if u32::try_from(self.rows.len().saturating_add(extra)).is_err() {
            return Err(model::BuildError::TooManyItems {
                kind: "constraints",
            });
        }

        let mut handles = Vec::with_capacity(prepared.len());
        for row in prepared {
            handles.push(self.push_row(row.terms, row.range, row.indicator, row.row_scale)?);
        }

        Ok(handles)
    }

    fn int_indicator_inequalities(
        terms: Vec<(model::Var, i64)>,
        constraint: model::LinearRange<i64>,
    ) -> Result<Vec<IndicatorInequality>, model::BuildError> {
        let one = number::Rational::one();
        match constraint {
            model::LinearRange::Le(upper) => Ok(vec![IndicatorInequality {
                terms,
                rhs: upper,
                row_scale: one,
            }]),
            model::LinearRange::Ge(lower) => Ok(vec![Self::negate_inequality(terms, lower, one)?]),
            model::LinearRange::Eq(rhs) => {
                let ge = Self::negate_inequality(terms.clone(), rhs, one.clone())?;
                Ok(vec![
                    IndicatorInequality {
                        terms,
                        rhs,
                        row_scale: one,
                    },
                    ge,
                ])
            }
            model::LinearRange::Range { lower, upper } => {
                if lower > upper {
                    return Err(model::BoundsError::Crossed { lower, upper }.into());
                }
                let ge = Self::negate_inequality(terms.clone(), lower, one.clone())?;
                Ok(vec![
                    IndicatorInequality {
                        terms,
                        rhs: upper,
                        row_scale: one,
                    },
                    ge,
                ])
            }
        }
    }

    fn rational_indicator_inequalities(
        terms: Vec<(model::Var, exact::Rational)>,
        constraint: model::LinearRange<exact::Rational>,
    ) -> Result<Vec<IndicatorInequality>, model::BuildError> {
        match constraint {
            model::LinearRange::Le(upper) => Ok(vec![Self::scale_rational_le(terms, upper)?]),
            model::LinearRange::Ge(lower) => Ok(vec![Self::scale_rational_ge(terms, lower)?]),
            model::LinearRange::Eq(rhs) => {
                let le = Self::scale_rational_le(terms.clone(), rhs.clone())?;
                let ge = Self::scale_rational_ge(terms, rhs)?;
                Ok(vec![le, ge])
            }
            model::LinearRange::Range { lower, upper } => {
                if lower > upper {
                    return Err(exact::ScalingError::CrossedRange.into());
                }
                let le = Self::scale_rational_le(terms.clone(), upper)?;
                let ge = Self::scale_rational_ge(terms, lower)?;
                Ok(vec![le, ge])
            }
        }
    }

    fn negate_inequality(
        terms: Vec<(model::Var, i64)>,
        rhs: i64,
        row_scale: number::Rational,
    ) -> Result<IndicatorInequality, model::BuildError> {
        let neg_rhs = rhs.checked_neg().ok_or(model::BuildError::Overflow)?;
        let neg_terms = terms
            .into_iter()
            .map(|(v, c)| {
                Self::check_coefficient(c)?;
                let neg = c.checked_neg().ok_or(model::BuildError::Overflow)?;
                Ok((v, neg))
            })
            .collect::<Result<Vec<_>, model::BuildError>>()?;

        Ok(IndicatorInequality {
            terms: neg_terms,
            rhs: neg_rhs,
            row_scale,
        })
    }

    fn prepare_indicator(
        &self,
        literal: model::Var,
        active_on: model::ActiveOn,
        terms: &[(model::Var, i64)],
        rhs_val: i64,
        row_scale: number::Rational,
    ) -> Result<model::PendingRow, model::BuildError> {
        let lit_var = self.var_info(literal)?;
        let is_binary = lit_var.kind == model::VarKind::Integer
            && lit_var.bounds.lower() == Some(0)
            && lit_var.bounds.upper() == Some(1);
        if !is_binary {
            return Err(model::BuildError::InvalidIndicator {
                reason: "indicator literal must be an integer variable on [0, 1]",
            });
        }
        if terms.iter().any(|&(v, _)| v == literal) {
            return Err(model::BuildError::InvalidIndicator {
                reason: "indicator literal must not appear in the implied constraint",
            });
        }

        let mut max_activity: i128 = 0;
        for &(var, coeff) in terms {
            let info = self.var_info(var)?;
            Self::check_coefficient(coeff)?;
            let bound = match coeff > 0 {
                true => info.bounds.upper(),
                false => info.bounds.lower(),
            };
            let Some(bound) = bound else {
                return Err(model::BuildError::InvalidIndicator {
                    reason: "indicator implied constraint requires finite bounds on active side",
                });
            };
            let term = i128::from(coeff)
                .checked_mul(i128::from(bound))
                .ok_or(model::BuildError::Overflow)?;
            max_activity = max_activity
                .checked_add(term)
                .ok_or(model::BuildError::Overflow)?;
        }

        let rhs = i128::from(rhs_val);
        let slack = max_activity
            .checked_sub(rhs)
            .ok_or(model::BuildError::Overflow)?;
        if slack <= 0 {
            let mapped: Vec<(column::Id, i64)> =
                terms.iter().map(|&(v, c)| (v.to_column(), c)).collect();
            for &(_, coeff) in &mapped {
                Self::check_coefficient(coeff)?;
            }
            return Ok(model::PendingRow {
                terms: mapped,
                range: domain::Range::AtMost(rhs_val),
                indicator: None,
                row_scale,
            });
        }

        let slack_i64 = i64::try_from(slack).map_err(|_| model::BuildError::Overflow)?;
        let (summed, range, indicator) = match active_on {
            model::ActiveOn::One => {
                let upper_i64 =
                    i64::try_from(max_activity).map_err(|_| model::BuildError::Overflow)?;
                let mut combined: Vec<(model::Var, i64)> = terms.to_vec();
                combined.push((literal, slack_i64));
                let summed = self.sum_terms(combined)?;
                let native = match terms {
                    [(forced, 1)] if rhs_val == 0 => {
                        let info = self.var_info(*forced)?;
                        info.bounds
                            .lower()
                            .and(info.bounds.upper())
                            .filter(|&u| u > 0 && u == upper_i64)
                            .map(|_| model::NativeIndicator {
                                literal: literal.to_column(),
                                forced: forced.to_column(),
                            })
                    }
                    _ => None,
                };
                (summed, domain::Range::AtMost(upper_i64), native)
            }
            model::ActiveOn::Zero => {
                let neg_slack = slack_i64.checked_neg().ok_or(model::BuildError::Overflow)?;
                let mut combined: Vec<(model::Var, i64)> = terms.to_vec();
                combined.push((literal, neg_slack));
                let summed = self.sum_terms(combined)?;
                (summed, domain::Range::AtMost(rhs_val), None)
            }
        };
        for &(_, coeff) in &summed {
            Self::check_coefficient(coeff)?;
        }

        Ok(model::PendingRow {
            terms: summed,
            range,
            indicator,
            row_scale,
        })
    }

    fn scale_rational_le(
        terms: Vec<(model::Var, exact::Rational)>,
        upper: exact::Rational,
    ) -> Result<IndicatorInequality, model::BuildError> {
        let (scaled, row_scale) = exact::scale_rational_row_with_scale(terms, None, Some(upper))?;
        let rhs = scaled.upper.ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::indicator_le_range",
            )))
        })?;

        Ok(IndicatorInequality {
            terms: scaled.terms,
            rhs,
            row_scale,
        })
    }

    fn scale_rational_ge(
        terms: Vec<(model::Var, exact::Rational)>,
        lower: exact::Rational,
    ) -> Result<IndicatorInequality, model::BuildError> {
        let (scaled, row_scale) = exact::scale_rational_row_with_scale(terms, Some(lower), None)?;
        let rhs_lo = scaled.lower.ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::indicator_ge_range",
            )))
        })?;

        Self::negate_inequality(scaled.terms, rhs_lo, row_scale)
    }

    fn add_scalar_row<T: exact::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        lower: Option<T>,
        upper: Option<T>,
    ) -> Result<model::Constraint, model::BuildError> {
        match exact::collect_scalar_row(terms, lower, upper) {
            exact::ScalarRow::Int {
                terms,
                lower,
                upper,
            } => {
                let range = match (lower, upper) {
                    (Some(lo), Some(hi)) => model::Range::between(lo, hi)?,
                    (Some(lo), None) => model::Range::at_least(lo),
                    (None, Some(hi)) => model::Range::at_most(hi),
                    (None, None) => {
                        return Err(model::BuildError::Invariant(solve::InvariantError::new(
                            invariant::Error::new(&"milp::model::int_row_range"),
                        )));
                    }
                };

                self.add_row(terms, range)
            }
            exact::ScalarRow::Rational {
                terms,
                lower,
                upper,
            } => self.add_scaled_rational_row(terms, lower, upper),
        }
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<model::Constraint, model::BuildError> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            let info = self.var_info(var)?;
            let scaled_coeff = Self::divide_by_col_scale(coeff, &info.col_scale)?;
            checked.push((var, scaled_coeff));
        }
        let (scaled, row_scale) = exact::scale_rational_row_with_scale(checked, lower, upper)?;
        let range = match (scaled.lower, scaled.upper) {
            (Some(lo), Some(hi)) => model::Range::between(lo, hi)?,
            (Some(lo), None) => model::Range::at_least(lo),
            (None, Some(hi)) => model::Range::at_most(hi),
            (None, None) => {
                return Err(model::BuildError::Invariant(solve::InvariantError::new(
                    invariant::Error::new(&"milp::model::scaled_row_range"),
                )));
            }
        };
        let domain_range = range.to_domain().ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::scaled_row_domain",
            )))
        })?;
        let mapped: Vec<(column::Id, i64)> = scaled
            .terms
            .into_iter()
            .map(|(v, c)| (v.to_column(), c))
            .collect();

        self.push_row(mapped, domain_range, None, row_scale)
    }

    fn push_var<T: exact::Scalar>(
        &mut self,
        name: Option<String>,
        bounds: model::Bounds<T>,
        kind: model::VarKind,
    ) -> Result<model::Var, model::BuildError> {
        let (scaled_bounds, col_scale) =
            exact::scale_column_bounds(bounds, kind).map_err(|err| match err {
                exact::ColumnBoundsError::Bounds(b) => model::BuildError::Bounds(b),
                exact::ColumnBoundsError::Overflow => {
                    model::BuildError::Scaling(exact::ScalingError::Overflow)
                }
            })?;
        let slot = u32::try_from(self.vars.len())
            .map_err(|_| model::BuildError::TooManyItems { kind: "variables" })?;
        self.vars.push(model::PendingVar {
            bounds: scaled_bounds,
            kind,
            col_scale,
            name,
        });

        Ok(model::Var::from_slot(slot))
    }

    fn push_row(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        indicator: Option<model::NativeIndicator>,
        row_scale: number::Rational,
    ) -> Result<model::Constraint, model::BuildError> {
        for &(_, coeff) in &terms {
            Self::check_coefficient(coeff)?;
        }
        let slot = u32::try_from(self.rows.len()).map_err(|_| model::BuildError::TooManyItems {
            kind: "constraints",
        })?;
        self.rows.push(model::PendingRow {
            terms,
            range,
            indicator,
            row_scale,
        });

        Ok(model::Constraint::from_slot(slot))
    }

    fn push_level_scalar<T: exact::Scalar>(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, T)>,
        offset: T,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        match exact::collect_scalar_level(terms, offset) {
            exact::ScalarLevel::Int { terms, offset } => {
                let mut needs_col_scale = false;
                for &(var, _) in &terms {
                    let info = self.var_info(var)?;
                    if info.col_scale.as_ratio_i128() != Some((1, 1)) {
                        needs_col_scale = true;
                    }
                }
                if needs_col_scale {
                    let rat_terms = terms
                        .into_iter()
                        .map(|(v, c)| (v, exact::Rational::from(c)))
                        .collect();
                    self.push_rational_level(sense, rat_terms, exact::Rational::from(offset), hold)
                } else {
                    self.push_level(sense, terms, offset, hold)
                }
            }
            exact::ScalarLevel::Rational { terms, offset } => {
                self.push_rational_level(sense, terms, offset, hold)
            }
        }
    }

    fn push_rational_level(
        &mut self,
        sense: model::Sense,
        terms: Vec<(model::Var, exact::Rational)>,
        offset: exact::Rational,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        let mut checked = Vec::with_capacity(terms.len());
        for (var, coeff) in terms {
            let info = self.var_info(var)?;
            let scaled_coeff = Self::divide_by_col_scale(coeff, &info.col_scale)?;
            checked.push((var, scaled_coeff));
        }

        let scaled = exact::scale_rational_level(checked, offset)?;
        let mapped: Vec<(column::Id, i64)> = scaled
            .terms
            .into_iter()
            .map(|(v, c)| (v.to_column(), c))
            .collect();
        for &(_, coeff) in &mapped {
            Self::check_coefficient(coeff)?;
        }

        let slot =
            u32::try_from(self.levels.len()).map_err(|_| model::BuildError::TooManyItems {
                kind: "objective levels",
            })?;
        let identity_scale = scaled.sigma == number::Rational::one();
        let exact_offset = scaled
            .constant
            .as_i128()
            .and_then(|v| i64::try_from(v).ok());
        let (offset_i64, scale) = match (identity_scale, exact_offset) {
            (true, Some(off)) => (off, None),
            _ => (
                0,
                Some(model::LevelScale {
                    sigma: scaled.sigma,
                    constant: scaled.constant,
                }),
            ),
        };

        self.levels.push(model::PendingLevel {
            sense,
            terms: mapped,
            offset: offset_i64,
            scale,
            hold,
        });

        Ok(model::LevelId::from_slot(slot))
    }

    fn push_level(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        offset: i64,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        let summed = self.sum_terms(terms)?;
        for &(_, coeff) in &summed {
            Self::check_coefficient(coeff)?;
        }
        let slot =
            u32::try_from(self.levels.len()).map_err(|_| model::BuildError::TooManyItems {
                kind: "objective levels",
            })?;
        self.levels.push(model::PendingLevel {
            sense,
            terms: summed,
            offset,
            scale: None,
            hold,
        });

        Ok(model::LevelId::from_slot(slot))
    }

    fn check_coefficient(coefficient: i64) -> Result<(), model::BuildError> {
        if coefficient.unsigned_abs() > domain::COEFFICIENT_LIMIT.unsigned_abs() {
            return Err(model::BuildError::CoefficientLimitExceeded { coefficient });
        }

        Ok(())
    }

    fn divide_by_col_scale(
        coeff: exact::Rational,
        col_scale: &number::Rational,
    ) -> Result<exact::Rational, model::BuildError> {
        if col_scale.as_ratio_i128() == Some((1, 1)) {
            return Ok(coeff);
        }

        coeff
            .checked_div(&exact::Rational::from_number(col_scale.clone()))
            .ok_or(model::BuildError::Overflow)
    }

    fn var_info(&self, var: model::Var) -> Result<&model::PendingVar, model::BuildError> {
        self.vars
            .get(var.index())
            .ok_or(model::BuildError::UnknownVar(var))
    }

    fn sum_terms(
        &self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
    ) -> Result<Vec<(column::Id, i64)>, model::BuildError> {
        let mut raw = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            raw.push((var.to_column(), i128::from(coeff)));
        }
        let summed = core_row::Sum::new(raw).ok_or(model::BuildError::Overflow)?;

        Ok(summed.into_terms())
    }
}

struct IndicatorInequality {
    terms: Vec<(model::Var, i64)>,
    rhs: i64,
    row_scale: number::Rational,
}
