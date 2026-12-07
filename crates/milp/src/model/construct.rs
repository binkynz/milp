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
    pub fn add_var(
        &mut self,
        bounds: model::Bounds,
        kind: model::VarKind,
    ) -> Result<model::Var, model::BuildError> {
        self.push_var(None, bounds, kind)
    }

    /// Adds a uniquely named variable (used in exported proof files).
    ///
    /// Rejects empty names, duplicate names, whitespace, and non-printable ASCII characters with
    /// [`model::BuildError::InvalidName`].
    pub fn add_named_var(
        &mut self,
        name: impl Into<String>,
        bounds: model::Bounds,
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
        if !self.used_names.insert(name.clone()) {
            return Err(model::BuildError::InvalidName {
                reason: "variable name must be unique",
            });
        }

        self.push_var(Some(name), bounds, kind)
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

    /// Adds a continuous variable bounded on `[lower, upper]`.
    pub fn add_continuous(
        &mut self,
        lower: i64,
        upper: i64,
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
        let summed = self.sum_terms(terms)?;
        let domain_range = range.to_domain().ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::row_range",
            )))
        })?;

        self.push_row(summed, domain_range, None)
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        rhs: i64,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        rhs: i64,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        rhs: i64,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Adds a two-sided ranged linear constraint `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_row(terms, model::Range::between(lower, upper)?)
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds a ranged constraint `lower <= sum(a_i * x_i) <= upper` over exact [`exact::Rational`]
    /// values by losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_range_rational(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        lower: exact::Rational,
        upper: exact::Rational,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_scaled_rational_row(terms, Some(lower), Some(upper))
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_le_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_le_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_ge_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_ge_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs` over exact [`exact::Decimal`] values by
    /// losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<model::Constraint, model::BuildError> {
        let rat = rhs.to_rational();
        self.add_eq_rational(terms.into_iter().map(|(v, d)| (v, d.to_rational())), rat)
    }

    /// Adds a ranged constraint `lower <= sum(a_i * x_i) <= upper` over exact [`exact::Decimal`]
    /// values by losslessly clearing denominators to minimal coprime `i64` integers.
    pub fn add_range_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        lower: exact::Decimal,
        upper: exact::Decimal,
    ) -> Result<model::Constraint, model::BuildError> {
        self.add_range_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            lower.to_rational(),
            upper.to_rational(),
        )
    }

    /// Adds a general indicator constraint: when `literal == active_on`, enforce `constraint`.
    ///
    /// Requires `literal` to be a binary integer variable (`[0, 1]`), not appearing in `constraint`,
    /// and every term in `constraint` to have finite bounds in the direction needed to compute an
    /// exact big-M linearization.
    pub fn add_indicator(
        &mut self,
        literal: model::Var,
        active_on: model::ActiveOn,
        constraint: model::LinearLe,
    ) -> Result<model::Constraint, model::BuildError> {
        let prepared = self.prepare_indicator(literal, active_on, constraint)?;

        self.push_row(prepared.terms, prepared.range, prepared.indicator)
    }

    /// Adds an indicator constraint over exact [`exact::Rational`] values: when
    /// `literal == active_on`, enforce `constraint` (`Le`, `Ge`, `Eq`, or `Range`).
    ///
    /// Losslessly clears fractional denominators to coprime integer inequalities before computing
    /// exact big-M linearizations. Returns the created [`model::Constraint`] handles (one for
    /// `Le`/`Ge`, two for `Eq`/`Range`).
    pub fn add_indicator_rational(
        &mut self,
        literal: model::Var,
        active_on: model::ActiveOn,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        constraint: model::LinearRange<exact::Rational>,
    ) -> Result<Vec<model::Constraint>, model::BuildError> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            checked.push((var, coeff));
        }

        let inequalities: Vec<model::LinearLe> = match constraint {
            model::LinearRange::Le(upper) => {
                vec![Self::scale_rational_le(checked, upper)?]
            }
            model::LinearRange::Ge(lower) => {
                vec![Self::scale_rational_ge(checked, lower)?]
            }
            model::LinearRange::Eq(rhs) => {
                let le = Self::scale_rational_le(checked.clone(), rhs.clone())?;
                let ge = Self::scale_rational_ge(checked, rhs)?;
                vec![le, ge]
            }
            model::LinearRange::Range { lower, upper } => {
                if lower > upper {
                    return Err(exact::ScalingError::CrossedRange.into());
                }
                let le = Self::scale_rational_le(checked.clone(), upper)?;
                let ge = Self::scale_rational_ge(checked, lower)?;
                vec![le, ge]
            }
        };

        let mut prepared = Vec::with_capacity(inequalities.len());
        for ineq in inequalities {
            prepared.push(self.prepare_indicator(literal, active_on, ineq)?);
        }
        let extra = prepared.len().saturating_sub(1);
        if u32::try_from(self.rows.len().saturating_add(extra)).is_err() {
            return Err(model::BuildError::TooManyItems {
                kind: "constraints",
            });
        }

        let mut handles = Vec::with_capacity(prepared.len());
        for row in prepared {
            handles.push(self.push_row(row.terms, row.range, row.indicator)?);
        }

        Ok(handles)
    }

    /// Adds an indicator constraint over exact [`exact::Decimal`] values: when
    /// `literal == active_on`, enforce `constraint` (`Le`, `Ge`, `Eq`, or `Range`).
    ///
    /// Losslessly clears decimal denominators to coprime integer inequalities before computing
    /// exact big-M linearizations. Returns the created [`model::Constraint`] handles (one for
    /// `Le`/`Ge`, two for `Eq`/`Range`).
    pub fn add_indicator_decimal(
        &mut self,
        literal: model::Var,
        active_on: model::ActiveOn,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        constraint: model::LinearRange<exact::Decimal>,
    ) -> Result<Vec<model::Constraint>, model::BuildError> {
        let rat_constraint = match constraint {
            model::LinearRange::Le(u) => model::LinearRange::Le(u.to_rational()),
            model::LinearRange::Ge(l) => model::LinearRange::Ge(l.to_rational()),
            model::LinearRange::Eq(v) => model::LinearRange::Eq(v.to_rational()),
            model::LinearRange::Range { lower, upper } => model::LinearRange::Range {
                lower: lower.to_rational(),
                upper: upper.to_rational(),
            },
        };

        self.add_indicator_rational(
            literal,
            active_on,
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rat_constraint,
        )
    }

    /// Sets a single objective with zero offset.
    ///
    /// Fails with [`model::BuildError::ObjectiveAlreadySet`] if called more than once or after
    /// `add_level` / `add_objective`.
    pub fn set_objective(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
    ) -> Result<model::LevelId, model::BuildError> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets a single objective with an exact constant offset.
    ///
    /// Fails with [`model::BuildError::ObjectiveAlreadySet`] if called more than once or after
    /// `add_level` / `add_objective`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        offset: i64,
    ) -> Result<model::LevelId, model::BuildError> {
        if self.single_objective == model::ObjectiveRegistration::Single || !self.levels.is_empty()
        {
            return Err(model::BuildError::ObjectiveAlreadySet);
        }
        let id = self.push_level(sense, terms, offset, model::HoldRule::Exact)?;
        self.single_objective = model::ObjectiveRegistration::Single;

        Ok(id)
    }

    /// Appends a lexicographic objective level with zero offset and exact hold rule
    /// ([`model::HoldRule::Exact`]).
    ///
    /// Shorthand for `add_level(sense, terms, 0, HoldRule::Exact)`. Fails with
    /// [`model::BuildError::ObjectiveAlreadySet`] if [`model::Builder::set_objective`] was already used.
    pub fn add_objective(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
    ) -> Result<model::LevelId, model::BuildError> {
        self.add_level(sense, terms, 0, model::HoldRule::Exact)
    }

    /// Appends a lexicographic objective level in priority order.
    ///
    /// Fails with [`model::BuildError::ObjectiveAlreadySet`] if [`model::Builder::set_objective`] was already used.
    pub fn add_level(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, i64)>,
        offset: i64,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        if self.single_objective == model::ObjectiveRegistration::Single {
            return Err(model::BuildError::ObjectiveAlreadySet);
        }

        self.push_level(sense, terms, offset, hold)
    }

    /// Appends a lexicographic objective level over exact [`exact::Rational`] coefficients and
    /// offset in priority order.
    ///
    /// Losslessly scales fractional objective terms into coprime integer coordinates and preserves
    /// exact rescaling metadata so solved objectives, dual bounds, and hold tolerances stay exact
    /// in original units. Fails with [`model::BuildError::ObjectiveAlreadySet`] if
    /// [`model::Builder::set_objective`] was already used.
    pub fn add_level_rational(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        offset: exact::Rational,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        if self.single_objective == model::ObjectiveRegistration::Single {
            return Err(model::BuildError::ObjectiveAlreadySet);
        }

        let mut checked = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            checked.push((var, coeff));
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

    /// Appends a lexicographic objective level over exact [`exact::Decimal`] coefficients and
    /// offset in priority order.
    ///
    /// Losslessly scales decimal objective terms into coprime integer coordinates and preserves
    /// exact rescaling metadata so solved objectives, dual bounds, and hold tolerances stay exact
    /// in original units. Fails with [`model::BuildError::ObjectiveAlreadySet`] if
    /// [`model::Builder::set_objective`] was already used.
    pub fn add_level_decimal(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (model::Var, exact::Decimal)>,
        offset: exact::Decimal,
        hold: model::HoldRule,
    ) -> Result<model::LevelId, model::BuildError> {
        self.add_level_rational(
            sense,
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            offset.to_rational(),
            hold,
        )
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

    fn prepare_indicator(
        &self,
        literal: model::Var,
        active_on: model::ActiveOn,
        constraint: model::LinearLe,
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
        if constraint.terms().iter().any(|&(v, _)| v == literal) {
            return Err(model::BuildError::InvalidIndicator {
                reason: "indicator literal must not appear in the implied constraint",
            });
        }

        let mut max_activity: i128 = 0;
        for &(var, coeff) in constraint.terms() {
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

        let rhs = i128::from(constraint.rhs());
        let slack = max_activity
            .checked_sub(rhs)
            .ok_or(model::BuildError::Overflow)?;
        if slack <= 0 {
            let terms: Vec<(column::Id, i64)> = constraint
                .terms()
                .iter()
                .map(|&(v, c)| (v.to_column(), c))
                .collect();
            for &(_, coeff) in &terms {
                Self::check_coefficient(coeff)?;
            }
            return Ok(model::PendingRow {
                terms,
                range: domain::Range::AtMost(constraint.rhs()),
                indicator: None,
            });
        }

        let slack_i64 = i64::try_from(slack).map_err(|_| model::BuildError::Overflow)?;
        let (summed, range, indicator) = match active_on {
            model::ActiveOn::One => {
                let upper_i64 =
                    i64::try_from(max_activity).map_err(|_| model::BuildError::Overflow)?;
                let mut terms: Vec<(model::Var, i64)> = constraint.terms().to_vec();
                terms.push((literal, slack_i64));
                let summed = self.sum_terms(terms)?;
                let native = match constraint.terms() {
                    [(forced, 1)] if constraint.rhs() == 0 => {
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
                let mut terms: Vec<(model::Var, i64)> = constraint.terms().to_vec();
                terms.push((literal, neg_slack));
                let summed = self.sum_terms(terms)?;
                (summed, domain::Range::AtMost(constraint.rhs()), None)
            }
        };
        for &(_, coeff) in &summed {
            Self::check_coefficient(coeff)?;
        }

        Ok(model::PendingRow {
            terms: summed,
            range,
            indicator,
        })
    }

    fn scale_rational_le(
        terms: Vec<(model::Var, exact::Rational)>,
        upper: exact::Rational,
    ) -> Result<model::LinearLe, model::BuildError> {
        let scaled = exact::scale_rational_row(terms, None, Some(upper))?;
        let rhs = scaled.upper.ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::indicator_le_range",
            )))
        })?;

        model::LinearLe::new(scaled.terms, rhs)
    }

    fn scale_rational_ge(
        terms: Vec<(model::Var, exact::Rational)>,
        lower: exact::Rational,
    ) -> Result<model::LinearLe, model::BuildError> {
        let scaled = exact::scale_rational_row(terms, Some(lower), None)?;
        let rhs_lo = scaled.lower.ok_or_else(|| {
            model::BuildError::Invariant(solve::InvariantError::new(invariant::Error::new(
                &"milp::model::indicator_ge_range",
            )))
        })?;
        let neg_rhs = rhs_lo.checked_neg().ok_or(model::BuildError::Overflow)?;
        let neg_terms: Vec<(model::Var, i64)> = scaled
            .terms
            .into_iter()
            .map(|(v, c)| Ok((v, c.checked_neg().ok_or(model::BuildError::Overflow)?)))
            .collect::<Result<_, model::BuildError>>()?;

        model::LinearLe::new(neg_terms, neg_rhs)
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (model::Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<model::Constraint, model::BuildError> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            self.var_info(var)?;
            checked.push((var, coeff));
        }
        let scaled = exact::scale_rational_row(checked, lower, upper)?;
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

        self.add_row(scaled.terms, range)
    }

    fn push_var(
        &mut self,
        name: Option<String>,
        bounds: model::Bounds,
        kind: model::VarKind,
    ) -> Result<model::Var, model::BuildError> {
        let slot = u32::try_from(self.vars.len())
            .map_err(|_| model::BuildError::TooManyItems { kind: "variables" })?;
        self.vars.push(model::PendingVar { bounds, kind, name });

        Ok(model::Var::from_slot(slot))
    }

    fn push_row(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        indicator: Option<model::NativeIndicator>,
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
        });

        Ok(model::Constraint::from_slot(slot))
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
