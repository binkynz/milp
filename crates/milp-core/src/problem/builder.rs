//! Canonical insertion-order builder for [`problem::Problem`] with exact rational scaling,
//! activity reachability checks, and structural validation.
//!
//! # References
//!
//! - M. W. P. Savelsbergh (1994). Preprocessing and probing techniques for mixed integer
//!   programming problems. ORSA Journal on Computing 6(4):445-454.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_exact::{integer, number, rational};

use crate::problem::{self, column, constraint, metadata, objective, scalar};
use crate::{domain, invariant, raw, scale};

#[derive(Clone, Debug, Default)]
struct MatrixFields {
    columns: Vec<column::Column>,
    col_scales: Vec<number::Rational>,
    constraints: Vec<constraint::Constraint>,
}

#[derive(Clone, Debug)]
enum PendingLevel {
    Raw(objective::Level),
    Scalar {
        objective: objective::ObjectiveId,
        sense: objective::Sense,
        constant: number::Rational,
        sigma: number::Rational,
        rule: objective::HoldRule,
    },
}

#[derive(Clone, Debug, Default)]
struct ObjectiveFields {
    objectives: Vec<objective::Objective>,
    levels: Vec<PendingLevel>,
    tie: Vec<metadata::TieEntry>,
}

#[derive(Clone, Debug, Default)]
struct MetadataFields {
    priorities: Option<metadata::PriorityOrder>,
    annotations: Vec<metadata::AnnotationEntry>,
}

/// Builds an immutable [`problem::Problem`] in canonical insertion order.
///
/// Columns, constraints, objectives, and levels receive dense identifiers as inserted, and
/// [`Builder::build`] validates cross-structure consistency across linear, indicator, and
/// cardinality constraints, lexicographic levels, priorities, annotations, and rescaling maps.
#[derive(Clone, Debug, Default)]
pub struct Builder {
    matrix: MatrixFields,
    objectives: ObjectiveFields,
    metadata: MetadataFields,
}

impl Builder {
    /// Creates an empty problem builder.
    pub fn new() -> Builder {
        Builder::default()
    }

    /// Adds a variable with exact [`scalar::Bounds`] and [`column::Integrality`].
    ///
    /// Integer variables round fractional endpoints strictly inward (failing with
    /// [`Error::EmptyBounds`] if empty); continuous variables with fractional endpoints scale by
    /// the LCM of bound denominators so the solver IR stays purely integer while preserving exact
    /// original coordinates in [`problem::Problem::rescale`].
    pub fn add_var<T: scalar::Scalar>(
        &mut self,
        bounds: scalar::Bounds<T>,
        integrality: column::Integrality,
    ) -> Result<column::Id, Error> {
        let (lo_rat, hi_rat) = bounds.into_rationals();
        if let (Some(lo), Some(hi)) = (&lo_rat, &hi_rat)
            && lo > hi
        {
            return Err(Error::Scalar(scalar::ScalarError::CrossedRange));
        }

        let (col_scale, lo_side, hi_side) = match integrality {
            column::Integrality::Integer => {
                let lo_big = lo_rat.as_ref().map(number::Rational::ceil_bigint);
                let hi_big = hi_rat.as_ref().map(number::Rational::floor_bigint);
                if let (Some(lo), Some(hi)) = (&lo_big, &hi_big)
                    && lo > hi
                {
                    return Err(Error::EmptyBounds);
                }
                let lo_side = big_to_side(lo_big.as_ref())?;
                let hi_side = big_to_side(hi_big.as_ref())?;
                (number::Rational::one(), lo_side, hi_side)
            }
            column::Integrality::Continuous => {
                let lo_big = lo_rat.map(number::Rational::into_big_rational);
                let hi_big = hi_rat.map(number::Rational::into_big_rational);
                let lcm = rational::Rational::common_denom(lo_big.iter().chain(hi_big.iter()));
                let lo_scaled = lo_big.map(|r| rational::Rational::scale_to(&r, &lcm));
                let hi_scaled = hi_big.map(|r| rational::Rational::scale_to(&r, &lcm));
                let lo_side = big_to_side(lo_scaled.as_ref())?;
                let hi_side = big_to_side(hi_scaled.as_ref())?;
                let scale = number::Rational::from_big(BigRational::from_integer(lcm));
                (scale, lo_side, hi_side)
            }
        };

        let col = column::Column::sided(lo_side, hi_side, integrality)
            .map_err(|_| Error::BoundOutOfRange)?;
        let slot = u32::try_from(self.matrix.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::add_var"))?;
        self.matrix.columns.push(col);
        self.matrix.col_scales.push(col_scale);

        Ok(column::Id::new(slot))
    }

    /// Adds a binary integer column on `[0, 1]`.
    pub fn add_binary(&mut self) -> Result<column::Id, Error> {
        self.column(
            domain::Bounds::new(0, 1).map_err(|_| Error::BoundOutOfRange)?,
            column::Integrality::Integer,
        )
    }

    /// Adds a finite-bounded integer column on `[lower, upper]`.
    pub fn add_integer(&mut self, lower: i64, upper: i64) -> Result<column::Id, Error> {
        let bounds = domain::Bounds::new(lower, upper).map_err(|err| match err {
            domain::DomainError::InvertedBounds { .. } => {
                Error::Scalar(scalar::ScalarError::CrossedRange)
            }
            _ => Error::BoundOutOfRange,
        })?;

        self.column(bounds, column::Integrality::Integer)
    }

    /// Adds a finite-bounded continuous column over exact [`scalar::Scalar`] endpoints `[lower, upper]`.
    pub fn add_continuous<T: scalar::Scalar>(
        &mut self,
        lower: T,
        upper: T,
    ) -> Result<column::Id, Error> {
        let bounds = scalar::Bounds::between(lower, upper)?;
        self.add_var(bounds, column::Integrality::Continuous)
    }

    /// Adds a finite-bounded column and returns its [`column::Id`].
    pub fn column(
        &mut self,
        bounds: domain::Bounds,
        integrality: column::Integrality,
    ) -> Result<column::Id, Error> {
        self.add_column(column::Column::new(bounds, integrality))
    }

    /// Adds a column constructed via [`column::Column::sided`] (which may have free sides).
    pub fn sided(&mut self, column: column::Column) -> Result<column::Id, Error> {
        self.add_column(column)
    }

    /// Adds a pre-built [`column::Column`] and returns its [`column::Id`].
    pub fn add_column(&mut self, column: column::Column) -> Result<column::Id, Error> {
        let slot = u32::try_from(self.matrix.columns.len())
            .map_err(|_| invariant::Error::new(&"builder::add_column"))?;

        self.matrix.columns.push(column);
        self.matrix.col_scales.push(number::Rational::one());
        Ok(column::Id::new(slot))
    }

    /// Adds a linear constraint over exact [`scalar::Scalar`] coefficients and [`scalar::LinearRange`].
    pub fn add_linear<T: scalar::Scalar>(
        &mut self,
        terms: impl IntoIterator<Item = (column::Id, T)>,
        range: scalar::LinearRange<T>,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        let (lo_rat, hi_rat) = range.into_rationals()?;
        let rat_terms = self.scale_terms_to_rational(terms)?;
        let cleared = scalar::clear_rational_linear(rat_terms, lo_rat, hi_rat)?;

        self.push_linear_checked(cleared.terms, cleared.range, origin)
    }

    /// Adds a linear constraint using integer coefficients and a [`domain::Range`] after checking
    /// reachability and coefficient limits.
    pub fn add_linear_domain(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        if self.terms_have_unit_scale(&terms)? {
            let widened = terms.into_iter().map(|(id, c)| (id, i128::from(c)));
            let summed = constraint::Sum::checked_coefficients(widened)
                .ok_or(Error::CoefficientOutOfRange)?;
            return self.push_linear_checked(summed.into_terms(), range, origin);
        }

        let rat_terms = self.scale_terms_to_rational(terms)?;
        let (lo, hi) = range.bounds();
        let cleared = scalar::clear_rational_linear(
            rat_terms,
            lo.map(number::Rational::from),
            hi.map(number::Rational::from),
        )?;

        self.push_linear_checked(cleared.terms, cleared.range, origin)
    }

    /// Adds a native indicator constraint `(literal == active_on) <mode> (a^T x in range)` over
    /// arbitrary linear [`scalar::Scalar`] terms, preserving polarity and expression structure
    /// without eager Big-M lowering.
    pub fn add_indicator<T: scalar::Scalar>(
        &mut self,
        literal: column::Id,
        active_on: constraint::ActiveOn,
        mode: constraint::IndicatorMode,
        terms: impl IntoIterator<Item = (column::Id, T)>,
        range: scalar::LinearRange<T>,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        self.validate_indicator_literal(literal)?;
        let (lo_rat, hi_rat) = range.into_rationals()?;
        let rat_terms = self.scale_terms_to_rational(terms)?;
        let cleared = scalar::clear_rational_linear(rat_terms, lo_rat, hi_rat)?;
        if cleared.terms.iter().any(|&(col, _)| col == literal) {
            return Err(Error::InvalidIndicator {
                reason: "indicator literal must not appear with non-zero weight in payload",
            });
        }

        self.push_constraint(constraint::Constraint::indicator(
            constraint::IndicatorConstraint::with_mode(
                literal,
                active_on,
                mode,
                cleared.terms,
                cleared.range,
            ),
            origin,
        ))
    }

    /// Adds a native indicator constraint using integer payload coefficients and a [`domain::Range`].
    pub fn add_indicator_domain(
        &mut self,
        literal: column::Id,
        active_on: constraint::ActiveOn,
        mode: constraint::IndicatorMode,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        self.validate_indicator_literal(literal)?;
        let (cleared_terms, cleared_range) = if self.terms_have_unit_scale(&terms)? {
            let widened = terms.into_iter().map(|(id, c)| (id, i128::from(c)));
            let summed = constraint::Sum::checked_coefficients(widened)
                .ok_or(Error::CoefficientOutOfRange)?;
            (summed.into_terms(), range)
        } else {
            let rat_terms = self.scale_terms_to_rational(terms)?;
            let (lo, hi) = range.bounds();
            let cleared = scalar::clear_rational_linear(
                rat_terms,
                lo.map(number::Rational::from),
                hi.map(number::Rational::from),
            )?;
            (cleared.terms, cleared.range)
        };

        if cleared_terms.iter().any(|&(col, _)| col == literal) {
            return Err(Error::InvalidIndicator {
                reason: "indicator literal must not appear with non-zero weight in payload",
            });
        }

        self.push_constraint(constraint::Constraint::indicator(
            constraint::IndicatorConstraint::with_mode(
                literal,
                active_on,
                mode,
                cleared_terms,
                cleared_range,
            ),
            origin,
        ))
    }

    /// Adds a first-class binary cardinality constraint `sum u_s <= k` / `>= k` / `== k`.
    pub fn add_cardinality(
        &mut self,
        columns: impl IntoIterator<Item = column::Id>,
        sense: constraint::CardinalitySense,
        rhs: u32,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        let mut cols: Vec<column::Id> = columns.into_iter().collect();
        for &col in &cols {
            let info = self
                .matrix
                .columns
                .get(col.slot())
                .ok_or(Error::UnknownColumn(col))?;
            if !info.is_binary_domain() {
                return Err(Error::InvalidCardinality {
                    reason: "cardinality members must be integer variables within [0, 1]",
                });
            }
        }
        cols.sort();
        if cols.windows(2).any(|pair| match pair {
            [a, b] => a == b,
            _ => false,
        }) {
            return Err(Error::InvalidCardinality {
                reason: "cardinality constraint cannot contain duplicate columns",
            });
        }

        let activity = constraint::Activity::of_cardinality(&cols, &self.matrix.columns)
            .ok_or_else(|| invariant::Error::new(&"builder::add_cardinality"))?;
        if !activity.meets(sense.to_domain_range(rhs)) {
            return Err(Error::Unreachable);
        }

        self.push_constraint(constraint::Constraint::cardinality(
            constraint::CardinalityConstraint::new(cols, sense, rhs),
            origin,
        ))
    }

    /// Adds a pre-built [`constraint::Constraint`] after validating column references, bounds, and
    /// reachability.
    pub fn add_constraint(
        &mut self,
        constraint: constraint::Constraint,
    ) -> Result<constraint::Id, Error> {
        let origin = constraint.origin();
        match constraint.kind() {
            constraint::ConstraintKind::Linear(lin) => {
                self.add_linear_domain(lin.terms().to_vec(), lin.range(), origin)
            }
            constraint::ConstraintKind::Indicator(ind) => self.add_indicator_domain(
                ind.literal(),
                ind.active_on(),
                ind.mode(),
                ind.terms().to_vec(),
                ind.range(),
                origin,
            ),
            constraint::ConstraintKind::Cardinality(card) => self.add_cardinality(
                card.columns().iter().copied(),
                card.sense(),
                card.rhs(),
                origin,
            ),
        }
    }

    /// Adds an exact [`scalar::Scalar`] objective with given [`objective::Sense`], scaling and
    /// converting into canonical minimized form.
    pub fn add_objective<T: scalar::Scalar>(
        &mut self,
        sense: objective::Sense,
        terms: impl IntoIterator<Item = (column::Id, T)>,
    ) -> Result<(objective::ObjectiveId, number::Rational), Error> {
        let mut combined: BTreeMap<column::Id, BigRational> = BTreeMap::new();
        for (col, scalar_val) in terms {
            let col_scale = self
                .matrix
                .col_scales
                .get(col.slot())
                .ok_or(Error::UnknownColumn(col))?;
            let val = scalar::into_scalar_value(scalar_val).into_rational();
            if val.is_zero() {
                continue;
            }
            let mut rat = val.into_big_rational() / col_scale.to_big_rational();
            if sense == objective::Sense::Maximize {
                rat = -rat;
            }
            let next = match combined.remove(&col) {
                Some(prev) => prev + rat,
                None => rat,
            };
            if !next.is_zero() {
                combined.insert(col, next);
            }
        }

        let common_den = rational::Rational::common_denom(combined.values());
        let scaled_terms: Vec<(column::Id, BigInt)> = combined
            .into_iter()
            .map(|(col, rat)| (col, rational::Rational::scale_to(&rat, &common_den)))
            .collect();

        let mut gcd = BigInt::zero();
        for (_, val) in &scaled_terms {
            gcd = integer::gcd_bigint(&gcd, val);
        }
        let (divisor, sigma) = if gcd.is_zero() {
            (BigInt::one(), number::Rational::one())
        } else {
            (
                gcd.clone(),
                number::Rational::from_big(BigRational::new(common_den, gcd)),
            )
        };

        let mut out_terms = Vec::with_capacity(scaled_terms.len());
        for (col, val) in scaled_terms {
            let reduced = val / &divisor;
            let coeff = reduced.to_i64().ok_or(Error::CoefficientOutOfRange)?;
            if !domain::Coefficient::admits(i128::from(coeff)) {
                return Err(Error::CoefficientOutOfRange);
            }
            if coeff != 0 {
                out_terms.push((col, coeff));
            }
        }

        let id = self.objective(out_terms)?;
        Ok((id, sigma))
    }

    /// Adds a lexicographic objective level over exact [`scalar::Scalar`] terms and offset.
    pub fn add_level<T: scalar::Scalar>(
        &mut self,
        sense: objective::Sense,
        terms: impl IntoIterator<Item = (column::Id, T)>,
        offset: T,
        rule: objective::HoldRule,
    ) -> Result<objective::LevelId, Error> {
        let (obj_id, sigma) = self.add_objective(sense, terms)?;
        let constant = scalar::into_scalar_value(offset).into_rational();
        let slot = u32::try_from(self.objectives.levels.len())
            .map_err(|_| invariant::Error::new(&"builder::add_level"))?;
        self.objectives.levels.push(PendingLevel::Scalar {
            objective: obj_id,
            sense,
            constant,
            sigma,
            rule,
        });

        Ok(objective::LevelId::new(slot))
    }

    /// Adds a low-level minimized linear objective over previously added columns.
    pub fn objective(
        &mut self,
        terms: Vec<(column::Id, i64)>,
    ) -> Result<objective::ObjectiveId, Error> {
        for &(id, coeff) in &terms {
            if self.matrix.columns.get(id.slot()).is_none() {
                return Err(Error::UnknownColumn(id));
            }
            if coeff != 0 && !domain::Coefficient::admits(i128::from(coeff)) {
                return Err(Error::CoefficientOutOfRange);
            }
        }
        let slot = u32::try_from(self.objectives.objectives.len())
            .map_err(|_| invariant::Error::new(&"builder::objective"))?;

        self.objectives
            .objectives
            .push(objective::Objective::new(terms));
        Ok(objective::ObjectiveId::new(slot))
    }

    /// Adds a low-level lexicographic [`objective::Level`] referencing previously added objective
    /// and optional linear holding constraint.
    pub fn level(&mut self, level: objective::Level) -> Result<objective::LevelId, Error> {
        if self
            .objectives
            .objectives
            .get(level.objective().slot())
            .is_none()
        {
            return Err(Error::UnknownObjective(level.objective()));
        }
        if let Some(row_id) = level.row() {
            let Some(c) = self.matrix.constraints.get(row_id.slot()) else {
                return Err(Error::UnknownConstraint(row_id));
            };
            if c.as_linear().is_none() {
                return Err(Error::InvalidLevel {
                    reason: "level hold constraint must be linear",
                });
            }
        }
        let slot = u32::try_from(self.objectives.levels.len())
            .map_err(|_| invariant::Error::new(&"builder::level"))?;

        self.objectives.levels.push(PendingLevel::Raw(level));
        Ok(objective::LevelId::new(slot))
    }

    /// Sets explicit branching priority classes for all currently added columns.
    pub fn priorities(
        &mut self,
        classes: Vec<Option<metadata::PriorityClass>>,
        indicators: Option<metadata::PriorityClass>,
    ) -> Result<(), Error> {
        if classes.len() != self.matrix.columns.len() {
            return Err(Error::InvalidPriorities);
        }

        self.metadata.priorities = Some(metadata::PriorityOrder::new(classes, indicators));
        Ok(())
    }

    /// Appends a tie-breaking entry on a finite-bounded integer column.
    pub fn tie(&mut self, entry: metadata::TieEntry) -> Result<(), Error> {
        let integer = self
            .matrix
            .columns
            .get(entry.column().slot())
            .is_some_and(|listed| {
                listed.integrality() == column::Integrality::Integer && listed.finite().is_some()
            });
        if !integer {
            return Err(Error::InvalidTie);
        }

        self.objectives.tie.push(entry);
        Ok(())
    }

    /// Attaches one steering annotation entry per column or per constraint under a unique key.
    pub fn annotate(
        &mut self,
        key: metadata::AnnotationKey,
        target: metadata::AnnotationTarget,
        values: Vec<Option<u32>>,
    ) -> Result<(), Error> {
        let count = match target {
            metadata::AnnotationTarget::Columns => self.matrix.columns.len(),
            metadata::AnnotationTarget::Constraints => self.matrix.constraints.len(),
        };
        let declared = self
            .metadata
            .annotations
            .iter()
            .any(|listed| listed.key() == key);
        if values.len() != count || declared {
            return Err(Error::InvalidAnnotation);
        }

        self.metadata
            .annotations
            .push(metadata::AnnotationEntry::new(key, target, values));
        Ok(())
    }

    /// Validates all cross-structure invariants and finalizes the builder into an immutable
    /// [`problem::Problem`].
    pub fn build(mut self) -> Result<problem::Problem, Error> {
        if let Some(ref prio) = self.metadata.priorities
            && prio.classes().len() != self.matrix.columns.len()
        {
            return Err(Error::InvalidPriorities);
        }
        for ann in &self.metadata.annotations {
            let valid_len = match ann.target() {
                metadata::AnnotationTarget::Columns => {
                    ann.values().len() == self.matrix.columns.len()
                }
                metadata::AnnotationTarget::Constraints => {
                    ann.values().len() <= self.matrix.constraints.len()
                }
            };
            if !valid_len {
                return Err(Error::InvalidAnnotation);
            }
        }

        let one = number::Rational::one();
        let mut needs_rescale = self.matrix.col_scales.iter().any(|s| *s != one);
        for pending in &self.objectives.levels {
            if let PendingLevel::Scalar {
                sense,
                constant,
                sigma,
                ..
            } = pending
                && (*sense == objective::Sense::Maximize
                    || *sigma != one
                    || constant.as_i128().is_none())
            {
                needs_rescale = true;
            }
        }

        let num_levels = self.objectives.levels.len();
        let mut resolved_levels = Vec::with_capacity(num_levels);
        let mut obj_rescales = Vec::with_capacity(num_levels);

        for (idx, pending) in self.objectives.levels.into_iter().enumerate() {
            let is_last = idx + 1 == num_levels;
            match pending {
                PendingLevel::Raw(lvl) => {
                    let expected_pos = if is_last {
                        objective::Position::Last
                    } else {
                        objective::Position::Earlier
                    };
                    if lvl.position() != expected_pos {
                        return Err(Error::InvalidLevel {
                            reason: "raw level positions must mark Earlier before final Last",
                        });
                    }
                    if needs_rescale {
                        obj_rescales.push(scale::ObjectiveRescale::new(
                            raw::RawSense::Minimize,
                            one.clone(),
                            number::Rational::from(lvl.offset()),
                        ));
                    }
                    resolved_levels.push(lvl);
                }
                PendingLevel::Scalar {
                    objective,
                    sense,
                    constant,
                    sigma,
                    rule,
                } => {
                    let position = if is_last {
                        objective::Position::Last
                    } else {
                        objective::Position::Earlier
                    };
                    let offset = if needs_rescale {
                        0
                    } else {
                        constant.as_i128().ok_or(Error::Overflow)?
                    };
                    let terms = self
                        .objectives
                        .objectives
                        .get(objective.slot())
                        .ok_or(Error::UnknownObjective(objective))?
                        .terms()
                        .to_vec();
                    let grid = problem::derive_grid(&self.matrix.columns, &terms, offset);
                    let level_slot = u32::try_from(idx)
                        .map_err(|_| invariant::Error::new(&"builder::build_level"))?;
                    let level_id = objective::LevelId::new(level_slot);
                    let hold_row = match (!is_last, terms.is_empty()) {
                        (true, false) => maybe_add_hold_row(
                            &mut self.matrix.constraints,
                            &self.matrix.columns,
                            level_id,
                            &terms,
                        )?,
                        _ => None,
                    };

                    if needs_rescale {
                        let raw_sense = match sense {
                            objective::Sense::Minimize => raw::RawSense::Minimize,
                            objective::Sense::Maximize => raw::RawSense::Maximize,
                        };
                        obj_rescales.push(scale::ObjectiveRescale::new(raw_sense, sigma, constant));
                    }

                    resolved_levels.push(objective::Level::new(
                        objective, offset, grid, rule, hold_row, position,
                    ));
                }
            }
        }

        let annotations = metadata::Annotations::new(self.metadata.annotations);
        let priorities = self.metadata.priorities.unwrap_or_else(|| {
            metadata::PriorityPattern::new(
                &self.matrix.columns,
                &self.matrix.constraints,
                &annotations,
            )
            .order()
        });

        let mut built = problem::Problem::new(
            column::Columns::new(self.matrix.columns),
            constraint::Constraints::new(self.matrix.constraints),
            objective::Objectives::new(self.objectives.objectives, resolved_levels),
            metadata::TieOrder::new(self.objectives.tie),
            priorities,
            annotations,
        );

        if needs_rescale {
            built = built.with_rescale(scale::Rescale::new(self.matrix.col_scales, obj_rescales));
        }

        Ok(built)
    }

    fn terms_have_unit_scale(&self, terms: &[(column::Id, i64)]) -> Result<bool, Error> {
        let one = number::Rational::one();
        let mut all_unit = true;
        for &(id, _) in terms {
            let scale = self
                .matrix
                .col_scales
                .get(id.slot())
                .ok_or(Error::UnknownColumn(id))?;
            if *scale != one {
                all_unit = false;
            }
        }

        Ok(all_unit)
    }

    fn scale_terms_to_rational<T: scalar::Scalar>(
        &self,
        terms: impl IntoIterator<Item = (column::Id, T)>,
    ) -> Result<Vec<(column::Id, number::Rational)>, Error> {
        let mut out = Vec::new();
        for (id, val) in terms {
            let col_scale = self
                .matrix
                .col_scales
                .get(id.slot())
                .ok_or(Error::UnknownColumn(id))?;
            let rat = scalar::into_scalar_value(val).into_rational();
            if rat.is_zero() {
                continue;
            }
            let scaled =
                rat.checked_div(col_scale)
                    .ok_or(Error::Invariant(invariant::Error::new(
                        &"builder::col_scale",
                    )))?;
            out.push((id, scaled));
        }

        Ok(out)
    }

    fn validate_indicator_literal(&self, literal: column::Id) -> Result<(), Error> {
        let switch = self
            .matrix
            .columns
            .get(literal.slot())
            .ok_or(Error::UnknownColumn(literal))?;
        if !switch.is_binary_domain() {
            return Err(Error::InvalidIndicator {
                reason: "indicator literal must be an integer variable within [0, 1]",
            });
        }

        Ok(())
    }

    fn push_linear_checked(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, Error> {
        let at = || invariant::Error::new(&"builder::linear");
        for &(_, coeff) in &terms {
            if coeff != 0 && !domain::Coefficient::admits(i128::from(coeff)) {
                return Err(Error::CoefficientOutOfRange);
            }
        }
        let activity = constraint::Activity::of(&terms, &self.matrix.columns).ok_or_else(at)?;
        if !activity.meets(range) {
            return Err(Error::Unreachable);
        }

        self.push_constraint(constraint::Constraint::linear(
            constraint::LinearConstraint::new(terms, range),
            origin,
        ))
    }

    fn push_constraint(
        &mut self,
        constraint: constraint::Constraint,
    ) -> Result<constraint::Id, Error> {
        let slot = u32::try_from(self.matrix.constraints.len())
            .map_err(|_| invariant::Error::new(&"builder::push_constraint"))?;
        self.matrix.constraints.push(constraint);

        Ok(constraint::Id::new(slot))
    }
}

fn big_to_side(value: Option<&BigInt>) -> Result<column::Side, Error> {
    let Some(v) = value else {
        return Ok(column::Side::Free);
    };
    let bound = v.to_i64().ok_or(Error::BoundOutOfRange)?;
    if !domain::Bounds::admits(i128::from(bound)) {
        return Err(Error::BoundOutOfRange);
    }

    Ok(column::Side::Finite(bound))
}

fn maybe_add_hold_row(
    constraints: &mut Vec<constraint::Constraint>,
    columns: &[column::Column],
    level_id: objective::LevelId,
    terms: &[(column::Id, i64)],
) -> Result<Option<constraint::Id>, Error> {
    let mut max_act: i128 = 0;
    for &(col, coeff) in terms {
        let Some(info) = columns.get(col.slot()) else {
            return Ok(None);
        };
        let side = match coeff > 0 {
            true => info.upper().finite(),
            false => info.lower().finite(),
        };
        let Some(bound) = side else {
            return Ok(None);
        };
        let Some(prod) = i128::from(coeff).checked_mul(i128::from(bound)) else {
            return Ok(None);
        };
        let Some(next) = max_act.checked_add(prod) else {
            return Ok(None);
        };
        max_act = next;
    }
    let Ok(upper) = i64::try_from(max_act) else {
        return Ok(None);
    };
    if !domain::Bounds::admits(i128::from(upper)) {
        return Ok(None);
    }
    let slot = u32::try_from(constraints.len())
        .map_err(|_| invariant::Error::new(&"builder::hold_row"))?;
    constraints.push(constraint::Constraint::linear(
        constraint::LinearConstraint::at_most(terms.to_vec(), upper),
        constraint::Origin::Level(level_id),
    ));

    Ok(Some(constraint::Id::new(slot)))
}

/// Errors returned when adding elements to or validating a [`Builder`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum Error {
    /// A constraint's range is empty over the columns' current bounds.
    #[error("a constraint's range is out of reach of its columns' bounds")]
    Unreachable,
    /// A variable bound exceeded `±BOUND_LIMIT` (`2^53`).
    #[error("column bound exceeds magnitude limit")]
    BoundOutOfRange,
    /// Integer rounding of fractional bounds yielded an empty interval.
    #[error("inward integer rounding left empty variable bounds")]
    EmptyBounds,
    /// A coefficient exceeded `±COEFFICIENT_LIMIT` (`2^46`).
    #[error("coefficient exceeds magnitude limit")]
    CoefficientOutOfRange,
    /// Exact arithmetic overflowed while clearing or building.
    #[error("exact arithmetic overflow while building problem")]
    Overflow,
    /// Referenced a column identifier not present in the builder.
    #[error("expression references unknown column {0:?}")]
    UnknownColumn(column::Id),
    /// Referenced a constraint identifier not present in the builder.
    #[error("level references unknown constraint {0:?}")]
    UnknownConstraint(constraint::Id),
    /// Referenced an objective identifier not present in the builder.
    #[error("level references unknown objective {0:?}")]
    UnknownObjective(objective::ObjectiveId),
    /// Indicator constraint failed validation.
    #[error("invalid indicator constraint: {reason}")]
    InvalidIndicator {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Cardinality constraint failed validation.
    #[error("invalid cardinality constraint: {reason}")]
    InvalidCardinality {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Lexicographic level metadata failed validation.
    #[error("invalid lexicographic level: {reason}")]
    InvalidLevel {
        /// Diagnostic description.
        reason: &'static str,
    },
    /// Tie-breaking entry referenced a non-integer or unbounded column.
    #[error("tie-break entries require bounded integer columns")]
    InvalidTie,
    /// Priority vector length did not match column count.
    #[error("priority classes length does not match column count")]
    InvalidPriorities,
    /// Annotation vector length mismatch or duplicate key.
    #[error("invalid annotation entry")]
    InvalidAnnotation,
    /// Scalar input or clearing validation error.
    #[error(transparent)]
    Scalar(#[from] scalar::ScalarError),
    /// Internal invariant fault.
    #[error(transparent)]
    Invariant(#[from] invariant::Error),
}
