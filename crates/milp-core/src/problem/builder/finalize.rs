//! Validation, scaling helpers, hold-row emission, and finalization for [`super::Builder`].

use std::mem;

use num_traits::ToPrimitive as _;

use milp_exact::number;

use crate::problem::{self, column, constraint, metadata, objective, scalar};
use crate::{domain, invariant, raw, scale, util};

impl super::Builder {
    /// Validates all cross-structure invariants and finalizes the builder into an immutable
    /// [`problem::Problem`].
    pub fn build(mut self) -> Result<problem::Problem, super::Error> {
        self.validate_metadata()?;
        let mut obj_rescales = self
            .needs_rescale()
            .then(|| vec![None; self.objectives.objectives.len()]);

        let levels = mem::take(&mut self.objectives.levels);
        let num_levels = levels.len();
        let mut resolved_levels = Vec::with_capacity(num_levels);
        for (idx, pending) in levels.into_iter().enumerate() {
            let position = if idx + 1 == num_levels {
                objective::Position::Last
            } else {
                objective::Position::Earlier
            };
            resolved_levels.push(self.resolve_level(
                idx,
                position,
                pending,
                obj_rescales.as_deref_mut(),
            )?);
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

        if let Some(obj_rescales) = obj_rescales {
            let identity = || {
                scale::ObjectiveRescale::new(
                    raw::RawSense::Minimize,
                    number::Rational::one(),
                    number::Rational::zero(),
                )
            };
            let rescales = obj_rescales
                .into_iter()
                .map(|slot| slot.unwrap_or_else(identity))
                .collect();
            built = built.with_rescale(scale::Rescale::new(self.matrix.col_scales, rescales));
        }

        Ok(built)
    }

    /// Checks that priorities and annotations match the number of columns and constraints.
    fn validate_metadata(&self) -> Result<(), super::Error> {
        let num_columns = self.matrix.columns.len();
        if let Some(ref prio) = self.metadata.priorities
            && prio.classes().len() != num_columns
        {
            return Err(super::Error::InvalidPriorities);
        }
        for ann in &self.metadata.annotations {
            let valid_len = match ann.target() {
                metadata::AnnotationTarget::Columns => ann.values().len() == num_columns,
                metadata::AnnotationTarget::Constraints => {
                    ann.values().len() <= self.matrix.constraints.len()
                }
            };
            if !valid_len {
                return Err(super::Error::InvalidAnnotation);
            }
        }

        Ok(())
    }

    /// Returns whether original values differ from the integer model's, so that the problem must
    /// carry a [`scale::Rescale`].
    fn needs_rescale(&self) -> bool {
        let one = number::Rational::one();
        self.matrix.col_scales.iter().any(|s| *s != one)
            || self.objectives.levels.iter().any(|pending| match pending {
                super::PendingLevel::Raw(_) => false,
                super::PendingLevel::Scalar {
                    sense,
                    constant,
                    sigma,
                    ..
                } => {
                    *sense == objective::Sense::Maximize
                        || *sigma != one
                        || constant.as_i128().is_none()
                }
            })
    }

    fn objective_terms(
        &self,
        objective: objective::ObjectiveId,
    ) -> Result<&[(column::Id, i64)], super::Error> {
        self.objectives
            .objectives
            .get(objective.slot())
            .map(objective::Objective::terms)
            .ok_or(super::Error::UnknownObjective(objective))
    }

    /// Turns a pending level into its final form, adding the hold row of a level before the last.
    ///
    /// With `rescales`, the level's offset moves into its objective's rescale.
    fn resolve_level(
        &mut self,
        idx: usize,
        position: objective::Position,
        pending: super::PendingLevel,
        rescales: Option<&mut [Option<scale::ObjectiveRescale>]>,
    ) -> Result<objective::Level, super::Error> {
        let (objective, sense, constant, sigma, rule) = match pending {
            super::PendingLevel::Raw(lvl) if lvl.position() != position => {
                return Err(super::Error::InvalidLevel {
                    reason: "raw level positions must mark Earlier before final Last",
                });
            }
            super::PendingLevel::Raw(lvl) => {
                return match rescales {
                    Some(rescales) => self.rescale_raw_level(&lvl, rescales),
                    None => Ok(lvl),
                };
            }
            super::PendingLevel::Scalar {
                objective,
                sense,
                constant,
                sigma,
                rule,
            } => (objective, sense, constant, sigma, rule),
        };

        let offset = match rescales {
            Some(_) => 0,
            None => constant.as_i128().ok_or(super::Error::Overflow)?,
        };
        let terms = self.objective_terms(objective)?.to_vec();
        let grid = problem::derive_grid(&self.matrix.columns, &terms, offset);
        let level_slot =
            u32::try_from(idx).map_err(|_| invariant::Error::new(&"builder::build_level"))?;
        let hold_row = if position == objective::Position::Earlier && !terms.is_empty() {
            maybe_add_hold_row(
                &mut self.matrix.constraints,
                &self.matrix.columns,
                objective::LevelId::new(level_slot),
                &terms,
            )?
        } else {
            None
        };
        if let Some(rescales) = rescales {
            let raw_sense = match sense {
                objective::Sense::Minimize => raw::RawSense::Minimize,
                objective::Sense::Maximize => raw::RawSense::Maximize,
            };
            record_obj_rescale(
                rescales,
                objective,
                scale::ObjectiveRescale::new(raw_sense, sigma, constant),
            )?;
        }

        Ok(objective::Level::new(
            objective, offset, grid, rule, hold_row, position,
        ))
    }

    /// Moves a raw level's offset into its objective's rescale.
    fn rescale_raw_level(
        &self,
        lvl: &objective::Level,
        rescales: &mut [Option<scale::ObjectiveRescale>],
    ) -> Result<objective::Level, super::Error> {
        record_obj_rescale(
            rescales,
            lvl.objective(),
            scale::ObjectiveRescale::new(
                raw::RawSense::Minimize,
                number::Rational::one(),
                number::Rational::from(lvl.offset()),
            ),
        )?;
        let grid = if lvl.offset() != 0 && lvl.grid().is_some() {
            let terms = self.objective_terms(lvl.objective())?;
            problem::derive_grid(&self.matrix.columns, terms, 0)
        } else {
            lvl.grid()
        };

        Ok(objective::Level::new(
            lvl.objective(),
            0,
            grid,
            lvl.rule(),
            lvl.row(),
            lvl.position(),
        ))
    }

    pub(super) fn terms_have_unit_scale(
        &self,
        terms: &[(column::Id, i64)],
    ) -> Result<bool, super::Error> {
        let one = number::Rational::one();
        let mut all_unit = true;
        for &(id, _) in terms {
            let scale = self
                .matrix
                .col_scales
                .get(id.slot())
                .ok_or(super::Error::UnknownColumn(id))?;
            if *scale != one {
                all_unit = false;
            }
        }

        Ok(all_unit)
    }

    pub(super) fn scale_terms_to_rational<T: scalar::Scalar>(
        &self,
        terms: impl IntoIterator<Item = (column::Id, T)>,
    ) -> Result<Vec<(column::Id, number::Rational)>, super::Error> {
        let mut out = Vec::new();
        for (id, val) in terms {
            let col_scale = self
                .matrix
                .col_scales
                .get(id.slot())
                .ok_or(super::Error::UnknownColumn(id))?;
            let rat = scalar::into_scalar_value(val).into_rational();
            if rat.is_zero() {
                continue;
            }
            let scaled = rat
                .checked_div(col_scale)
                .ok_or_else(|| invariant::Error::new(&"builder::col_scale"))?;
            out.push((id, scaled));
        }

        Ok(out)
    }

    pub(super) fn validate_indicator_literal(
        &self,
        literal: column::Id,
    ) -> Result<(), super::Error> {
        let switch = self
            .matrix
            .columns
            .get(literal.slot())
            .ok_or(super::Error::UnknownColumn(literal))?;
        if !switch.is_binary_domain() {
            return Err(super::Error::InvalidIndicator {
                reason: "indicator literal must be an integer variable within [0, 1]",
            });
        }

        Ok(())
    }

    pub(super) fn push_linear_checked(
        &mut self,
        terms: Vec<(column::Id, i64)>,
        range: domain::Range,
        origin: constraint::Origin,
    ) -> Result<constraint::Id, super::Error> {
        let at = || invariant::Error::new(&"builder::linear");
        for &(_, coeff) in &terms {
            if coeff != 0 && !domain::Coefficient::admits(i128::from(coeff)) {
                return Err(super::Error::CoefficientOutOfRange);
            }
        }
        let activity =
            constraint::sum::Activity::of(&terms, &self.matrix.columns).ok_or_else(at)?;
        if !activity.meets(range) {
            return Err(super::Error::Unreachable);
        }

        self.push_constraint(constraint::Constraint::linear(
            constraint::LinearConstraint::new(terms, range),
            origin,
        ))
    }

    pub(super) fn push_constraint(
        &mut self,
        constraint: constraint::Constraint,
    ) -> Result<constraint::Id, super::Error> {
        let slot = u32::try_from(self.matrix.constraints.len())
            .map_err(|_| invariant::Error::new(&"builder::push_constraint"))?;
        self.matrix.constraints.push(constraint);

        Ok(constraint::Id::new(slot))
    }
}

pub(super) fn big_to_side(
    value: Option<&num_bigint::BigInt>,
) -> Result<column::Side, super::Error> {
    let Some(v) = value else {
        return Ok(column::Side::Free);
    };
    let bound = v.to_i64().ok_or(super::Error::BoundOutOfRange)?;
    if !domain::Bounds::admits(i128::from(bound)) {
        return Err(super::Error::BoundOutOfRange);
    }

    Ok(column::Side::Finite(bound))
}

fn record_obj_rescale(
    slots: &mut [Option<scale::ObjectiveRescale>],
    objective_id: objective::ObjectiveId,
    rescale: scale::ObjectiveRescale,
) -> Result<(), super::Error> {
    let slot = slots
        .get_mut(objective_id.slot())
        .ok_or(super::Error::UnknownObjective(objective_id))?;
    match slot {
        Some(existing) if *existing != rescale => Err(super::Error::InvalidLevel {
            reason: "levels sharing an objective must agree on sense, scale, and offset",
        }),
        Some(_) => Ok(()),
        None => {
            *slot = Some(rescale);
            Ok(())
        }
    }
}

fn maybe_add_hold_row(
    constraints: &mut Vec<constraint::Constraint>,
    columns: &[column::Column],
    level_id: objective::LevelId,
    terms: &[(column::Id, i64)],
) -> Result<Option<constraint::Id>, super::Error> {
    let Some(upper) = util::checked_max_activity(columns, terms) else {
        return Ok(None);
    };
    let slot = u32::try_from(constraints.len())
        .map_err(|_| invariant::Error::new(&"builder::hold_row"))?;
    constraints.push(constraint::Constraint::linear(
        constraint::LinearConstraint::at_most(terms.to_vec(), upper),
        constraint::Origin::Level(level_id),
    ));

    Ok(Some(constraint::Id::new(slot)))
}
