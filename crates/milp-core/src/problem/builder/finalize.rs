//! Validation, scaling helpers, hold-row emission, and finalization for [`super::Builder`].

use num_traits::ToPrimitive as _;

use milp_exact::number;

use crate::problem::{self, column, constraint, metadata, objective, scalar};
use crate::{domain, invariant, raw, scale};

impl super::Builder {
    /// Validates all cross-structure invariants and finalizes the builder into an immutable
    /// [`problem::Problem`].
    pub fn build(mut self) -> Result<problem::Problem, super::Error> {
        if let Some(ref prio) = self.metadata.priorities
            && prio.classes().len() != self.matrix.columns.len()
        {
            return Err(super::Error::InvalidPriorities);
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
                return Err(super::Error::InvalidAnnotation);
            }
        }

        let one = number::Rational::one();
        let mut needs_rescale = self.matrix.col_scales.iter().any(|s| *s != one);
        for pending in &self.objectives.levels {
            if let super::PendingLevel::Scalar {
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
        let mut obj_rescales: Vec<Option<scale::ObjectiveRescale>> = if needs_rescale {
            vec![None; self.objectives.objectives.len()]
        } else {
            Vec::new()
        };

        for (idx, pending) in self.objectives.levels.into_iter().enumerate() {
            let is_last = idx + 1 == num_levels;
            match pending {
                super::PendingLevel::Raw(lvl) => {
                    let expected_pos = if is_last {
                        objective::Position::Last
                    } else {
                        objective::Position::Earlier
                    };
                    if lvl.position() != expected_pos {
                        return Err(super::Error::InvalidLevel {
                            reason: "raw level positions must mark Earlier before final Last",
                        });
                    }
                    let pushed = if needs_rescale {
                        let orig_offset = lvl.offset();
                        record_obj_rescale(
                            &mut obj_rescales,
                            lvl.objective(),
                            scale::ObjectiveRescale::new(
                                raw::RawSense::Minimize,
                                one.clone(),
                                number::Rational::from(orig_offset),
                            ),
                        )?;
                        let grid = match (lvl.grid(), orig_offset != 0) {
                            (Some(_), true) => {
                                let terms = self
                                    .objectives
                                    .objectives
                                    .get(lvl.objective().slot())
                                    .ok_or(super::Error::UnknownObjective(lvl.objective()))?
                                    .terms();
                                problem::derive_grid(&self.matrix.columns, terms, 0)
                            }
                            (existing, false) => existing,
                            (None, true) => None,
                        };
                        objective::Level::new(
                            lvl.objective(),
                            0,
                            grid,
                            lvl.rule(),
                            lvl.row(),
                            lvl.position(),
                        )
                    } else {
                        lvl
                    };
                    resolved_levels.push(pushed);
                }
                super::PendingLevel::Scalar {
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
                        constant.as_i128().ok_or(super::Error::Overflow)?
                    };
                    let terms = self
                        .objectives
                        .objectives
                        .get(objective.slot())
                        .ok_or(super::Error::UnknownObjective(objective))?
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
                        record_obj_rescale(
                            &mut obj_rescales,
                            objective,
                            scale::ObjectiveRescale::new(raw_sense, sigma, constant),
                        )?;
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
            let rescales = obj_rescales
                .into_iter()
                .map(|slot| {
                    slot.unwrap_or_else(|| {
                        scale::ObjectiveRescale::new(
                            raw::RawSense::Minimize,
                            one.clone(),
                            number::Rational::zero(),
                        )
                    })
                })
                .collect();
            built = built.with_rescale(scale::Rescale::new(self.matrix.col_scales, rescales));
        }

        Ok(built)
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
            let scaled = rat.checked_div(col_scale).ok_or(super::Error::Invariant(
                invariant::Error::new(&"builder::col_scale"),
            ))?;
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
