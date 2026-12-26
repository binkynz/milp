//! Validation and lowering from mutable [`model::Model`] to immutable [`model::BuiltModel`].

use std::collections::BTreeSet;
use std::sync::Arc;

use milp_core::problem::{self, builder as core_builder, column, constraint, metadata, scalar};
use milp_exact::number;

use crate::model::bounds;
use crate::{exact, model};

pub(crate) fn build_model(builder: model::Model) -> Result<model::BuiltModel, model::BuildError> {
    if builder.levels.is_empty() {
        return Err(model::BuildError::NoObjective);
    }

    let mut pb = core_builder::Builder::new();
    let num_vars = builder.vars.len();
    let names = add_model_vars(&mut pb, &builder.vars)?;
    let user_row_count = add_model_constraints(&mut pb, builder.constraints, num_vars)?;
    let senses = add_model_levels(&mut pb, builder.levels, num_vars)?;
    add_model_ties(&mut pb, builder.ties, num_vars)?;
    let lazy_callbacks = register_lazy_callbacks(builder.lazy, num_vars)?;

    let base_problem = Arc::new(pb.build().map_err(map_builder_err)?);

    Ok(model::BuiltModel {
        problem: base_problem,
        user_row_count,
        senses,
        names,
        lazy: lazy_callbacks,
    })
}

fn add_model_vars(
    pb: &mut core_builder::Builder,
    vars: &[model::VarSpec],
) -> Result<Vec<Option<String>>, model::BuildError> {
    let mut names = Vec::with_capacity(vars.len());
    for spec in vars {
        let kind = match spec.kind {
            model::VarKind::Integer => column::Integrality::Integer,
            model::VarKind::Continuous => column::Integrality::Continuous,
        };
        let core_bounds = bounds::raw_bounds_to_core(spec.bounds.clone())?;
        pb.add_var(core_bounds, kind).map_err(map_builder_err)?;
        names.push(spec.name.clone());
    }

    Ok(names)
}

fn add_model_constraints(
    pb: &mut core_builder::Builder,
    constraints: Vec<model::PendingConstraint>,
    num_vars: usize,
) -> Result<usize, model::BuildError> {
    let mut user_row_count = 0_usize;
    for (slot, row_spec) in constraints.into_iter().enumerate() {
        let tag_u32 = u32::try_from(slot).map_err(|_| model::BuildError::Overflow)?;
        let origin = constraint::Origin::Model(constraint::Tag::new(tag_u32));
        match row_spec {
            model::PendingConstraint::Linear {
                terms,
                lower,
                upper,
            } => {
                validate_vars(&terms, num_vars)?;
                let rat_terms = to_rat_terms(terms);
                let range = linear_range_from_rats(lower, upper)?;
                pb.add_linear(rat_terms, range, origin)
                    .map_err(map_builder_err)?;
            }
            model::PendingConstraint::Indicator {
                literal,
                active_on,
                mode,
                terms,
                lower,
                upper,
            } => {
                if literal.index() >= num_vars {
                    return Err(model::BuildError::UnknownVar(literal));
                }
                validate_vars(&terms, num_vars)?;
                let rat_terms = to_rat_terms(terms);
                let range = linear_range_from_rats(lower, upper)?;
                pb.add_indicator(
                    literal.to_column(),
                    active_on.to_core(),
                    mode.to_core(),
                    rat_terms,
                    range,
                    origin,
                )
                .map_err(map_builder_err)?;
            }
            model::PendingConstraint::Cardinality { vars, sense, rhs } => {
                for &v in &vars {
                    if v.index() >= num_vars {
                        return Err(model::BuildError::UnknownVar(v));
                    }
                }
                let cols: Vec<column::Id> = vars.into_iter().map(model::Var::to_column).collect();
                pb.add_cardinality(cols, sense.to_core(), rhs, origin)
                    .map_err(map_builder_err)?;
            }
        }
        user_row_count = user_row_count.saturating_add(1);
    }

    Ok(user_row_count)
}

fn add_model_levels(
    pb: &mut core_builder::Builder,
    levels: Vec<model::PendingLevel>,
    num_vars: usize,
) -> Result<Vec<model::Sense>, model::BuildError> {
    let mut senses = Vec::with_capacity(levels.len());
    for lvl in levels {
        validate_vars(&lvl.terms, num_vars)?;
        let rat_terms = to_rat_terms(lvl.terms);
        let core_rule = lvl
            .rule
            .to_core()
            .map_err(|_| model::BuildError::Overflow)?;
        pb.add_level(
            lvl.sense.to_core(),
            rat_terms,
            lvl.constant.into_number(),
            core_rule,
        )
        .map_err(map_builder_err)?;
        senses.push(lvl.sense);
    }

    Ok(senses)
}

fn add_model_ties(
    pb: &mut core_builder::Builder,
    ties: Vec<model::PendingTie>,
    num_vars: usize,
) -> Result<(), model::BuildError> {
    for (idx, tie) in ties.into_iter().enumerate() {
        if tie.var.index() >= num_vars {
            return Err(model::BuildError::UnknownVar(tie.var));
        }
        let coord = u32::try_from(idx).map_err(|_| model::BuildError::Overflow)?;
        let scale = match tie.direction {
            model::TieDirection::Minimize => -1_i64,
            model::TieDirection::Maximize => 1_i64,
        };
        pb.tie(metadata::TieEntry::new(
            metadata::TieCoordinate::new(coord),
            tie.var.to_column(),
            scale,
        ))
        .map_err(map_builder_err)?;
    }

    Ok(())
}

fn register_lazy_callbacks(
    lazy: Vec<std::sync::Arc<dyn crate::lazy::LazyCallback>>,
    num_vars: usize,
) -> Result<Vec<model::RegisteredLazy>, model::BuildError> {
    let mut lazy_callbacks = Vec::with_capacity(lazy.len());
    for (idx, cb) in lazy.into_iter().enumerate() {
        let mut support_set = BTreeSet::new();
        for &v in cb.support() {
            if v.index() >= num_vars {
                return Err(model::BuildError::UnknownVar(v));
            }
            support_set.insert(v);
        }
        for &v in cb.owned() {
            if v.index() >= num_vars {
                return Err(model::BuildError::UnknownVar(v));
            }
            if support_set.contains(&v) {
                return Err(model::BuildError::InvalidLazyFamily {
                    reason: "lazy callback variable cannot appear in both support() and owned()",
                });
            }
        }
        let id = u32::try_from(idx).map_err(|_| model::BuildError::Overflow)?;
        lazy_callbacks.push(model::RegisteredLazy { id, callback: cb });
    }

    Ok(lazy_callbacks)
}

fn to_rat_terms(terms: Vec<(model::Var, exact::Rational)>) -> Vec<(column::Id, number::Rational)> {
    terms
        .into_iter()
        .map(|(v, c)| (v.to_column(), c.into_number()))
        .collect()
}

fn validate_vars(
    terms: &[(model::Var, exact::Rational)],
    num_vars: usize,
) -> Result<(), model::BuildError> {
    for &(v, _) in terms {
        if v.index() >= num_vars {
            return Err(model::BuildError::UnknownVar(v));
        }
    }

    Ok(())
}

fn linear_range_from_rats(
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
) -> Result<scalar::LinearRange<number::Rational>, model::BuildError> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => {
            if lo > hi {
                return Err(model::BuildError::EmptyBounds);
            }
            if lo == hi {
                Ok(scalar::LinearRange::Eq(lo.into_number()))
            } else {
                scalar::LinearRange::between(lo.into_number(), hi.into_number())
                    .map_err(|_| model::BuildError::EmptyBounds)
            }
        }
        (Some(lo), None) => Ok(scalar::LinearRange::Ge(lo.into_number())),
        (None, Some(hi)) => Ok(scalar::LinearRange::Le(hi.into_number())),
        (None, None) => Err(model::BuildError::InfiniteConstraint),
    }
}

fn map_builder_err(err: core_builder::Error) -> model::BuildError {
    match err {
        core_builder::Error::Unreachable => model::BuildError::UnreachableRow,
        core_builder::Error::BoundOutOfRange => model::BuildError::BoundOutOfRange,
        core_builder::Error::EmptyBounds => model::BuildError::EmptyBounds,
        core_builder::Error::CoefficientOutOfRange => model::BuildError::CoefficientOutOfRange,
        core_builder::Error::Overflow => model::BuildError::Overflow,
        core_builder::Error::UnknownColumn(col) => {
            model::BuildError::UnknownVar(model::Var::from_column(col))
        }
        core_builder::Error::InvalidIndicator { reason } => {
            model::BuildError::InvalidIndicator { reason }
        }
        core_builder::Error::InvalidCardinality { reason } => {
            model::BuildError::InvalidCardinality { reason }
        }
        core_builder::Error::InvalidTie => model::BuildError::InvalidTie,
        core_builder::Error::Scalar(scalar::ScalarError::CrossedRange) => {
            model::BuildError::EmptyBounds
        }
        core_builder::Error::Scalar(scalar::ScalarError::InfiniteRange) => {
            model::BuildError::InfiniteConstraint
        }
        core_builder::Error::Scalar(scalar::ScalarError::CoefficientLimitExceeded { .. }) => {
            model::BuildError::CoefficientOutOfRange
        }
        core_builder::Error::Scalar(scalar::ScalarError::Overflow) => model::BuildError::Overflow,
        _ => model::BuildError::Internal,
    }
}

pub(crate) fn is_finite_boxed(problem: &problem::Problem) -> bool {
    problem.columns().iter().all(|(_, col)| {
        matches!(col.lower(), column::Side::Finite(_))
            && matches!(col.upper(), column::Side::Finite(_))
    })
}
