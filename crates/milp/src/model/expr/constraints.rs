//! Validated linear, indicator, and cardinality constraint specifications and helper constructors.

use super::{IntoLinearExpr, IntoRhs};
use crate::model::bounds;
use crate::{exact, model};

/// Validated linear constraint specification `lower <= a^T x <= upper`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinearConstraint {
    terms: Vec<(model::Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
    error: Option<model::BuildError>,
}

pub(crate) type LinearConstraintParts = (
    Vec<(model::Var, exact::Rational)>,
    Option<exact::Rational>,
    Option<exact::Rational>,
);

impl LinearConstraint {
    pub(super) fn new(
        terms: Vec<(model::Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Self {
        Self {
            terms,
            lower,
            upper,
            error: None,
        }
    }

    pub(super) fn from_error(err: model::BuildError) -> Self {
        Self {
            terms: Vec::new(),
            lower: None,
            upper: None,
            error: Some(err),
        }
    }

    pub(crate) fn into_parts(self) -> Result<LinearConstraintParts, model::BuildError> {
        if let Some(err) = self.error {
            return Err(err);
        }

        Ok((self.terms, self.lower, self.upper))
    }

    /// Returns the linear `(Var, &Rational)` terms in canonical variable order.
    pub fn terms(&self) -> &[(model::Var, exact::Rational)] {
        &self.terms
    }

    /// Returns the inclusive rational lower bound, if any.
    #[must_use]
    pub const fn lower(&self) -> Option<&exact::Rational> {
        self.lower.as_ref()
    }

    /// Returns the inclusive rational upper bound, if any.
    #[must_use]
    pub const fn upper(&self) -> Option<&exact::Rational> {
        self.upper.as_ref()
    }
}

/// Constructs `lhs <= rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn le(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().le(rhs)
}

/// Constructs `lhs >= rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn ge(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().ge(rhs)
}

/// Constructs `lhs == rhs` from any [`IntoLinearExpr`] and right-hand side [`IntoRhs`].
#[must_use]
pub fn eq(lhs: impl IntoLinearExpr, rhs: impl IntoRhs) -> LinearConstraint {
    lhs.into_linear_expr().eq(rhs)
}

/// Constructs `lhs in range` (`lo..=hi`, `lo..`, or `..=hi`) from any [`IntoLinearExpr`].
#[must_use]
pub fn range(lhs: impl IntoLinearExpr, bounds: impl bounds::ConstraintRange) -> LinearConstraint {
    lhs.into_linear_expr().in_range(bounds)
}

/// Sums any [`IntoLinearExpr`] slice, array, or iterator into a [`super::LinearExpr`].
#[must_use]
pub fn sum(input: impl IntoLinearExpr) -> super::LinearExpr {
    super::LinearExpr::sum(input)
}

/// Binary literal activation trigger (`var == 0` or `var == 1`) for an indicator constraint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Trigger {
    literal: model::Var,
    active_on: model::ActiveOn,
}

impl Trigger {
    /// Constructs an activation trigger matching `literal == active_on`.
    #[must_use]
    pub const fn new(literal: model::Var, active_on: model::ActiveOn) -> Self {
        Self { literal, active_on }
    }

    /// Returns the trigger binary variable.
    #[must_use]
    pub const fn literal(self) -> model::Var {
        self.literal
    }

    /// Returns the required polarity ([`ActiveOn::Zero`](model::ActiveOn::Zero) or
    /// [`ActiveOn::One`](model::ActiveOn::One)).
    #[must_use]
    pub const fn active_on(self) -> model::ActiveOn {
        self.active_on
    }

    /// Builds a forward indicator constraint `self => consequence`
    /// ([`IndicatorMode::If`](model::IndicatorMode::If)).
    #[must_use]
    pub const fn implies(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::If, consequence)
    }

    /// Builds a reverse indicator constraint `consequence => self`
    /// ([`IndicatorMode::OnlyIf`](model::IndicatorMode::OnlyIf)).
    #[must_use]
    pub const fn only_if(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::OnlyIf, consequence)
    }

    /// Builds a biconditional indicator constraint `self <=> consequence`
    /// ([`IndicatorMode::Iff`](model::IndicatorMode::Iff)).
    #[must_use]
    pub const fn iff(self, consequence: LinearConstraint) -> IndicatorConstraint {
        IndicatorConstraint::new(self, model::IndicatorMode::Iff, consequence)
    }
}

impl From<(model::Var, model::ActiveOn)> for Trigger {
    fn from((literal, active_on): (model::Var, model::ActiveOn)) -> Self {
        Self::new(literal, active_on)
    }
}

/// Conditional indicator constraint linking a binary [`Trigger`] to a [`LinearConstraint`]
/// consequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IndicatorConstraint {
    trigger: Trigger,
    mode: model::IndicatorMode,
    consequence: LinearConstraint,
}

impl IndicatorConstraint {
    /// Constructs an indicator constraint linking `trigger` to `consequence` under `mode`.
    #[must_use]
    pub const fn new(
        trigger: Trigger,
        mode: model::IndicatorMode,
        consequence: LinearConstraint,
    ) -> Self {
        Self {
            trigger,
            mode,
            consequence,
        }
    }

    /// Overrides the logical implication [`IndicatorMode`](model::IndicatorMode).
    #[must_use]
    pub const fn with_mode(mut self, mode: model::IndicatorMode) -> Self {
        self.mode = mode;
        self
    }

    /// Returns the binary trigger.
    #[must_use]
    pub const fn trigger(&self) -> Trigger {
        self.trigger
    }

    /// Returns the logical implication mode.
    #[must_use]
    pub const fn mode(&self) -> model::IndicatorMode {
        self.mode
    }

    /// Returns the consequence linear constraint.
    #[must_use]
    pub const fn consequence(&self) -> &LinearConstraint {
        &self.consequence
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Trigger, model::IndicatorMode, LinearConstraintParts), model::BuildError> {
        let parts = self.consequence.into_parts()?;

        Ok((self.trigger, self.mode, parts))
    }
}

/// Native binary cardinality constraint `Σ vars ⋛ rhs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CardinalityConstraint {
    vars: Vec<model::Var>,
    sense: model::CardinalitySense,
    rhs: u32,
}

impl CardinalityConstraint {
    /// Constructs a native binary cardinality constraint over `vars`.
    #[must_use]
    pub fn new(
        vars: impl IntoIterator<Item = model::Var>,
        sense: model::CardinalitySense,
        rhs: u32,
    ) -> Self {
        Self {
            vars: vars.into_iter().collect(),
            sense,
            rhs,
        }
    }

    /// Constructs `Σ vars <= rhs`.
    #[must_use]
    pub fn at_most(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::AtMost, rhs)
    }

    /// Constructs `Σ vars >= rhs`.
    #[must_use]
    pub fn at_least(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::AtLeast, rhs)
    }

    /// Constructs `Σ vars == rhs`.
    #[must_use]
    pub fn equal(vars: impl IntoIterator<Item = model::Var>, rhs: u32) -> Self {
        Self::new(vars, model::CardinalitySense::Equal, rhs)
    }

    /// Returns the participating binary variables.
    #[must_use]
    pub fn vars(&self) -> &[model::Var] {
        &self.vars
    }

    /// Returns the cardinality comparison sense.
    #[must_use]
    pub const fn sense(&self) -> model::CardinalitySense {
        self.sense
    }

    /// Returns the integer right-hand side bound.
    #[must_use]
    pub const fn rhs(&self) -> u32 {
        self.rhs
    }
}

/// Sealed constraint representation accepted by [`Model::constrain`](model::Model::constrain) and
/// [`Model::constrain_all`](model::Model::constrain_all).
pub trait IntoConstraint: sealed_constraint::Sealed {}

mod sealed_constraint {
    use crate::model;

    pub trait Sealed {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError>;
    }

    impl Sealed for super::LinearConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            let (terms, lower, upper) = self.into_parts()?;

            Ok(model::LoweredConstraint(model::PendingConstraint::Linear {
                terms,
                lower,
                upper,
            }))
        }
    }

    impl Sealed for super::IndicatorConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            let (trigger, mode, (terms, lower, upper)) = self.into_parts()?;

            Ok(model::LoweredConstraint(
                model::PendingConstraint::Indicator {
                    literal: trigger.literal(),
                    active_on: trigger.active_on(),
                    mode,
                    terms,
                    lower,
                    upper,
                },
            ))
        }
    }

    impl Sealed for super::CardinalityConstraint {
        fn into_pending(self) -> Result<model::LoweredConstraint, model::BuildError> {
            Ok(model::LoweredConstraint(
                model::PendingConstraint::Cardinality {
                    vars: self.vars,
                    sense: self.sense,
                    rhs: self.rhs,
                },
            ))
        }
    }
}

impl IntoConstraint for LinearConstraint {}
impl IntoConstraint for IndicatorConstraint {}
impl IntoConstraint for CardinalityConstraint {}
