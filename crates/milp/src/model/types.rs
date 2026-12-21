//! Enum, hold-rule, and build-error types for [`super::Model`] and [`super::BuiltModel`].

use thiserror::Error;

use milp_core::problem::{constraint, objective};

use super::Var;
use crate::options;

/// Integrality classification of a variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VarKind {
    /// Variable restricted to integer values within its interval.
    Integer,
    /// Variable permitted any exact rational value within its interval.
    Continuous,
}

/// Optimization direction of an objective level.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Sense {
    /// Minimize the objective expression.
    Minimize,
    /// Maximize the objective expression.
    Maximize,
}

impl Sense {
    pub(crate) const fn to_core(self) -> objective::Sense {
        match self {
            Self::Minimize => objective::Sense::Minimize,
            Self::Maximize => objective::Sense::Maximize,
        }
    }
}

/// Binary polarity activating a native indicator constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActiveOn {
    /// Constraint holds when the binary literal equals `0`.
    Zero,
    /// Constraint holds when the binary literal equals `1`.
    One,
}

impl ActiveOn {
    pub(crate) const fn to_core(self) -> constraint::ActiveOn {
        match self {
            Self::Zero => constraint::ActiveOn::Zero,
            Self::One => constraint::ActiveOn::One,
        }
    }
}

/// Logical implication direction of a native indicator constraint.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum IndicatorMode {
    /// Enforce payload when literal takes active polarity (`lit == active_on => payload`, default).
    #[default]
    If,
    /// Enforce active polarity whenever payload holds (`payload => lit == active_on`).
    OnlyIf,
    /// Bi-implication (`lit == active_on <=> payload`).
    Iff,
}

impl IndicatorMode {
    pub(crate) const fn to_core(self) -> constraint::IndicatorMode {
        match self {
            Self::If => constraint::IndicatorMode::If,
            Self::OnlyIf => constraint::IndicatorMode::OnlyIf,
            Self::Iff => constraint::IndicatorMode::Iff,
        }
    }
}

/// Sense of a native binary cardinality constraint `Σ u_s ⋛ rhs`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CardinalitySense {
    /// At most `rhs` variables set to `1` (`Σ u_s <= rhs`).
    AtMost,
    /// At least `rhs` variables set to `1` (`Σ u_s >= rhs`).
    AtLeast,
    /// Exactly `rhs` variables set to `1` (`Σ u_s == rhs`).
    Equal,
}

impl CardinalitySense {
    pub(crate) const fn to_core(self) -> constraint::CardinalitySense {
        match self {
            Self::AtMost => constraint::CardinalitySense::AtMost,
            Self::AtLeast => constraint::CardinalitySense::AtLeast,
            Self::Equal => constraint::CardinalitySense::Equal,
        }
    }
}

/// Deterministic tie-breaking preference on a bounded integer variable among optimal points.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieDirection {
    /// Prefer smaller optimal values.
    Minimize,
    /// Prefer larger optimal values.
    Maximize,
}

/// Exact lexicographic hold rule controlling how a completed priority level constrains later levels.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum HoldRule {
    /// Hold downstream levels strictly at the exact optimal objective value (`slack = 0`).
    #[default]
    Exact,
    /// Allow at most `AbsoluteTolerance` objective degradation from this level's optimum.
    Absolute(options::AbsoluteTolerance),
    /// Allow at most `ToleranceRatio * |z*|` relative objective degradation from this level's
    /// optimum.
    Relative(options::ToleranceRatio),
}

impl HoldRule {
    pub(crate) fn to_core(&self) -> Result<objective::HoldRule, objective::HoldRuleError> {
        match self {
            Self::Exact => Ok(objective::HoldRule::exact()),
            Self::Absolute(abs) => objective::HoldRule::absolute_scalar(abs.value().to_number()),
            Self::Relative(rel) => {
                objective::HoldRule::relative(rel.numerator(), rel.denominator().get())
            }
        }
    }
}

/// Errors returned while adding variables, constraints, objectives, or validating
/// [`super::Model::build`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum BuildError {
    /// Model had no objective level declared (call `minimize`, `maximize`, `add_level`, or `feasibility`).
    #[error("model requires at least one objective level before building")]
    NoObjective,
    /// Variable lower bound exceeded upper bound or integer rounding left an empty domain.
    #[error("variable or constraint range is empty (lower > upper)")]
    EmptyBounds,
    /// Constraint had neither lower nor upper finite bound (`(-∞, +∞)`).
    #[error("linear constraint requires at least one finite bound")]
    InfiniteConstraint,
    /// Row activity cannot reach the specified constraint bounds within column intervals.
    #[error("constraint range cannot be satisfied within variable bounds")]
    UnreachableRow,
    /// Variable bound exceeded the exact engine magnitude limit (`±2^53`).
    #[error("variable bound exceeds exact domain limit (±2^53)")]
    BoundOutOfRange,
    /// Coefficient exceeded the exact engine magnitude limit (`±2^46`).
    #[error("linear coefficient exceeds exact domain limit (±2^46)")]
    CoefficientOutOfRange,
    /// Exact rational or integer clearing arithmetic overflowed supported width.
    #[error("exact arithmetic overflowed while clearing model values")]
    Overflow,
    /// Non-finite floating-point value (`NaN` or `±Infinity`) passed to a builder or expression.
    #[error("floating-point model input must be finite")]
    NonFiniteFloat,
    /// Continuous variable bounds cannot use exclusive/open endpoints such as `0.0..10.0`.
    #[error(
        "continuous variable bounds must be closed (`..=`), lower-bounded (`..`), upper-bounded (`..=`), or free (`..`)"
    )]
    OpenContinuousBound,
    /// Referenced a variable handle not present in this [`super::Model`].
    #[error("referenced variable does not belong to this model")]
    UnknownVar(Var),
    /// Native indicator constraint failed structural validation.
    #[error("invalid indicator constraint: {reason}")]
    InvalidIndicator {
        /// Diagnostic detail.
        reason: &'static str,
    },
    /// Native cardinality constraint failed structural validation.
    #[error("invalid cardinality constraint: {reason}")]
    InvalidCardinality {
        /// Diagnostic detail.
        reason: &'static str,
    },
    /// Tie-breaking rule referenced an invalid or unbounded/continuous variable.
    #[error("tie-break variables must be bounded integers")]
    InvalidTie,
    /// Lazy callback registration violated disjoint `support()` / `owned()` or range rules.
    #[error("invalid lazy callback specification: {reason}")]
    InvalidLazyFamily {
        /// Diagnostic detail.
        reason: &'static str,
    },
    /// Internal structural builder fault.
    #[error("internal model builder invariant error")]
    Internal,
}
