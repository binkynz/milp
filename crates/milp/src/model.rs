//! Exact LP and MILP modeling types, validated bounds/ranges, [`Builder`], and immutable [`Model`].

mod bounds;
mod construct;
mod lower;
#[cfg(test)]
mod tests;

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use thiserror::Error;

use milp_core::model::{column as core_column, level, problem, tie};
use milp_core::{domain, scale};
use milp_exact::number;

pub use self::bounds::{Bounds, BoundsError, LinearRange, Range};
use crate::solve::{driver, lazy as lazy_adapter};
use crate::{exact, exec, lazy, lp, options, solve};

/// Opaque variable handle minted by [`Builder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based insertion index of this variable.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) fn to_column(self) -> core_column::Id {
        core_column::Id::new(self.0)
    }

    pub(crate) fn from_column(id: core_column::Id) -> Self {
        Self(id.get())
    }
}

/// Opaque linear constraint handle minted by [`Builder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Constraint(u32);

impl Constraint {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based insertion index of this constraint.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opaque lexicographic objective level handle minted by [`Builder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LevelId(u32);

impl LevelId {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based lexicographic priority index (`0` is highest priority).
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub(crate) fn to_internal(self) -> level::Id {
        level::Id::new(self.0)
    }
}

/// Integrality domain of a variable.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VarKind {
    /// Variable must take an integer value.
    Integer,
    /// Variable may take any exact rational value within its bounds.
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

/// Tie-breaking direction among solutions with identical objective values.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TieDirection {
    /// Prefer larger coordinate values.
    Maximize,
    /// Prefer smaller coordinate values.
    Minimize,
}

/// Binary literal value on which an indicator constraint activates.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActiveOn {
    /// The linear constraint is enforced whenever `literal == 0`.
    Zero,
    /// The linear constraint is enforced whenever `literal == 1`.
    One,
}

/// Rule controlling how a finished lexicographic level constrains subsequent levels.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HoldRule {
    /// Hold the level exactly at its achieved value.
    Exact,
    /// Allow subsequent levels to degrade this level by at most the given exact non-negative
    /// rational amount.
    AbsoluteTolerance(options::AbsoluteTolerance),
    /// Allow subsequent levels to degrade this level by `ratio * |value|` in exact rational arithmetic.
    RelativeTolerance(options::ToleranceRatio),
}

impl HoldRule {
    /// Returns [`HoldRule::Exact`].
    #[must_use]
    pub const fn exact() -> Self {
        Self::Exact
    }

    /// Constructs [`HoldRule::AbsoluteTolerance`] from any non-negative exact [`exact::Scalar`]
    /// (`i64`, [`exact::Rational`], or [`exact::Decimal`]).
    ///
    /// Fails with [`options::ToleranceError::Negative`] if `amount < 0` or
    /// [`options::ToleranceError::OutOfRange`] if the reduced numerator or denominator exceeds
    /// `i128::MAX`.
    pub fn absolute<T: exact::Scalar>(amount: T) -> Result<Self, options::ToleranceError> {
        options::AbsoluteTolerance::from_scalar(amount).map(Self::AbsoluteTolerance)
    }

    /// Returns [`HoldRule::RelativeTolerance`] for `ratio`.
    #[must_use]
    pub const fn relative(ratio: options::ToleranceRatio) -> Self {
        Self::RelativeTolerance(ratio)
    }
}

/// Errors returned while constructing a [`Model`] via [`Builder`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum BuildError {
    /// Invalid variable bounds or constraint range.
    #[error(transparent)]
    Bounds(#[from] BoundsError),
    /// Exact rational or decimal row scaling failed.
    #[error(transparent)]
    Scaling(#[from] exact::ScalingError),
    /// Referenced a variable handle not created by this builder.
    #[error("unknown variable index {}", .0.index())]
    UnknownVar(Var),
    /// Variable name is empty, duplicate, or contains whitespace or non-printable characters.
    #[error("invalid variable name: {reason}")]
    InvalidName {
        /// Reason the name was rejected.
        reason: &'static str,
    },
    /// Linear coefficient, offset, or activity overflowed exact arithmetic.
    #[error("coefficient, offset, or activity overflowed exact arithmetic")]
    Overflow,
    /// Linear coefficient exceeded `±2^46`.
    #[error("coefficient {coefficient} exceeds the exact engine limit")]
    CoefficientLimitExceeded {
        /// Out-of-range coefficient value.
        coefficient: i64,
    },
    /// A constraint is unreachable over its variables' bounds.
    #[error("constraint is unreachable over its variables' bounds")]
    UnreachableRow,
    /// Clipped row or objective activity exceeded `±2^53`.
    #[error("row or objective activity exceeded the exact engine bound limit")]
    ActivityLimitExceeded,
    /// Indicator constraint failed validation.
    #[error("invalid indicator constraint: {reason}")]
    InvalidIndicator {
        /// Plain explanation of why the indicator was rejected.
        reason: &'static str,
    },
    /// Tie-break coordinate referenced a continuous or unbounded variable.
    #[error("invalid tie-break: {reason}")]
    InvalidTieBreak {
        /// Plain explanation of why the tie-break was rejected.
        reason: &'static str,
    },
    /// Lazy constraint family violated registration invariants.
    #[error("invalid lazy family: {reason}")]
    InvalidLazyFamily {
        /// Plain explanation of why the lazy family was rejected.
        reason: &'static str,
    },
    /// Tried to mix `set_objective` with `add_level` or call `set_objective` twice.
    #[error("objective already set; cannot mix set_objective with add_level")]
    ObjectiveAlreadySet,
    /// Called `build()` without adding any objective or level.
    #[error("model has no objective levels")]
    NoObjective,
    /// Model exceeded internal 32-bit index capacity.
    #[error("model exceeded maximum count of {kind}")]
    TooManyItems {
        /// Name of the item category that overflowed.
        kind: &'static str,
    },
    /// Internal model builder invariant failed.
    #[error("internal model invariant failed")]
    Invariant(#[source] solve::InvariantError),
}

/// Immutable, cheaply cloneable exact LP/MILP model ready to solve.
///
/// Models with exclusively continuous variables, a single objective level, and no lazy constraint
/// families are solved directly by the exact dual simplex engine with zero branch-and-bound
/// overhead when solved via [`Model::solve`].
#[derive(Clone)]
pub struct Model {
    problem: Arc<problem::MipProblem>,
    user_row_count: usize,
    senses: Vec<Sense>,
    names: Vec<Option<String>>,
    lazy_specs: Vec<lazy_adapter::FamilySpec>,
    rescale: Option<Arc<scale::Rescale>>,
    row_scales: Option<Arc<Vec<number::Rational>>>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("num_levels", &self.num_levels())
            .field("is_boxed", &self.is_boxed())
            .field("is_pure_lp", &self.is_pure_lp())
            .field("lazy_families", &self.lazy_specs.len())
            .finish()
    }
}

impl Model {
    pub(crate) fn from_parts(
        problem: Arc<problem::MipProblem>,
        user_row_count: usize,
        senses: Vec<Sense>,
        names: Vec<Option<String>>,
        lazy_specs: Vec<lazy_adapter::FamilySpec>,
        rescale: Option<Arc<scale::Rescale>>,
        row_scales: Option<Arc<Vec<number::Rational>>>,
    ) -> Self {
        Self {
            problem,
            user_row_count,
            senses,
            names,
            lazy_specs,
            rescale,
            row_scales,
        }
    }

    /// Returns the number of variables in this model.
    pub fn num_vars(&self) -> usize {
        self.problem.columns().len()
    }

    /// Returns the number of user-added linear constraints in this model.
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.user_row_count
    }

    /// Returns `true` if `constraint` is within this model's user-added constraint index range.
    #[must_use]
    pub const fn contains_constraint(&self, constraint: Constraint) -> bool {
        constraint.index() < self.user_row_count
    }

    /// Returns the number of lexicographic objective levels in this model.
    pub fn num_levels(&self) -> usize {
        self.senses.len()
    }

    /// Returns the caller-assigned name of `var`, or `None` if `var` is unnamed or unknown.
    pub fn var_name(&self, var: Var) -> Option<&str> {
        self.names.get(var.index()).and_then(Option::as_deref)
    }

    /// Returns `true` if every variable in this model has finite lower and upper bounds.
    pub fn is_boxed(&self) -> bool {
        self.problem.boxed()
    }

    /// Returns `true` if this model is a pure linear program (all variables continuous, a single
    /// objective level, no indicators, and no lazy constraint families).
    pub fn is_pure_lp(&self) -> bool {
        self.senses.len() == 1
            && self.lazy_specs.is_empty()
            && self.problem.indicators().records().is_empty()
            && self
                .problem
                .columns()
                .iter()
                .all(|(_, col)| col.integrality() == core_column::Integrality::Continuous)
    }

    /// Lowers a pure single-level LP [`Model`] into a warm-started incremental [`lp::Solver`].
    ///
    /// Map handles from this model with [`lp::Solver::var_for`] and [`lp::Solver::row_for`].
    /// Fails with [`lp::Error::NotPureLp`] if the model contains integer variables, indicator
    /// constraints, lazy families, or multiple objective levels.
    pub fn to_lp_solver(&self) -> Result<lp::Solver, lp::Error> {
        lp::Solver::from_model(self)
    }

    /// Consumes a pure single-level LP [`Model`] into a warm-started incremental [`lp::Solver`].
    ///
    /// Fails with [`lp::Error::NotPureLp`] if the model contains integer variables, indicator
    /// constraints, lazy families, or multiple objective levels.
    pub fn into_lp_solver(self) -> Result<lp::Solver, lp::Error> {
        self.to_lp_solver()
    }

    /// Solves the model under `options`.
    ///
    /// Pure LPs (`self.is_pure_lp()`) automatically dispatch directly to the exact dual simplex
    /// engine with zero branch-and-bound overhead. Guarantees identical trajectories and results
    /// across runs whenever `options.limits.time_limit` and `options.runtime.cancel` are `None`.
    pub fn solve(&self, options: &options::Options) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve(self, options, &[], None, None)
    }

    /// Solves the model while observing a cooperative [`exec::CancelToken`].
    pub fn solve_with_cancel(
        &self,
        options: &options::Options,
        cancel: &exec::CancelToken,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve(self, options, &[], Some(cancel), None)
    }

    /// Solves the model while delivering read-only [`solve::ProgressEvent`] notifications to `observer`.
    pub fn solve_with_observer(
        &self,
        options: &options::Options,
        observer: &mut dyn solve::Observer,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve(self, options, &[], None, Some(observer))
    }

    /// Solves the model starting from one or more caller-supplied integral [`solve::WarmStart`]s.
    ///
    /// Every warm start is checked against bounds, rows, lazy families, and exact continuous
    /// completion before search starts.
    pub fn solve_with_warm_starts(
        &self,
        options: &options::Options,
        warm_starts: &[solve::WarmStart],
        observer: Option<&mut dyn solve::Observer>,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve(self, options, warm_starts, None, observer)
    }

    /// Solves the model with proof recording enabled and attaches a [`crate::certificate::Certificate`]
    /// to the returned [`solve::Outcome`].
    ///
    /// Supports both single-worker inline execution and deterministic parallel execution via
    /// [`options::CertifiedOptions::execution`]. Fails fast with
    /// [`solve::SolveError::LazyUnsupportedInCertified`] if this model has any registered
    /// [`crate::lazy::LazyFamily`], or [`solve::SolveError::IncompatibleOptions`] if the model
    /// requires non-identity column or objective rescaling.
    pub fn solve_certified(
        &self,
        options: &options::CertifiedOptions,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve_certified(self, options, None, None)
    }

    /// Certified solve variant observing a cooperative [`exec::CancelToken`].
    pub fn solve_certified_with_cancel(
        &self,
        options: &options::CertifiedOptions,
        cancel: &exec::CancelToken,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve_certified(self, options, Some(cancel), None)
    }

    /// Certified solve variant that also streams read-only events to `observer`.
    pub fn solve_certified_with_observer(
        &self,
        options: &options::CertifiedOptions,
        observer: &mut dyn solve::Observer,
    ) -> Result<solve::Outcome, solve::SolveError> {
        driver::solve_certified(self, options, None, Some(observer))
    }

    pub(crate) fn base_problem(&self) -> &Arc<problem::MipProblem> {
        &self.problem
    }

    pub(crate) fn senses(&self) -> &[Sense] {
        &self.senses
    }

    #[cfg(feature = "vipr")]
    pub(crate) fn names(&self) -> &[Option<String>] {
        &self.names
    }

    pub(crate) fn lazy_specs(&self) -> &[lazy_adapter::FamilySpec] {
        &self.lazy_specs
    }

    pub(crate) fn rescale(&self) -> Option<&Arc<scale::Rescale>> {
        self.rescale.as_ref()
    }

    pub(crate) fn row_scales(&self) -> Option<&[number::Rational]> {
        self.row_scales.as_deref().map(Vec::as_slice)
    }
}

pub(super) struct PendingVar {
    pub(super) bounds: Bounds,
    pub(super) kind: VarKind,
    pub(super) col_scale: number::Rational,
    pub(super) name: Option<String>,
}

#[derive(Clone, Copy)]
pub(super) struct NativeIndicator {
    pub(super) literal: core_column::Id,
    pub(super) forced: core_column::Id,
}

pub(super) struct PendingRow {
    pub(super) terms: Vec<(core_column::Id, i64)>,
    pub(super) range: domain::Range,
    pub(super) indicator: Option<NativeIndicator>,
    pub(super) row_scale: number::Rational,
}

pub(super) struct LevelScale {
    pub(super) sigma: number::Rational,
    pub(super) constant: number::Rational,
}

pub(super) struct PendingLevel {
    pub(super) sense: Sense,
    pub(super) terms: Vec<(core_column::Id, i64)>,
    pub(super) offset: i64,
    pub(super) scale: Option<LevelScale>,
    pub(super) hold: HoldRule,
}

pub(super) struct PendingLazy {
    pub(super) family: Arc<dyn lazy::LazyFamily>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ObjectiveRegistration {
    #[default]
    Unset,
    Single,
}

/// Incremental builder for an exact [`Model`].
#[derive(Default)]
pub struct Builder {
    pub(super) vars: Vec<PendingVar>,
    pub(super) used_names: BTreeSet<String>,
    pub(super) rows: Vec<PendingRow>,
    pub(super) levels: Vec<PendingLevel>,
    pub(super) single_objective: ObjectiveRegistration,
    pub(super) ties: Vec<tie::Entry>,
    pub(super) next_tie_coord: u32,
    pub(super) lazy_families: Vec<PendingLazy>,
}
