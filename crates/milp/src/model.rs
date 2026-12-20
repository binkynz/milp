//! Exact LP and MILP modeling DSL: [`Model`], operator expressions, native indicator and cardinality
//! constraints, lexicographic objectives, and validated [`BuiltModel`] execution handles.
//!
//! Build problems ergonomically with [`Model::new`], [`Model::int_var`], [`Model::bin_var`],
//! [`Model::real_var`], [`Model::constrain`], [`Model::indicator`], [`Model::cardinality`],
//! [`Model::minimize`] / [`Model::maximize`] / [`Model::add_level`], then finalize via a single
//! fallible [`Model::build`] into an immutable, `Send + Sync` [`BuiltModel`].

mod bounds;
mod build;
mod expr;

use std::fmt;
use std::sync::Arc;

use thiserror::Error;

use milp_core::problem::{self, column, constraint, objective};

pub(crate) use self::bounds::RawVarBounds;
pub use self::bounds::{Bounds, ConstraintRange, IntBounds, RealBounds};
pub(crate) use self::expr::coerce_coeff;
pub use self::expr::{
    CardinalityConstraint, ExprTerm, IndicatorConstraint, IntoCoeff, IntoConstraint,
    IntoLinearExpr, IntoRhs, LinearConstraint, LinearExpr, Trigger, eq, ge, le, range, sum,
};
use crate::outcome::driver;
use crate::{exact, exec, lazy, lp, options, outcome};

#[doc(inline)]
pub use crate::constraint;

/// Opaque variable handle minted by [`Model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }
    pub(crate) fn to_column(self) -> column::Id {
        column::Id::new(self.0)
    }
    pub(crate) fn from_column(col: column::Id) -> Self {
        Self(col.get())
    }

    /// Returns the zero-based variable insertion index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Builds a binary activation [`Trigger`] matching `self == 0`.
    #[must_use]
    pub const fn is_zero(self) -> Trigger {
        Trigger::new(self, ActiveOn::Zero)
    }

    /// Builds a binary activation [`Trigger`] matching `self == 1`.
    #[must_use]
    pub const fn is_one(self) -> Trigger {
        Trigger::new(self, ActiveOn::One)
    }
}

/// Opaque constraint handle minted by [`Model`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Constraint(u32);

impl Constraint {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based constraint index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opaque lexicographic objective priority handle (`0` is highest priority).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LevelId(u32);

impl LevelId {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }
    pub(crate) fn to_core(self) -> objective::LevelId {
        objective::LevelId::new(self.0)
    }

    /// Returns the zero-based lexicographic priority index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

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

/// Errors returned while adding variables, constraints, objectives, or validating [`Model::build`].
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
    /// Referenced a variable handle not present in this [`Model`].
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

pub(crate) struct VarSpec {
    pub(crate) bounds: bounds::RawVarBounds,
    pub(crate) kind: VarKind,
    pub(crate) name: Option<String>,
}

#[doc(hidden)]
/// Lowered internal constraint representation queued in [`Model`].
pub struct LoweredConstraint(pub(crate) PendingConstraint);

pub(crate) enum PendingConstraint {
    Linear {
        terms: Vec<(Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    },
    Indicator {
        literal: Var,
        active_on: ActiveOn,
        mode: IndicatorMode,
        terms: Vec<(Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    },
    Cardinality {
        vars: Vec<Var>,
        sense: CardinalitySense,
        rhs: u32,
    },
}

pub(crate) struct PendingLevel {
    pub(crate) sense: Sense,
    pub(crate) terms: Vec<(Var, exact::Rational)>,
    pub(crate) constant: exact::Rational,
    pub(crate) rule: HoldRule,
}

pub(crate) struct PendingTie {
    pub(crate) var: Var,
    pub(crate) direction: TieDirection,
}

#[derive(Clone)]
pub(crate) struct RegisteredLazy {
    pub(crate) id: u32,
    pub(crate) callback: Arc<dyn lazy::LazyCallback>,
}

/// Mutable LP/MILP formulation builder constructing an exact, canonical [`BuiltModel`].
#[derive(Default)]
pub struct Model {
    vars: Vec<VarSpec>,
    constraints: Vec<PendingConstraint>,
    levels: Vec<PendingLevel>,
    ties: Vec<PendingTie>,
    lazy: Vec<Arc<dyn lazy::LazyCallback>>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Model")
            .field("num_vars", &self.vars.len())
            .field("num_constraints", &self.constraints.len())
            .field("num_levels", &self.levels.len())
            .field("num_lazy", &self.lazy.len())
            .finish()
    }
}

impl Model {
    /// Creates an empty optimization model builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an integer variable constrained to `bounds` (`0..=10`, `0..10`, `0..`, `..=10`, `..`).
    pub fn int_var(&mut self, bounds: impl bounds::IntBounds) -> Result<Var, BuildError> {
        let pair = bounds.into_raw_int_bounds()?;
        self.push_var(RawVarBounds::from_pair(pair), VarKind::Integer, None)
    }

    /// Adds a named integer variable constrained to `bounds`.
    pub fn int_var_named(
        &mut self,
        name: impl Into<String>,
        bounds: impl bounds::IntBounds,
    ) -> Result<Var, BuildError> {
        let pair = bounds.into_raw_int_bounds()?;
        self.push_var(
            RawVarBounds::from_pair(pair),
            VarKind::Integer,
            Some(name.into()),
        )
    }

    /// Adds a binary `{0, 1}` integer variable.
    pub fn bin_var(&mut self) -> Result<Var, BuildError> {
        self.int_var(0..=1)
    }

    /// Adds a named binary `{0, 1}` integer variable.
    pub fn bin_var_named(&mut self, name: impl Into<String>) -> Result<Var, BuildError> {
        self.int_var_named(name, 0..=1)
    }

    /// Adds a continuous variable constrained to `bounds` (`0.0..=10.0`, `0.0..`, `0..=10`, `..`,
    /// or [`exact::Rational`] / [`exact::Decimal`] intervals).
    pub fn real_var(&mut self, bounds: impl bounds::RealBounds) -> Result<Var, BuildError> {
        let pair = bounds.into_raw_real_bounds()?;
        self.push_var(RawVarBounds::from_pair(pair), VarKind::Continuous, None)
    }

    /// Adds a named continuous variable constrained to `bounds`.
    pub fn real_var_named(
        &mut self,
        name: impl Into<String>,
        bounds: impl bounds::RealBounds,
    ) -> Result<Var, BuildError> {
        let pair = bounds.into_raw_real_bounds()?;
        self.push_var(
            RawVarBounds::from_pair(pair),
            VarKind::Continuous,
            Some(name.into()),
        )
    }

    /// Assigns or replaces the optional name attached to `var`.
    pub fn set_var_name(&mut self, var: Var, name: impl Into<String>) -> Result<(), BuildError> {
        let Some(spec) = self.vars.get_mut(var.index()) else {
            return Err(BuildError::UnknownVar(var));
        };
        spec.name = Some(name.into());
        Ok(())
    }

    /// Adds a linear, indicator, or cardinality constraint (`LinearConstraint`,
    /// [`IndicatorConstraint`], [`CardinalityConstraint`], or [`constraint!`]).
    pub fn constrain(
        &mut self,
        constraint: impl expr::IntoConstraint,
    ) -> Result<Constraint, BuildError> {
        let pending = constraint.into_pending()?.0;
        let slot = u32::try_from(self.constraints.len()).map_err(|_| BuildError::Overflow)?;
        self.constraints.push(pending);
        Ok(Constraint::from_slot(slot))
    }

    /// Adds every constraint yielded by `constraints`.
    pub fn constrain_all<C: expr::IntoConstraint>(
        &mut self,
        constraints: impl IntoIterator<Item = C>,
    ) -> Result<Vec<Constraint>, BuildError> {
        constraints.into_iter().map(|c| self.constrain(c)).collect()
    }

    /// Adds a native indicator constraint `trigger => payload` (`z.is_zero()`, `z.is_one()`, or
    /// `(z, ActiveOn)`).
    pub fn indicator(
        &mut self,
        trigger: impl Into<expr::Trigger>,
        payload: expr::LinearConstraint,
    ) -> Result<Constraint, BuildError> {
        self.constrain(trigger.into().implies(payload))
    }

    /// Adds a native indicator constraint with an explicit [`IndicatorMode`] (`If`, `OnlyIf`, `Iff`).
    pub fn indicator_with_mode(
        &mut self,
        trigger: impl Into<expr::Trigger>,
        mode: IndicatorMode,
        payload: expr::LinearConstraint,
    ) -> Result<Constraint, BuildError> {
        self.constrain(expr::IndicatorConstraint::new(
            trigger.into(),
            mode,
            payload,
        ))
    }

    /// Adds a native binary cardinality constraint `Σ vars ⋛ rhs`.
    pub fn cardinality(
        &mut self,
        vars: impl IntoIterator<Item = Var>,
        sense: CardinalitySense,
        rhs: u32,
    ) -> Result<Constraint, BuildError> {
        self.constrain(expr::CardinalityConstraint::new(vars, sense, rhs))
    }

    /// Registers a deterministic lazy constraint callback invoked during search.
    pub fn lazy_callback(
        &mut self,
        callback: impl lazy::LazyCallback + 'static,
    ) -> Result<(), BuildError> {
        self.lazy.push(Arc::new(callback));
        Ok(())
    }

    /// Appends a minimization objective level with exact hold (`HoldRule::Exact`).
    pub fn minimize(&mut self, expr: impl expr::IntoLinearExpr) -> Result<LevelId, BuildError> {
        self.add_level(Sense::Minimize, expr, HoldRule::Exact)
    }

    /// Appends a maximization objective level with exact hold (`HoldRule::Exact`).
    pub fn maximize(&mut self, expr: impl expr::IntoLinearExpr) -> Result<LevelId, BuildError> {
        self.add_level(Sense::Maximize, expr, HoldRule::Exact)
    }

    /// Appends a minimization objective level with an explicit [`HoldRule`].
    pub fn minimize_held(
        &mut self,
        expr: impl expr::IntoLinearExpr,
        hold: HoldRule,
    ) -> Result<LevelId, BuildError> {
        self.add_level(Sense::Minimize, expr, hold)
    }

    /// Appends a maximization objective level with an explicit [`HoldRule`].
    pub fn maximize_held(
        &mut self,
        expr: impl expr::IntoLinearExpr,
        hold: HoldRule,
    ) -> Result<LevelId, BuildError> {
        self.add_level(Sense::Maximize, expr, hold)
    }

    /// Appends a lexicographic objective level with explicit [`Sense`], expression, and [`HoldRule`].
    pub fn add_level(
        &mut self,
        sense: Sense,
        expr: impl expr::IntoLinearExpr,
        hold: HoldRule,
    ) -> Result<LevelId, BuildError> {
        let (terms, constant) = expr.into_linear_expr().into_parts()?;
        let slot = u32::try_from(self.levels.len()).map_err(|_| BuildError::Overflow)?;
        self.levels.push(PendingLevel {
            sense,
            terms,
            constant,
            rule: hold,
        });
        Ok(LevelId::from_slot(slot))
    }

    /// Registers a zero-cost feasibility objective level (`min 0`).
    pub fn feasibility(&mut self) -> Result<LevelId, BuildError> {
        self.minimize(expr::LinearExpr::zero())
    }

    /// Appends a deterministic tie-break rule applied after all explicit objective levels settle.
    pub fn add_tie_break(&mut self, var: Var, direction: TieDirection) -> Result<(), BuildError> {
        self.ties.push(PendingTie { var, direction });
        Ok(())
    }

    /// Validates all domains, constraints, objectives, and lazy callbacks, producing an immutable
    /// canonical [`BuiltModel`].
    pub fn build(self) -> Result<BuiltModel, BuildError> {
        build::build_model(self)
    }

    fn push_var(
        &mut self,
        bounds: bounds::RawVarBounds,
        kind: VarKind,
        name: Option<String>,
    ) -> Result<Var, BuildError> {
        let slot = u32::try_from(self.vars.len()).map_err(|_| BuildError::Overflow)?;
        self.vars.push(VarSpec { bounds, kind, name });
        Ok(Var::from_slot(slot))
    }
}

pub(crate) fn extract_real_bounds(bounds: impl RealBounds) -> Result<RawVarBounds, BuildError> {
    bounds.into_raw_real_bounds().map(RawVarBounds::from_pair)
}

/// Immutable, validated canonical model ready for solving, exact LP lowering, or checking.
#[derive(Clone)]
pub struct BuiltModel {
    problem: Arc<problem::Problem>,
    user_row_count: usize,
    senses: Vec<Sense>,
    names: Vec<Option<String>>,
    lazy: Vec<RegisteredLazy>,
}

impl fmt::Debug for BuiltModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuiltModel")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("num_levels", &self.num_levels())
            .field("is_boxed", &self.is_boxed())
            .field("is_pure_lp", &self.is_pure_lp())
            .field("lazy_callbacks", &self.lazy.len())
            .finish()
    }
}

impl BuiltModel {
    #[cfg(feature = "mps")]
    pub(crate) fn from_core(
        problem: Arc<problem::Problem>,
        user_row_count: usize,
        senses: Vec<Sense>,
        names: Vec<Option<String>>,
    ) -> Self {
        Self {
            problem,
            user_row_count,
            senses,
            names,
            lazy: Vec::new(),
        }
    }

    /// Returns the number of structural variables in this model.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.problem.columns().len()
    }

    /// Returns the number of user-declared constraints (linear, indicator, and cardinality).
    #[must_use]
    pub const fn num_rows(&self) -> usize {
        self.user_row_count
    }

    /// Returns the number of lexicographic objective levels (`>= 1`).
    #[must_use]
    pub fn num_levels(&self) -> usize {
        self.senses.len()
    }

    /// Returns the zero-based variable handle for `index`, or `None` if out of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<Var> {
        if index >= self.num_vars() {
            return None;
        }
        u32::try_from(index).ok().map(Var::from_slot)
    }

    /// Returns the optional name recorded for `var`, or `None` if unnamed or out of range.
    #[must_use]
    pub fn var_name(&self, var: Var) -> Option<&str> {
        self.names.get(var.index()).and_then(Option::as_deref)
    }

    /// Returns `true` if `var` belongs to this model.
    #[must_use]
    pub fn contains_var(&self, var: Var) -> bool {
        var.index() < self.num_vars()
    }

    /// Returns `true` if `constraint` belongs to this model's user constraints.
    #[must_use]
    pub const fn contains_constraint(&self, constraint: Constraint) -> bool {
        constraint.index() < self.user_row_count
    }

    /// Returns `true` if every variable has finite lower and upper bounds.
    #[must_use]
    pub fn is_boxed(&self) -> bool {
        build::is_finite_boxed(&self.problem)
    }

    /// Returns `true` if this model is a pure continuous single-level linear program with no
    /// indicators, cardinalities, or lazy callbacks.
    #[must_use]
    pub fn is_pure_lp(&self) -> bool {
        self.senses.len() == 1
            && self.lazy.is_empty()
            && self
                .problem
                .constraints()
                .iter()
                .all(|(_, item)| item.as_linear().is_some())
            && self
                .problem
                .columns()
                .iter()
                .all(|(_, col)| col.integrality() == column::Integrality::Continuous)
    }

    /// Returns the optimization [`Sense`] of `level`, or `None` if out of range.
    #[must_use]
    pub fn sense(&self, level: LevelId) -> Option<Sense> {
        self.senses.get(level.index()).copied()
    }

    /// Solves this model deterministically with `options`.
    pub fn solve(&self, opts: &options::Options) -> Result<outcome::Outcome, outcome::SolveError> {
        driver::solve(self, opts, &[], None, None)
    }

    /// Solves this model with optional warm starts, cooperative cancellation, and progress
    /// observer.
    pub fn solve_with(
        &self,
        opts: &options::Options,
        warm_starts: &[outcome::WarmStart],
        cancel: Option<&exec::CancelToken>,
        observer: Option<&mut dyn outcome::Observer>,
    ) -> Result<outcome::Outcome, outcome::SolveError> {
        driver::solve(self, opts, warm_starts, cancel, observer)
    }

    #[doc(hidden)]
    pub fn solve_with_ablation(
        &self,
        opts: &options::Options,
        ablation: &milp_model::ablation::AblationOverrides,
        cancel: Option<&exec::CancelToken>,
        observer: Option<&mut dyn outcome::Observer>,
    ) -> Result<outcome::Outcome, outcome::SolveError> {
        driver::solve_with_ablation(self, opts, ablation, cancel, observer)
    }

    /// Solves this model with proof checking and (when feature `vipr` is enabled) VIPR 1.0 proof
    /// emission (defaults `opts.certification` when `None`).
    pub fn solve_certified(
        &self,
        opts: &options::Options,
    ) -> Result<outcome::Outcome, outcome::SolveError> {
        driver::solve_certified(self, opts, None, None)
    }

    /// Solves this model with certification (defaulting `opts.certification`), cancel, and observer.
    pub fn solve_certified_with(
        &self,
        opts: &options::Options,
        cancel: Option<&exec::CancelToken>,
        observer: Option<&mut dyn outcome::Observer>,
    ) -> Result<outcome::Outcome, outcome::SolveError> {
        driver::solve_certified(self, opts, cancel, observer)
    }

    /// Lowers a pure continuous single-level [`BuiltModel`] into an incremental warm-started
    /// [`lp::LpSolver`].
    pub fn to_lp(&self) -> Result<lp::LpSolver, lp::LpError> {
        lp::LpSolver::from_built(self)
    }

    /// Consumes a pure continuous single-level [`BuiltModel`] into an incremental warm-started
    /// [`lp::LpSolver`].
    pub fn into_lp(self) -> Result<lp::LpSolver, lp::LpError> {
        self.to_lp()
    }

    pub(crate) fn core_problem(&self) -> &Arc<problem::Problem> {
        &self.problem
    }
    pub(crate) fn senses(&self) -> &[Sense] {
        &self.senses
    }
    pub(crate) fn lazy_callbacks(&self) -> &[RegisteredLazy] {
        &self.lazy
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr as _;

    use crate::{exact, model, options, outcome};

    #[test]
    #[expect(clippy::indexing_slicing, reason = "verifies Index<Var> API")]
    fn model_dsl_indicators_and_cardinality_build_and_solve() {
        let mut m = model::Model::new();
        let x = m.int_var(0..=10).expect("x");
        let y = m.real_var(0.0..=10.0).expect("y");
        let z = m.bin_var().expect("z");
        let w = m.bin_var().expect("w");

        m.constrain(crate::constraint!(2 * x + y <= 14))
            .expect("c1");
        m.constrain((x + 2 * y - 4 * z).ge(3)).expect("c2");
        m.constrain((exact::Decimal::from_str("0.5").expect("0.5") * x + y).in_range(0.0..=12.0))
            .expect("c3");
        m.constrain(z.is_zero().implies(x.le(0))).expect("ind");
        m.cardinality([z, w], model::CardinalitySense::AtMost, 1)
            .expect("card");
        m.maximize(5 * x + 3 * y - 4 * z).expect("obj");

        let built = m.build().expect("builds");
        match built.solve(&options::Options::default()).expect("solves") {
            outcome::Outcome::Optimal(opt) => {
                assert_eq!(opt.objective(), &exact::Rational::from(36));
                assert_eq!(opt[z], exact::Rational::ONE);
                assert!(opt[w].is_zero());
            }
            other => panic!("expected Optimal, got {other:?}"),
        }
    }

    #[test]
    fn indicator_trigger_macro_and_constrain_variants_match() {
        let mut m = model::Model::new();
        let a = m.bin_var().expect("a");
        let b = m.bin_var().expect("b");
        let x = m.int_var(0..=10).expect("x");
        let y = m.int_var(0..=10).expect("y");
        let bins = [a, b];

        m.constrain(a.is_zero().implies(x.le(0))).expect("ind a");
        m.constrain(crate::constraint!(b == 1 => 2 * x + y >= 5))
            .expect("ind b macro ge");
        m.constrain(crate::constraint!(b == 0 => y <= 2))
            .expect("ind b macro le");
        m.constrain(crate::constraint!(a == 1 => x + y == 6))
            .expect("ind a macro eq");
        m.constrain(crate::constraint!(bins[0] == 0 => y <= 1))
            .expect("ind indexed trigger macro");
        m.constrain(b.is_one().only_if(y.ge(3))).expect("only_if");
        m.constrain(a.is_one().iff(x.ge(1))).expect("iff");
        m.indicator(b.is_zero(), y.le(0)).expect("ind trigger");
        m.indicator((a, model::ActiveOn::One), x.ge(1))
            .expect("ind tuple");
        m.indicator_with_mode(
            (b, model::ActiveOn::One),
            model::IndicatorMode::If,
            (x + y).ge(3),
        )
        .expect("ind with mode");
        m.constrain_all([
            model::CardinalityConstraint::at_most([a, b], 2),
            model::CardinalityConstraint::at_least([a, b], 1),
        ])
        .expect("card constrain_all");
        m.minimize(x + 2 * y + a + b).expect("obj");

        let built = m.build().expect("builds");
        let out = built.solve(&options::Options::default()).expect("solves");
        assert!(out.is_optimal());
        crate::check::check_outcome(&built, &out).expect("checked");

        let trig = model::Trigger::new(a, model::ActiveOn::Zero);
        assert_eq!(trig.literal(), a);
        assert_eq!(trig.active_on(), model::ActiveOn::Zero);
    }
}
