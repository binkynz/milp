//! Incremental warm-started exact linear programming ([`LpSolver`]) over `milp-simplex` and
//! exact rational scaling.
//!
//! Formulate LPs directly via [`LpModel`] or lower any pure-continuous single-level
//! [`model::BuiltModel`] with [`model::BuiltModel::to_lp`]. Supports in-place row addition,
//! objective replacement, trailed variable bound tightening, `mark()` / `undo()`, and exact
//! rational primals, duals, reduced costs, Farkas proofs, and recession rays.

mod build;
mod presolve;
mod recession;
mod session;
mod verify;
mod verify_exact;

use std::collections::BTreeMap;
use std::ops::{Add, Index, Mul, Neg, Sub};

use thiserror::Error;

use milp_core::domain;
use milp_exact::number;
use milp_simplex::session as simplex_session;
use milp_simplex::{cert as simplex_cert, model as simplex_model, solve as simplex_solve};

pub use self::build::LpModel;
pub use self::session::LpSolver;
use crate::{exact, exec, model, options, outcome};

/// Opaque variable handle minted by [`LpModel`] or mapped via [`LpSolver::var_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based variable index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opaque constraint row handle minted by [`LpModel`] or [`LpSolver::add_row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row(u32);

impl Row {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    /// Returns the zero-based constraint row index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Variable bound side for incremental tightening (`Lower` or `Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower bound side (`x >= bound`).
    Lower,
    /// Upper bound side (`x <= bound`).
    Upper,
}

impl Side {
    pub(crate) const fn to_core(self) -> domain::Side {
        match self {
            Self::Lower => domain::Side::Lower,
            Self::Upper => domain::Side::Upper,
        }
    }
}

/// Result of tightening a variable bound in [`LpSolver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tightened {
    /// Requested bound strictly narrowed the variable box and was recorded on the trail.
    Applied,
    /// Requested bound was no tighter than the currently active box; state unchanged.
    Unchanged,
    /// Requested bound crossed the opposite bound without modifying state.
    Empty,
}

/// Partition status of a structural LP variable at optimality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BasisStatus {
    /// Variable lies in the simplex basis.
    Basic,
    /// Nonbasic variable fixed at its lower bound.
    Lower,
    /// Nonbasic variable fixed at its upper bound.
    Upper,
}

impl BasisStatus {
    pub(crate) const fn from_simplex(status: simplex_session::snapshot::Status) -> Self {
        match status {
            simplex_session::snapshot::Status::Basic => Self::Basic,
            simplex_session::snapshot::Status::Lower => Self::Lower,
            simplex_session::snapshot::Status::Upper => Self::Upper,
        }
    }
}

/// Terminal outcome status of an [`LpSolver::solve`] invocation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Exact rational primal-dual optimum established.
    Optimal,
    /// Proven primal infeasible with exact Farkas dual ray.
    Infeasible,
    /// Proven dual infeasible (primal unbounded) with exact improving ray.
    Unbounded,
    /// Objective bound exceeded caller-supplied cutoff value.
    Cutoff,
    /// Stopped early on pivot/work limit, cancellation, or numerical instability.
    Unsolved,
}

/// Opaque undo-trail checkpoint returned by [`LpSolver::mark`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    solver_id: u64,
    scale_gen: u64,
    top_len: usize,
    simplex_mark: simplex_session::trail::Mark,
}

/// Exact Farkas proof certifying LP primal infeasibility (`y^T A = 0` / box contradictions with
/// strictly positive contradiction margin).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(Row, exact::Rational)>,
    margin: exact::Rational,
}

impl FarkasProof {
    /// Returns non-zero `(Row, multiplier)` dual weights in ascending row order.
    #[must_use]
    pub fn multipliers(&self) -> &[(Row, exact::Rational)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin.
    #[must_use]
    pub const fn margin(&self) -> &exact::Rational {
        &self.margin
    }
}

/// Exact integer recession ray proving LP unboundedness in original variable coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpRay {
    entries: Vec<(Var, i128)>,
}

impl LpRay {
    /// Non-zero `(Var, direction)` components sorted in ascending variable order.
    #[must_use]
    pub fn entries(&self) -> &[(Var, i128)] {
        &self.entries
    }

    /// Returns the step direction along `var` (`0` if stationary).
    #[must_use]
    pub fn step(&self, var: Var) -> i128 {
        self.entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|idx| self.entries.get(idx).map(|(_, s)| *s))
            .unwrap_or(0)
    }
}

/// Exact `i128` LP presolve policy during clean [`LpSolver::solve_with`] calls.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpPresolve {
    /// Run exact `i128` LP presolve, exact postsolve reconstruction, and unpresolved fallback on
    /// clean solves without active incremental bounds or cutoffs (note: postsolved optima omit
    /// dual multipliers, reduced costs, and basis statuses when reductions are applied).
    Auto,
    /// Solve directly on the active simplex session, preserving dual multipliers, reduced costs,
    /// and basis statuses.
    #[default]
    Off,
}

/// Simplex algorithm family selector for [`LpOptions`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LpMethod {
    /// Dual simplex engine (default).
    #[default]
    Dual,
    /// Primal simplex engine (piecewise-linear Phase I and edge-weighted Phase II).
    Primal,
    /// Column sifting engine combining in-place Primal Sifting with optional Dual subproblems.
    Sifting,
    /// Automatic feasibility- and cost-model-aware switching between Dual, Primal, and Sifting.
    Auto,
}

/// Optional deterministic controls passed to [`LpSolver::solve_with`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct LpOptions {
    /// Optional dual simplex pivot cap per solve call.
    pub pivot_limit: Option<u32>,
    /// Optional deterministic work-unit cap per solve call (`1` work unit = `1,024` sub-ticks).
    pub work_limit: Option<options::WorkUnits>,
    /// Optional exact original-space objective cutoff bound.
    pub cutoff: Option<exact::Rational>,
    /// Optional cooperative cancellation signal.
    pub cancel: Option<exec::CancelToken>,
    /// Exact `i128` LP presolve mode on clean solves.
    pub presolve: LpPresolve,
    /// Simplex algorithm family selector.
    pub method: LpMethod,
    /// Perturbation seed override.
    pub seed: u64,
}

impl LpOptions {
    /// Creates unconstrained exact LP solve options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the dual simplex pivot cap.
    #[must_use]
    pub const fn with_pivot_limit(mut self, pivots: u32) -> Self {
        self.pivot_limit = Some(pivots);
        self
    }

    /// Sets the deterministic work-unit cap (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn with_work_limit(mut self, work_units: options::WorkUnits) -> Self {
        self.work_limit = Some(work_units);
        self
    }

    /// Sets an objective cutoff bound in original objective units and sense.
    #[must_use]
    pub fn with_cutoff(mut self, cutoff: exact::Rational) -> Self {
        self.cutoff = Some(cutoff);
        self
    }

    /// Attaches a cooperative [`exec::CancelToken`].
    #[must_use]
    pub fn with_cancel(mut self, token: exec::CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Configures exact `i128` LP presolve for clean initial solves.
    #[must_use]
    pub const fn with_presolve(mut self, presolve: LpPresolve) -> Self {
        self.presolve = presolve;
        self
    }

    /// Selects the simplex algorithm family ([`LpMethod::Dual`], [`LpMethod::Primal`],
    /// [`LpMethod::Sifting`], or [`LpMethod::Auto`]).
    #[must_use]
    pub const fn with_method(mut self, method: LpMethod) -> Self {
        self.method = method;
        self
    }
}

/// Exact result bundle produced by [`LpSolver::solve`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpSolution {
    status: Status,
    stop_reason: Option<outcome::StopReason>,
    objective: Option<exact::Rational>,
    safe_dual_bound: Option<exact::Rational>,
    primals: Vec<exact::Rational>,
    duals: Vec<exact::Rational>,
    reduced_costs: Vec<exact::Rational>,
    basis: Vec<BasisStatus>,
    farkas: Option<FarkasProof>,
    ray: Option<LpRay>,
    pivots: u64,
    work_units: u64,
}

impl LpSolution {
    /// Returns the terminal LP [`Status`].
    #[must_use]
    pub const fn status(&self) -> Status {
        self.status
    }

    /// Returns why the solve stopped if [`Status::Unsolved`].
    #[must_use]
    pub const fn stop_reason(&self) -> Option<outcome::StopReason> {
        self.stop_reason
    }

    /// Returns exact original-space objective value when [`Status::Optimal`].
    #[must_use]
    pub const fn objective(&self) -> Option<&exact::Rational> {
        self.objective.as_ref()
    }

    /// Returns exact original-space safe dual bound when available (`Optimal` or `Cutoff`).
    #[must_use]
    pub const fn safe_dual_bound(&self) -> Option<&exact::Rational> {
        self.safe_dual_bound.as_ref()
    }

    /// Returns the exact primal rational value of `var` when solved to optimality.
    #[must_use]
    pub fn primal(&self, var: Var) -> Option<&exact::Rational> {
        self.primals.get(var.index())
    }

    /// Returns all exact primal values in canonical variable order (empty unless `Optimal`).
    #[must_use]
    pub fn primals(&self) -> &[exact::Rational] {
        &self.primals
    }

    /// Returns the exact unscaled dual multiplier of `row` when solved to optimality.
    #[must_use]
    pub fn dual(&self, row: Row) -> Option<&exact::Rational> {
        self.duals.get(row.index())
    }

    /// Returns the exact unscaled reduced cost of `var` when solved to optimality.
    #[must_use]
    pub fn reduced_cost(&self, var: Var) -> Option<&exact::Rational> {
        self.reduced_costs.get(var.index())
    }

    /// Returns the simplex [`BasisStatus`] of `var` when solved to optimality.
    #[must_use]
    pub fn basis_status(&self, var: Var) -> Option<BasisStatus> {
        self.basis.get(var.index()).copied()
    }

    /// Returns the exact Farkas certificate when [`Status::Infeasible`].
    #[must_use]
    pub const fn farkas(&self) -> Option<&FarkasProof> {
        self.farkas.as_ref()
    }

    /// Returns the exact improving recession ray when [`Status::Unbounded`].
    #[must_use]
    pub const fn ray(&self) -> Option<&LpRay> {
        self.ray.as_ref()
    }

    /// Returns cumulative dual simplex pivots performed by the session.
    #[must_use]
    pub const fn pivots(&self) -> u64 {
        self.pivots
    }

    /// Returns cumulative deterministic work units expended by the session
    /// (`1` work unit = `1,024` sub-ticks).
    #[must_use]
    pub const fn work_units(&self) -> u64 {
        self.work_units
    }

    pub(crate) fn optimal_primals_only(
        objective: exact::Rational,
        primals: Vec<exact::Rational>,
        pivots: u64,
        work_units: u64,
    ) -> Self {
        Self {
            status: Status::Optimal,
            stop_reason: Some(outcome::StopReason::Completed),
            safe_dual_bound: Some(objective.clone()),
            objective: Some(objective),
            primals,
            duals: Vec::new(),
            reduced_costs: Vec::new(),
            basis: Vec::new(),
            farkas: None,
            ray: None,
            pivots,
            work_units,
        }
    }

    pub(crate) fn infeasible_without_farkas(pivots: u64, work_units: u64) -> Self {
        Self {
            status: Status::Infeasible,
            stop_reason: Some(outcome::StopReason::Completed),
            objective: None,
            safe_dual_bound: None,
            primals: Vec::new(),
            duals: Vec::new(),
            reduced_costs: Vec::new(),
            basis: Vec::new(),
            farkas: None,
            ray: None,
            pivots,
            work_units,
        }
    }

    pub(crate) fn unsolved_with_stop(
        stop_reason: outcome::StopReason,
        safe_dual_bound: Option<exact::Rational>,
        pivots: u64,
        work_units: u64,
    ) -> Self {
        Self {
            status: Status::Unsolved,
            stop_reason: Some(stop_reason),
            objective: None,
            safe_dual_bound,
            primals: Vec::new(),
            duals: Vec::new(),
            reduced_costs: Vec::new(),
            basis: Vec::new(),
            farkas: None,
            ray: None,
            pivots,
            work_units,
        }
    }
}

impl Index<Var> for LpSolution {
    type Output = exact::Rational;

    fn index(&self, var: Var) -> &Self::Output {
        self.primals
            .get(var.index())
            .unwrap_or(&exact::ZERO_RATIONAL)
    }
}

/// Affine linear expression over incremental [`Var`] handles.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LpExpr {
    terms: BTreeMap<Var, exact::Rational>,
    constant: exact::Rational,
    error: Option<LpError>,
}

impl LpExpr {
    /// Additive zero expression.
    #[must_use]
    pub fn zero() -> Self {
        Self::default()
    }

    /// Single scaled variable term `coeff * var`.
    #[must_use]
    pub fn term(var: Var, coeff: exact::Rational) -> Self {
        let mut expr = Self::zero();
        expr.add_term(var, coeff);
        expr
    }

    /// Builds `self <= rhs` row specification.
    pub fn le(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(None, Some(model::coerce_coeff(rhs)))
    }

    /// Builds `self >= rhs` row specification.
    pub fn ge(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(Some(model::coerce_coeff(rhs)), None)
    }

    /// Builds `self == rhs` row specification.
    pub fn eq(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        match model::coerce_coeff(rhs) {
            Ok(v) => self.into_interval(Some(Ok(v.clone())), Some(Ok(v))),
            Err(e) => LpRowSpec::from_error(e.into()),
        }
    }

    /// Builds `lower <= self <= upper` row specification.
    pub fn between(self, lower: impl model::IntoCoeff, upper: impl model::IntoCoeff) -> LpRowSpec {
        self.into_interval(
            Some(model::coerce_coeff(lower)),
            Some(model::coerce_coeff(upper)),
        )
    }

    pub(crate) fn into_parts(
        self,
    ) -> Result<(Vec<(Var, exact::Rational)>, exact::Rational), LpError> {
        if let Some(err) = self.error {
            return Err(err);
        }

        Ok((self.terms.into_iter().collect(), self.constant))
    }

    fn add_term(&mut self, var: Var, coeff: exact::Rational) {
        if coeff.is_zero() || self.error.is_some() {
            return;
        }
        let next = match self.terms.remove(&var) {
            Some(prev) => prev + coeff,
            None => coeff,
        };
        if !next.is_zero() {
            self.terms.insert(var, next);
        }
    }

    fn add_expr(&mut self, other: &Self, positive: bool) {
        if let Some(ref err) = other.error {
            if self.error.is_none() {
                self.error = Some(err.clone());
            }
            return;
        }
        for (&v, c) in &other.terms {
            let signed = if positive { c.clone() } else { c.negated() };
            self.add_term(v, signed);
        }
        self.constant = if positive {
            self.constant.clone() + &other.constant
        } else {
            self.constant.clone() - &other.constant
        };
    }

    fn into_interval(
        self,
        lower: Option<Result<exact::Rational, model::BuildError>>,
        upper: Option<Result<exact::Rational, model::BuildError>>,
    ) -> LpRowSpec {
        if let Some(err) = self.error {
            return LpRowSpec::from_error(err);
        }
        let lo = match lower {
            Some(Ok(v)) => Some(v - &self.constant),
            Some(Err(e)) => return LpRowSpec::from_error(e.into()),
            None => None,
        };
        let hi = match upper {
            Some(Ok(v)) => Some(v - &self.constant),
            Some(Err(e)) => return LpRowSpec::from_error(e.into()),
            None => None,
        };
        if let (Some(l), Some(h)) = (&lo, &hi)
            && l > h
        {
            return LpRowSpec::from_error(LpError::Build(model::BuildError::EmptyBounds));
        }

        LpRowSpec {
            terms: self.terms.into_iter().collect(),
            lower: lo,
            upper: hi,
            error: None,
        }
    }
}

impl From<Var> for LpExpr {
    fn from(var: Var) -> Self {
        Self::term(var, exact::Rational::ONE)
    }
}

impl Neg for Var {
    type Output = LpExpr;

    fn neg(self) -> Self::Output {
        LpExpr::term(self, -exact::Rational::ONE)
    }
}

impl Neg for LpExpr {
    type Output = Self;

    fn neg(mut self) -> Self::Output {
        for c in self.terms.values_mut() {
            *c = c.negated();
        }
        self.constant = self.constant.negated();
        self
    }
}

impl Add<Self> for Var {
    type Output = LpExpr;

    fn add(self, rhs: Self) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_term(rhs, exact::Rational::ONE);
        expr
    }
}

impl Sub<Self> for Var {
    type Output = LpExpr;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_term(rhs, -exact::Rational::ONE);
        expr
    }
}

impl Add<LpExpr> for Var {
    type Output = LpExpr;

    fn add(self, rhs: LpExpr) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_expr(&rhs, true);
        expr
    }
}

impl Sub<LpExpr> for Var {
    type Output = LpExpr;

    fn sub(self, rhs: LpExpr) -> Self::Output {
        let mut expr = LpExpr::from(self);
        expr.add_expr(&rhs, false);
        expr
    }
}

impl Add<Var> for LpExpr {
    type Output = Self;

    fn add(mut self, rhs: Var) -> Self::Output {
        self.add_term(rhs, exact::Rational::ONE);
        self
    }
}

impl Sub<Var> for LpExpr {
    type Output = Self;

    fn sub(mut self, rhs: Var) -> Self::Output {
        self.add_term(rhs, -exact::Rational::ONE);
        self
    }
}

impl Add<Self> for LpExpr {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, true);
        self
    }
}

impl Sub<Self> for LpExpr {
    type Output = Self;

    fn sub(mut self, rhs: Self) -> Self::Output {
        self.add_expr(&rhs, false);
        self
    }
}

macro_rules! impl_lp_scalar_mul {
    ($($ty:ty),+ $(,)?) => {$(
        impl Mul<Var> for $ty {
            type Output = LpExpr;

            fn mul(self, var: Var) -> Self::Output {
                match model::coerce_coeff(self) {
                    Ok(c) => LpExpr::term(var, c),
                    Err(e) => LpExpr {
                        error: Some(LpError::Build(e)),
                        ..LpExpr::default()
                    },
                }
            }
        }

        impl Mul<$ty> for Var {
            type Output = LpExpr;

            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }

        impl Mul<LpExpr> for $ty {
            type Output = LpExpr;

            fn mul(self, mut expr: LpExpr) -> Self::Output {
                match model::coerce_coeff(self) {
                    Ok(c) => {
                        for val in expr.terms.values_mut() {
                            *val = val.clone() * &c;
                        }
                        expr.constant = expr.constant * &c;
                        expr
                    }
                    Err(e) => LpExpr {
                        error: Some(LpError::Build(e)),
                        ..LpExpr::default()
                    },
                }
            }
        }

        impl Mul<$ty> for LpExpr {
            type Output = LpExpr;

            fn mul(self, rhs: $ty) -> Self::Output {
                rhs * self
            }
        }
    )+};
}

impl_lp_scalar_mul!(
    i64,
    f64,
    exact::Rational,
    &exact::Rational,
    exact::Decimal,
    &exact::Decimal
);

impl Var {
    /// Builds `self <= rhs`.
    pub fn le(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).le(rhs)
    }

    /// Builds `self >= rhs`.
    pub fn ge(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).ge(rhs)
    }

    /// Builds `self == rhs`.
    pub fn eq(self, rhs: impl model::IntoCoeff) -> LpRowSpec {
        LpExpr::from(self).eq(rhs)
    }
}

/// Validated linear constraint specification for [`LpModel`] and [`LpSolver::add_row`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LpRowSpec {
    terms: Vec<(Var, exact::Rational)>,
    lower: Option<exact::Rational>,
    upper: Option<exact::Rational>,
    error: Option<LpError>,
}

pub(crate) type LpRowParts = (
    Vec<(Var, exact::Rational)>,
    Option<exact::Rational>,
    Option<exact::Rational>,
);

impl LpRowSpec {
    fn from_error(err: LpError) -> Self {
        Self {
            terms: Vec::new(),
            lower: None,
            upper: None,
            error: Some(err),
        }
    }

    pub(crate) fn into_parts(self) -> Result<LpRowParts, LpError> {
        if let Some(err) = self.error {
            return Err(err);
        }

        Ok((self.terms, self.lower, self.upper))
    }
}

/// Errors returned by [`LpModel`] building or incremental [`LpSolver`] operations.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum LpError {
    /// Source model is not a pure single-level continuous LP.
    #[error("model cannot lower to incremental LP solver: {reason}")]
    NotPureLp {
        /// Plain explanation.
        reason: &'static str,
    },
    /// Model or scalar construction validation failed.
    #[error(transparent)]
    Build(#[from] model::BuildError),
    /// Linear scaling or denominator clearing failed.
    #[error(transparent)]
    Scaling(#[from] exact::ScalingError),
    /// Referenced variable does not belong to this LP solver.
    #[error("referenced LP variable does not belong to this solver")]
    UnknownVar(Var),
    /// Supplied trail [`Mark`] came from another solver or was invalidated by an earlier undo.
    #[error("LP undo trail mark is stale or belongs to another solver")]
    StaleMark,
    /// Attempted to widen a variable bound with `tighten` (use `undo` to unwind bounds).
    #[error("tighten value {reason} widens current variable interval")]
    WidensBound {
        /// Detail.
        reason: &'static str,
    },
    /// Coefficient, bound, or arithmetic value overflowed exact engine limits.
    #[error("LP coordinate or coefficient exceeds exact solver bounds")]
    Overflow,
    /// Simplex model builder or solve call returned an internal or invariant error.
    #[error("simplex engine error: {detail}")]
    Simplex {
        /// Diagnostic description.
        detail: String,
    },
}

pub(crate) fn check_domain_bounds(
    lo: Option<i64>,
    hi: Option<i64>,
) -> Result<domain::Bounds, LpError> {
    let lo_ep = match lo {
        Some(v) => domain::Endpoint::finite_checked(v).map_err(|_| LpError::Overflow)?,
        None => domain::Endpoint::Free,
    };
    let hi_ep = match hi {
        Some(v) => domain::Endpoint::finite_checked(v).map_err(|_| LpError::Overflow)?,
        None => domain::Endpoint::Free,
    };

    domain::Bounds::steered(lo_ep, hi_ep).map_err(|e| match e {
        domain::DomainError::InvertedBounds { .. } => {
            LpError::Build(model::BuildError::EmptyBounds)
        }
        _ => LpError::Overflow,
    })
}

pub(crate) fn steering_from_bounds(
    lo: Option<i64>,
    hi: Option<i64>,
) -> simplex_model::column::Steering {
    let lo_role = if lo.is_none() {
        simplex_model::column::SideRole::Steering
    } else {
        simplex_model::column::SideRole::Owned
    };
    let hi_role = if hi.is_none() {
        simplex_model::column::SideRole::Steering
    } else {
        simplex_model::column::SideRole::Owned
    };

    simplex_model::column::Steering::of(lo_role, hi_role)
}

pub(crate) fn map_simplex_build_err(err: simplex_model::builder::Error) -> LpError {
    match err {
        simplex_model::builder::Error::UnreachableRange { .. } => {
            LpError::Build(model::BuildError::UnreachableRow)
        }
        simplex_model::builder::Error::RowNotRepresentable { .. } => LpError::Overflow,
        other => LpError::Simplex {
            detail: other.to_string(),
        },
    }
}

pub(crate) fn map_simplex_solve_err(err: simplex_solve::Error) -> LpError {
    LpError::Simplex {
        detail: err.to_string(),
    }
}

pub(crate) fn map_simplex_snapshot_err(err: simplex_session::snapshot::Error) -> LpError {
    LpError::Simplex {
        detail: err.to_string(),
    }
}

pub(crate) fn multiplier_to_rational(
    mult: simplex_cert::Farkas,
) -> (
    Vec<(simplex_model::row::Id, exact::Rational)>,
    exact::Rational,
) {
    let pairs = mult
        .multipliers()
        .iter()
        .map(|&(rid, m)| (rid, dyadic_parts_to_rational(m.numerator(), m.exponent())))
        .collect();
    let margin = exact::Rational::from_number(number::Rational::from_value(mult.margin()));

    (pairs, margin)
}

pub(crate) fn dyadic_parts_to_rational(numer: i64, exp: i16) -> exact::Rational {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use num_traits::One as _;

    let big = if exp >= 0 {
        let den = BigInt::one() << usize::from(exp.unsigned_abs());
        BigRational::new(BigInt::from(numer), den)
    } else {
        let val = BigInt::from(numer) << usize::from(exp.unsigned_abs());
        BigRational::from_integer(val)
    };

    exact::Rational::from_big(big)
}
