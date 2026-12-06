//! Exact-verified dual simplex LP solver and incremental modeling API.
//!
//! [`Solver`] combines dual simplex steering with exact rational basis verification, tight-tolerance
//! basis polishing, exact integer LP presolve with unpresolved fallback, and exact Farkas and
//! recession-ray certification.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions to
//!   linear programming problems. Operations Research Letters 35(6):693-699.
//! - Erling D. Andersen, Knud D. Andersen (1995). Presolving in linear programming. Mathematical
//!   Programming 71(2):221-245.

use std::fmt;

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::model::{column as core_column, level as core_level};
use milp_core::{clock, domain, raw};
use milp_lp::solver as lp_solver;

use crate::{exact, model, options, solve};

/// Opaque variable handle minted by [`Builder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    pub(crate) const fn from_inner(inner: lp_solver::Var) -> Self {
        Self(inner.slot())
    }

    pub(crate) const fn to_inner(self) -> lp_solver::Var {
        lp_solver::Var::from_slot(self.0)
    }

    /// Returns the zero-based variable index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Opaque constraint row handle minted by [`Builder`] or [`Solver::add_row`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Row(u32);

impl Row {
    pub(crate) const fn from_inner(inner: lp_solver::Row) -> Self {
        Self(inner.slot())
    }

    /// Returns the zero-based constraint row index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Bound side of a variable (`Lower` or `Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower bound (`x >= value`).
    Lower,
    /// Upper bound (`x <= value`).
    Upper,
}

impl Side {
    const fn to_inner(self) -> lp_solver::Side {
        match self {
            Self::Lower => lp_solver::Side::Lower,
            Self::Upper => lp_solver::Side::Upper,
        }
    }
}

/// Result of tightening a variable bound on [`Solver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tightened {
    /// Bound strictly narrowed the active interval and was recorded on the undo trail.
    Applied,
    /// Requested bound was no tighter than the currently active bound; nothing changed.
    Unchanged,
    /// Requested bound crossed the opposite bound, leaving an empty box without modifying state.
    Empty,
}

impl Tightened {
    const fn from_inner(value: lp_solver::Tightened) -> Self {
        match value {
            lp_solver::Tightened::Applied => Self::Applied,
            lp_solver::Tightened::Unchanged => Self::Unchanged,
            lp_solver::Tightened::Empty => Self::Empty,
            _ => Self::Unchanged,
        }
    }
}

/// Opaque undo-trail checkpoint captured by [`Solver::mark`] and restored by [`Solver::undo`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mark {
    inner: lp_solver::Mark,
}

/// Terminal verdict of an exact LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Exact primal optimal solution and matching dual certificate verified.
    Optimal,
    /// Proven infeasible (with an exact [`FarkasProof`] when verified).
    Infeasible,
    /// Verified primal feasible point and exact recession [`Ray`] proving unboundedness.
    Unbounded,
    /// Exact recession [`Ray`] found without confirming primal feasibility.
    InfeasibleOrUnbounded,
    /// Stopped because the deterministic simplex pivot limit was reached.
    PivotLimit,
    /// Stopped because the deterministic work-clock frame or cap was reached.
    WorkLimit,
    /// Stopped promptly because cooperative cancellation was signaled.
    Cancelled,
    /// Stopped without proving optimality, infeasibility, or unboundedness.
    Unsolved,
}

/// Type alias for [`Verdict`].
pub type Status = Verdict;

impl Verdict {
    const fn from_inner(v: lp_solver::LpVerdict) -> Self {
        match v {
            lp_solver::LpVerdict::Optimal => Self::Optimal,
            lp_solver::LpVerdict::Infeasible => Self::Infeasible,
            lp_solver::LpVerdict::Unbounded => Self::Unbounded,
            lp_solver::LpVerdict::InfeasibleOrUnbounded => Self::InfeasibleOrUnbounded,
            lp_solver::LpVerdict::PivotLimit => Self::PivotLimit,
            lp_solver::LpVerdict::WorkLimit => Self::WorkLimit,
            lp_solver::LpVerdict::Cancelled => Self::Cancelled,
            lp_solver::LpVerdict::Unsolved => Self::Unsolved,
            _ => Self::Unsolved,
        }
    }
}

/// Exact Farkas infeasibility proof returned when [`Outcome::verdict`] is [`Verdict::Infeasible`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(Row, exact::Rational)>,
    margin: exact::Rational,
}

impl FarkasProof {
    fn from_inner(inner: &lp_solver::FarkasProof) -> Self {
        let multipliers = inner
            .multipliers()
            .iter()
            .map(|(row, mult)| {
                (
                    Row::from_inner(*row),
                    exact::Rational::from_number(mult.clone()),
                )
            })
            .collect();
        let margin = exact::Rational::from_number(inner.margin().clone());

        Self {
            multipliers,
            margin,
        }
    }

    /// Returns the non-zero `(Row, exact::Rational)` dual multipliers forming the Farkas ray.
    #[must_use]
    pub fn multipliers(&self) -> &[(Row, exact::Rational)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin proved by
    /// [`FarkasProof::multipliers`].
    #[must_use]
    pub const fn margin(&self) -> &exact::Rational {
        &self.margin
    }
}

/// Exact recession ray proving objective unboundedness along free variable sides.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    entries: Vec<(Var, i128)>,
    exact_entries: Vec<(Var, exact::Rational)>,
}

impl Ray {
    fn from_inner(inner: &lp_solver::Ray) -> Self {
        let exact_entries: Vec<(Var, exact::Rational)> = inner
            .iter()
            .map(|(v, r)| (Var::from_inner(v), exact::Rational::from_number(r.clone())))
            .collect();
        let entries = scale_ray_to_i128(&exact_entries);

        Self {
            entries,
            exact_entries,
        }
    }

    /// Returns the scaled integer ray step for `var`, or `None` if `var` has zero step or if the
    /// coprime integer scaling exceeds `i128` range (see [`Ray::get_rational`]).
    #[must_use]
    pub fn get(&self, var: Var) -> Option<i128> {
        self.entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|at| self.entries.get(at))
            .map(|(_, val)| *val)
    }

    /// Returns all non-zero integer-scaled `(Var, i128)` components in canonical order.
    #[must_use]
    pub fn entries(&self) -> &[(Var, i128)] {
        &self.entries
    }

    /// Returns the exact rational ray component for `var`, or `None` if zero.
    #[must_use]
    pub fn get_rational(&self, var: Var) -> Option<&exact::Rational> {
        self.exact_entries
            .binary_search_by_key(&var, |(v, _)| *v)
            .ok()
            .and_then(|at| self.exact_entries.get(at))
            .map(|(_, val)| val)
    }

    /// Returns all non-zero exact rational `(Var, exact::Rational)` components in canonical order.
    #[must_use]
    pub fn exact_entries(&self) -> &[(Var, exact::Rational)] {
        &self.exact_entries
    }
}

/// Complete exact result returned by [`Solver`] solve entrypoints.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    verdict: Verdict,
    objective: Option<exact::Rational>,
    bound: Option<exact::Rational>,
    primals: Option<Vec<exact::Rational>>,
    duals: Option<Vec<exact::Rational>>,
    reduced_costs: Option<Vec<exact::Rational>>,
    farkas: Option<FarkasProof>,
    ray: Option<Ray>,
    pivots: u64,
}

impl Outcome {
    fn from_inner(inner: &lp_solver::LpOutcome) -> Self {
        let primals = inner.primals().map(|it| {
            it.map(|(_, v)| exact::Rational::from_number(v.clone()))
                .collect()
        });
        let duals = inner.duals().map(|it| {
            it.map(|(_, v)| exact::Rational::from_number(v.clone()))
                .collect()
        });
        let reduced_costs = inner.reduced_costs().map(|it| {
            it.map(|(_, v)| exact::Rational::from_number(v.clone()))
                .collect()
        });

        Self {
            verdict: Verdict::from_inner(inner.verdict()),
            objective: inner
                .objective()
                .map(|r| exact::Rational::from_number(r.clone())),
            bound: inner
                .bound()
                .map(|r| exact::Rational::from_number(r.clone())),
            primals,
            duals,
            reduced_costs,
            farkas: inner.farkas().map(FarkasProof::from_inner),
            ray: inner.ray().map(Ray::from_inner),
            pivots: inner.pivots(),
        }
    }

    /// Returns the terminal [`Verdict`].
    #[must_use]
    pub const fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// Returns the terminal [`Status`] (alias for [`Outcome::verdict`]).
    #[must_use]
    pub const fn status(&self) -> Status {
        self.verdict
    }

    /// Returns the exact objective value in the caller's sense, if verified.
    #[must_use]
    pub const fn objective(&self) -> Option<&exact::Rational> {
        self.objective.as_ref()
    }

    /// Returns the exact dual bound in the caller's sense, if verified.
    #[must_use]
    pub const fn bound(&self) -> Option<&exact::Rational> {
        self.bound.as_ref()
    }

    /// Returns the exact primal value of `var`, if available.
    #[must_use]
    pub fn primal(&self, var: Var) -> Option<&exact::Rational> {
        self.primals.as_ref()?.get(var.index())
    }

    /// Returns the dense exact primal vector, if available.
    #[must_use]
    pub fn primals(&self) -> Option<&[exact::Rational]> {
        self.primals.as_deref()
    }

    /// Returns the exact dual multiplier of `row`, if available.
    #[must_use]
    pub fn dual(&self, row: Row) -> Option<&exact::Rational> {
        self.duals.as_ref()?.get(row.index())
    }

    /// Returns the dense exact dual vector, if available.
    #[must_use]
    pub fn duals(&self) -> Option<&[exact::Rational]> {
        self.duals.as_deref()
    }

    /// Returns the exact reduced cost of `var`, if available.
    #[must_use]
    pub fn reduced_cost(&self, var: Var) -> Option<&exact::Rational> {
        self.reduced_costs.as_ref()?.get(var.index())
    }

    /// Returns the dense exact reduced-cost vector, if available.
    #[must_use]
    pub fn reduced_costs(&self) -> Option<&[exact::Rational]> {
        self.reduced_costs.as_deref()
    }

    /// Returns the exact [`FarkasProof`] when [`Outcome::verdict`] is [`Verdict::Infeasible`].
    #[must_use]
    pub const fn farkas(&self) -> Option<&FarkasProof> {
        self.farkas.as_ref()
    }

    /// Returns the exact recession [`Ray`] when unbounded or infeasible-or-unbounded.
    #[must_use]
    pub const fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Returns total dual simplex pivots performed during this solve call.
    #[must_use]
    pub const fn pivots(&self) -> u64 {
        self.pivots
    }
}

/// Errors returned while constructing, lowering, mutating, or solving an LP.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Error {
    /// Variable bound, row range, or coefficient violated domain limits.
    #[error(transparent)]
    Bounds(#[from] model::BoundsError),
    /// Linear coefficient exceeded the exact engine limit (`±2^46`).
    #[error("coefficient {coefficient} exceeds exact limit")]
    CoefficientLimitExceeded {
        /// Out-of-range coefficient value.
        coefficient: i64,
    },
    /// Rational row bounds were inverted (`lower > upper`).
    #[error("constraint lower bound exceeds upper bound")]
    CrossedRange,
    /// Exact integer arithmetic overflowed during lowering or scaling.
    #[error("coefficient, bound, or activity overflowed exact arithmetic")]
    Overflow,
    /// Attempted to add an empty constraint row with no non-zero terms.
    #[error("constraint row must contain at least one non-zero term")]
    EmptyRow,
    /// Constraint row is unreachable over its variables' active bounds.
    #[error("constraint row is unreachable over its variables' bounds")]
    UnreachableRow,
    /// Referenced a variable handle not belonging to this LP.
    #[error("unknown LP variable index {}", .0.index())]
    UnknownVar(Var),
    /// Requested bound tightening would widen the active interval.
    #[error("requested bound would widen the currently active bound")]
    WidensBound,
    /// Undo mark was stale or belonged to a different solver instance.
    #[error("undo mark is stale or belongs to a different LP solver")]
    StaleMark,
    /// Called `build()` without setting an objective.
    #[error("LP builder has no objective")]
    NoObjective,
    /// Exceeded internal 32-bit item index capacity.
    #[error("LP exceeded maximum count of {kind}")]
    TooManyItems {
        /// Category that exceeded capacity.
        kind: &'static str,
    },
    /// Tried to convert a non-LP model into an incremental [`Solver`].
    #[error("model cannot lower to lp::Solver: {reason}")]
    NotPureLp {
        /// Plain explanation of why the model is not a pure single-level LP.
        reason: &'static str,
    },
    /// Internal LP engine invariant failed.
    #[error("internal LP invariant failed")]
    Invariant(#[source] solve::InvariantError),
}

impl From<lp_solver::LpError> for Error {
    fn from(err: lp_solver::LpError) -> Self {
        match err {
            lp_solver::LpError::Domain(domain_err) => match domain_err {
                domain::DomainError::InvertedBounds { lower, upper } => {
                    Self::Bounds(model::BoundsError::Crossed { lower, upper })
                }
                domain::DomainError::BoundOutOfRange { value } => {
                    Self::Bounds(model::BoundsError::LimitExceeded { bound: value })
                }
                domain::DomainError::CoefficientOutOfRange { value } => {
                    Self::CoefficientLimitExceeded { coefficient: value }
                }
                _ => Self::Overflow,
            },
            lp_solver::LpError::Scale(_) => Self::Overflow,
            lp_solver::LpError::Basis(e) => {
                let _ = e;
                Self::Invariant(solve::InvariantError::new(
                    milp_core::invariant::Error::new(&"milp::lp::basis"),
                ))
            }
            lp_solver::LpError::UnknownVar(v) => Self::UnknownVar(Var::from_inner(v)),
            lp_solver::LpError::CoefficientLimitExceeded { coefficient } => {
                Self::CoefficientLimitExceeded { coefficient }
            }
            lp_solver::LpError::CrossedRange => Self::CrossedRange,
            lp_solver::LpError::Overflow => Self::Overflow,
            lp_solver::LpError::EmptyRow => Self::EmptyRow,
            lp_solver::LpError::UnreachableRow => Self::UnreachableRow,
            lp_solver::LpError::WidensBound => Self::WidensBound,
            lp_solver::LpError::StaleMark => Self::StaleMark,
            lp_solver::LpError::NoObjective => Self::NoObjective,
            lp_solver::LpError::TooManyItems { kind } => Self::TooManyItems { kind },
            lp_solver::LpError::SteeringMismatch { .. } => Self::Invariant(
                solve::InvariantError::new(milp_core::invariant::Error::new(&"milp::lp::steering")),
            ),
            lp_solver::LpError::Invariant(inner) => {
                Self::Invariant(solve::InvariantError::new(inner))
            }
            _ => Self::Overflow,
        }
    }
}

/// Incremental builder for a stateful warm-started [`Solver`].
#[derive(Default)]
pub struct Builder {
    inner: lp_solver::LpBuilder,
}

impl fmt::Debug for Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Builder").finish_non_exhaustive()
    }
}

impl Builder {
    /// Creates an empty LP builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with explicit [`model::Bounds`].
    pub fn add_var(&mut self, bounds: model::Bounds) -> Result<Var, Error> {
        let lo = endpoint_from_opt(bounds.lower())?;
        let hi = endpoint_from_opt(bounds.upper())?;

        self.inner
            .add_var(lo, hi)
            .map(Var::from_inner)
            .map_err(Error::from)
    }

    /// Adds a bounded continuous variable `lower <= x <= upper`.
    pub fn add_bounded(&mut self, lower: i64, upper: i64) -> Result<Var, Error> {
        let bounds = model::Bounds::between(lower, upper)?;
        self.add_var(bounds)
    }

    /// Adds a non-negative continuous variable `x >= 0`.
    pub fn add_nonnegative(&mut self) -> Result<Var, Error> {
        self.add_var(model::Bounds::nonnegative())
    }

    /// Adds a free continuous variable `-inf < x < +inf`.
    pub fn add_free(&mut self) -> Result<Var, Error> {
        self.add_var(model::Bounds::free())
    }

    /// Adds a ranged linear constraint `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        range: model::Range,
    ) -> Result<Row, Error> {
        let domain_range = domain_range_from_model(range)?;
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .add_row(mapped, domain_range)
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Adds `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Adds `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Adds `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<Row, Error> {
        let range = model::Range::between(lower, upper)?;
        self.add_row(terms, range)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_le_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_ge_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_eq_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Decimal`] values.
    pub fn add_le_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Row, Error> {
        self.add_le_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Decimal`] values.
    pub fn add_ge_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Row, Error> {
        self.add_ge_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Decimal`] values.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Row, Error> {
        self.add_eq_rational(
            terms.into_iter().map(|(v, d)| (v, d.to_rational())),
            rhs.to_rational(),
        )
    }

    /// Sets the linear objective with zero constant offset.
    pub fn set_objective(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<(), Error> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets the linear objective with exact integer constant `offset`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
        offset: i64,
    ) -> Result<(), Error> {
        let raw_sense = match sense {
            model::Sense::Minimize => raw::RawSense::Minimize,
            model::Sense::Maximize => raw::RawSense::Maximize,
        };
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .set_objective_with_offset(raw_sense, mapped, offset)
            .map_err(Error::from)
    }

    /// Finalizes the LP and constructs a stateful warm-started [`Solver`].
    pub fn build(self) -> Result<Solver, Error> {
        let inner = self.inner.build()?;
        let model_vars = inner.num_vars();
        let model_rows = inner.num_rows();

        Ok(Solver {
            inner,
            model_vars,
            model_rows,
        })
    }
}

/// Stateful incremental warm-started exact dual simplex LP solver.
pub struct Solver {
    inner: lp_solver::LpSolver,
    model_vars: usize,
    model_rows: usize,
}

impl fmt::Debug for Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("lp::Solver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("pivots", &self.pivots())
            .finish_non_exhaustive()
    }
}

impl Solver {
    /// Lowers a pure single-level LP [`model::Model`] into an incremental [`Solver`].
    pub fn from_model(mdl: &model::Model) -> Result<Self, Error> {
        if mdl.num_levels() != 1 {
            return Err(Error::NotPureLp {
                reason: "model has multiple objective levels; only single-level models lower to lp::Solver",
            });
        }
        if !mdl.lazy_specs().is_empty() {
            return Err(Error::NotPureLp {
                reason: "model registers lazy constraint families",
            });
        }
        let problem = mdl.base_problem();
        if !problem.indicators().records().is_empty() {
            return Err(Error::NotPureLp {
                reason: "model contains indicator constraints",
            });
        }

        let mut b = Builder::new();
        let mut lp_vars = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            if col.integrality() != core_column::Integrality::Continuous {
                return Err(Error::NotPureLp {
                    reason: "model contains integer variables",
                });
            }
            let lower = match col.lower() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let upper = match col.upper() {
                core_column::Side::Finite(v) => Some(v),
                core_column::Side::Free => None,
            };
            let bounds = bounds_from_sides(lower, upper)?;
            lp_vars.push(b.add_var(bounds)?);
        }

        for (_, row) in problem.rows().iter().take(mdl.num_rows()) {
            let terms: Vec<(Var, i64)> = row
                .terms()
                .iter()
                .map(|&(col_id, coeff)| {
                    let col_idx = usize::try_from(col_id.get()).map_err(|_| Error::Overflow)?;
                    let var = lp_vars.get(col_idx).copied().ok_or(Error::Invariant(
                        solve::InvariantError::new(milp_core::invariant::Error::new(
                            &"milp::lp::row_column",
                        )),
                    ))?;
                    Ok((var, coeff))
                })
                .collect::<Result<_, Error>>()?;
            let (lo, hi) = row.bounds();
            let range = model_range_from_bounds(lo, hi)?;
            b.add_row(terms, range)?;
        }

        let sense = mdl
            .senses()
            .first()
            .copied()
            .unwrap_or(model::Sense::Minimize);
        let level_ref = problem
            .objectives()
            .level(core_level::Id::new(0))
            .ok_or_else(|| {
                Error::Invariant(solve::InvariantError::new(
                    milp_core::invariant::Error::new(&"milp::lp::level_0"),
                ))
            })?;
        let obj = problem
            .objectives()
            .objective(level_ref.objective())
            .ok_or_else(|| {
                Error::Invariant(solve::InvariantError::new(
                    milp_core::invariant::Error::new(&"milp::lp::objective_0"),
                ))
            })?;
        let obj_terms: Vec<(Var, i64)> = obj
            .terms()
            .iter()
            .map(|&(col_id, raw_coeff)| {
                let col_idx = usize::try_from(col_id.get()).map_err(|_| Error::Overflow)?;
                let var = lp_vars.get(col_idx).copied().ok_or(Error::Invariant(
                    solve::InvariantError::new(milp_core::invariant::Error::new(
                        &"milp::lp::obj_column",
                    )),
                ))?;
                let coeff = match sense {
                    model::Sense::Minimize => raw_coeff,
                    model::Sense::Maximize => raw_coeff.checked_neg().ok_or(Error::Overflow)?,
                };
                Ok((var, coeff))
            })
            .collect::<Result<_, Error>>()?;
        let orig_offset_i128 = match sense {
            model::Sense::Minimize => level_ref.offset(),
            model::Sense::Maximize => level_ref.offset().checked_neg().ok_or(Error::Overflow)?,
        };
        let orig_offset = i64::try_from(orig_offset_i128).map_err(|_| Error::Overflow)?;
        b.set_objective_with_offset(sense, obj_terms, orig_offset)?;

        let inner = b.inner.build()?;
        Ok(Self {
            inner,
            model_vars: mdl.num_vars(),
            model_rows: mdl.num_rows(),
        })
    }

    /// Maps a [`model::Var`] from the source [`model::Model`] to its [`Var`] handle in this solver.
    #[must_use]
    pub fn var_for(&self, var: model::Var) -> Option<Var> {
        (var.index() < self.model_vars)
            .then(|| self.inner.var(var.index()).map(Var::from_inner))
            .flatten()
    }

    /// Maps a [`model::Constraint`] from the source [`model::Model`] to its [`Row`] handle.
    #[must_use]
    pub fn row_for(&self, constraint: model::Constraint) -> Option<Row> {
        (constraint.index() < self.model_rows)
            .then(|| self.inner.row(constraint.index()).map(Row::from_inner))
            .flatten()
    }

    /// Returns the number of variables in this LP.
    #[must_use]
    pub fn num_vars(&self) -> usize {
        self.inner.num_vars()
    }

    /// Returns the number of constraint rows in this LP.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    /// Returns the [`Var`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn var(&self, index: usize) -> Option<Var> {
        self.inner.var(index).map(Var::from_inner)
    }

    /// Returns the [`Row`] handle at zero-based index `index`, or `None` if out of range.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<Row> {
        self.inner.row(index).map(Row::from_inner)
    }

    /// Returns total dual simplex pivots performed across all solves on this solver.
    #[must_use]
    pub fn pivots(&self) -> u64 {
        self.inner.pivots()
    }

    /// Returns the currently active [`model::Bounds`] of `var`, or `None` if unknown.
    #[must_use]
    pub fn bounds(&self, var: Var) -> Option<model::Bounds> {
        let (lo, hi) = self.inner.bounds(var.to_inner())?;
        let lo_opt = match lo {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };
        let hi_opt = match hi {
            domain::Endpoint::Finite(v) => Some(v),
            domain::Endpoint::Free => None,
        };

        bounds_from_sides(lo_opt, hi_opt).ok()
    }

    /// Captures an undo-trail [`Mark`] for subsequent bound tightenings.
    #[must_use]
    pub fn mark(&self) -> Mark {
        Mark {
            inner: self.inner.mark(),
        }
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the basis warm.
    pub fn undo(&mut self, mark: Mark) -> Result<(), Error> {
        self.inner.undo(mark.inner).map_err(Error::from)
    }

    /// Tightens one side of `var`'s active interval in place and records it on the undo trail.
    pub fn tighten(&mut self, var: Var, side: Side, value: i64) -> Result<Tightened, Error> {
        self.inner
            .tighten(var.to_inner(), side.to_inner(), value)
            .map(Tightened::from_inner)
            .map_err(Error::from)
    }

    /// Tightens `var`'s lower bound (`x >= lower`).
    pub fn tighten_lower(&mut self, var: Var, lower: i64) -> Result<Tightened, Error> {
        self.tighten(var, Side::Lower, lower)
    }

    /// Tightens `var`'s upper bound (`x <= upper`).
    pub fn tighten_upper(&mut self, var: Var, upper: i64) -> Result<Tightened, Error> {
        self.tighten(var, Side::Upper, upper)
    }

    /// Appends a permanent constraint row warm-started from the current basis.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        range: model::Range,
    ) -> Result<Row, Error> {
        let domain_range = domain_range_from_model(range)?;
        let mapped = terms.into_iter().map(|(v, c)| (v.to_inner(), c));

        self.inner
            .add_row(mapped, domain_range)
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Appends `sum(a_i * x_i) <= rhs` warm-started from the current basis.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` warm-started from the current basis.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Appends `sum(a_i * x_i) == rhs` warm-started from the current basis.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Appends `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_le_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Appends `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_ge_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Appends `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.inner
            .add_eq_rational(
                terms
                    .into_iter()
                    .map(|(v, r)| (v.to_inner(), r.to_number())),
                rhs.to_number(),
            )
            .map(Row::from_inner)
            .map_err(Error::from)
    }

    /// Solves the current LP warm-started from the active basis.
    pub fn solve(&mut self) -> Result<Outcome, Error> {
        let out = self.inner.solve()?;
        Ok(Outcome::from_inner(&out))
    }

    /// Solves the current LP warm-started from the active basis with a cap of `max_pivots`.
    pub fn solve_with_pivots(&mut self, max_pivots: u32) -> Result<Outcome, Error> {
        let out = self.inner.solve_with_pivots(max_pivots)?;
        Ok(Outcome::from_inner(&out))
    }

    /// Solves the current LP while polling a cooperative [`options::CancelToken`].
    pub fn solve_with_cancel(
        &mut self,
        max_pivots: u32,
        cancel: &options::CancelToken,
    ) -> Result<Outcome, Error> {
        let mut clock =
            clock::WorkClock::new(clock::WorkerId::MAIN, clock::FamilyWeights::default());
        let out = self.inner.solve_with_cancel(
            max_pivots,
            &mut clock,
            Some(cancel.as_core().as_atomic()),
        )?;

        Ok(Outcome::from_inner(&out))
    }
}

fn endpoint_from_opt(value: Option<i64>) -> Result<domain::Endpoint, Error> {
    match value {
        Some(v) => domain::Endpoint::finite_checked(v)
            .map_err(|_| Error::Bounds(model::BoundsError::LimitExceeded { bound: v })),
        None => Ok(domain::Endpoint::Free),
    }
}

fn bounds_from_sides(lower: Option<i64>, upper: Option<i64>) -> Result<model::Bounds, Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Bounds::between(lo, hi).map_err(Error::from),
        (Some(lo), None) => model::Bounds::at_least(lo).map_err(Error::from),
        (None, Some(hi)) => model::Bounds::at_most(hi).map_err(Error::from),
        (None, None) => Ok(model::Bounds::free()),
    }
}

fn domain_range_from_model(range: model::Range) -> Result<domain::Range, Error> {
    match (range.lower(), range.upper()) {
        (Some(lo), Some(hi)) if lo == hi => Ok(domain::Range::Equal(lo)),
        (Some(lo), Some(hi)) => domain::Range::between(lo, hi).map_err(|_| Error::CrossedRange),
        (Some(lo), None) => Ok(domain::Range::AtLeast(lo)),
        (None, Some(hi)) => Ok(domain::Range::AtMost(hi)),
        (None, None) => Err(Error::CrossedRange),
    }
}

fn model_range_from_bounds(lower: Option<i64>, upper: Option<i64>) -> Result<model::Range, Error> {
    match (lower, upper) {
        (Some(lo), Some(hi)) => model::Range::between(lo, hi).map_err(Error::from),
        (Some(lo), None) => Ok(model::Range::at_least(lo)),
        (None, Some(hi)) => Ok(model::Range::at_most(hi)),
        (None, None) => Err(Error::CrossedRange),
    }
}

fn bigint_gcd(mut a: BigInt, mut b: BigInt) -> BigInt {
    if a.is_negative() {
        a = -a;
    }
    if b.is_negative() {
        b = -b;
    }
    while !b.is_zero() {
        let rem = a % &b;
        a = b;
        b = rem;
    }

    a
}

fn bigint_lcm(a: BigInt, b: BigInt) -> BigInt {
    let g = bigint_gcd(a.clone(), b.clone());
    if g.is_zero() {
        BigInt::zero()
    } else {
        (a / g) * b
    }
}

fn scale_ray_to_i128(exact_entries: &[(Var, exact::Rational)]) -> Vec<(Var, i128)> {
    if exact_entries.is_empty() {
        return Vec::new();
    }

    let mut lcm_den = BigInt::from(1u8);
    for (_, val) in exact_entries {
        let big = val.to_big();
        lcm_den = bigint_lcm(lcm_den, big.denom().clone());
    }

    let mut scaled_nums: Vec<(Var, BigInt)> = Vec::with_capacity(exact_entries.len());
    let mut g = BigInt::zero();
    for (var, val) in exact_entries {
        let big = val.to_big();
        let factor = &lcm_den / big.denom();
        let scaled = big.numer() * factor;
        let abs_val = scaled.abs();
        g = if g.is_zero() {
            abs_val
        } else if abs_val.is_zero() {
            g
        } else {
            bigint_gcd(g, abs_val)
        };
        scaled_nums.push((*var, scaled));
    }

    if g.is_zero() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(scaled_nums.len());
    for (var, val) in scaled_nums {
        let reduced = val / &g;
        let Some(small) = reduced.to_i128() else {
            return Vec::new();
        };
        if small != 0 {
            out.push((var, small));
        }
    }

    out
}
