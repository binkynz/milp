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

mod build;
mod runner;
#[cfg(test)]
mod tests;

use num_bigint::BigInt;
use num_traits::{Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::{domain, scale};
use milp_exact::number;
use milp_lp::solver as lp_solver;

use crate::{exact, model, solve};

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
    pub(super) const fn to_inner(self) -> lp_solver::Side {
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
    pub(super) const fn from_inner(value: lp_solver::Tightened) -> Self {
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
    pub(super) solver_id: u64,
    pub(super) scale_gen: u64,
    pub(super) top_stamp: u64,
    pub(super) top_len: usize,
    pub(super) inner: lp_solver::Mark,
}

/// Terminal status of an exact LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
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

impl Status {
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

/// Exact Farkas infeasibility proof returned when [`Outcome::status`] is [`Status::Infeasible`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(Row, exact::Rational)>,
    margin: exact::Rational,
}

impl FarkasProof {
    fn from_inner_scaled(inner: &lp_solver::FarkasProof, row_scales: &[number::Rational]) -> Self {
        let multipliers = inner
            .multipliers()
            .iter()
            .map(|(row, mult)| {
                let public_row = Row::from_inner(*row);
                let scaled_mult = match row_scales.get(public_row.index()) {
                    Some(alpha) if alpha.as_ratio_i128() != Some((1, 1)) => mult * alpha,
                    _ => mult.clone(),
                };
                (public_row, exact::Rational::from_number(scaled_mult))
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
    fn from_inner_scaled(inner: &lp_solver::Ray, col_scales: &[number::Rational]) -> Self {
        let exact_entries: Vec<(Var, exact::Rational)> = inner
            .iter()
            .map(|(v, r)| {
                let var = Var::from_inner(v);
                let unscaled = match col_scales.get(var.index()) {
                    Some(s) if s.as_ratio_i128() != Some((1, 1)) => {
                        r.checked_div(s).unwrap_or_else(|| r.clone())
                    }
                    _ => r.clone(),
                };
                (var, exact::Rational::from_number(unscaled))
            })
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

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExactValues {
    objective: Option<exact::Rational>,
    bound: Option<exact::Rational>,
    primals: Option<Vec<exact::Rational>>,
    duals: Option<Vec<exact::Rational>>,
    reduced_costs: Option<Vec<exact::Rational>>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct OutcomeProof {
    farkas: Option<FarkasProof>,
    ray: Option<Ray>,
}

/// Complete exact result returned by [`Solver`] solve entrypoints.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    status: Status,
    values: ExactValues,
    proof: OutcomeProof,
    pivots: u64,
}

impl Outcome {
    pub(super) fn from_inner_scaled(
        inner: &lp_solver::LpOutcome,
        col_scales: &[number::Rational],
        row_scales: &[number::Rational],
        obj_scale: Option<&scale::ObjectiveRescale>,
    ) -> Self {
        let sigma = obj_scale.map(scale::ObjectiveRescale::sigma);
        let objective = match obj_scale {
            Some(rs) => inner
                .scaled_objective()
                .map(|r| exact::Rational::from_number(rs.unscale(r))),
            None => inner
                .objective()
                .map(|r| exact::Rational::from_number(r.clone())),
        };
        let bound = match obj_scale {
            Some(rs) => inner
                .scaled_bound()
                .map(|r| exact::Rational::from_number(rs.unscale(r))),
            None => inner
                .bound()
                .map(|r| exact::Rational::from_number(r.clone())),
        };
        let primals = inner.primals().map(|it| {
            it.enumerate()
                .map(|(idx, (_, v))| {
                    let unscaled = match col_scales.get(idx) {
                        Some(s) if s.as_ratio_i128() != Some((1, 1)) => {
                            v.checked_div(s).unwrap_or_else(|| v.clone())
                        }
                        _ => v.clone(),
                    };
                    exact::Rational::from_number(unscaled)
                })
                .collect()
        });
        let duals = inner.duals().map(|it| {
            it.enumerate()
                .map(|(idx, (_, d))| {
                    let mut val = match row_scales.get(idx) {
                        Some(alpha) if alpha.as_ratio_i128() != Some((1, 1)) => d * alpha,
                        _ => d.clone(),
                    };
                    if let Some(sig) = sigma
                        && sig.as_ratio_i128() != Some((1, 1))
                    {
                        val = val.checked_div(sig).unwrap_or(val);
                    }
                    exact::Rational::from_number(val)
                })
                .collect()
        });
        let reduced_costs = inner.reduced_costs().map(|it| {
            it.enumerate()
                .map(|(idx, (_, r))| {
                    let mut val = match col_scales.get(idx) {
                        Some(s) if s.as_ratio_i128() != Some((1, 1)) => r * s,
                        _ => r.clone(),
                    };
                    if let Some(sig) = sigma
                        && sig.as_ratio_i128() != Some((1, 1))
                    {
                        val = val.checked_div(sig).unwrap_or(val);
                    }
                    exact::Rational::from_number(val)
                })
                .collect()
        });

        Self {
            status: Status::from_inner(inner.verdict()),
            values: ExactValues {
                objective,
                bound,
                primals,
                duals,
                reduced_costs,
            },
            proof: OutcomeProof {
                farkas: inner
                    .farkas()
                    .map(|f| FarkasProof::from_inner_scaled(f, row_scales)),
                ray: inner.ray().map(|r| Ray::from_inner_scaled(r, col_scales)),
            },
            pivots: inner.pivots(),
        }
    }

    /// Returns the terminal [`Status`].
    #[must_use]
    pub const fn status(&self) -> Status {
        self.status
    }

    /// Returns the exact objective value in the caller's sense, if verified.
    #[must_use]
    pub const fn objective(&self) -> Option<&exact::Rational> {
        self.values.objective.as_ref()
    }

    /// Returns the exact dual bound in the caller's sense, if verified.
    #[must_use]
    pub const fn bound(&self) -> Option<&exact::Rational> {
        self.values.bound.as_ref()
    }

    /// Returns the exact primal value of `var`, if available.
    #[must_use]
    pub fn primal(&self, var: Var) -> Option<&exact::Rational> {
        self.values.primals.as_ref()?.get(var.index())
    }

    /// Returns the dense exact primal vector, if available.
    #[must_use]
    pub fn primals(&self) -> Option<&[exact::Rational]> {
        self.values.primals.as_deref()
    }

    /// Returns the exact dual multiplier of `row`, if available.
    #[must_use]
    pub fn dual(&self, row: Row) -> Option<&exact::Rational> {
        self.values.duals.as_ref()?.get(row.index())
    }

    /// Returns the dense exact dual vector, if available.
    #[must_use]
    pub fn duals(&self) -> Option<&[exact::Rational]> {
        self.values.duals.as_deref()
    }

    /// Returns the exact reduced cost of `var`, if available.
    #[must_use]
    pub fn reduced_cost(&self, var: Var) -> Option<&exact::Rational> {
        self.values.reduced_costs.as_ref()?.get(var.index())
    }

    /// Returns the dense exact reduced-cost vector, if available.
    #[must_use]
    pub fn reduced_costs(&self) -> Option<&[exact::Rational]> {
        self.values.reduced_costs.as_deref()
    }

    /// Returns the exact [`FarkasProof`] when [`Outcome::status`] is [`Status::Infeasible`].
    #[must_use]
    pub const fn farkas(&self) -> Option<&FarkasProof> {
        self.proof.farkas.as_ref()
    }

    /// Returns the exact recession [`Ray`] when unbounded or infeasible-or-unbounded.
    #[must_use]
    pub const fn ray(&self) -> Option<&Ray> {
        self.proof.ray.as_ref()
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

#[derive(Clone)]
pub(super) struct MirrorRow {
    pub(super) terms: Vec<(Var, i64)>,
    pub(super) range: model::Range,
}

#[derive(Clone)]
pub(super) struct MirrorObjective {
    pub(super) sense: model::Sense,
    pub(super) terms: Vec<(Var, i64)>,
    pub(super) offset: i64,
}

/// Incremental builder for a stateful warm-started [`Solver`].
#[derive(Default)]
pub struct Builder {
    pub(super) inner: lp_solver::LpBuilder,
    pub(super) col_scales: Vec<number::Rational>,
    pub(super) row_scales: Vec<number::Rational>,
    pub(super) scaled_bounds: Vec<(Option<i64>, Option<i64>)>,
    pub(super) scaled_rows: Vec<MirrorRow>,
    pub(super) scaled_obj: Option<MirrorObjective>,
    pub(super) obj_scale: Option<scale::ObjectiveRescale>,
}

/// Stateful incremental warm-started exact dual simplex LP solver.
pub struct Solver {
    pub(super) inner: lp_solver::LpSolver,
    pub(super) model_vars: usize,
    pub(super) model_rows: usize,
    pub(super) scaling: runner::ScalingState,
    pub(super) mirror: runner::SolverMirror,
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
