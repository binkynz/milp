//! Incremental warm-started exact linear programming ([`LpSolver`]) over `milp-lp`.
//!
//! Formulate LPs directly via [`LpModel`] or lower any pure-continuous single-level
//! [`model::BuiltModel`] with [`model::BuiltModel::to_lp`]. Supports in-place row addition,
//! objective replacement, trailed variable bound tightening, `mark()` / `undo()`, and exact
//! rational primals, duals, reduced costs, Farkas proofs, and recession rays.

mod build;
mod expr;
mod session;

use std::ops::Index;

use thiserror::Error;

use milp_exact::number;

pub use self::build::LpModel;
pub use self::expr::{IntoLpRhs, LpExpr, LpRowSpec};
pub use self::session::LpSolver;
use crate::{exact, exec, model, options, outcome};
pub use milp_lp::{
    BasisStatus, LpDuals, LpMethod, LpPresolve, LpScaling, Mark, Side, Status, Tightened,
};

/// Opaque variable handle minted by [`LpModel`] or mapped via [`LpSolver::var_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Var(u32);

impl Var {
    pub(crate) const fn from_slot(slot: u32) -> Self {
        Self(slot)
    }

    pub(crate) const fn from_lp(var: milp_lp::Var) -> Self {
        Self(var.slot())
    }

    pub(crate) const fn to_lp(self) -> milp_lp::Var {
        milp_lp::Var::from_slot(self.0)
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

    pub(crate) const fn from_lp(row: milp_lp::Row) -> Self {
        Self(row.slot())
    }

    /// Returns the zero-based constraint row index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Exact Farkas proof certifying LP primal infeasibility with strictly positive margin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(Row, exact::Rational)>,
    margin: exact::Rational,
}

impl FarkasProof {
    fn from_lp(proof: milp_lp::FarkasProof) -> Self {
        let multipliers = proof
            .multipliers()
            .iter()
            .map(|(r, m)| (Row::from_lp(*r), exact::Rational::from_number(m.clone())))
            .collect();
        let margin = exact::Rational::from_number(proof.margin().clone());
        Self {
            multipliers,
            margin,
        }
    }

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
    fn from_lp(ray: milp_lp::LpRay) -> Self {
        let entries = ray
            .entries()
            .iter()
            .map(|&(v, step)| (Var::from_lp(v), step))
            .collect();
        Self { entries }
    }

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

/// Optional deterministic controls passed to [`LpSolver::solve_with`].
#[non_exhaustive]
#[derive(Clone, Debug, Default)]
pub struct LpOptions {
    /// Optional simplex pivot cap per solve call.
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
    /// Simplex matrix scaling selector.
    pub scaling: LpScaling,
    /// Perturbation seed override.
    pub seed: u64,
    /// Whether to report dual multipliers and reduced costs.
    pub duals: LpDuals,
}

impl LpOptions {
    /// Creates unconstrained exact LP solve options.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the simplex pivot cap.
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

    /// Selects the simplex matrix scaling mode ([`LpScaling::Equilibrated`] or
    /// [`LpScaling::None`]).
    #[must_use]
    pub const fn with_scaling(mut self, scaling: LpScaling) -> Self {
        self.scaling = scaling;
        self
    }

    /// Selects whether to report dual multipliers and reduced costs ([`LpDuals::Report`] or
    /// [`LpDuals::Skip`]).
    ///
    /// Prefer [`LpDuals::Skip`] when only primals and the objective are read: optimality is still
    /// proven exactly, but neither vector is reduced to lowest terms.
    #[must_use]
    pub const fn with_duals(mut self, duals: LpDuals) -> Self {
        self.duals = duals;
        self
    }

    pub(crate) fn to_lp(&self) -> milp_lp::LpOptions {
        let mut out = milp_lp::LpOptions::new()
            .with_presolve(self.presolve)
            .with_method(self.method)
            .with_scaling(self.scaling)
            .with_seed(self.seed)
            .with_duals(self.duals);
        if let Some(pivots) = self.pivot_limit {
            out = out.with_pivot_limit(pivots);
        }
        if let Some(work_units) = self.work_limit {
            out = out.with_work_limit(work_units.get());
        }
        if let Some(ref cutoff) = self.cutoff {
            out = out.with_cutoff(cutoff.to_number());
        }
        if let Some(ref token) = self.cancel {
            out = out.with_cancel(token.as_core().clone());
        }
        out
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
    pub(crate) fn from_lp(sol: milp_lp::LpSolution) -> Self {
        let map_vec = |vals: &[number::Rational]| -> Vec<exact::Rational> {
            vals.iter()
                .cloned()
                .map(exact::Rational::from_number)
                .collect()
        };
        Self {
            status: sol.status(),
            stop_reason: sol.stop_reason().map(stop_reason_from_lp),
            objective: sol.objective().cloned().map(exact::Rational::from_number),
            safe_dual_bound: sol
                .safe_dual_bound()
                .cloned()
                .map(exact::Rational::from_number),
            primals: map_vec(sol.primals()),
            duals: map_vec(sol.duals()),
            reduced_costs: map_vec(sol.reduced_costs()),
            basis: sol.basis().to_vec(),
            farkas: sol.farkas().cloned().map(FarkasProof::from_lp),
            ray: sol.ray().cloned().map(LpRay::from_lp),
            pivots: sol.pivots(),
            work_units: sol.work_units(),
        }
    }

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
    ///
    /// `None` under [`LpDuals::Skip`], or when [`LpPresolve`] settled the solve without the direct
    /// simplex path.
    #[must_use]
    pub fn dual(&self, row: Row) -> Option<&exact::Rational> {
        self.duals.get(row.index())
    }

    /// Returns the exact unscaled reduced cost of `var` when solved to optimality (`None` in the
    /// same cases as [`LpSolution::dual`]).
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

    /// Returns cumulative simplex pivots performed by the session.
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
}

/// Shorthand lookup returning `&exact::Rational::ZERO` if `var` is out of range or unsolved.
/// Prefer [`LpSolution::primal`] when checking availability or variable membership.
impl Index<Var> for LpSolution {
    type Output = exact::Rational;

    fn index(&self, var: Var) -> &Self::Output {
        self.primals
            .get(var.index())
            .unwrap_or(&exact::ZERO_RATIONAL)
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

impl LpError {
    pub(crate) fn from_lp(err: milp_lp::LpError) -> Self {
        match err {
            milp_lp::LpError::Scaling(milp_lp::ScalingError::InfiniteConstraint) => {
                Self::Build(model::BuildError::InfiniteConstraint)
            }
            milp_lp::LpError::Scaling(e) => Self::Scaling(e),
            milp_lp::LpError::EmptyBounds => Self::Build(model::BuildError::EmptyBounds),
            milp_lp::LpError::UnreachableRow => Self::Build(model::BuildError::UnreachableRow),
            milp_lp::LpError::InfiniteConstraint => {
                Self::Build(model::BuildError::InfiniteConstraint)
            }
            milp_lp::LpError::NotPureLp { reason } => Self::NotPureLp { reason },
            milp_lp::LpError::UnknownVar(v) => Self::UnknownVar(Var::from_lp(v)),
            milp_lp::LpError::StaleMark => Self::StaleMark,
            milp_lp::LpError::WidensBound { reason } => Self::WidensBound { reason },
            milp_lp::LpError::Overflow => Self::Overflow,
            milp_lp::LpError::Simplex { detail } => Self::Simplex { detail },
            other => Self::Simplex {
                detail: other.to_string(),
            },
        }
    }
}

pub(crate) const fn sense_to_lp(sense: model::Sense) -> milp_lp::LpSense {
    match sense {
        model::Sense::Minimize => milp_lp::LpSense::Minimize,
        model::Sense::Maximize => milp_lp::LpSense::Maximize,
    }
}

const fn stop_reason_from_lp(reason: milp_lp::StopReason) -> outcome::StopReason {
    match reason {
        milp_lp::StopReason::Completed => outcome::StopReason::Completed,
        milp_lp::StopReason::WorkLimit => outcome::StopReason::WorkLimit,
        milp_lp::StopReason::Cancelled => outcome::StopReason::Cancelled,
        milp_lp::StopReason::Aborted | _ => outcome::StopReason::Aborted,
    }
}
