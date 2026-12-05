//! Dedicated incremental warm-started exact linear programming solver (`milp::lp`).
//!
//! Wraps the exact dual simplex engine ([`milp_simplex`]) with a clean modeling and re-solve API:
//! build a linear program, solve to exact optimality, append cutting planes or constraints in
//! place, tighten variable bounds with an undo trail (`mark` / `undo`), re-solve warm-started from
//! the current basis, and inspect exact rational primal values, dual multipliers, reduced costs,
//! Farkas infeasibility proofs, and exact integer recession rays.
//!
//! # References
//!
//! - David L. Applegate, William Cook, Sanjeeb Dash, Daniel G. Espinoza (2007). Exact solutions
//!   to linear programming problems. Operations Research Letters 35(6):693-699.
//! - Achim Koberstein (2005). The dual simplex method, techniques for a fast and stable
//!   implementation. Dissertation, Universität Paderborn.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One as _, Signed as _, ToPrimitive as _, Zero as _};
use thiserror::Error;

use milp_core::invariant as core_invariant;
use milp_core::model::{column as core_column, row as core_row};
use milp_exact::dixon;
use milp_simplex::engine::settings as simplex_settings;
use milp_simplex::model::builder as simplex_builder;
use milp_simplex::{
    basis, bound as simplex_bound, coefficient as simplex_coeff, column as simplex_column,
    cut as simplex_cut, engine, outcome, presolve as simplex_presolve, row as simplex_row,
    solution as simplex_solution, solve as simplex_solve, term as simplex_term, trail,
};

use crate::engine::completion;
use crate::{exact, model, solve};

/// Opaque variable handle minted by [`Builder`].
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

/// Opaque constraint row handle minted by [`Builder`] or [`Solver::add_row`].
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

/// Opaque undo-trail checkpoint captured by [`Solver::mark`] and restored by [`Solver::undo`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mark {
    solver_id: u64,
    top_stamp: u64,
    top_len: usize,
    engine_mark: trail::Mark,
    engine_gen: u64,
}

/// Bound side of a variable (`Lower` or `Upper`).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Lower variable bound (`x >= value`).
    Lower,
    /// Upper variable bound (`x <= value`).
    Upper,
}

/// Result of tightening a variable bound on [`Solver`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tightened {
    /// The bound strictly narrowed the variable's active interval and was recorded on the undo trail.
    Applied,
    /// The requested bound was no tighter than the currently active bound; nothing changed.
    Unchanged,
    /// The requested bound crossed the opposite bound, making the active box empty (the solver was
    /// not modified).
    Empty,
}

/// Terminal status of an incremental LP solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Status {
    /// Exact primal optimal solution and matching exact dual solution verified.
    Optimal,
    /// Proven infeasible with an exact [`FarkasProof`].
    Infeasible,
    /// Feasible point and exact integer recession [`Ray`] prove unboundedness.
    Unbounded,
    /// Exact integer recession [`Ray`] found, without confirming primal feasibility.
    InfeasibleOrUnbounded,
    /// Stopped because the caller's deterministic pivot budget was reached.
    PivotLimit,
    /// Engine stopped without proving optimality or infeasibility (numerical trouble or basis
    /// reconstruction limit).
    Unsolved,
}

/// Exact Farkas infeasibility proof returned when [`Outcome::status`] is [`Status::Infeasible`].
///
/// The non-zero row multipliers prove a strictly positive exact contradiction [`FarkasProof::margin`]
/// over the currently active non-steering bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FarkasProof {
    multipliers: Vec<(Row, exact::Rational)>,
    margin: exact::Rational,
}

impl FarkasProof {
    /// Returns the non-zero `(Row, exact::Rational)` dual multipliers forming the Farkas ray.
    pub fn multipliers(&self) -> &[(Row, exact::Rational)] {
        &self.multipliers
    }

    /// Returns the strictly positive exact contradiction margin proved by [`FarkasProof::multipliers`].
    pub fn margin(&self) -> &exact::Rational {
        &self.margin
    }
}

/// Exact integer recession ray proving unboundedness of the LP objective.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ray {
    entries: Vec<(Var, i128)>,
}

impl Ray {
    /// Returns the non-zero ray entry for `var`, or `None` if `var` does not move along the ray.
    pub fn get(&self, var: Var) -> Option<i128> {
        self.entries
            .binary_search_by_key(&var, |&(v, _)| v)
            .ok()
            .and_then(|at| self.entries.get(at))
            .map(|&(_, entry)| entry)
    }

    /// Iterates over all non-zero `(Var, i128)` entries in ascending variable order.
    pub fn iter(&self) -> impl Iterator<Item = (Var, i128)> + '_ {
        self.entries.iter().copied()
    }
}

/// Complete exact result returned by [`Solver::solve`] or [`Solver::solve_with_pivots`].
#[derive(Clone, Debug)]
pub struct Outcome {
    status: Status,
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
    /// Returns the terminal [`Status`].
    pub const fn status(&self) -> Status {
        self.status
    }

    /// Returns the exact objective value in the LP's configured [`model::Sense`], if available.
    pub fn objective(&self) -> Option<&exact::Rational> {
        self.objective.as_ref()
    }

    /// Returns the exact proven dual bound in the LP's configured [`model::Sense`], if available.
    pub fn bound(&self) -> Option<&exact::Rational> {
        self.bound.as_ref()
    }

    /// Returns the exact rational primal value of `var`, if an exact primal solution was verified.
    pub fn primal(&self, var: Var) -> Option<&exact::Rational> {
        self.primals.as_ref()?.get(var.index())
    }

    /// Iterates over all `(Var, &exact::Rational)` exact primal values in canonical variable order.
    pub fn primals(&self) -> Option<impl Iterator<Item = (Var, &exact::Rational)> + '_> {
        self.primals.as_ref().map(|vals| {
            vals.iter()
                .enumerate()
                .filter_map(|(slot, v)| u32::try_from(slot).ok().map(|s| (Var::from_slot(s), v)))
        })
    }

    /// Returns the exact rational dual multiplier (shadow price) of `row` in the LP's configured
    /// [`model::Sense`], if an exact optimal dual solution was verified.
    pub fn dual(&self, row: Row) -> Option<&exact::Rational> {
        self.duals.as_ref()?.get(row.index())
    }

    /// Iterates over all `(Row, &exact::Rational)` exact dual multipliers in row order.
    pub fn duals(&self) -> Option<impl Iterator<Item = (Row, &exact::Rational)> + '_> {
        self.duals.as_ref().map(|vals| {
            vals.iter()
                .enumerate()
                .filter_map(|(slot, v)| u32::try_from(slot).ok().map(|s| (Row::from_slot(s), v)))
        })
    }

    /// Returns the exact rational reduced cost `c_j - a_j^T y` of `var` in the LP's configured
    /// [`model::Sense`], if an exact optimal dual solution was verified.
    pub fn reduced_cost(&self, var: Var) -> Option<&exact::Rational> {
        self.reduced_costs.as_ref()?.get(var.index())
    }

    /// Iterates over all `(Var, &exact::Rational)` exact reduced costs in canonical variable order.
    pub fn reduced_costs(&self) -> Option<impl Iterator<Item = (Var, &exact::Rational)> + '_> {
        self.reduced_costs.as_ref().map(|vals| {
            vals.iter()
                .enumerate()
                .filter_map(|(slot, v)| u32::try_from(slot).ok().map(|s| (Var::from_slot(s), v)))
        })
    }

    /// Returns the exact [`FarkasProof`] when [`Outcome::status`] is [`Status::Infeasible`].
    pub fn farkas(&self) -> Option<&FarkasProof> {
        self.farkas.as_ref()
    }

    /// Returns the exact recession [`Ray`] when [`Outcome::status`] is [`Status::Unbounded`]
    /// or [`Status::InfeasibleOrUnbounded`].
    pub fn ray(&self) -> Option<&Ray> {
        self.ray.as_ref()
    }

    /// Returns the number of dual simplex pivots performed during this solve call.
    pub const fn pivots(&self) -> u64 {
        self.pivots
    }
}

/// Errors returned while building or mutating an incremental [`Solver`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum Error {
    /// Invalid variable bounds or row range.
    #[error(transparent)]
    Bounds(#[from] model::BoundsError),
    /// Exact rational or decimal row scaling failed.
    #[error(transparent)]
    Scaling(#[from] exact::ScalingError),
    /// Referenced a variable handle not belonging to this LP.
    #[error("unknown LP variable index {}", .0.index())]
    UnknownVar(Var),
    /// Linear coefficient exceeded the exact engine limit (`±2^46`).
    #[error("coefficient {coefficient} exceeds the exact engine limit")]
    CoefficientLimitExceeded {
        /// Out-of-range coefficient value.
        coefficient: i64,
    },
    /// Linear coefficient, bound, or activity overflowed exact arithmetic.
    #[error("coefficient, bound, or activity overflowed exact arithmetic")]
    Overflow,
    /// Attempted to add an empty row with no non-zero terms.
    #[error("constraint row must contain at least one non-zero term")]
    EmptyRow,
    /// A constraint row is unreachable over its variables' bounds.
    #[error("constraint row is unreachable over its variables' bounds")]
    UnreachableRow,
    /// Attempted to tighten a bound in a direction that would widen the active interval.
    #[error("requested bound would widen the currently active bound")]
    WidensBound,
    /// Trail mark was stale or came from a different solver instance.
    #[error("undo mark is stale or belongs to a different LP solver")]
    StaleMark,
    /// Called `build()` without setting an objective.
    #[error("LP builder has no objective")]
    NoObjective,
    /// Model cannot be lowered to an incremental LP because it uses MILP or multi-level features.
    #[error("model cannot be lowered to an incremental LP: {reason}")]
    NotPureLp {
        /// Plain explanation of why the model is not a pure single-level LP.
        reason: &'static str,
    },
    /// Exceeded internal 32-bit index capacity.
    #[error("LP exceeded maximum count of {kind}")]
    TooManyItems {
        /// Name of the item category that overflowed.
        kind: &'static str,
    },
    /// An internal LP engine invariant failed.
    #[error("internal LP invariant failed")]
    Invariant(#[source] solve::InvariantError),
}

/// Incremental builder for a warm-started exact LP [`Solver`].
#[derive(Default)]
pub struct Builder {
    vars: Vec<model::Bounds>,
    rows: Vec<PendingRow>,
    objective: Option<(model::Sense, Vec<(u32, i64)>, i64)>,
}

impl fmt::Debug for Builder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Builder")
            .field("vars", &self.vars.len())
            .field("rows", &self.rows.len())
            .field("has_objective", &self.objective.is_some())
            .finish()
    }
}

impl Builder {
    /// Creates an empty LP builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a continuous variable with validated [`model::Bounds`].
    pub fn add_var(&mut self, bounds: model::Bounds) -> Result<Var, Error> {
        let slot = u32::try_from(self.vars.len())
            .map_err(|_| Error::TooManyItems { kind: "variables" })?;
        self.vars.push(bounds);

        Ok(Var::from_slot(slot))
    }

    /// Adds a continuous variable bounded on `[lower, upper]`.
    pub fn add_bounded(&mut self, lower: i64, upper: i64) -> Result<Var, Error> {
        self.add_var(model::Bounds::between(lower, upper)?)
    }

    /// Adds a non-negative continuous variable on `[0, +infinity)`.
    pub fn add_nonnegative(&mut self) -> Result<Var, Error> {
        self.add_var(model::Bounds::nonnegative())
    }

    /// Adds an unbounded free continuous variable on `(-infinity, +infinity)`.
    pub fn add_free(&mut self) -> Result<Var, Error> {
        self.add_var(model::Bounds::free())
    }

    /// Adds a ranged linear constraint `range.lower <= sum(a_i * x_i) <= range.upper`.
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        range: model::Range,
    ) -> Result<Row, Error> {
        let summed = self.sum_terms(terms)?;
        if summed.is_empty() {
            return Err(Error::EmptyRow);
        }
        let engine_range = range.to_engine().ok_or_else(|| {
            Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                &"milp::lp::row_range",
            )))
        })?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| Error::TooManyItems {
            kind: "constraints",
        })?;
        self.rows.push(PendingRow {
            terms: summed,
            range: engine_range,
        });

        Ok(Row::from_slot(slot))
    }

    /// Adds a linear inequality `sum(a_i * x_i) <= rhs`.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Adds a linear inequality `sum(a_i * x_i) >= rhs`.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Adds a linear equality `sum(a_i * x_i) == rhs`.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Adds a two-sided ranged constraint `lower <= sum(a_i * x_i) <= upper`.
    pub fn add_range(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        lower: i64,
        upper: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::between(lower, upper)?)
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values by losslessly clearing
    /// denominators into minimal coprime integers.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values by losslessly clearing
    /// denominators into minimal coprime integers.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values by losslessly clearing
    /// denominators into minimal coprime integers.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Adds `sum(a_i * x_i) <= rhs` over exact [`exact::Decimal`] values by losslessly clearing
    /// denominators into minimal coprime integers.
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

    /// Adds `sum(a_i * x_i) >= rhs` over exact [`exact::Decimal`] values by losslessly clearing
    /// denominators into minimal coprime integers.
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

    /// Adds `sum(a_i * x_i) == rhs` over exact [`exact::Decimal`] values by losslessly clearing
    /// denominators into minimal coprime integers.
    pub fn add_eq_decimal(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Decimal)>,
        rhs: exact::Decimal,
    ) -> Result<Row, Error> {
        let rat = rhs.to_rational();
        self.add_eq_rational(terms.into_iter().map(|(v, d)| (v, d.to_rational())), rat)
    }

    /// Sets the linear objective with zero constant offset.
    pub fn set_objective(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<(), Error> {
        self.set_objective_with_offset(sense, terms, 0)
    }

    /// Sets the linear objective with an exact integer constant `offset`.
    pub fn set_objective_with_offset(
        &mut self,
        sense: model::Sense,
        terms: impl IntoIterator<Item = (Var, i64)>,
        offset: i64,
    ) -> Result<(), Error> {
        let summed = self.sum_terms(terms)?;
        self.objective = Some((sense, summed, offset));

        Ok(())
    }

    /// Finalizes the LP and constructs a stateful warm-started [`Solver`].
    pub fn build(self) -> Result<Solver, Error> {
        let Some((sense, raw_obj, offset)) = self.objective else {
            return Err(Error::NoObjective);
        };

        let mut costs_min = vec![0_i64; self.vars.len()];
        for (slot, coeff) in raw_obj {
            let min_coeff = match sense {
                model::Sense::Minimize => coeff,
                model::Sense::Maximize => coeff.checked_neg().ok_or(Error::Overflow)?,
            };
            if let Some(c) = costs_min.get_mut(slot as usize) {
                *c = min_coeff;
            }
        }
        let offset_min = match sense {
            model::Sense::Minimize => i128::from(offset),
            model::Sense::Maximize => -i128::from(offset),
        };
        let (simplex_engine, col_meta, row_meta) =
            build_engine_from_state(&self.vars, &self.rows, &costs_min, 0)?;

        Ok(Solver {
            solver_id: next_solver_id(),
            engine: simplex_engine,
            engine_gen: 0,
            pivots_offset: 0,
            sense,
            costs_min,
            offset_min,
            user_bounds: self.vars,
            user_trail: Vec::new(),
            next_stamp: 1,
            cols: col_meta,
            rows: row_meta,
        })
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<Row, Error> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            if var.index() >= self.vars.len() {
                return Err(Error::UnknownVar(var));
            }
            checked.push((var, coeff));
        }
        let scaled = exact::scale_rational_row(checked, lower, upper)?;
        let range = match (scaled.lower, scaled.upper) {
            (Some(lo), Some(hi)) => model::Range::between(lo, hi)?,
            (Some(lo), None) => model::Range::at_least(lo),
            (None, Some(hi)) => model::Range::at_most(hi),
            (None, None) => {
                return Err(Error::Invariant(solve::InvariantError::new(
                    core_invariant::Error::new(&"milp::lp::scaled_row_range"),
                )));
            }
        };

        self.add_row(scaled.terms, range)
    }

    fn sum_terms(
        &self,
        terms: impl IntoIterator<Item = (Var, i64)>,
    ) -> Result<Vec<(u32, i64)>, Error> {
        sum_lp_terms(self.vars.len(), terms)
    }
}

/// Stateful incremental warm-started exact dual simplex LP solver.
///
/// Construct via [`Builder::build`], solve with [`Solver::solve`], then mutate in place using
/// [`Solver::add_row`], [`Solver::tighten_lower`], [`Solver::tighten_upper`], [`Solver::mark`],
/// and [`Solver::undo`] to re-solve warm-started directly from the current basis.
pub struct Solver {
    solver_id: u64,
    engine: engine::Engine,
    engine_gen: u64,
    pivots_offset: u64,
    sense: model::Sense,
    costs_min: Vec<i64>,
    offset_min: i128,
    user_bounds: Vec<model::Bounds>,
    user_trail: Vec<UserTrailEntry>,
    next_stamp: u64,
    cols: Vec<ColMeta>,
    rows: Vec<RowMeta>,
}

impl fmt::Debug for Solver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Solver")
            .field("num_vars", &self.num_vars())
            .field("num_rows", &self.num_rows())
            .field("sense", &self.sense)
            .field("pivots", &self.pivots())
            .finish()
    }
}

impl Solver {
    /// Returns the number of variables in this LP.
    pub fn num_vars(&self) -> usize {
        self.cols.len()
    }

    /// Returns the number of constraint rows currently in this LP (including rows appended via
    /// [`Solver::add_row`]).
    pub fn num_rows(&self) -> usize {
        self.rows.len()
    }

    /// Returns the [`Var`] handle for zero-based variable slot `index`, or `None` if out of range.
    pub fn var(&self, index: usize) -> Option<Var> {
        (index < self.cols.len())
            .then(|| u32::try_from(index).ok().map(Var::from_slot))
            .flatten()
    }

    /// Returns the [`Row`] handle for zero-based constraint slot `index`, or `None` if out of range.
    pub fn row(&self, index: usize) -> Option<Row> {
        (index < self.rows.len())
            .then(|| u32::try_from(index).ok().map(Row::from_slot))
            .flatten()
    }

    /// Maps a [`model::Var`] from a source [`model::Model`] to its corresponding [`Var`] handle,
    /// or returns `None` if its index is out of range.
    pub fn var_for(&self, var: model::Var) -> Option<Var> {
        self.var(var.index())
    }

    /// Maps a [`model::Constraint`] from a source [`model::Model`] to its corresponding [`Row`]
    /// handle, or returns `None` if its index is out of range.
    pub fn row_for(&self, constraint: model::Constraint) -> Option<Row> {
        self.row(constraint.index())
    }

    pub(crate) fn from_model(mdl: &model::Model) -> Result<Self, Error> {
        if mdl.num_levels() != 1 {
            return Err(Error::NotPureLp {
                reason: "model has multiple objective levels",
            });
        }
        if !mdl.lazy_specs().is_empty() {
            return Err(Error::NotPureLp {
                reason: "model has registered lazy constraint families",
            });
        }
        let problem = mdl.base_problem();
        if !problem.indicators().records().is_empty() {
            return Err(Error::NotPureLp {
                reason: "model has indicator constraints",
            });
        }
        if problem
            .columns()
            .iter()
            .any(|(_, col)| col.integrality() != core_column::Integrality::Continuous)
        {
            return Err(Error::NotPureLp {
                reason: "model has integer variables",
            });
        }

        let sense = mdl
            .senses()
            .first()
            .copied()
            .unwrap_or(model::Sense::Minimize);
        let level0 = model::LevelId::from_slot(0);
        let listed_level = problem
            .objectives()
            .level(level0.to_internal())
            .ok_or_else(|| {
                Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                    &"milp::lp::from_model_level",
                )))
            })?;
        let obj_terms = problem
            .objectives()
            .objective(listed_level.objective())
            .ok_or_else(|| {
                Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                    &"milp::lp::from_model_objective",
                )))
            })?
            .terms();

        let mut user_bounds = Vec::with_capacity(problem.columns().len());
        for (_, col) in problem.columns().iter() {
            user_bounds.push(model::Bounds::new(
                col.lower().finite(),
                col.upper().finite(),
            )?);
        }

        let mut pending_rows = Vec::with_capacity(mdl.num_rows());
        for (_, listed_row) in problem.rows().iter().take(mdl.num_rows()) {
            let terms = listed_row
                .terms()
                .iter()
                .map(|&(c, a)| (c.get(), a))
                .collect();
            pending_rows.push(PendingRow {
                terms,
                range: listed_row.range(),
            });
        }

        let mut costs_min = vec![0_i64; user_bounds.len()];
        for &(col_id, coeff) in obj_terms {
            if let Some(slot) = costs_min.get_mut(col_id.slot()) {
                *slot = coeff;
            }
        }
        let offset_min = listed_level.offset();

        let (simplex_engine, col_meta, row_meta) =
            build_engine_from_state(&user_bounds, &pending_rows, &costs_min, 0)?;

        Ok(Self {
            solver_id: next_solver_id(),
            engine: simplex_engine,
            engine_gen: 0,
            pivots_offset: 0,
            sense,
            costs_min,
            offset_min,
            user_bounds,
            user_trail: Vec::new(),
            next_stamp: 1,
            cols: col_meta,
            rows: row_meta,
        })
    }

    /// Returns the total dual simplex pivots performed across all solves on this solver.
    pub fn pivots(&self) -> u64 {
        self.pivots_offset
            .saturating_add(self.engine.counters().pivots)
    }

    /// Returns the currently active [`model::Bounds`] of `var` (respecting free sides and any
    /// trailed tightenings), or `None` if `var` is unknown.
    pub fn bounds(&self, var: Var) -> Option<model::Bounds> {
        self.user_bounds.get(var.index()).copied()
    }

    /// Captures an undo-trail [`Mark`] for subsequent bound tightenings.
    pub fn mark(&self) -> Mark {
        Mark {
            solver_id: self.solver_id,
            top_stamp: self.user_trail.last().map_or(0, |entry| entry.stamp),
            top_len: self.user_trail.len(),
            engine_mark: self.engine.mark(),
            engine_gen: self.engine_gen,
        }
    }

    /// Unwinds all trailed bound tightenings made since `mark` while keeping the current basis for
    /// warm re-solving.
    ///
    /// Fails with [`Error::StaleMark`] if `mark` is stale or came from another solver.
    pub fn undo(&mut self, mark: Mark) -> Result<(), Error> {
        if mark.solver_id != self.solver_id || mark.top_len > self.user_trail.len() {
            return Err(Error::StaleMark);
        }
        let stamp_matches = match mark.top_len {
            0 => mark.top_stamp == 0,
            len => self
                .user_trail
                .get(len - 1)
                .is_some_and(|entry| entry.stamp == mark.top_stamp),
        };
        if !stamp_matches {
            return Err(Error::StaleMark);
        }

        if mark.engine_gen == self.engine_gen {
            self.engine
                .undo(mark.engine_mark)
                .map_err(|_| Error::StaleMark)?;
            while self.user_trail.len() > mark.top_len {
                if let Some(entry) = self.user_trail.pop()
                    && let Some(slot) = self.user_bounds.get_mut(entry.slot)
                {
                    *slot = entry.prev;
                }
            }

            return Ok(());
        }

        let mut restored = self.user_bounds.clone();
        for entry in self.user_trail.iter().skip(mark.top_len).rev() {
            if let Some(slot) = restored.get_mut(entry.slot) {
                *slot = entry.prev;
            }
        }
        let pending_rows = self.pending_rows();
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) =
            build_engine_from_state(&restored, &pending_rows, &self.costs_min, 0)?;
        self.user_trail.truncate(mark.top_len);
        self.user_bounds = restored;
        self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    /// Tightens one side of `var`'s active interval in place and records the change on the undo
    /// trail.
    pub fn tighten(&mut self, var: Var, side: Side, value: i64) -> Result<Tightened, Error> {
        let idx = var.index();
        let Some(cur) = self.user_bounds.get(idx).copied() else {
            return Err(Error::UnknownVar(var));
        };
        let Some(meta) = self.cols.get(idx).copied() else {
            return Err(Error::UnknownVar(var));
        };
        if !(model::Bounds::MIN..=model::Bounds::MAX).contains(&value) {
            return Err(Error::Bounds(model::BoundsError::LimitExceeded {
                bound: value,
            }));
        }

        let new_bounds = match side {
            Side::Lower => {
                if let Some(lo) = cur.lower() {
                    if value < lo {
                        return Err(Error::WidensBound);
                    }
                    if value == lo {
                        return Ok(Tightened::Unchanged);
                    }
                }
                if cur.upper().is_some_and(|hi| value > hi) {
                    return Ok(Tightened::Empty);
                }
                model::Bounds::new(Some(value), cur.upper()).map_err(Error::Bounds)?
            }
            Side::Upper => {
                if let Some(hi) = cur.upper() {
                    if value > hi {
                        return Err(Error::WidensBound);
                    }
                    if value == hi {
                        return Ok(Tightened::Unchanged);
                    }
                }
                if cur.lower().is_some_and(|lo| value < lo) {
                    return Ok(Tightened::Empty);
                }
                model::Bounds::new(cur.lower(), Some(value)).map_err(Error::Bounds)?
            }
        };

        let active = self
            .engine
            .bounds(simplex_bound::Target::Column(meta.id))
            .ok_or_else(|| {
                Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                    &"milp::lp::tighten_bounds",
                )))
            })?;
        let fits_warm = match side {
            Side::Lower => {
                value > active.lower()
                    && value <= active.upper()
                    && !(meta.initially_free_upper && value == active.upper())
            }
            Side::Upper => {
                value < active.upper()
                    && value >= active.lower()
                    && !(meta.initially_free_lower && value == active.lower())
            }
        };

        if fits_warm {
            let s = match side {
                Side::Lower => simplex_bound::Side::Lower,
                Side::Upper => simplex_bound::Side::Upper,
            };
            let _ = self
                .engine
                .tighten(meta.id, s, value)
                .map_err(|err| match err {
                    simplex_bound::Error::UnknownColumn(_) => Error::UnknownVar(var),
                    simplex_bound::Error::Widens { .. } => Error::WidensBound,
                    _ => Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                        &"milp::lp::tighten",
                    ))),
                })?;
        } else {
            let mut next_bounds = self.user_bounds.clone();
            if let Some(slot) = next_bounds.get_mut(idx) {
                *slot = new_bounds;
            }
            let pending_rows = self.pending_rows();
            let (rebuilt_engine, rebuilt_cols, rebuilt_rows) = build_engine_from_state(
                &next_bounds,
                &pending_rows,
                &self.costs_min,
                value.saturating_abs(),
            )?;
            self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);
        }

        let stamp = self.next_stamp;
        self.next_stamp = self.next_stamp.saturating_add(1);
        self.user_trail.push(UserTrailEntry {
            stamp,
            slot: idx,
            prev: cur,
        });
        if let Some(slot) = self.user_bounds.get_mut(idx) {
            *slot = new_bounds;
        }

        Ok(Tightened::Applied)
    }

    /// Tightens the lower bound of `var` to `lower` (`x >= lower`), recorded on the undo trail.
    pub fn tighten_lower(&mut self, var: Var, lower: i64) -> Result<Tightened, Error> {
        self.tighten(var, Side::Lower, lower)
    }

    /// Tightens the upper bound of `var` to `upper` (`x <= upper`), recorded on the undo trail.
    pub fn tighten_upper(&mut self, var: Var, upper: i64) -> Result<Tightened, Error> {
        self.tighten(var, Side::Upper, upper)
    }

    /// Appends a permanent global linear row/cut in place while preserving the current basis for
    /// dual simplex warm-starting.
    ///
    /// Appended rows are not removed by [`Solver::undo`].
    pub fn add_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        range: model::Range,
    ) -> Result<Row, Error> {
        let summed = sum_lp_terms(self.cols.len(), terms)?;
        if summed.is_empty() {
            return Err(Error::EmptyRow);
        }
        let engine_range = range.to_engine().ok_or_else(|| {
            Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                &"milp::lp::append_row_range",
            )))
        })?;
        let pairs: Vec<(simplex_column::Id, i64)> = summed
            .iter()
            .map(|&(slot, coeff)| {
                self.cols
                    .get(slot as usize)
                    .map(|meta| (meta.id, coeff))
                    .ok_or(Error::UnknownVar(Var::from_slot(slot)))
            })
            .collect::<Result<_, _>>()?;
        let simplex_terms = simplex_term::Terms::from_values(pairs).map_err(|_| Error::Overflow)?;
        let slot = u32::try_from(self.rows.len()).map_err(|_| Error::TooManyItems {
            kind: "constraints",
        })?;
        let has_free_var = summed.iter().any(|&(c, _)| {
            self.user_bounds
                .get(c as usize)
                .is_some_and(|b| b.lower().is_none() || b.upper().is_none())
        });
        let exceeds_steering_box =
            has_free_var && self.row_exceeds_engine_box(&summed, engine_range);
        if exceeds_steering_box {
            self.rebuild_with_appended_row(summed, engine_range)?;

            return Ok(Row::from_slot(slot));
        }

        match self.engine.append_row(simplex_terms, engine_range) {
            Ok(id) => {
                self.rows.push(RowMeta {
                    id,
                    terms: summed,
                    range: engine_range,
                });

                Ok(Row::from_slot(slot))
            }
            Err(simplex_cut::Error::UnreachableRange { .. }) if has_free_var => {
                self.rebuild_with_appended_row(summed, engine_range)?;

                Ok(Row::from_slot(slot))
            }
            Err(err) => Err(match err {
                simplex_cut::Error::UnreachableRange { .. } => Error::UnreachableRow,
                simplex_cut::Error::UnknownColumn(c) => Error::UnknownVar(Var::from_slot(c.get())),
                simplex_cut::Error::RowNotRepresentable { .. } => Error::Overflow,
                simplex_cut::Error::TooMany { .. } => Error::TooManyItems {
                    kind: "constraints",
                },
                simplex_cut::Error::Invariant(_) => Error::Invariant(solve::InvariantError::new(
                    core_invariant::Error::new(&"milp::lp::append_row"),
                )),
                _ => Error::Overflow,
            }),
        }
    }

    /// Appends a linear inequality `sum(a_i * x_i) <= rhs` warm-started from the current basis.
    pub fn add_le(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_most(rhs))
    }

    /// Appends a linear inequality `sum(a_i * x_i) >= rhs` warm-started from the current basis.
    pub fn add_ge(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::at_least(rhs))
    }

    /// Appends a linear equality `sum(a_i * x_i) == rhs` warm-started from the current basis.
    pub fn add_eq(
        &mut self,
        terms: impl IntoIterator<Item = (Var, i64)>,
        rhs: i64,
    ) -> Result<Row, Error> {
        self.add_row(terms, model::Range::equal(rhs))
    }

    /// Appends `sum(a_i * x_i) <= rhs` over exact [`exact::Rational`] values warm-started from
    /// the current basis.
    pub fn add_le_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, None, Some(rhs))
    }

    /// Appends `sum(a_i * x_i) >= rhs` over exact [`exact::Rational`] values warm-started from
    /// the current basis.
    pub fn add_ge_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, Some(rhs), None)
    }

    /// Appends `sum(a_i * x_i) == rhs` over exact [`exact::Rational`] values warm-started from
    /// the current basis.
    pub fn add_eq_rational(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        rhs: exact::Rational,
    ) -> Result<Row, Error> {
        self.add_scaled_rational_row(terms, Some(rhs.clone()), Some(rhs))
    }

    /// Solves the current LP warm-started from the active basis with a generous default pivot cap.
    pub fn solve(&mut self) -> Result<Outcome, Error> {
        let size = u64::try_from(self.cols.len())
            .unwrap_or(u64::MAX)
            .saturating_add(u64::try_from(self.rows.len()).unwrap_or(u64::MAX));
        let cap = size.saturating_mul(64).clamp(100_000, u64::from(u32::MAX));
        let max_pivots = u32::try_from(cap).unwrap_or(u32::MAX);

        self.solve_with_pivots(max_pivots)
    }

    /// Solves the current LP warm-started from the active basis with a deterministic cap of
    /// `max_pivots` dual simplex pivots.
    pub fn solve_with_pivots(&mut self, max_pivots: u32) -> Result<Outcome, Error> {
        let total_pivots_before = self.pivots();
        let mut pivots_remaining = max_pivots;

        for attempt in 0..2 {
            let active_cols = self.snapshot_active_columns()?;
            let engine_pivots_before = self.engine.counters().pivots;
            let request = simplex_solve::Request {
                budget: simplex_solve::Budget {
                    pivots: simplex_solve::Pivots::new(pivots_remaining),
                },
                cutoff: None,
                bound: simplex_solve::Bound::Each,
            };
            let raw_outcome = self.engine.solve(request).map_err(|_| {
                Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                    &"milp::lp::solve",
                )))
            })?;

            let retry_wider = attempt == 0
                && matches!(
                    &raw_outcome,
                    outcome::Outcome::Unsolved(unsolved)
                        if unsolved.cause == outcome::Cause::Numerical(outcome::Trouble::Certificate)
                )
                && self
                    .user_bounds
                    .iter()
                    .any(|b| b.lower().is_none() || b.upper().is_none());

            let lp_outcome = match raw_outcome {
                outcome::Outcome::Infeasible(farkas) => {
                    let multipliers = farkas
                        .multipliers()
                        .iter()
                        .map(|&(row_id, mult)| {
                            (
                                Row::from_slot(row_id.get()),
                                exact::Rational::from_multiplier(mult),
                            )
                        })
                        .collect();
                    let margin = exact::Rational::from_simplex_value(farkas.margin());

                    Outcome {
                        status: Status::Infeasible,
                        objective: None,
                        bound: None,
                        primals: None,
                        duals: None,
                        reduced_costs: None,
                        farkas: Some(FarkasProof {
                            multipliers,
                            margin,
                        }),
                        ray: None,
                        pivots: 0,
                    }
                }
                outcome::Outcome::Optimal(view) => evaluate_optimal_view(
                    &view,
                    &active_cols,
                    &self.rows,
                    &self.costs_min,
                    self.offset_min,
                    self.sense,
                    0,
                ),
                outcome::Outcome::Unsolved(unsolved)
                    if unsolved.cause == outcome::Cause::Budget =>
                {
                    Outcome {
                        status: Status::PivotLimit,
                        objective: None,
                        bound: None,
                        primals: None,
                        duals: None,
                        reduced_costs: None,
                        farkas: None,
                        ray: None,
                        pivots: 0,
                    }
                }
                outcome::Outcome::Cutoff(_) | outcome::Outcome::Unsolved(_) => Outcome {
                    status: Status::Unsolved,
                    objective: None,
                    bound: None,
                    primals: None,
                    duals: None,
                    reduced_costs: None,
                    farkas: None,
                    ray: None,
                    pivots: 0,
                },
            };

            let spent = u32::try_from(
                self.engine
                    .counters()
                    .pivots
                    .saturating_sub(engine_pivots_before),
            )
            .unwrap_or(u32::MAX);
            pivots_remaining = pivots_remaining.saturating_sub(spent);

            if retry_wider && pivots_remaining > 0 {
                let pending_rows = self.pending_rows();
                if let Ok((rebuilt_engine, rebuilt_cols, rebuilt_rows)) = build_engine_from_state(
                    &self.user_bounds,
                    &pending_rows,
                    &self.costs_min,
                    simplex_column::Bounds::LIMIT,
                ) {
                    self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);
                    continue;
                }
            }

            let mut final_outcome = lp_outcome;
            final_outcome.pivots = self.pivots().saturating_sub(total_pivots_before);

            return Ok(final_outcome);
        }

        Ok(Outcome {
            status: Status::Unsolved,
            objective: None,
            bound: None,
            primals: None,
            duals: None,
            reduced_costs: None,
            farkas: None,
            ray: None,
            pivots: self.pivots().saturating_sub(total_pivots_before),
        })
    }

    fn add_scaled_rational_row(
        &mut self,
        terms: impl IntoIterator<Item = (Var, exact::Rational)>,
        lower: Option<exact::Rational>,
        upper: Option<exact::Rational>,
    ) -> Result<Row, Error> {
        let mut checked = Vec::new();
        for (var, coeff) in terms {
            if var.index() >= self.cols.len() {
                return Err(Error::UnknownVar(var));
            }
            checked.push((var, coeff));
        }
        let scaled = exact::scale_rational_row(checked, lower, upper)?;
        let range = match (scaled.lower, scaled.upper) {
            (Some(lo), Some(hi)) => model::Range::between(lo, hi)?,
            (Some(lo), None) => model::Range::at_least(lo),
            (None, Some(hi)) => model::Range::at_most(hi),
            (None, None) => {
                return Err(Error::Invariant(solve::InvariantError::new(
                    core_invariant::Error::new(&"milp::lp::scaled_append_range"),
                )));
            }
        };

        self.add_row(scaled.terms, range)
    }

    fn row_exceeds_engine_box(&self, terms: &[(u32, i64)], range: simplex_row::Range) -> bool {
        let mut min_act: i128 = 0;
        let mut max_act: i128 = 0;
        for &(slot, coeff) in terms {
            let Some(meta) = self.cols.get(slot as usize) else {
                return false;
            };
            let Some(bounds) = self.engine.bounds(simplex_bound::Target::Column(meta.id)) else {
                return false;
            };
            let c = i128::from(coeff);
            let lo = i128::from(bounds.lower());
            let hi = i128::from(bounds.upper());
            if c >= 0 {
                min_act = min_act.saturating_add(c.saturating_mul(lo));
                max_act = max_act.saturating_add(c.saturating_mul(hi));
            } else {
                min_act = min_act.saturating_add(c.saturating_mul(hi));
                max_act = max_act.saturating_add(c.saturating_mul(lo));
            }
        }
        match range {
            simplex_row::Range::AtLeast(v) => i128::from(v) > max_act,
            simplex_row::Range::AtMost(v) => i128::from(v) < min_act,
            simplex_row::Range::Equal(v) => i128::from(v) < min_act || i128::from(v) > max_act,
            simplex_row::Range::Between(b) => {
                i128::from(b.lower()) > max_act || i128::from(b.upper()) < min_act
            }
        }
    }

    fn rebuild_with_appended_row(
        &mut self,
        summed: Vec<(u32, i64)>,
        engine_range: simplex_row::Range,
    ) -> Result<(), Error> {
        let mut pending_rows = self.pending_rows();
        pending_rows.push(PendingRow {
            terms: summed,
            range: engine_range,
        });
        let rhs_mag = range_magnitude(engine_range);
        let (rebuilt_engine, rebuilt_cols, rebuilt_rows) =
            build_engine_from_state(&self.user_bounds, &pending_rows, &self.costs_min, rhs_mag)
                .or_else(|err| match err {
                    Error::UnreachableRow => build_engine_from_state(
                        &self.user_bounds,
                        &pending_rows,
                        &self.costs_min,
                        simplex_column::Bounds::LIMIT,
                    ),
                    other => Err(other),
                })?;
        self.replace_engine(rebuilt_engine, rebuilt_cols, rebuilt_rows);

        Ok(())
    }

    fn pending_rows(&self) -> Vec<PendingRow> {
        self.rows
            .iter()
            .map(|r| PendingRow {
                terms: r.terms.clone(),
                range: r.range,
            })
            .collect()
    }

    fn replace_engine(
        &mut self,
        rebuilt_engine: engine::Engine,
        rebuilt_cols: Vec<ColMeta>,
        rebuilt_rows: Vec<RowMeta>,
    ) {
        self.pivots_offset = self
            .pivots_offset
            .saturating_add(self.engine.counters().pivots);
        self.engine = rebuilt_engine;
        self.cols = rebuilt_cols;
        self.rows = rebuilt_rows;
        self.engine_gen = self.engine_gen.saturating_add(1);
    }

    fn snapshot_active_columns(&self) -> Result<Vec<ActiveCol>, Error> {
        self.cols
            .iter()
            .zip(&self.user_bounds)
            .map(|(meta, user)| {
                let active = self
                    .engine
                    .bounds(simplex_bound::Target::Column(meta.id))
                    .ok_or_else(|| {
                        Error::Invariant(solve::InvariantError::new(core_invariant::Error::new(
                            &"milp::lp::active_bounds",
                        )))
                    })?;
                Ok(ActiveCol {
                    id: meta.id,
                    lower: active.lower(),
                    upper: active.upper(),
                    free_lower: user.lower().is_none(),
                    free_upper: user.upper().is_none(),
                })
            })
            .collect()
    }
}

fn next_solver_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

#[derive(Clone, Copy)]
struct UserTrailEntry {
    stamp: u64,
    slot: usize,
    prev: model::Bounds,
}

#[derive(Clone)]
struct PendingRow {
    terms: Vec<(u32, i64)>,
    range: simplex_row::Range,
}

#[derive(Clone, Copy)]
struct ColMeta {
    id: simplex_column::Id,
    initially_free_lower: bool,
    initially_free_upper: bool,
}

fn range_magnitude(range: simplex_row::Range) -> i64 {
    match range {
        simplex_row::Range::Equal(v)
        | simplex_row::Range::AtLeast(v)
        | simplex_row::Range::AtMost(v) => v.saturating_abs(),
        simplex_row::Range::Between(b) => {
            b.lower().saturating_abs().max(b.upper().saturating_abs())
        }
    }
}

pub(crate) fn equilibrated_simplex_settings() -> simplex_settings::Settings {
    let mut settings = simplex_settings::Settings::default();
    settings.dual.scaling = simplex_settings::Scaling::Equilibrated;
    settings
}

fn build_engine_from_state(
    user_bounds: &[model::Bounds],
    pending_rows: &[PendingRow],
    costs_min: &[i64],
    extra_scale: i64,
) -> Result<(engine::Engine, Vec<ColMeta>, Vec<RowMeta>), Error> {
    let steering_boxes = compute_steering_boxes(user_bounds, pending_rows, extra_scale)?;
    let mut sb = simplex_builder::Builder::new();
    let mut col_meta = Vec::with_capacity(user_bounds.len());

    for (&bounds, &boxed) in user_bounds.iter().zip(&steering_boxes) {
        let steering = simplex_column::Steering {
            lower: bounds.lower().is_none(),
            upper: bounds.upper().is_none(),
        };
        let id = if steering.lower || steering.upper {
            sb.steered(boxed, steering)
        } else {
            sb.column(boxed)
        }
        .map_err(|_| Error::Overflow)?;
        col_meta.push(ColMeta {
            id,
            initially_free_lower: steering.lower,
            initially_free_upper: steering.upper,
        });
    }

    let mut row_meta = Vec::with_capacity(pending_rows.len());
    for pending in pending_rows {
        let pairs: Vec<(simplex_column::Id, i64)> = pending
            .terms
            .iter()
            .map(|&(slot, coeff)| {
                col_meta
                    .get(slot as usize)
                    .map(|meta| (meta.id, coeff))
                    .ok_or(Error::UnknownVar(Var::from_slot(slot)))
            })
            .collect::<Result<_, _>>()?;
        let simplex_terms = simplex_term::Terms::from_values(pairs).map_err(|_| Error::Overflow)?;
        let id = sb
            .row(simplex_terms, pending.range)
            .map_err(map_simplex_row_err)?;
        row_meta.push(RowMeta {
            id,
            terms: pending.terms.clone(),
            range: pending.range,
        });
    }

    let mut obj_pairs = Vec::new();
    for (slot, &min_coeff) in costs_min.iter().enumerate() {
        if min_coeff == 0 {
            continue;
        }
        let col_id = col_meta
            .get(slot)
            .map(|meta| meta.id)
            .ok_or(Error::Overflow)?;
        obj_pairs.push((col_id, min_coeff));
    }
    let obj_terms = simplex_term::Terms::from_values(obj_pairs).map_err(|_| Error::Overflow)?;
    let (sb, _) = sb.lp_objective(obj_terms).map_err(|_| Error::Overflow)?;
    let simplex_engine = engine::Engine::new(Arc::new(sb.build()), equilibrated_simplex_settings());

    Ok((simplex_engine, col_meta, row_meta))
}

#[derive(Clone)]
pub(crate) struct RowMeta {
    pub(crate) id: simplex_row::Id,
    pub(crate) terms: Vec<(u32, i64)>,
    pub(crate) range: simplex_row::Range,
}

impl RowMeta {
    pub(crate) fn as_view(&self) -> RowView<'_> {
        RowView {
            id: self.id,
            terms: RowTerms::Indexed(&self.terms),
            range: self.range,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum NeedDuals {
    Yes,
    No,
}

#[derive(Clone, Copy)]
pub(crate) enum RowTerms<'a> {
    Indexed(&'a [(u32, i64)]),
    Simplex(&'a [(simplex_column::Id, simplex_coeff::Coefficient)]),
    Core(&'a [(core_column::Id, i64)]),
}

impl<'a> RowTerms<'a> {
    fn iter(self) -> RowTermsIter<'a> {
        match self {
            RowTerms::Indexed(slice) => RowTermsIter::Indexed(slice.iter()),
            RowTerms::Simplex(slice) => RowTermsIter::Simplex(slice.iter()),
            RowTerms::Core(slice) => RowTermsIter::Core(slice.iter()),
        }
    }
}

enum RowTermsIter<'a> {
    Indexed(std::slice::Iter<'a, (u32, i64)>),
    Simplex(std::slice::Iter<'a, (simplex_column::Id, simplex_coeff::Coefficient)>),
    Core(std::slice::Iter<'a, (core_column::Id, i64)>),
}

impl Iterator for RowTermsIter<'_> {
    type Item = (u32, i64);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            RowTermsIter::Indexed(it) => it.next().copied(),
            RowTermsIter::Simplex(it) => it.next().map(|&(col, coeff)| (col.get(), coeff.get())),
            RowTermsIter::Core(it) => it.next().map(|&(col, coeff)| (col.get(), coeff)),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RowView<'a> {
    pub(crate) id: simplex_row::Id,
    pub(crate) terms: RowTerms<'a>,
    pub(crate) range: simplex_row::Range,
}

#[derive(Clone, Copy)]
pub(crate) struct ActiveCol {
    pub(crate) id: simplex_column::Id,
    pub(crate) lower: i64,
    pub(crate) upper: i64,
    pub(crate) free_lower: bool,
    pub(crate) free_upper: bool,
}

pub(crate) struct VerifiedOptimal {
    pub(crate) objective: exact::Rational,
    pub(crate) bound: exact::Rational,
    pub(crate) primals: Vec<exact::Rational>,
    pub(crate) duals: Vec<exact::Rational>,
    pub(crate) reduced_costs: Vec<exact::Rational>,
}

pub(crate) enum EvaluatedView {
    Optimal(VerifiedOptimal),
    Unbounded {
        ray: Vec<(u32, i128)>,
        primals: Option<Vec<exact::Rational>>,
    },
    Infeasible(FarkasProof),
    Unsolved,
}

pub(crate) fn evaluate_optimal_exact(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
    offset_min: i128,
    sense: model::Sense,
    need_duals: NeedDuals,
) -> EvaluatedView {
    // 1. If any variable has a free side, check for a verified exact recession ray first.
    if cols.iter().any(|c| c.free_lower || c.free_upper) {
        for (cand_col, _) in view.ray_candidates() {
            if let Some(edge) = view.ray(cand_col) {
                let entries: Vec<(u32, i128)> = edge
                    .entries()
                    .iter()
                    .map(|&(id, val)| (id.get(), val))
                    .collect();
                if verify_recession_ray(&entries, cols, rows, costs_min) {
                    if let Some(primals) =
                        reconstruct_primals(view, cols, rows, SteeringMode::AllowSteered)
                    {
                        let values = primals.into_iter().map(exact::Rational::from_big).collect();
                        return EvaluatedView::Unbounded {
                            ray: entries,
                            primals: Some(values),
                        };
                    }
                    // Current basis sat on a steering side; check real feasibility with zero cost.
                    return match check_zero_objective_feasibility(cols, rows) {
                        FeasibilityCheck::Feasible(primals) => EvaluatedView::Unbounded {
                            ray: entries,
                            primals: Some(
                                primals.into_iter().map(exact::Rational::from_big).collect(),
                            ),
                        },
                        FeasibilityCheck::Infeasible(farkas) => EvaluatedView::Infeasible(farkas),
                        FeasibilityCheck::Unknown => EvaluatedView::Unbounded {
                            ray: entries,
                            primals: None,
                        },
                    };
                }
            }
        }
    }

    // 2. Reconstruct and verify the exact optimal primal/dual basis solution.
    // Fast modular/Dixon + checked i128 verification first, falling back to sparse rational
    // Gaussian elimination only if modular factorization or lifting declines.
    match reconstruct_basis_fast(view, cols, rows, costs_min, offset_min, sense, need_duals) {
        BasisSolve::Exact(opt) => EvaluatedView::Optimal(*opt),
        BasisSolve::InvalidBasis => EvaluatedView::Unsolved,
        BasisSolve::NeedsFallback => {
            evaluate_optimal_rational_fallback(view, cols, rows, costs_min, offset_min, sense)
        }
    }
}

fn evaluate_optimal_rational_fallback(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
    offset_min: i128,
    sense: model::Sense,
) -> EvaluatedView {
    let Some((duals_min, rc_min)) =
        reconstruct_duals_and_reduced_costs(view, cols, rows, costs_min)
    else {
        return EvaluatedView::Unsolved;
    };
    let Some(primals) = reconstruct_primals(view, cols, rows, SteeringMode::ExactOnly)
        .or_else(|| reconstruct_primals(view, cols, rows, SteeringMode::AllowSteered))
    else {
        return EvaluatedView::Unsolved;
    };

    let obj_min = costs_min.iter().zip(&primals).fold(
        BigRational::from_integer(BigInt::from(offset_min)),
        |acc, (&c, x)| {
            if c == 0 {
                acc
            } else {
                acc + x * BigRational::from_integer(BigInt::from(c))
            }
        },
    );

    let orient = |r: BigRational| match sense {
        model::Sense::Minimize => exact::Rational::from_big(r),
        model::Sense::Maximize => exact::Rational::from_big(-r),
    };

    let oriented_obj = orient(obj_min);
    let oriented_bound = oriented_obj.clone();
    let primal_vals = primals.into_iter().map(exact::Rational::from_big).collect();
    let dual_vals = duals_min.into_iter().map(orient).collect();
    let rc_vals = rc_min.into_iter().map(orient).collect();

    EvaluatedView::Optimal(VerifiedOptimal {
        objective: oriented_obj,
        bound: oriented_bound,
        primals: primal_vals,
        duals: dual_vals,
        reduced_costs: rc_vals,
    })
}

fn evaluate_optimal_view(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowMeta],
    costs_min: &[i64],
    offset_min: i128,
    sense: model::Sense,
    pivots: u64,
) -> Outcome {
    let row_views: Vec<RowView<'_>> = rows.iter().map(RowMeta::as_view).collect();
    match evaluate_optimal_exact(
        view,
        cols,
        &row_views,
        costs_min,
        offset_min,
        sense,
        NeedDuals::Yes,
    ) {
        EvaluatedView::Optimal(opt) => Outcome {
            status: Status::Optimal,
            objective: Some(opt.objective),
            bound: Some(opt.bound),
            primals: Some(opt.primals),
            duals: Some(opt.duals),
            reduced_costs: Some(opt.reduced_costs),
            farkas: None,
            ray: None,
            pivots,
        },
        EvaluatedView::Unbounded { ray, primals } => {
            let status = match primals.is_some() {
                true => Status::Unbounded,
                false => Status::InfeasibleOrUnbounded,
            };
            let lp_ray = Ray {
                entries: ray
                    .into_iter()
                    .map(|(slot, v)| (Var::from_slot(slot), v))
                    .collect(),
            };
            Outcome {
                status,
                objective: None,
                bound: None,
                primals,
                duals: None,
                reduced_costs: None,
                farkas: None,
                ray: Some(lp_ray),
                pivots,
            }
        }
        EvaluatedView::Infeasible(farkas) => Outcome {
            status: Status::Infeasible,
            objective: None,
            bound: None,
            primals: None,
            duals: None,
            reduced_costs: None,
            farkas: Some(farkas),
            ray: None,
            pivots,
        },
        EvaluatedView::Unsolved => Outcome {
            status: Status::Unsolved,
            objective: None,
            bound: None,
            primals: None,
            duals: None,
            reduced_costs: None,
            farkas: None,
            ray: None,
            pivots,
        },
    }
}

fn verify_recession_ray(
    entries: &[(u32, i128)],
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
) -> bool {
    if entries.is_empty() {
        return false;
    }
    let mut ray_map: BTreeMap<u32, BigInt> = BTreeMap::new();
    let mut obj_slope = BigInt::zero();
    for &(slot, val) in entries {
        let Some(col) = cols.get(slot as usize) else {
            return false;
        };
        if val > 0 && !col.free_upper {
            return false;
        }
        if val < 0 && !col.free_lower {
            return false;
        }
        let cost = costs_min.get(slot as usize).copied().unwrap_or(0);
        obj_slope += BigInt::from(cost) * BigInt::from(val);
        ray_map.insert(slot, BigInt::from(val));
    }
    if !obj_slope.is_negative() {
        return false;
    }

    for row in rows {
        let mut act = BigInt::zero();
        for (slot, coeff) in row.terms.iter() {
            if let Some(d) = ray_map.get(&slot) {
                act += d * BigInt::from(coeff);
            }
        }
        let ok = match row.range {
            simplex_row::Range::Equal(_) => act.is_zero(),
            simplex_row::Range::AtLeast(_) => !act.is_negative(),
            simplex_row::Range::AtMost(_) => !act.is_positive(),
            simplex_row::Range::Between(_) => act.is_zero(),
        };
        if !ok {
            return false;
        }
    }

    true
}

#[derive(Clone, Copy)]
enum SteeringMode {
    ExactOnly,
    AllowSteered,
}

#[derive(Clone, Copy)]
enum BasicRowTerms {
    Collect,
    Skip,
}

fn reconstruct_primals(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    steering: SteeringMode,
) -> Option<Vec<BigRational>> {
    let allow_steering_nonbasic = matches!(steering, SteeringMode::AllowSteered);
    let rat_i64 = |v: i64| BigRational::from_integer(BigInt::from(v));
    let mut fixed: Vec<Option<i64>> = Vec::with_capacity(cols.len());
    let mut col_dense: Vec<Option<u32>> = vec![None; cols.len()];
    let mut unknowns = 0_usize;
    for (idx, col) in cols.iter().enumerate() {
        let status = view.status(col.id)?;
        let assigned = match status {
            basis::Status::Basic => None,
            basis::Status::Lower => {
                if col.free_lower && !allow_steering_nonbasic {
                    if col.free_upper {
                        Some(0)
                    } else {
                        return None;
                    }
                } else {
                    Some(col.lower)
                }
            }
            basis::Status::Upper => {
                if col.free_upper && !allow_steering_nonbasic {
                    if col.free_lower {
                        Some(0)
                    } else {
                        return None;
                    }
                } else {
                    Some(col.upper)
                }
            }
        };
        if assigned.is_none() {
            let dense_u32 = u32::try_from(unknowns).ok()?;
            if let Some(slot) = col_dense.get_mut(idx) {
                *slot = Some(dense_u32);
            }
            unknowns += 1;
        }
        fixed.push(assigned);
    }

    let mut int_rows: Vec<Vec<(u32, i64)>> = Vec::new();
    let mut rhs_big: Vec<BigInt> = Vec::new();
    for row in rows {
        let status = view.row_status(row.id)?;
        if status == basis::Status::Basic {
            continue;
        }
        let side = nonbasic_row_side(row.range, status)?;
        let mut rhs = BigInt::from(side);
        let mut terms: Vec<(u32, i64)> = Vec::new();
        for (slot, coeff) in row.terms.iter() {
            let slot_idx = slot as usize;
            match fixed.get(slot_idx).copied().flatten() {
                Some(val) => rhs -= BigInt::from(coeff) * BigInt::from(val),
                None => {
                    let dense = col_dense.get(slot_idx).copied().flatten()?;
                    terms.push((dense, coeff));
                }
            }
        }
        int_rows.push(terms);
        rhs_big.push(rhs);
    }

    let solved_unknowns: Vec<BigRational> = if unknowns == 0 && int_rows.is_empty() {
        Vec::new()
    } else if unknowns == int_rows.len()
        && unknowns > 0
        && let Some((mut nums, mut den)) = dixon::solve_i64_scaled(unknowns, &int_rows, &rhs_big)
    {
        normalize_positive_den(&mut nums, &mut den);
        nums.into_iter()
            .map(|num| BigRational::new(num, den.clone()))
            .collect()
    } else {
        let equations: Vec<completion::Equation<u32>> = int_rows
            .into_iter()
            .zip(rhs_big)
            .map(|(row, rhs)| {
                let mut terms = BTreeMap::new();
                for (dense, coeff) in row {
                    terms.insert(dense, rat_i64(coeff));
                }
                completion::Equation {
                    terms,
                    rhs: BigRational::from_integer(rhs),
                }
            })
            .collect();
        let solved = completion::solve_rational_system(equations, u64::MAX)?;
        let mut out = Vec::with_capacity(unknowns);
        for d in 0..unknowns {
            let d_u32 = u32::try_from(d).ok()?;
            out.push(solved.get(&d_u32)?.clone());
        }
        out
    };

    let mut primals = Vec::with_capacity(cols.len());
    for (maybe_val, dense) in fixed.into_iter().zip(col_dense) {
        let val = match maybe_val {
            Some(v) => rat_i64(v),
            None => {
                let d = dense? as usize;
                solved_unknowns.get(d)?.clone()
            }
        };
        primals.push(val);
    }

    // Verify exact primal feasibility against all real finite column bounds and row ranges.
    for (col, val) in cols.iter().zip(&primals) {
        if !col.free_lower && *val < rat_i64(col.lower) {
            return None;
        }
        if !col.free_upper && *val > rat_i64(col.upper) {
            return None;
        }
    }
    for row in rows {
        let mut act = BigRational::zero();
        for (slot, coeff) in row.terms.iter() {
            let v = primals.get(slot as usize)?;
            act += v * rat_i64(coeff);
        }
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act == rat_i64(v),
            simplex_row::Range::AtLeast(v) => act >= rat_i64(v),
            simplex_row::Range::AtMost(v) => act <= rat_i64(v),
            simplex_row::Range::Between(b) => {
                act >= rat_i64(b.lower()) && act <= rat_i64(b.upper())
            }
        };
        if !ok {
            return None;
        }
    }

    Some(primals)
}

fn reconstruct_duals_and_reduced_costs(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
) -> Option<(Vec<BigRational>, Vec<BigRational>)> {
    let rat_i64 = |v: i64| BigRational::from_integer(BigInt::from(v));
    let col_statuses: Vec<basis::Status> = cols
        .iter()
        .map(|col| view.status(col.id))
        .collect::<Option<_>>()?;
    let row_statuses: Vec<basis::Status> = rows
        .iter()
        .map(|row| view.row_status(row.id))
        .collect::<Option<_>>()?;

    let mut nonbasic_rows = Vec::new();
    let mut row_dense: Vec<Option<u32>> = vec![None; rows.len()];
    let mut by_col: BTreeMap<u32, Vec<(u32, i64)>> = BTreeMap::new();
    for (r_idx, (row, &r_status)) in rows.iter().zip(&row_statuses).enumerate() {
        if r_status == basis::Status::Basic {
            continue;
        }
        let r_slot = u32::try_from(r_idx).ok()?;
        let r_dense = u32::try_from(nonbasic_rows.len()).ok()?;
        if let Some(dst) = row_dense.get_mut(r_idx) {
            *dst = Some(r_dense);
        }
        nonbasic_rows.push(r_slot);
        for (c_slot, coeff) in row.terms.iter() {
            if col_statuses.get(c_slot as usize) == Some(&basis::Status::Basic) {
                by_col.entry(c_slot).or_default().push((r_dense, coeff));
            }
        }
    }

    let mut int_rows: Vec<Vec<(u32, i64)>> = Vec::new();
    let mut rhs_big: Vec<BigInt> = Vec::new();
    for (c_idx, &c_status) in col_statuses.iter().enumerate() {
        if c_status != basis::Status::Basic {
            continue;
        }
        let c_slot = u32::try_from(c_idx).ok()?;
        let terms = by_col.remove(&c_slot).unwrap_or_default();
        let cost = costs_min.get(c_idx).copied().unwrap_or(0);
        int_rows.push(terms);
        rhs_big.push(BigInt::from(cost));
    }

    let unknowns = nonbasic_rows.len();
    let solved_duals: Vec<BigRational> = if unknowns == 0 && int_rows.is_empty() {
        Vec::new()
    } else if unknowns == int_rows.len()
        && unknowns > 0
        && let Some((mut nums, mut den)) = dixon::solve_i64_scaled(unknowns, &int_rows, &rhs_big)
    {
        normalize_positive_den(&mut nums, &mut den);
        nums.into_iter()
            .map(|num| BigRational::new(num, den.clone()))
            .collect()
    } else {
        let equations: Vec<completion::Equation<u32>> = int_rows
            .into_iter()
            .zip(rhs_big)
            .map(|(row, rhs)| {
                let mut terms = BTreeMap::new();
                for (dense, coeff) in row {
                    terms.insert(dense, rat_i64(coeff));
                }
                completion::Equation {
                    terms,
                    rhs: BigRational::from_integer(rhs),
                }
            })
            .collect();
        let solved = completion::solve_rational_system(equations, u64::MAX)?;
        let mut out = Vec::with_capacity(unknowns);
        for d in 0..unknowns {
            let d_u32 = u32::try_from(d).ok()?;
            out.push(solved.get(&d_u32)?.clone());
        }
        out
    };

    let mut duals = vec![BigRational::zero(); rows.len()];
    for (d_idx, &r_slot) in nonbasic_rows.iter().enumerate() {
        let y = solved_duals.get(d_idx)?.clone();
        let row = rows.get(r_slot as usize)?;
        let status = row_statuses.get(r_slot as usize).copied()?;
        let sign_ok = match row.range {
            simplex_row::Range::Equal(_) => true,
            _ => match status {
                basis::Status::Lower => !y.is_negative(),
                basis::Status::Upper => !y.is_positive(),
                basis::Status::Basic => false,
            },
        };
        if !sign_ok {
            return None;
        }
        if let Some(dst) = duals.get_mut(r_slot as usize) {
            *dst = y;
        }
    }

    let mut reduced_costs: Vec<BigRational> = costs_min.iter().map(|&c| rat_i64(c)).collect();
    for (row, y) in rows.iter().zip(&duals) {
        if y.is_zero() {
            continue;
        }
        for (c_slot, coeff) in row.terms.iter() {
            if let Some(rc) = reduced_costs.get_mut(c_slot as usize) {
                *rc -= y * rat_i64(coeff);
            }
        }
    }

    for ((col, &status), rc) in cols.iter().zip(&col_statuses).zip(&reduced_costs) {
        if !col.free_lower && !col.free_upper && col.lower == col.upper {
            continue;
        }
        let ok = match status {
            basis::Status::Basic => rc.is_zero(),
            basis::Status::Lower if col.free_lower => rc.is_zero(),
            basis::Status::Upper if col.free_upper => rc.is_zero(),
            basis::Status::Lower => !rc.is_negative(),
            basis::Status::Upper => !rc.is_positive(),
        };
        if !ok {
            return None;
        }
    }

    Some((duals, reduced_costs))
}

enum BasisSolve {
    Exact(Box<VerifiedOptimal>),
    InvalidBasis,
    NeedsFallback,
}

struct EvalContext<'a> {
    cols: &'a [ActiveCol],
    rows: &'a [RowView<'a>],
    costs_min: &'a [i64],
    offset_min: i128,
    col_statuses: &'a [basis::Status],
    row_statuses: &'a [basis::Status],
    col_to_basic: &'a [u32],
    nonbasic_rows: &'a [u32],
    sense: model::Sense,
    need_duals: NeedDuals,
}

fn nonbasic_row_side(range: simplex_row::Range, status: basis::Status) -> Option<i64> {
    match status {
        basis::Status::Basic => None,
        basis::Status::Lower => match range {
            simplex_row::Range::Equal(v) | simplex_row::Range::AtLeast(v) => Some(v),
            simplex_row::Range::Between(b) => Some(b.lower()),
            simplex_row::Range::AtMost(_) => None,
        },
        basis::Status::Upper => match range {
            simplex_row::Range::Equal(v) | simplex_row::Range::AtMost(v) => Some(v),
            simplex_row::Range::Between(b) => Some(b.upper()),
            simplex_row::Range::AtLeast(_) => None,
        },
    }
}

fn assign_nonbasic_i64(
    col: &ActiveCol,
    status: basis::Status,
    steering: SteeringMode,
) -> Option<i64> {
    let allow_steering = matches!(steering, SteeringMode::AllowSteered);
    match status {
        basis::Status::Basic => Some(0),
        basis::Status::Lower => {
            if col.free_lower && !allow_steering {
                col.free_upper.then_some(0)
            } else {
                Some(col.lower)
            }
        }
        basis::Status::Upper => {
            if col.free_upper && !allow_steering {
                col.free_lower.then_some(0)
            } else {
                Some(col.upper)
            }
        }
    }
}

fn rational_from_i128_pair(num: i128, den: i128) -> exact::Rational {
    match exact::Rational::new(num, den) {
        Ok(r) => r,
        Err(_) => exact::Rational::from_big(BigRational::new(BigInt::from(num), BigInt::from(den))),
    }
}

fn orient_i128_ratio(num: i128, den: i128, sense: model::Sense) -> exact::Rational {
    let oriented = match sense {
        model::Sense::Minimize => Some(num),
        model::Sense::Maximize => num.checked_neg(),
    };
    match oriented {
        Some(n) => rational_from_i128_pair(n, den),
        None => exact::Rational::from_big(BigRational::new(-BigInt::from(num), BigInt::from(den))),
    }
}

fn rational_from_big_pair(num: &BigInt, den: &BigInt) -> exact::Rational {
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return rational_from_i128_pair(n, d);
    }
    exact::Rational::from_big(BigRational::new(num.clone(), den.clone()))
}

fn orient_big_ratio(num: &BigInt, den: &BigInt, sense: model::Sense) -> exact::Rational {
    if let (Some(n), Some(d)) = (num.to_i128(), den.to_i128())
        && d != 0
    {
        return orient_i128_ratio(n, d, sense);
    }
    match sense {
        model::Sense::Minimize => {
            exact::Rational::from_big(BigRational::new(num.clone(), den.clone()))
        }
        model::Sense::Maximize => exact::Rational::from_big(BigRational::new(-num, den.clone())),
    }
}

fn normalize_positive_den(nums: &mut [BigInt], den: &mut BigInt) {
    if den.is_negative() {
        *den = -&*den;
        for num in nums {
            *num = -&*num;
        }
    }
}

fn build_nonbasic_rhs(
    rows: &[RowView<'_>],
    nonbasic_rows: &[u32],
    row_statuses: &[basis::Status],
    col_to_basic: &[u32],
    nonbasic_vals: &[i64],
    basic_terms: BasicRowTerms,
) -> Option<(Vec<BigInt>, Vec<Vec<(u32, i64)>>)> {
    let collect_basic_rows = matches!(basic_terms, BasicRowTerms::Collect);
    let mut primal_rhs = Vec::with_capacity(nonbasic_rows.len());
    let mut primal_rows = if collect_basic_rows {
        Vec::with_capacity(nonbasic_rows.len())
    } else {
        Vec::new()
    };
    for &r_slot in nonbasic_rows {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = rows.get(r_idx)?;
        let status = *row_statuses.get(r_idx)?;
        let side = nonbasic_row_side(row.range, status)?;
        let mut rhs_small = Some(i128::from(side));
        let mut rhs_big: Option<BigInt> = None;
        let mut b_terms = Vec::new();

        for (c_slot, coeff) in row.terms.iter() {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = col_to_basic.get(c_idx)?;
            if b_slot != u32::MAX {
                if collect_basic_rows {
                    b_terms.push((b_slot, coeff));
                }
                continue;
            }
            let &nb_val = nonbasic_vals.get(c_idx)?;
            if nb_val == 0 {
                continue;
            }
            if let Some(acc) = rhs_small {
                if let Some(prod) = i128::from(coeff).checked_mul(i128::from(nb_val))
                    && let Some(next) = acc.checked_sub(prod)
                {
                    rhs_small = Some(next);
                    continue;
                }
                rhs_big = Some(BigInt::from(acc) - BigInt::from(coeff) * BigInt::from(nb_val));
                rhs_small = None;
            } else if let Some(ref mut big) = rhs_big {
                *big -= BigInt::from(coeff) * BigInt::from(nb_val);
            }
        }
        if collect_basic_rows {
            primal_rows.push(b_terms);
        }
        primal_rhs.push(match (rhs_small, rhs_big) {
            (Some(s), _) => BigInt::from(s),
            (None, Some(b)) => b,
            (None, None) => return None,
        });
    }
    Some((primal_rhs, primal_rows))
}

fn verify_duals_fast(
    ctx: &EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<Option<(Vec<exact::Rational>, Vec<exact::Rational>)>> {
    if !y_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = y_den.to_i128()
        && let Some(y_i128) = y_n_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_duals_i128(ctx, &y_i128, den_i128)
    {
        return Some(res);
    }

    verify_duals_big(ctx, y_n_nums, y_den).map(Some)
}

fn verify_duals_i128(
    ctx: &EvalContext<'_>,
    y_n_nums: &[i128],
    y_den: i128,
) -> Option<Option<(Vec<exact::Rational>, Vec<exact::Rational>)>> {
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        let sign_ok = match row.range {
            simplex_row::Range::Equal(_) => true,
            _ => match status {
                basis::Status::Lower => y >= 0,
                basis::Status::Upper => y <= 0,
                basis::Status::Basic => false,
            },
        };
        if !sign_ok {
            return Some(None);
        }
    }

    let mut rc_nums = Vec::with_capacity(ctx.cols.len());
    for &c in ctx.costs_min {
        rc_nums.push(i128::from(c).checked_mul(y_den)?);
    }
    for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y == 0 {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for (c_slot, coeff) in row.terms.iter() {
            let c_idx = usize::try_from(c_slot).ok()?;
            let prod = i128::from(coeff).checked_mul(y)?;
            let slot = rc_nums.get_mut(c_idx)?;
            *slot = slot.checked_sub(prod)?;
        }
    }

    for ((col, &status), &rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !col.free_lower && !col.free_upper && col.lower == col.upper {
            continue;
        }
        let ok = match status {
            basis::Status::Basic => rc == 0,
            basis::Status::Lower if col.free_lower => rc == 0,
            basis::Status::Upper if col.free_upper => rc == 0,
            basis::Status::Lower => rc >= 0,
            basis::Status::Upper => rc <= 0,
        };
        if !ok {
            return Some(None);
        }
    }

    match ctx.need_duals {
        NeedDuals::No => Some(Some((Vec::new(), Vec::new()))),
        NeedDuals::Yes => {
            let mut duals = vec![exact::Rational::from(0); ctx.rows.len()];
            for (&r_slot, &y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = orient_i128_ratio(y, y_den, ctx.sense);
                }
            }
            let reduced_costs = rc_nums
                .into_iter()
                .map(|rc| orient_i128_ratio(rc, y_den, ctx.sense))
                .collect();
            Some(Some((duals, reduced_costs)))
        }
    }
}

fn verify_duals_big(
    ctx: &EvalContext<'_>,
    y_n_nums: &[BigInt],
    y_den: &BigInt,
) -> Option<(Vec<exact::Rational>, Vec<exact::Rational>)> {
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        let status = *ctx.row_statuses.get(r_idx)?;
        let sign_ok = match row.range {
            simplex_row::Range::Equal(_) => true,
            _ => match status {
                basis::Status::Lower => !y.is_negative(),
                basis::Status::Upper => !y.is_positive(),
                basis::Status::Basic => false,
            },
        };
        if !sign_ok {
            return None;
        }
    }

    let mut rc_nums: Vec<BigInt> = ctx
        .costs_min
        .iter()
        .map(|&c| BigInt::from(c) * y_den)
        .collect();
    for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
        if y.is_zero() {
            continue;
        }
        let r_idx = usize::try_from(r_slot).ok()?;
        let row = ctx.rows.get(r_idx)?;
        for (c_slot, coeff) in row.terms.iter() {
            let c_idx = usize::try_from(c_slot).ok()?;
            if let Some(rc) = rc_nums.get_mut(c_idx) {
                *rc -= y * coeff;
            }
        }
    }

    for ((col, &status), rc) in ctx.cols.iter().zip(ctx.col_statuses).zip(&rc_nums) {
        if !col.free_lower && !col.free_upper && col.lower == col.upper {
            continue;
        }
        let ok = match status {
            basis::Status::Basic => rc.is_zero(),
            basis::Status::Lower if col.free_lower => rc.is_zero(),
            basis::Status::Upper if col.free_upper => rc.is_zero(),
            basis::Status::Lower => !rc.is_negative(),
            basis::Status::Upper => !rc.is_positive(),
        };
        if !ok {
            return None;
        }
    }

    match ctx.need_duals {
        NeedDuals::No => Some((Vec::new(), Vec::new())),
        NeedDuals::Yes => {
            let mut duals = vec![exact::Rational::from(0); ctx.rows.len()];
            for (&r_slot, y) in ctx.nonbasic_rows.iter().zip(y_n_nums) {
                let r_idx = usize::try_from(r_slot).ok()?;
                if let Some(dst) = duals.get_mut(r_idx) {
                    *dst = orient_big_ratio(y, y_den, ctx.sense);
                }
            }
            let reduced_costs = rc_nums
                .iter()
                .map(|rc| orient_big_ratio(rc, y_den, ctx.sense))
                .collect();
            Some((duals, reduced_costs))
        }
    }
}

fn verify_primals_fast(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<(exact::Rational, Vec<exact::Rational>)> {
    if !x_den.is_positive() {
        return None;
    }
    if let Some(den_i128) = x_den.to_i128()
        && let Some(x_i128) = x_b_nums
            .iter()
            .map(BigInt::to_i128)
            .collect::<Option<Vec<_>>>()
        && let Some(res) = verify_primals_i128(ctx, nonbasic_vals, &x_i128, den_i128)
    {
        return res;
    }

    verify_primals_big(ctx, nonbasic_vals, x_b_nums, x_den)
}

fn verify_primals_i128(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[i128],
    x_den: i128,
) -> Option<Option<(exact::Rational, Vec<exact::Rational>)>> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower && nb_val < col.lower) || (!col.free_upper && nb_val > col.upper) {
                return Some(None);
            }
            continue;
        }
        let b_idx = usize::try_from(b_slot).ok()?;
        let x_num = *x_b_nums.get(b_idx)?;
        if !col.free_lower {
            let lo = i128::from(col.lower).checked_mul(x_den)?;
            if x_num < lo {
                return Some(None);
            }
        }
        if !col.free_upper {
            let hi = i128::from(col.upper).checked_mul(x_den)?;
            if x_num > hi {
                return Some(None);
            }
        }
    }

    for row in ctx.rows {
        let mut basic_acc = 0_i128;
        let mut nonbasic_acc = 0_i128;
        for (c_slot, coeff) in row.terms.iter() {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val != 0 {
                    let prod = i128::from(coeff).checked_mul(i128::from(nb_val))?;
                    nonbasic_acc = nonbasic_acc.checked_add(prod)?;
                }
            } else {
                let b_idx = usize::try_from(b_slot).ok()?;
                let x_num = *x_b_nums.get(b_idx)?;
                if x_num != 0 {
                    let prod = i128::from(coeff).checked_mul(x_num)?;
                    basic_acc = basic_acc.checked_add(prod)?;
                }
            }
        }
        let nb_scaled = nonbasic_acc.checked_mul(x_den)?;
        let act_scaled = basic_acc.checked_add(nb_scaled)?;
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act_scaled == i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::AtLeast(v) => act_scaled >= i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::AtMost(v) => act_scaled <= i128::from(v).checked_mul(x_den)?,
            simplex_row::Range::Between(b) => {
                act_scaled >= i128::from(b.lower()).checked_mul(x_den)?
                    && act_scaled <= i128::from(b.upper()).checked_mul(x_den)?
            }
        };
        if !ok {
            return Some(None);
        }
    }

    let mut obj_basic = 0_i128;
    let mut obj_nonbasic = 0_i128;
    for ((&c, &b_slot), &nb_val) in ctx
        .costs_min
        .iter()
        .zip(ctx.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                let prod = i128::from(c).checked_mul(i128::from(nb_val))?;
                obj_nonbasic = obj_nonbasic.checked_add(prod)?;
            }
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let x_num = *x_b_nums.get(b_idx)?;
            if x_num != 0 {
                let prod = i128::from(c).checked_mul(x_num)?;
                obj_basic = obj_basic.checked_add(prod)?;
            }
        }
    }
    let obj_const = ctx.offset_min.checked_add(obj_nonbasic)?;
    let obj_scaled = obj_const.checked_mul(x_den)?;
    let obj_num = obj_scaled.checked_add(obj_basic)?;
    let objective = orient_i128_ratio(obj_num, x_den, ctx.sense);

    let mut primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            primals.push(exact::Rational::from(i128::from(nb_val)));
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let x_num = *x_b_nums.get(b_idx)?;
            primals.push(rational_from_i128_pair(x_num, x_den));
        }
    }

    Some(Some((objective, primals)))
}

fn verify_primals_big(
    ctx: &EvalContext<'_>,
    nonbasic_vals: &[i64],
    x_b_nums: &[BigInt],
    x_den: &BigInt,
) -> Option<(exact::Rational, Vec<exact::Rational>)> {
    for ((col, &b_slot), &nb_val) in ctx.cols.iter().zip(ctx.col_to_basic).zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            if (!col.free_lower && nb_val < col.lower) || (!col.free_upper && nb_val > col.upper) {
                return None;
            }
            continue;
        }
        let b_idx = usize::try_from(b_slot).ok()?;
        let x_num = x_b_nums.get(b_idx)?;
        if !col.free_lower && *x_num < x_den * col.lower {
            return None;
        }
        if !col.free_upper && *x_num > x_den * col.upper {
            return None;
        }
    }

    for row in ctx.rows {
        let mut basic_acc = BigInt::zero();
        let mut nonbasic_acc = 0_i128;
        let mut nonbasic_big: Option<BigInt> = None;
        for (c_slot, coeff) in row.terms.iter() {
            let c_idx = usize::try_from(c_slot).ok()?;
            let &b_slot = ctx.col_to_basic.get(c_idx)?;
            if b_slot == u32::MAX {
                let &nb_val = nonbasic_vals.get(c_idx)?;
                if nb_val == 0 {
                    continue;
                }
                if let Some(ref mut big) = nonbasic_big {
                    *big += BigInt::from(coeff) * BigInt::from(nb_val);
                } else if let Some(prod) = i128::from(coeff).checked_mul(i128::from(nb_val))
                    && let Some(next) = nonbasic_acc.checked_add(prod)
                {
                    nonbasic_acc = next;
                } else {
                    nonbasic_big = Some(
                        BigInt::from(nonbasic_acc) + BigInt::from(coeff) * BigInt::from(nb_val),
                    );
                }
            } else {
                let b_idx = usize::try_from(b_slot).ok()?;
                let x_num = x_b_nums.get(b_idx)?;
                if !x_num.is_zero() {
                    basic_acc += x_num * coeff;
                }
            }
        }
        let nb_total = nonbasic_big.unwrap_or_else(|| BigInt::from(nonbasic_acc));
        let act_scaled = basic_acc + nb_total * x_den;
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act_scaled == x_den * v,
            simplex_row::Range::AtLeast(v) => act_scaled >= x_den * v,
            simplex_row::Range::AtMost(v) => act_scaled <= x_den * v,
            simplex_row::Range::Between(b) => {
                act_scaled >= x_den * b.lower() && act_scaled <= x_den * b.upper()
            }
        };
        if !ok {
            return None;
        }
    }

    let mut obj_num = BigInt::from(ctx.offset_min) * x_den;
    for ((&c, &b_slot), &nb_val) in ctx
        .costs_min
        .iter()
        .zip(ctx.col_to_basic)
        .zip(nonbasic_vals)
    {
        if c == 0 {
            continue;
        }
        if b_slot == u32::MAX {
            if nb_val != 0 {
                obj_num += (BigInt::from(c) * BigInt::from(nb_val)) * x_den;
            }
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let x_num = x_b_nums.get(b_idx)?;
            if !x_num.is_zero() {
                obj_num += x_num * c;
            }
        }
    }
    let objective = orient_big_ratio(&obj_num, x_den, ctx.sense);

    let mut primals = Vec::with_capacity(ctx.cols.len());
    for (&b_slot, &nb_val) in ctx.col_to_basic.iter().zip(nonbasic_vals) {
        if b_slot == u32::MAX {
            primals.push(exact::Rational::from(i128::from(nb_val)));
        } else {
            let b_idx = usize::try_from(b_slot).ok()?;
            let x_num = x_b_nums.get(b_idx)?;
            primals.push(rational_from_big_pair(x_num, x_den));
        }
    }

    Some((objective, primals))
}

fn reconstruct_basis_fast(
    view: &simplex_solution::View<'_>,
    cols: &[ActiveCol],
    rows: &[RowView<'_>],
    costs_min: &[i64],
    offset_min: i128,
    sense: model::Sense,
    need_duals: NeedDuals,
) -> BasisSolve {
    let Some(col_statuses) = cols
        .iter()
        .map(|col| view.status(col.id))
        .collect::<Option<Vec<_>>>()
    else {
        return BasisSolve::InvalidBasis;
    };
    let Some(row_statuses) = rows
        .iter()
        .map(|row| view.row_status(row.id))
        .collect::<Option<Vec<_>>>()
    else {
        return BasisSolve::InvalidBasis;
    };

    let mut col_to_basic = vec![u32::MAX; cols.len()];
    let mut basic_cols = Vec::new();
    let mut singly_steered = false;
    let mut doubly_steered_nonzero = false;
    for (c_idx, (col, &status)) in cols.iter().zip(&col_statuses).enumerate() {
        match status {
            basis::Status::Basic => {
                let Ok(b_slot) = u32::try_from(basic_cols.len()) else {
                    return BasisSolve::InvalidBasis;
                };
                let Ok(c_slot) = u32::try_from(c_idx) else {
                    return BasisSolve::InvalidBasis;
                };
                if let Some(dst) = col_to_basic.get_mut(c_idx) {
                    *dst = b_slot;
                }
                basic_cols.push(c_slot);
            }
            basis::Status::Lower => {
                if col.free_lower {
                    if !col.free_upper {
                        singly_steered = true;
                    } else if col.lower != 0 {
                        doubly_steered_nonzero = true;
                    }
                }
            }
            basis::Status::Upper => {
                if col.free_upper {
                    if !col.free_lower {
                        singly_steered = true;
                    } else if col.upper != 0 {
                        doubly_steered_nonzero = true;
                    }
                }
            }
        }
    }

    let mut nonbasic_rows = Vec::new();
    for (r_idx, &status) in row_statuses.iter().enumerate() {
        if status != basis::Status::Basic {
            let Ok(r_slot) = u32::try_from(r_idx) else {
                return BasisSolve::InvalidBasis;
            };
            nonbasic_rows.push(r_slot);
        }
    }
    if basic_cols.len() != nonbasic_rows.len() {
        return BasisSolve::InvalidBasis;
    }

    let initial_steering = if singly_steered {
        SteeringMode::AllowSteered
    } else {
        SteeringMode::ExactOnly
    };
    let mut nonbasic_vals = Vec::with_capacity(cols.len());
    for (col, &status) in cols.iter().zip(&col_statuses) {
        let Some(val) = assign_nonbasic_i64(col, status, initial_steering) else {
            return BasisSolve::InvalidBasis;
        };
        nonbasic_vals.push(val);
    }

    let ctx = EvalContext {
        cols,
        rows,
        costs_min,
        offset_min,
        col_statuses: &col_statuses,
        row_statuses: &row_statuses,
        col_to_basic: &col_to_basic,
        nonbasic_rows: &nonbasic_rows,
        sense,
        need_duals,
    };

    let k = basic_cols.len();
    if k == 0 {
        let one = BigInt::one();
        let Some(dual_out) = verify_duals_fast(&ctx, &[], &one) else {
            return BasisSolve::InvalidBasis;
        };
        let Some((duals, reduced_costs)) = dual_out else {
            return BasisSolve::InvalidBasis;
        };

        let primal_out = verify_primals_fast(&ctx, &nonbasic_vals, &[], &one).or_else(|| {
            if singly_steered || !doubly_steered_nonzero {
                return None;
            }
            let mut steered_vals = Vec::with_capacity(cols.len());
            for (col, &status) in cols.iter().zip(&col_statuses) {
                steered_vals.push(assign_nonbasic_i64(
                    col,
                    status,
                    SteeringMode::AllowSteered,
                )?);
            }
            verify_primals_fast(&ctx, &steered_vals, &[], &one)
        });
        let Some((objective, primals)) = primal_out else {
            return BasisSolve::InvalidBasis;
        };
        let bound = objective.clone();
        return BasisSolve::Exact(Box::new(VerifiedOptimal {
            objective,
            bound,
            primals,
            duals,
            reduced_costs,
        }));
    }

    let Some((primal_rhs, primal_rows)) = build_nonbasic_rhs(
        rows,
        &nonbasic_rows,
        &row_statuses,
        &col_to_basic,
        &nonbasic_vals,
        BasicRowTerms::Collect,
    ) else {
        return BasisSolve::InvalidBasis;
    };

    let mut dual_rhs = Vec::with_capacity(k);
    for &c_slot in &basic_cols {
        let c_idx = usize::try_from(c_slot).unwrap_or(usize::MAX);
        let cost = costs_min.get(c_idx).copied().unwrap_or(0);
        dual_rhs.push(BigInt::from(cost));
    }

    let Some(((mut x_b_nums, mut x_den), (mut y_n_nums, mut y_den))) =
        dixon::solve_pair_i64_scaled(k, &primal_rows, &primal_rhs, &dual_rhs)
    else {
        return BasisSolve::NeedsFallback;
    };
    normalize_positive_den(&mut x_b_nums, &mut x_den);
    normalize_positive_den(&mut y_n_nums, &mut y_den);

    let Some(dual_out) = verify_duals_fast(&ctx, &y_n_nums, &y_den) else {
        return BasisSolve::InvalidBasis;
    };
    let Some((duals, reduced_costs)) = dual_out else {
        return BasisSolve::InvalidBasis;
    };

    if let Some((objective, primals)) = verify_primals_fast(&ctx, &nonbasic_vals, &x_b_nums, &x_den)
    {
        let bound = objective.clone();
        return BasisSolve::Exact(Box::new(VerifiedOptimal {
            objective,
            bound,
            primals,
            duals,
            reduced_costs,
        }));
    }

    if !singly_steered && doubly_steered_nonzero {
        let mut steered_vals = Vec::with_capacity(cols.len());
        for (col, &status) in cols.iter().zip(&col_statuses) {
            let Some(val) = assign_nonbasic_i64(col, status, SteeringMode::AllowSteered) else {
                return BasisSolve::InvalidBasis;
            };
            steered_vals.push(val);
        }
        let Some((steered_rhs, _)) = build_nonbasic_rhs(
            rows,
            &nonbasic_rows,
            &row_statuses,
            &col_to_basic,
            &steered_vals,
            BasicRowTerms::Skip,
        ) else {
            return BasisSolve::InvalidBasis;
        };
        let Some((mut x2_nums, mut x2_den)) =
            dixon::solve_i64_scaled(k, &primal_rows, &steered_rhs)
        else {
            return BasisSolve::NeedsFallback;
        };
        normalize_positive_den(&mut x2_nums, &mut x2_den);
        if let Some((objective, primals)) =
            verify_primals_fast(&ctx, &steered_vals, &x2_nums, &x2_den)
        {
            let bound = objective.clone();
            return BasisSolve::Exact(Box::new(VerifiedOptimal {
                objective,
                bound,
                primals,
                duals,
                reduced_costs,
            }));
        }
    }

    BasisSolve::InvalidBasis
}

enum FeasibilityCheck {
    Feasible(Vec<BigRational>),
    Infeasible(FarkasProof),
    Unknown,
}

fn check_zero_objective_feasibility(cols: &[ActiveCol], rows: &[RowView<'_>]) -> FeasibilityCheck {
    let mut sb = simplex_builder::Builder::new();
    let mut new_cols = Vec::with_capacity(cols.len());
    for col in cols {
        let Ok(boxed) = simplex_column::Bounds::new(col.lower, col.upper) else {
            return FeasibilityCheck::Unknown;
        };
        let steering = simplex_column::Steering {
            lower: col.free_lower,
            upper: col.free_upper,
        };
        let res = if steering.lower || steering.upper {
            sb.steered(boxed, steering)
        } else {
            sb.column(boxed)
        };
        let Ok(id) = res else {
            return FeasibilityCheck::Unknown;
        };
        new_cols.push(ActiveCol {
            id,
            lower: col.lower,
            upper: col.upper,
            free_lower: col.free_lower,
            free_upper: col.free_upper,
        });
    }
    let mut new_rows = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(pairs) = row
            .terms
            .iter()
            .map(|(slot, coeff)| new_cols.get(slot as usize).map(|c| (c.id, coeff)))
            .collect::<Option<Vec<_>>>()
        else {
            return FeasibilityCheck::Unknown;
        };
        let Ok(terms) = simplex_term::Terms::from_values(pairs) else {
            return FeasibilityCheck::Unknown;
        };
        let Ok(id) = sb.row(terms, row.range) else {
            return FeasibilityCheck::Unknown;
        };
        new_rows.push(RowView {
            id,
            terms: row.terms,
            range: row.range,
        });
    }
    let Ok((sb, _)) = sb.objective(simplex_term::Terms::default()) else {
        return FeasibilityCheck::Unknown;
    };
    let mut eng = engine::Engine::new(Arc::new(sb.build()), equilibrated_simplex_settings());
    let req = simplex_solve::Request {
        budget: simplex_solve::Budget {
            pivots: simplex_solve::Pivots::new(50_000),
        },
        cutoff: None,
        bound: simplex_solve::Bound::Asked,
    };
    match eng.solve(req) {
        Ok(outcome::Outcome::Optimal(view)) => {
            match reconstruct_primals(&view, &new_cols, &new_rows, SteeringMode::AllowSteered) {
                Some(primals) => FeasibilityCheck::Feasible(primals),
                None => FeasibilityCheck::Unknown,
            }
        }
        Ok(outcome::Outcome::Infeasible(farkas)) => {
            let multipliers = farkas
                .multipliers()
                .iter()
                .map(|&(r, m)| (Row::from_slot(r.get()), exact::Rational::from_multiplier(m)))
                .collect();
            let margin = exact::Rational::from_simplex_value(farkas.margin());
            FeasibilityCheck::Infeasible(FarkasProof {
                multipliers,
                margin,
            })
        }
        _ => FeasibilityCheck::Unknown,
    }
}

fn compute_steering_boxes(
    vars: &[model::Bounds],
    rows: &[PendingRow],
    extra_scale: i64,
) -> Result<Vec<simplex_column::Bounds>, Error> {
    let mut scale: i64 = 1_000_i64.max(extra_scale.saturating_abs());
    for b in vars {
        if let Some(lo) = b.lower() {
            scale = scale.max(lo.saturating_abs());
        }
        if let Some(hi) = b.upper() {
            scale = scale.max(hi.saturating_abs());
        }
    }
    for r in rows {
        scale = scale.max(range_magnitude(r.range));
    }
    let span = if extra_scale >= simplex_column::Bounds::LIMIT {
        simplex_column::Bounds::LIMIT
    } else {
        scale
            .saturating_mul(1_000)
            .clamp(1_000_000, simplex_column::Bounds::LIMIT / 4)
            .max(
                extra_scale
                    .saturating_abs()
                    .saturating_add(1_000)
                    .min(simplex_column::Bounds::LIMIT),
            )
    };

    vars.iter()
        .map(|b| {
            let (lo, hi) = match (b.lower(), b.upper()) {
                (Some(l), Some(u)) => (l, u),
                (Some(l), None) => (l, l.saturating_add(span).min(simplex_column::Bounds::LIMIT)),
                (None, Some(u)) => (
                    u.saturating_sub(span).max(-simplex_column::Bounds::LIMIT),
                    u,
                ),
                (None, None) => (-span, span),
            };
            simplex_column::Bounds::new(lo, hi).map_err(|_| Error::Overflow)
        })
        .collect()
}

fn sum_lp_terms(
    num_vars: usize,
    terms: impl IntoIterator<Item = (Var, i64)>,
) -> Result<Vec<(u32, i64)>, Error> {
    let mut acc: BTreeMap<u32, i128> = BTreeMap::new();
    for (var, coeff) in terms {
        if var.index() >= num_vars {
            return Err(Error::UnknownVar(var));
        }
        if coeff == 0 {
            continue;
        }
        let slot = u32::try_from(var.index()).map_err(|_| Error::Overflow)?;
        let entry = acc.entry(slot).or_insert(0);
        *entry = entry
            .checked_add(i128::from(coeff))
            .ok_or(Error::Overflow)?;
    }

    let limit = core_row::Row::COEFFICIENT_LIMIT.unsigned_abs();
    let mut out = Vec::with_capacity(acc.len());
    for (slot, total) in acc {
        if total == 0 {
            continue;
        }
        let coeff = i64::try_from(total).map_err(|_| Error::Overflow)?;
        if coeff.unsigned_abs() > limit {
            return Err(Error::CoefficientLimitExceeded { coefficient: coeff });
        }
        out.push((slot, coeff));
    }

    Ok(out)
}

fn map_simplex_row_err(err: simplex_builder::Error) -> Error {
    match err {
        simplex_builder::Error::UnreachableRange { .. } => Error::UnreachableRow,
        simplex_builder::Error::UnknownColumn { column } => {
            Error::UnknownVar(Var::from_slot(column.get()))
        }
        simplex_builder::Error::RowNotRepresentable { .. }
        | simplex_builder::Error::ObjectiveNotRepresentable { .. } => Error::Overflow,
        simplex_builder::Error::NoObjective => Error::NoObjective,
        simplex_builder::Error::TooMany { .. } => Error::TooManyItems {
            kind: "constraints",
        },
        _ => Error::Overflow,
    }
}

pub(crate) struct OriginalLp<'a> {
    pub(crate) cols: &'a [ActiveCol],
    pub(crate) rows: &'a [RowView<'a>],
    pub(crate) costs_min: &'a [i64],
    pub(crate) offset_min: i128,
    pub(crate) sense: model::Sense,
}

pub(crate) fn postsolve_and_verify_presolved(
    stack: &simplex_presolve::PostsolveStack,
    red_primals: &[exact::Rational],
    red_obj_min: &exact::Rational,
    orig: OriginalLp<'_>,
) -> Option<VerifiedOptimal> {
    let OriginalLp {
        cols: orig_cols,
        rows: orig_rows,
        costs_min: orig_costs_min,
        offset_min,
        sense,
    } = orig;
    let n_orig = usize::try_from(stack.orig_columns()).ok()?;
    if orig_cols.len() != n_orig || orig_costs_min.len() != n_orig {
        return None;
    }
    let expected_red = stack.col_map().iter().filter(|m| m.is_some()).count();
    if red_primals.len() != expected_red {
        return None;
    }

    let mut common_den = BigInt::one();
    let mut red_rats = Vec::with_capacity(red_primals.len());
    for val in red_primals {
        let r = val.to_big();
        let d = r.denom();
        if !d.is_one() && !(&common_den % d).is_zero() {
            let mut a = common_den.clone();
            let mut b = d.clone();
            while !b.is_zero() {
                let rem = &a % &b;
                a = b;
                b = rem;
            }
            common_den = (&common_den / a) * d;
        }
        red_rats.push(r);
    }

    let mut primals = vec![BigInt::zero(); n_orig];
    for (orig_slot, mapped) in stack.col_map().iter().enumerate() {
        if let Some(red_col) = mapped
            && let Ok(red_slot) = usize::try_from(red_col.get())
            && let Some(val) = red_rats.get(red_slot)
            && let Some(dst) = primals.get_mut(orig_slot)
            && !val.is_zero()
        {
            let factor = &common_den / val.denom();
            *dst = val.numer() * factor;
        }
    }

    let scaled_i64 = |v: i64, den: &BigInt| -> BigInt {
        if v == 0 {
            BigInt::zero()
        } else {
            BigInt::from(v) * den
        }
    };

    for step in stack.steps().iter().rev() {
        match step {
            simplex_presolve::Reduction::FixedVar { col, value }
            | simplex_presolve::Reduction::ParallelFixed { col, value, .. } => {
                let col_slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(col_slot)? = scaled_i64(*value, &common_den);
            }
            simplex_presolve::Reduction::SubstitutedCol {
                col,
                coeff,
                rhs,
                terms,
            } => {
                let mut acc = scaled_i64(*rhs, &common_den);
                for &(other, a) in terms {
                    let other_slot = usize::try_from(other.get()).ok()?;
                    let x_other = primals.get(other_slot)?;
                    if !x_other.is_zero() {
                        acc -= x_other * a.get();
                    }
                }
                let col_slot = usize::try_from(col.get()).ok()?;
                *primals.get_mut(col_slot)? = acc * coeff.as_i64();
            }
            simplex_presolve::Reduction::ParallelMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
            } => {
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
                let sum_val = primals.get(partner_slot)?.clone();
                let col_lo = scaled_i64(col_bounds.lower(), &common_den);
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let x_col = &sum_val - &x_partner;
                *primals.get_mut(partner_slot)? = x_partner;
                *primals.get_mut(col_slot)? = x_col;
            }
            simplex_presolve::Reduction::ParallelScaledMerged {
                col,
                partner,
                partner_bounds,
                col_bounds,
                scale,
            } => {
                let partner_slot = usize::try_from(partner.get()).ok()?;
                let col_slot = usize::try_from(col.get()).ok()?;
                let sum_val = primals.get(partner_slot)?.clone();
                let k_big = BigInt::from(scale.get());
                let col_lo = scaled_i64(col_bounds.lower(), &common_den) * &k_big;
                let part_hi = scaled_i64(partner_bounds.upper(), &common_den);
                let cand = &sum_val - &col_lo;
                let x_partner = if cand <= part_hi { cand } else { part_hi };
                let rem = &sum_val - &x_partner;
                if (&rem % &k_big).is_zero() {
                    *primals.get_mut(partner_slot)? = x_partner;
                    *primals.get_mut(col_slot)? = rem / &k_big;
                } else {
                    for p in &mut primals {
                        if !p.is_zero() {
                            *p *= &k_big;
                        }
                    }
                    common_den *= &k_big;
                    *primals.get_mut(partner_slot)? = x_partner * &k_big;
                    *primals.get_mut(col_slot)? = rem;
                }
            }
            _ => return None,
        }
    }

    for (col, val) in orig_cols.iter().zip(&primals) {
        if !col.free_lower && *val < scaled_i64(col.lower, &common_den) {
            return None;
        }
        if !col.free_upper && *val > scaled_i64(col.upper, &common_den) {
            return None;
        }
    }
    for row in orig_rows {
        let mut act = BigInt::zero();
        for (slot, coeff) in row.terms.iter() {
            let v = primals.get(slot as usize)?;
            if !v.is_zero() {
                act += v * coeff;
            }
        }
        let ok = match row.range {
            simplex_row::Range::Equal(v) => act == scaled_i64(v, &common_den),
            simplex_row::Range::AtLeast(v) => act >= scaled_i64(v, &common_den),
            simplex_row::Range::AtMost(v) => act <= scaled_i64(v, &common_den),
            simplex_row::Range::Between(b) => {
                act >= scaled_i64(b.lower(), &common_den)
                    && act <= scaled_i64(b.upper(), &common_den)
            }
        };
        if !ok {
            return None;
        }
    }

    let mut obj_num = scaled_i64(0, &common_den);
    if offset_min != 0 {
        obj_num = BigInt::from(offset_min) * &common_den;
    }
    for (&c, x) in orig_costs_min.iter().zip(&primals) {
        if c != 0 && !x.is_zero() {
            obj_num += x * c;
        }
    }
    let obj_min = BigRational::new(obj_num, common_den.clone());
    let expected_obj_min = BigRational::from_integer(
        BigInt::from(offset_min) + BigInt::from(stack.objective_offset()),
    ) + red_obj_min.to_big() * BigInt::from(stack.objective_gcd());
    if obj_min != expected_obj_min {
        return None;
    }

    let oriented = match sense {
        model::Sense::Minimize => exact::Rational::from_big(obj_min),
        model::Sense::Maximize => exact::Rational::from_big(-obj_min),
    };
    let primal_vals = primals
        .into_iter()
        .map(|num| exact::Rational::from_big(BigRational::new(num, common_den.clone())))
        .collect();
    Some(VerifiedOptimal {
        objective: oriented.clone(),
        bound: oriented,
        primals: primal_vals,
        duals: Vec::new(),
        reduced_costs: Vec::new(),
    })
}

#[cfg(test)]
mod tests {
    use std::str::FromStr as _;

    use crate::{exact, lp, model};

    #[test]
    fn incremental_lp_solves_duals_cuts_tighten_undo_farkas_and_rays() {
        // max 3x + 2y s.t. x + y <= 4, x <= 2, x, y >= 0  =>  x = 2, y = 2, obj = 10
        let mut b = lp::Builder::new();
        let x = b.add_bounded(0, 2).unwrap();
        let y = b.add_nonnegative().unwrap();
        let cap = b.add_le([(x, 1), (y, 1)], 4).unwrap();
        b.set_objective(model::Sense::Maximize, [(x, 3), (y, 2)])
            .unwrap();

        let mut solver = b.build().unwrap();
        let out = solver.solve().unwrap();
        assert_eq!(out.status(), lp::Status::Optimal);
        assert_eq!(out.objective(), Some(&exact::Rational::from(10)));
        assert_eq!(out.primal(x), Some(&exact::Rational::from(2)));
        assert_eq!(out.primal(y), Some(&exact::Rational::from(2)));
        assert_eq!(out.dual(cap), Some(&exact::Rational::from(2)));
        assert_eq!(out.reduced_cost(x), Some(&exact::Rational::from(1)));
        assert_eq!(out.reduced_cost(y), Some(&exact::Rational::from(0)));

        // Add fractional cut 0.5 x + 1.0 y <= 2.5 (i.e. x + 2y <= 5) warm-started.
        let _cut = solver
            .add_le_rational(
                [
                    (x, exact::Rational::new(1, 2).unwrap()),
                    (y, exact::Rational::from(1)),
                ],
                exact::Rational::from_str("2.5").unwrap(),
            )
            .unwrap();
        let out2 = solver.solve().unwrap();
        assert_eq!(out2.status(), lp::Status::Optimal);
        // x = 2, y = 3/2 => obj = 6 + 3 = 9
        assert_eq!(out2.objective(), Some(&exact::Rational::from(9)));
        assert_eq!(out2.primal(y), exact::Rational::new(3, 2).as_ref().ok());

        // Tighten y >= 3 under a mark => infeasible (x >= 0 => x + 2y >= 6 > 5) with Farkas proof, then undo!
        let mark = solver.mark();
        assert_eq!(solver.tighten_lower(y, 3).unwrap(), lp::Tightened::Applied);
        let inf = solver.solve().unwrap();
        assert_eq!(inf.status(), lp::Status::Infeasible);
        assert!(inf.farkas().is_some());
        assert!(inf.farkas().unwrap().margin() > &exact::Rational::from(0));

        solver.undo(mark).unwrap();
        let restored = solver.solve().unwrap();
        assert_eq!(restored.status(), lp::Status::Optimal);
        assert_eq!(restored.objective(), Some(&exact::Rational::from(9)));
    }

    #[test]
    fn steered_free_column_with_wide_other_coefficient_solves_to_true_optimum() {
        use crate::{options, solve};

        // Trigger the clipped-steering-row scenario via both `lp::Builder` and `Model::solve`:
        // a free column `x` alongside a `1 << 39` coefficient elsewhere (producing a narrow
        // steering box) and a ranged constraint whose lower bound lies below the steering box.
        let m = 1_i64 << 19;
        let big_coeff = 1_i64 << 39;
        let expected = exact::Rational::from(-199 * i128::from(m) - 10_880);

        let mut b = lp::Builder::new();
        let x = b.add_free().unwrap();
        let y = b.add_bounded(m, m + 10).unwrap();
        let z = b.add_bounded(0, 1000).unwrap();
        let big = b.add_bounded(0, 0).unwrap();
        b.add_ge([(big, big_coeff), (x, 0)], 0).unwrap();
        b.add_range([(x, 1), (y, 1)], -m - 100, m).unwrap();
        b.add_ge([(x, 1), (z, 1)], -2 * m).unwrap();
        b.set_objective(model::Sense::Minimize, [(x, 100), (y, 1), (z, 1)])
            .unwrap();
        let mut solver = b.build().unwrap();
        let out = solver.solve().unwrap();
        assert_eq!(out.status(), lp::Status::Optimal);
        assert_eq!(out.objective(), Some(&expected));

        // Now via `Model::solve` (`direct_lp` presolve path, >= 16 rows).
        let mut mb = model::Builder::new();
        let mx = mb
            .add_var(model::Bounds::free(), model::VarKind::Continuous)
            .unwrap();
        let my = mb.add_continuous(m, m + 10).unwrap();
        let mz = mb.add_continuous(0, 1000).unwrap();
        let mbig = mb.add_continuous(0, 0).unwrap();
        mb.add_ge([(mbig, big_coeff)], 0).unwrap();
        mb.add_range([(mx, 1), (my, 1)], -m - 100, m).unwrap();
        mb.add_ge([(mx, 1), (mz, 1)], -2 * m).unwrap();
        for _ in 0..14 {
            let aux = mb.add_continuous(0, 1).unwrap();
            mb.add_le([(aux, 1)], 1).unwrap();
        }
        mb.set_objective(model::Sense::Minimize, [(mx, 100), (my, 1), (mz, 1)])
            .unwrap();
        let outcome = mb
            .build()
            .unwrap()
            .solve(&options::Options::default())
            .unwrap();
        assert_eq!(outcome.status(), solve::Status::Optimal);
        assert_eq!(outcome.objective(), Some(&expected));
    }
}
