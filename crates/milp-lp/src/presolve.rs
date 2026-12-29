//! Rank-4 exact-recoverable LP presolve pipeline and postsolve interfaces.
//!
//! This module depends strictly on [`crate::error`], [`crate::policy`], [`crate::lp`],
//! [`crate::basis`], and [`crate::cert`] (value types for exact recovery); exact certificate
//! verification remains in rank-3 certification and is invoked by session logic. Every reduction emits a reversible [`ops::RecoveryOp`] so primal
//! values, dual multipliers, Farkas rays, and unbounded/dual-Farkas recession rays postsolve
//! exactly back to the original model.

mod activity;
mod basis_map;
mod dualize;
mod ops;
mod passes {
    pub(super) mod dominance;
    pub(super) mod doubleton;
    pub(super) mod forcing_row;
    pub(super) mod implied_free;
    pub(super) mod parallel_cols;
    pub(super) mod parallel_rows;
    pub(super) mod singletons;
}
mod postsolve;
mod state;
#[cfg(test)]
mod tests;

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops, RunControl, StopKind};
use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{Coeff, NonZeroCoeff, Sign};
use milp_core::index::{IndexVec, TableKind};
use milp_core::sparse::Scattered;
use milp_core::util::usize_to_u64;

pub(crate) use self::dualize::DualizedModel;
pub(crate) use self::postsolve::{DualizedPostsolve, Postsolve};
use self::state::PresolveState;
use crate::cert::CertValue;
use crate::error::Error;
use crate::lp::Model;
use crate::policy::Policy;

/// High safety cap on fixed-point presolve rounds; normal termination is governed by
/// fixed-point convergence and the `DetClock` soft work budget.
const MAX_PRESOLVE_ROUNDS: usize = 1024;

/// Problem orientation presented to presolve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Orientation {
    /// Original primal LP orientation.
    #[default]
    Primal,
    /// Exact dual LP formulation when supported.
    ///
    /// Falls back to [`Self::Primal`] when dualization is unsupported (ranged rows or nonzero
    /// finite variable bounds) or when dual presolve reports dual infeasibility. Reduced dual
    /// models are returned via [`PresolveResult::Reduced`] with the [`DualizedModel`] transform
    /// folded inside [`Postsolve::Dualized`].
    Dualized,
}

/// Closed identifier enum for every deterministic LP presolve pass (no dynamic dispatch).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum PresolvePassId {
    SingletonRow,
    ForcingRow,
    SingletonCol,
    DualFix,
    Doubleton,
    ImpliedFree,
    ParallelRows,
    ParallelCols,
    Dominance,
}

impl PresolvePassId {
    /// Fixed execution order executed on every presolve fixed-point round.
    pub(super) const ALL: [Self; 9] = [
        Self::SingletonRow,
        Self::ForcingRow,
        Self::SingletonCol,
        Self::DualFix,
        Self::Doubleton,
        Self::ImpliedFree,
        Self::ParallelRows,
        Self::ParallelCols,
        Self::Dominance,
    ];

    /// Runs this pass over `state`, reusing scratch buffers from `ws`.
    pub(super) fn run(
        self,
        state: &mut PresolveState,
        ws: &mut PresolveWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error> {
        match self {
            Self::SingletonRow => state.run_singleton_row_pass(control),
            Self::ForcingRow => state.run_forcing_row_pass(ws, control),
            Self::SingletonCol => state.run_singleton_col_pass(control),
            Self::DualFix => state.run_dual_fix_pass(control),
            Self::Doubleton => state.run_doubleton_pass(ws, control),
            Self::ImpliedFree => state.run_implied_free_pass(control),
            Self::ParallelRows => state.run_parallel_rows_pass(ws, control),
            Self::ParallelCols => state.run_parallel_cols_pass(ws, control),
            Self::Dominance => state.run_dominance_pass(ws, control),
        }
    }
}

/// Reusable scratch buffers shared across all presolve passes in a single run.
#[derive(Clone, Debug)]
pub(super) struct PresolveWorkspace {
    pub(super) shifts: Scattered<LpRow, i128>,
    pub(super) row_buf: Vec<(LpCol, Coeff)>,
    pub(super) col_buf: Vec<(LpRow, Coeff)>,
    pub(super) dirty_rows: Vec<LpRow>,
}

impl PresolveWorkspace {
    pub(super) fn new(row_cap: u32) -> Self {
        Self {
            shifts: Scattered::new(row_cap),
            row_buf: Vec::new(),
            col_buf: Vec::new(),
            dirty_rows: Vec::new(),
        }
    }
}

/// Per-pass reduction tallies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PassStats {
    /// Constraint rows removed or inactivated.
    pub rows_removed: usize,
    /// Structural variables fixed or eliminated.
    pub cols_removed: usize,
    /// Variable bounds strictly tightened.
    pub bounds_tightened: usize,
    /// Coefficients or matrix entries modified.
    pub coeffs_changed: usize,
}

impl PassStats {
    /// Returns `true` when this pass changed the problem state.
    #[must_use]
    pub(crate) const fn changed(self) -> bool {
        self.rows_removed > 0
            || self.cols_removed > 0
            || self.bounds_tightened > 0
            || self.coeffs_changed > 0
    }
}

/// Aggregate presolve statistics across all rounds and passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct PresolveStats {
    /// Number of fixed-point rounds executed.
    pub rounds: usize,
    /// Total rows removed.
    pub rows_removed: usize,
    /// Total columns removed.
    pub cols_removed: usize,
    /// Total variable bounds strictly tightened.
    pub bounds_tightened: usize,
    /// Total coefficients modified by substitution.
    pub coeffs_changed: usize,
    /// Variable count in the original model.
    pub orig_vars: usize,
    /// Row count in the original model.
    pub orig_rows: usize,
    /// Variable count in the reduced model.
    pub reduced_vars: usize,
    /// Row count in the reduced model.
    pub reduced_rows: usize,
}

impl PresolveStats {
    fn absorb(&mut self, pass: PassStats) {
        self.rows_removed = self.rows_removed.saturating_add(pass.rows_removed);
        self.cols_removed = self.cols_removed.saturating_add(pass.cols_removed);
        self.bounds_tightened = self.bounds_tightened.saturating_add(pass.bounds_tightened);
        self.coeffs_changed = self.coeffs_changed.saturating_add(pass.coeffs_changed);
    }
}

/// Early terminal outcome detected directly during a presolve pass (already in reduced space).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PresolveTerminal {
    /// Remaining LP is trivially optimal with empty active rows.
    Solved,
    /// Exact Farkas contradiction ray in current active row space.
    Infeasible(Vec<(LpRow, NonZeroCoeff)>),
    /// Exact recession ray and feasible base point in current active space.
    Unbounded {
        /// Feasible point for all active variables.
        base: IndexVec<LpCol, Coeff>,
        /// Single-variable recession ray `(col, ±1)`.
        col: LpCol,
        /// Direction (`Sign::Neg` or `Sign::Pos`).
        dir: Sign,
    },
    /// Cooperative execution limit stopped presolve.
    Stopped(StopKind),
}

/// Exact primal/dual solution postsolved back to the original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawSolution {
    /// Primal values indexed by original [`LpCol`].
    pub primal: IndexVec<LpCol, CertValue>,
    /// Minimization-oriented dual multipliers indexed by original [`LpRow`].
    pub dual: IndexVec<LpRow, CertValue>,
}

/// Exact Farkas dual ray postsolved back to the original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawFarkas {
    /// Sparse nonzero `(row, multiplier)` pairs indexed by original [`LpRow`].
    pub dual_ray: Vec<(LpRow, CertValue)>,
}

/// Exact unboundedness proof (base point + recession ray) in original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawRay {
    /// Feasible base point indexed by original [`LpCol`].
    pub base_point: IndexVec<LpCol, CertValue>,
    /// Sparse nonzero `(col, direction)` pairs indexed by original [`LpCol`].
    pub ray: Vec<(LpCol, CertValue)>,
}

/// Reduced LP model bundled with its typed exact postsolve stack.
#[derive(Clone, Debug)]
pub(crate) struct PresolvedLp {
    /// Compacted reduced immutable exact LP model.
    pub model: Model,
    /// Reversible exact undo stack (encapsulating primal vs dualized orientation) and
    /// original-to-reduced basis map.
    pub postsolve: Postsolve,
    /// Aggregate reduction statistics.
    pub stats: PresolveStats,
}

impl PresolvedLp {
    /// Orientation derived directly from [`Self::postsolve`].
    #[must_use]
    pub(crate) const fn orientation(&self) -> Orientation {
        self.postsolve.orientation()
    }
}

/// Result returned by [`Self::run`].
#[derive(Clone, Debug)]
pub(crate) enum PresolveResult {
    /// Reduced model requiring downstream optimization and postsolve.
    Reduced(Box<PresolvedLp>),
    /// Completely solved during presolve (postsolved to original coordinates).
    Solved(RawSolution),
    /// Proven primal-infeasible during presolve (postsolved to original coordinates).
    Infeasible(RawFarkas),
    /// Proven primal-unbounded during presolve (postsolved to original coordinates).
    Unbounded(RawRay),
    /// Cooperative limit or cancellation interrupted presolve.
    Stopped(StopKind),
}

impl PresolveResult {
    /// Selects primal or dual presolve orientation while metering structural scans on `control`.
    pub(crate) fn select_orientation(
        model: &Model,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<Orientation, Error> {
        DualizedModel::select_orientation(model, policy, control)
    }

    /// Runs exact-recoverable fixed-point presolve on `model` under `orientation` and `control`.
    /// # Errors
    /// Returns [`Error`] on capacity, dimension, or model construction errors.
    pub(crate) fn run(
        model: &Model,
        orientation: Orientation,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        if let Some(stop) = control.check_stop() {
            return Ok(Self::Stopped(stop));
        }
        if matches!(orientation, Orientation::Dualized) {
            match DualizedModel::build_metered(model, control)? {
                dualize::DualBuild::Built(dualized) => {
                    return Self::run_dualized(*dualized, model, control);
                }
                dualize::DualBuild::Stopped(kind) => return Ok(Self::Stopped(kind)),
                dualize::DualBuild::Unsupported => {}
            }
        }
        Self::run_primal(model, control)
    }

    fn run_dualized(
        dualized: DualizedModel,
        model: &Model,
        control: &mut RunControl<'_>,
    ) -> Result<Self, Error> {
        match Self::run_primal(dualized.model(), control)? {
            Self::Reduced(lp) => {
                let mut stats = lp.stats;
                stats.orig_vars = model.var_count();
                stats.orig_rows = model.row_count();
                let postsolve = match lp.postsolve {
                    Postsolve::Primal(inner) => {
                        Postsolve::Dualized(Box::new(DualizedPostsolve::new(inner, dualized)))
                    }
                    Postsolve::Dualized(_) => return Err(Error::DimensionMismatch),
                };
                Ok(Self::Reduced(Box::new(PresolvedLp {
                    model: lp.model,
                    postsolve,
                    stats,
                })))
            }
            Self::Solved(raw) => Ok(Self::Solved(dualized.uncrush_raw_solution(&raw)?)),
            Self::Unbounded(ray) => Ok(Self::Infeasible(dualized.uncrush_raw_farkas(&ray)?)),
            // Dual infeasibility allows either primal unboundedness or infeasibility.
            Self::Infeasible(_) => Self::run_primal(model, control),
            Self::Stopped(kind) => Ok(Self::Stopped(kind)),
        }
    }

    pub(super) fn run_primal(model: &Model, control: &mut RunControl<'_>) -> Result<Self, Error> {
        if let Some(stop) = control.check_stop() {
            return Ok(Self::Stopped(stop));
        }
        let mut state = match PresolveState::from_model_metered(model, control) {
            Ok(s) => s,
            Err(Error::LimitReached(kind)) => return Ok(Self::Stopped(kind)),
            Err(err) => return Err(err),
        };
        let row_cap = TableKind::Rows.check_u32(model.row_count())?;
        let mut ws = PresolveWorkspace::new(row_cap);
        let mut tallies = PresolveStats {
            orig_vars: model.var_count(),
            orig_rows: model.row_count(),
            ..PresolveStats::default()
        };

        let mut stopped_early: Option<StopKind> = None;
        'rounds: for _round in 0..MAX_PRESOLVE_ROUNDS {
            if let Some(stop) = control.check_stop() {
                stopped_early = Some(stop);
                break;
            }
            tallies.rounds = tallies.rounds.saturating_add(1);
            let mut round_changed = false;

            for pass in PresolvePassId::ALL {
                if let Some(stop) = control.check_stop() {
                    stopped_early = Some(stop);
                    break 'rounds;
                }
                let _ = control.record(
                    CounterFamily::Scan,
                    Ops::new(usize_to_u64(state.active_row_count().max(1))),
                );
                match pass.run(&mut state, &mut ws, control)? {
                    ControlFlow::Continue(pass_stats) => {
                        round_changed |= pass_stats.changed();
                        tallies.absorb(pass_stats);
                    }
                    ControlFlow::Break(PresolveTerminal::Stopped(kind)) => {
                        stopped_early = Some(kind);
                        break 'rounds;
                    }
                    ControlFlow::Break(term) => return Self::finalize_terminal(state, term),
                }
                if state.active_row_count() == 0 {
                    let term = state.finalize_empty_rows()?;
                    return Self::finalize_terminal(state, term);
                }
            }

            if !round_changed {
                break;
            }
        }

        if let Some(kind) = stopped_early {
            let reduced = state.active_row_count() < model.row_count()
                || state.active_col_count() < model.var_count();
            // Only finalize a partial reduction on soft WorkBudget; hard stops return immediately.
            if kind != StopKind::WorkBudget || !reduced {
                return Ok(Self::Stopped(kind));
            }
        }

        if state.active_row_count() == 0 {
            let term = state.finalize_empty_rows()?;
            return Self::finalize_terminal(state, term);
        }

        let (reduced_model, postsolve) = if stopped_early.is_some() {
            control.with_unbounded_limits(|finish_ctrl| state.into_reduced_model(finish_ctrl))?
        } else {
            match state.into_reduced_model(control) {
                Ok(res) => res,
                Err(Error::LimitReached(kind)) => return Ok(Self::Stopped(kind)),
                Err(err) => return Err(err),
            }
        };
        tallies.reduced_vars = reduced_model.var_count();
        tallies.reduced_rows = reduced_model.row_count();
        Ok(Self::Reduced(Box::new(PresolvedLp {
            model: reduced_model,
            postsolve,
            stats: tallies,
        })))
    }

    fn finalize_terminal(state: PresolveState, terminal: PresolveTerminal) -> Result<Self, Error> {
        if let PresolveTerminal::Stopped(kind) = terminal {
            return Ok(Self::Stopped(kind));
        }
        let post = state.into_postsolve_for_terminal()?;
        Ok(match terminal {
            PresolveTerminal::Stopped(kind) => Self::Stopped(kind),
            PresolveTerminal::Solved => Self::Solved(post.postsolve_terminal_solution()?),
            PresolveTerminal::Infeasible(ray) => {
                Self::Infeasible(post.postsolve_terminal_farkas(&ray)?)
            }
            PresolveTerminal::Unbounded { base, col, dir } => {
                Self::Unbounded(post.postsolve_terminal_unbounded(&base, col, dir)?)
            }
        })
    }
}
