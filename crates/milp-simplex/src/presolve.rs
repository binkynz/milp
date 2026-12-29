//! Rank-3 exact-recoverable LP presolve pipeline and postsolve interfaces.
//!
//! This module depends strictly on [`crate::types`], [`crate::lp`], and [`crate::basis`]; exact
//! certificate verification remains in rank-4 certification and is invoked by session logic.
//! Every reduction emits a reversible [`RecoveryOp`] so primal values, dual multipliers, Farkas
//! rays, and unbounded recession rays postsolve exactly back to the original model.

mod activity;
mod basis_map;
mod dualize;
mod exact_val;
mod ops;
mod passes;
mod postsolve;
mod replay;
mod state;
#[cfg(test)]
mod tests;

use std::ops::ControlFlow;

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::util::usize_to_u64;

pub use self::basis_map::BasisMap;
pub use self::dualize::{DualizedModel, PresolvedDualLp, try_dualize_model};
pub use self::exact_val::{ExactVal, PostsolveScalar};
pub use self::ops::{ForcedVar, RecoveryOp};
pub use self::postsolve::{Postsolve, PrimalDualPair, UnboundedPair};
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical presolve state type"
)]
pub use self::state::PresolveState;
use crate::lp::Model;
use crate::types::{Error, LpCol, LpRow, RunControl, StopKind};

/// Maximum fixed-point presolve rounds executed per call.
const MAX_PRESOLVE_ROUNDS: usize = 32;

/// Problem orientation presented to presolve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Orientation {
    /// Original primal LP orientation.
    #[default]
    Primal,
    /// Exact dual LP formulation when supported.
    ///
    /// Falls back to [`Self::Primal`] when dualization is unsupported (ranged rows or nonzero
    /// finite variable bounds) or when dual presolve reports dual infeasibility. Reduced dual
    /// models are returned via [`PresolveResult::ReducedDualized`] carrying their
    /// [`DualizedModel`] transform so uncrushing cannot skip back to the wrong coordinates.
    Dualized,
}

/// Per-pass reduction tallies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PassStats {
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
    pub const fn changed(self) -> bool {
        self.rows_removed > 0
            || self.cols_removed > 0
            || self.bounds_tightened > 0
            || self.coeffs_changed > 0
    }

    /// Accumulates `other` into `self` with saturating arithmetic.
    pub fn merge(&mut self, other: Self) {
        self.rows_removed = self.rows_removed.saturating_add(other.rows_removed);
        self.cols_removed = self.cols_removed.saturating_add(other.cols_removed);
        self.bounds_tightened = self.bounds_tightened.saturating_add(other.bounds_tightened);
        self.coeffs_changed = self.coeffs_changed.saturating_add(other.coeffs_changed);
    }
}

/// Aggregate presolve statistics across all rounds and passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical presolve statistics type"
)]
pub struct PresolveStats {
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
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical presolve early-exit enum"
)]
pub enum PresolveTerminal {
    /// Remaining LP is trivially optimal with empty active rows.
    Solved,
    /// Exact Farkas contradiction ray in current active row space.
    Infeasible(Vec<(LpRow, i64)>),
    /// Exact recession ray and feasible base point in current active space.
    Unbounded {
        /// Feasible point for all active variables.
        base: IndexVec<LpCol, i64>,
        /// Single-variable recession ray `(col, ±1)`.
        col: LpCol,
        /// Direction (`-1` or `+1`).
        dir: i64,
    },
    /// Cooperative execution limit stopped presolve.
    Stopped(StopKind),
}

/// Exact primal/dual solution postsolved back to the original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSolution {
    /// Primal values indexed by original [`LpCol`].
    pub primal: IndexVec<LpCol, ExactVal>,
    /// Minimization-oriented dual multipliers indexed by original [`LpRow`].
    pub dual: IndexVec<LpRow, ExactVal>,
}

/// Exact Farkas dual ray postsolved back to the original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawFarkas {
    /// Sparse nonzero `(row, multiplier)` pairs indexed by original [`LpRow`].
    pub dual_ray: Vec<(LpRow, ExactVal)>,
}

/// Exact unboundedness proof (base point + recession ray) in original model coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawRay {
    /// Feasible base point indexed by original [`LpCol`].
    pub base_point: IndexVec<LpCol, ExactVal>,
    /// Sparse nonzero `(col, direction)` pairs indexed by original [`LpCol`].
    pub ray: Vec<(LpCol, ExactVal)>,
}

/// Reduced LP model bundled with its exact postsolve stack and orientation.
#[derive(Clone, Debug)]
pub struct PresolvedLp {
    /// Compacted reduced immutable exact LP model.
    pub model: Model,
    /// Reversible exact undo stack and original-to-reduced basis map.
    pub postsolve: Postsolve,
    /// Aggregate reduction statistics.
    pub stats: PresolveStats,
    /// Orientation under which `model` was presolved.
    pub orientation: Orientation,
}

/// Result returned by [`presolve`].
#[derive(Clone, Debug)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical presolve result enum"
)]
pub enum PresolveResult {
    /// Reduced primal model requiring downstream optimization and postsolve.
    Reduced(Box<PresolvedLp>),
    /// Reduced dual model carrying its [`DualizedModel`] transform for exact uncrushing back to
    /// the original primal model.
    ReducedDualized(Box<PresolvedDualLp>),
    /// Completely solved during presolve (postsolved to original coordinates).
    Solved(RawSolution),
    /// Proven primal-infeasible during presolve (postsolved to original coordinates).
    Infeasible(RawFarkas),
    /// Proven primal-unbounded during presolve (postsolved to original coordinates).
    Unbounded(RawRay),
    /// Cooperative limit or cancellation interrupted presolve.
    Stopped(StopKind),
}

/// Single deterministic ZST presolve pass operating on [`PresolveState`].
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical presolve pass trait"
)]
pub trait PresolvePass: Sync {
    /// Stable lowercase identifier for this pass.
    fn name(&self) -> &'static str;

    /// Executes one pass over `state`, charging work through `control`.
    /// # Errors
    /// Propagates structural or capacity errors; stops cleanly via [`PresolveTerminal::Stopped`].
    fn run(
        &self,
        state: &mut PresolveState,
        control: &mut RunControl<'_>,
    ) -> Result<ControlFlow<PresolveTerminal, PassStats>, Error>;
}

/// Registered deterministic presolve passes executed in fixed-point rounds.
pub const PASSES: &[&dyn PresolvePass] = &[
    &passes::SingletonRow,
    &passes::ForcingRow,
    &passes::SingletonCol,
    &passes::ImpliedFree,
    &passes::DualFix,
];

/// Runs exact-recoverable fixed-point presolve on `model` under `orientation` and `control`.
/// # Errors
/// Returns [`Error`] on capacity, dimension, or model construction errors.
pub fn presolve(
    model: &Model,
    orientation: Orientation,
    control: &mut RunControl<'_>,
) -> Result<PresolveResult, Error> {
    if let Some(stop) = control.check_stop() {
        return Ok(PresolveResult::Stopped(stop));
    }
    if matches!(orientation, Orientation::Dualized) {
        match dualize::build_dual_model_metered(model, control)? {
            dualize::DualBuild::Built(dualized) => {
                return dualize::presolve_dualized(model, *dualized, control);
            }
            dualize::DualBuild::Stopped(kind) => return Ok(PresolveResult::Stopped(kind)),
            dualize::DualBuild::Unsupported => {}
        }
    }
    presolve_primal(model, control)
}

pub(super) fn presolve_primal(
    model: &Model,
    control: &mut RunControl<'_>,
) -> Result<PresolveResult, Error> {
    if let Some(stop) = control.check_stop() {
        return Ok(PresolveResult::Stopped(stop));
    }
    let mut state = PresolveState::from_model(model)?;
    let mut tallies = PresolveStats {
        orig_vars: model.var_count(),
        orig_rows: model.row_count(),
        ..PresolveStats::default()
    };

    for _round in 0..MAX_PRESOLVE_ROUNDS {
        if let Some(stop) = control.check_stop() {
            return Ok(PresolveResult::Stopped(stop));
        }
        tallies.rounds = tallies.rounds.saturating_add(1);
        let mut round_changed = false;

        for pass in PASSES {
            if let Some(stop) = control.check_stop() {
                return Ok(PresolveResult::Stopped(stop));
            }
            let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(1)));
            match pass.run(&mut state, control)? {
                ControlFlow::Continue(pass_stats) => {
                    round_changed |= pass_stats.changed();
                    tallies.absorb(pass_stats);
                }
                ControlFlow::Break(term) => return finalize_terminal(state, term),
            }
            if state.active_row_count() == 0 {
                let term = state.finalize_empty_rows()?;
                return finalize_terminal(state, term);
            }
        }

        if !round_changed {
            break;
        }
    }

    if state.active_row_count() == 0 {
        let term = state.finalize_empty_rows()?;
        return finalize_terminal(state, term);
    }

    let (reduced_model, postsolve) = state.into_reduced_model()?;
    tallies.reduced_vars = reduced_model.var_count();
    tallies.reduced_rows = reduced_model.row_count();
    Ok(PresolveResult::Reduced(Box::new(PresolvedLp {
        model: reduced_model,
        postsolve,
        stats: tallies,
        orientation: Orientation::Primal,
    })))
}

fn finalize_terminal(
    state: PresolveState,
    terminal: PresolveTerminal,
) -> Result<PresolveResult, Error> {
    if let PresolveTerminal::Stopped(kind) = terminal {
        return Ok(PresolveResult::Stopped(kind));
    }
    let post = state.into_postsolve_for_terminal()?;
    Ok(match terminal {
        PresolveTerminal::Stopped(kind) => PresolveResult::Stopped(kind),
        PresolveTerminal::Solved => PresolveResult::Solved(post.postsolve_terminal_solution()?),
        PresolveTerminal::Infeasible(ray) => {
            PresolveResult::Infeasible(post.postsolve_terminal_farkas(&ray)?)
        }
        PresolveTerminal::Unbounded { base, col, dir } => {
            PresolveResult::Unbounded(post.postsolve_terminal_unbounded(&base, col, dir)?)
        }
    })
}
