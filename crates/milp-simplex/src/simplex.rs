//! Rank-3 primal and dual simplex engines over pre-scaled LP storage and mutable basis factors.
//!
//! This module depends strictly on [`crate::types`], [`crate::lp`], and [`crate::basis`]; exact
//! certificate verification lives at rank 4 in [`crate::cert`]. Engines return uncertified
//! [`PhaseOutcome`] results with optional sparse ray hints so callers can verify and reconstruct
//! exact proofs without coupling the hot pivot loops to exact arithmetic.

mod crossover;
mod crossover_dual;
mod crossover_push;
#[cfg(test)]
mod crossover_tests;
mod dual;
mod dual_bounds;
mod dual_restore;
mod dual_step;
mod iterate;
mod overlay;
mod pivot;
mod pricing;
mod primal;
mod primal_phase;
mod primal_pricing;
mod ratio;
mod schedule;
mod sifting;
#[cfg(test)]
mod sifting_tests;
#[cfg(test)]
mod tests;
mod weights;
mod weights_init;

use milp_core::index::{BitSet, Worklist};
use milp_core::sparse::Scattered;
use milp_core::util::f64_max;

pub use self::crossover::{CrossoverCleanup, CrossoverOutcome, crossover, crossover_from_barrier};
pub use self::dual::solve_dual;
pub use self::iterate::Iterate;
pub use self::primal::solve_primal;
pub use self::ratio::RatioScratch;
pub use self::sifting::solve_sifting;
pub use self::weights::{EdgeWeightEngine, WeightState};
use crate::basis::{Basis, LuWork, SolveScratch};
use crate::lp::{ScaledLp, WorkingView};
use crate::types::{
    Col, ColumnKind, Error, LpCol, LpRow, Policy, Position, RunControl, Stage, StopKind,
    classify_col,
};

/// Result returned by a single primal or dual simplex solve call.
#[derive(Clone, Debug)]
pub enum PhaseOutcome {
    /// Both primal and dual feasibility hold within working tolerances on a clean iterate.
    Optimal,
    /// Problem appears primal-infeasible; optional sparse dual-ray hint in row space.
    PrimalInfeasible {
        /// Sparse `(row, multiplier)` hint oriented for Farkas verification, if available.
        ray_hint: Option<Vec<(LpRow, f64)>>,
    },
    /// Problem appears dual-infeasible (primal-unbounded); optional sparse primal-ray hint.
    DualInfeasible {
        /// Sparse `(col, direction)` recession-ray hint in structural space, if available.
        ray_hint: Option<Vec<(LpCol, f64)>>,
    },
    /// Execution stopped early due to a cooperative limit, cutoff, or cancellation.
    Stopped(StopKind),
    /// Numerical breakdown prevented further reliable progress in `stage`.
    Breakdown(Stage),
}

fn eq_ray_hint<K: PartialEq>(a: Option<&[(K, f64)]>, b: Option<&[(K, f64)]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(va), Some(vb)) => {
            va.len() == vb.len()
                && va
                    .iter()
                    .zip(vb)
                    .all(|((ka, xa), (kb, xb))| ka == kb && xa.total_cmp(xb).is_eq())
        }
        (Some(_), None) | (None, Some(_)) => false,
    }
}

impl PartialEq for PhaseOutcome {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Optimal, Self::Optimal) => true,
            (Self::PrimalInfeasible { ray_hint: a }, Self::PrimalInfeasible { ray_hint: b }) => {
                eq_ray_hint(a.as_deref(), b.as_deref())
            }
            (Self::DualInfeasible { ray_hint: a }, Self::DualInfeasible { ray_hint: b }) => {
                eq_ray_hint(a.as_deref(), b.as_deref())
            }
            (Self::Stopped(a), Self::Stopped(b)) => a == b,
            (Self::Breakdown(a), Self::Breakdown(b)) => a == b,
            (
                Self::Optimal
                | Self::PrimalInfeasible { .. }
                | Self::DualInfeasible { .. }
                | Self::Stopped(_)
                | Self::Breakdown(_),
                _,
            ) => false,
        }
    }
}

/// Optional column filter allowing subproblem engines (such as sifting) to restrict pricing
/// to a deterministic subset of extended columns.
#[derive(Clone, Copy, Debug)]
pub enum ColumnView<'a> {
    /// Admit every extended column.
    All,
    /// Admit only extended columns whose bit is set in the mask.
    Mask(&'a BitSet<Col>),
}

impl ColumnView<'_> {
    /// Returns `true` when `col` is visible to pricing and ratio tests.
    #[must_use]
    pub fn admits(self, col: Col) -> bool {
        match self {
            Self::All => true,
            Self::Mask(bits) => bits.contains(col),
        }
    }
}

/// Immutable borrowed problem context shared by primal and dual simplex entrypoints.
#[derive(Clone, Copy, Debug)]
pub struct SolveContext<'a> {
    /// Pre-scaled materialized LP arrays.
    pub lp: &'a ScaledLp,
    /// Exact working view (used during singular-slot repair and bound inspection).
    pub view: WorkingView<'a>,
    /// Optional column visibility mask.
    pub col_view: ColumnView<'a>,
    /// Validated solver tuning parameters.
    pub policy: &'a Policy,
    /// Global dyadic objective scaling exponent from [`crate::lp::Scaling::cost_exp`].
    pub cost_exp: i8,
}

impl<'a> SolveContext<'a> {
    /// Bundles problem arrays, exact view, policy, and full column visibility (`cost_exp = 0`).
    #[must_use]
    pub const fn new(lp: &'a ScaledLp, view: WorkingView<'a>, policy: &'a Policy) -> Self {
        Self {
            lp,
            view,
            col_view: ColumnView::All,
            policy,
            cost_exp: 0,
        }
    }

    /// Returns a copy restricting pricing and ratio tests to `col_view`.
    #[must_use]
    pub const fn with_col_view(mut self, col_view: ColumnView<'a>) -> Self {
        self.col_view = col_view;
        self
    }

    /// Returns a copy recording the dyadic cost scaling exponent for unscaled objective cutoffs.
    #[must_use]
    pub const fn with_cost_exp(mut self, cost_exp: i8) -> Self {
        self.cost_exp = cost_exp;
        self
    }
}

/// Persistent single-owner state combining the active [`Basis`] and scaled [`Iterate`].
#[derive(Clone, Debug)]
pub struct EngineState {
    /// Active basis bijection and sparse LU / Forrest-Tomlin factorization.
    pub basis: Basis,
    /// Current primal, dual, and reduced-cost iterate vectors.
    pub iterate: Iterate,
}

impl EngineState {
    /// Creates an all-logical state initialized from `view` and `policy`.
    /// # Errors
    /// Returns [`Error::Capacity`] if dimensions overflow `u32`.
    pub fn logical(view: WorkingView<'_>, policy: &Policy) -> Result<Self, Error> {
        let basis = Basis::logical_with_bounds(view, policy)?;
        let iterate = Iterate::new(view.model().var_count(), view.model().row_count())?;
        Ok(Self { basis, iterate })
    }

    /// Wraps an existing [`Basis`] with freshly zeroed iterate vectors.
    /// # Errors
    /// Returns [`Error::Capacity`] if dimensions overflow `u32`.
    pub fn from_basis(basis: Basis) -> Result<Self, Error> {
        let iterate = Iterate::new(basis.partition().var_count(), basis.partition().row_count())?;
        Ok(Self { basis, iterate })
    }
}

/// Reusable ephemeral scratch buffers shared across simplex iterations with zero hot-loop
/// allocations once warmed.
#[derive(Clone, Debug)]
#[expect(
    clippy::module_name_repetitions,
    reason = "canonical public workspace name re-exported at crate root"
)]
pub struct SimplexWorkspace {
    /// Sparse Markowitz LU refactorization workspace owned for [`Basis`] calls.
    pub lu: LuWork,
    /// Triangular-solve and Forrest-Tomlin scratch owned for [`Basis`] calls.
    pub solve: SolveScratch,
    /// Ratio-test candidates, BFRT bound flips, and changed-row list.
    pub ratio: RatioScratch,
    /// Row-indexed column extraction / RHS accumulator.
    pub work_col: Scattered<LpRow, f64>,
    /// Extended-column-indexed priced pivot row accumulator.
    pub work_row: Scattered<Col, f64>,
    /// Row-indexed `BTRAN` multiplier accumulator.
    pub rho: Scattered<LpRow, f64>,
    /// Basis-position-indexed `FTRAN` spike accumulator.
    pub alpha: Scattered<Position, f64>,
    /// Basis-position-indexed unit / cost RHS accumulator.
    pub unit: Scattered<Position, f64>,
    /// Row-indexed aggregated bound-flip RHS accumulator.
    pub flip_rhs: Scattered<LpRow, f64>,
    /// Basis-position-indexed aggregated bound-flip solution accumulator.
    pub flip_sol: Scattered<Position, f64>,
    /// Extended-column-indexed steepest-edge dot-product accumulator.
    pub edge_dots: Scattered<Col, f64>,
    /// Basis-position-indexed dual steepest-edge `FTRAN(rho)` accumulator.
    pub tau: Scattered<Position, f64>,
    /// Duplicate-free queue of primal-infeasible basis rows for dual pricing.
    pub row_queue: Worklist<Position>,
    /// Allocated row-universe size backing [`Self::row_queue`].
    pub row_queue_cap: u32,
}

impl Default for SimplexWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl SimplexWorkspace {
    /// Creates an empty workspace sized lazily on first use.
    #[must_use]
    pub fn new() -> Self {
        Self {
            lu: LuWork::new(),
            solve: SolveScratch::new(),
            ratio: RatioScratch::new(),
            work_col: Scattered::new(0),
            work_row: Scattered::new(0),
            rho: Scattered::new(0),
            alpha: Scattered::new(0),
            unit: Scattered::new(0),
            flip_rhs: Scattered::new(0),
            flip_sol: Scattered::new(0),
            edge_dots: Scattered::new(0),
            tau: Scattered::new(0),
            row_queue: Worklist::new(0),
            row_queue_cap: 0,
        }
    }

    /// Ensures all internal accumulators cover `(row_count, col_count)` without reallocating
    /// when already sized.
    /// # Errors
    /// Returns [`Error::Capacity`] if `col_count` overflows `u32`.
    pub fn ensure_dims(&mut self, row_count: u32, col_count: usize) -> Result<(), Error> {
        let col_u32 = u32::try_from(col_count).map_err(|_| Error::DimensionMismatch)?;
        self.work_col.ensure_len(row_count);
        self.rho.ensure_len(row_count);
        self.flip_rhs.ensure_len(row_count);
        self.alpha.ensure_len(row_count);
        self.unit.ensure_len(row_count);
        self.flip_sol.ensure_len(row_count);
        self.tau.ensure_len(row_count);
        self.work_row.ensure_len(col_u32);
        self.edge_dots.ensure_len(col_u32);
        if self.row_queue_cap < row_count {
            self.row_queue = Worklist::new(row_count);
            self.row_queue_cap = row_count;
        }
        Ok(())
    }
}

/// Maps recoverable solver errors to terminal [`PhaseOutcome`] variants.
fn classify_error(err: Error, control: &RunControl<'_>) -> Result<PhaseOutcome, Error> {
    match err {
        Error::LimitReached => Ok(PhaseOutcome::Stopped(
            control.stop_reason().unwrap_or(StopKind::IterLimit),
        )),
        Error::SingularBasis | Error::NumericalFailure { .. } => {
            Ok(PhaseOutcome::Breakdown(Stage::Solve))
        }
        Error::Invariant(_)
        | Error::Sparse(_)
        | Error::Capacity(_)
        | Error::DimensionMismatch
        | Error::InvalidPolicy(_)
        | Error::InvalidModel(_)
        | Error::InvalidBound(_)
        | Error::ExactOverflow
        | Error::InvalidCertificate(_) => Err(err),
    }
}

/// Maps recoverable crossover errors to terminal [`CrossoverOutcome`] variants.
fn classify_error_stop(err: Error, control: &RunControl<'_>) -> Result<CrossoverOutcome, Error> {
    match err {
        Error::LimitReached => Ok(CrossoverOutcome::Stopped(
            control.stop_reason().unwrap_or(StopKind::IterLimit),
        )),
        Error::SingularBasis | Error::NumericalFailure { .. } => {
            Ok(CrossoverOutcome::Breakdown(Stage::Barrier))
        }
        Error::Invariant(_)
        | Error::Sparse(_)
        | Error::Capacity(_)
        | Error::DimensionMismatch
        | Error::InvalidPolicy(_)
        | Error::InvalidModel(_)
        | Error::InvalidBound(_)
        | Error::ExactOverflow
        | Error::InvalidCertificate(_) => Err(err),
    }
}

/// Handles trivial `row_count == 0` models directly without constructing a basis factorization.
fn handle_empty_rows(
    ctx: SolveContext<'_>,
    state: &mut EngineState,
    control: &mut RunControl<'_>,
) -> Result<PhaseOutcome, Error> {
    let var_count = ctx.lp.var_count();
    let row_count = ctx.lp.row_count();
    for (col, &cost) in ctx.lp.min_costs().iter() {
        let range = ctx.lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let cur = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        if !ctx.col_view.admits(col) {
            *state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = pricing::resting_value(range, cur)?;
            *state
                .iterate
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = cost;
            continue;
        }
        let tol = pricing::effective_dual_tol(ctx.policy.dual_tol(), cost);
        let status = pricing::place_nonbasic_status(range, cur, cost, tol);
        if let Some(sign) = status.entering_sign(cost, tol) {
            let hint = match classify_col(var_count, row_count, col) {
                Some(ColumnKind::Structural(lp_col)) => Some(vec![(lp_col, sign)]),
                Some(ColumnKind::Logical(_)) | None => None,
            };
            return Ok(PhaseOutcome::DualInfeasible { ray_hint: hint });
        }
        state.basis.set_nonbasic_status(col, status)?;
        *state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = pricing::resting_value(range, status)?;
        *state
            .iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = cost;
    }
    if matches!(ctx.col_view, ColumnView::All)
        && control.limits().cutoff().is_some()
        && let Some(lb) = state.iterate.safe_dual_lower_bound(
            ctx.lp,
            state.basis.partition(),
            ctx.policy.dual_tol(),
        )
        && let Some(unscaled) =
            pricing::unscale_safe_min_lower_bound(lb, ctx.cost_exp, ctx.view.min_obj_offset().get())
        && control.check_min_cutoff(unscaled).is_err()
    {
        return Ok(PhaseOutcome::Stopped(
            control.stop_reason().unwrap_or(StopKind::Cutoff),
        ));
    }
    Ok(PhaseOutcome::Optimal)
}

/// Builds a normalized sparse dual-ray hint directly from Phase-I dual multipliers.
fn build_dual_ray_hint(lp: &ScaledLp, dual: &[f64], zero_tol: f64) -> Option<Vec<(LpRow, f64)>> {
    let row_count = lp.row_count();
    let mut norm = 0.0_f64;
    for &val in dual.iter().take(row_count) {
        if !val.is_finite() {
            return None;
        }
        norm = f64_max(norm, val.abs());
    }
    if norm.total_cmp(&zero_tol).is_le() {
        return None;
    }
    let mut ray = Vec::new();
    for (idx, &val) in dual.iter().take(row_count).enumerate() {
        let scaled = val / norm;
        if scaled.abs().total_cmp(&zero_tol).is_gt() {
            let raw = u32::try_from(idx).ok()?;
            ray.push((LpRow::new(raw), scaled));
        }
    }
    (!ray.is_empty()).then_some(ray)
}
