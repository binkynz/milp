//! Rank-4 primal and dual simplex engines over pre-scaled LP storage and mutable basis factors.
//!
//! This module depends strictly on [`crate::error`], [`crate::policy`], [`crate::lp`], and [`crate::basis`];
//! barrier-to-simplex crossover lives at rank 5 in [`crate::crossover`], and exact certificate
//! verification lives at rank 3 in [`crate::cert`]. Engines return uncertified [`PhaseOutcome`]
//! results with optional sparse ray hints so callers can verify and reconstruct exact proofs
//! without coupling the hot pivot loops to exact arithmetic.

mod dual;
mod iterate;
mod perturb;
mod pricing;
mod primal;
mod ratio;
mod schedule;
#[cfg(test)]
mod tests;
mod weights;

use milp_core::clock::RunControl;
use milp_core::coord::LpRow;
use milp_core::domain::BoundSide;
use milp_core::index::{BitSet, CapacityError, IndexVec, TableKind};
use milp_core::sparse::Scattered;
use milp_core::units::{FiniteF64, PositiveFiniteF64};
use milp_core::util::f64_max;

use self::dual::row_heap::InfeasibleRowHeap;
pub(crate) use self::iterate::{Iterate, ScaleDir};
use self::pricing::Tolerances;
pub(crate) use self::ratio::RatioScratch;
pub(crate) use self::weights::{DseSwitch, EdgeWeightEngine};
use crate::basis::{
    Basis, FloorPivot, LuWork, NonbasicStatus, PivotOutcome as BasisPivotOutcome, PivotSpec,
    RefactorReason, SolveScratch, SpikeSource,
};
use crate::error::{Error, Stage};
use crate::lp::{
    Col, ColumnKind, EngineOutcome, Position, RayHint, ScaledLp, SignedScaleExp, WorkingView,
};
use crate::policy::Policy;

/// Result returned by a single primal or dual simplex solve call.
pub(crate) type PhaseOutcome = EngineOutcome<()>;

/// Exact Phase-I violation sign for one basic row in primal simplex.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ViolationSign {
    /// Basic value strictly violates its finite lower bound (`-1`).
    Below,
    /// Basic value satisfies active bounds within tolerance (`0`).
    #[default]
    Zero,
    /// Basic value strictly violates its finite upper bound (`+1`).
    Above,
}

impl ViolationSign {
    /// Numeric sign (`-1.0`, `0.0`, or `+1.0`).
    #[must_use]
    pub(crate) const fn as_f64(self) -> f64 {
        match self {
            Self::Below => -1.0,
            Self::Zero => 0.0,
            Self::Above => 1.0,
        }
    }

    /// Exact difference `self - prev` as `f64`.
    #[must_use]
    pub(crate) fn delta_from(self, prev: Self) -> f64 {
        self.as_f64() - prev.as_f64()
    }
}

/// Validated nonbasic target assigned to the column leaving the basis during a pivot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LeavingTarget {
    /// Fixed column (`lower == upper`) returning to its exact finite value.
    Fixed(FiniteF64),
    /// One- or two-sided bounded column resting at its finite lower or upper endpoint.
    AtBound {
        /// Bound side occupied after exiting the basis.
        side: BoundSide,
        /// Exact finite endpoint value.
        value: FiniteF64,
    },
}

impl LeavingTarget {
    /// Builds a [`LeavingTarget`] from a validated bound range, side, and finite endpoint.
    /// # Errors
    /// Returns [`Error::NumericalFailure`] if `value` is not finite.
    pub(crate) fn from_side(is_fixed: bool, side: BoundSide, value: f64) -> Result<Self, Error> {
        let value = FiniteF64::new(value).map_err(|_| Error::NumericalFailure {
            stage: Stage::Solve,
        })?;
        Ok(if is_fixed {
            Self::Fixed(value)
        } else {
            Self::AtBound { side, value }
        })
    }

    /// Nonbasic status corresponding to this leaving target.
    #[must_use]
    pub(crate) const fn status(self) -> NonbasicStatus {
        match self {
            Self::Fixed(_) => NonbasicStatus::Fixed,
            Self::AtBound {
                side: BoundSide::Lower,
                ..
            } => NonbasicStatus::AtLower,
            Self::AtBound {
                side: BoundSide::Upper,
                ..
            } => NonbasicStatus::AtUpper,
        }
    }

    /// Finite resting primal value assigned to the leaving column.
    #[must_use]
    pub(crate) const fn value(self) -> f64 {
        match self {
            Self::Fixed(v) | Self::AtBound { value: v, .. } => v.get(),
        }
    }
}

/// Number of validated BFRT bound flips staged in `ws.ratio.flips()`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct BfrtFlips(usize);

impl BfrtFlips {
    /// Zero bound flips.
    pub(crate) const NONE: Self = Self(0);

    /// Stages the first `count` bound flips currently stored in `ws.ratio.flips()`.
    #[must_use]
    pub(crate) const fn count(count: usize) -> Self {
        Self(count)
    }

    /// Number of staged bound flips.
    #[must_use]
    pub(crate) const fn len(self) -> usize {
        self.0
    }
}

/// Immutable borrowed problem context shared by primal, dual, and crossover entrypoints.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SolveContext<'a> {
    /// Pre-scaled materialized LP arrays.
    pub lp: &'a ScaledLp,
    /// Exact working view (used during singular-slot repair and bound inspection).
    pub view: WorkingView<'a>,
    /// Validated solver tuning parameters.
    pub policy: &'a Policy,
    /// Global dyadic objective scaling exponent from [`crate::lp::Scaling::signed_cost_exp`].
    pub cost_exp: SignedScaleExp,
}

impl<'a> SolveContext<'a> {
    /// Bundles problem arrays, exact view, and policy (`cost_exp = 0`).
    #[must_use]
    pub(crate) const fn new(lp: &'a ScaledLp, view: WorkingView<'a>, policy: &'a Policy) -> Self {
        Self {
            lp,
            view,
            policy,
            cost_exp: SignedScaleExp::ZERO,
        }
    }

    /// Returns a copy recording the dyadic cost scaling exponent for unscaled objective cutoffs.
    #[must_use]
    pub(crate) const fn with_cost_exp(mut self, cost_exp: SignedScaleExp) -> Self {
        self.cost_exp = cost_exp;
        self
    }
}

/// Persistent single-owner state combining the active [`Basis`] and scaled [`Iterate`].
#[derive(Clone, Debug)]
pub(crate) struct EngineState {
    /// Active basis bijection and sparse LU / Forrest-Tomlin factorization.
    pub basis: Basis,
    /// Current primal, dual, and reduced-cost iterate vectors.
    pub iterate: Iterate,
}

impl EngineState {
    /// Creates an all-logical state initialized from `view` and `policy`.
    /// # Errors
    /// Returns [`Error::Capacity`] if dimensions overflow `u32`.
    pub(crate) fn logical(view: WorkingView<'_>, policy: &Policy) -> Result<Self, Error> {
        let basis = Basis::logical_with_bounds(view, policy)?;
        let iterate = Iterate::new(view.model().var_count(), view.model().row_count())?;
        Ok(Self { basis, iterate })
    }

    /// Wraps an existing [`Basis`] with freshly zeroed iterate vectors.
    /// # Errors
    /// Returns [`Error::Capacity`] if dimensions overflow `u32`.
    pub(crate) fn from_basis(basis: Basis) -> Result<Self, Error> {
        let iterate = Iterate::new(basis.partition().var_count(), basis.partition().row_count())?;
        Ok(Self { basis, iterate })
    }
}

/// Reusable ephemeral scratch buffers shared across simplex iterations with zero hot-loop
/// allocations once warmed.
#[derive(Clone, Debug)]
pub struct SimplexWorkspace {
    /// Sparse Markowitz LU refactorization workspace owned for [`Basis`] calls.
    pub(crate) lu: LuWork,
    /// Triangular-solve and Forrest-Tomlin scratch owned for [`Basis`] calls.
    pub(crate) solve: SolveScratch,
    /// Ratio-test candidates, BFRT bound flips, entry penalties, and changed-row list.
    pub(crate) ratio: RatioScratch,
    /// Row-indexed column extraction / RHS accumulator.
    pub(crate) work_col: Scattered<LpRow, f64>,
    /// Extended-column-indexed priced pivot row accumulator.
    pub(crate) work_row: Scattered<Col, f64>,
    /// Row-indexed `BTRAN` multiplier accumulator.
    pub(crate) rho: Scattered<LpRow, f64>,
    /// Basis-position-indexed `FTRAN` spike accumulator.
    pub(crate) alpha: Scattered<Position, f64>,
    /// Basis-position-indexed unit / cost RHS accumulator.
    pub(crate) unit: Scattered<Position, f64>,
    /// Row-indexed aggregated bound-flip RHS accumulator.
    pub(crate) flip_rhs: Scattered<LpRow, f64>,
    /// Basis-position-indexed aggregated bound-flip solution accumulator.
    pub(crate) flip_sol: Scattered<Position, f64>,
    /// Extended-column-indexed steepest-edge dot-product accumulator.
    pub(crate) edge_dots: Scattered<Col, f64>,
    /// Basis-position-indexed dual steepest-edge `FTRAN(rho)` accumulator.
    pub(crate) tau: Scattered<Position, f64>,
    /// Indexed max-heap of primal-infeasible basis rows for dual pricing.
    pub(crate) row_heap: InfeasibleRowHeap,
    /// Per-refactorization rejected entering-column set for primal pricing.
    pub(crate) rejected: BitSet<Col>,
    /// Primal Phase-I violation signs indexed by basis position.
    pub(crate) phase_costs: IndexVec<Position, ViolationSign>,
    /// Reusable unscaled tableau-row output slice backing `Session::extract_tableau_row`.
    pub(crate) tab_out: Vec<(Col, f64)>,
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
            row_heap: InfeasibleRowHeap::new(),
            rejected: BitSet::new(0),
            phase_costs: IndexVec::new(),
            tab_out: Vec::new(),
        }
    }

    /// Ensures all internal accumulators cover `(row_count, col_count)` without reallocating
    /// when already sized.
    /// # Errors
    /// Returns [`Error::Capacity`] if `col_count` overflows `u32`.
    pub(crate) fn ensure_dims(&mut self, row_count: u32, col_count: usize) -> Result<(), Error> {
        let col_u32 = u32::try_from(col_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Columns, col_count))?;
        let row_usize = milp_core::util::u32_to_usize(row_count);
        self.work_col.ensure_len(row_count);
        self.rho.ensure_len(row_count);
        self.flip_rhs.ensure_len(row_count);
        self.alpha.ensure_len(row_count);
        self.unit.ensure_len(row_count);
        self.flip_sol.ensure_len(row_count);
        self.tau.ensure_len(row_count);
        self.work_row.ensure_len(col_u32);
        self.edge_dots.ensure_len(col_u32);
        self.ratio.ensure_col_capacity(col_count)?;
        self.row_heap.ensure_dim(row_count)?;
        if self.rejected.len() < col_u32 {
            self.rejected.resize(col_u32);
        }
        if self.phase_costs.len() < row_usize {
            self.phase_costs.try_fill(row_usize, ViolationSign::Zero)?;
        }
        Ok(())
    }
}

impl SolveContext<'_> {
    /// Maps recoverable solver errors to terminal [`PhaseOutcome`] variants.
    pub(super) fn classify_error(err: Error) -> Result<PhaseOutcome, Error> {
        EngineOutcome::from_error(err, Stage::Solve)
    }

    /// Handles trivial `row_count == 0` models directly without constructing a basis factorization.
    pub(super) fn handle_empty_rows(
        self,
        state: &mut EngineState,
        control: &mut RunControl<'_>,
    ) -> Result<PhaseOutcome, Error> {
        let var_count = self.lp.var_count();
        let row_count = self.lp.row_count();
        for (col, cost_val) in self.lp.min_costs().iter() {
            let cost = cost_val.get();
            let range = self.lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let cur = state
                .basis
                .partition()
                .status(col)
                .ok_or(Error::DimensionMismatch)?
                .as_nonbasic();
            let tol = Tolerances::dual_at(self.policy.dual_tol(), cost);
            let status = range.place_nonbasic_status(cur, cost, tol);
            if let Some(sign) = status.entering_sign(cost, tol) {
                let hint = match col.classify(var_count, row_count) {
                    Some(ColumnKind::Structural(lp_col)) => Some(vec![(lp_col, sign.as_f64())]),
                    Some(ColumnKind::Logical(_)) | None => None,
                };
                return Ok(PhaseOutcome::DualInfeasible {
                    ray_hint: hint.and_then(RayHint::try_new),
                });
            }
            state.basis.set_nonbasic_status(col, status)?;
            state
                .iterate
                .set_primal(col, range.resting_value(status)?)?;
            state.iterate.set_rc(col, cost)?;
        }
        if control.limits().cutoff().is_some()
            && let Some(lb) = state.iterate.safe_dual_lower_bound(
                self.lp,
                state.basis.partition(),
                self.policy.dual_tol(),
            )
            && let Some(unscaled) = Iterate::unscale_safe_min_lower_bound(
                lb,
                self.cost_exp,
                self.view.min_obj_offset().get(),
            )
            && let Err(kind) = control.check_min_cutoff(unscaled)
        {
            return Ok(PhaseOutcome::Stopped(kind));
        }
        Ok(PhaseOutcome::Solved(()))
    }

    /// Builds a normalized sparse dual-ray hint directly from Phase-I dual multipliers.
    pub(super) fn build_dual_ray_hint(
        lp: &ScaledLp,
        dual: &[f64],
        zero_tol: f64,
    ) -> Option<Vec<(LpRow, f64)>> {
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
}

/// Full description of one proposed transactional basis exchange.
///
/// Bound flips to execute are read from `ws.ratio.flips()[..flips.len()]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PivotRequest {
    /// Basis slot being vacated.
    pub(crate) leaving: Position,
    /// Nonbasic column entering the basis at `leaving`.
    pub(crate) entering: Col,
    /// Nonbasic status and exact finite value assigned to the leaving column.
    pub(crate) leaving_target: LeavingTarget,
    /// Primal step applied to the entering column (`x_B -= primal_step * alpha`).
    pub(crate) primal_step: f64,
    /// Dual step applied along `rho` and `work_row`.
    pub(crate) dual_step: f64,
    /// Number of BFRT flips staged in `ws.ratio.flips()`.
    pub(crate) flips: BfrtFlips,
    /// Expected pivot element computed from the opposite solve (`BTRAN` vs `FTRAN`).
    pub(crate) expected_pivot: f64,
    /// Strict lower bound on `|pivot_elem|` required for this exchange.
    pub(crate) pivot_floor: PositiveFiniteF64,
    /// Spike source policy for the basis update.
    pub(crate) spike: SpikeSource,
}

/// Summary of an applied transactional pivot (changed rows are stored in `ws.ratio.changed_rows()`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct UpdateDelta {
    /// Basis slot vacated by the leaving column and now occupied by `entering`.
    pub(super) leaving_pos: Position,
    /// Column that entered the basis.
    pub(super) entering: Col,
    /// Verified pivot element read from `ws.alpha[leaving]`.
    pub(super) pivot_elem: f64,
}

/// Result returned by [`apply_pivot_tx`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum PivotOutcome {
    /// Pivot applied cleanly; `refactor` is `Some` when the basis requests refactorization.
    Applied {
        /// Applied pivot metadata.
        delta: UpdateDelta,
        /// Optional refactor trigger emitted by the basis update.
        refactor: Option<RefactorReason>,
    },
    /// Pivot rejected or eta update was singular; basis and iterate were left unchanged.
    SingularSlot,
}

/// Executes one transactional pivot against `state` using pre-solved `ws.alpha`, `ws.rho`,
/// `ws.work_row`, and (when `flips.len() > 0`) `ws.flip_sol`.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], [`Error::Capacity`], or
/// [`Error::LimitReached`] on structural or budget failures.
pub(crate) fn apply_pivot_tx(
    lp: &ScaledLp,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    req: PivotRequest,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<PivotOutcome, Error> {
    let pivot_elem = ws.alpha.get(req.leaving).ok_or(Error::DimensionMismatch)?;
    let entering_cur = state.iterate.primal_val_checked(req.entering)?;
    let entering_next = entering_cur + req.primal_step;
    if !Tolerances::pivots_agree(pivot_elem, req.expected_pivot)
        || pivot_elem.abs().total_cmp(&req.pivot_floor.get()).is_le()
        || !req.primal_step.is_finite()
        || !req.dual_step.is_finite()
        || !entering_next.is_finite()
    {
        ws.solve.invalidate_spike();
        return Ok(PivotOutcome::SingularSlot);
    }

    let leaving_col = state
        .basis
        .partition()
        .basic_col(req.leaving)
        .ok_or(Error::DimensionMismatch)?;
    let scale = f64_max(pivot_elem.abs(), req.expected_pivot.abs());
    let drift = (pivot_elem - req.expected_pivot).abs() / scale;
    let basis_outcome = state.basis.pivot_with_floor(
        lp,
        FloorPivot {
            spec: PivotSpec {
                leaving: req.leaving,
                entering: req.entering,
                leaving_status: req.leaving_target.status(),
                residual: drift,
            },
            floor: req.pivot_floor,
            spike_source: req.spike,
        },
        policy,
        &mut ws.solve,
        control,
    )?;
    if matches!(basis_outcome, BasisPivotOutcome::SingularUpdate) {
        return Ok(PivotOutcome::SingularSlot);
    }

    let flip_count = req.flips.len().min(ws.ratio.flips().len());
    for flip in ws.ratio.flips().iter().take(flip_count) {
        state
            .basis
            .set_nonbasic_status(flip.col(), flip.next_status())?;
        state.iterate.add_primal(flip.col(), flip.signed_delta())?;
    }

    ws.ratio.changed_rows_mut().clear();
    if flip_count > 0 {
        for &pos in ws.flip_sol.touched() {
            if pos == req.leaving {
                continue;
            }
            let delta = ws.flip_sol.get(pos).ok_or(Error::DimensionMismatch)?;
            let col = state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            state.iterate.add_primal(col, -delta)?;
            ws.ratio.changed_rows_mut().push(pos);
        }
    }
    if req.primal_step != 0.0 {
        for &pos in ws.alpha.touched() {
            if pos == req.leaving {
                continue;
            }
            let delta = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            let col = state
                .basis
                .partition()
                .basic_col(pos)
                .ok_or(Error::DimensionMismatch)?;
            state.iterate.add_primal(col, -req.primal_step * delta)?;
            if flip_count == 0 || ws.flip_sol.get(pos).is_none() {
                ws.ratio.changed_rows_mut().push(pos);
            }
        }
    }
    state.iterate.set_primal(req.entering, entering_next)?;
    state
        .iterate
        .set_primal(leaving_col, req.leaving_target.value())?;
    ws.ratio.changed_rows_mut().push(req.leaving);

    if req.dual_step != 0.0 {
        state
            .iterate
            .apply_dual_step(&ws.rho, &ws.work_row, req.dual_step)?;
    }
    state.iterate.set_rc(req.entering, 0.0)?;
    state.iterate.set_rc(leaving_col, -req.dual_step)?;

    let refactor = match basis_outcome {
        BasisPivotOutcome::Applied => None,
        BasisPivotOutcome::NeedsRefactor(reason) => Some(reason),
        BasisPivotOutcome::SingularUpdate => return Ok(PivotOutcome::SingularSlot),
    };
    Ok(PivotOutcome::Applied {
        delta: UpdateDelta {
            leaving_pos: req.leaving,
            entering: req.entering,
            pivot_elem,
        },
        refactor,
    })
}
