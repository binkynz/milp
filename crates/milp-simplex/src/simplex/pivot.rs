//! Transactional simplex pivot execution combining sign-checked `1e-7` pivot agreement,
//! BFRT bound flips, Forrest-Tomlin basis update, sparse primal step, and dual/reduced-cost step.

use milp_core::domain::BoundSide;
use milp_core::util::f64_max;

use super::pricing::{apply_dual_step, pivots_agree};
use crate::basis::{
    FloorPivot, PivotOutcome as BasisPivotOutcome, PivotSpec, RefactorReason, Status,
};
use crate::lp::ScaledLp;
use crate::simplex::{EngineState, SimplexWorkspace};
use crate::types::{Col, Error, Policy, Position, RunControl};

/// Full description of one proposed transactional basis exchange.
///
/// Bound flips to execute are read from `ws.ratio.flips[..flip_count]`.
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
pub(crate) struct PivotRequest {
    /// Basis slot being vacated.
    pub(crate) leaving: Position,
    /// Nonbasic column entering the basis at `leaving`.
    pub(crate) entering: Col,
    /// Nonbasic status assigned to the leaving column.
    pub(crate) leaving_status: Status,
    /// Finite primal value assigned to the leaving column.
    pub(crate) leaving_bound: f64,
    /// Primal step applied to the entering column (`x_B -= primal_step * alpha`).
    pub(crate) primal_step: f64,
    /// Dual step applied along `rho` and `work_row`.
    pub(crate) dual_step: f64,
    /// Number of BFRT flips present in `ws.ratio.flips[..flip_count]`.
    pub(crate) flip_count: usize,
    /// Expected pivot element computed from the opposite solve (`BTRAN` vs `FTRAN`).
    pub(crate) expected_pivot: f64,
    /// Strict lower bound on `|pivot_elem|` required for this exchange (`policy.pivot_tol()`
    /// unless a validated dual retry relaxed the floor).
    pub(crate) pivot_floor: f64,
    /// One-shot authorization to consume `ws.solve.cached_spike` from an immediately preceding
    /// `ftran_for_pivot` on this same basis.
    pub(crate) use_cached_spike: bool,
}

/// Summary of an applied transactional pivot (changed rows are stored in `ws.ratio.changed_rows()`).
#[derive(Clone, Copy, Debug)]
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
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
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
pub(crate) enum PivotOutcome {
    /// Pivot applied cleanly; `refactor` is `Some` when the basis requests refactorization.
    Applied {
        /// Applied pivot metadata.
        delta: UpdateDelta,
        /// Optional refactor trigger emitted by the basis update.
        refactor: Option<RefactorReason>,
    },
    /// Pivot rejected or eta update was singular; basis and iterate were left unchanged.
    SingularSlot(Position),
}

/// Executes one transactional pivot against `state` using pre-solved `ws.alpha`, `ws.rho`,
/// `ws.work_row`, and (when `flip_count > 0`) `ws.flip_sol`.
/// # Errors
/// Returns [`Error::DimensionMismatch`], [`Error::InvalidModel`], [`Error::Capacity`], or
/// [`Error::LimitReached`] on structural or budget failures.
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
pub(crate) fn apply_pivot_tx(
    lp: &ScaledLp,
    state: &mut EngineState,
    ws: &mut SimplexWorkspace,
    req: PivotRequest,
    policy: &Policy,
    control: &mut RunControl<'_>,
) -> Result<PivotOutcome, Error> {
    let pivot_elem = ws.alpha.get(req.leaving).ok_or(Error::DimensionMismatch)?;
    if !pivots_agree(pivot_elem, req.expected_pivot)
        || !req.pivot_floor.is_finite()
        || req.pivot_floor.total_cmp(&0.0).is_le()
        || pivot_elem.abs().total_cmp(&req.pivot_floor).is_le()
        || !req.primal_step.is_finite()
        || !req.dual_step.is_finite()
    {
        ws.solve.invalidate_spike();
        return Ok(PivotOutcome::SingularSlot(req.leaving));
    }

    let entering_cur = state
        .iterate
        .primal
        .get(req.entering)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    let entering_next = entering_cur + req.primal_step;
    if !entering_next.is_finite() {
        ws.solve.invalidate_spike();
        return Ok(PivotOutcome::SingularSlot(req.leaving));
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
                leaving_status: req.leaving_status,
                residual: drift,
            },
            floor: req.pivot_floor,
            use_cached_spike: req.use_cached_spike,
        },
        policy,
        &mut ws.solve,
        control,
    )?;
    if matches!(basis_outcome, BasisPivotOutcome::SingularUpdate) {
        return Ok(PivotOutcome::SingularSlot(req.leaving));
    }

    let flip_count = req.flip_count.min(ws.ratio.flips().len());
    for &(col, target, width) in ws.ratio.flips().iter().take(flip_count) {
        let next_status = match target {
            BoundSide::Lower => Status::AtLower,
            BoundSide::Upper => Status::AtUpper,
        };
        let delta = match target {
            BoundSide::Upper => width,
            BoundSide::Lower => -width,
        };
        state.basis.set_nonbasic_status(col, next_status)?;
        let slot = state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)?;
        *slot += delta;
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
            *state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? -= delta;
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
            *state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? -= req.primal_step * delta;
            if flip_count == 0 || ws.flip_sol.get(pos).is_none() {
                ws.ratio.changed_rows_mut().push(pos);
            }
        }
    }
    *state
        .iterate
        .primal
        .get_mut(req.entering)
        .ok_or(Error::DimensionMismatch)? = entering_next;
    *state
        .iterate
        .primal
        .get_mut(leaving_col)
        .ok_or(Error::DimensionMismatch)? = req.leaving_bound;
    ws.ratio.changed_rows_mut().push(req.leaving);

    if req.dual_step != 0.0 {
        apply_dual_step(&mut state.iterate, &ws.rho, &ws.work_row, req.dual_step)?;
    }
    *state
        .iterate
        .reduced_costs
        .get_mut(req.entering)
        .ok_or(Error::DimensionMismatch)? = 0.0;
    *state
        .iterate
        .reduced_costs
        .get_mut(leaving_col)
        .ok_or(Error::DimensionMismatch)? = -req.dual_step;

    let refactor = match basis_outcome {
        BasisPivotOutcome::Applied => None,
        BasisPivotOutcome::NeedsRefactor(reason) => Some(reason),
        BasisPivotOutcome::SingularUpdate => return Ok(PivotOutcome::SingularSlot(req.leaving)),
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
