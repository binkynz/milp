//! Dual simplex auxiliary Phase-I box bounds, leaving-row inspection, nonbasic placement,
//! and sparse Farkas dual-ray hint reconstruction.

use milp_core::sparse::Scattered;
use milp_core::util::f64_max;

use super::pricing::{effective_dual_tol, effective_primal_tol, place_nonbasic_status};
use crate::basis::Status;
use crate::lp::{ScaledLp, ScaledRange};
use crate::simplex::{ColumnView, EngineState};
use crate::types::{Col, ColumnKind, Error, LpCol, LpRow, Position, Stage, classify_col};

/// Active phase of dual simplex encoding Phase-I box bounds vs Phase-II cost norm.
#[derive(Clone, Copy, Debug)]
pub(super) enum DualPhase {
    /// Phase I using auxiliary recession box bounds.
    PhaseOne(BoxBounds),
    /// Phase II using real working bounds and cached objective norm `||c||_inf`.
    PhaseTwo { cost_norm: f64 },
}

impl DualPhase {
    /// Constructs Phase II caching `||c||_inf` from `lp`.
    #[must_use]
    pub(super) fn phase_two(lp: &ScaledLp) -> Self {
        Self::PhaseTwo {
            cost_norm: lp.min_costs().norm_inf(),
        }
    }

    /// Returns `Some(boxes)` during Phase I or `None` during Phase II.
    #[must_use]
    pub(super) const fn aux_bounds(self) -> Option<BoxBounds> {
        match self {
            Self::PhaseOne(boxes) => Some(boxes),
            Self::PhaseTwo { .. } => None,
        }
    }

    /// Returns `true` during Phase I.
    #[must_use]
    pub(super) const fn is_phase_one(self) -> bool {
        matches!(self, Self::PhaseOne(_))
    }

    /// Cached objective norm in Phase II, or computed from `lp` on rare Phase-I stall paths.
    #[must_use]
    pub(super) fn cost_norm(self, lp: &ScaledLp) -> f64 {
        match self {
            Self::PhaseTwo { cost_norm } => cost_norm,
            Self::PhaseOne(_) => lp.min_costs().norm_inf(),
        }
    }
}

/// Auxiliary Phase-I box bounds derived in O(1) from each column's working interval.
#[derive(Clone, Copy, Debug)]
pub(super) struct BoxBounds {
    free: f64,
    one_sided: f64,
}

impl BoxBounds {
    /// Standard recession boxes encouraging free columns into the basis.
    pub(super) const RECESSION: Self = Self {
        free: 1000.0,
        one_sided: 1.0,
    };

    /// Relaxes `range` to its finite Phase-I box.
    pub(super) fn relax(self, range: ScaledRange) -> Result<ScaledRange, Error> {
        let (lo, hi) = match (range.is_lower_finite(), range.is_upper_finite()) {
            (true, true) => (0.0, 0.0),
            (true, false) => (0.0, self.one_sided),
            (false, true) => (-self.one_sided, 0.0),
            (false, false) => (-self.free, self.free),
        };
        ScaledRange::new(lo, hi)
    }
}

/// Selected primal-infeasible basic row leaving the basis in one dual simplex pivot.
#[derive(Clone, Copy, Debug)]
pub(super) struct LeavingRow {
    /// Basis slot index.
    pub(super) position: Position,
    /// Basic extended column currently occupying `position`.
    pub(super) col: Col,
    /// Violated bound endpoint (`lower` or `upper`).
    pub(super) bound: f64,
    /// Signed violation `x - bound` (`< 0` below lower, `> 0` above upper).
    pub(super) excess: f64,
    /// Effective primal feasibility tolerance at `bound`.
    pub(super) tol: f64,
}

impl LeavingRow {
    /// Sign of the violation (`+1.0` above upper bound, `-1.0` below lower bound).
    #[must_use]
    pub(super) fn direction(self) -> f64 {
        if self.excess.total_cmp(&0.0).is_gt() {
            1.0
        } else {
            -1.0
        }
    }

    /// Leaving nonbasic status assigned after the column exits the basis.
    #[must_use]
    pub(super) fn leaving_status(self, range: ScaledRange) -> Status {
        if range.is_fixed() {
            Status::Fixed
        } else if self.excess.total_cmp(&0.0).is_gt() {
            Status::AtUpper
        } else {
            Status::AtLower
        }
    }
}

/// Active range lookup respecting optional Phase-I box bounds.
pub(super) fn active_range(
    lp: &ScaledLp,
    aux_bounds: Option<BoxBounds>,
    col: Col,
) -> Result<ScaledRange, Error> {
    let raw = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
    match aux_bounds {
        Some(boxes) => boxes.relax(raw),
        None => Ok(raw),
    }
}

/// Inspects basic slot `position` and returns a [`LeavingRow`] if its primal value violates
/// either active bound past tolerance.
pub(super) fn inspect_leaving_row(
    lp: &ScaledLp,
    state: &EngineState,
    aux_bounds: Option<BoxBounds>,
    position: Position,
    base_primal_tol: f64,
) -> Result<Option<LeavingRow>, Error> {
    let col = state
        .basis
        .partition()
        .basic_col(position)
        .ok_or(Error::DimensionMismatch)?;
    let x = state
        .iterate
        .primal
        .get(col)
        .copied()
        .ok_or(Error::DimensionMismatch)?;
    if !x.is_finite() {
        return Err(Error::NumericalFailure {
            stage: Stage::Solve,
        });
    }
    let range = active_range(lp, aux_bounds, col)?;
    if range.is_lower_finite() {
        let lo = range.lower();
        let excess = x - lo;
        if !excess.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let tol = effective_primal_tol(base_primal_tol, lo);
        if (lo - x).total_cmp(&tol).is_gt() {
            return Ok(Some(LeavingRow {
                position,
                col,
                bound: lo,
                excess,
                tol,
            }));
        }
    }
    if range.is_upper_finite() {
        let hi = range.upper();
        let excess = x - hi;
        if !excess.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let tol = effective_primal_tol(base_primal_tol, hi);
        if excess.total_cmp(&tol).is_gt() {
            return Ok(Some(LeavingRow {
                position,
                col,
                bound: hi,
                excess,
                tol,
            }));
        }
    }
    Ok(None)
}

/// Returns `true` when every admitted nonbasic column has a dual-feasible resting status under
/// the real working bounds (without mutating statuses).
pub(super) fn is_real_dual_feasible(
    lp: &ScaledLp,
    state: &EngineState,
    col_view: ColumnView<'_>,
    base_dual_tol: f64,
) -> Result<bool, Error> {
    for (col, &status) in state.basis.partition().col_status().iter() {
        if status.is_basic() || !col_view.admits(col) {
            continue;
        }
        let rc = state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        let tol = effective_dual_tol(base_dual_tol, cost);
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let resting = place_nonbasic_status(range, status, rc, tol);
        if resting.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Places every admitted nonbasic column at a dual-feasible resting bound under the active
/// range (real working bounds or Phase-I box bounds). Returns `false` if any column remains
/// dual-infeasible.
pub(super) fn place_nonbasics(
    lp: &ScaledLp,
    state: &mut EngineState,
    aux_bounds: Option<BoxBounds>,
    col_view: ColumnView<'_>,
    base_dual_tol: f64,
) -> Result<bool, Error> {
    let mut feasible = true;
    let col_count = state.basis.partition().col_count();
    for idx in 0..col_count {
        let col = Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            continue;
        }
        let range = active_range(lp, aux_bounds, col)?;
        if !col_view.admits(col) {
            let val = super::pricing::resting_value(range, status)?;
            *state
                .iterate
                .primal
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = val;
            continue;
        }
        let rc = state
            .iterate
            .reduced_costs
            .get(col)
            .copied()
            .ok_or(Error::DimensionMismatch)?;
        if !rc.is_finite() {
            return Err(Error::NumericalFailure {
                stage: Stage::Solve,
            });
        }
        let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
        let tol = effective_dual_tol(base_dual_tol, cost);
        let target = place_nonbasic_status(range, status, rc, tol);
        if target.dual_violation(rc, tol).total_cmp(&0.0).is_gt() {
            feasible = false;
        }
        state.basis.set_nonbasic_status(col, target)?;
        let val = super::pricing::resting_value(range, target)?;
        *state
            .iterate
            .primal
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = val;
    }
    Ok(feasible)
}

/// Restores nonbasic columns whose Phase-I box status is invalid under real working bounds
/// (including `Fixed` on non-fixed intervals, `Free` on bounded intervals, and `SuperBasic`)
/// without mutating primal values. Downstream callers requiring `(status, primal)` agreement must
/// resync nonbasic primals (as `solve_primal` does on entry).
pub(super) fn normalize_nonbasic_statuses(
    lp: &ScaledLp,
    state: &mut EngineState,
) -> Result<(), Error> {
    let col_count = state.basis.partition().col_count();
    for idx in 0..col_count {
        let col = Col::new(u32::try_from(idx).map_err(|_| Error::DimensionMismatch)?);
        let status = state
            .basis
            .partition()
            .status(col)
            .ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            continue;
        }
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let next = status.sanitize_nonbasic(range);
        if next != status {
            state.basis.set_nonbasic_status(col, next)?;
        }
    }
    Ok(())
}

/// Checks whether a Phase-I optimal zero-violation iterate yields a valid dual Farkas ray hint
/// from the oriented `BTRAN` vector `rho` (returning `None` if uncertified or zero).
pub(super) fn build_farkas_hint(
    rho: &Scattered<LpRow, f64>,
    leaving_dir: f64,
    zero_tol: f64,
) -> Option<Vec<(LpRow, f64)>> {
    let mut norm = 0.0_f64;
    for &row in rho.touched() {
        let val = rho.get(row)?;
        if !val.is_finite() {
            return None;
        }
        norm = f64_max(norm, val.abs());
    }
    if norm.total_cmp(&zero_tol).is_le() {
        return None;
    }
    let scale = leaving_dir / norm;
    let mut ray = Vec::with_capacity(rho.touched_count());
    for &row in rho.touched() {
        let val = rho.get(row)? * scale;
        if val.abs().total_cmp(&zero_tol).is_gt() {
            ray.push((row, val));
        }
    }
    ray.sort_unstable_by_key(|&(row, _)| row);
    if ray.is_empty() { None } else { Some(ray) }
}

/// Builds a sparse normalized primal recession-ray hint from a box-phase iterate if its
/// minimization objective rate `c_min^T x` is strictly negative.
pub(super) fn build_recession_ray_hint(
    lp: &ScaledLp,
    state: &EngineState,
    snap_tol: f64,
) -> Option<Vec<(LpCol, f64)>> {
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let mut rate = 0.0_f64;
    let mut norm = 0.0_f64;
    let mut ray = Vec::new();
    for col_idx in 0..var_count {
        let raw = u32::try_from(col_idx).ok()?;
        let col = Col::new(raw);
        let Some(ColumnKind::Structural(lp_col)) = classify_col(var_count, row_count, col) else {
            return None;
        };
        let val = state.iterate.primal.get(col).copied()?;
        if !val.is_finite() {
            return None;
        }
        if val.abs().total_cmp(&snap_tol).is_le() {
            continue;
        }
        rate += lp.min_cost(col)? * val;
        norm = f64_max(norm, val.abs());
        ray.push((lp_col, val));
    }
    if !rate.is_finite() || rate.total_cmp(&0.0).is_ge() || norm.total_cmp(&snap_tol).is_le() {
        return None;
    }
    for (_, val) in &mut ray {
        *val /= norm;
    }
    (!ray.is_empty()).then_some(ray)
}

/// Evaluates the objective cutoff using a safe Lagrangian lower bound when unshifted, fresh,
/// unmasked, and dual-feasible. Returns `Ok(Some(stop))` when cutoff triggers.
pub(super) fn try_dual_cutoff(
    ctx: crate::simplex::SolveContext<'_>,
    state: &EngineState,
    dual_tol: f64,
    control: &mut crate::types::RunControl<'_>,
) -> Result<Option<crate::types::StopKind>, Error> {
    if !matches!(ctx.col_view, ColumnView::All)
        || control.limits().cutoff().is_none()
        || !is_real_dual_feasible(ctx.lp, state, ctx.col_view, dual_tol)?
    {
        return Ok(None);
    }
    let Some(lb) = state
        .iterate
        .safe_dual_lower_bound(ctx.lp, state.basis.partition(), dual_tol)
    else {
        return Ok(None);
    };
    let Some(unscaled) = super::pricing::unscale_safe_min_lower_bound(
        lb,
        ctx.cost_exp,
        ctx.view.min_obj_offset().get(),
    ) else {
        return Ok(None);
    };
    if control.check_min_cutoff(unscaled).is_err() {
        Ok(Some(
            control
                .stop_reason()
                .unwrap_or(crate::types::StopKind::Cutoff),
        ))
    } else {
        Ok(None)
    }
}
