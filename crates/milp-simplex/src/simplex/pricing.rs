//! Transposed pivot-row pricing (`rho^T [A, -I]`), dual updates, scale-aware tolerances, and
//! column-local cancellation speck filtering.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, i64_to_f64, usize_to_u64};
use milp_exact::dyadic::mul_pow2;

use crate::basis::Status;
use crate::lp::{ScaledLp, ScaledRange};
use crate::simplex::{ColumnView, Iterate};
use crate::types::{
    Col, ColumnKind, Error, LpRow, RunControl, Stage, classify_col, logical_col, structural_col,
};

/// Dirty-index threshold numerator (`3 * changed >= row_count` triggers a full rescan).
pub(super) const DIRTY_RESCAN_NUMERATOR: usize = 3;

/// Relative error limit and strict sign agreement required between `FTRAN` and `BTRAN` pivots.
pub(super) const PIVOT_AGREEMENT_TOL: f64 = 1e-7;

/// Relative roundoff allowance on row/bound tolerances proportional to `|bound|`.
const BOUND_ROUNDOFF: f64 = 1e-12;

/// Returns the effective primal feasibility tolerance scaled by `|bound|`.
#[must_use]
pub(super) fn effective_primal_tol(base_tol: f64, bound: f64) -> f64 {
    base_tol + BOUND_ROUNDOFF * bound.abs()
}

/// Returns the effective dual feasibility tolerance scaled by `1 + |cost|`.
#[must_use]
pub(super) fn effective_dual_tol(base_tol: f64, cost: f64) -> f64 {
    base_tol * (1.0 + cost.abs())
}

/// Returns `true` when `changed * 3 >= row_count` so a full rescan beats incremental updates.
#[must_use]
pub(super) const fn should_full_rescan(changed: usize, row_count: usize) -> bool {
    changed.saturating_mul(DIRTY_RESCAN_NUMERATOR) >= row_count
}

/// Checks whether two computations of a pivot element are finite, share strict sign, and agree
/// within `1e-7` relative error.
#[must_use]
pub(super) fn pivots_agree(a: f64, b: f64) -> bool {
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    if (a * b).total_cmp(&0.0).is_le() {
        return false;
    }
    let scale = f64_max(a.abs(), b.abs());
    (a - b)
        .abs()
        .total_cmp(&(PIVOT_AGREEMENT_TOL * scale))
        .is_le()
}

/// Computes `out = rho^T [A, -I]` over columns admitted by `view`, charging scan operations.
pub(super) fn price_row_transpose(
    lp: &ScaledLp,
    rho: &Scattered<LpRow, f64>,
    out: &mut Scattered<Col, f64>,
    view: ColumnView<'_>,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    out.clear();
    let var_count = lp.var_count();
    let mut visited = rho.touched_count();
    for &row in rho.touched() {
        let mult = rho.get(row).ok_or(Error::DimensionMismatch)?;
        if mult == 0.0 {
            continue;
        }
        let (cols, vals) = lp.row(row).ok_or(Error::DimensionMismatch)?;
        visited = visited.saturating_add(cols.len());
        for (&lp_col, &entry) in cols.iter().zip(vals) {
            let col = structural_col(lp_col);
            if !view.admits(col) {
                continue;
            }
            out.accumulate(col, mult * entry, |acc, delta| acc + delta)?;
        }
        let logical = logical_col(var_count, row)?;
        if view.admits(logical) {
            out.set(logical, -mult)?;
        }
    }
    let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
    Ok(())
}

/// Applies `dual[r] += step * rho[r]` and `reduced_costs[c] -= step * row_vals[c]`.
pub(super) fn apply_dual_step(
    iterate: &mut Iterate,
    rho: &Scattered<LpRow, f64>,
    row_vals: &Scattered<Col, f64>,
    step: f64,
) -> Result<(), Error> {
    if step == 0.0 {
        return Ok(());
    }
    for &row in rho.touched() {
        let delta = rho.get(row).ok_or(Error::DimensionMismatch)?;
        *iterate.dual.get_mut(row).ok_or(Error::DimensionMismatch)? += step * delta;
    }
    for &col in row_vals.touched() {
        let delta = row_vals.get(col).ok_or(Error::DimensionMismatch)?;
        *iterate
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? -= step * delta;
    }
    Ok(())
}

/// Distinguishes genuine pivot-row entries from cancellation roundoff specks via a column-local
/// magnitude test (`|rho^T A_j| > zero_tol * sum(|rho_r * A_{r,j}|)`).
#[must_use]
pub(super) fn is_genuine_row_entry(
    lp: &ScaledLp,
    rho: &Scattered<LpRow, f64>,
    col: Col,
    abs_oriented: f64,
    zero_tol: f64,
) -> bool {
    let Some(kind) = classify_col(lp.var_count(), lp.row_count(), col) else {
        return false;
    };
    let lp_col = match kind {
        ColumnKind::Logical(_) => return true,
        ColumnKind::Structural(c) => c,
    };
    let Some((rows, vals)) = lp.col(lp_col) else {
        return false;
    };
    let mut sum_abs = 0.0_f64;
    for (&row, &val) in rows.iter().zip(vals) {
        if let Some(mult) = rho.get(row) {
            sum_abs += (mult * val).abs();
        }
    }
    sum_abs.is_finite()
        && sum_abs.total_cmp(&0.0).is_gt()
        && abs_oriented.total_cmp(&(zero_tol * sum_abs)).is_gt()
}

/// Finite resting value for a nonbasic column under `range` (free/superbasic rest at `0.0`).
pub(super) fn resting_value(range: ScaledRange, status: Status) -> Result<f64, Error> {
    let val = match status {
        Status::AtLower | Status::Fixed => {
            if range.is_lower_finite() {
                Some(range.lower())
            } else {
                None
            }
        }
        Status::AtUpper => {
            if range.is_upper_finite() {
                Some(range.upper())
            } else {
                None
            }
        }
        Status::Free | Status::SuperBasic => Some(0.0),
        Status::Basic(_) => None,
    };
    val.ok_or(Error::NumericalFailure {
        stage: Stage::Solve,
    })
}

/// Chooses a dual-feasible nonbasic status matching `rc`, preserving `current` when already valid.
#[must_use]
pub(super) fn place_nonbasic_status(
    range: ScaledRange,
    current: Status,
    rc: f64,
    tol: f64,
) -> Status {
    match (range.is_lower_finite(), range.is_upper_finite()) {
        _ if range.is_fixed() => Status::Fixed,
        (true, true) => {
            let keep = matches!(current, Status::AtLower | Status::AtUpper);
            if keep && rc.abs().total_cmp(&tol).is_le() {
                current
            } else if rc.total_cmp(&0.0).is_lt() {
                Status::AtUpper
            } else {
                Status::AtLower
            }
        }
        (true, false) => Status::AtLower,
        (false, true) => Status::AtUpper,
        (false, false) => Status::Free,
    }
}

/// Returns `Some(upper - lower)` when both endpoints of `range` are finite.
#[must_use]
pub(super) fn range_width(range: ScaledRange) -> Option<f64> {
    if range.is_lower_finite() && range.is_upper_finite() {
        Some(range.upper() - range.lower())
    } else {
        None
    }
}

/// Converts a scaled Lagrangian lower bound to a conservative unscaled lower bound, subtracting
/// a rounding margin covering both `min_obj_offset` conversion and addition.
#[must_use]
pub(super) fn unscale_safe_min_lower_bound(
    lb: f64,
    cost_exp: i8,
    min_obj_offset: i64,
) -> Option<f64> {
    let scaled = mul_pow2(lb, -i32::from(cost_exp));
    let offset = i64_to_f64(min_obj_offset);
    let safe = (scaled + offset) - BOUND_ROUNDOFF * (offset.abs() + scaled.abs());
    safe.is_finite().then_some(safe)
}

/// Reads one endpoint of `range` (`±inf` if unbounded).
#[must_use]
pub(super) const fn endpoint_value(range: ScaledRange, side: BoundSide) -> f64 {
    match side {
        BoundSide::Lower => range.lower(),
        BoundSide::Upper => range.upper(),
    }
}
