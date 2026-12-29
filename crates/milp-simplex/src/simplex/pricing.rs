//! Transposed pivot-row pricing (`rho^T [A, -I]`), dual updates, scale-aware tolerances, and
//! column-local cancellation speck filtering.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::domain::BoundSide;
use milp_core::sparse::Scattered;
use milp_core::util::{f64_max, f64_min, i64_to_f64, usize_to_u64};
use milp_exact::dyadic::mul_pow2;

use crate::basis::{Partition, Status};
use crate::lp::{ScaledLp, ScaledRange};
use crate::simplex::Iterate;
use crate::types::{
    Col, ColumnKind, Error, LpRow, RunControl, Stage, classify_col, structural_col,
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

/// Computes `out = rho^T [A, -I]` using a flat 4-way unrolled accumulation loop with slice
/// lengths validated once upfront, charging scan operations.
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
pub(crate) fn price_row_transpose(
    lp: &ScaledLp,
    rho: &Scattered<LpRow, f64>,
    out: &mut Scattered<Col, f64>,
    control: &mut RunControl<'_>,
) -> Result<(), Error> {
    out.clear();
    let var_count = lp.var_count();
    let row_count = lp.row_count();
    let total_cols = var_count
        .checked_add(row_count)
        .ok_or(Error::DimensionMismatch)?;
    let var_u32 = u32::try_from(var_count).map_err(|_| Error::DimensionMismatch)?;
    if milp_core::util::u32_to_usize(rho.len()) != row_count
        || milp_core::util::u32_to_usize(out.len()) < total_cols
    {
        return Err(Error::DimensionMismatch);
    }
    let mut visited = rho.touched_count();
    for &row in rho.touched() {
        let Some(mult) = rho.get(row) else {
            return Err(Error::DimensionMismatch);
        };
        if mult == 0.0 {
            continue;
        }
        let Some((cols, vals)) = lp.row(row) else {
            return Err(Error::DimensionMismatch);
        };
        let len = cols.len();
        if vals.len() != len {
            return Err(Error::DimensionMismatch);
        }
        visited = visited.saturating_add(len);
        let mut c_chunks = cols.chunks_exact(4);
        let mut v_chunks = vals.chunks_exact(4);
        for (cc, vc) in c_chunks.by_ref().zip(v_chunks.by_ref()) {
            if let ([c0, c1, c2, c3], [v0, v1, v2, v3]) = (cc, vc) {
                out.accumulate(structural_col(*c0), mult * *v0, |a, d| a + d)?;
                out.accumulate(structural_col(*c1), mult * *v1, |a, d| a + d)?;
                out.accumulate(structural_col(*c2), mult * *v2, |a, d| a + d)?;
                out.accumulate(structural_col(*c3), mult * *v3, |a, d| a + d)?;
            }
        }
        for (&lp_col, &entry) in c_chunks.remainder().iter().zip(v_chunks.remainder()) {
            out.accumulate(structural_col(lp_col), mult * entry, |a, d| a + d)?;
        }
        out.set(Col::new(var_u32.saturating_add(row.get())), -mult)?;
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
#[expect(
    clippy::redundant_pub_crate,
    reason = "shared within crate with rank-4 crossover"
)]
pub(crate) fn resting_value(range: ScaledRange, status: Status) -> Result<f64, Error> {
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

impl Iterate {
    /// Conservative Lagrangian lower bound for cutoff checks when dual-feasible.
    ///
    /// Returns `None` if basic dual residuals exceed `dual_tol`, if any variable has a
    /// sign-violating reduced cost (including cancellation error) on an unbounded side,
    /// or if any term is non-finite.
    #[must_use]
    pub(super) fn safe_dual_lower_bound(
        &self,
        lp: &ScaledLp,
        partition: &Partition,
        dual_tol: f64,
    ) -> Option<f64> {
        let dual_res = self.max_dual_residual(lp, partition);
        if !dual_res.is_finite() || dual_res.total_cmp(&dual_tol).is_gt() {
            return None;
        }
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut lb = 0.0_f64;
        let mut mag_sum = 1.0_f64;
        for (col, &status) in partition.col_status().iter() {
            let range = lp.col_bounds(col)?;
            let (rc, abs_sum, nnz) = match classify_col(var_count, row_count, col)? {
                ColumnKind::Structural(lp_col) => {
                    let cost = lp.min_cost(col)?;
                    let (rows, vals) = lp.col(lp_col)?;
                    let mut val = cost;
                    let mut sum = cost.abs();
                    for (&row, &a) in rows.iter().zip(vals) {
                        let prod = a * (*self.dual.get(row)?);
                        val -= prod;
                        sum += prod.abs();
                    }
                    let rc = if status.is_basic() {
                        val
                    } else {
                        *self.reduced_costs.get(col)?
                    };
                    (rc, f64_max(sum, rc.abs()), rows.len())
                }
                ColumnKind::Logical(row) => {
                    let y = *self.dual.get(row)?;
                    let rc = if status.is_basic() {
                        y
                    } else {
                        *self.reduced_costs.get(col)?
                    };
                    (rc, f64_max(y.abs(), rc.abs()), 1)
                }
            };
            if !rc.is_finite() || !abs_sum.is_finite() {
                return None;
            }
            let factor = f64_max(
                1e-12,
                f64::from(u32::try_from(nnz.saturating_add(2)).ok()?) * f64::EPSILON,
            );
            let rc_err = factor * abs_sum;
            if rc == 0.0 && rc_err == 0.0 {
                continue;
            }
            let r_lo = rc - rc_err;
            let r_hi = rc + rc_err;
            if !(r_lo.is_finite() && r_hi.is_finite()) {
                return None;
            }
            let (term, abs_term) = if range.is_fixed() {
                let bound = range.lower();
                let (c0, c1) = (r_lo * bound, r_hi * bound);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else if range.is_lower_finite() && range.is_upper_finite() {
                let (lo, hi) = (range.lower(), range.upper());
                let (c0, c1, c2, c3) = (r_lo * lo, r_lo * hi, r_hi * lo, r_hi * hi);
                (
                    f64_min(f64_min(c0, c1), f64_min(c2, c3)),
                    f64_max(f64_max(c0.abs(), c1.abs()), f64_max(c2.abs(), c3.abs())),
                )
            } else if range.is_lower_finite() {
                if r_lo.total_cmp(&0.0).is_le() {
                    return None;
                }
                let lo = range.lower();
                let (c0, c1) = (r_lo * lo, r_hi * lo);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else if range.is_upper_finite() {
                if r_hi.total_cmp(&0.0).is_ge() {
                    return None;
                }
                let hi = range.upper();
                let (c0, c1) = (r_lo * hi, r_hi * hi);
                (f64_min(c0, c1), f64_max(c0.abs(), c1.abs()))
            } else {
                return None;
            };
            if !(term.is_finite() && abs_term.is_finite()) {
                return None;
            }
            lb += term;
            mag_sum += abs_term;
        }
        let safe = lb - 1e-10 * mag_sum;
        safe.is_finite().then_some(safe)
    }
}
