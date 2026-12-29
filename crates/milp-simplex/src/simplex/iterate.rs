//! Scaled primal, dual, and reduced-cost iterate vectors and residual/objective evaluators.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::units::Peak;
use milp_core::util::{f64_max, f64_min, usize_to_u64};

use super::SimplexWorkspace;
use super::pricing::resting_value;
use crate::basis::{Basis, Partition, Status};
use crate::lp::ScaledLp;
use crate::types::{
    Col, ColumnKind, Error, LpCol, LpRow, Policy, RunControl, Stage, classify_col, logical_col,
    structural_col,
};

/// Scaled floating-point primal, dual, and reduced-cost iterate vectors.
#[derive(Clone, Debug)]
pub struct Iterate {
    /// Primal values for all extended columns (structural followed by logical).
    pub primal: IndexVec<Col, f64>,
    /// Dual row multipliers corresponding to the active basis (`B^T y = c_B`).
    pub dual: IndexVec<LpRow, f64>,
    /// Reduced costs for all extended columns (`c - [A, -I]^T y`).
    pub reduced_costs: IndexVec<Col, f64>,
}

impl Iterate {
    /// Allocates zero-initialized iterate vectors sized for `(var_count, row_count)`.
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count + row_count` overflows `u32`.
    pub fn new(var_count: usize, row_count: usize) -> Result<Self, Error> {
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        Ok(Self {
            primal: IndexVec::try_constant(total, 0.0)?,
            dual: IndexVec::try_constant(row_count, 0.0)?,
            reduced_costs: IndexVec::try_constant(total, 0.0)?,
        })
    }

    /// Synchronizes one nonbasic column's primal value with its scaled resting bound.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::NumericalFailure`] if `col` lacks a
    /// finite resting bound for its nonbasic status.
    pub fn sync_nonbasic(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        col: Col,
    ) -> Result<(), Error> {
        let status = partition.status(col).ok_or(Error::DimensionMismatch)?;
        if status.is_basic() {
            return Ok(());
        }
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let value = resting_value(range, status)?;
        *self.primal.get_mut(col).ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    /// Synchronizes every nonbasic column's primal value with its scaled resting bound.
    /// # Errors
    /// Propagates errors from [`Self::sync_nonbasic`].
    pub fn sync_all_nonbasic(&mut self, lp: &ScaledLp, partition: &Partition) -> Result<(), Error> {
        for (col, &status) in partition.col_status().iter() {
            if status.is_nonbasic() {
                self.sync_nonbasic(lp, partition, col)?;
            }
        }
        Ok(())
    }

    /// Recomputes basic primal values from the current nonbasic values via one `FTRAN`.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub fn recompute_primal(
        &mut self,
        lp: &ScaledLp,
        basis: &Basis,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let row_u32 = lp.row_count_u32();
        ws.ensure_dims(row_u32, lp.bounds().len())?;

        let partition = basis.partition();
        ws.work_col.clear();
        let mut visited = 0_usize;
        for (col, &status) in partition.col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let x = self
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if !x.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if x == 0.0 {
                continue;
            }
            match classify_col(var_count, row_count, col).ok_or(Error::DimensionMismatch)? {
                ColumnKind::Structural(lp_col) => {
                    let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                    visited = visited.saturating_add(rows.len());
                    for (&row, &val) in rows.iter().zip(vals) {
                        ws.work_col
                            .accumulate(row, -val * x, |acc, delta| acc + delta)?;
                    }
                }
                ColumnKind::Logical(row) => {
                    visited = visited.saturating_add(1);
                    ws.work_col.accumulate(row, x, |acc, delta| acc + delta)?;
                }
            }
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));

        basis.ftran_with(&ws.work_col, &mut ws.alpha, policy, &mut ws.solve, control)?;
        for (pos, &col) in partition.basic_cols().iter() {
            let val = ws.alpha.get(pos).ok_or(Error::DimensionMismatch)?;
            if !val.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            *self.primal.get_mut(col).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    /// Recomputes dual multipliers (`B^T y = c_B`) via one `BTRAN` and refreshes reduced costs.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub fn recompute_duals(
        &mut self,
        lp: &ScaledLp,
        basis: &Basis,
        ws: &mut SimplexWorkspace,
        policy: &Policy,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let row_u32 = lp.row_count_u32();
        let row_count = lp.row_count();
        ws.ensure_dims(row_u32, lp.bounds().len())?;

        let partition = basis.partition();
        ws.unit.clear();
        for (pos, &col) in partition.basic_cols().iter() {
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            if cost != 0.0 {
                ws.unit.set(pos, cost)?;
            }
        }
        basis.btran_with(&ws.unit, &mut ws.rho, policy, &mut ws.solve, control)?;

        for row_idx in 0..row_count {
            let row = LpRow::new(u32::try_from(row_idx).map_err(|_| Error::DimensionMismatch)?);
            let y = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            if !y.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            *self.dual.get_mut(row).ok_or(Error::DimensionMismatch)? = y;
        }

        let var_count = lp.var_count();
        let mut visited = 0_usize;
        for col_idx in 0..var_count {
            let raw = u32::try_from(col_idx).map_err(|_| Error::DimensionMismatch)?;
            let lp_col = LpCol::new(raw);
            let col = structural_col(lp_col);
            let rc = if partition.is_basic(col) {
                0.0
            } else {
                let mut acc = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
                let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                visited = visited.saturating_add(rows.len());
                for (&row, &val) in rows.iter().zip(vals) {
                    let y = self
                        .dual
                        .get(row)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    acc -= y * val;
                }
                acc
            };
            *self
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = rc;
        }
        for row_idx in 0..row_count {
            let row = LpRow::new(u32::try_from(row_idx).map_err(|_| Error::DimensionMismatch)?);
            let col = logical_col(var_count, row)?;
            let rc = if partition.is_basic(col) {
                0.0
            } else {
                self.dual
                    .get(row)
                    .copied()
                    .ok_or(Error::DimensionMismatch)?
            };
            *self
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = rc;
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
        Ok(())
    }

    /// Maximum absolute primal row activity residual `||A x - s||_inf` in scaled space.
    #[must_use]
    pub fn max_primal_residual(&self, lp: &ScaledLp) -> f64 {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut peak = Peak::ZERO;
        for row_idx in 0..row_count {
            let Ok(raw) = u32::try_from(row_idx) else {
                return f64::NAN;
            };
            let row = LpRow::new(raw);
            let Some((cols, vals)) = lp.row(row) else {
                return f64::NAN;
            };
            let Ok(log_col) = logical_col(var_count, row) else {
                return f64::NAN;
            };
            let Some(&slack) = self.primal.get(log_col) else {
                return f64::NAN;
            };
            let mut res = -slack;
            for (&lp_col, &val) in cols.iter().zip(vals) {
                let Some(&x) = self.primal.get(structural_col(lp_col)) else {
                    return f64::NAN;
                };
                res += val * x;
            }
            if !res.is_finite() {
                return f64::NAN;
            }
            peak.raise(res.abs());
        }
        peak.get()
    }

    /// Maximum absolute dual residual on basic columns `|c_B - [A, -I]_B^T y|`.
    #[must_use]
    pub fn max_dual_residual(&self, lp: &ScaledLp, partition: &Partition) -> f64 {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut peak = Peak::ZERO;
        for (_, &col) in partition.basic_cols().iter() {
            let Some(kind) = classify_col(var_count, row_count, col) else {
                return f64::NAN;
            };
            let res = match kind {
                ColumnKind::Structural(lp_col) => {
                    let Some(mut rc) = lp.min_cost(col) else {
                        return f64::NAN;
                    };
                    let Some((rows, vals)) = lp.col(lp_col) else {
                        return f64::NAN;
                    };
                    for (&row, &val) in rows.iter().zip(vals) {
                        let Some(&y) = self.dual.get(row) else {
                            return f64::NAN;
                        };
                        rc -= val * y;
                    }
                    rc
                }
                ColumnKind::Logical(row) => {
                    let Some(&y) = self.dual.get(row) else {
                        return f64::NAN;
                    };
                    y
                }
            };
            if !res.is_finite() {
                return f64::NAN;
            }
            peak.raise(res.abs());
        }
        peak.get()
    }

    /// Minimization-oriented scaled primal objective `sum_j c_j x_j`.
    #[must_use]
    pub fn primal_objective(&self, lp: &ScaledLp) -> f64 {
        let mut obj = 0.0_f64;
        for (col, &cost) in lp.min_costs().iter() {
            if cost != 0.0 {
                let Some(&x) = self.primal.get(col) else {
                    return f64::NAN;
                };
                obj += cost * x;
            }
        }
        obj
    }

    /// Minimization-oriented scaled dual objective `sum_{j in N} rc_j * x_j`.
    #[must_use]
    pub fn dual_objective(&self, lp: &ScaledLp, partition: &Partition) -> f64 {
        let mut obj = 0.0_f64;
        for (col, &status) in partition.col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let Some(&rc) = self.reduced_costs.get(col) else {
                return f64::NAN;
            };
            if rc == 0.0 {
                continue;
            }
            let Some(range) = lp.col_bounds(col) else {
                return f64::NAN;
            };
            let val = match status {
                Status::AtLower | Status::Fixed => range.lower(),
                Status::AtUpper => range.upper(),
                Status::Free | Status::SuperBasic | Status::Basic(_) => return f64::NEG_INFINITY,
            };
            if val.is_finite() {
                obj += rc * val;
            } else {
                return f64::NEG_INFINITY;
            }
        }
        obj
    }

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
