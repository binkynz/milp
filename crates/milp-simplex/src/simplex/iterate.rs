//! Scaled primal, dual, and reduced-cost iterate vectors and residual/objective evaluators.

use milp_core::clock::{CounterFamily, Ops};
use milp_core::index::IndexVec;
use milp_core::units::Peak;
use milp_core::util::usize_to_u64;
use milp_exact::dyadic::mul_pow2;

use super::SimplexWorkspace;
use super::pricing::resting_value;
use crate::basis::{Basis, Partition, Status};
use crate::lp::{ScaledLp, Scaling};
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

    /// Transforms primal, dual, and reduced-cost iterate vectors between unscaled model space and
    /// `scaling` space (`to_scaled = true` multiplies by the scaling powers; `false` unscales).
    pub(crate) fn rescale_into(
        &self,
        scaling: &Scaling,
        var_count: usize,
        row_count: usize,
        to_scaled: bool,
        dst: &mut Self,
    ) -> Result<(), Error> {
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        if self.primal.len() != total
            || dst.primal.len() != total
            || self.dual.len() != row_count
            || dst.dual.len() != row_count
            || self.reduced_costs.len() != total
            || dst.reduced_costs.len() != total
        {
            return Err(Error::DimensionMismatch);
        }
        let sign = if to_scaled { 1_i32 } else { -1_i32 };
        let cost_exp = i32::from(scaling.cost_exp());
        for (lp_row, (&src_y, dst_y)) in self
            .dual
            .as_slice()
            .iter()
            .zip(dst.dual.as_mut_slice())
            .enumerate()
        {
            let row = LpRow::new(crate::types::checked_u32(
                lp_row,
                milp_core::index::TableKind::Rows,
            )?);
            let r_exp = i32::from(scaling.row_exp(row).ok_or(Error::DimensionMismatch)?);
            *dst_y = mul_pow2(src_y, sign * (cost_exp - r_exp));
        }
        for (idx, ((&src_x, dst_x), (&src_rc, dst_rc))) in self
            .primal
            .as_slice()
            .iter()
            .zip(dst.primal.as_mut_slice())
            .zip(
                self.reduced_costs
                    .as_slice()
                    .iter()
                    .zip(dst.reduced_costs.as_mut_slice()),
            )
            .enumerate()
        {
            let col = Col::new(crate::types::checked_u32(
                idx,
                milp_core::index::TableKind::IndexTable,
            )?);
            let (x_exp, rc_exp) = match classify_col(var_count, row_count, col)
                .ok_or(Error::DimensionMismatch)?
            {
                ColumnKind::Structural(lp_col) => {
                    let c_exp = i32::from(scaling.col_exp(lp_col).ok_or(Error::DimensionMismatch)?);
                    (-c_exp, c_exp + cost_exp)
                }
                ColumnKind::Logical(lp_row) => {
                    let r_exp = i32::from(scaling.row_exp(lp_row).ok_or(Error::DimensionMismatch)?);
                    (r_exp, cost_exp - r_exp)
                }
            };
            *dst_x = mul_pow2(src_x, sign * x_exp);
            *dst_rc = mul_pow2(src_rc, sign * rc_exp);
        }
        Ok(())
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
            let row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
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
            let raw = crate::types::checked_u32(col_idx, milp_core::index::TableKind::Columns)?;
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
            let row = LpRow::new(crate::types::checked_u32(
                row_idx,
                milp_core::index::TableKind::Rows,
            )?);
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
}
