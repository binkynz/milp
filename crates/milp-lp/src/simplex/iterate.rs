//! Scaled primal, dual, and reduced-cost iterate vectors and residual/objective evaluators.

use milp_core::clock::{CounterFamily, Ops, RunControl};
use milp_core::coord::{LpCol, LpRow};
use milp_core::index::{IndexVec, TableKind};
use milp_core::sparse::Scattered;
use milp_core::units::{FiniteF64, Peak};
use milp_core::util::usize_to_u64;
use milp_exact::dyadic::mul_pow2;

use super::SimplexWorkspace;
use crate::basis::{Basis, Partition};
#[cfg(test)]
use crate::basis::{NonbasicStatus, Status};
use crate::error::{Error, Stage};
use crate::lp::{Col, ColumnKind, ScaledLp, Scaling};
use crate::policy::Policy;

/// Direction of a dyadic iterate scaling transformation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ScaleDir {
    /// Multiply model-space quantities by scaling powers into scaled space.
    ToScaled,
    /// Divide scaled quantities by scaling powers back into model space.
    ToUnscaled,
}

impl ScaleDir {
    const fn sign(self) -> i32 {
        match self {
            Self::ToScaled => 1,
            Self::ToUnscaled => -1,
        }
    }
}

/// Scaled floating-point primal, dual, and reduced-cost iterate vectors with encapsulated
/// storage preserving `(var_count + row_count, row_count, var_count + row_count)` lengths.
#[derive(Clone, Debug)]
pub(crate) struct Iterate {
    primal: IndexVec<Col, f64>,
    dual: IndexVec<LpRow, f64>,
    reduced_costs: IndexVec<Col, f64>,
}

impl Iterate {
    /// Allocates zero-initialized iterate vectors sized for `(var_count, row_count)`.
    /// # Errors
    /// Returns [`Error::Capacity`] if `var_count + row_count` overflows `u32`.
    pub(crate) fn new(var_count: usize, row_count: usize) -> Result<Self, Error> {
        let total = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        Ok(Self {
            primal: IndexVec::try_constant(total, 0.0)?,
            dual: IndexVec::try_constant(row_count, 0.0)?,
            reduced_costs: IndexVec::try_constant(total, 0.0)?,
        })
    }

    /// Borrowed primal vector indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn primal(&self) -> &IndexVec<Col, f64> {
        &self.primal
    }

    /// Borrowed dual multiplier vector indexed by [`LpRow`].
    #[must_use]
    pub(crate) const fn dual(&self) -> &IndexVec<LpRow, f64> {
        &self.dual
    }

    /// Borrowed reduced-cost vector indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn reduced_costs(&self) -> &IndexVec<Col, f64> {
        &self.reduced_costs
    }

    /// Reads the primal value at `col`.
    #[must_use]
    pub(crate) fn primal_val(&self, col: Col) -> Option<f64> {
        self.primal.get(col).copied()
    }

    /// Reads the primal value at `col`, propagating dimension mismatches.
    pub(crate) fn primal_val_checked(&self, col: Col) -> Result<f64, Error> {
        self.primal_val(col).ok_or(Error::DimensionMismatch)
    }

    /// Writes the primal value at `col` without changing vector length.
    pub(crate) fn set_primal(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self.primal.get_mut(col).ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    /// Adds `delta` to the primal value at `col`.
    pub(crate) fn add_primal(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        *self.primal.get_mut(col).ok_or(Error::DimensionMismatch)? += delta;
        Ok(())
    }

    /// Infinity norm of the primal vector.
    #[must_use]
    pub(crate) fn primal_norm_inf(&self) -> f64 {
        self.primal.norm_inf()
    }

    /// Reads the dual multiplier at `row`.
    #[must_use]
    pub(crate) fn dual_val(&self, row: LpRow) -> Option<f64> {
        self.dual.get(row).copied()
    }

    /// Writes the dual multiplier at `row` without changing vector length.
    pub(crate) fn set_dual(&mut self, row: LpRow, value: f64) -> Result<(), Error> {
        *self.dual.get_mut(row).ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    /// Adds `delta` to the dual multiplier at `row`.
    pub(crate) fn add_dual(&mut self, row: LpRow, delta: f64) -> Result<(), Error> {
        *self.dual.get_mut(row).ok_or(Error::DimensionMismatch)? += delta;
        Ok(())
    }

    /// Reads the reduced cost at `col`.
    #[must_use]
    pub(crate) fn rc_val(&self, col: Col) -> Option<f64> {
        self.reduced_costs.get(col).copied()
    }

    /// Reads the reduced cost at `col`, propagating dimension mismatches.
    pub(crate) fn rc_val_checked(&self, col: Col) -> Result<f64, Error> {
        self.rc_val(col).ok_or(Error::DimensionMismatch)
    }

    /// Writes the reduced cost at `col` without changing vector length.
    pub(crate) fn set_rc(&mut self, col: Col, value: f64) -> Result<(), Error> {
        *self
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? = value;
        Ok(())
    }

    /// Adds `delta` to the reduced cost at `col`.
    pub(crate) fn add_rc(&mut self, col: Col, delta: f64) -> Result<(), Error> {
        *self
            .reduced_costs
            .get_mut(col)
            .ok_or(Error::DimensionMismatch)? += delta;
        Ok(())
    }

    /// Zeroes dual multipliers and reduced costs in place while preserving vector lengths.
    pub(super) fn zero_dual_and_rc(&mut self) {
        self.dual.as_mut_slice().fill(0.0);
        self.reduced_costs.as_mut_slice().fill(0.0);
    }

    /// Applies `dual[r] += step * rho[r]` and `reduced_costs[c] -= step * row_vals[c]`.
    pub(super) fn apply_dual_step(
        &mut self,
        rho: &Scattered<LpRow, f64>,
        row_vals: &Scattered<Col, f64>,
        step: f64,
    ) -> Result<(), Error> {
        if step == 0.0 {
            return Ok(());
        }
        for &row in rho.touched() {
            let delta = rho.get(row).ok_or(Error::DimensionMismatch)?;
            self.add_dual(row, step * delta)?;
        }
        for &col in row_vals.touched() {
            let delta = row_vals.get(col).ok_or(Error::DimensionMismatch)?;
            self.add_rc(col, -step * delta)?;
        }
        Ok(())
    }

    /// Transforms primal, dual, and reduced-cost iterate vectors between unscaled model space and
    /// `scaling` space according to `dir`.
    pub(crate) fn rescale_into(
        &self,
        scaling: &Scaling,
        var_count: usize,
        row_count: usize,
        dir: ScaleDir,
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
        let sign = dir.sign();
        let cost_exp = i32::from(scaling.cost_exp());
        for (lp_row, (&src_y, dst_y)) in self
            .dual
            .as_slice()
            .iter()
            .zip(dst.dual.as_mut_slice())
            .enumerate()
        {
            let row = LpRow::new(TableKind::Rows.check_u32(lp_row)?);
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
            let col = Col::new(TableKind::IndexTable.check_u32(idx)?);
            let (x_exp, rc_exp) = match col
                .classify(var_count, row_count)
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
    pub(crate) fn sync_nonbasic(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        col: Col,
    ) -> Result<(), Error> {
        let Some(nb) = partition
            .status(col)
            .ok_or(Error::DimensionMismatch)?
            .as_nonbasic()
        else {
            return Ok(());
        };
        let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
        let value = range.resting_value(nb)?;
        self.set_primal(col, value)
    }

    /// Synchronizes every nonbasic column's primal value with its scaled resting bound.
    /// # Errors
    /// Propagates errors from [`Self::sync_nonbasic`].
    pub(crate) fn sync_all_nonbasic(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
    ) -> Result<(), Error> {
        for (col, &status) in partition.col_status().iter() {
            if let Some(nb) = status.as_nonbasic() {
                let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
                let value = range.resting_value(nb)?;
                self.set_primal(col, value)?;
            }
        }
        Ok(())
    }

    /// Recomputes basic primal values from the current nonbasic values via one `FTRAN`.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub(crate) fn recompute_primal(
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
            let x = self.primal_val_checked(col)?;
            if !x.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            if x == 0.0 {
                continue;
            }
            match col
                .classify(var_count, row_count)
                .ok_or(Error::DimensionMismatch)?
            {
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
            self.set_primal(col, val)?;
        }
        Ok(())
    }

    /// Recomputes dual multipliers (`B^T y = c_B`) via one `BTRAN` and refreshes reduced costs.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::DimensionMismatch`], [`Error::Capacity`], or
    /// [`Error::LimitReached`].
    pub(crate) fn recompute_duals(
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
            let row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let y = ws.rho.get(row).ok_or(Error::DimensionMismatch)?;
            if !y.is_finite() {
                return Err(Error::NumericalFailure {
                    stage: Stage::Solve,
                });
            }
            self.set_dual(row, y)?;
        }

        let var_count = lp.var_count();
        let mut visited = 0_usize;
        for col_idx in 0..var_count {
            let raw = TableKind::Columns.check_u32(col_idx)?;
            let lp_col = LpCol::new(raw);
            let col = Col::structural(lp_col);
            let rc = if partition.is_basic(col) {
                0.0
            } else {
                let mut acc = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
                let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                visited = visited.saturating_add(rows.len());
                for (&row, &val) in rows.iter().zip(vals) {
                    let y = self.dual_val(row).ok_or(Error::DimensionMismatch)?;
                    acc -= y * val;
                }
                acc
            };
            self.set_rc(col, rc)?;
        }
        for row_idx in 0..row_count {
            let row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let col = Col::logical(var_count, row)?;
            let rc = if partition.is_basic(col) {
                0.0
            } else {
                self.dual_val(row).ok_or(Error::DimensionMismatch)?
            };
            self.set_rc(col, rc)?;
        }
        let _ = control.record(CounterFamily::Scan, Ops::new(usize_to_u64(visited.max(1))));
        Ok(())
    }

    /// Maximum absolute primal row activity residual `||A x - s||_inf` in scaled space.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on mismatched dimensions, [`Error::Capacity`] on row
    /// index overflow, or [`Error::NumericalFailure`] if any residual term is non-finite.
    pub(crate) fn max_primal_residual(&self, lp: &ScaledLp) -> Result<FiniteF64, Error> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut peak = Peak::ZERO;
        for row_idx in 0..row_count {
            let row = LpRow::new(TableKind::Rows.check_u32(row_idx)?);
            let (cols, vals) = lp.row(row).ok_or(Error::DimensionMismatch)?;
            let log_col = Col::logical(var_count, row)?;
            let slack = self.primal_val_checked(log_col)?;
            let mut res = -slack;
            for (&lp_col, &val) in cols.iter().zip(vals) {
                let x = self.primal_val_checked(Col::structural(lp_col))?;
                res += val * x;
            }
            let mag = FiniteF64::new(res.abs()).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
            peak.raise(mag.get());
        }
        FiniteF64::new(peak.get()).map_err(|_| Error::NumericalFailure {
            stage: Stage::Solve,
        })
    }

    /// Maximum absolute dual residual on basic columns `|c_B - [A, -I]_B^T y|`.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] on mismatched dimensions or
    /// [`Error::NumericalFailure`] if any residual term is non-finite.
    pub(crate) fn max_dual_residual(
        &self,
        lp: &ScaledLp,
        partition: &Partition,
    ) -> Result<FiniteF64, Error> {
        let var_count = lp.var_count();
        let row_count = lp.row_count();
        let mut peak = Peak::ZERO;
        for (_, &col) in partition.basic_cols().iter() {
            let kind = col
                .classify(var_count, row_count)
                .ok_or(Error::DimensionMismatch)?;
            let res = match kind {
                ColumnKind::Structural(lp_col) => {
                    let mut rc = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
                    let (rows, vals) = lp.col(lp_col).ok_or(Error::DimensionMismatch)?;
                    for (&row, &val) in rows.iter().zip(vals) {
                        let y = self.dual_val(row).ok_or(Error::DimensionMismatch)?;
                        rc -= val * y;
                    }
                    rc
                }
                ColumnKind::Logical(row) => self.dual_val(row).ok_or(Error::DimensionMismatch)?,
            };
            let mag = FiniteF64::new(res.abs()).map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })?;
            peak.raise(mag.get());
        }
        FiniteF64::new(peak.get()).map_err(|_| Error::NumericalFailure {
            stage: Stage::Solve,
        })
    }

    /// Minimization-oriented scaled dual objective `sum_{j in N} rc_j * x_j`, returning
    /// `Ok(None)` when the dual objective is unbounded below (`-inf`).
    #[cfg(test)]
    pub(crate) fn dual_objective(
        &self,
        lp: &ScaledLp,
        partition: &Partition,
    ) -> Result<Option<FiniteF64>, Error> {
        let mut obj = 0.0_f64;
        for (col, &status) in partition.col_status().iter() {
            if status.is_basic() {
                continue;
            }
            let rc = self.rc_val_checked(col)?;
            if rc == 0.0 {
                continue;
            }
            let range = lp.col_bounds(col).ok_or(Error::DimensionMismatch)?;
            let val = match status {
                Status::Nonbasic(NonbasicStatus::AtLower | NonbasicStatus::Fixed) => range.lower(),
                Status::Nonbasic(NonbasicStatus::AtUpper) => range.upper(),
                Status::Nonbasic(NonbasicStatus::Free | NonbasicStatus::SuperBasic)
                | Status::Basic(_) => return Ok(None),
            };
            if val.is_finite() {
                obj += rc * val;
            } else {
                return Ok(None);
            }
        }
        FiniteF64::new(obj)
            .map(Some)
            .map_err(|_| Error::NumericalFailure {
                stage: Stage::Solve,
            })
    }
}
