//! Single-owner simplex state components: [`Partition`], [`Basis`], [`Iterate`],
//! [`ScaledCosts`], and reusable [`SimplexWorkspace`].
//!
//! Represents the bounded-variable equality form:
//!
//! ```text
//! A x - I s = 0,    col_bounds[j] contains x[j],    row_bounds[i] contains s[i]
//! ```
//!
//! Every mutable component has strictly one owner and exposes zero `pub *_mut`
//! backdoors that could desynchronize the partition from its LU factorization.

mod basis;
pub(crate) mod crash;
mod partition;

use milp_core::clock::Ops;
use milp_core::domain::{BoundSide, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::Scattered;
use milp_core::units::Peak;
use milp_core::util::{i64_to_f64, usize_to_u64};

#[cfg(test)]
pub(crate) use self::basis::extract_col_sparse;
pub(crate) use self::basis::{Basis, PivotOutcome, PivotSpec, RepairMode, extract_col_scaled};
#[cfg(test)]
pub(crate) use self::partition::{ColumnKind, classify_col};
pub(crate) use self::partition::{Partition, Status, logical_col, structural_col};
use crate::counter::RunControl;
use crate::engine::bound::{ScaledLp, WorkingView};
use crate::engine::factor::FactorScratch;
use crate::engine::scale::Scaling;
use crate::error::{Error, TableKind};
use crate::model::Model;
use crate::policy::Numerics;
use crate::slot::{Col, LpCol, LpRow, Position};

/// Owned simplex working state passed between engines and warm recovery.
#[derive(Clone, Debug)]
pub(crate) struct EngineState {
    pub(crate) basis: Basis,
    pub(crate) iterate: Iterate,
}

/// Borrowed working view, pre-scaled LP view, and numerics shared by state
/// recomputation and repair.
#[derive(Clone, Copy)]
pub(crate) struct EvalEnv<'a> {
    pub(crate) view: WorkingView<'a>,
    pub(crate) lp: &'a ScaledLp,
    pub(crate) numerics: &'a Numerics,
}

impl<'a> EvalEnv<'a> {
    pub(crate) const fn new(
        view: WorkingView<'a>,
        scaling: &'a Scaling,
        lp: &'a ScaledLp,
        numerics: &'a Numerics,
    ) -> EvalEnv<'a> {
        let _ = scaling;
        EvalEnv { view, lp, numerics }
    }
}

/// Scaled minimization-oriented objective coefficients (`0.0` for logicals).
#[derive(Clone, Debug)]
pub(crate) struct ScaledCosts {
    costs: IndexVec<LpCol, f64>,
}

impl ScaledCosts {
    /// Builds scaled minimization-oriented costs from `model` and `scaling`.
    pub(crate) fn from_model(model: &Model, scaling: &Scaling) -> Result<ScaledCosts, Error> {
        let var_count = model.var_count();
        if scaling.var_count() != var_count {
            return Err(Error::DimensionMismatch);
        }
        let mut costs: IndexVec<LpCol, f64> = IndexVec::with_capacity(var_count);
        for (col, &raw_cost) in model.obj().iter() {
            let min_cost = match model.sense() {
                ObjSense::Minimize => raw_cost,
                ObjSense::Maximize => raw_cost.checked_neg().ok_or(Error::InvalidCoefficient)?,
            };
            let _ = costs.push(scaling.scale_obj(col, i64_to_f64(min_cost))?)?;
        }
        Ok(ScaledCosts { costs })
    }

    /// Returns the scaled minimization cost of structural column `col`.
    pub(crate) fn var_cost(&self, col: LpCol) -> Result<f64, Error> {
        self.costs.get(col).copied().ok_or(Error::DimensionMismatch)
    }
}

/// Reusable sparse tableau vectors shared across basis updates and simplex iterations.
#[derive(Clone, Debug)]
pub(crate) struct TableauScratch {
    pub(crate) unit: Scattered<Position>,
    pub(crate) rho: Scattered<LpRow>,
    pub(crate) row_vals: Scattered<Col>,
    pub(crate) spike: Scattered<LpRow>,
    pub(crate) alpha: Scattered<Position>,
    pub(crate) work: IndexVec<Position, f64>,
}

impl TableauScratch {
    /// Allocates reusable tableau scratch sized for `(row_count, col_count)`.
    pub(crate) fn new(row_count: usize, col_count: usize) -> Result<TableauScratch, Error> {
        let rows = TableKind::StateRows.checked_len(row_count)?;
        let cols = TableKind::StateCols.checked_len(col_count)?;
        Ok(TableauScratch {
            unit: Scattered::new(rows),
            rho: Scattered::new(rows),
            row_vals: Scattered::new(cols),
            spike: Scattered::new(rows),
            alpha: Scattered::new(rows),
            work: IndexVec::constant(row_count, 0.0),
        })
    }
}

/// Single-owner reusable solve workspace pairing tableau vectors with LU scratch.
#[derive(Clone, Debug)]
pub(crate) struct SimplexWorkspace {
    pub(crate) tableau: TableauScratch,
    pub(crate) factor: FactorScratch,
}

impl SimplexWorkspace {
    /// Allocates workspace sized for `model`.
    pub(crate) fn for_model(model: &Model) -> Result<SimplexWorkspace, Error> {
        let row_count = model.row_count();
        let rows = TableKind::StateRows.checked_len(row_count)?;
        let col_count = Col::checked_total(model.var_count(), row_count)?.index();
        Ok(SimplexWorkspace {
            tableau: TableauScratch::new(row_count, col_count)?,
            factor: FactorScratch::new(rows),
        })
    }
}

/// Single-owner simplex iterate storing scaled primal values, dual multipliers, and
/// reduced costs.
#[derive(Clone, Debug)]
pub(crate) struct Iterate {
    pub(crate) primal: IndexVec<Col, f64>,
    pub(crate) dual: IndexVec<LpRow, f64>,
    pub(crate) reduced_costs: IndexVec<Col, f64>,
}

impl Iterate {
    /// Allocates an iterate aligned with `view`, `scaling`, `partition`, and `costs`.
    pub(crate) fn initialize(
        view: WorkingView<'_>,
        scaling: &Scaling,
        partition: &Partition,
        costs: &ScaledCosts,
    ) -> Result<Iterate, Error> {
        let row_count = view.row_count();
        let var_count = view.var_count();
        let col_count = Col::checked_total(var_count, row_count)?.index();
        let mut primal = IndexVec::constant(col_count, 0.0);
        let dual = IndexVec::constant(row_count, 0.0);
        let mut reduced_costs = IndexVec::constant(col_count, 0.0);

        for lp_col in view.model().bounds().keys() {
            let interval = view.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let col = structural_col(lp_col);
            let value = match partition.status(col) {
                Some(Status::AtUpper) => interval.upper().as_finite().copied().unwrap_or(0),
                Some(Status::AtLower | Status::Fixed) => {
                    interval.lower().as_finite().copied().unwrap_or(0)
                }
                _ => 0,
            };
            *primal.get_mut(col).ok_or(Error::DimensionMismatch)? =
                scaling.scale_primal(lp_col, i64_to_f64(value))?;
            *reduced_costs.get_mut(col).ok_or(Error::DimensionMismatch)? =
                costs.var_cost(lp_col)?;
        }

        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let mut activity = 0.0;
            if let Some((cols, coeffs)) = view.model().row(row) {
                for (&lp_col, &coeff) in cols.iter().zip(coeffs) {
                    let x = primal
                        .get(structural_col(lp_col))
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    let a = scaling.scale_coeff(row, lp_col, i64_to_f64(coeff))?;
                    activity += a * x;
                }
            }
            let log_col = logical_col(var_count, row)?;
            *primal.get_mut(log_col).ok_or(Error::DimensionMismatch)? = activity;
        }

        Ok(Iterate {
            primal,
            dual,
            reduced_costs,
        })
    }

    /// Synchronizes a single nonbasic column primal to its resting bound using `lp`.
    pub(crate) fn sync_nonbasic_primal_scaled(
        &mut self,
        lp: &ScaledLp,
        partition: &Partition,
        col: Col,
    ) -> Result<(), Error> {
        let status = partition.status(col).ok_or(Error::DimensionMismatch)?;
        let range = lp.range(col).ok_or(Error::DimensionMismatch)?;
        let target = match status {
            Status::AtLower | Status::Fixed => range.lower_opt(),
            Status::AtUpper => range.upper_opt(),
            Status::Basic { .. } | Status::SuperBasic => return Ok(()),
        };
        if let Some(value) = target
            && let Some(slot_x) = self.primal.get_mut(col)
        {
            *slot_x = value;
        }
        Ok(())
    }

    /// Synchronizes every nonbasic column primal to its active bound, setting
    /// [`Status::SuperBasic`] columns explicitly to `0.0`.
    pub(crate) fn sync_all_nonbasic_primals(
        &mut self,
        view: WorkingView<'_>,
        scaling: &Scaling,
        partition: &Partition,
    ) -> Result<(), Error> {
        for col_idx in 0..self.primal.len() {
            let col = TableKind::StateCols.key_from_usize::<Col>(col_idx)?;
            let status = partition.status(col).ok_or(Error::DimensionMismatch)?;
            let target = match status {
                Status::AtLower | Status::Fixed => {
                    view.scaled_col_bound(col, BoundSide::Lower, scaling)?
                }
                Status::AtUpper => view.scaled_col_bound(col, BoundSide::Upper, scaling)?,
                Status::SuperBasic => Some(0.0),
                Status::Basic { .. } => None,
            };
            if let Some(value) = target
                && let Some(slot_x) = self.primal.get_mut(col)
            {
                *slot_x = value;
            }
        }
        Ok(())
    }

    /// Recomputes scaled dual multipliers `y = B^-T c_B` and reduced costs `d = c - A^T y`.
    pub(crate) fn recompute_duals(
        &mut self,
        env: EvalEnv<'_>,
        costs: &ScaledCosts,
        basis: &Basis,
        workspace: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let lp = env.lp;
        let numerics = env.numerics;
        let dim = lp.row_count();
        let var_count = lp.var_count();
        workspace.tableau.unit.clear();
        for (pos, &col) in basis.partition().basic_cols().iter() {
            let cost = lp.min_cost(col).ok_or(Error::DimensionMismatch)?;
            if cost != 0.0 {
                workspace.tableau.unit.set(pos, cost)?;
            }
        }
        basis.btran_sparse_with(
            &workspace.tableau.unit,
            &mut workspace.tableau.rho,
            &mut workspace.tableau.work,
            numerics.zero_tol().get(),
            &mut workspace.factor.dfs,
        )?;
        let ops = Ops::new(usize_to_u64(lp.nnz().max(dim)));
        let _ = control.record_residual_check(ops);

        self.dual.fill(dim, 0.0);
        for &row in workspace.tableau.rho.touched() {
            let y = workspace
                .tableau
                .rho
                .get(row)
                .ok_or(Error::DimensionMismatch)?;
            *self.dual.get_mut(row).ok_or(Error::DimensionMismatch)? = y;
        }
        for col_idx in 0..var_count {
            let lp_col = TableKind::StateCols.key_from_usize::<LpCol>(col_idx)?;
            let mut rc = lp.var_cost(lp_col).ok_or(Error::DimensionMismatch)?;
            if let Some((rows, vals)) = lp.col_entries(lp_col) {
                for (&row, &val) in rows.iter().zip(vals) {
                    let y = self
                        .dual
                        .get(row)
                        .copied()
                        .ok_or(Error::DimensionMismatch)?;
                    if y != 0.0 {
                        rc -= val * y;
                    }
                }
            }
            let col = structural_col(lp_col);
            *self
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = rc;
        }
        for row_idx in 0..dim {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let col = logical_col(var_count, row)?;
            let y = self
                .dual
                .get(row)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            *self
                .reduced_costs
                .get_mut(col)
                .ok_or(Error::DimensionMismatch)? = y;
        }
        let _ = costs;
        Ok(())
    }

    /// Recomputes scaled basic primal values `x_B = -B^-1 (N x_N)` from nonbasic values.
    pub(crate) fn recompute_primal_basic(
        &mut self,
        env: EvalEnv<'_>,
        basis: &Basis,
        workspace: &mut SimplexWorkspace,
        control: &mut RunControl<'_>,
    ) -> Result<(), Error> {
        let lp = env.lp;
        let numerics = env.numerics;
        let dim = lp.row_count();
        let var_count = lp.var_count();
        workspace.tableau.spike.clear();

        let by_col = lp.matrix().by_col();
        for col_u32 in 0..by_col.line_count() {
            let Some((rows, vals)) = by_col.line(col_u32) else {
                continue;
            };
            let lp_col = LpCol::new(col_u32);
            let col = structural_col(lp_col);
            if basis.partition().is_basic(col) {
                continue;
            }
            let x = self
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if x == 0.0 {
                continue;
            }
            for (&row, &val) in rows.iter().zip(vals) {
                workspace
                    .tableau
                    .spike
                    .accumulate(row, -val * x, |acc, delta| acc + delta)?;
            }
        }
        for row_idx in 0..dim {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let col = logical_col(var_count, row)?;
            if basis.partition().is_basic(col) {
                continue;
            }
            let s = self
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            if s != 0.0 {
                workspace
                    .tableau
                    .spike
                    .accumulate(row, s, |acc, delta| acc + delta)?;
            }
        }

        basis.ftran_sparse_with(
            &workspace.tableau.spike,
            &mut workspace.tableau.alpha,
            &mut workspace.tableau.work,
            numerics.zero_tol().get(),
            &mut workspace.factor.dfs,
        )?;
        let ops = Ops::new(usize_to_u64(lp.nnz().max(dim)));
        let _ = control.record_residual_check(ops);

        for (pos, &col) in basis.partition().basic_cols().iter() {
            let val = if workspace.tableau.alpha.is_marked(pos) {
                workspace
                    .tableau
                    .alpha
                    .get(pos)
                    .ok_or(Error::DimensionMismatch)?
            } else {
                0.0
            };
            *self.primal.get_mut(col).ok_or(Error::DimensionMismatch)? = val;
        }
        Ok(())
    }

    /// Computes the maximum scaled primal equality residual `max_i |A_i x - s_i|` from `lp`.
    #[must_use]
    pub(crate) fn max_primal_residual_scaled(&self, lp: &ScaledLp) -> f64 {
        let mut peak = Peak::ZERO;
        for row_idx in 0..lp.row_count() {
            let Ok(row) = TableKind::StateRows.key_from_usize::<LpRow>(row_idx) else {
                peak.raise(f64::NAN);
                break;
            };
            let Ok(log_col) = logical_col(lp.var_count(), row) else {
                peak.raise(f64::NAN);
                break;
            };
            let Some(&logical_val) = self.primal.get(log_col) else {
                peak.raise(f64::NAN);
                break;
            };
            let mut sum = -logical_val;
            if let Some((cols, vals)) = lp.row_entries(row) {
                for (&lp_col, &val) in cols.iter().zip(vals) {
                    let Some(&x) = self.primal.get(structural_col(lp_col)) else {
                        peak.raise(f64::NAN);
                        return peak.get();
                    };
                    sum += val * x;
                }
            }
            peak.raise_abs(sum);
        }
        peak.get()
    }

    /// Computes the maximum scaled primal equality residual `max_i |A_i x - s_i|`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn max_primal_residual(&self, model: &Model, scaling: &Scaling) -> f64 {
        let mut peak = Peak::ZERO;
        for row_idx in 0..model.row_count() {
            let Ok(row) = TableKind::StateRows.key_from_usize::<LpRow>(row_idx) else {
                peak.raise(f64::NAN);
                break;
            };
            let Ok(log_col) = logical_col(model.var_count(), row) else {
                peak.raise(f64::NAN);
                break;
            };
            let Some(&logical_val) = self.primal.get(log_col) else {
                peak.raise(f64::NAN);
                break;
            };
            let mut sum = -logical_val;
            if let Some((cols, coeffs)) = model.row(row) {
                for (&lp_col, &coeff) in cols.iter().zip(coeffs) {
                    let Some(&x) = self.primal.get(structural_col(lp_col)) else {
                        peak.raise(f64::NAN);
                        return peak.get();
                    };
                    let Ok(a) = scaling.scale_coeff(row, lp_col, i64_to_f64(coeff)) else {
                        peak.raise(f64::NAN);
                        return peak.get();
                    };
                    sum += a * x;
                }
            }
            peak.raise_abs(sum);
        }
        peak.get()
    }

    /// Returns `true` when every variable and row bound holds within tolerance at the
    /// current scaled primal iterate.
    pub(crate) fn is_primal_feasible(
        &self,
        lp: &ScaledLp,
        numerics: &Numerics,
    ) -> Result<bool, Error> {
        let residual = self.max_primal_residual_scaled(lp);
        if !residual.is_finite() || residual.total_cmp(&numerics.drift_limit().get()).is_gt() {
            return Ok(false);
        }
        for col_idx in 0..self.primal.len() {
            let col = TableKind::StateCols.key_from_usize::<Col>(col_idx)?;
            let x = self
                .primal
                .get(col)
                .copied()
                .ok_or(Error::DimensionMismatch)?;
            let range = lp.range(col).ok_or(Error::DimensionMismatch)?;
            if !range.is_within(x) {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests;
