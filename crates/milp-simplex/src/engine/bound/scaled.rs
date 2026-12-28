//! Materialized pre-scaled floating-point LP view ([`ScaledLp`]).
//!
//! Stores synchronized CSR and CSC `f64` arrays ([`ScaledMatrix`]), dense structural
//! and logical bound intervals with precomputed primal feasibility tolerances
//! ([`ScaledBounds`] / [`ScaledRange`]), and minimization-oriented scaled objective
//! costs (`min_costs`) so hot loops avoid repeated `i64 -> f64` conversions,
//! dyadic exponent scaling, and ordered-map bound lookups.

use milp_core::domain::{Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Matrix};
use milp_core::util::{i64_to_f64, u32_to_usize};

use super::WorkingView;
use crate::engine::scale::Scaling;
use crate::error::{Error, TableKind};
use crate::model::Model;
use crate::policy::Numerics;
use crate::slot::{Col, LpCol, LpRow, logical_col, structural_col};

/// Pre-scaled bound interval, per-side primal feasibility tolerances, and exact fixed flag
/// for a single extended column.
///
/// Unbounded sides are encoded as `f64::NEG_INFINITY` and `f64::INFINITY`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaledRange {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
    pub(crate) lower_tol: f64,
    pub(crate) upper_tol: f64,
    pub(crate) fixed: bool,
}

impl ScaledRange {
    /// Constructs a [`ScaledRange`] from already-scaled endpoints, the exact
    /// [`Interval::is_fixed`] flag, and `numerics`.
    #[must_use]
    pub(crate) fn from_scaled(
        lower: f64,
        upper: f64,
        fixed: bool,
        numerics: &Numerics,
    ) -> ScaledRange {
        let base_tol = numerics.primal_tol().get();
        let lower_tol = if lower.is_finite() {
            numerics.primal_tol_for(lower)
        } else {
            base_tol
        };
        let upper_tol = if upper.is_finite() {
            numerics.primal_tol_for(upper)
        } else {
            base_tol
        };
        ScaledRange {
            lower,
            upper,
            lower_tol,
            upper_tol,
            fixed,
        }
    }

    /// Scales structural column `col`'s exact bound interval.
    pub(crate) fn from_col_interval(
        col: LpCol,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<ScaledRange, Error> {
        let lower = match interval.lower().as_finite() {
            Some(&v) => scaling.scale_primal(col, i64_to_f64(v))?,
            None => f64::NEG_INFINITY,
        };
        let upper = match interval.upper().as_finite() {
            Some(&v) => scaling.scale_primal(col, i64_to_f64(v))?,
            None => f64::INFINITY,
        };
        Ok(ScaledRange::from_scaled(
            lower,
            upper,
            interval.is_fixed(),
            numerics,
        ))
    }

    /// Scales logical row `row`'s exact activity interval.
    pub(crate) fn from_row_interval(
        row: LpRow,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<ScaledRange, Error> {
        let lower = match interval.lower().as_finite() {
            Some(&v) => scaling.scale_row_value(row, i64_to_f64(v))?,
            None => f64::NEG_INFINITY,
        };
        let upper = match interval.upper().as_finite() {
            Some(&v) => scaling.scale_row_value(row, i64_to_f64(v))?,
            None => f64::INFINITY,
        };
        Ok(ScaledRange::from_scaled(
            lower,
            upper,
            interval.is_fixed(),
            numerics,
        ))
    }

    /// Returns `true` when the lower bound is finite.
    #[must_use]
    pub(crate) const fn has_lower(&self) -> bool {
        self.lower.is_finite()
    }

    /// Returns `true` when the upper bound is finite.
    #[must_use]
    pub(crate) const fn has_upper(&self) -> bool {
        self.upper.is_finite()
    }

    /// Returns `true` when the underlying exact bound interval is fixed (`lower == upper`).
    #[must_use]
    pub(crate) const fn is_fixed(&self) -> bool {
        self.fixed
    }

    /// Returns `true` when neither bound is finite.
    #[must_use]
    pub(crate) const fn is_free(&self) -> bool {
        !self.lower.is_finite() && !self.upper.is_finite()
    }

    /// Returns the finite lower endpoint, or `None` when unbounded below.
    #[must_use]
    pub(crate) fn lower_opt(&self) -> Option<f64> {
        self.lower.is_finite().then_some(self.lower)
    }

    /// Returns the finite upper endpoint, or `None` when unbounded above.
    #[must_use]
    pub(crate) fn upper_opt(&self) -> Option<f64> {
        self.upper.is_finite().then_some(self.upper)
    }

    /// Returns `true` when `value` is finite and lies within
    /// `[lower - lower_tol, upper + upper_tol]`.
    #[must_use]
    pub(crate) fn is_within(&self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        if self.lower.is_finite() && (self.lower - value).total_cmp(&self.lower_tol).is_gt() {
            return false;
        }
        if self.upper.is_finite() && (value - self.upper).total_cmp(&self.upper_tol).is_gt() {
            return false;
        }
        true
    }
}

/// Synchronized pre-scaled CSR and CSC `f64` constraint matrix.
#[derive(Clone, Debug)]
pub(crate) struct ScaledMatrix {
    matrix: Matrix<LpRow, LpCol, f64>,
}

impl ScaledMatrix {
    /// Materializes pre-scaled column-major and row-major `f64` arrays from `model` and `scaling`.
    pub(crate) fn from_model(model: &Model, scaling: &Scaling) -> Result<ScaledMatrix, Error> {
        let row_count = model.row_count();
        let var_count = model.var_count();
        if scaling.var_count() != var_count {
            return Err(Error::DimensionMismatch);
        }
        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let _ = scaling.row_exp(row)?;
        }
        let rows_u32 = TableKind::StateRows.checked_len(row_count)?;
        let mut by_col: Lines<LpRow, f64> = Lines::with_capacity(rows_u32, var_count, model.nnz());
        let mut line_buf: Vec<(LpRow, f64)> = Vec::new();
        for col_u32 in 0..model.by_col().line_count() {
            let lp_col = LpCol::new(col_u32);
            let (rows, coeffs) = model.col(lp_col).ok_or(Error::DimensionMismatch)?;
            line_buf.clear();
            line_buf.reserve(rows.len());
            for (&row, &coeff) in rows.iter().zip(coeffs) {
                let scaled = scaling.scale_coeff(row, lp_col, i64_to_f64(coeff))?;
                line_buf.push((row, scaled));
            }
            let _ = by_col.push_line(line_buf.iter().copied())?;
        }
        let matrix = Matrix::from_columns(by_col)?;
        Ok(ScaledMatrix { matrix })
    }

    /// Returns the number of rows.
    #[must_use]
    pub(crate) const fn row_count(&self) -> usize {
        u32_to_usize(self.matrix.row_count())
    }

    /// Returns the number of structural columns.
    #[must_use]
    pub(crate) const fn var_count(&self) -> usize {
        u32_to_usize(self.matrix.col_count())
    }

    /// Returns the total number of stored entries.
    #[must_use]
    pub(crate) fn nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Returns the scaled `(rows, values)` slices for column `col`.
    #[must_use]
    pub(crate) fn col(&self, col: LpCol) -> Option<(&[LpRow], &[f64])> {
        self.matrix.col(col)
    }

    /// Returns the scaled `(cols, values)` slices for row `row`.
    #[must_use]
    pub(crate) fn row(&self, row: LpRow) -> Option<(&[LpCol], &[f64])> {
        self.matrix.row(row)
    }

    /// Returns the underlying column-major storage.
    #[must_use]
    pub(crate) const fn by_col(&self) -> &Lines<LpRow, f64> {
        self.matrix.by_col()
    }

    /// Returns the underlying row-major storage.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn by_row(&self) -> &Lines<LpCol, f64> {
        self.matrix.by_row()
    }
}

/// Dense pre-scaled bound table covering structural columns (`0..first_logical`) followed
/// by logical slack columns (`first_logical..col_count`).
#[derive(Clone, Debug)]
pub(crate) struct ScaledBounds {
    ranges: IndexVec<Col, ScaledRange>,
    first_logical: Col,
}

impl ScaledBounds {
    /// Materializes scaled bounds for every structural and logical column in `view`.
    pub(crate) fn from_view(
        view: WorkingView<'_>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<ScaledBounds, Error> {
        let var_count = view.var_count();
        let row_count = view.row_count();
        if scaling.var_count() != var_count {
            return Err(Error::DimensionMismatch);
        }
        let total = Col::checked_total(var_count, row_count)?.index();
        let first_logical = TableKind::StateCols.key_from_usize::<Col>(var_count)?;
        let mut ranges: IndexVec<Col, ScaledRange> = IndexVec::with_capacity(total);
        for col_idx in 0..var_count {
            let lp_col = TableKind::StateCols.key_from_usize::<LpCol>(col_idx)?;
            let interval = view.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let _ = ranges.push(ScaledRange::from_col_interval(
                lp_col, interval, scaling, numerics,
            )?)?;
        }
        for row_idx in 0..row_count {
            let lp_row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let interval = view.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
            let _ = ranges.push(ScaledRange::from_row_interval(
                lp_row, interval, scaling, numerics,
            )?)?;
        }
        Ok(ScaledBounds {
            ranges,
            first_logical,
        })
    }

    /// Refreshes all stored scaled ranges in place from `view`, `scaling`, and `numerics`.
    #[cfg(test)]
    pub(crate) fn sync_from_view(
        &mut self,
        view: WorkingView<'_>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        let var_count = view.var_count();
        let row_count = view.row_count();
        let total = Col::checked_total(var_count, row_count)?.index();
        if var_count != self.first_logical.index()
            || total != self.ranges.len()
            || scaling.var_count() != var_count
        {
            return Err(Error::DimensionMismatch);
        }
        for col_idx in 0..var_count {
            let lp_col = TableKind::StateCols.key_from_usize::<LpCol>(col_idx)?;
            let interval = view.col_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let range = ScaledRange::from_col_interval(lp_col, interval, scaling, numerics)?;
            *self
                .ranges
                .get_mut(structural_col(lp_col))
                .ok_or(Error::DimensionMismatch)? = range;
        }
        for row_idx in 0..row_count {
            let lp_row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let interval = view.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
            let range = ScaledRange::from_row_interval(lp_row, interval, scaling, numerics)?;
            let log_col = logical_col(var_count, lp_row)?;
            *self
                .ranges
                .get_mut(log_col)
                .ok_or(Error::DimensionMismatch)? = range;
        }
        Ok(())
    }

    /// Updates a single structural column range incrementally.
    pub(crate) fn update_col(
        &mut self,
        lp_col: LpCol,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        if lp_col.index() >= self.first_logical.index() {
            return Err(Error::DimensionMismatch);
        }
        let range = ScaledRange::from_col_interval(lp_col, interval, scaling, numerics)?;
        let slot = self
            .ranges
            .get_mut(structural_col(lp_col))
            .ok_or(Error::DimensionMismatch)?;
        *slot = range;
        Ok(())
    }

    /// Updates a single logical row range incrementally.
    pub(crate) fn update_row(
        &mut self,
        lp_row: LpRow,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        let log_col = logical_col(self.first_logical.index(), lp_row)?;
        let range = ScaledRange::from_row_interval(lp_row, interval, scaling, numerics)?;
        let slot = self
            .ranges
            .get_mut(log_col)
            .ok_or(Error::DimensionMismatch)?;
        *slot = range;
        Ok(())
    }

    /// Returns the total number of extended columns.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Returns the scaled range for extended column `col`.
    #[must_use]
    pub(crate) fn get(&self, col: Col) -> Option<&ScaledRange> {
        self.ranges.get(col)
    }

    /// Returns the scaled range for structural column `col`.
    #[must_use]
    pub(crate) fn col(&self, col: LpCol) -> Option<&ScaledRange> {
        if col.index() >= self.first_logical.index() {
            return None;
        }
        self.ranges.get(structural_col(col))
    }

    /// Returns the scaled range for logical row `row`.
    #[must_use]
    pub(crate) fn row(&self, row: LpRow) -> Option<&ScaledRange> {
        let idx = self.first_logical.index().checked_add(row.index())?;
        self.ranges.as_slice().get(idx)
    }

    /// Returns the dense slice of ranges indexed by extended [`Col`].
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn as_index_vec(&self) -> &IndexVec<Col, ScaledRange> {
        &self.ranges
    }
}

/// Complete materialized scaled LP representation for fast deterministic simplex kernels.
#[derive(Clone, Debug)]
pub(crate) struct ScaledLp {
    matrix: ScaledMatrix,
    bounds: ScaledBounds,
    min_costs: IndexVec<Col, f64>,
}

impl ScaledLp {
    /// Materializes matrix entries, extended bounds, and minimization costs from `view`.
    pub(crate) fn from_view(
        view: WorkingView<'_>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<ScaledLp, Error> {
        let model = view.model();
        let matrix = ScaledMatrix::from_model(model, scaling)?;
        let bounds = ScaledBounds::from_view(view, scaling, numerics)?;
        let min_costs = Self::build_min_costs(model, scaling)?;
        Ok(ScaledLp {
            matrix,
            bounds,
            min_costs,
        })
    }

    /// Refreshes scaled bounds and minimization costs in place from `view`.
    #[cfg(test)]
    pub(crate) fn sync_from_view(
        &mut self,
        view: WorkingView<'_>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        self.bounds.sync_from_view(view, scaling, numerics)?;
        Self::fill_min_costs(&mut self.min_costs, view.model(), scaling)
    }

    /// Incrementally updates one structural column bound in scaled space.
    pub(crate) fn update_col_bound(
        &mut self,
        lp_col: LpCol,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        self.bounds.update_col(lp_col, interval, scaling, numerics)
    }

    /// Incrementally updates one logical row bound in scaled space.
    pub(crate) fn update_row_bound(
        &mut self,
        lp_row: LpRow,
        interval: Interval<i64>,
        scaling: &Scaling,
        numerics: &Numerics,
    ) -> Result<(), Error> {
        self.bounds.update_row(lp_row, interval, scaling, numerics)
    }

    /// Returns the pre-scaled CSR/CSC matrix.
    #[must_use]
    pub(crate) const fn matrix(&self) -> &ScaledMatrix {
        &self.matrix
    }

    /// Returns the pre-scaled extended column bounds table.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn bounds(&self) -> &ScaledBounds {
        &self.bounds
    }

    /// Returns the pre-scaled minimization-oriented cost vector (`0.0` for logicals).
    #[must_use]
    pub(crate) const fn min_costs(&self) -> &IndexVec<Col, f64> {
        &self.min_costs
    }

    /// Returns the number of structural columns.
    #[must_use]
    pub(crate) const fn var_count(&self) -> usize {
        self.matrix.var_count()
    }

    /// Returns the number of constraint rows.
    #[must_use]
    pub(crate) const fn row_count(&self) -> usize {
        self.matrix.row_count()
    }

    /// Returns the total number of extended columns.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn col_count(&self) -> usize {
        self.bounds.len()
    }

    /// Returns the number of stored matrix entries.
    #[must_use]
    pub(crate) fn nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Returns the scaled range for extended column `col`.
    #[must_use]
    pub(crate) fn range(&self, col: Col) -> Option<&ScaledRange> {
        self.bounds.get(col)
    }

    /// Returns the scaled range for structural column `col`.
    #[must_use]
    pub(crate) fn col_range(&self, col: LpCol) -> Option<&ScaledRange> {
        self.bounds.col(col)
    }

    /// Returns the scaled range for logical row `row`.
    #[must_use]
    pub(crate) fn row_range(&self, row: LpRow) -> Option<&ScaledRange> {
        self.bounds.row(row)
    }

    /// Returns the minimization-oriented scaled cost for extended column `col`.
    #[must_use]
    pub(crate) fn min_cost(&self, col: Col) -> Option<f64> {
        self.min_costs.get(col).copied()
    }

    /// Returns the minimization-oriented scaled cost for structural column `col`.
    #[must_use]
    pub(crate) fn var_cost(&self, col: LpCol) -> Option<f64> {
        if col.index() >= self.var_count() {
            return None;
        }
        self.min_costs.get(structural_col(col)).copied()
    }

    /// Returns scaled `(rows, values)` slices for column `col`.
    #[must_use]
    pub(crate) fn col_entries(&self, col: LpCol) -> Option<(&[LpRow], &[f64])> {
        self.matrix.col(col)
    }

    /// Returns scaled `(cols, values)` slices for row `row`.
    #[must_use]
    pub(crate) fn row_entries(&self, row: LpRow) -> Option<(&[LpCol], &[f64])> {
        self.matrix.row(row)
    }

    /// Computes exact `||a_col||^2` in pre-scaled space for O(1) singleton or logical-basis init.
    pub(crate) fn col_norm_sq(&self, lp_col: LpCol) -> Result<f64, Error> {
        let (_, vals) = self.col_entries(lp_col).ok_or(Error::DimensionMismatch)?;
        let mut sum = 0.0;
        for &val in vals {
            sum += val * val;
        }
        Ok(sum)
    }

    fn build_min_costs(model: &Model, scaling: &Scaling) -> Result<IndexVec<Col, f64>, Error> {
        let var_count = model.var_count();
        let row_count = model.row_count();
        let total = Col::checked_total(var_count, row_count)?.index();
        let mut min_costs: IndexVec<Col, f64> = IndexVec::with_capacity(total);
        for (col, &raw_cost) in model.obj().iter() {
            let cost = Self::scaled_min_cost(model.sense(), scaling, col, raw_cost)?;
            let _ = min_costs.push(cost)?;
        }
        for _ in 0..row_count {
            let _ = min_costs.push(0.0)?;
        }
        Ok(min_costs)
    }

    #[cfg(test)]
    fn fill_min_costs(
        min_costs: &mut IndexVec<Col, f64>,
        model: &Model,
        scaling: &Scaling,
    ) -> Result<(), Error> {
        let var_count = model.var_count();
        let row_count = model.row_count();
        let total = Col::checked_total(var_count, row_count)?.index();
        if min_costs.len() != total || scaling.var_count() != var_count {
            return Err(Error::DimensionMismatch);
        }
        for (col, &raw_cost) in model.obj().iter() {
            let cost = Self::scaled_min_cost(model.sense(), scaling, col, raw_cost)?;
            *min_costs
                .get_mut(structural_col(col))
                .ok_or(Error::DimensionMismatch)? = cost;
        }
        for row_idx in 0..row_count {
            let row = TableKind::StateRows.key_from_usize::<LpRow>(row_idx)?;
            let log_col = logical_col(var_count, row)?;
            *min_costs.get_mut(log_col).ok_or(Error::DimensionMismatch)? = 0.0;
        }
        Ok(())
    }

    fn scaled_min_cost(
        sense: ObjSense,
        scaling: &Scaling,
        col: LpCol,
        raw_cost: i64,
    ) -> Result<f64, Error> {
        let min_cost = match sense {
            ObjSense::Minimize => raw_cost,
            ObjSense::Maximize => raw_cost.checked_neg().ok_or(Error::InvalidCoefficient)?,
        };
        scaling.scale_obj(col, i64_to_f64(min_cost))
    }
}
