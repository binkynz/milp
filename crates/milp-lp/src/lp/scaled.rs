//! Single-pass materialized floating-point [`ScaledLp`] representation with `Arc`-shared sparse
//! matrix storage and `O(1)` / `O(n + m)` bound and cost refresh helpers.

use std::sync::Arc;

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::sparse::{Lines, Matrix, Scattered};
use milp_core::units::FiniteF64;
use milp_core::util::{canonical_zero, u32_to_usize};

use super::{Scaling, WorkingView};
use crate::error::{BoundError, Error, Stage};
use crate::lp::Col;

/// Classification of a validated [`ScaledRange`].
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "classification enum for subsequent refactor stages"
    )
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BoundKind {
    /// Both bounds finite and equal (`[v, v]`).
    Fixed(FiniteF64),
    /// Both bounds finite with `lo < hi`.
    Boxed { lo: FiniteF64, hi: FiniteF64 },
    /// Finite lower bound, unbounded upper bound (`[lo, +inf)`).
    Lower(FiniteF64),
    /// Unbounded lower bound, finite upper bound (`(-inf, hi]`).
    Upper(FiniteF64),
    /// Unbounded on both sides (`(-inf, +inf)`).
    Free,
}

/// Scaled closed interval `[lower, upper]` using IEEE-754 infinities for unbounded sides
/// (with `-0.0` normalized to `+0.0`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaledRange {
    lower: f64,
    upper: f64,
}

impl ScaledRange {
    /// Constructs a scaled range, rejecting `NaN`, inverted bounds, `[+inf, +inf]`, and
    /// `[-inf, -inf]`, and normalizing `-0.0` to `+0.0`.
    /// # Errors
    /// Returns [`Error::InvalidBound`] if either side is `NaN`, `lower > upper`,
    /// `lower == +inf`, or `upper == -inf`.
    pub(crate) fn new(lower: f64, upper: f64) -> Result<Self, Error> {
        let (lower, upper) = (canonical_zero(lower), canonical_zero(upper));
        if lower.is_nan()
            || upper.is_nan()
            || lower.total_cmp(&f64::INFINITY).is_eq()
            || upper.total_cmp(&f64::NEG_INFINITY).is_eq()
            || lower.total_cmp(&upper).is_gt()
        {
            return Err(Error::InvalidBound(BoundError::InvalidScaledRange));
        }
        Ok(Self { lower, upper })
    }

    /// Constructs a finite closed interval from validated endpoints (ordering normalized via
    /// [`FiniteF64`] total order).
    #[must_use]
    pub(crate) fn from_finite_box(lo: FiniteF64, hi: FiniteF64) -> Self {
        let lo = canonical_zero(lo.get());
        let hi = canonical_zero(hi.get());
        if lo.total_cmp(&hi).is_le() {
            Self {
                lower: lo,
                upper: hi,
            }
        } else {
            Self {
                lower: hi,
                upper: lo,
            }
        }
    }

    /// Classifies this range into its exact finite/unbounded [`BoundKind`].
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "classification helper for subsequent refactor stages"
        )
    )]
    #[must_use]
    pub(crate) fn kind(self) -> BoundKind {
        match (FiniteF64::new(self.lower), FiniteF64::new(self.upper)) {
            (Ok(lo), Ok(hi)) if lo == hi => BoundKind::Fixed(lo),
            (Ok(lo), Ok(hi)) => BoundKind::Boxed { lo, hi },
            (Ok(lo), Err(_)) => BoundKind::Lower(lo),
            (Err(_), Ok(hi)) => BoundKind::Upper(hi),
            (Err(_), Err(_)) => BoundKind::Free,
        }
    }

    /// Lower bound (`f64::NEG_INFINITY` when unbounded).
    #[must_use]
    pub(crate) const fn lower(self) -> f64 {
        self.lower
    }
    /// Upper bound (`f64::INFINITY` when unbounded).
    #[must_use]
    pub(crate) const fn upper(self) -> f64 {
        self.upper
    }
    /// Returns `true` when the lower bound is finite.
    #[must_use]
    pub(crate) const fn is_lower_finite(self) -> bool {
        self.lower.is_finite()
    }
    /// Returns `true` when the upper bound is finite.
    #[must_use]
    pub(crate) const fn is_upper_finite(self) -> bool {
        self.upper.is_finite()
    }
    /// Returns `true` when both bounds are finite and equal under [`f64::total_cmp`].
    #[must_use]
    pub(crate) fn is_fixed(self) -> bool {
        self.lower.is_finite() && self.lower.total_cmp(&self.upper).is_eq()
    }
    /// Returns `true` when neither side is finite.
    #[must_use]
    pub(crate) const fn is_free(self) -> bool {
        !self.lower.is_finite() && !self.upper.is_finite()
    }
    /// Returns `Some(upper - lower)` when both endpoints are finite.
    #[must_use]
    pub(crate) fn width(self) -> Option<f64> {
        if self.lower.is_finite() && self.upper.is_finite() {
            Some(self.upper - self.lower)
        } else {
            None
        }
    }
    /// Reads one endpoint (`±inf` if unbounded).
    #[must_use]
    pub(crate) const fn endpoint(self, side: BoundSide) -> f64 {
        match side {
            BoundSide::Lower => self.lower,
            BoundSide::Upper => self.upper,
        }
    }
}

impl PartialEq for ScaledRange {
    fn eq(&self, other: &Self) -> bool {
        self.lower.total_cmp(&other.lower).is_eq() && self.upper.total_cmp(&other.upper).is_eq()
    }
}

impl Eq for ScaledRange {}

/// Materialized scaled LP stored on an `Arc`-shared synchronized CSC/CSR [`Matrix`],
/// finite minimization-oriented costs, and unified extended column bounds.
#[derive(Clone, Debug)]
pub(crate) struct ScaledLp {
    matrix: Arc<Matrix<LpRow, LpCol, f64>>,
    min_costs: IndexVec<Col, FiniteF64>,
    bounds: IndexVec<Col, ScaledRange>,
}

impl ScaledLp {
    /// Materializes `view` under `scaling` in one pass.
    /// # Errors
    /// Returns [`Error::NumericalFailure`], [`Error::InvalidModel`], [`Error::Capacity`], or [`Error::Sparse`].
    pub(crate) fn materialize(view: WorkingView<'_>, scaling: &Scaling) -> Result<Self, Error> {
        let model = view.model();
        let (var_count, row_count) = (model.var_count(), model.row_count());
        let total = var_count
            .checked_add(row_count)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let row_u32 = u32::try_from(row_count)
            .map_err(|_| CapacityError::u32_overflow(TableKind::Rows, row_count))?;

        let mut by_col = Lines::with_capacity(row_u32, var_count, model.nnz());
        let mut min_costs = IndexVec::with_capacity(total);
        let mut bounds = IndexVec::with_capacity(total);

        for lp_col in model.all_var_bounds().keys() {
            let (rows, coeffs) = model.col(lp_col).ok_or(Error::DimensionMismatch)?;
            let scaled_entries: Vec<_> = rows
                .iter()
                .zip(coeffs)
                .map(|(&r, &c)| {
                    scaling
                        .scale_entry(r, lp_col, c)
                        .ok_or(Error::DimensionMismatch)
                        .and_then(Self::require_finite)
                        .map(|v| (r, v))
                })
                .collect::<Result<_, _>>()?;
            let _ = by_col.push_line(scaled_entries)?;

            let raw_cost = view.min_var_obj(lp_col).ok_or(Error::DimensionMismatch)?;
            let cost = scaling
                .scale_cost(lp_col, raw_cost)
                .ok_or(Error::DimensionMismatch)?;
            let _ = min_costs.push(Self::require_finite_scalar(cost)?)?;

            let iv = view.var_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(Self::scale_interval(iv, |v| {
                scaling.scale_var_bound(lp_col, v)
            })?)?;
        }

        for lp_row in model.all_row_bounds().keys() {
            let _ = min_costs.push(FiniteF64::ZERO)?;
            let iv = view.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(Self::scale_interval(iv, |v| {
                scaling.scale_row_bound(lp_row, v)
            })?)?;
        }

        let matrix = Arc::new(Matrix::from_columns(by_col)?);
        Ok(Self {
            matrix,
            min_costs,
            bounds,
        })
    }

    /// Updates a structural column's scaled bound in `O(1)` without touching the matrix.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::NumericalFailure`], or [`Error::InvalidBound`].
    pub(crate) fn update_col_bound(
        &mut self,
        lp_col: LpCol,
        iv: Interval<Coeff>,
        scaling: &Scaling,
    ) -> Result<(), Error> {
        let range = Self::scale_interval(iv, |v| scaling.scale_var_bound(lp_col, v))?;
        let slot = self
            .bounds
            .get_mut(Col::structural(lp_col))
            .ok_or(Error::DimensionMismatch)?;
        *slot = range;
        Ok(())
    }

    /// Updates a row logical column's scaled bound in `O(1)` without touching the matrix.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::NumericalFailure`], or
    /// [`Error::InvalidBound`].
    pub(crate) fn update_row_bound(
        &mut self,
        lp_row: LpRow,
        iv: Interval<Coeff>,
        scaling: &Scaling,
    ) -> Result<(), Error> {
        let col = Col::logical(self.var_count(), lp_row)?;
        let range = Self::scale_interval(iv, |v| scaling.scale_row_bound(lp_row, v))?;
        let slot = self.bounds.get_mut(col).ok_or(Error::DimensionMismatch)?;
        *slot = range;
        Ok(())
    }

    /// Updates a structural column's scaled minimization-oriented cost in `O(1)` without touching
    /// the matrix.
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::NumericalFailure`].
    #[cfg(test)]
    pub(crate) fn update_cost(
        &mut self,
        lp_col: LpCol,
        min_cost: Coeff,
        scaling: &Scaling,
    ) -> Result<(), Error> {
        let scaled = scaling
            .scale_cost(lp_col, min_cost)
            .ok_or(Error::DimensionMismatch)?;
        let finite = Self::require_finite_scalar(scaled)?;
        let slot = self
            .min_costs
            .get_mut(Col::structural(lp_col))
            .ok_or(Error::DimensionMismatch)?;
        *slot = finite;
        Ok(())
    }

    /// Replaces an extended column's pre-validated [`ScaledRange`] in `O(1)`.
    pub(crate) fn set_col_bound_raw(&mut self, col: Col, range: ScaledRange) {
        if let Some(slot) = self.bounds.get_mut(col) {
            *slot = range;
        }
    }

    /// Replaces an extended column's pre-validated minimization cost in `O(1)`.
    pub(crate) fn set_cost_raw(&mut self, col: Col, cost: FiniteF64) {
        if let Some(slot) = self.min_costs.get_mut(col) {
            *slot = cost;
        }
    }

    /// Returns a fresh [`ScaledLp`] sharing `Arc::clone(&self.matrix)` with bounds and costs
    /// refreshed from `view` under `scaling` (zero sparse matrix rebuild or re-transpose).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`], [`Error::Capacity`], [`Error::NumericalFailure`], or
    /// [`Error::InvalidBound`].
    pub(crate) fn refresh_bounds_and_costs(
        &self,
        view: WorkingView<'_>,
        scaling: &Scaling,
    ) -> Result<Self, Error> {
        let model = view.model();
        let (var_count, row_count) = (model.var_count(), model.row_count());
        if var_count != self.var_count() || row_count != self.row_count() {
            return Err(Error::DimensionMismatch);
        }
        let total = var_count
            .checked_add(row_count)
            .ok_or_else(|| CapacityError::u32_overflow(TableKind::Columns, usize::MAX))?;
        let mut min_costs = IndexVec::with_capacity(total);
        let mut bounds = IndexVec::with_capacity(total);

        for lp_col in model.all_var_bounds().keys() {
            let raw_cost = view.min_var_obj(lp_col).ok_or(Error::DimensionMismatch)?;
            let cost = scaling
                .scale_cost(lp_col, raw_cost)
                .ok_or(Error::DimensionMismatch)?;
            let _ = min_costs.push(Self::require_finite_scalar(cost)?)?;

            let iv = view.var_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(Self::scale_interval(iv, |v| {
                scaling.scale_var_bound(lp_col, v)
            })?)?;
        }

        for lp_row in model.all_row_bounds().keys() {
            let _ = min_costs.push(FiniteF64::ZERO)?;
            let iv = view.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(Self::scale_interval(iv, |v| {
                scaling.scale_row_bound(lp_row, v)
            })?)?;
        }

        Ok(Self {
            matrix: Arc::clone(&self.matrix),
            min_costs,
            bounds,
        })
    }

    /// Returns `true` when `self` and `other` share the exact same underlying sparse matrix allocation.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn shares_matrix_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.matrix, &other.matrix)
    }

    /// Number of structural variables in the scaled matrix.
    #[must_use]
    pub(crate) fn var_count(&self) -> usize {
        u32_to_usize(self.matrix.col_count())
    }
    /// Number of structural variables as `u32`.
    #[must_use]
    pub(crate) fn var_count_u32(&self) -> u32 {
        self.matrix.col_count()
    }
    /// Number of constraint rows in the scaled matrix.
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        u32_to_usize(self.matrix.row_count())
    }
    /// Number of constraint rows as `u32`.
    #[must_use]
    pub(crate) fn row_count_u32(&self) -> u32 {
        self.matrix.row_count()
    }
    /// Column-major scaled matrix.
    #[must_use]
    pub(crate) fn by_col(&self) -> &Lines<LpRow, f64> {
        self.matrix.by_col()
    }
    /// Scaled `(rows, coeffs)` slices for structural column `col`.
    #[must_use]
    pub(crate) fn col(&self, col: LpCol) -> Option<(&[LpRow], &[f64])> {
        self.matrix.col(col)
    }
    /// Scaled `(cols, coeffs)` slices for constraint row `row`.
    #[must_use]
    pub(crate) fn row(&self, row: LpRow) -> Option<(&[LpCol], &[f64])> {
        self.matrix.row(row)
    }
    /// Minimization-oriented finite scaled objective vector indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn min_costs(&self) -> &IndexVec<Col, FiniteF64> {
        &self.min_costs
    }
    /// Minimization-oriented scaled cost of extended column `col`.
    #[must_use]
    pub(crate) fn min_cost(&self, col: Col) -> Option<f64> {
        self.min_costs.get(col).map(|c| c.get())
    }
    /// Infinity norm `max_j |c_j|` of the scaled objective vector.
    #[must_use]
    pub(crate) fn cost_norm_inf(&self) -> f64 {
        let mut max_val = 0.0_f64;
        for (_, c) in self.min_costs.iter() {
            let abs = c.get().abs();
            if abs.total_cmp(&max_val).is_gt() {
                max_val = abs;
            }
        }
        max_val
    }
    /// Scaled bound ranges indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn bounds(&self) -> &IndexVec<Col, ScaledRange> {
        &self.bounds
    }
    /// Scaled bound range of extended column `col`.
    #[must_use]
    pub(crate) fn col_bounds(&self, col: Col) -> Option<ScaledRange> {
        self.bounds.get(col).copied()
    }

    /// Computes `out = rho^T [A, -I]`, skipping columns for which `skip_col` returns `true`,
    /// using a flat 4-way unrolled accumulation loop with upfront dimension validation.
    ///
    /// Returns the total number of row entries visited (including nonzero multipliers).
    /// # Errors
    /// Returns [`Error::DimensionMismatch`] or [`Error::Sparse`] on incompatible dimensions.
    pub(crate) fn accumulate_row_transpose(
        &self,
        rho: &Scattered<LpRow, f64>,
        out: &mut Scattered<Col, f64>,
        skip_col: impl Fn(Col) -> bool,
    ) -> Result<usize, Error> {
        let var_count = self.var_count();
        let row_count = self.row_count();
        let total_cols = var_count
            .checked_add(row_count)
            .ok_or(Error::DimensionMismatch)?;
        let var_u32 = u32::try_from(var_count).map_err(|_| Error::DimensionMismatch)?;
        if u32_to_usize(rho.len()) != row_count || u32_to_usize(out.len()) < total_cols {
            return Err(Error::DimensionMismatch);
        }
        out.clear();
        let mut visited = rho.touched_count();
        for &row in rho.touched() {
            let mult = rho.get(row).ok_or(Error::DimensionMismatch)?;
            if mult == 0.0 {
                continue;
            }
            let (cols, vals) = self.row(row).ok_or(Error::DimensionMismatch)?;
            if vals.len() != cols.len() {
                return Err(Error::DimensionMismatch);
            }
            visited = visited.saturating_add(cols.len());
            let mut c_chunks = cols.chunks_exact(4);
            let mut v_chunks = vals.chunks_exact(4);
            for (cc, vc) in c_chunks.by_ref().zip(v_chunks.by_ref()) {
                if let ([c0, c1, c2, c3], [v0, v1, v2, v3]) = (cc, vc) {
                    for &(lp_col, entry) in &[(*c0, *v0), (*c1, *v1), (*c2, *v2), (*c3, *v3)] {
                        let ext = Col::structural(lp_col);
                        if !skip_col(ext) {
                            out.accumulate(ext, mult * entry, |a, d| a + d)?;
                        }
                    }
                }
            }
            for (&lp_col, &entry) in c_chunks.remainder().iter().zip(v_chunks.remainder()) {
                let ext = Col::structural(lp_col);
                if !skip_col(ext) {
                    out.accumulate(ext, mult * entry, |a, d| a + d)?;
                }
            }
            let log_col = Col::new(var_u32.saturating_add(row.get()));
            if !skip_col(log_col) {
                out.set(log_col, -mult)?;
            }
        }
        Ok(visited)
    }

    fn scale_interval(
        iv: Interval<Coeff>,
        scale: impl Fn(Coeff) -> Option<f64>,
    ) -> Result<ScaledRange, Error> {
        let lo = match *iv.lower() {
            Endpoint::Unbounded => f64::NEG_INFINITY,
            Endpoint::Finite(v) => Self::require_finite(scale(v).ok_or(Error::DimensionMismatch)?)?,
        };
        let hi = match *iv.upper() {
            Endpoint::Unbounded => f64::INFINITY,
            Endpoint::Finite(v) => Self::require_finite(scale(v).ok_or(Error::DimensionMismatch)?)?,
        };
        ScaledRange::new(lo, hi)
    }

    const fn require_finite(value: f64) -> Result<f64, Error> {
        if value.is_finite() {
            Ok(value)
        } else {
            Err(Error::NumericalFailure {
                stage: Stage::Scaling,
            })
        }
    }

    fn require_finite_scalar(value: f64) -> Result<FiniteF64, Error> {
        match FiniteF64::new(canonical_zero(value)) {
            Ok(v) => Ok(v),
            Err(_) => Err(Error::NumericalFailure {
                stage: Stage::Scaling,
            }),
        }
    }
}
