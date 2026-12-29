//! Single-pass materialized floating-point [`ScaledLp`] representation.

use milp_core::coord::{LpCol, LpRow};
use milp_core::domain::{BoundSide, Coeff, Endpoint, Interval};
use milp_core::index::{CapacityError, IndexVec, TableKind};
use milp_core::sparse::{Lines, Matrix};
use milp_core::util::{canonical_zero, u32_to_usize};

use super::{Scaling, WorkingView};
use crate::error::{BoundError, Error, Stage};
use crate::lp::Col;

/// Scaled closed interval `[lower, upper]` using IEEE-754 infinities for unbounded sides
/// (with `-0.0` normalized to `+0.0`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaledRange {
    lower: f64,
    upper: f64,
}

impl ScaledRange {
    /// Constructs a scaled range, rejecting NaN or inverted bounds and normalizing `-0.0` to `+0.0`.
    /// # Errors
    /// Returns [`Error::InvalidBound`] if either side is NaN or `lower > upper`.
    pub(crate) fn new(lower: f64, upper: f64) -> Result<Self, Error> {
        let (lower, upper) = (canonical_zero(lower), canonical_zero(upper));
        if lower.is_nan() || upper.is_nan() || lower.total_cmp(&upper).is_gt() {
            return Err(Error::InvalidBound(BoundError::InvalidScaledRange));
        }
        Ok(Self { lower, upper })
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

/// Materialized scaled LP stored on a synchronized CSC/CSR [`Matrix`], minimization-oriented
/// costs, and unified extended column bounds.
#[derive(Clone, Debug)]
pub(crate) struct ScaledLp {
    matrix: Matrix<LpRow, LpCol, f64>,
    min_costs: IndexVec<Col, f64>,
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
                        .and_then(require_finite)
                        .map(|v| (r, v))
                })
                .collect::<Result<_, _>>()?;
            let _ = by_col.push_line(scaled_entries)?;

            let raw_cost = view.min_var_obj(lp_col).ok_or(Error::DimensionMismatch)?;
            let cost = scaling
                .scale_cost(lp_col, raw_cost)
                .ok_or(Error::DimensionMismatch)?;
            let _ = min_costs.push(require_finite(cost)?)?;

            let iv = view.var_bounds(lp_col).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(scale_interval(iv, |v| scaling.scale_var_bound(lp_col, v))?)?;
        }

        for lp_row in model.all_row_bounds().keys() {
            let _ = min_costs.push(0.0)?;
            let iv = view.row_bounds(lp_row).ok_or(Error::DimensionMismatch)?;
            let _ = bounds.push(scale_interval(iv, |v| scaling.scale_row_bound(lp_row, v))?)?;
        }

        let matrix = Matrix::from_columns(by_col)?;
        Ok(Self {
            matrix,
            min_costs,
            bounds,
        })
    }

    /// Number of structural variables in the scaled matrix.
    #[must_use]
    pub(crate) fn var_count(&self) -> usize {
        u32_to_usize(self.matrix.col_count())
    }
    /// Number of structural variables as `u32`.
    #[must_use]
    pub(crate) const fn var_count_u32(&self) -> u32 {
        self.matrix.col_count()
    }
    /// Number of constraint rows in the scaled matrix.
    #[must_use]
    pub(crate) fn row_count(&self) -> usize {
        u32_to_usize(self.matrix.row_count())
    }
    /// Number of constraint rows as `u32`.
    #[must_use]
    pub(crate) const fn row_count_u32(&self) -> u32 {
        self.matrix.row_count()
    }
    /// Column-major scaled matrix.
    #[must_use]
    pub(crate) const fn by_col(&self) -> &Lines<LpRow, f64> {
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
    /// Minimization-oriented scaled objective vector indexed by extended [`Col`].
    #[must_use]
    pub(crate) const fn min_costs(&self) -> &IndexVec<Col, f64> {
        &self.min_costs
    }
    /// Minimization-oriented scaled cost of extended column `col`.
    #[must_use]
    pub(crate) fn min_cost(&self, col: Col) -> Option<f64> {
        self.min_costs.get(col).copied()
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
}

fn scale_interval(
    iv: Interval<Coeff>,
    scale: impl Fn(Coeff) -> Option<f64>,
) -> Result<ScaledRange, Error> {
    let lo = match *iv.lower() {
        Endpoint::Unbounded => f64::NEG_INFINITY,
        Endpoint::Finite(v) => require_finite(scale(v).ok_or(Error::DimensionMismatch)?)?,
    };
    let hi = match *iv.upper() {
        Endpoint::Unbounded => f64::INFINITY,
        Endpoint::Finite(v) => require_finite(scale(v).ok_or(Error::DimensionMismatch)?)?,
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
