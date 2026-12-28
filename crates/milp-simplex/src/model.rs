//! Strictly immutable exact `i64` linear programming model and validated [`Builder`].
//!
//! Represents problems of the form:
//!
//! ```text
//! optimize   obj_offset + sum_j obj[j] * x[j]
//! subject to row_bounds[i].lower <= sum_j A[i, j] * x[j] <= row_bounds[i].upper
//!            bounds[j].lower     <= x[j]                 <= bounds[j].upper
//! ```
//!
//! All finite coefficients, offsets, and bound endpoints reject `i64::MIN` so
//! exact negation and magnitude extraction never overflow two's-complement `i64`.

mod builder;

use milp_core::domain::{Interval, ObjSense};
use milp_core::index::IndexVec;
use milp_core::sparse::{Lines, Matrix};

pub use self::builder::Builder;
use crate::slot::{LpCol, LpRow};

/// Deterministic structural digest identifying an exact [`Model`] across postsolve recovery.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ModelDigest(u64);

impl ModelDigest {
    /// Computes a deterministic structural digest over dimensions, objective, bounds, and matrix.
    pub(crate) fn compute(model: &Model) -> ModelDigest {
        use milp_core::util::{FnvHasher, usize_to_u64};

        let mut hasher = FnvHasher::new();
        let sense_tag = match model.sense {
            ObjSense::Minimize => 0_u8,
            ObjSense::Maximize => 1_u8,
        };
        hasher.write_u8(sense_tag);
        hasher.write_i64(model.obj_offset);
        hasher.write_u64(usize_to_u64(model.var_count()));
        hasher.write_u64(usize_to_u64(model.row_count()));
        hasher.write_u64(usize_to_u64(model.nnz()));
        for (_, &c) in model.obj.iter() {
            hasher.write_i64(c);
        }
        let hash_interval = |hasher: &mut milp_core::util::FnvHasher, interval: &Interval<i64>| {
            match *interval.lower() {
                milp_core::domain::Endpoint::Unbounded => hasher.write_u8(0),
                milp_core::domain::Endpoint::Finite(v) => {
                    hasher.write_u8(1);
                    hasher.write_i64(v);
                }
            }
            match *interval.upper() {
                milp_core::domain::Endpoint::Unbounded => hasher.write_u8(2),
                milp_core::domain::Endpoint::Finite(v) => {
                    hasher.write_u8(3);
                    hasher.write_i64(v);
                }
            }
        };
        for (_, interval) in model.bounds.iter() {
            hash_interval(&mut hasher, interval);
        }
        for (_, interval) in model.row_bounds.iter() {
            hash_interval(&mut hasher, interval);
        }
        for col in model.bounds.keys() {
            if let Some((rows, coeffs)) = model.col(col) {
                hasher.write_u32(col.get());
                hasher.write_u64(usize_to_u64(rows.len()));
                for (&r, &v) in rows.iter().zip(coeffs) {
                    hasher.write_u32(r.get());
                    hasher.write_i64(v);
                }
            }
        }
        ModelDigest(hasher.finish())
    }
}

/// Validated, strictly immutable `i64` linear program stored with synchronized CSC/CSR views.
#[derive(Clone, Debug)]
pub struct Model {
    sense: ObjSense,
    obj_offset: i64,
    obj: IndexVec<LpCol, i64>,
    bounds: IndexVec<LpCol, Interval<i64>>,
    row_bounds: IndexVec<LpRow, Interval<i64>>,
    matrix: Matrix<LpRow, LpCol, i64>,
}

impl Model {
    /// Returns a fresh empty [`Builder`] defaulting to [`ObjSense::Minimize`].
    #[must_use]
    pub fn builder() -> Builder {
        Builder::new()
    }

    /// Converts a validated [`milp_core::problem::Problem`] and objective `obj` into a
    /// simplex [`Model`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::DimensionMismatch`] if `obj` does not exist,
    /// [`crate::Error::InvalidCoefficient`] if the objective offset is non-integer or
    /// outside the model `i64` range (or any coefficient is `i64::MIN`), or any builder
    /// validation error.
    #[cfg(feature = "bigint")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bigint")))]
    pub fn try_from_problem(
        problem: &milp_core::problem::Problem,
        obj: milp_core::coord::ObjectiveId,
    ) -> Result<Model, crate::error::Error> {
        use std::collections::BTreeMap;

        use milp_core::coord::OrigCol;
        use milp_exact::wide::Wide;

        let objective = problem
            .objectives()
            .get(obj.index())
            .ok_or(crate::error::Error::DimensionMismatch)?;
        if !objective.offset.is_integer() {
            return Err(crate::error::Error::InvalidCoefficient);
        }
        let offset = Wide::from_bigint(&objective.offset.numerator())
            .and_then(Wide::to_i64)
            .filter(|&v| v != i64::MIN)
            .ok_or(crate::error::Error::InvalidCoefficient)?;

        let mut costs: BTreeMap<OrigCol, i64> = BTreeMap::new();
        for &(col, coeff) in &objective.terms {
            let entry = costs.entry(col).or_insert(0);
            *entry = entry
                .checked_add(coeff)
                .ok_or(crate::error::Error::InvalidCoefficient)?;
        }

        let mut builder = Builder::new().with_sense(objective.sense);
        builder.set_obj_offset(offset)?;
        let mut col_map: IndexVec<OrigCol, LpCol> = IndexVec::with_capacity(problem.cols().len());
        for (orig_col, column) in problem.cols().iter() {
            let cost = costs.get(&orig_col).copied().unwrap_or(0);
            let lp_col = builder.add_var(column.bounds, cost)?;
            let _ = col_map.push(lp_col)?;
        }
        for (_, row) in problem.rows().iter() {
            let (lo, hi) = row.kind.sides();
            let interval = Interval::new(lo, hi).map_err(|_| crate::error::Error::InvalidBound)?;
            let mut entries: Vec<(LpCol, i64)> = Vec::with_capacity(row.terms.len());
            for &(orig_col, coeff) in &row.terms {
                let &lp_col = col_map
                    .get(orig_col)
                    .ok_or(crate::error::Error::DimensionMismatch)?;
                entries.push((lp_col, coeff));
            }
            let _ = builder.add_row_with_entries(interval, &entries)?;
        }
        builder.build()
    }

    /// Returns the optimization direction (`Minimize` or `Maximize`).
    #[must_use]
    pub const fn sense(&self) -> ObjSense {
        self.sense
    }

    /// Returns the constant objective offset.
    #[must_use]
    pub const fn obj_offset(&self) -> i64 {
        self.obj_offset
    }

    /// Returns the number of structural decision variables.
    #[must_use]
    pub fn var_count(&self) -> usize {
        self.bounds.len()
    }

    /// Returns the number of linear constraints (rows).
    #[must_use]
    pub fn row_count(&self) -> usize {
        self.row_bounds.len()
    }

    /// Returns the number of nonzero entries in the constraint matrix.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.matrix.nnz()
    }

    /// Returns `true` when the model has no variables.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bounds.is_empty()
    }

    /// Returns the dense objective coefficient vector keyed by [`LpCol`].
    #[must_use]
    pub const fn obj(&self) -> &IndexVec<LpCol, i64> {
        &self.obj
    }

    /// Returns the objective coefficient for `col`, or `None` if out of bounds.
    #[must_use]
    pub fn obj_coeff(&self, col: LpCol) -> Option<i64> {
        self.obj.get(col).copied()
    }

    /// Returns the dense variable bound table keyed by [`LpCol`].
    #[must_use]
    pub const fn bounds(&self) -> &IndexVec<LpCol, Interval<i64>> {
        &self.bounds
    }

    /// Returns the bound interval for `col`, or `None` if out of bounds.
    #[must_use]
    pub fn var_bounds(&self, col: LpCol) -> Option<&Interval<i64>> {
        self.bounds.get(col)
    }

    /// Returns the dense constraint bound table keyed by [`LpRow`].
    #[must_use]
    pub const fn row_bounds(&self) -> &IndexVec<LpRow, Interval<i64>> {
        &self.row_bounds
    }

    /// Returns the activity interval for `row`, or `None` if out of bounds.
    #[must_use]
    pub fn row_bound(&self, row: LpRow) -> Option<&Interval<i64>> {
        self.row_bounds.get(row)
    }

    /// Returns the synchronized CSC/CSR constraint matrix.
    #[must_use]
    pub const fn matrix(&self) -> &Matrix<LpRow, LpCol, i64> {
        &self.matrix
    }

    /// Returns the CSC column view of the constraint matrix.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<LpRow, i64> {
        self.matrix.by_col()
    }

    /// Returns the CSR row view of the constraint matrix.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<LpCol, i64> {
        self.matrix.by_row()
    }

    /// Returns `(rows, coeffs)` for column `col`, or `None` if out of bounds.
    #[must_use]
    pub fn col(&self, col: LpCol) -> Option<(&[LpRow], &[i64])> {
        self.matrix.col(col)
    }

    /// Returns `(cols, coeffs)` for row `row`, or `None` if out of bounds.
    #[must_use]
    pub fn row(&self, row: LpRow) -> Option<(&[LpCol], &[i64])> {
        self.matrix.row(row)
    }

    /// Returns the minimization-oriented exact objective offset (`-obj_offset` for maximize).
    #[inline]
    #[must_use]
    pub fn min_obj_offset(&self) -> Option<i64> {
        match self.sense {
            ObjSense::Minimize => Some(self.obj_offset),
            ObjSense::Maximize => self.obj_offset.checked_neg(),
        }
    }

    /// Returns the minimization-oriented exact variable cost (`-c[col]` for maximize).
    #[inline]
    #[must_use]
    pub fn min_obj_coeff(&self, col: LpCol) -> Option<i64> {
        let raw = self.obj_coeff(col)?;
        match self.sense {
            ObjSense::Minimize => Some(raw),
            ObjSense::Maximize => raw.checked_neg(),
        }
    }

    /// Returns the deterministic structural digest of this model.
    pub(crate) fn digest(&self) -> ModelDigest {
        ModelDigest::compute(self)
    }

    /// Exact implied activity interval `[min(A_row x), max(A_row x)]` over `bounds`.
    ///
    /// Endpoints widen to [`milp_core::domain::Endpoint::Unbounded`] if any contributing
    /// variable is unbounded on the extreme side or if intermediate `Wide` accumulation overflows.
    pub(crate) fn implied_row_activity(
        &self,
        bounds: &IndexVec<LpCol, Interval<i64>>,
        row: LpRow,
    ) -> Result<Interval<milp_exact::wide::Wide>, crate::error::Error> {
        use milp_core::domain::Endpoint;
        use milp_exact::wide::Wide;

        if bounds.len() != self.var_count() {
            return Err(crate::error::Error::DimensionMismatch);
        }
        let (cols, coeffs) = self
            .row(row)
            .ok_or(crate::error::Error::DimensionMismatch)?;

        let mut lower: Option<Wide> = Some(Wide::ZERO);
        let mut upper: Option<Wide> = Some(Wide::ZERO);

        for (&col, &coeff) in cols.iter().zip(coeffs) {
            if coeff == 0 {
                continue;
            }
            let interval = bounds
                .get(col)
                .ok_or(crate::error::Error::DimensionMismatch)?;
            let a = Wide::from_i64(coeff);
            let mul = |endpoint: Endpoint<i64>| {
                endpoint
                    .finite()
                    .and_then(|value| a.checked_mul(&Wide::from_i64(value)))
            };
            let (min_term, max_term) = if coeff > 0 {
                (mul(*interval.lower()), mul(*interval.upper()))
            } else {
                (mul(*interval.upper()), mul(*interval.lower()))
            };
            lower = lower
                .zip(min_term)
                .and_then(|(acc, term)| acc.checked_add(&term));
            upper = upper
                .zip(max_term)
                .and_then(|(acc, term)| acc.checked_add(&term));
        }

        let lo_end = lower.map_or(Endpoint::Unbounded, Endpoint::Finite);
        let hi_end = upper.map_or(Endpoint::Unbounded, Endpoint::Finite);
        Interval::new(lo_end, hi_end).map_err(|_| crate::error::Error::InvalidBound)
    }
}

/// Exact primal row activity `sum_j A[row, j] * x[j]`.
///
/// # Errors
///
/// Returns [`crate::error::Error::DimensionMismatch`] on invalid `row` or vector length, or
/// [`crate::error::Error::ExactOverflow`] on 384-bit arithmetic overflow.
pub fn exact_primal_activity(
    model: &Model,
    primal: &IndexVec<LpCol, milp_exact::value::Value>,
    row: LpRow,
) -> Result<milp_exact::value::Value, crate::error::Error> {
    use milp_exact::value::Value;

    if primal.len() != model.var_count() {
        return Err(crate::error::Error::DimensionMismatch);
    }
    let (cols, coeffs) = model
        .row(row)
        .ok_or(crate::error::Error::DimensionMismatch)?;
    let mut acc = Value::ZERO;
    for (&col, &coeff) in cols.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let x = primal
            .get(col)
            .ok_or(crate::error::Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(x)
            .ok_or(crate::error::Error::ExactOverflow)?;
        acc = acc
            .checked_add(&term)
            .ok_or(crate::error::Error::ExactOverflow)?;
    }
    Ok(acc)
}

/// Exact minimization-sense reduced cost `c_min[col] - sum_i A[i, col] * y[i]`.
///
/// # Errors
///
/// Returns [`crate::error::Error::DimensionMismatch`] on invalid `col` or vector length, or
/// [`crate::error::Error::ExactOverflow`] on 384-bit arithmetic overflow.
pub fn exact_reduced_cost(
    model: &Model,
    dual: &IndexVec<LpRow, milp_exact::value::Value>,
    col: LpCol,
) -> Result<milp_exact::value::Value, crate::error::Error> {
    use milp_exact::value::Value;

    if dual.len() != model.row_count() {
        return Err(crate::error::Error::DimensionMismatch);
    }
    let c_min = model
        .min_obj_coeff(col)
        .ok_or(crate::error::Error::DimensionMismatch)?;
    let (rows, coeffs) = model
        .col(col)
        .ok_or(crate::error::Error::DimensionMismatch)?;
    let mut acc = Value::from_i64(c_min);
    for (&row, &coeff) in rows.iter().zip(coeffs) {
        if coeff == 0 {
            continue;
        }
        let y = dual
            .get(row)
            .ok_or(crate::error::Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(y)
            .ok_or(crate::error::Error::ExactOverflow)?;
        acc = acc
            .checked_sub(&term)
            .ok_or(crate::error::Error::ExactOverflow)?;
    }
    Ok(acc)
}

/// Exact objective value `obj_offset + sum_j c[j] * x[j]` in the model's original sense.
///
/// # Errors
///
/// Returns [`crate::error::Error::DimensionMismatch`] on length mismatch, or
/// [`crate::error::Error::ExactOverflow`] on 384-bit overflow.
pub fn exact_objective(
    model: &Model,
    primal: &IndexVec<LpCol, milp_exact::value::Value>,
) -> Result<milp_exact::value::Value, crate::error::Error> {
    use milp_exact::value::Value;

    if primal.len() != model.var_count() {
        return Err(crate::error::Error::DimensionMismatch);
    }
    let mut acc = Value::from_i64(model.obj_offset());
    for (col, &coeff) in model.obj().iter() {
        if coeff == 0 {
            continue;
        }
        let x = primal
            .get(col)
            .ok_or(crate::error::Error::DimensionMismatch)?;
        let term = Value::from_i64(coeff)
            .checked_mul(x)
            .ok_or(crate::error::Error::ExactOverflow)?;
        acc = acc
            .checked_add(&term)
            .ok_or(crate::error::Error::ExactOverflow)?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests;
