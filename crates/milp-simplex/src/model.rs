//! Immutable exact `i64` linear programming model and validated [`Builder`].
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
use crate::slot::{Row, Var};

/// Validated, immutable `i64` linear program stored with synchronized CSC/CSR views.
#[derive(Clone, Debug)]
pub struct Model {
    sense: ObjSense,
    obj_offset: i64,
    obj: IndexVec<Var, i64>,
    bounds: IndexVec<Var, Interval<i64>>,
    row_bounds: IndexVec<Row, Interval<i64>>,
    matrix: Matrix<Row, Var, i64>,
}

impl Model {
    /// Returns a fresh empty [`Builder`] defaulting to [`ObjSense::Minimize`].
    #[must_use]
    pub fn builder() -> Builder {
        Builder::new()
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

    /// Returns the dense objective coefficient vector keyed by [`Var`].
    #[must_use]
    pub const fn obj(&self) -> &IndexVec<Var, i64> {
        &self.obj
    }

    /// Returns the objective coefficient for `var`, or `None` if out of bounds.
    #[must_use]
    pub fn obj_coeff(&self, var: Var) -> Option<i64> {
        self.obj.get(var).copied()
    }

    /// Returns the dense variable bound table keyed by [`Var`].
    #[must_use]
    pub const fn bounds(&self) -> &IndexVec<Var, Interval<i64>> {
        &self.bounds
    }

    /// Returns the bound interval for `var`, or `None` if out of bounds.
    #[must_use]
    pub fn var_bounds(&self, var: Var) -> Option<&Interval<i64>> {
        self.bounds.get(var)
    }

    /// Returns the dense constraint bound table keyed by [`Row`].
    #[must_use]
    pub const fn row_bounds(&self) -> &IndexVec<Row, Interval<i64>> {
        &self.row_bounds
    }

    /// Returns the activity interval for `row`, or `None` if out of bounds.
    #[must_use]
    pub fn row_bound(&self, row: Row) -> Option<&Interval<i64>> {
        self.row_bounds.get(row)
    }

    /// Returns the synchronized CSC/CSR constraint matrix.
    #[must_use]
    pub const fn matrix(&self) -> &Matrix<Row, Var, i64> {
        &self.matrix
    }

    /// Returns the CSC column view of the constraint matrix.
    #[must_use]
    pub const fn by_col(&self) -> &Lines<Row, i64> {
        self.matrix.by_col()
    }

    /// Returns the CSR row view of the constraint matrix.
    #[must_use]
    pub const fn by_row(&self) -> &Lines<Var, i64> {
        self.matrix.by_row()
    }

    /// Returns `(rows, coeffs)` for column `var`, or `None` if out of bounds.
    #[must_use]
    pub fn col(&self, var: Var) -> Option<(&[Row], &[i64])> {
        self.matrix.col(var)
    }

    /// Returns `(vars, coeffs)` for row `row`, or `None` if out of bounds.
    #[must_use]
    pub fn row(&self, row: Row) -> Option<(&[Var], &[i64])> {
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

    /// Returns the minimization-oriented exact variable cost (`-c[var]` for maximize).
    #[inline]
    #[must_use]
    pub fn min_obj_coeff(&self, var: Var) -> Option<i64> {
        let raw = self.obj_coeff(var)?;
        match self.sense {
            ObjSense::Minimize => Some(raw),
            ObjSense::Maximize => raw.checked_neg(),
        }
    }

    /// Updates a variable's bound interval in place so [`crate::Session`] keeps its
    /// model synchronized with working state bounds for exact certification and barrier.
    pub(crate) fn set_var_bound(
        &mut self,
        var: Var,
        interval: Interval<i64>,
    ) -> Result<(), crate::error::Error> {
        let slot = self
            .bounds
            .get_mut(var)
            .ok_or(crate::error::Error::DimensionMismatch)?;
        *slot = interval;
        Ok(())
    }

    /// Updates a row's activity interval in place so [`crate::Session`] keeps its
    /// model synchronized with working state bounds for exact certification and barrier.
    pub(crate) fn set_row_bound(
        &mut self,
        row: Row,
        interval: Interval<i64>,
    ) -> Result<(), crate::error::Error> {
        let slot = self
            .row_bounds
            .get_mut(row)
            .ok_or(crate::error::Error::DimensionMismatch)?;
        *slot = interval;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
